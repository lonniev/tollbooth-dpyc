"""Shared Nostr event builders, NIP-19 pointers, and multi-relay publish.

Tollbooth MCPs that post notes, long-form articles, or relay lists import this
module instead of each carrying its own Schnorr signing and relay fan-out.
Signing reuses pynostr (already the wheel's event primitive). Relay I/O reuses
``websocket-client`` and ``tollbooth.relay_fanout.fan_out``, the same concurrent
transport the rest of the wheel uses. Auth, identity-proof, and Secure Courier
flows are not touched.

Builders take a private key as ``nsec1...`` or 64-char hex and return a signed
NIP-01 event dict. ``publish_event`` fans that dict out concurrently and
returns a :class:`PublishReport`; one relay timing out or rejecting never
aborts the others.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tollbooth.relay_fanout import fan_out

logger = logging.getLogger(__name__)

KIND_METADATA = 0
KIND_TEXT_NOTE = 1
KIND_RELAY_LIST = 10002
KIND_LONG_FORM = 30023

DEFAULT_PUBLISH_TIMEOUT_SECONDS = 10.0

_HEX64 = 64
_TLV_SPECIAL = 0
_TLV_RELAY = 1
_TLV_AUTHOR = 2
_TLV_KIND = 3
_MARKERS = frozenset({"read", "write"})


class NostrPublishError(ValueError):
    """A builder, encoder, or publish argument is malformed."""


@dataclass(frozen=True, slots=True)
class RelayResult:
    """What one relay did with a published event."""

    relay: str
    ok: bool
    message: str
    error: str | None


@dataclass(frozen=True, slots=True)
class PublishReport:
    """Per-relay outcome of one fan-out publish."""

    event_id: str
    relays: tuple[RelayResult, ...]
    succeeded_count: int
    failed_count: int
    any_ok: bool


@dataclass(frozen=True, slots=True)
class Nevent:
    """Decoded NIP-19 ``nevent`` pointer."""

    event_id: str
    relays: tuple[str, ...]
    author: str | None
    kind: int | None


@dataclass(frozen=True, slots=True)
class Naddr:
    """Decoded NIP-19 ``naddr`` pointer."""

    identifier: str
    pubkey: str
    kind: int
    relays: tuple[str, ...]


def _require_pynostr() -> tuple[Any, Any]:
    try:
        from pynostr.event import Event  # type: ignore[import-untyped]
        from pynostr.key import PrivateKey  # type: ignore[import-untyped]
    except ImportError as exc:
        raise NostrPublishError(
            "pynostr is required to build Nostr events. "
            "Install with: pip install tollbooth-dpyc"
        ) from exc
    return Event, PrivateKey


def load_private_key(secret: str) -> Any:
    """Load a pynostr ``PrivateKey`` from ``nsec1...`` or 64-char hex."""
    _, PrivateKey = _require_pynostr()
    if not isinstance(secret, str) or not secret.strip():
        raise NostrPublishError("private key is empty")
    value = secret.strip()
    try:
        if value.startswith("nsec1"):
            return PrivateKey.from_nsec(value)
        if len(value) == _HEX64:
            int(value, 16)
            return PrivateKey.from_hex(value)
    except Exception as exc:
        raise NostrPublishError(f"invalid private key: {exc}") from exc
    raise NostrPublishError(
        "private key must be nsec1... bech32 or 64-character hex"
    )


def _hex64(value: str, *, field: str) -> str:
    if not isinstance(value, str) or len(value) != _HEX64:
        raise NostrPublishError(f"{field} must be 64-character hex")
    try:
        int(value, 16)
    except ValueError as exc:
        raise NostrPublishError(f"{field} must be 64-character hex") from exc
    return value.lower()


def _now(created_at: int | None) -> int:
    return int(time.time()) if created_at is None else int(created_at)


def _sign_event(
    secret: str,
    *,
    kind: int,
    content: str,
    tags: list[list[str]],
    created_at: int | None,
) -> dict[str, Any]:
    Event, _ = _require_pynostr()
    key = load_private_key(secret)
    event = Event(
        kind=kind,
        content=content,
        tags=tags,
        pubkey=key.public_key.hex(),
        created_at=_now(created_at),
    )
    event.sign(key.hex())
    signed = event.to_dict()
    if not isinstance(signed, dict):
        raise NostrPublishError("signed event is not a dict")
    return signed


def _append_hashtags(tags: list[list[str]], hashtags: Sequence[str] | None) -> None:
    if not hashtags:
        return
    for raw in hashtags:
        tag = str(raw).strip().lstrip("#")
        if tag:
            tags.append(["t", tag])


def _append_extra_tags(
    tags: list[list[str]], extra_tags: Sequence[Sequence[str]] | None,
) -> None:
    if not extra_tags:
        return
    for extra in extra_tags:
        tags.append([str(part) for part in extra])


def _imeta_tag(entry: str | Sequence[str] | Mapping[str, str]) -> list[str]:
    """One NIP-92 ``imeta`` tag from a URL, a field list, or a mapping."""
    if isinstance(entry, str):
        url = entry.strip()
        if not url:
            raise NostrPublishError("imeta URL is empty")
        # NIP-92: an imeta tag MUST have a url and at least one other field.
        return ["imeta", f"url {url}", "m application/octet-stream"]
    if isinstance(entry, Mapping):
        fields = dict(entry)
        url = str(fields.pop("url", "")).strip()
        if not url:
            raise NostrPublishError("imeta mapping requires a url")
        tag = ["imeta", f"url {url}"]
        for key, value in fields.items():
            tag.append(f"{key} {value}")
        if len(tag) < 3:
            tag.append("m application/octet-stream")
        return tag
    parts = [str(part) for part in entry]
    if not parts:
        raise NostrPublishError("imeta tag is empty")
    if parts[0] == "imeta":
        return parts
    return ["imeta", *parts]


def _reply_tags(
    *,
    reply_to_event_id: str | None,
    root_event_id: str | None,
    reply_to_pubkey: str | None,
    relay_hint: str | None,
) -> list[list[str]]:
    """NIP-10 marked ``e`` tags plus the replied-to author's ``p`` tag.

    A direct reply to the thread root carries a single ``root`` marker.
    A reply to a reply carries ``root`` then ``reply``, in that order.
    """
    if not reply_to_event_id and not root_event_id:
        return []
    hint = relay_hint or ""
    author = _hex64(reply_to_pubkey, field="reply_to_pubkey") if reply_to_pubkey else ""
    tags: list[list[str]] = []

    def _e(event_id: str, marker: str) -> list[str]:
        tag = ["e", _hex64(event_id, field="event id"), hint, marker]
        if author:
            tag.append(author)
        return tag

    root = root_event_id or reply_to_event_id
    parent = reply_to_event_id or root_event_id
    assert root is not None and parent is not None
    if root == parent:
        tags.append(_e(root, "root"))
    else:
        tags.append(_e(root, "root"))
        tags.append(_e(parent, "reply"))
    if author:
        tags.append(["p", author])
    return tags


def build_note_event(
    secret: str,
    content: str,
    *,
    reply_to_event_id: str | None = None,
    root_event_id: str | None = None,
    reply_to_pubkey: str | None = None,
    relay_hint: str | None = None,
    image_urls: Sequence[str] | None = None,
    imeta: Sequence[str | Sequence[str] | Mapping[str, str]] | None = None,
    hashtags: Sequence[str] | None = None,
    extra_tags: Sequence[Sequence[str]] | None = None,
    created_at: int | None = None,
) -> dict[str, Any]:
    """Build and sign a kind-1 text note.

    Optional NIP-10 reply threading, NIP-92 ``imeta`` / ``r`` image tags,
    ``t`` hashtags, and extra tags are attached before signing.
    """
    tags: list[list[str]] = []
    tags.extend(
        _reply_tags(
            reply_to_event_id=reply_to_event_id,
            root_event_id=root_event_id,
            reply_to_pubkey=reply_to_pubkey,
            relay_hint=relay_hint,
        )
    )
    if image_urls:
        for url in image_urls:
            cleaned = str(url).strip()
            if cleaned:
                tags.append(["r", cleaned])
    if imeta:
        for entry in imeta:
            tags.append(_imeta_tag(entry))
    _append_hashtags(tags, hashtags)
    _append_extra_tags(tags, extra_tags)
    return _sign_event(
        secret,
        kind=KIND_TEXT_NOTE,
        content=content,
        tags=tags,
        created_at=created_at,
    )


def build_article_event(
    secret: str,
    identifier: str,
    title: str,
    content: str,
    *,
    summary: str | None = None,
    image: str | None = None,
    published_at: int | None = None,
    hashtags: Sequence[str] | None = None,
    extra_tags: Sequence[Sequence[str]] | None = None,
    created_at: int | None = None,
) -> dict[str, Any]:
    """Build and sign a NIP-23 kind-30023 long-form article."""
    slug = identifier.strip()
    if not slug:
        raise NostrPublishError("article identifier (d tag) is empty")
    tags: list[list[str]] = [["d", slug], ["title", title]]
    if summary is not None:
        tags.append(["summary", summary])
    if image is not None:
        tags.append(["image", image])
    if published_at is not None:
        tags.append(["published_at", str(int(published_at))])
    _append_hashtags(tags, hashtags)
    _append_extra_tags(tags, extra_tags)
    return _sign_event(
        secret,
        kind=KIND_LONG_FORM,
        content=content,
        tags=tags,
        created_at=created_at,
    )


def _relay_list_tag(entry: str | Sequence[str] | Mapping[str, Any]) -> list[str]:
    if isinstance(entry, str):
        url = entry.strip()
        marker = None
    elif isinstance(entry, Mapping):
        url = str(entry.get("url") or entry.get("relay") or "").strip()
        read = bool(entry.get("read", False))
        write = bool(entry.get("write", False))
        marker_raw = entry.get("marker")
        if marker_raw in _MARKERS:
            marker = str(marker_raw)
        elif read and not write:
            marker = "read"
        elif write and not read:
            marker = "write"
        else:
            marker = None
    else:
        parts = [str(part) for part in entry]
        if not parts:
            raise NostrPublishError("relay list entry is empty")
        url = parts[0].strip()
        marker = parts[1].strip() if len(parts) > 1 and parts[1] else None
    if not url:
        raise NostrPublishError("relay URL is empty")
    if marker is None or marker == "":
        return ["r", url]
    if marker not in _MARKERS:
        raise NostrPublishError(f"relay marker must be 'read' or 'write', got {marker!r}")
    return ["r", url, marker]


def build_relay_list_event(
    secret: str,
    relays: Sequence[str | Sequence[str] | Mapping[str, Any]],
    *,
    extra_tags: Sequence[Sequence[str]] | None = None,
    created_at: int | None = None,
) -> dict[str, Any]:
    """Build and sign a NIP-65 kind-10002 relay list.

    A relay with no marker (or with both read and write) is advertised as
    both, matching NIP-65: the marker is omitted.
    """
    tags = [_relay_list_tag(entry) for entry in relays]
    _append_extra_tags(tags, extra_tags)
    return _sign_event(
        secret,
        kind=KIND_RELAY_LIST,
        content="",
        tags=tags,
        created_at=created_at,
    )


def build_profile_metadata_event(
    secret: str,
    *,
    name: str | None = None,
    display_name: str | None = None,
    about: str | None = None,
    nip05: str | None = None,
    picture: str | None = None,
    banner: str | None = None,
    bot: bool = True,
    extra: Mapping[str, Any] | None = None,
    extra_tags: Sequence[Sequence[str]] | None = None,
    created_at: int | None = None,
) -> dict[str, Any]:
    """Build and sign a kind-0 profile.

    ``bot`` defaults to ``True`` so agent npubs are labeled as bots in
    clients that honor NIP-24.
    """
    metadata: dict[str, Any] = {}
    if name is not None:
        metadata["name"] = name
    if display_name is not None:
        metadata["display_name"] = display_name
    if about is not None:
        metadata["about"] = about
    if nip05 is not None:
        metadata["nip05"] = nip05
    if picture is not None:
        metadata["picture"] = picture
    if banner is not None:
        metadata["banner"] = banner
    metadata["bot"] = bool(bot)
    if extra:
        metadata.update(dict(extra))
    tags: list[list[str]] = []
    _append_extra_tags(tags, extra_tags)
    return _sign_event(
        secret,
        kind=KIND_METADATA,
        content=json.dumps(metadata, separators=(",", ":"), ensure_ascii=False),
        tags=tags,
        created_at=created_at,
    )


def _tlv(typ: int, value: bytes) -> bytes:
    if len(value) > 255:
        raise NostrPublishError(f"NIP-19 TLV value for type {typ} exceeds 255 bytes")
    return bytes((typ, len(value))) + value


def _bech32_tlv(hrp: str, payload: bytes) -> str:
    from pynostr.bech32 import Encoding, bech32_encode, convertbits  # type: ignore[import-untyped]

    converted = convertbits(payload, 8, 5)
    if converted is None:
        raise NostrPublishError("NIP-19 payload could not be converted to bech32")
    encoded = bech32_encode(hrp, converted, Encoding.BECH32)
    if not isinstance(encoded, str):
        raise NostrPublishError("NIP-19 bech32 encoding failed")
    return encoded


def _decode_bech32_tlv(text: str, expected_hrp: str) -> bytes:
    from pynostr.bech32 import Encoding, bech32_decode, convertbits  # type: ignore[import-untyped]

    if not isinstance(text, str) or not text:
        raise NostrPublishError("NIP-19 string is empty")
    hrp, data, spec = bech32_decode(text)
    if hrp != expected_hrp or data is None or spec != Encoding.BECH32:
        raise NostrPublishError(f"expected a {expected_hrp}1... NIP-19 string")
    raw = convertbits(data, 5, 8, pad=False)
    if raw is None:
        raise NostrPublishError("NIP-19 payload is not valid 5-to-8-bit data")
    return bytes(raw)


def _parse_tlv(payload: bytes) -> list[tuple[int, bytes]]:
    items: list[tuple[int, bytes]] = []
    i = 0
    while i < len(payload):
        if i + 2 > len(payload):
            raise NostrPublishError("truncated NIP-19 TLV header")
        typ = payload[i]
        length = payload[i + 1]
        start = i + 2
        end = start + length
        if end > len(payload):
            raise NostrPublishError("truncated NIP-19 TLV value")
        items.append((typ, payload[start:end]))
        i = end
    return items


def encode_nevent(
    event_id_hex: str,
    relays: Sequence[str] | None = None,
    author_hex: str | None = None,
    kind: int | None = None,
) -> str:
    """Encode a NIP-19 ``nevent1...`` pointer.

    TLV: type 0 = 32-byte event id, type 1 = relay (repeatable),
    type 2 = 32-byte author, type 3 = 4-byte big-endian kind.
    """
    payload = _tlv(_TLV_SPECIAL, bytes.fromhex(_hex64(event_id_hex, field="event_id_hex")))
    if relays:
        for relay in relays:
            payload += _tlv(_TLV_RELAY, str(relay).encode("ascii"))
    if author_hex is not None:
        payload += _tlv(_TLV_AUTHOR, bytes.fromhex(_hex64(author_hex, field="author_hex")))
    if kind is not None:
        payload += _tlv(_TLV_KIND, int(kind).to_bytes(4, "big"))
    return _bech32_tlv("nevent", payload)


def encode_naddr(
    identifier: str,
    pubkey_hex: str,
    kind: int = KIND_LONG_FORM,
    relays: Sequence[str] | None = None,
) -> str:
    """Encode a NIP-19 ``naddr1...`` pointer for an addressable event.

    TLV: type 0 = ``d`` identifier (utf-8), type 1 = relay (repeatable),
    type 2 = 32-byte author (required), type 3 = 4-byte big-endian kind.
    """
    payload = _tlv(_TLV_SPECIAL, identifier.encode("utf-8"))
    if relays:
        for relay in relays:
            payload += _tlv(_TLV_RELAY, str(relay).encode("ascii"))
    payload += _tlv(_TLV_AUTHOR, bytes.fromhex(_hex64(pubkey_hex, field="pubkey_hex")))
    payload += _tlv(_TLV_KIND, int(kind).to_bytes(4, "big"))
    return _bech32_tlv("naddr", payload)


def decode_nevent(nevent: str) -> Nevent:
    """Decode a NIP-19 ``nevent1...`` pointer. Unknown TLV types are ignored."""
    event_id: str | None = None
    relays: list[str] = []
    author: str | None = None
    kind: int | None = None
    for typ, value in _parse_tlv(_decode_bech32_tlv(nevent, "nevent")):
        if typ == _TLV_SPECIAL:
            if len(value) != 32:
                raise NostrPublishError("nevent type 0 must be 32 bytes")
            event_id = value.hex()
        elif typ == _TLV_RELAY:
            relays.append(value.decode("ascii"))
        elif typ == _TLV_AUTHOR:
            if len(value) != 32:
                raise NostrPublishError("nevent type 2 must be 32 bytes")
            author = value.hex()
        elif typ == _TLV_KIND:
            if len(value) != 4:
                raise NostrPublishError("nevent type 3 must be 4 bytes")
            kind = int.from_bytes(value, "big")
    if event_id is None:
        raise NostrPublishError("nevent is missing type 0 event id")
    return Nevent(event_id=event_id, relays=tuple(relays), author=author, kind=kind)


def decode_naddr(naddr: str) -> Naddr:
    """Decode a NIP-19 ``naddr1...`` pointer. Unknown TLV types are ignored."""
    identifier: str | None = None
    relays: list[str] = []
    pubkey: str | None = None
    kind: int | None = None
    for typ, value in _parse_tlv(_decode_bech32_tlv(naddr, "naddr")):
        if typ == _TLV_SPECIAL:
            identifier = value.decode("utf-8")
        elif typ == _TLV_RELAY:
            relays.append(value.decode("ascii"))
        elif typ == _TLV_AUTHOR:
            if len(value) != 32:
                raise NostrPublishError("naddr type 2 must be 32 bytes")
            pubkey = value.hex()
        elif typ == _TLV_KIND:
            if len(value) != 4:
                raise NostrPublishError("naddr type 3 must be 4 bytes")
            kind = int.from_bytes(value, "big")
    if identifier is None:
        raise NostrPublishError("naddr is missing type 0 identifier")
    if pubkey is None:
        raise NostrPublishError("naddr is missing type 2 author")
    if kind is None:
        raise NostrPublishError("naddr is missing type 3 kind")
    return Naddr(identifier=identifier, pubkey=pubkey, kind=kind, relays=tuple(relays))


def _event_dict(event: Mapping[str, Any] | str) -> dict[str, Any]:
    if isinstance(event, str):
        try:
            parsed = json.loads(event)
        except json.JSONDecodeError as exc:
            raise NostrPublishError("event is not valid JSON") from exc
        event = parsed
    if not isinstance(event, Mapping):
        raise NostrPublishError("event must be a JSON object")
    return dict(event)


def _publish_one(relay_url: str, message: str, event_id: str, timeout_seconds: float) -> RelayResult:
    """Send one EVENT and wait for THIS event's NIP-20 OK. Never raises."""
    try:
        import websocket  # type: ignore[import-untyped]
    except ImportError:
        return RelayResult(
            relay=relay_url,
            ok=False,
            message="",
            error="websocket-client not installed. Install with: pip install tollbooth-dpyc[nostr]",
        )

    try:
        ws = websocket.create_connection(relay_url, timeout=timeout_seconds)
    except Exception as exc:  # noqa: BLE001 — a relay's failure is data
        return RelayResult(relay=relay_url, ok=False, message="", error=str(exc) or type(exc).__name__)

    try:
        ws.send(message)
        deadline = time.monotonic() + timeout_seconds
        last_frame = ""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                ws.settimeout(remaining)
                raw = ws.recv()
            except Exception as exc:  # noqa: BLE001 — timeout or closed socket
                if not last_frame:
                    last_frame = f"{type(exc).__name__}: {exc}"
                break
            last_frame = str(raw)
            try:
                frame = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(frame, list) or not frame:
                continue
            if frame[0] == "NOTICE":
                logger.info(
                    "Relay %s NOTICE while publishing %s: %s",
                    relay_url, event_id[:12] or "event", str(frame[1:])[:200],
                )
                continue
            if frame[0] == "OK" and len(frame) >= 3 and (not event_id or frame[1] == event_id):
                accepted = bool(frame[2])
                detail = str(frame[3]) if len(frame) > 3 else ""
                if accepted:
                    return RelayResult(relay=relay_url, ok=True, message=detail, error=None)
                return RelayResult(
                    relay=relay_url,
                    ok=False,
                    message=detail,
                    error=detail or "rejected",
                )
        detail = f"no OK for {event_id[:12] or 'event'} within {timeout_seconds}s"
        if last_frame:
            detail += f"; last frame: {last_frame[:160]}"
        return RelayResult(relay=relay_url, ok=False, message="", error=detail)
    except Exception as exc:  # noqa: BLE001
        return RelayResult(relay=relay_url, ok=False, message="", error=str(exc) or type(exc).__name__)
    finally:
        try:
            ws.close()
        except Exception:
            logger.debug("best-effort websocket close failed for %s", relay_url, exc_info=True)


def _publish_sync(
    event: Mapping[str, Any] | str,
    relays: Sequence[str],
    timeout_seconds: float,
) -> PublishReport:
    signed = _event_dict(event)
    event_id = str(signed.get("id") or "")
    relay_urls = [str(url).strip() for url in relays if str(url).strip()]
    if not relay_urls:
        return PublishReport(
            event_id=event_id,
            relays=(),
            succeeded_count=0,
            failed_count=0,
            any_ok=False,
        )

    message = json.dumps(["EVENT", signed])
    deadline = timeout_seconds + 1.0
    outcomes = fan_out(
        relay_urls,
        lambda url: _publish_one(url, message, event_id, timeout_seconds),
        deadline=deadline,
    )
    results: list[RelayResult] = []
    for outcome in outcomes:
        if outcome.ok and isinstance(outcome.value, RelayResult):
            results.append(outcome.value)
        else:
            results.append(
                RelayResult(
                    relay=outcome.relay,
                    ok=False,
                    message="",
                    error=outcome.error or "no answer",
                )
            )
    succeeded = sum(1 for item in results if item.ok)
    failed = len(results) - succeeded
    return PublishReport(
        event_id=event_id,
        relays=tuple(results),
        succeeded_count=succeeded,
        failed_count=failed,
        any_ok=succeeded > 0,
    )


async def publish_event(
    event: Mapping[str, Any] | str,
    relays: Sequence[str],
    timeout_seconds: float = DEFAULT_PUBLISH_TIMEOUT_SECONDS,
) -> PublishReport:
    """Fan a signed event out to every relay and collect NIP-20 OKs.

    Relays are contacted concurrently. A timeout or rejection on one relay
    is recorded on that relay's :class:`RelayResult` and does not abort the
    others. The hop off the event loop matches the rest of the wheel: relay
    I/O is synchronous ``websocket-client``.
    """
    return await asyncio.to_thread(_publish_sync, event, relays, timeout_seconds)
