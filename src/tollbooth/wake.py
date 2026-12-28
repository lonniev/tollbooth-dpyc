"""Nostr wake signals — "someone's waiting, wake up" without polling a database.

A Tollbooth service that would otherwise poll Neon for "is anyone waiting?"
publishes one stored, addressable kind-30078 event (NIP-78) signed by the
operator. Relays keep the latest event per ``(author, kind, d)``. A waiter
subscribes; the relay pushes the event. There is no fallback poll and no
second path: if the relays cannot carry the signal, the wake did not happen.

Event shape
-----------
- ``kind``: ``30078``
- ``tags``:
  - ``["d", topic]`` — ``topic`` is ``<service>:<key>``
    (e.g. ``beesknees:clock``, ``chartremotely:<agent_id>``)
  - ``["t", tag]`` — ``<service>-wake``, or an explicit ``tag``
  - ``["expiration", str(int(expires_at))]`` — NIP-40
  - optional ``["due", str(int(due_at))]``
- ``content``: empty, a short UTF-8 string, or compact JSON for a mapping

Kind 30078 ``content`` is public and unencrypted on the relays. A payload
holds only non-sensitive coordination metadata (e.g. ``{"reason": "quorum_due"}``),
never secrets or private patron data.

Signing reuses :mod:`tollbooth.nostr_publish`. Relay I/O reuses
``websocket-client``, :func:`tollbooth.relay_fanout.fan_out`, and
:func:`tollbooth.relay_registry.get_relays`. Install with
``pip install tollbooth-dpyc[nostr]``.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self
from urllib.parse import urlsplit

from tollbooth.nostr_publish import (
    DEFAULT_PUBLISH_TIMEOUT_SECONDS,
    NostrPublishError,
    PublishReport,
    _sign_event,
    publish_event,
)
from tollbooth.npub import npub_to_hex
from tollbooth.relay_fanout import fan_out

logger = logging.getLogger(__name__)

WAKE_KIND = 30078
"""NIP-78 application-specific data; parameterized-replaceable (NIP-33)."""

WAKE_PAYLOAD_MAX_BYTES = 4096
"""UTF-8 byte cap on wake ``content``. Wake events stay lightweight."""

DEFAULT_READ_TIMEOUT_SECONDS = 6.0
DEFAULT_READ_SETTLE_SECONDS = 1.5
DEFAULT_PING_INTERVAL_SECONDS = 20.0
DEFAULT_RECONNECT_MIN_SECONDS = 0.5
DEFAULT_RECONNECT_MAX_SECONDS = 30.0
DEFAULT_SEEN_LIMIT = 512
DEFAULT_CONNECT_TIMEOUT_SECONDS = 10.0

# relay.snort.social (memlay) advertises idle_timeout 10s and keeps events
# only in memory. relay_registry does not name it; the published list ranks
# it last. Long-lived wake subscriptions skip it unless the caller asked
# for that URL explicitly.
SHORT_IDLE_WAKE_HOSTS: frozenset[str] = frozenset({"relay.snort.social"})

_HEX64 = 64

OnWake = Callable[["WakeSignal"], Any]


class WakeError(ValueError):
    """A wake topic, key, payload, or relay argument is malformed."""


@dataclass(frozen=True, slots=True)
class WakeSignal:
    """A verified, unexpired wake event and its parsed payload.

    ``payload`` is ``None`` when ``content`` is empty, a ``dict`` when
    ``content`` is a JSON object, otherwise the raw ``content`` string.
    Kind 30078 content is public on the relays.
    """

    event: dict[str, Any]
    topic: str
    payload: dict[str, Any] | str | None
    expires_at: int
    due_at: int | None
    created_at: int
    event_id: str
    pubkey: str


def parse_wake_payload(event: Mapping[str, Any]) -> dict[str, Any] | str | None:
    """Decode a wake event's ``content``.

    Empty content is ``None``. A JSON object is returned as a ``dict``.
    Any other content is returned as the raw string. Kind 30078 content is
    public and unencrypted on the relays.
    """
    content = event.get("content", "")
    if content is None:
        return None
    if not isinstance(content, str):
        content = str(content)
    if content == "":
        return None
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return content
    if isinstance(parsed, dict):
        return parsed
    return content


def _hex64(value: str, *, field: str) -> str:
    if not isinstance(value, str) or len(value) != _HEX64:
        raise WakeError(f"{field} must be 64-character hex")
    try:
        int(value, 16)
    except ValueError as exc:
        raise WakeError(f"{field} must be 64-character hex") from exc
    return value.lower()


def pubkey_hex(value: str) -> str:
    """Return a 64-char hex pubkey from hex or ``npub1...``."""
    if not isinstance(value, str) or not value.strip():
        raise WakeError("operator pubkey is empty")
    text = value.strip()
    if text.startswith("npub1"):
        try:
            return _hex64(npub_to_hex(text), field="operator_pubkey")
        except ValueError as exc:
            raise WakeError(str(exc)) from exc
    return _hex64(text, field="operator_pubkey")


def _require_topic(topic: str) -> str:
    if not isinstance(topic, str) or not topic.strip():
        raise WakeError("wake topic is empty")
    return topic.strip()


def _wake_tag(topic: str, tag: str | None) -> str:
    if tag is not None:
        cleaned = str(tag).strip().lstrip("#")
        if not cleaned:
            raise WakeError("wake tag is empty")
        return cleaned
    prefix = topic.split(":", 1)[0].strip()
    if not prefix:
        raise WakeError("wake topic is empty")
    return f"{prefix}-wake"


def _unix(value: float, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WakeError(f"{field} must be a unix timestamp")
    if not math.isfinite(value):
        raise WakeError(f"{field} must be a unix timestamp")
    return int(value)


def encode_wake_payload(payload: Mapping[str, Any] | str | None) -> str:
    """Turn an optional payload into kind-30078 ``content``.

    ``None`` is the empty string. A mapping is compact JSON with sorted
    keys. A string is used as-is. Content longer than
    :data:`WAKE_PAYLOAD_MAX_BYTES` UTF-8 bytes raises ``ValueError``.

    Kind 30078 content is public and unencrypted on the relays, so a
    payload holds only non-sensitive coordination metadata.
    """
    if payload is None:
        content = ""
    elif isinstance(payload, str):
        content = payload
    elif isinstance(payload, Mapping):
        try:
            content = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise WakeError(f"wake payload is not JSON-serializable: {exc}") from exc
    else:
        raise WakeError("wake payload must be a mapping, a string, or None")
    size = len(content.encode("utf-8"))
    if size > WAKE_PAYLOAD_MAX_BYTES:
        raise ValueError(
            f"wake payload is {size} bytes; the cap is {WAKE_PAYLOAD_MAX_BYTES} bytes"
        )
    return content


def _tag_value(tags: Any, name: str) -> str | None:
    if not isinstance(tags, list):
        return None
    for tag in tags:
        if isinstance(tag, list) and len(tag) >= 2 and tag[0] == name:
            value = tag[1]
            return value if isinstance(value, str) else str(value)
    return None


def _now(now: float | None) -> float:
    return time.time() if now is None else float(now)


def _relay_host(url: str) -> str:
    host = urlsplit(url).hostname
    return (host or "").lower()


def subscription_relays(relays: Sequence[str] | None = None) -> list[str]:
    """Relays fit for a long-lived wake subscription, primary first.

    When ``relays`` is omitted the DPYC registry set is used. Hosts in
    :data:`SHORT_IDLE_WAKE_HOSTS` (``relay.snort.social``: 10-second idle
    timeout, in-memory storage) are dropped. An explicit caller list is
    filtered the same way so a defaulted registry set cannot sneak a
    short-idle relay onto a subscriber.
    """
    if relays is None:
        from tollbooth.relay_registry import get_relays

        source = get_relays()
    else:
        source = [str(url).strip() for url in relays if str(url).strip()]
    chosen = [url for url in source if _relay_host(url) not in SHORT_IDLE_WAKE_HOSTS]
    return list(dict.fromkeys(chosen))


def _publish_relays(relays: Sequence[str] | None) -> list[str]:
    if relays is None:
        from tollbooth.relay_registry import get_relays

        return list(get_relays())
    return [str(url).strip() for url in relays if str(url).strip()]


def build_wake_event(
    nsec: str,
    topic: str,
    *,
    expires_at: float,
    due_at: float | None = None,
    created_at: int | None = None,
    tag: str | None = None,
    payload: Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Build and sign a kind-30078 wake event.

    ``nsec`` is ``nsec1...`` or 64-char hex. ``topic`` becomes the ``d``
    tag. ``payload`` defaults to ``None``, which produces ``content=""``.
    A mapping is stored as compact JSON; a string is stored as-is.

    Kind 30078 ``content`` is public and unencrypted on the relays.
    Payloads must hold only non-sensitive coordination metadata
    (e.g. ``{"reason": "quorum_due"}``), never secrets or private patron
    data. Content longer than :data:`WAKE_PAYLOAD_MAX_BYTES` UTF-8 bytes
    raises ``ValueError``.
    """
    topic = _require_topic(topic)
    expiration = _unix(expires_at, field="expires_at")
    tags: list[list[str]] = [
        ["d", topic],
        ["t", _wake_tag(topic, tag)],
        ["expiration", str(expiration)],
    ]
    if due_at is not None:
        tags.append(["due", str(_unix(due_at, field="due_at"))])
    content = encode_wake_payload(payload)
    try:
        return _sign_event(
            nsec,
            kind=WAKE_KIND,
            content=content,
            tags=tags,
            created_at=created_at,
        )
    except NostrPublishError as exc:
        raise WakeError(str(exc)) from exc


async def publish_wake(
    nsec: str,
    topic: str,
    *,
    expires_at: float,
    due_at: float | None = None,
    created_at: int | None = None,
    tag: str | None = None,
    payload: Mapping[str, Any] | str | None = None,
    relays: Sequence[str] | None = None,
    timeout_seconds: float = DEFAULT_PUBLISH_TIMEOUT_SECONDS,
) -> PublishReport:
    """Sign a wake event and fan it out to the relay set.

    ``relays`` defaults to :func:`tollbooth.relay_registry.get_relays`.
    One relay timing out or rejecting never aborts the others; the
    :class:`~tollbooth.nostr_publish.PublishReport` records each outcome.

    ``payload`` is encoded as in :func:`build_wake_event`. Kind 30078
    ``content`` is public and unencrypted on the relays.
    """
    event = build_wake_event(
        nsec,
        topic,
        expires_at=expires_at,
        due_at=due_at,
        created_at=created_at,
        tag=tag,
        payload=payload,
    )
    return await publish_event(event, _publish_relays(relays), timeout_seconds)


def _signature_verifies(event: Mapping[str, Any]) -> bool:
    from pynostr.event import Event  # type: ignore[import-untyped]

    try:
        parsed = Event.from_dict(dict(event))
        if parsed.id != event.get("id"):
            return False
        return bool(parsed.verify())
    except Exception:  # noqa: BLE001 — a malformed event is simply not ours
        return False


def verify_wake(
    event: Mapping[str, Any],
    *,
    operator_pubkey: str,
    topic: str,
    now: float | None = None,
    check_due: bool = True,
) -> WakeSignal | None:
    """Return a :class:`WakeSignal` when ``event`` is a live wake, else ``None``.

    Checks Schnorr signature and event id, ``kind == 30078``,
    ``pubkey == operator_pubkey`` (hex or npub), matching ``d`` tag,
    NIP-40 ``expiration > now``, and, when ``check_due`` is true and a
    ``due`` tag is present, ``due <= now``. A relay-served event that
    fails any check is ignored rather than raised: relays are untrusted.
    """
    if not isinstance(event, Mapping):
        return None
    try:
        expected_pubkey = pubkey_hex(operator_pubkey)
        expected_topic = _require_topic(topic)
    except WakeError:
        return None

    if event.get("kind") != WAKE_KIND:
        return None
    pubkey = event.get("pubkey")
    if not isinstance(pubkey, str) or pubkey.lower() != expected_pubkey:
        return None
    if not _signature_verifies(event):
        return None

    tags = event.get("tags")
    d_tag = _tag_value(tags, "d")
    if d_tag != expected_topic:
        return None

    expiration_raw = _tag_value(tags, "expiration")
    if expiration_raw is None:
        return None
    try:
        expires_at = int(expiration_raw)
    except (TypeError, ValueError):
        return None
    clock = _now(now)
    if expires_at <= clock:
        return None

    due_raw = _tag_value(tags, "due")
    due_at: int | None = None
    if due_raw is not None:
        try:
            due_at = int(due_raw)
        except (TypeError, ValueError):
            return None
        if check_due and due_at > clock:
            return None

    event_id = event.get("id")
    created_at = event.get("created_at")
    if not isinstance(event_id, str) or not isinstance(created_at, int):
        return None

    signed = dict(event)
    return WakeSignal(
        event=signed,
        topic=expected_topic,
        payload=parse_wake_payload(signed),
        expires_at=expires_at,
        due_at=due_at,
        created_at=created_at,
        event_id=event_id,
        pubkey=expected_pubkey,
    )


def _read_filter(pubkey: str, topic: str) -> dict[str, Any]:
    return {
        "kinds": [WAKE_KIND],
        "authors": [pubkey],
        "#d": [topic],
        "limit": 1,
    }


def _read_one(relay_url: str, sub_filter: dict[str, Any], timeout: float) -> list[dict[str, Any]]:
    """Subscribe to one relay and collect EVENT frames until EOSE."""
    try:
        import websocket  # type: ignore[import-untyped]
    except ImportError as exc:
        raise WakeError(
            "websocket-client not installed. Install with: pip install tollbooth-dpyc[nostr]"
        ) from exc

    deadline = time.monotonic() + timeout
    ws = websocket.create_connection(relay_url, timeout=timeout)
    found: list[dict[str, Any]] = []
    sub_id = f"wake-read-{uuid.uuid4().hex[:12]}"
    try:
        ws.send(json.dumps(["REQ", sub_id, sub_filter]))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            ws.settimeout(remaining)
            try:
                raw = ws.recv()
            except Exception:  # noqa: BLE001 — timeout or closed socket ends this relay
                break
            try:
                frame = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(frame, list) or not frame:
                continue
            kind = frame[0]
            if kind in ("EOSE", "CLOSED") and len(frame) >= 2 and frame[1] == sub_id:
                break
            if kind == "EVENT" and len(frame) >= 3 and frame[1] == sub_id:
                event = frame[2]
                if isinstance(event, dict):
                    found.append(event)
        try:
            ws.send(json.dumps(["CLOSE", sub_id]))
        except Exception:
            logger.debug("best-effort CLOSE failed for %s", relay_url, exc_info=True)
    finally:
        try:
            ws.close()
        except Exception:
            logger.debug("best-effort websocket close failed for %s", relay_url, exc_info=True)
    return found


async def read_wake(
    operator_pubkey: str,
    topic: str,
    *,
    relays: Sequence[str] | None = None,
    timeout: float = DEFAULT_READ_TIMEOUT_SECONDS,
    now: float | None = None,
    check_due: bool = False,
) -> WakeSignal | None:
    """Return the newest valid unexpired wake across relays, or ``None``.

    Queries ``kinds=[30078], authors=[pubkey_hex], #d=[topic], limit=1``.
    Candidates are verified; the newest ``created_at`` wins. ``check_due``
    defaults to false so a stored wake whose ``due`` is still in the
    future is readable; pass ``check_due=True`` to require ``due <= now``.
    """
    author = pubkey_hex(operator_pubkey)
    topic = _require_topic(topic)
    relay_urls = _publish_relays(relays)
    if not relay_urls:
        return None

    sub_filter = _read_filter(author, topic)
    deadline = float(timeout)
    outcomes = await asyncio.to_thread(
        fan_out,
        relay_urls,
        lambda url: _read_one(url, sub_filter, deadline),
        deadline=deadline + 1.0,
        settle=DEFAULT_READ_SETTLE_SECONDS,
        accept=lambda events: bool(events),
    )

    newest: WakeSignal | None = None
    clock = _now(now)
    for outcome in outcomes:
        if not outcome.ok or not isinstance(outcome.value, list):
            continue
        for event in outcome.value:
            signal = verify_wake(
                event,
                operator_pubkey=author,
                topic=topic,
                now=clock,
                check_due=check_due,
            )
            if signal is None:
                continue
            if (
                newest is None
                or signal.created_at > newest.created_at
                or (
                    signal.created_at == newest.created_at
                    and signal.event_id > newest.event_id
                )
            ):
                newest = signal
    return newest


class _SeenIds:
    """Bounded set of event ids so one wake never fires twice."""

    def __init__(self, limit: int) -> None:
        self._limit = max(1, int(limit))
        self._ids: OrderedDict[str, None] = OrderedDict()
        self._lock = threading.Lock()

    def add_if_new(self, event_id: str) -> bool:
        with self._lock:
            if event_id in self._ids:
                self._ids.move_to_end(event_id)
                return False
            self._ids[event_id] = None
            while len(self._ids) > self._limit:
                self._ids.popitem(last=False)
            return True

    def __contains__(self, event_id: str) -> bool:
        with self._lock:
            return event_id in self._ids


class WakeListener:
    """Long-lived subscriber for one operator pubkey and wake topic.

    Keeps one WebSocket per relay, pings idle sockets, and reconnects
    with exponential backoff. On every connect and reconnect it
    subscribes with ``limit: 1`` so a wake published during a brief
    disconnect is picked up once. ``on_wake`` fires only for a verified,
    unexpired, unseen event — never merely because a relay reconnected.

    ``on_wake`` may be sync or async and receives a :class:`WakeSignal`
    (including the parsed payload). Use :meth:`start` / :meth:`stop` or
    ``async with``.
    """

    def __init__(
        self,
        operator_pubkey: str,
        topic: str,
        on_wake: OnWake,
        *,
        relays: Sequence[str] | None = None,
        ping_interval: float = DEFAULT_PING_INTERVAL_SECONDS,
        reconnect_min: float = DEFAULT_RECONNECT_MIN_SECONDS,
        reconnect_max: float = DEFAULT_RECONNECT_MAX_SECONDS,
        seen_limit: int = DEFAULT_SEEN_LIMIT,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT_SECONDS,
        check_due: bool = True,
        now: Callable[[], float] | None = None,
    ) -> None:
        self.operator_pubkey = pubkey_hex(operator_pubkey)
        self.topic = _require_topic(topic)
        self.on_wake = on_wake
        if relays is None:
            self.relays = subscription_relays()
        else:
            self.relays = [str(url).strip() for url in relays if str(url).strip()]
        self.ping_interval = float(ping_interval)
        self.reconnect_min = float(reconnect_min)
        self.reconnect_max = float(reconnect_max)
        self.connect_timeout = float(connect_timeout)
        self.check_due = bool(check_due)
        self._now = now or time.time
        self._seen = _SeenIds(seen_limit)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[WakeSignal | None] | None = None
        self._drain_task: asyncio.Task[None] | None = None
        self._started = False
        self._pending_due: dict[str, WakeSignal] = {}

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    async def start(self) -> None:
        """Open relay subscriptions and begin delivering wakes."""
        if self._started:
            return
        if not self.relays:
            raise WakeError("WakeListener needs at least one relay")
        try:
            import websocket  # type: ignore[import-untyped]  # noqa: F401
        except ImportError as exc:
            raise WakeError(
                "websocket-client not installed. Install with: pip install tollbooth-dpyc[nostr]"
            ) from exc

        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue()
        self._stop.clear()
        self._started = True
        self._drain_task = asyncio.create_task(self._drain(), name="wake-drain")
        for url in self.relays:
            thread = threading.Thread(
                target=self._run_relay,
                args=(url,),
                name=f"wake-listen-{_relay_host(url) or 'relay'}",
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)

    async def stop(self) -> None:
        """Close subscriptions and wait for worker threads to exit."""
        if not self._started:
            return
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=self.connect_timeout + 1.0)
        self._threads.clear()
        if self._queue is not None:
            await self._queue.put(None)
        if self._drain_task is not None:
            try:
                await asyncio.wait_for(self._drain_task, timeout=5.0)
            except (TimeoutError, asyncio.CancelledError):
                self._drain_task.cancel()
        self._drain_task = None
        self._queue = None
        self._started = False
        self._pending_due.clear()

    def _clock(self) -> float:
        return float(self._now())

    def _enqueue(self, signal: WakeSignal) -> None:
        loop = self._loop
        queue = self._queue
        if loop is None or queue is None:
            return
        loop.call_soon_threadsafe(queue.put_nowait, signal)

    def _consider(self, event: Mapping[str, Any]) -> None:
        loop = self._loop
        if loop is None:
            return
        loop.call_soon_threadsafe(self._consider_on_loop, dict(event))

    def _consider_on_loop(self, event: dict[str, Any]) -> None:
        signal = verify_wake(
            event,
            operator_pubkey=self.operator_pubkey,
            topic=self.topic,
            now=self._clock(),
            check_due=False,
        )
        if signal is None:
            return
        if signal.event_id in self._seen:
            return
        clock = self._clock()
        if self.check_due and signal.due_at is not None and signal.due_at > clock:
            self._pending_due[signal.event_id] = signal
            self._schedule_due(signal, max(0.0, signal.due_at - clock))
            return
        if not self._seen.add_if_new(signal.event_id):
            return
        self._pending_due.pop(signal.event_id, None)
        self._enqueue(signal)

    def _schedule_due(self, signal: WakeSignal, delay: float) -> None:
        loop = self._loop
        if loop is None:
            return
        loop.call_later(delay, self._fire_due, signal.event_id)

    def _fire_due(self, event_id: str) -> None:
        signal = self._pending_due.get(event_id)
        if signal is None or self._stop.is_set():
            return
        clock = self._clock()
        verified = verify_wake(
            signal.event,
            operator_pubkey=self.operator_pubkey,
            topic=self.topic,
            now=clock,
            check_due=False,
        )
        if verified is None:
            self._pending_due.pop(event_id, None)
            return
        if self.check_due and verified.due_at is not None and verified.due_at > clock:
            self._schedule_due(verified, max(0.05, verified.due_at - clock))
            return
        self._pending_due.pop(event_id, None)
        if not self._seen.add_if_new(verified.event_id):
            return
        self._enqueue(verified)

    async def _drain(self) -> None:
        queue = self._queue
        if queue is None:
            return
        while True:
            item = await queue.get()
            if item is None:
                break
            try:
                result = self.on_wake(item)
                if inspect.isawaitable(result):
                    await result
            except Exception:
                logger.exception("wake callback failed for %s", item.event_id[:12])

    def _run_relay(self, relay_url: str) -> None:
        backoff = self.reconnect_min
        while not self._stop.is_set():
            try:
                self._session(relay_url)
                backoff = self.reconnect_min
            except Exception as exc:  # noqa: BLE001 — a relay drop is weather
                logger.debug("wake listener lost %s: %s", relay_url, exc)
            if self._stop.wait(backoff):
                break
            backoff = min(self.reconnect_max, max(self.reconnect_min, backoff * 2))

    def _session(self, relay_url: str) -> None:
        import websocket  # type: ignore[import-untyped]

        ws = websocket.create_connection(relay_url, timeout=self.connect_timeout)
        sub_id = f"wake-{uuid.uuid4().hex[:12]}"
        try:
            ws.send(json.dumps(["REQ", sub_id, _read_filter(self.operator_pubkey, self.topic)]))
            last_ping = time.monotonic()
            recv_timeout = min(1.0, max(0.1, self.ping_interval / 2))
            while not self._stop.is_set():
                now_mono = time.monotonic()
                if now_mono - last_ping >= self.ping_interval:
                    ws.ping()
                    last_ping = now_mono
                ws.settimeout(recv_timeout)
                try:
                    raw = ws.recv()
                except websocket.WebSocketTimeoutException:
                    continue
                except Exception:  # noqa: BLE001 — a dropped socket ends this session
                    break
                if raw is None:
                    break
                try:
                    frame = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(frame, list) or not frame:
                    continue
                kind = frame[0]
                if kind == "EVENT" and len(frame) >= 3 and frame[1] == sub_id:
                    event = frame[2]
                    if isinstance(event, dict):
                        self._consider(event)
                elif kind == "CLOSED" and len(frame) >= 2 and frame[1] == sub_id:
                    break
        finally:
            try:
                ws.close()
            except Exception:
                logger.debug("best-effort websocket close failed for %s", relay_url, exc_info=True)


__all__ = [
    "DEFAULT_PING_INTERVAL_SECONDS",
    "DEFAULT_READ_TIMEOUT_SECONDS",
    "SHORT_IDLE_WAKE_HOSTS",
    "WAKE_KIND",
    "WAKE_PAYLOAD_MAX_BYTES",
    "OnWake",
    "WakeError",
    "WakeListener",
    "WakeSignal",
    "build_wake_event",
    "encode_wake_payload",
    "parse_wake_payload",
    "pubkey_hex",
    "publish_wake",
    "read_wake",
    "subscription_relays",
    "verify_wake",
]
