"""Nostr DM credential exchange — the Secure Courier Service.

Out-of-band credential delivery via NIP-44 (or NIP-04 fallback) encrypted
Nostr DMs.  Patrons send credentials from their Nostr client to the MCP
operator's npub; the operator picks them up, validates, stores, and
destroys the relay copy.

Two-tool operator interface:

    exchange = NostrCredentialExchange(nsec, relays, templates)

    # Tool 1: Send welcome DM to patron (they just reply)
    await exchange.open_channel("x", recipient_npub="npub1user...")

    # Tool 2: Pick up the sealed pouch
    await exchange.receive("npub1user...")

Dependencies are optional — install with ``pip install tollbooth-dpyc[nostr]``.

Reference: https://github.com/nostr-protocol/nips/blob/master/44.md (NIP-44)
           https://github.com/nostr-protocol/nips/blob/master/04.md (NIP-04)
           https://github.com/nostr-protocol/nips/blob/master/09.md (NIP-09)
           https://github.com/nostr-protocol/nips/blob/master/01.md (NIP-01 kind 0)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote, urlencode

from tollbooth.constants import ErrorCode
from tollbooth.credential_templates import (
    CredentialTemplate,
    FieldSpec,
    TemplateValidationError,
    render_delimited_instructions,
    validate_payload,
)
from tollbooth.credential_vault_backend import CredentialVaultBackend
from tollbooth.npub import npub_to_hex
from tollbooth.relay_info import relay_refusal
from tollbooth.relay_reports import note_relay_failure

logger = logging.getLogger(__name__)

# Optional imports — graceful degradation
try:
    from pynostr.event import Event  # type: ignore[import-untyped]
    from pynostr.key import PrivateKey, PublicKey  # type: ignore[import-untyped]

    _HAS_PYNOSTR = True
except ImportError:
    _HAS_PYNOSTR = False

try:
    from websocket import create_connection  # type: ignore[import-untyped]

    _HAS_WEBSOCKET = True
except ImportError:
    _HAS_WEBSOCKET = False

try:
    from tollbooth.nip44 import decrypt as _nip44_decrypt
    from tollbooth.nip44 import encrypt as _nip44_encrypt

    _HAS_NIP44 = True
except ImportError:
    _HAS_NIP44 = False

try:
    from tollbooth.nip04 import decrypt as _nip04_decrypt

    _HAS_NIP04 = True
except ImportError:
    _HAS_NIP04 = False


# Nostr event kinds
_KIND_METADATA = 0  # NIP-01 kind 0 (user metadata / profile)
_KIND_ENCRYPTED_DM = 4  # NIP-04 legacy DMs
_KIND_GIFT_WRAP = 1059  # NIP-17/NIP-59 gift-wrapped DMs
_KIND_SEAL = 13  # NIP-59 seal (inner layer of gift wrap)
_KIND_PRIVATE_DM = 14  # NIP-17 private DM (innermost content)
_KIND_DELETION = 5  # NIP-09 event deletion

# How far ahead of our clock a DM's own timestamp may run and still count.
_CLOCK_SKEW_SECONDS = 300

# Other Nostr clients follow NIP-59 and backdate their gift wraps up to 48
# hours, so a read for gift wraps reaches back this far. Ours carry the real
# time: an ephemeral relay drops a backdated event as old before the
# recipient fetches it, and the NIP-04 copy sent beside it shows the real
# time anyway, so backdating would hide nothing.
_PEER_WRAP_BACKDATE_SECONDS = 2 * 24 * 60 * 60


# Anti-replay nonce slug — memorable adjective-noun-number phrases
_ADJECTIVES = [
    "amber", "bold", "calm", "dark", "eager", "faint", "glad", "hazy",
    "iron", "jade", "keen", "live", "mild", "neat", "opal", "pale",
    "quick", "rare", "soft", "true", "ultra", "vivid", "warm", "zinc",
]
_NOUNS = [
    "arrow", "blade", "cloud", "dusk", "eagle", "flame", "grove", "hawk",
    "iris", "jewel", "knot", "lake", "mesa", "nest", "orbit", "peak",
    "quill", "reef", "spark", "tide", "vale", "wave", "yarn", "zero",
]


def _generate_nonce() -> str:
    """Generate a memorable anti-replay phrase like ``bold-hawk-42``."""
    adj = random.choice(_ADJECTIVES)
    noun = random.choice(_NOUNS)
    num = random.randint(10, 99)
    return f"{adj}-{noun}-{num}"


# @@@ delimiter extraction — mobile-friendly credential format
# Tempered greedy: match any non-@ char, or @ not followed by @@.
# [^@] matches newlines naturally (no DOTALL needed), so this handles
# line-wrapped values from mobile Nostr clients without bleeding across
# adjacent @@@ delimiters.
# A key starts only where a word starts. Without (?<!\w) a stranger's long
# run of letters with no "=" is retried from every position: 40 KB of reply
# took 8 s of the event loop. With it the parse is linear (under 1 ms).
_DELIMITED_FIELD = re.compile(r"(?<!\w)(\w+)\s*=\s*@@@((?:[^@]|@(?!@@))*)@@@")


class DuplicateFieldError(ValueError):
    """A reply names the same ``key = @@@value@@@`` field more than once.

    A reply holds each field once. A second copy would decide which value
    counts by its position, so the reply is refused instead.
    """

    def __init__(self, keys: list[str]) -> None:
        self.keys = keys
        super().__init__(f"field(s) given more than once: {', '.join(keys)}")


def _parse_delimited_credentials(text: str) -> dict[str, str] | None:
    """Extract ``key = @@@value@@@`` pairs from *text*.

    Returns a dict of field→value mappings, or ``None`` if no @@@ patterns
    were found (indicating the message doesn't contain credentials).
    Raises :class:`DuplicateFieldError` when a field appears twice.
    """
    matches = _DELIMITED_FIELD.findall(text)
    if not matches:
        return None
    fields: dict[str, str] = {}
    repeated: list[str] = []
    for key, value in matches:
        name = key.strip()
        if name in fields and name not in repeated:
            repeated.append(name)
        # Strip newlines that mobile clients may inject; keep intentional spaces
        fields[name] = re.sub(r"\r?\n", "", value).strip()
    if repeated:
        raise DuplicateFieldError(repeated)
    return fields


def _json_reply_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook`` that refuses a key given twice, as ``@@@`` does."""
    seen: dict[str, Any] = {}
    repeated: list[str] = []
    for key, value in pairs:
        if key in seen and key not in repeated:
            repeated.append(key)
        seen[key] = value
    if repeated:
        raise DuplicateFieldError(repeated)
    return seen


def _parse_reply(text: str) -> dict[str, str] | None:
    """Read a courier reply: a JSON object, or ``key = @@@value@@@`` lines.

    A form client replies with a JSON object of string values, which keeps
    newlines and quotes intact. A plain-text client replies with ``@@@``
    lines. Returns ``None`` when the reply holds no fields. A JSON object with
    a non-string value holds no usable fields and also returns ``None``.
    Raises :class:`DuplicateFieldError` when a field appears twice.
    """
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped, object_pairs_hook=_json_reply_object)
        except json.JSONDecodeError:
            return _parse_delimited_credentials(text)
        if not isinstance(obj, dict) or not obj:
            return None
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in obj.items()):
            return None
        return {k: v.strip() for k, v in obj.items()}
    return _parse_delimited_credentials(text)


def _rumor_id(rumor: dict[str, Any]) -> str:
    """NIP-01 event id of an unsigned NIP-17 rumor (NIP-59 rumors carry one).

    A reply quotes it in its ``e`` tag to say which request it answers.
    """
    serial = json.dumps(
        [0, rumor["pubkey"], rumor["created_at"], rumor["kind"],
         rumor["tags"], rumor["content"]],
        separators=(",", ":"), ensure_ascii=False,
    )
    return hashlib.sha256(serial.encode()).hexdigest()


# Caller-supplied text that an operator-signed DM quotes (verify_at, reason,
# origin) is cut to this many characters.
_QUOTED_TEXT_LIMIT = 1000


def _quoted_text(value: str | None) -> str | None:
    """Make caller-supplied text safe to quote in a courier DM.

    The text becomes one line with no ``@@@``. A newline could fake a section
    of the DM, and ``@@@`` could add a reply field the patron never chose.
    Control characters go, and the text is cut to ``_QUOTED_TEXT_LIMIT``.
    """
    if value is None:
        return None
    text = "".join(ch if ch.isprintable() else " " for ch in value)
    text = " ".join(text.split())
    text = re.sub(r"@{2,}", "@", text)
    if len(text) > _QUOTED_TEXT_LIMIT:
        text = text[: _QUOTED_TEXT_LIMIT - 1].rstrip() + "…"
    return text or None


@dataclass
class NostrProfile:
    """Nostr kind 0 profile metadata for the operator's npub.

    Published so patrons see a friendly name and avatar in their
    Nostr client instead of a raw npub string.
    """

    name: str
    display_name: str | None = None
    about: str | None = None
    picture: str | None = None
    nip05: str | None = None
    banner: str | None = None
    website: str | None = None
    lud16: str | None = None  # Lightning address
    extra: dict[str, str] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, str]:
        """Serialize to the NIP-01 kind 0 content dict."""
        meta: dict[str, str] = {"name": self.name}
        if self.display_name:
            meta["display_name"] = self.display_name
        if self.about:
            meta["about"] = self.about
        if self.picture:
            meta["picture"] = self.picture
        if self.nip05:
            meta["nip05"] = self.nip05
        if self.banner:
            meta["banner"] = self.banner
        if self.website:
            meta["website"] = self.website
        if self.lud16:
            meta["lud16"] = self.lud16
        meta.update(self.extra)
        return meta

# Default freshness window (seconds) — how long the operator remembers a pending
# courier channel (npub-proof challenge or credential handoff) after sending the
# DM. These are human-in-the-loop replies: a person has to notice the DM, match a
# code, and sign a reply — often not at a keyboard the instant it arrives. 15
# minutes forced a scramble (and, against a background worker's ~30-min tick,
# structurally missed the window). One hour lets the parties wait for ordinary
# human responsiveness without hurrying. The reply itself is never timestamp-gated
# (see tools/proof.py); this only bounds how long the challenge stays claimable.
_DEFAULT_FRESHNESS = 3600  # 1 hour
_DEFAULT_SUBSCRIBE_TIMEOUT = 10
# How long to wait for a relay's OK on an event we just published.
_PUBLISH_ACK_TIMEOUT = 10

# How long a relay's "will you serve DM subscriptions back?" verdict stays
# good for. A relay's read policy changes on redeploys, not on requests, so
# re-probing per channel would be pure latency; ten minutes bounds how long a
# newly-broken relay can keep being pinned as a rendezvous.
_DM_READ_PROBE_TTL = 600.0

#: How long a courier request DM stays on the relays (NIP-40). The same hour as
#: ``_DEFAULT_FRESHNESS``, the nonce's lifetime: a
#: person has to notice the DM, match a code and answer it, and a DM that left
#: the relays while its nonce was still valid made the request unanswerable
#: and the courier link say "expired" after ten minutes.
DM_EXPIRES_IN = _DEFAULT_FRESHNESS
#: How long a DM that is not a courier exchange stays on the relays (NIP-40)
#: unless the sender says otherwise: a success or NACK note, a confirmation, a
#: dedup marker such as the low-balance reminder (which looks back ten minutes,
#: see ``runtime._dun_self_low_cert_balance``). Courier exchanges pass
#: ``expires_in=DM_EXPIRES_IN`` explicitly.
OTHER_DM_EXPIRES_IN = 600
#: The longest a sender may keep a DM on the relays.
DM_EXPIRES_IN_MAX = 30 * 86400

#: The Courier web client: a static page that finds one courier request on its
#: rendezvous relay and answers it in the browser, signing with the patron's own
#: key. ``open_channel`` links to it; a deployment may point elsewhere.
ENV_COURIER_WEB_URL = "TOLLBOOTH_COURIER_WEB_URL"
DEFAULT_COURIER_WEB_URL = "https://courier.tollbooth-dpyc.com"
#: Version of the link's fragment format, so the page can read older links.
COURIER_URL_VERSION = "1"


def courier_url(
    *,
    relay: str,
    nonce: str,
    operator_npub: str,
    recipient_npub: str,
    service: str,
    expires_at: int,
) -> str:
    """The Courier web client's link to one open request.

    Every field rides in the URL fragment, which a browser never sends to a
    server, so no web log records who was asked for what. The fields are hints
    for finding the request: the rendezvous relay, the nonce, the operator and
    patron npubs, the service, and when the request stops being answerable.
    The page trusts only the DM it decrypts and the attestation it verifies.
    No secret, template field or reply value belongs in this link.
    """
    base = os.environ.get(ENV_COURIER_WEB_URL) or DEFAULT_COURIER_WEB_URL
    base = base.strip().split("#", 1)[0].rstrip("/")
    fragment = urlencode(
        {
            "v": COURIER_URL_VERSION,
            "relay": relay,
            "nonce": nonce,
            "op": operator_npub,
            "to": recipient_npub,
            "svc": service,
            "exp": str(expires_at),
        },
        quote_via=quote,
        safe="",
    )
    return f"{base}/#{fragment}"


@dataclass(frozen=True)
class OpenRequest:
    """A courier request that can still be answered.

    A request is answerable until its DM leaves the relays (``DM_EXPIRES_IN``
    after it was sent) or its nonce expires, whichever comes first: the same
    window ``courier_url`` puts in its link.
    """

    nonce: str
    rendezvous_relay: str
    expiry: float
    opened_at: float
    bound_to: str

    @property
    def answerable_until(self) -> float:
        return min(self.expiry, self.opened_at + DM_EXPIRES_IN)

    def seconds_left(self, now: float) -> int:
        return max(0, math.ceil(self.answerable_until - now))


# NACK copy sent to the sender of a popped courier DM whose anti-replay
# token did NOT match the open channel. Deliberately does NOT reveal the
# expected nonce phrase — telling an unknown sender the token they should
# have used would defeat the anti-replay guarantee.
def _repeated_field_nack(keys: list[str]) -> str:
    """The NACK for a reply that gives a field more than once."""
    return (
        "Your message was popped from the courier queue and removed: it gives "
        f"{', '.join(keys)} more than once. Resend your reply with each field "
        "once, using the @@@ format from the welcome message."
    )


_NACK_TOKEN = (
    "Your message was popped from the courier queue, but its session "
    "phrase didn't match an open request on this channel, so it has been "
    "removed. Ask the service for the correct session phrase, then resend "
    "your reply using the @@@ format from the welcome message."
)

# Cap on how many NACK DMs a single drain will send, so a flood of junk
# DMs from one sender can't be amplified into a flood of outbound replies.
# Beyond the cap, mismatched DMs are still popped + NIP-09 deleted silently.
_MAX_NACKS_PER_DRAIN = 5

# Patron-actionable prose for each courier-resolution failure. Keyed by the
# ErrorCode the resolver returns; the agent branches on error_code, the human
# reads the message. ``{request_tool}`` is filled per flow (the proof flow
# names request_npub_proof, credential flows name request_*credentials*) so
# the recovery hint always points at the tool that actually opens THIS channel.
_COURIER_RESOLVE_ERRORS = {
    ErrorCode.COURIER_NO_PENDING_RECORD: (
        "No open courier channel for this npub. Call {request_tool} first, "
        "then retrieve with the nonce it returns."
    ),
    ErrorCode.COURIER_NONCE_MISMATCH: (
        "The supplied session phrase does not match the open channel for this "
        "npub. Use the exact nonce returned by {request_tool}, or open a "
        "fresh channel."
    ),
    ErrorCode.COURIER_TOKEN_EXPIRED: (
        "This courier channel's freshness window has elapsed. Call "
        "{request_tool} again for a fresh session phrase."
    ),
    ErrorCode.COURIER_NO_PINNED_RELAY: (
        "The open channel has no pinned rendezvous relay on record, so there "
        "is no single relay to drain. Call {request_tool} for a fresh channel."
    ),
    ErrorCode.COURIER_RELAY_UNREACHABLE: (
        "The pinned rendezvous relay did not answer, so nothing could be "
        "drained and we cannot tell whether a reply is waiting there. This is "
        "the relay's problem, not yours — do not re-send. Call {request_tool} "
        "for a fresh channel, which will pin a relay that is currently up."
    ),
    ErrorCode.COURIER_SELF_DM_DELIVERY_KEY_MISSING: (
        "This self-DM courier channel's one-time delivery key could not be "
        "restored from memory or the vault, so the pinned relay cannot be "
        "drained for the reply. Call {request_tool} to open a fresh courier "
        "channel."
    ),
}


def _courier_resolve_error(error_code: str, request_tool: str) -> str:
    """Format the patron-facing resolve-error prose for the given flow.

    ``request_tool`` is the request tool that opens this kind of channel
    (request_credential_channel / request_patron_credentials /
    request_npub_proof) so the recovery hint names the right one.
    """
    template = _COURIER_RESOLVE_ERRORS.get(
        error_code, "Could not resolve the courier channel.",
    )
    return template.replace("{request_tool}", request_tool)


_SIGNED_EVENT_FIELDS = ("id", "pubkey", "created_at", "kind", "tags", "content", "sig")


def _verify_signed_layer(event: dict[str, Any], label: str) -> str:
    """Verify a Nostr event's Schnorr signature and return the id it covers.

    ``event`` may carry courier bookkeeping keys (``_relay`` …); only the
    seven protocol fields are fed to the verifier. The id is recomputed from
    the signed fields — that, not whatever ``event["id"]`` says, is the event
    the signature attests, so it is what a proof grant records. A DM whose
    signed layer does not verify is malformed, whatever it decrypts to.
    """
    if not _HAS_PYNOSTR:
        raise CourierValidationError(
            f"Cannot verify the {label} signature: pynostr is not installed."
        )
    try:
        signed = Event.from_dict({k: event[k] for k in _SIGNED_EVENT_FIELDS})
        ok = signed.verify()
    except Exception as exc:
        raise CourierValidationError(f"{label} signature is malformed: {exc}") from exc
    if not ok:
        raise CourierValidationError(f"{label} signature does not verify.")
    return str(signed.id)


def _hex_to_npub(hex_pubkey: str) -> str:
    """Convert 32-byte hex pubkey to npub bech32."""
    if not _HAS_PYNOSTR:
        raise RuntimeError("pynostr required for npub conversion")
    return PublicKey(bytes.fromhex(hex_pubkey)).bech32()


class CourierError(Exception):
    """Base error for credential exchange operations."""


class CourierNotReady(CourierError):
    """Raised when dependencies are missing or exchange is not configured."""


class CourierTimeout(CourierError):
    """Raised when no matching DM is found within the freshness window."""


class CourierValidationError(CourierError):
    """Raised when credential payload fails template validation."""


class CourierChannelBusy(CourierError):
    """A request for this (npub, service) is still open, and the caller is not
    the one it is bound to.

    Opening a channel replaces any one pending for the same npub and service,
    and anyone may ask. So a request is never replaced while it can still be
    answered: a stranger cannot strand a patron's reply, and the patron gets
    one challenge DM at a time. ``retry_after`` is how long until the open
    request can no longer be answered.
    """

    def __init__(self, retry_after: int) -> None:
        super().__init__(
            f"A request for this npub is still open. Use the session phrase "
            f"that request returned, or ask again in {retry_after}s."
        )
        self.retry_after = retry_after

    def to_response(self) -> dict[str, Any]:
        from tollbooth.constants import ErrorCode
        return {
            "success": False,
            "error_code": ErrorCode.COURIER_CHANNEL_BUSY,
            "error": str(self),
            "retry_after_seconds": self.retry_after,
        }


class CourierUnreachableError(CourierError):
    """Raised when no configured relay accepted the challenge publish.

    Surfaces as a lifecycle state to the caller: the courier exhausted
    every candidate relay without a successful publish, so no rendezvous
    could be pinned and the responder has nowhere to reply. The caller
    should re-issue request_credential_channel / request_npub_proof
    after checking relay connectivity.
    """


class NostrCredentialExchange:
    """Secure Courier Service — out-of-band credential delivery via Nostr.

    Operators instantiate with their nsec, relay list, and credential
    templates.  Exposes two async methods for the MCP tool layer:
    ``open_channel()`` and ``receive()``.

    All relay I/O runs in background threads (sync websocket-client)
    to avoid blocking the async MCP event loop.
    """

    def __init__(
        self,
        nsec: str,
        relays: list[str],
        templates: dict[str, CredentialTemplate],
        *,
        freshness_window: int = _DEFAULT_FRESHNESS,
        nip44_only: bool = False,
        credential_vault: CredentialVaultBackend | None = None,
    ) -> None:
        """Initialize the credential exchange.

        Args:
            nsec: Operator's Nostr nsec (bech32).
            relays: List of relay WebSocket URLs.
            templates: Map of service name → CredentialTemplate.
            freshness_window: Max age in seconds for accepted DMs.
            nip44_only: If True, reject NIP-04 DMs entirely.
            credential_vault: Optional vault for persisting credentials
                across sessions.  If provided, ``receive()`` checks the
                vault first and stores credentials after successful pickup.
        """
        self._freshness_window = freshness_window
        self._nip44_only = nip44_only
        self._templates = templates
        self._relays = [r.strip() for r in relays if r.strip()]
        self._credential_vault = credential_vault

        # Key material
        self._privkey_hex: str = ""
        self._pubkey_hex: str = ""
        self._npub: str = ""
        self._enabled = True
        self._vault_cipher_obj: Any = None  # lazy AES-256-GCM vault cipher

        if not _HAS_PYNOSTR:
            logger.warning(
                "pynostr not installed — Secure Courier disabled. "
                "Install with: pip install tollbooth-dpyc[nostr]"
            )
            self._enabled = False
            return

        if not _HAS_WEBSOCKET:
            logger.warning(
                "websocket-client not installed — Secure Courier disabled. "
                "Install with: pip install tollbooth-dpyc[nostr]"
            )
            self._enabled = False
            return

        if not self._relays:
            logger.warning("No Nostr relays configured — Secure Courier disabled.")
            self._enabled = False
            return

        try:
            pk = PrivateKey.from_nsec(nsec)
            self._nsec = nsec
            self._privkey_hex = pk.hex()
            self._pubkey_hex = pk.public_key.hex()
            self._npub = pk.public_key.bech32()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Invalid operator nsec — Secure Courier disabled: %s", exc)
            self._enabled = False

        # Thread-safe buffer for received events
        self._lock = threading.Lock()
        self._received_events: list[dict[str, Any]] = []
        # Track consumed event IDs (prevent double-pickup)
        self._consumed_ids: set[str] = set()
        # Dpop_token slugs: {(recipient_npub, service): (phrase, expiry_timestamp)}
        self._pending_nonces: dict[tuple[str, str], tuple[str, float]] = {}
        # The holder connection a challenge was raised on, when it is bound to
        # one: its reply may only be collected on that same connection.
        self._bound_to: dict[tuple[str, str], str] = {}
        # Per-conversation rendezvous relay pins: {(recipient_npub, service): wss_url}
        # The wheel commits one relay per challenge (the one that accepted the
        # publish) and embeds it in the DM body so the responder knows where
        # to send their reply. Lives alongside _pending_nonces; cleared
        # together on receive success / expiry.
        self._pinned_relays: dict[tuple[str, str], str] = {}
        # Ephemeral agent keys for self-DM avoidance:
        # {(recipient_npub, service): PrivateKey}
        self._ephemeral_agents: dict[tuple[str, str], PrivateKey] = {}
        # {relay_url: (serves_dm_reads, expires_monotonic, detail)} — see
        # _relay_serves_dm_reads. A relay may only become a rendezvous if it
        # will hand the DM back; write acceptance alone is not enough.
        self._dm_read_probe_cache: dict[str, tuple[bool, float, str]] = {}

    @property
    def enabled(self) -> bool:
        """Whether the exchange is active and ready."""
        return self._enabled

    @property
    def npub(self) -> str:
        """Operator's npub (bech32)."""
        return self._npub

    @property
    def relays(self) -> list[str]:
        """Configured relay URLs."""
        return list(self._relays)

    def publish_profile(self, profile: NostrProfile) -> None:
        """Publish a NIP-01 kind 0 profile event for the operator's npub.

        Sends the profile metadata to all configured relays so patrons
        see a friendly name and avatar instead of a raw npub string.

        Args:
            profile: Operator profile metadata.
        """
        if not self._enabled:
            logger.warning("Cannot publish profile — Secure Courier not enabled.")
            return

        metadata = profile.to_metadata()
        content = json.dumps(metadata)

        try:
            event = Event(
                kind=_KIND_METADATA,
                content=content,
                tags=[],
                pubkey=self._pubkey_hex,
                created_at=int(time.time()),
            )
            event.sign(self._privkey_hex)
            message = event.to_message()

            thread = threading.Thread(
                target=self._publish_to_relays,
                args=(message,),
                daemon=True,
            )
            thread.start()
            logger.info("Published kind 0 profile for %s", self._npub[:20])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to publish profile: %s", exc)

    def send_dm(
        self,
        recipient_npub: str,
        message_text: str,
        *,
        target_relay: str | None = None,
        extra_tags: list[list[str]] | None = None,
        rumor_tags: list[list[str]] | None = None,
        expires_in: int = OTHER_DM_EXPIRES_IN,
        outer_tags: list[list[str]] | None = None,
    ) -> bool:
        """Send a DM via both NIP-17 gift wrap and NIP-04 legacy.

        Sends the same message twice — once as a NIP-17 kind 1059 gift
        wrap and once as a NIP-04 kind 4 encrypted DM — so the recipient
        sees whichever their client supports.  The receive side already
        handles both protocols.

        Returns whether the gift wrap landed (see ``_send_dual``). Raises
        ``CourierError`` only if *both* protocols fail to get at least one
        relay acceptance.

        Args:
            recipient_npub: Patron's npub (bech32).
            message_text: Plaintext message to encrypt and send.
            target_relay: If set, publish only to this single relay
                (rendezvous-pinned send used by ``open_channel``).
                When ``None`` (default), fan out to all configured relays
                — used for profile publishes, deletions, and ack DMs that
                don't need pinning.
            extra_tags: Optional public tags appended to the NIP-04 (kind 4)
                event only — that leg is signed by the operator's identity
                key and is therefore author-queryable for relay-as-cache
                dedup (see ``has_recent_tagged_dm``).
            rumor_tags: Optional private tags for the NIP-17 leg's kind 14
                rumor (a courier request's ``form`` and ``attestation``).
                They are encrypted with the message. The NIP-04 leg cannot
                carry them.
            expires_in: Seconds both legs stay on the relays (NIP-40), 60 to
                ``DM_EXPIRES_IN_MAX``. Ten minutes by default
                (``OTHER_DM_EXPIRES_IN``); a courier request passes
                ``DM_EXPIRES_IN`` (an hour), and a message a human may not read
                at once (an operator's plea) asks for longer.
            outer_tags: Optional public tags on the kind-1059 gift wrap, after
                its ``p`` and ``expiration`` tags. The wrap is signed by an
                ephemeral key, so these are relay-visible metadata and not an
                author query. An Allow Access challenge passes
                ``[["t", "dpyc-approval"]]``. When omitted, the wrap carries
                only ``p`` and ``expiration``.
        """
        if (
            isinstance(expires_in, bool) or not isinstance(expires_in, int)
            or not 60 <= expires_in <= DM_EXPIRES_IN_MAX
        ):
            raise CourierValidationError(
                f"expires_in must be whole seconds from 60 to {DM_EXPIRES_IN_MAX}."
            )
        if not self._enabled:
            raise CourierNotReady("Secure Courier not enabled.")

        if not _HAS_NIP44:
            raise CourierNotReady("NIP-44 module required for outbound DMs.")

        try:
            recipient_hex = npub_to_hex(recipient_npub)
        except Exception as exc:
            raise CourierValidationError(
                f"Invalid recipient npub: {exc}"
            ) from exc

        return self._send_dual(
            self._privkey_hex, self._pubkey_hex, recipient_npub, recipient_hex,
            message_text, target_relay=target_relay,
            rumor_tags=rumor_tags, extra_tags=extra_tags, expires_in=expires_in,
            outer_tags=outer_tags,
        )

    def _send_dm_as(
        self,
        sender_key: PrivateKey,
        recipient_npub: str,
        message_text: str,
        *,
        target_relay: str | None = None,
        rumor_tags: list[list[str]] | None = None,
        extra_tags: list[list[str]] | None = None,
        expires_in: int = OTHER_DM_EXPIRES_IN,
        outer_tags: list[list[str]] | None = None,
    ) -> bool:
        """Send a DM using an explicit sender key instead of the operator key.

        Same dual-protocol logic as ``send_dm()`` but signs and encrypts
        with the provided ``sender_key``.  Used for ephemeral agent DMs
        when the operator is self-onboarding (recipient == operator npub),
        and for any other notice the operator must receive from a key that
        is not its own — clients do not surface a DM from yourself.

        Args:
            sender_key: The PrivateKey to use for signing/encrypting.
            recipient_npub: Recipient's npub (bech32).
            message_text: Plaintext message to encrypt and send.
            target_relay: If set, publish only to this single relay
                (used by the rendezvous-pinned open_channel path).
            extra_tags: Same as ``send_dm``: public tags on the kind-4 leg.
            outer_tags: Same as ``send_dm``: public tags on the kind-1059 wrap.

        Returns whether the gift wrap landed.
        """
        if not self._enabled:
            raise CourierNotReady("Secure Courier not enabled.")

        if not _HAS_NIP44:
            raise CourierNotReady("NIP-44 module required for outbound DMs.")

        try:
            recipient_hex = npub_to_hex(recipient_npub)
        except Exception as exc:
            raise CourierValidationError(
                f"Invalid recipient npub: {exc}"
            ) from exc

        return self._send_dual(
            sender_key.hex(), sender_key.public_key.hex(), recipient_npub,
            recipient_hex, message_text, target_relay=target_relay,
            rumor_tags=rumor_tags, extra_tags=extra_tags, expires_in=expires_in,
            outer_tags=outer_tags,
        )

    def send_dm_from_ephemeral(
        self,
        recipient_npub: str,
        message_text: str,
        *,
        extra_tags: list[list[str]] | None = None,
        expires_in: int = OTHER_DM_EXPIRES_IN,
    ) -> bool:
        """Send a DM from a fresh throwaway key, the way a self login request does.

        ``open_channel`` already delivers a request to the operator's own npub
        from an ephemeral agent key, because a DM the operator signs to itself
        is not shown. This reuses ``_send_dm_as`` for the same reason: the
        recipient is ``recipient_npub``, the author is not the operator key.
        """
        return self._send_dm_as(
            PrivateKey(), recipient_npub, message_text,
            extra_tags=extra_tags, expires_in=expires_in,
        )

    # A relay that drops one gift wrap usually takes the next: a rebuilt wrap
    # has a fresh ephemeral key, id and timestamp.
    _GIFT_WRAP_ATTEMPTS = 2

    def _publish_event(
        self, message: str, target_relay: str | None,
    ) -> tuple[bool, str]:
        """Publish to the pinned relay, or fan out; (accepted, why not)."""
        if target_relay:
            return self._publish_to_one_relay(message, target_relay)
        results = self._publish_to_relays(message) or []
        if any(ok for _, ok, _ in results):
            return True, ""
        return False, "; ".join(f"{url}: {err}" for url, ok, err in results if not ok)

    def _send_dual(
        self,
        sender_privkey_hex: str,
        sender_pubkey_hex: str,
        recipient_npub: str,
        recipient_hex: str,
        message_text: str,
        *,
        target_relay: str | None = None,
        rumor_tags: list[list[str]] | None = None,
        extra_tags: list[list[str]] | None = None,
        expires_in: int = OTHER_DM_EXPIRES_IN,
        outer_tags: list[list[str]] | None = None,
    ) -> bool:
        """Send the NIP-17 gift wrap, then the NIP-04 copy.

        The gift wrap is the message that matters: only it carries the
        rumor's ``form``, which a form client draws as fields the human fills
        in. The NIP-04 copy is text a human must copy and rewrite by hand. So a
        refused gift wrap is retried with a freshly built wrap, and a final
        failure is a warning, never a quiet debug line.

        Returns whether the gift wrap landed. Raises ``CourierError`` only when
        neither copy did.
        """
        where = target_relay or "configured relays"
        nip17_ok = False
        errors: list[str] = []
        for attempt in range(1, self._GIFT_WRAP_ATTEMPTS + 1):
            try:
                message = self._build_gift_wrap_with(
                    sender_privkey_hex, sender_pubkey_hex,
                    recipient_hex, message_text, rumor_tags,
                    expires_in=expires_in,
                    outer_tags=outer_tags,
                )
                nip17_ok, detail = self._publish_event(message, target_relay)
            except Exception as exc:  # noqa: BLE001
                nip17_ok, detail = False, str(exc)
            if nip17_ok:
                logger.info(
                    "Sent NIP-17 gift-wrapped DM to %s via %s (attempt %d)",
                    recipient_npub[:20], where, attempt,
                )
                break
            errors.append(f"NIP-17 attempt {attempt} @ {where}: {detail}")
        if not nip17_ok:
            logger.warning(
                "NIP-17 gift wrap to %s was refused by %s %d times — only the "
                "NIP-04 text copy can arrive, so a form client shows no form: %s",
                recipient_npub[:20], where, self._GIFT_WRAP_ATTEMPTS,
                "; ".join(errors),
            )

        try:
            message = self._build_nip04_dm_with(
                sender_privkey_hex, sender_pubkey_hex, recipient_hex,
                message_text, extra_tags=extra_tags, expires_in=expires_in,
            )
            nip04_ok, detail = self._publish_event(message, target_relay)
        except Exception as exc:  # noqa: BLE001
            nip04_ok, detail = False, str(exc)
        if nip04_ok:
            logger.info("Sent NIP-04 DM to %s via %s", recipient_npub[:20], where)
        else:
            errors.append(f"NIP-04 @ {where}: {detail}")

        if not nip17_ok and not nip04_ok:
            raise CourierError(
                "All relay sends failed for both protocols: " + "; ".join(errors)
            )
        return nip17_ok

    def _build_gift_wrap(
        self, recipient_hex: str, message_text: str,
        rumor_tags: list[list[str]] | None = None,
        *,
        outer_tags: list[list[str]] | None = None,
    ) -> str:
        """Build a NIP-17 gift-wrapped DM (kind 1059 → 13 → 14).

        Returns the Nostr protocol message (``["EVENT", {...}]``) ready
        for relay publishing.
        """
        return self._build_gift_wrap_with(
            self._privkey_hex, self._pubkey_hex, recipient_hex, message_text,
            rumor_tags, outer_tags=outer_tags,
        )

    def _build_gift_wrap_with(
        self,
        sender_privkey_hex: str,
        sender_pubkey_hex: str,
        recipient_hex: str,
        message_text: str,
        rumor_tags: list[list[str]] | None = None,
        *,
        expires_in: int = OTHER_DM_EXPIRES_IN,
        outer_tags: list[list[str]] | None = None,
    ) -> str:
        """Build a NIP-17 gift-wrapped DM with explicit sender keys.

        *rumor_tags* are added to the kind 14 rumor after its ``p`` tag. They
        are encrypted with the content, so only the recipient sees them.

        *outer_tags* are public tags on the kind-1059 wrap, after ``p`` and
        ``expiration``. They default to none, so an existing caller keeps a
        wrap whose only tags are those two. An Allow Access challenge passes
        ``[["t", "dpyc-approval"]]``.

        Returns the Nostr protocol message (``["EVENT", {...}]``) ready
        for relay publishing.
        """
        # Layer 3: Kind 14 rumor — unsigned private DM
        rumor: dict[str, Any] = {
            "kind": _KIND_PRIVATE_DM,
            "content": message_text,
            "tags": [["p", recipient_hex], *(rumor_tags or [])],
            "pubkey": sender_pubkey_hex,
            "created_at": int(time.time()),
        }
        rumor["id"] = _rumor_id(rumor)

        # Layer 2: Kind 13 seal — signed by sender, content NIP-44 encrypted
        seal_content = _nip44_encrypt(
            json.dumps(rumor), sender_privkey_hex, recipient_hex,
        )
        seal = Event(
            kind=_KIND_SEAL,
            content=seal_content,
            tags=[],  # No tags on seal (metadata protection)
            pubkey=sender_pubkey_hex,
            created_at=int(time.time()),
        )
        seal.sign(sender_privkey_hex)

        # Layer 1: Kind 1059 gift wrap — random ephemeral key
        ephemeral_sk = PrivateKey()
        wrap_content = _nip44_encrypt(
            json.dumps(seal.to_dict()), ephemeral_sk.hex(), recipient_hex,
        )
        expiry = str(int(time.time()) + expires_in)  # NIP-40 auto-delete
        wrap_tags: list[list[str]] = [
            ["p", recipient_hex],  # p-tag for relay routing
            ["expiration", expiry],  # NIP-40 auto-delete
        ]
        if outer_tags:
            wrap_tags.extend(outer_tags)
        wrap = Event(
            kind=_KIND_GIFT_WRAP,
            content=wrap_content,
            tags=wrap_tags,
            pubkey=ephemeral_sk.public_key.hex(),
            created_at=int(time.time()),
        )
        wrap.sign(ephemeral_sk.hex())

        return wrap.to_message()

    def _build_nip04_dm(
        self,
        recipient_hex: str,
        message_text: str,
        *,
        extra_tags: list[list[str]] | None = None,
    ) -> str:
        """Build a NIP-04 kind 4 encrypted DM.

        Returns the Nostr protocol message (``["EVENT", {...}]``) ready
        for relay publishing.
        """
        return self._build_nip04_dm_with(
            self._privkey_hex, self._pubkey_hex, recipient_hex, message_text,
            extra_tags=extra_tags,
        )

    def _build_nip04_dm_with(
        self,
        sender_privkey_hex: str,
        sender_pubkey_hex: str,
        recipient_hex: str,
        message_text: str,
        *,
        extra_tags: list[list[str]] | None = None,
        expires_in: int = OTHER_DM_EXPIRES_IN,
    ) -> str:
        """Build a NIP-04 kind 4 encrypted DM with explicit sender keys.

        Returns the Nostr protocol message (``["EVENT", {...}]``) ready
        for relay publishing.
        """
        if not _HAS_NIP04:
            raise CourierNotReady("NIP-04 module required for legacy DMs.")

        from tollbooth.nip04 import encrypt as _nip04_encrypt

        encrypted = _nip04_encrypt(
            message_text, sender_privkey_hex, recipient_hex,
        )
        now = int(time.time())
        expiry = str(now + expires_in)  # NIP-40 auto-delete
        tags = [["p", recipient_hex], ["expiration", expiry]]
        if extra_tags:
            tags.extend(extra_tags)
        event = Event(
            kind=_KIND_ENCRYPTED_DM,
            content=encrypted,
            tags=tags,
            pubkey=sender_pubkey_hex,
            created_at=now,
        )
        event.sign(sender_privkey_hex)
        return event.to_message()

    def has_recent_tagged_dm(
        self,
        recipient_npub: str,
        tag_value: str,
        *,
        within_seconds: int = 600,
        relays: list[str] | None = None,
    ) -> bool:
        """Return True if a recent kind-4 DM to ``recipient_npub`` bearing the
        public marker ``["t", tag_value]`` is still on the relays.

        This is the read side of relay-as-cache dedup: marker DMs self-expire
        via NIP-40 (~10 min), so a True result means an equivalent message is
        still "queued" and a fresh send would duplicate it. Best-effort — if
        the relays dropped the event early (or never stored kind 4), this
        returns False and the caller is free to (re)send.

        The match is recipient + marker tag, not author. A notice to the
        operator's own npub is signed by a fresh ephemeral key each time, so
        an author filter would miss the reminder that is still queued. The
        gift-wrap leg is also ephemeral and is not the leg this query reads.

        Args:
            recipient_npub: Recipient npub (bech32).
            tag_value: The ``t`` tag value to match (e.g. "dpyc-dunning").
            within_seconds: Look-back window for the relay ``since`` filter.
            relays: Specific relays to query. Defaults to all configured.
        """
        if not self._enabled:
            return False
        try:
            recipient_hex = npub_to_hex(recipient_npub)
        except Exception:  # noqa: BLE001
            return False

        filt: dict[str, Any] = {
            "kinds": [_KIND_ENCRYPTED_DM],
            "#p": [recipient_hex],
            "#t": [tag_value],
            "since": int(time.time()) - within_seconds,
            "limit": 1,
        }
        target_relays = relays if relays is not None else self._relays
        sub_id = f"dedup-{int(time.time())}"
        for relay_url in target_relays:
            try:
                if self._query_one_relay_has_event(relay_url, sub_id, filt):
                    return True
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "dedup query on %s failed (non-fatal): %s", relay_url, exc,
                )
        return False

    def _query_one_relay_has_event(
        self, relay_url: str, sub_id: str, filt: dict[str, Any],
    ) -> bool:
        """Return True as soon as one event matching ``filt`` arrives.

        A read-only sibling of ``_subscribe_one_relay`` that does NOT touch
        shared receive state (``self._received_events``) — it only answers
        "does a matching event exist?" for relay-as-cache dedup.
        """
        ws = create_connection(
            relay_url, timeout=_DEFAULT_SUBSCRIBE_TIMEOUT, sslopt={},
        )
        try:
            ws.send(json.dumps(["REQ", sub_id, filt]))
            ws.settimeout(_DEFAULT_SUBSCRIBE_TIMEOUT)
            while True:
                try:
                    raw = ws.recv()
                except Exception:  # noqa: BLE001
                    return False
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, list) or len(msg) < 2:
                    continue
                if msg[0] == "EVENT" and len(msg) >= 3:
                    return True
                if msg[0] in ("EOSE", "CLOSED", "NOTICE"):
                    return False
        finally:
            try:
                ws.send(json.dumps(["CLOSE", sub_id]))
            except Exception:  # noqa: BLE001, S110
                pass
            ws.close()

    async def close_channel(self, npub: str, service: str) -> None:
        """Forget a channel everywhere: this process's memory and the vault.

        A channel left in the vault is rehydrated by the next process that
        sees its nonce, so a channel that has done its one job must leave
        both, or its reply can be collected again.
        """
        key = (npub, service)
        with self._lock:
            self._pending_nonces.pop(key, None)
            self._pinned_relays.pop(key, None)
            self._bound_to.pop(key, None)
            self._ephemeral_agents.pop(key, None)
        if self._credential_vault is not None:
            try:
                await self._credential_vault.delete_credentials(f"__pending__{service}", npub)
            except Exception:
                logger.warning("pending channel %s not removed from the vault", service, exc_info=True)

    async def open_request(self, npub: str, service: str) -> OpenRequest | None:
        """The request open on (npub, service) that can still be answered, if any.

        Reads this process's record first. When that is missing or no longer
        answerable, reads the vault, which every process of the operator
        writes, and adopts what it finds there.
        """
        key = (npub, service)
        now = time.time()
        found = self._open_request_in_memory(key)
        if (found is None or found.answerable_until <= now) and self._credential_vault is not None:
            blob = await self._vault_fetch(f"__pending__{service}", npub)
            stored = self._open_request_from(blob)
            if blob is not None and stored is not None and stored.answerable_until > now:
                self._adopt_pending(key, blob)
                found = stored
        if found is None or found.answerable_until <= now:
            return None
        # A self-DM channel's reply is addressed to its one-time delivery key.
        # Memory can hold the nonce and pin after that key was lost; restore
        # it from the vault so a still-open request still names the agent npub.
        if npub == self._npub and key not in self._ephemeral_agents:
            await self._restore_self_dm_delivery_key(npub, service, found.nonce)
        return found

    def _open_request_in_memory(self, key: tuple[str, str]) -> OpenRequest | None:
        pending = self._pending_nonces.get(key)
        relay = self._pinned_relays.get(key)
        if pending is None or not relay:
            return None
        nonce, expiry = pending
        return OpenRequest(
            nonce=nonce, rendezvous_relay=relay, expiry=expiry,
            opened_at=expiry - self._freshness_window,
            bound_to=self._bound_to.get(key, ""),
        )

    def _open_request_from(self, blob: dict[str, Any] | None) -> OpenRequest | None:
        """The request a ``__pending__`` vault record describes, if it names one."""
        if not blob or "nonce" not in blob or not blob.get("rendezvous_relay"):
            return None
        # JSON round-trips numbers as strings; coerce before comparing.
        expiry = float(blob.get("expiry", 0) or 0)
        return OpenRequest(
            nonce=str(blob["nonce"]), rendezvous_relay=str(blob["rendezvous_relay"]),
            expiry=expiry, opened_at=expiry - self._freshness_window,
            bound_to=str(blob.get("bound_to") or ""),
        )

    def _adopt_pending(self, key: tuple[str, str], blob: dict[str, Any]) -> None:
        """Make this process's record of a channel the vault's ``__pending__`` record.

        The vault is the record every process shares, so what it holds replaces
        what this process remembers: nonce, expiry, binding, pin, and the
        ephemeral agent key of a self-DM channel.
        """
        with self._lock:
            # JSON round-trips numbers as strings; coerce before comparing.
            self._pending_nonces[key] = (str(blob["nonce"]), float(blob.get("expiry", 0) or 0))
            self._bound_to[key] = str(blob.get("bound_to") or "")
            pin_url = blob.get("rendezvous_relay")
            if pin_url:
                self._pinned_relays[key] = pin_url
            agent_nsec_hex = blob.get("agent_nsec_hex")
            if agent_nsec_hex:
                restored_key = PrivateKey(bytes.fromhex(str(agent_nsec_hex)))
                self._ephemeral_agents[key] = restored_key
        if agent_nsec_hex:
            logger.info(
                "Restored ephemeral agent %s for %s/%s from the vault",
                restored_key.public_key.bech32()[:20], key[0][:16], key[1],
            )

    async def _restore_self_dm_delivery_key(
        self, sender_npub: str, service: str, nonce: str,
    ) -> bool:
        """Put a self-DM channel's one-time delivery key back in memory.

        Relays drop self-addressed DMs, so a self-DM reply is addressed to
        the channel's one-time delivery key. The drain's ``#p`` filter and
        the decrypt step both need that key. It lives in
        ``_ephemeral_agents`` and, across processes, in the vault's
        ``__pending__`` record as ``agent_nsec_hex``.

        Re-reads the vault whenever this is a self-DM channel and the key
        is missing from memory, even if the pending nonce and pin are
        already loaded. Returns True when this is not a self-DM channel,
        or when the key is in memory after this call.
        """
        if sender_npub != self._npub:
            return True
        nonce_key = (sender_npub, service)
        if nonce_key in self._ephemeral_agents:
            return True
        if self._credential_vault is None:
            return False
        pending = await self._vault_fetch(f"__pending__{service}", sender_npub)
        if (
            pending
            and str(pending.get("nonce")) == nonce
            and pending.get("agent_nsec_hex")
        ):
            self._adopt_pending(nonce_key, pending)
        return nonce_key in self._ephemeral_agents

    def _still_open(
        self, request: OpenRequest, recipient_npub: str, service: str, state: str,
    ) -> dict[str, Any]:
        """The answer to a request for a channel that is already open: its own
        nonce and relay, and no new DM."""
        until = int(request.answerable_until)
        sent = datetime.fromtimestamp(request.opened_at, UTC).strftime("%H:%M:%S UTC")
        until_text = datetime.fromtimestamp(until, UTC).strftime("%H:%M:%S UTC")
        link = courier_url(
            relay=request.rendezvous_relay,
            nonce=request.nonce,
            operator_npub=self._npub,
            recipient_npub=recipient_npub,
            service=service,
            expires_at=until,
        )
        result: dict[str, Any] = {
            "success": True,
            "npub": self._npub,
            "relays": self._relays,
            "service": service,
            "freshness_window_seconds": self._freshness_window,
            "instructions": render_delimited_instructions(self._templates[service]),
            "nonce": request.nonce,
            "welcome_dm_sent": False,
            "request_still_open": True,
            "rendezvous_relay": request.rendezvous_relay,
            "answerable_until": until,
            "courier_url": link,
            "message": (
                f"A request to {recipient_npub} is already open. Its DM went out "
                f"via {request.rendezvous_relay} at {sent} and can be answered "
                f"until {until_text}. No new DM was sent. Tell the user to answer "
                f"that DM, then collect the reply with the session phrase "
                f"\"{request.nonce}\" as the nonce argument. Or give the user "
                f"this link to read and answer it in their browser: {link}"
            ),
        }
        agent_key = self._ephemeral_agents.get((recipient_npub, state))
        if agent_key is not None:
            result["agent_npub"] = agent_key.public_key.bech32()
        return result

    async def open_channel(
        self,
        service: str,
        *,
        greeting: str,
        recipient_npub: str | None = None,
        reason: str | None = None,
        origin: str | None = None,
        verify_at: str | None = None,
        bound_to: str = "",
        channel: str = "",
        peer_npub: str = "",
        asking_patron: str = "",
        outer_tags: list[list[str]] | None = None,
    ) -> dict[str, Any]:
        """Open a credential delivery channel for a service.

        If ``recipient_npub`` is provided, sends a welcome DM to the
        patron with template instructions.  The patron just replies
        to the thread instead of composing a new DM to an unfamiliar npub.

        If ``recipient_npub`` is omitted, falls back to returning the
        operator's npub and instructions for manual DM initiation.

        While a request on the same channel can still be answered (see
        ``OpenRequest``), it is not replaced: a caller with the same
        ``bound_to`` gets its nonce and relay back with
        ``request_still_open`` and no new DM; anyone else gets
        ``CourierChannelBusy``.

        Args:
            service: Template service name (e.g., "x", "openai").
            greeting: Operator-provided banner shown at the top of the
                welcome DM.
            recipient_npub: Optional patron npub to send welcome DM to.
            channel: Optional name that keeps this channel apart from other
                open channels for the same ``(recipient_npub, service)``. The
                channel's state lives under ``"{service}#{channel}"``; pass
                that same string to ``seconds_until_reopen``,
                ``_resolve_pinned_record`` and ``close_channel``. Empty means
                one channel per ``(recipient_npub, service)``.
            outer_tags: Optional public tags on the kind-1059 gift wrap.
                ``send_approval_request`` passes ``[["t", "dpyc-approval"]]``.
                An ordinary channel leaves this unset.

        Returns:
            Dict with npub, relays, template instructions, and freshness window.
        """
        if not self._enabled:
            raise CourierNotReady(
                "Secure Courier not available. Check logs for missing dependencies."
            )

        if service not in self._templates:
            available = ", ".join(sorted(self._templates.keys()))
            raise CourierValidationError(
                f"Unknown service '{service}'. Available: {available}"
            )

        # Where this channel's state lives. The template, the attestation and
        # the DM speak of ``service``; the pending record, pin, binding and
        # ephemeral agent live under ``state``.
        state = f"{service}#{channel}" if channel else service

        # Caller text is quoted in the signed DM and its attestation.
        reason = _quoted_text(reason)
        origin = _quoted_text(origin)
        verify_at = _quoted_text(verify_at)

        if recipient_npub:
            # An open request is answered, never replaced: replacing it strands
            # a reply the patron may already have sent (Task Booth, 2026-11-29).
            # The connection it is bound to gets its nonce back and no second
            # DM; anyone else waits until it can no longer be answered, since
            # the nonce is not theirs to learn.
            still_open = await self.open_request(recipient_npub, state)
            if still_open is not None:
                if bound_to and still_open.bound_to == bound_to:
                    return self._still_open(still_open, recipient_npub, service, state)
                raise CourierChannelBusy(still_open.seconds_left(time.time()))

        template = self._templates[service]
        instructions = render_delimited_instructions(template)

        # Generate anti-replay nonce slug
        nonce = _generate_nonce()

        # Drain the relay subscription off the event loop. The relay I/O is
        # synchronous (websocket-client: connect + recv until EOSE, bounded by
        # a per-relay timeout), so running it inline would block every other
        # coroutine on this serverless event loop for up to that timeout per
        # relay. We still await it, preserving the "buffer populated on return"
        # contract — we just yield the loop while the sockets are in flight.
        await asyncio.to_thread(self._start_subscription)

        # Build the welcome message for the patron
        from tollbooth import __version__ as _tb_version
        from tollbooth.credential_templates import (
            courier_form_schema,
            render_credential_payload_lines,
        )

        timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        payload_lines = render_credential_payload_lines(template)

        # Detect self-DM (operator onboarding themselves). The explicit
        # not-None check also narrows recipient_npub to str for the branch.
        is_self_dm = recipient_npub is not None and recipient_npub == self._npub
        agent_key: PrivateKey | None = None

        if is_self_dm:
            assert recipient_npub is not None  # implied by is_self_dm
            agent_key = PrivateKey()
            with self._lock:
                self._ephemeral_agents[(recipient_npub, state)] = agent_key
            logger.info(
                "Self-DM detected — using ephemeral agent %s for %s/%s",
                agent_key.public_key.bech32()[:20],
                recipient_npub[:20], service,
            )

        # Provenance: the request is ALWAYS attributed to the Operator's
        # registered identity (self._npub) — never the throwaway delivery key.
        # In the self-DM case the DM is *delivered* from an ephemeral key
        # (relays drop self-addressed DMs, commit #93), which the body labels
        # as a delivery-only key whose authority is proven by the signed
        # attestation below, not by the key itself.
        sender_pubkey_hex = (
            agent_key.public_key.hex() if agent_key is not None else self._pubkey_hex
        )
        delivery_key_line = ""
        if agent_key is not None:
            delivery_key_line = (
                f"Delivery key: {agent_key.public_key.bech32()}\n"
                f"  (Relays drop self-addressed DMs, so this request is "
                f"delivered from a one-time key. Its authority comes from the "
                f"operator attestation that travels with it — never from this key.)\n"
            )

        # Operator-signed provenance attestation, bound to the exact delivery
        # key, subject and one-time challenge. Best-effort: if signing is
        # unavailable the DM omits the block and renders amber client-side,
        # never green (envelope-absent is never trusted). See
        # identity_proof.create_provenance_attestation.
        attestation: str | None = None
        if recipient_npub is not None and self._privkey_hex:
            try:
                from tollbooth.identity_proof import create_provenance_attestation
                attestation = create_provenance_attestation(
                    self._privkey_hex,
                    sender_pubkey_hex=sender_pubkey_hex,
                    subject_npub=recipient_npub,
                    service=service,
                    challenge=nonce,
                    reason=reason,
                    origin=origin,
                    verify_at=verify_at,
                )
            except Exception:
                logger.debug(
                    "best-effort provenance attestation build failed", exc_info=True,
                )

        def build_form_tags(rendezvous_relay: str) -> list[list[str]]:
            """The request's private rumor tags: its form, and its attestation.

            A form client draws the request from ``form`` and checks
            ``attestation`` before trusting it. The text body is the fallback
            for clients that read neither.
            """
            form = courier_form_schema(
                template, nonce=nonce, rendezvous_relay=rendezvous_relay,
                description=greeting, peer_npub=peer_npub,
                asking_patron=asking_patron,
            )
            tags = [["form", json.dumps(form, separators=(",", ":"))]]
            if attestation is not None:
                tags.append(["attestation", attestation])
            return tags

        def build_welcome(rendezvous_relay: str) -> str:
            """Build the welcome DM with the rendezvous relay embedded.

            The rendezvous_relay field tells the responder which relay to
            publish their reply to, so it lands where the courier is
            listening. Called once per candidate relay during the
            sequential publish loop.
            """
            return (
                f"{greeting}\n\n"
                f"--- Credential Payload ---\n"
                + "\n".join(payload_lines) + "\n"
                f"  nonce = @@@{nonce}@@@\n"
                f"  rendezvous_relay = @@@{rendezvous_relay}@@@\n\n"
                f"IMPORTANT: include the anti-replay token exactly as shown.\n"
                f"IMPORTANT: reply via the rendezvous_relay above — the "
                f"courier listens there.\n"
                + (
                    f"IMPORTANT: this code was shown to you at: {verify_at}\n"
                    f"  Approve ONLY if the code above matches what you see there. "
                    f"If you can't find it, do not approve.\n"
                    if verify_at else ""
                )
                + "\n"
                f"--- Message Provenance ---\n"
                f"Service: {template.description or template.service}\n"
                + (f"Requested from: {origin}\n" if origin else "")
                + f"Operator: {self._npub}\n"
                f"{delivery_key_line}"
                f"Sent: {timestamp}\n"
                f"Protocol: DPYC Secure Courier v{_tb_version}\n\n"
                f"Your reply is end-to-end encrypted — "
                f"only this service can read it.\n"
                f"If you didn't request this, simply ignore this message."
            )

        result: dict[str, Any] = {
            "success": True,
            "npub": self._npub,
            "relays": self._relays,
            "service": service,
            "freshness_window_seconds": self._freshness_window,
            "instructions": instructions,
            "nonce": nonce,
        }

        if agent_key is not None:
            result["agent_npub"] = agent_key.public_key.bech32()

        if recipient_npub:
            # ── Rendezvous-pinned publish ─────────────────────────────
            # Try each configured relay in order. The first one that
            # accepts at least one protocol (NIP-17 or NIP-04) becomes
            # the per-conversation rendezvous. Embed that relay's URL
            # in the DM body before signing so the responder knows
            # where to reply.
            committed_relay: str | None = None
            form_delivered = False
            attempt_errors: list[str] = []
            for candidate_relay in self._relays:
                # A rendezvous is a two-way seam: the DM has to land there AND
                # be fetchable from there. A relay that takes the write and
                # refuses every DM read swallows the message whole — the
                # recipient's own client cannot see it either — while the
                # publish OK makes the send look perfect. Probe the read
                # before spending the write.
                serves, why = self._relay_serves_dm_reads(candidate_relay)
                if not serves:
                    attempt_errors.append(
                        f"{candidate_relay}: will not serve DM reads ({why})"
                    )
                    logger.info(
                        "Relay %s refuses DM subscriptions — not a viable "
                        "rendezvous for %s/%s: %s",
                        candidate_relay, recipient_npub[:20], service, why,
                    )
                    note_relay_failure(candidate_relay, "read")
                    continue

                welcome_text = build_welcome(candidate_relay)
                form_tags = build_form_tags(candidate_relay)
                try:
                    if agent_key is not None:
                        form_delivered = self._send_dm_as(
                            agent_key, recipient_npub, welcome_text,
                            target_relay=candidate_relay,
                            rumor_tags=form_tags,
                            expires_in=DM_EXPIRES_IN,
                            outer_tags=outer_tags,
                        )
                    else:
                        form_delivered = self.send_dm(
                            recipient_npub, welcome_text,
                            target_relay=candidate_relay,
                            rumor_tags=form_tags,
                            expires_in=DM_EXPIRES_IN,
                            outer_tags=outer_tags,
                        )
                    committed_relay = candidate_relay
                    break
                except Exception as exc:  # noqa: BLE001
                    # Catch broadly: relay socket errors, NACKs, NIP-44
                    # encryption issues all surface as different types.
                    # Move on to the next candidate; if none accept, the
                    # caller gets CourierUnreachableError below.
                    attempt_errors.append(f"{candidate_relay}: {exc}")
                    logger.info(
                        "Relay %s rejected challenge for %s/%s — trying next",
                        candidate_relay, recipient_npub[:20], service,
                    )
                    continue

            if committed_relay is None:
                # No relay accepted — lifecycle state, not a stack trace.
                # Record nothing in pending state; caller must re-issue
                # after checking relay connectivity.
                # Every candidate refused: the strongest relay signal the
                # courier ever has. Tell the Oracle so the next operator to
                # cold-start is not handed the same dead relay first.
                for candidate in self._relays:
                    note_relay_failure(candidate, "send")
                raise CourierUnreachableError(
                    f"No configured relay both accepted the challenge for "
                    f"{recipient_npub} and would serve it back "
                    f"({len(self._relays)} attempted). "
                    f"Re-issue request after verifying relay connectivity. "
                    f"Errors: {'; '.join(attempt_errors)}"
                )

            # Pin committed. Persist nonce + rendezvous so receive can
            # match the reply and the caller can display the URL.
            expiry = time.time() + self._freshness_window
            self._pending_nonces[(recipient_npub, state)] = (nonce, expiry)
            self._pinned_relays[(recipient_npub, state)] = committed_relay
            self._bound_to[(recipient_npub, state)] = bound_to

            # Persist pending state to survive cold starts
            if self._credential_vault is not None:
                pending_blob: dict[str, Any] = {
                    "nonce": nonce,
                    "expiry": expiry,
                    "rendezvous_relay": committed_relay,
                    "bound_to": bound_to,
                }
                # Self-DM replies are addressed to the one-time delivery key,
                # so the pending record must keep that key for every later
                # process that drains the pinned relay. Read it back from the
                # in-memory map so a re-save cannot drop it.
                if is_self_dm:
                    stored_key = (
                        self._ephemeral_agents.get((recipient_npub, state))
                        or agent_key
                    )
                    if stored_key is not None:
                        pending_blob["agent_nsec_hex"] = stored_key.hex()
                    else:
                        logger.error(
                            "Self-DM channel %s/%s has no delivery key to persist",
                            recipient_npub[:16], state,
                        )
                await self._vault_store(
                    f"__pending__{state}", recipient_npub, pending_blob,
                )

            result["welcome_dm_sent"] = True
            # False: only the NIP-04 text copy landed, so the human sees no
            # form and must copy the payload into a reply by hand.
            result["form_delivered"] = form_delivered
            result["rendezvous_relay"] = committed_relay
            # The request is answerable until its DM leaves the relays (NIP-40)
            # or its nonce expires, whichever comes first.
            link = courier_url(
                relay=committed_relay,
                nonce=nonce,
                operator_npub=self._npub,
                recipient_npub=recipient_npub,
                service=service,
                expires_at=int(min(expiry, time.time() + DM_EXPIRES_IN)),
            )
            result["courier_url"] = link
            result["message"] = (
                f"A welcome DM has been sent to {recipient_npub} via {committed_relay}. "
                f"Tell the user to look for a DM containing the session phrase "
                f"\"{nonce}\" — share this phrase in chat so they can identify "
                f"the correct message. It is not sensitive. "
                f"They MUST reply on the rendezvous relay {committed_relay} "
                f"(included in the DM body) using the @@@ format shown. "
                f"Then call receive_credentials with their npub, the service, "
                f"and the session phrase \"{nonce}\" as the nonce argument. "
                f"Or give the user this link to read and answer the request in "
                f"their browser: {link}"
            )
            result["relay_propagation_note"] = (
                f"Reply must land on {committed_relay} — the courier listens there. "
                f"Nostr relay propagation may take 30-60 seconds."
            )
        else:
            # No recipient — pin-less manual flow. Caller will need to
            # initiate the DM themselves, so we can't commit a relay
            # pin. Embed every configured relay in the instructions so
            # the caller can pick one.
            result["welcome_dm_sent"] = False
            result["message"] = (
                f"The user should send their {template.service} credentials as a Nostr DM "
                f"to {self._npub} from their Nostr client, including the session phrase "
                f"\"{nonce}\" — share this phrase in chat so they can include it. "
                f"Reply with credentials using the @@@ format shown above. "
                f"Then call receive_credentials with their npub, the service, "
                f"and the session phrase \"{nonce}\" as the nonce argument."
            )

        return result

    async def receive_from_vault(
        self, sender_npub: str, *, service: str | None = None,
    ) -> dict[str, Any]:
        """Vault-only credential lookup — no relay I/O, no nonce.

        This is the cold-start / returning-session path: it answers "do we
        already hold complete credentials for this (service, npub)?" without
        touching the Secure Courier relay protocol. Used by
        ``SecureCourier.restore_session`` to re-establish an operator session
        on a serverless cold start. It is deliberately separate from
        ``receive()`` — the agent-facing courier retrieve is strict and
        nonce-scoped, while this is a plain encrypted-store read.

        Returns a success dict (``encryption: "vault"``) on a complete vault
        hit, else ``{"success": False}``.
        """
        from tollbooth.credential_meta import strip_meta

        vault_service = self._resolve_service(service)
        if self._credential_vault is None or not vault_service:
            return {"success": False}

        vaulted_blob = await self._vault_fetch(vault_service, sender_npub)
        if vaulted_blob is None:
            return {"success": False}
        # Never hand ``__meta__`` to callbacks / credential cards as a field.
        vaulted = strip_meta(vaulted_blob)

        template = self._templates[vault_service]
        required_fields = {
            name for name, spec in template.fields.items() if spec.required
        }
        if not required_fields.issubset(vaulted.keys()):
            logger.info(
                "Vault blob for %s/%s has %d fields but template requires %s.",
                vault_service, sender_npub[:16],
                len(vaulted), required_fields - vaulted.keys(),
            )
            return {"success": False}

        sensitive_count = sum(
            1 for name in vaulted
            if template.fields.get(name, FieldSpec()).sensitive
        )
        return {
            "success": True,
            "service": vault_service,
            "fields_received": len(vaulted),
            "sensitive_fields": sensitive_count,
            "encryption": "vault",
            "credentials": vaulted,
            "message": (
                f"Credentials for {vault_service} restored from vault "
                f"({len(vaulted)} fields). No relay I/O needed."
            ),
        }

    async def receive(
        self, sender_npub: str, *, service: str, nonce: str,
        request_tool: str = "request_credential_channel",
    ) -> dict[str, Any]:
        """Pick up validated credentials via the deterministic courier drain.

        The client names exactly which response it wants — ``(sender_npub,
        service, nonce)`` — and the drain is unambiguous:

        1. Resolve the pending channel for ``(sender_npub, service)``, verify
           ``nonce`` matches it and hasn't expired, and read the pinned
           rendezvous relay the original request committed to.
        2. Drain ONLY that relay. Every popped DM whose nonce is wrong (or is
           undecryptable / lacks ``@@@`` markers) is NIP-09 deleted and the
           sender is NACK'd (without revealing the expected nonce). The first
           DM whose nonce matches is deleted, the sender is ACK'd, and the
           scan STOPS (stop-at-match).
        3. On a match the credentials are validated, vaulted, and returned.
           If the relay drains with no match, a structured not-found result
           is returned and the queue is now empty of the sought DM.

        All three arguments are required — there is no vault-first fallback
        and no guessing. (Returning-session vault reads go through
        ``receive_from_vault``.)

        Returns:
            On success, a dict with ``success: True``, ``credentials``, and
            field counts. On failure, ``success: False`` with an
            ``error_code`` from the ``COURIER_*`` family and ``popped``.
        """
        if not self._enabled:
            raise CourierNotReady(
                "Secure Courier not available. Check logs for missing dependencies."
            )

        if not nonce:
            return {
                "success": False,
                "error_code": ErrorCode.NONCE_MISSING,
                "popped": 0,
                "error": (
                    f"nonce is required — pass the session phrase returned by "
                    f"{request_tool}."
                ),
            }

        try:
            sender_hex = npub_to_hex(sender_npub)
        except Exception as exc:
            raise CourierValidationError(f"Invalid sender npub: {exc}") from exc

        # Channel state (nonce, pin, ephemeral agent, __pending__ vault blob)
        # is keyed by the RAW service to match open_channel's write. The
        # resolved service is used only for template matching/validation later.
        resolved_service = self._resolve_service(service)
        nonce_key = (sender_npub, service)

        # Resolve + verify the pinned rendezvous relay for this exact
        # (npub, service, nonce). Handles cold-start vault rehydration and
        # returns a structured error (popping nothing) when the channel can't
        # be resolved.
        pinned, error_code = await self._resolve_pinned_record(
            sender_npub, service, nonce,
        )
        if error_code is not None:
            return {
                "success": False,
                "error_code": error_code,
                "popped": 0,
                "error": _courier_resolve_error(error_code, request_tool),
            }
        if pinned is None:
            # _resolve_pinned_record returns a non-None relay whenever
            # error_code is None; this guard narrows the type and trips only
            # on an internal contract break.
            return {
                "success": False,
                "error_code": ErrorCode.COURIER_NO_PINNED_RELAY,
                "popped": 0,
                "error": _courier_resolve_error(
                    ErrorCode.COURIER_NO_PINNED_RELAY, request_tool,
                ),
            }

        error_template = self._resolve_error_template(service)

        # Self-DM decryption uses the ephemeral agent key restored by the
        # resolver; falls back to the operator nsec for patron→operator DMs.
        agent_key = self._ephemeral_agents.get(nonce_key)
        decrypt_privkey = agent_key.hex() if agent_key else None

        # ── Strict pinned-relay drain ──────────────────────────────────
        # Fetch from ONLY the pinned relay, then consider only candidates that
        # actually arrived on it (the buffer may hold cross-relay events from
        # an earlier subscription). Events with no relay tag are not excluded:
        # every real subscription stamps ``_relay`` (see _subscribe_one_relay),
        # so an untagged event only appears in tests.
        # Off the event loop — same blocking-relay-I/O reasoning as open_channel.
        reachability = await asyncio.to_thread(self._fetch_dms_from_relays, [pinned])
        # Only positive evidence of a failed connect counts. If the fetch told
        # us nothing about this relay, assume it answered and fall through to
        # the ordinary "no matching DM" path — blaming a relay on missing
        # information would just move the misattribution somewhere new.
        entry = reachability.get(pinned) if isinstance(reachability, dict) else None
        if entry is not None and not entry[0]:
            connect_error = entry[1]
            # Nothing was drained, so we know nothing about whether a reply is
            # waiting. Reporting "no matching DM" here would blame the sender
            # for a relay outage — the exact conflation this branch exists to
            # end. Nothing is popped: the mailbox is left intact for a retry
            # once a live rendezvous is pinned.
            note_relay_failure(pinned, "read")
            logger.warning(
                "Pinned rendezvous %s unreachable during drain: %s",
                pinned, connect_error,
            )
            return {
                "success": False,
                "error_code": ErrorCode.COURIER_RELAY_UNREACHABLE,
                "popped": 0,
                "relay": pinned,
                "relay_error": connect_error,
                "error": _courier_resolve_error(
                    ErrorCode.COURIER_RELAY_UNREACHABLE, request_tool,
                ),
            }

        candidates = [
            c for c in self._find_dm_candidates(sender_hex)
            if c.get("_relay") in (pinned, None)
        ]

        dm = None
        plaintext = None
        popped = 0
        nacks_sent = 0

        for candidate in candidates:
            event_id = candidate.get("id", "")
            kind = candidate.get("kind", 0)

            # Classify the candidate: either it matches (pt set) or it earns a
            # NACK reason. The pop happens once, below, so the outbound-NACK
            # cap is applied uniformly.
            nack_reason: str | None = None
            pt: str | None = None

            if kind == _KIND_ENCRYPTED_DM and self._nip44_only:
                nack_reason = (
                    "Your NIP-04 message was popped and removed — this channel "
                    "accepts only NIP-44. Use a modern Nostr client and resend."
                )
            else:
                try:
                    pt = self._decrypt_dm(
                        candidate, sender_hex, decrypt_privkey_hex=decrypt_privkey,
                    )
                except Exception:  # noqa: BLE001
                    pt = None
                    nack_reason = _NACK_TOKEN
                if pt is not None:
                    try:
                        payload = _parse_reply(pt)
                    except DuplicateFieldError as dup:
                        nack_reason = _repeated_field_nack(dup.keys)
                    else:
                        if payload is None:
                            nack_reason = (
                                "Your message was popped but held no fields. "
                                "Resend as a JSON object of text values, or as "
                                "lines of field_name = @@@value@@@"
                            )
                        elif payload.get("nonce", "") != nonce:
                            nack_reason = _NACK_TOKEN

            if nack_reason is None:
                # Valid match — pop it (ACK sent after a successful vault write)
                dm = candidate
                plaintext = pt
                self._pop_event(event_id)
                popped += 1
                break  # stop-at-match

            # Mismatch — pop + NIP-09 delete, NACK the sender up to the cap so
            # a flood of junk DMs can't be amplified into a flood of replies.
            if nacks_sent < _MAX_NACKS_PER_DRAIN:
                self._pop_event(event_id, sender_npub, nack_reason, target_relay=pinned)
                nacks_sent += 1
            else:
                self._pop_event(event_id)
            popped += 1

        logger.info(
            "Courier drain on %s: popped %d, match=%s",
            pinned, popped, "found" if dm else "none",
        )

        if dm is None:
            return {
                "success": False,
                "error_code": ErrorCode.COURIER_NOT_FOUND,
                "popped": popped,
                "error": (
                    f"Drained the pinned relay ({pinned}); none of the "
                    f"{popped} message(s) carried the expected session phrase. "
                    f"The queue is now empty of the sought reply — confirm the "
                    f"patron replied on {pinned}, or call {request_tool} for a "
                    f"fresh channel."
                ),
            }

        # dm is set ⇒ the match branch ran, which assigned a non-None plaintext.
        assert plaintext is not None

        # ── Match: consume one-time channel state (keyed by raw service) ──
        await self.close_channel(sender_npub, service)

        payload = _parse_reply(plaintext)
        if payload is None:
            self._send_error_dm(sender_npub, error_template)
            raise CourierValidationError(
                "Could not parse credentials from DM. "
                "Use the @@@ format from the welcome message, e.g.: "
                "field_name = @@@your_value@@@"
            )

        payload.pop("nonce", None)
        template = self._match_template(resolved_service, payload)

        # Merge-on-receive: a reply may carry a SUBSET of the template's fields
        # (e.g. one operator secret delivered later). Validate only the shape of
        # what arrived (partial=True) and merge it into any previously-stored
        # credentials instead of replacing the blob — a partial delivery must
        # never clobber fields it didn't carry, nor be rejected for fields it
        # omitted. Completeness ("all required present") is enforced by the
        # readiness gate over the merged vault, not here.
        try:
            delivered = validate_payload(payload, template, partial=True)
        except TemplateValidationError as exc:
            self._send_error_dm(sender_npub, template)
            raise CourierValidationError(str(exc)) from exc

        if not delivered:
            self._send_error_dm(sender_npub, template)
            raise CourierValidationError(
                "No known credential fields found in the reply. Expected one or "
                f"more of: {', '.join(template.fields.keys())}."
            )

        from tollbooth.credential_meta import strip_meta

        existing: dict[str, Any] = {}
        if self._credential_vault is not None:
            existing = await self._vault_fetch(template.service, sender_npub) or {}
        # Merge plain values only — delivery stamps are applied inside _vault_store.
        merged = {**strip_meta(existing), **delivered}

        # Store the MERGED blob, honestly report outcome. Stamp every field that
        # arrived in this reply (re-courier counts as a fresh delivery even when
        # the value is unchanged — "how old is this secret?" means last receipt).
        persisted = True
        if self._credential_vault is not None:
            persisted = await self._vault_store(
                template.service,
                sender_npub,
                merged,
                just_delivered=list(delivered.keys()),
            )

        # ACK only if persistence actually worked — telling the patron "got it"
        # when the vault write failed is the root of the lag-and-confusion bugs.
        if persisted:
            self._send_success_dm(sender_npub, target_relay=pinned)

        # Completeness report over the merged result (readiness is the real gate).
        required_fields = [n for n, s in template.fields.items() if s.required]
        still_missing_required = [
            n for n in required_fields if not str(merged.get(n, "")).strip()
        ]
        optional_missing = [
            n for n, s in template.fields.items()
            if not s.required and not str(merged.get(n, "")).strip()
        ]

        sensitive_count = sum(
            1 for name in delivered if template.fields.get(name, FieldSpec()).sensitive
        )

        return {
            "success": persisted or self._credential_vault is None,
            "service": template.service,
            "fields_received": len(delivered),
            "sensitive_fields": sensitive_count,
            "encryption": dm.get("encryption", "unknown"),
            "credentials": delivered,
            "stored_fields": sorted(merged.keys()),
            "still_missing_required": still_missing_required,
            "optional_missing": optional_missing,
            "persisted": persisted,
            "popped": popped,
            "error_code": None if persisted else "credential_vault_unavailable",
            "error": None if persisted else (
                "Credentials received and validated but the vault write "
                "failed, and the DM is gone from the relay. The sender must "
                "deliver them again on a fresh channel."
            ),
            "message": (
                f"Received {len(delivered)} field(s) for {template.service}."
                + (
                    (" Merged and stored." if persisted else
                     " The vault write failed, so nothing was kept. "
                     "The sender must deliver them again.")
                    if self._credential_vault is not None else ""
                )
                + " Relay copy deletion requested."
                + (
                    f" Still needed: {', '.join(still_missing_required)}."
                    if still_missing_required else " All required fields are now present."
                )
            ),
        }

    async def forget(
        self, sender_npub: str, *, service: str | None = None,
    ) -> dict[str, Any]:
        """Delete vaulted credentials for a patron.

        Useful when a patron rotates API keys and needs to re-deliver
        via the courier.

        Args:
            sender_npub: Patron's npub (bech32).
            service: Service name to forget.  If omitted and only one
                template is configured, that service is used.

        Returns:
            Dict with success and whether credentials were found.
        """
        if self._credential_vault is None:
            return {
                "success": False,
                "message": "No credential vault configured.",
            }

        resolved = self._resolve_service(service)
        if not resolved:
            return {
                "success": False,
                "message": "Cannot determine service. Provide a service name.",
            }

        deleted = await self._credential_vault.delete_credentials(
            resolved, sender_npub,
        )
        return {
            "success": True,
            "service": resolved,
            "deleted": deleted,
            "message": (
                f"Credentials for {resolved} from {sender_npub} "
                + ("deleted from vault." if deleted else "not found in vault.")
            ),
        }

    # ── Conversational DM helpers ─────────────────────────────────────

    def _send_success_dm(
        self, sender_npub: str, *, target_relay: str | None = None,
    ) -> None:
        """Send a success (ACK) DM to the patron after credential pickup.

        Non-fatal -- DM failure is logged but does not block the receive flow.
        When *target_relay* is set the ACK is published only on that relay
        (the pinned rendezvous relay the patron is already listening on).
        """
        success_text = (
            "\u2705 Your credentials have been securely stored. "
            "Your AI agent can now use them on your behalf.\n\n"
            "This message thread is no longer needed — "
            "the relay copy of your credentials has been deleted."
        )
        try:
            self.send_dm(sender_npub, success_text, target_relay=target_relay)
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "Success DM to %s failed (non-fatal): %s",
                sender_npub[:20], exc,
            )

    def _pop_event(
        self,
        event_id: str,
        reply_npub: str | None = None,
        reason: str | None = None,
        *,
        target_relay: str | None = None,
    ) -> None:
        """Pop a DM from the local queue and relay.

        Unconditionally consumes the event: adds to ``_consumed_ids``,
        removes from ``_received_events``, and sends a NIP-09 deletion
        request to all relays.

        If *reply_npub* and *reason* are provided, sends an acknowledgement
        (NACK) DM to the sender explaining why the message was popped.
        When *target_relay* is set the NACK is published only on that relay.
        Acknowledgement failures are non-fatal.
        """
        if not event_id:
            return

        with self._lock:
            self._consumed_ids.add(event_id)
            self._received_events = [
                e for e in self._received_events
                if e.get("id", "") != event_id
            ]

        self._request_deletion(event_id)

        if reply_npub and reason:
            try:
                self.send_dm(reply_npub, reason, target_relay=target_relay)
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "Ack DM to %s failed (non-fatal): %s",
                    reply_npub[:20], exc,
                )

    def _send_error_dm(
        self,
        sender_npub: str,
        template: CredentialTemplate | None,
    ) -> None:
        """Send an error DM to the patron when credential parsing fails.

        Non-fatal -- DM failure is logged but does not mask the real error.
        """
        if template is not None:
            instructions = render_delimited_instructions(template)
        else:
            instructions = "(see the welcome message for the expected format)"

        error_text = (
            "\u26a0\ufe0f I couldn\u2019t process your credentials. "
            "The message didn\u2019t match the expected format.\n\n"
            "Please reply using the @@@ format \u2014 paste each value "
            "between the markers:\n\n"
            f"{instructions}\n\n"
            "Copy the template above, paste your values between "
            "the @@@ markers, and send it back."
        )
        try:
            self.send_dm(sender_npub, error_text)
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "Error DM to %s failed (non-fatal): %s",
                sender_npub[:20], exc,
            )

    def _resolve_error_template(
        self, service: str | None,
    ) -> CredentialTemplate | None:
        """Resolve a template for error DM instructions (best-effort)."""
        resolved = self._resolve_service(service)
        if resolved and resolved in self._templates:
            return self._templates[resolved]
        return None

    def _resolve_service(self, service: str | None) -> str | None:
        """Resolve service name, defaulting to the single template if only one."""
        if service and service in self._templates:
            return service
        if len(self._templates) == 1:
            return next(iter(self._templates.keys()))
        return service

    async def _resolve_pinned_record(
        self, sender_npub: str, service: str, nonce: str, *, bound_to: str = "",
    ) -> tuple[str | None, str | None]:
        """Resolve and verify the pinned rendezvous relay for a courier channel.

        Looks up the pending record for ``(sender_npub, service)``, verifies
        the supplied *nonce* matches it and has not expired, and returns the
        pinned rendezvous relay the original request committed to. A channel
        opened ``bound_to`` a holder connection resolves only for that same
        connection; any other caller gets the nonce-mismatch answer, which
        reveals nothing. Performs
        cold-start recovery from the vault (restoring the in-memory nonce,
        pin, and ephemeral agent key) when the in-memory state is gone after
        a process restart. A self-DM channel whose pending nonce is already
        in memory still re-reads the vault when the one-time delivery key
        is missing, so the drain can query that key's ``#p`` tag.

        This is the gate for the deterministic Secure Courier retrieve path:
        the client names ``(sender_npub, service, nonce)`` and the drain
        targets exactly the one relay returned here — no guessing, no fan-out.

        Returns:
            ``(pinned_relay, None)`` on success, or ``(None, error_code)``
            where ``error_code`` is one of ``ErrorCode.COURIER_NO_PENDING_RECORD``
            / ``COURIER_NONCE_MISMATCH`` / ``COURIER_TOKEN_EXPIRED`` /
            ``COURIER_NO_PINNED_RELAY`` /
            ``COURIER_SELF_DM_DELIVERY_KEY_MISSING``.
        """
        # Key by the RAW service — open_channel stores the pending record
        # under the exact service string the request used (see open_channel:
        # self._pending_nonces[(recipient_npub, service)] and
        # __pending__{service}). _resolve_service is intentionally NOT applied
        # here: for the proof service it would collapse to a credential
        # template name when only one is configured, breaking the lookup.
        nonce_key = (sender_npub, service)

        expected = self._pending_nonces.get(nonce_key)
        pinned = self._pinned_relays.get(nonce_key)

        # Cold-start recovery: rehydrate from the __pending__ vault blob when
        # in-memory state was lost to a restart (mirrors open_channel's write).
        if (expected is None or pinned is None) and self._credential_vault is not None:
            pending = await self._vault_fetch(
                f"__pending__{service}", sender_npub,
            )
            if pending and "nonce" in pending:
                # JSON round-trips numbers as strings; coerce before comparing
                # (a bare str would raise "float > str" at runtime).
                p_expiry = float(pending.get("expiry", 0) or 0)
                if time.time() > p_expiry:
                    await self._delete_pending_if_same(sender_npub, service, str(pending["nonce"]))
                    return None, ErrorCode.COURIER_TOKEN_EXPIRED
                self._adopt_pending(nonce_key, pending)
                expected = self._pending_nonces[nonce_key]
                pinned = self._pinned_relays.get(nonce_key)
        elif expected is not None and nonce != expected[0] and self._credential_vault is not None:
            # This process may remember a channel another process has since
            # replaced. The vault holds the current one; a nonce that matches
            # it is the right nonce, whatever this process remembers.
            pending = await self._vault_fetch(f"__pending__{service}", sender_npub)
            if pending and pending.get("nonce") == nonce:
                self._adopt_pending(nonce_key, pending)
                expected = self._pending_nonces[nonce_key]
                pinned = self._pinned_relays.get(nonce_key)

        if expected is None:
            return None, ErrorCode.COURIER_NO_PENDING_RECORD

        expected_phrase, expiry = expected
        if time.time() > expiry:
            self._pending_nonces.pop(nonce_key, None)
            self._pinned_relays.pop(nonce_key, None)
            self._bound_to.pop(nonce_key, None)
            await self._delete_pending_if_same(sender_npub, service, expected_phrase)
            return None, ErrorCode.COURIER_TOKEN_EXPIRED

        if nonce != expected_phrase or self._bound_to.get(nonce_key, "") != bound_to:
            return None, ErrorCode.COURIER_NONCE_MISMATCH

        if not pinned:
            return None, ErrorCode.COURIER_NO_PINNED_RELAY

        # Drain queries ``#p`` for the operator pubkey plus every loaded
        # delivery key. A self-DM reply is addressed to the one-time key, so
        # restore that key from the vault before the drain even when the
        # pending nonce and pin are already in memory.
        if not await self._restore_self_dm_delivery_key(sender_npub, service, nonce):
            return None, ErrorCode.COURIER_SELF_DM_DELIVERY_KEY_MISSING

        return pinned, None

    # ── Vault helpers ──────────────────────────────────────────────────

    async def _delete_pending_if_same(self, npub: str, service: str, nonce: str) -> None:
        """Drop the vault's pending record for a channel, but only if it is still
        the request ``nonce`` that this process found expired.

        The vault is shared by every process of the operator. A process that
        remembers an expired request may be looking at a record another process
        has since replaced with a fresh one; deleting by key alone would remove
        that fresh request. Best-effort: a vault failure is logged, not raised.
        """
        if self._credential_vault is None:
            return
        try:
            current = await self._vault_fetch(f"__pending__{service}", npub)
            if current is None or str(current.get("nonce")) != nonce:
                return
            await self._credential_vault.delete_credentials(f"__pending__{service}", npub)
        except Exception:
            logger.debug(
                "best-effort __pending__ cleanup (expired) failed", exc_info=True,
            )


    async def _vault_fetch(
        self, service: str, sender_npub: str,
    ) -> dict[str, Any] | None:
        """Fetch and decrypt credentials from the vault.

        May include the reserved ``__meta__`` key (delivery timestamps).
        Callers that need plain field values should run ``strip_meta`` first.
        """
        assert self._credential_vault is not None
        blob = await self._credential_vault.fetch_credentials(service, sender_npub)
        if blob is None:
            return None
        try:
            plaintext = self._vault_decrypt(blob)
            creds = json.loads(plaintext)
            if isinstance(creds, dict):
                return creds
            logger.warning("Vault blob decoded to non-dict, ignoring")
            return None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Vault credential decryption failed: %s", exc)
            return None

    async def _vault_store(
        self,
        service: str,
        sender_npub: str,
        credentials: dict[str, Any],
        *,
        just_delivered: list[str] | None = None,
    ) -> bool:
        """Encrypt and store credentials in the vault.

        Stamps ``__meta__.delivered_at`` for newly delivered fields so
        listings can answer "how old is this secret?" (issue #166).  When
        *just_delivered* is given those names get a fresh timestamp; when
        omitted, any field whose value changed vs. the prior blob is stamped
        and unchanged fields keep their prior timestamp.

        Returns True if the write actually reached Neon, False if it failed
        (vault unreachable, schema not provisioned, permission denied, etc.).
        Callers MUST propagate this honestly in their response — same lesson
        as the 0.30.0 `_vault_unavailable` guards for the ledger path:
        telling a caller "stored" when the row isn't there leads to the
        state-lag class of bugs where `get_patron_onboarding_status`
        keeps reporting "missing" while the user sees "accepted" messaging.
        """
        assert self._credential_vault is not None
        try:
            from tollbooth.credential_meta import apply_delivery_timestamps

            previous = await self._vault_fetch(service, sender_npub)
            stamped = apply_delivery_timestamps(
                credentials,
                previous=previous,
                just_delivered=just_delivered,
            )
            plaintext = json.dumps(stamped)
            blob = self._vault_encrypt(plaintext)
            await self._credential_vault.store_credentials(
                service, sender_npub, blob,
            )
            logger.info(
                "Credentials for %s/%s stored in vault", service, sender_npub[:16],
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Vault credential storage failed for %s/%s: %s: %s. "
                "Caller will surface this as persisted=false; the credential "
                "is NOT in Neon and the agent should retry receive_credentials.",
                service, sender_npub[:16], type(exc).__name__, exc,
            )
            return False

    def _vault_cipher(self) -> Any:
        """Lazily build the AES-256-GCM vault cipher from the operator's key.

        Same primitive the ledger uses (``VaultCipher``) — authenticated
        encryption with a tamper-evident tag, keyed by HKDF-SHA256 from the
        operator's nsec.
        """
        if self._vault_cipher_obj is None:
            from tollbooth.vault_encryption import VaultCipher
            self._vault_cipher_obj = VaultCipher(nsec_hex=self._privkey_hex)
        return self._vault_cipher_obj

    def _vault_encrypt(self, plaintext: str) -> str:
        """Encrypt plaintext for vault storage with AES-256-GCM (operator key).

        Replaces the legacy unauthenticated NIP-04 AES-256-CBC self-encryption:
        credentials, OAuth tokens, and the ephemeral agent nsec were malleable
        (no MAC) under CBC. GCM is tamper-evident.
        """
        return self._vault_cipher().encrypt(plaintext)

    def _vault_decrypt(self, blob: str) -> str:
        """Decrypt a vault blob — GCM for current blobs, NIP-04 for legacy ones.

        Blobs written before the GCM migration are NIP-04 AES-256-CBC and carry
        a ``?iv=`` segment — a reliable discriminator (base64 decoding is too
        lenient to distinguish the two formats). Legacy blobs decrypt here and
        re-encrypt with GCM on the next store, aging the unauthenticated
        population out. New writes are always GCM.
        """
        if "?iv=" in blob:
            # Legacy NIP-04 AES-256-CBC blob — migrate on next store.
            if not _HAS_NIP04:
                raise RuntimeError("NIP-04 module required to read legacy vault blob")
            return _nip04_decrypt(blob, self._privkey_hex, self._pubkey_hex)
        return self._vault_cipher().decrypt(blob)

    # ── Template matching ───────────────────────────────────────────

    def _match_template(
        self, service: str | None, payload: dict,
    ) -> CredentialTemplate:
        """Find the matching template for a payload."""
        # Exact match by service name
        if service and service in self._templates:
            return self._templates[service]

        # Single-template shortcut: if only one template, use it
        if len(self._templates) == 1:
            return next(iter(self._templates.values()))

        # Try to match by field names
        payload_fields = {
            k for k in payload if k not in {"service", "version"}
        }
        for tmpl in self._templates.values():
            template_fields = set(tmpl.fields.keys())
            if payload_fields.issubset(template_fields):
                return tmpl

        available = ", ".join(sorted(self._templates.keys()))
        raise CourierValidationError(
            f"Cannot match payload to a template. "
            f"Include a 'service' field or available services: {available}"
        )

    def _start_subscription(self) -> None:
        """Start relay subscription and wait for it to complete.

        Runs synchronously so that ``open_channel()`` returns with the
        buffer already populated.  Relay timeouts keep this bounded.
        """
        self._subscribe_to_relays()

    def _subscribe_to_relays(
        self, relays: list[str] | None = None,
    ) -> dict[str, tuple[bool, str]]:
        """Subscribe to relays for DMs addressed to us.

        Uses multiple REQ filters to cover both NIP-04 (kind 4) and
        NIP-17 (kind 1059) DMs.  NIP-17 gift wraps may use a random
        ``p`` tag for metadata protection (per the NIP-17 spec), so we
        include a broad filter without a ``#p`` constraint — tightly
        limited — to catch those events too.

        Args:
            relays: Specific relays to subscribe to. Defaults to all
                configured relays. The Secure Courier retrieve path passes
                a single pinned rendezvous relay here so the drain touches
                only the relay the original request committed to.

        Returns:
            Per-relay ``{url: (connected, error)}``.
        """
        target_relays = relays if relays is not None else self._relays
        since = int(time.time()) - self._freshness_window

        # Always subscribe to both NIP-04 and NIP-17 events.
        # Even in nip44_only mode we listen for kind 4 so we can
        # surface a clear rejection message during decrypt.

        # Collect pubkeys to listen for: operator + any active ephemeral agents.
        # This runs in a worker thread (see open_channel/receive), so snapshot
        # the ephemeral-agent values under the lock — a concurrent open_channel
        # or cold-start restore may insert while we iterate.
        listen_pubkeys = [self._pubkey_hex]
        with self._lock:
            agent_keys = list(self._ephemeral_agents.values())
        for agent_key in agent_keys:
            listen_pubkeys.append(agent_key.public_key.hex())

        # Filter 1: NIP-04 DMs addressed to us (p-tag match)
        filter_nip04: dict[str, Any] = {
            "kinds": [_KIND_ENCRYPTED_DM],
            "#p": listen_pubkeys,
            "since": since,
            "limit": 50,
        }
        # Filter 2: NIP-17 gift wraps addressed to us (p-tag match)
        # NIP-17 spec requires the outer gift wrap p-tag to be the real
        # recipient (for relay routing).  A previous broad filter without
        # a #p constraint pulled in wraps addressed to other users, causing
        # ECDH/MAC failures on decrypt.
        filter_giftwrap_tagged: dict[str, Any] = {
            "kinds": [_KIND_GIFT_WRAP],
            "#p": listen_pubkeys,
            "since": since - _PEER_WRAP_BACKDATE_SECONDS,  # peers backdate wraps
            "limit": 50,
        }

        filters = [filter_nip04, filter_giftwrap_tagged]
        sub_id = f"courier-{int(time.time())}"

        reachability: dict[str, tuple[bool, str]] = {}
        for relay_url in target_relays:
            try:
                self._subscribe_one_relay(relay_url, sub_id, filters)
                reachability[relay_url] = (True, "")
            except Exception as exc:  # noqa: BLE001
                # Non-fatal for a broadcast drain, but NOT nothing: on a pinned
                # rendezvous drain, an unreachable relay is the whole answer.
                # Swallowing it here is what let "the relay is down" masquerade
                # as "the patron never replied".
                logger.debug(
                    "Relay subscription %s failed (non-fatal): %s",
                    relay_url, exc,
                )
                reachability[relay_url] = (False, str(exc))
        return reachability

    def _subscribe_one_relay(
        self,
        relay_url: str,
        sub_id: str,
        filters: list[dict[str, Any]] | dict[str, Any],
    ) -> None:
        """Subscribe to one relay and collect events.

        Args:
            relay_url: WebSocket URL of the relay.
            sub_id: Subscription identifier.
            filters: One filter dict or a list of filter dicts.
                The Nostr protocol supports multiple filters in a single
                REQ — events matching ANY filter are returned.
        """
        if isinstance(filters, dict):
            filters = [filters]

        sslopt: dict[str, Any] = {}
        ws = create_connection(relay_url, timeout=_DEFAULT_SUBSCRIBE_TIMEOUT, sslopt=sslopt)
        try:
            # Send REQ with all filters: ["REQ", sub_id, filter1, filter2, ...]
            req_msg = json.dumps(["REQ", sub_id, *filters])
            ws.send(req_msg)

            # Read events until EOSE or timeout
            ws.settimeout(_DEFAULT_SUBSCRIBE_TIMEOUT)
            while True:
                try:
                    raw = ws.recv()
                except Exception:  # noqa: BLE001
                    break

                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                if not isinstance(msg, list) or len(msg) < 2:
                    continue

                msg_type = msg[0]

                if msg_type == "EVENT" and len(msg) >= 3:
                    event_data = msg[2]
                    if isinstance(event_data, dict):
                        event_data["_relay"] = relay_url
                        with self._lock:
                            self._received_events.append(event_data)

                elif msg_type == "EOSE" or msg_type == "CLOSED" or msg_type == "NOTICE":
                    break

            # Send CLOSE
            close_msg = json.dumps(["CLOSE", sub_id])
            ws.send(close_msg)
        finally:
            ws.close()

    def _fetch_dms_from_relays(
        self, relays: list[str] | None = None,
    ) -> dict[str, tuple[bool, str]]:
        """One-shot fetch of recent DMs.

        Defaults to all configured relays; pass a single-element list to
        drain only a pinned rendezvous relay.

        Returns:
            Per-relay ``{url: (connected, error)}``. A pinned drain uses this
            to tell an unreachable rendezvous from an empty one.
        """
        return self._subscribe_to_relays(relays)

    def _find_dm_candidates(self, sender_hex: str) -> list[dict[str, Any]]:
        """Take the unconsumed DMs from one sender, newest first.

        The queue is shared by every patron, so each drain takes only its
        own sender's DMs. A NIP-17 gift wrap names its sender only inside
        the seal, so each wrap is opened that far and routed:

        - from ``sender_hex``: a candidate;
        - from another npub, sent within the channel lifetime
          (``freshness_window``): left for that npub's own drain;
        - anything else (unreadable, or too old or too new to answer any
          open channel): junk, popped here so the queue cannot fill.

        A wrap addressed to a key this process does not hold is left alone.
        """
        now = int(time.time())
        with self._lock:
            unconsumed = [
                e for e in self._received_events
                if e.get("id", "") not in self._consumed_ids
            ]
            keys = {self._pubkey_hex: self._privkey_hex}
            for agent_key in self._ephemeral_agents.values():
                keys[agent_key.public_key.hex()] = agent_key.hex()

        candidates: list[dict[str, Any]] = []
        junk: list[str] = []
        for event in unconsumed:
            kind = event.get("kind", 0)
            if kind == _KIND_ENCRYPTED_DM:
                # NIP-04: the sender is the event's own pubkey.
                if event.get("pubkey", "") == sender_hex:
                    candidates.append(event)
            elif kind == _KIND_GIFT_WRAP:
                route = self._route_gift_wrap(event, sender_hex, keys, now)
                if route == "mine":
                    candidates.append(event)
                elif route == "junk":
                    junk.append(event.get("id", ""))

        for event_id in junk:
            self._pop_event(event_id)
        candidates.sort(key=lambda e: e.get("created_at", 0), reverse=True)
        logger.info(
            "_find_dm_candidates: sender=%s, %d candidate(s), %d junk popped, %d unconsumed",
            sender_hex[:16], len(candidates), len(junk), len(unconsumed),
        )
        return candidates

    def _route_gift_wrap(
        self,
        event: dict[str, Any],
        sender_hex: str,
        keys: dict[str, str],
        now: int,
    ) -> str:
        """``"mine"``, ``"theirs"`` or ``"junk"`` for one gift wrap.

        Reads the seal's pubkey to name the sender, and for another sender
        the private DM's own ``created_at`` (the wrap's and seal's are
        backdated by peers under NIP-59; the DM's is not). The seal's signature is
        checked later, by the drain that takes the wrap.
        """
        if not _HAS_NIP44:
            return "mine"  # Cannot open it here; the drain reports why.
        recipient = next(
            (t[1] for t in event.get("tags", []) if len(t) > 1 and t[0] == "p"), "",
        )
        privkey_hex = keys.get(recipient)
        if privkey_hex is None:
            return "theirs"
        try:
            seal = json.loads(_nip44_decrypt(
                event.get("content", ""), privkey_hex, event.get("pubkey", ""),
            ))
            seal_pubkey = seal.get("pubkey", "")
            if seal.get("kind") != _KIND_SEAL or not seal_pubkey:
                return "junk"
            if seal_pubkey == sender_hex:
                return "mine"
            rumor = json.loads(_nip44_decrypt(
                seal.get("content", ""), privkey_hex, seal_pubkey,
            ))
            sent = int(rumor.get("created_at"))
        except Exception:  # noqa: BLE001 — unreadable is junk, whatever the cause
            return "junk"
        if now - self._freshness_window <= sent <= now + _CLOCK_SKEW_SECONDS:
            return "theirs"
        return "junk"

    def _decrypt_dm(
        self,
        event: dict[str, Any],
        sender_hex: str,
        *,
        decrypt_privkey_hex: str | None = None,
    ) -> str:
        """Decrypt a DM event (NIP-04 or NIP-17 gift wrap).

        Args:
            event: The raw Nostr event dict.
            sender_hex: Expected sender pubkey (hex).
            decrypt_privkey_hex: If provided, use this private key for
                decryption instead of the operator's key.  Used when an
                ephemeral agent key was used for the channel.

        Returns the plaintext content string.
        """
        kind = event.get("kind", 0)

        if kind == _KIND_GIFT_WRAP:
            return self._unwrap_gift_wrap(
                event, sender_hex,
                decrypt_privkey_hex=decrypt_privkey_hex,
            )

        if kind == _KIND_ENCRYPTED_DM:
            return self._decrypt_nip04_dm(
                event, sender_hex,
                decrypt_privkey_hex=decrypt_privkey_hex,
            )

        raise CourierValidationError(f"Unexpected event kind: {kind}")

    def _decrypt_nip04_dm(
        self,
        event: dict[str, Any],
        sender_hex: str,
        *,
        decrypt_privkey_hex: str | None = None,
    ) -> str:
        """Decrypt a NIP-04 kind 4 DM."""
        if self._nip44_only:
            raise CourierValidationError(
                "NIP-04 DMs rejected — this operator requires NIP-44 "
                "(NIP-17 gift wrap). Please use a modern Nostr client."
            )

        if not _HAS_NIP04:
            raise CourierValidationError(
                "NIP-04 decryption not available. Install cryptography."
            )

        privkey_hex = decrypt_privkey_hex or self._privkey_hex
        content = event.get("content", "")
        try:
            plaintext = _nip04_decrypt(content, privkey_hex, sender_hex)
        except Exception as exc:
            raise CourierValidationError(
                f"NIP-04 decryption failed: {exc}"
            ) from exc

        # A kind-4 DM is signed by the sender directly; verify and surface it.
        event["_sender_event_id"] = _verify_signed_layer(event, "DM")
        event["_sender_sig"] = event["sig"]
        event["_sender_event"] = {k: event[k] for k in _SIGNED_EVENT_FIELDS}
        event["encryption"] = "nip04"
        logger.info(
            "Received NIP-04 DM (legacy). Consider upgrading to a "
            "NIP-17/NIP-44 capable client."
        )
        return plaintext

    def _unwrap_gift_wrap(
        self,
        event: dict[str, Any],
        sender_hex: str,
        *,
        decrypt_privkey_hex: str | None = None,
    ) -> str:
        """Unwrap a NIP-17 gift wrap (kind 1059 → kind 13 → kind 14).

        NIP-17 uses three layers:
        1. Gift wrap (kind 1059): encrypted to recipient with random key
        2. Seal (kind 13): encrypted to recipient with sender's key
        3. Private DM (kind 14): plaintext content

        The gift wrap is encrypted with NIP-44 using a random one-time key,
        so we decrypt with our privkey + the gift wrap's pubkey.

        Args:
            event: The raw gift wrap event dict.
            sender_hex: Expected sender pubkey (hex).
            decrypt_privkey_hex: If provided, use this private key for
                decryption instead of the operator's key.
        """
        if not _HAS_NIP44:
            raise CourierValidationError(
                "NIP-44 decryption not available for gift wrap unwrapping."
            )

        privkey_hex = decrypt_privkey_hex or self._privkey_hex

        # Layer 1: Decrypt gift wrap content with our privkey + wrap pubkey
        wrap_pubkey = event.get("pubkey", "")
        wrap_content = event.get("content", "")

        try:
            seal_json = _nip44_decrypt(
                wrap_content, privkey_hex, wrap_pubkey,
            )
        except Exception as exc:
            raise CourierValidationError(
                f"Gift wrap decryption failed: {exc}"
            ) from exc

        # Layer 2: Parse seal event
        try:
            seal = json.loads(seal_json)
        except json.JSONDecodeError as exc:
            raise CourierValidationError(
                f"Seal is not valid JSON: {exc}"
            ) from exc

        if seal.get("kind") != _KIND_SEAL:
            raise CourierValidationError(
                f"Expected kind {_KIND_SEAL} seal, got kind {seal.get('kind')}"
            )

        # Verify sender identity from seal
        seal_pubkey = seal.get("pubkey", "")
        if seal_pubkey != sender_hex:
            raise CourierValidationError(
                f"Seal sender {_hex_to_npub(seal_pubkey) if _HAS_PYNOSTR else seal_pubkey} "
                f"does not match expected sender. "
                f"DM may be from a different npub."
            )

        # The seal is the one layer the SENDER signed (the wrap is signed by
        # a throwaway key). Verify that signature and surface it: it is the
        # patron's proof of possession that a proof grant later attests.
        event["_sender_event_id"] = _verify_signed_layer(seal, "seal")
        event["_sender_sig"] = seal["sig"]
        event["_sender_event"] = {k: seal[k] for k in _SIGNED_EVENT_FIELDS}

        # Layer 3: Decrypt seal content with our privkey + sender pubkey
        try:
            dm_json = _nip44_decrypt(
                seal.get("content", ""), privkey_hex, seal_pubkey,
            )
        except Exception as exc:
            raise CourierValidationError(
                f"Seal decryption failed: {exc}"
            ) from exc

        try:
            dm = json.loads(dm_json)
        except json.JSONDecodeError as exc:
            raise CourierValidationError(
                f"DM is not valid JSON: {exc}"
            ) from exc

        if dm.get("kind") != _KIND_PRIVATE_DM:
            raise CourierValidationError(
                f"Expected kind {_KIND_PRIVATE_DM} DM, got kind {dm.get('kind')}"
            )

        event["encryption"] = "nip44"
        # Propagate the real timestamp from the inner DM to the outer event
        # so callers see when the message was actually sent, not the fuzzed
        # gift-wrap timestamp
        inner_created_at = dm.get("created_at")
        if inner_created_at:
            event["created_at"] = inner_created_at
        return dm.get("content", "")

    def _request_deletion(self, event_id: str) -> None:
        """Publish a NIP-09 deletion request for a consumed event.

        Fire-and-forget in a daemon thread.
        """
        if not _HAS_PYNOSTR:
            return

        try:
            event = Event(
                kind=_KIND_DELETION,
                content="credential received",
                tags=[["e", event_id]],
                pubkey=self._pubkey_hex,
                created_at=int(time.time()),
            )
            event.sign(self._privkey_hex)
            message = event.to_message()

            thread = threading.Thread(
                target=self._publish_to_relays,
                args=(message,),
                daemon=True,
            )
            thread.start()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to create deletion event: %s", exc)

    @staticmethod
    def _event_id_of(message: str) -> str:
        """Pull the event id out of an ``["EVENT", {...}]`` relay message."""
        try:
            parsed = json.loads(message)
        except (json.JSONDecodeError, TypeError):
            return ""
        if isinstance(parsed, list) and len(parsed) >= 2 and isinstance(parsed[1], dict):
            return str(parsed[1].get("id", ""))
        return ""

    def _await_ok_ack(
        self, ws: Any, event_id: str, relay_url: str,
    ) -> tuple[bool, str]:
        """Read frames until THIS event's OK arrives.

        Only ``["OK", <event_id>, true]`` counts as accepted. Silence is not
        consent, a NOTICE is not consent, and an OK for somebody else's event
        is not consent — the courier pins the relay that "accepted" the
        challenge, so a publish wrongly scored as accepted pins a rendezvous
        that never stored the DM and the patron is told to reply somewhere
        the message does not exist.

        Returns:
            ``(accepted, detail)``.
        """
        deadline = time.monotonic() + _PUBLISH_ACK_TIMEOUT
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
                # Relays explain refusals here (rate limits, spam policy, size).
                # It is the single most useful line when a publish goes wrong,
                # and it used to be scored as success and thrown away.
                logger.info(
                    "Relay %s NOTICE while publishing %s: %s",
                    relay_url, event_id[:12] or "event", str(frame[1:])[:200],
                )
                continue
            if (frame[0] == "OK" and len(frame) >= 3
                    and (not event_id or frame[1] == event_id)):
                detail = str(frame[3]) if len(frame) > 3 else ""
                if not bool(frame[2]):
                    logger.warning(
                        "Relay %s REJECTED %s: %s",
                        relay_url, event_id[:12] or "event", detail,
                    )
                return bool(frame[2]), detail
            # Anything else — including an OK for a different event — proves
            # nothing about ours. Keep reading.

        detail = f"no OK for {event_id[:12] or 'event'} within {_PUBLISH_ACK_TIMEOUT}s"
        if last_frame:
            detail += f"; last frame: {last_frame[:160]}"
        logger.warning("Relay %s did not acknowledge: %s", relay_url, detail)
        return False, detail

    def _publish_to_relays(
        self, message: str,
    ) -> list[tuple[str, bool, str]]:
        """Send an event to all configured relays.

        Returns:
            List of ``(relay_url, accepted, detail)`` tuples. *accepted* is
            ``True`` only when that relay returned ``["OK", <this event's id>,
            true, ...]``; silence and NOTICEs are failures, not successes.
        """
        results: list[tuple[str, bool, str]] = []
        sslopt: dict[str, Any] = {}
        event_id = self._event_id_of(message)
        for relay_url in self._relays:
            try:
                ws = create_connection(
                    relay_url, timeout=_DEFAULT_SUBSCRIBE_TIMEOUT, sslopt=sslopt,
                )
                try:
                    ws.send(message)
                    ok, detail = self._await_ok_ack(ws, event_id, relay_url)
                    if not ok:
                        note_relay_failure(relay_url, "send")
                    results.append((relay_url, ok, detail))
                finally:
                    ws.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "Relay publish %s failed (non-fatal): %s", relay_url, exc,
                )
                note_relay_failure(relay_url, "send")
                results.append((relay_url, False, str(exc)))
        return results

    def _publish_to_one_relay(
        self, message: str, relay_url: str,
    ) -> tuple[bool, str]:
        """Send an event to exactly one relay.

        Used by the rendezvous-pinning publish path: the courier commits
        the first relay that accepts the challenge as the per-conversation
        rendezvous and embeds it in the DM body before publishing.

        Returns:
            ``(accepted, detail)`` — ``accepted`` is True ONLY when the relay
            returned ``["OK", <this event's id>, true, ...]``. Silence, a
            NOTICE, and an OK for another event are all failures: this is the
            publish whose success decides the pinned rendezvous.
        """
        sslopt: dict[str, Any] = {}
        try:
            ws = create_connection(
                relay_url, timeout=_DEFAULT_SUBSCRIBE_TIMEOUT, sslopt=sslopt,
            )
            try:
                ws.send(message)
                ok, detail = self._await_ok_ack(
                    ws, self._event_id_of(message), relay_url,
                )
                if not ok:
                    note_relay_failure(relay_url, "send")
                return ok, detail
            finally:
                ws.close()
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "Single-relay publish %s failed (non-fatal): %s", relay_url, exc,
            )
            return False, str(exc)

    def _relay_serves_dm_reads(self, relay_url: str) -> tuple[bool, str]:
        """Will this relay serve DM subscriptions back to us?

        A relay that accepts a kind-4/1059 write but refuses the matching
        read is a black hole: the courier pins it as the rendezvous, the
        welcome DM lands there and nobody — the recipient's client included —
        can ever fetch it. ``wss://nos.lol`` is exactly this shape today: it
        answers every DM filter with ``CLOSED auth-required`` and then
        rejects every NIP-42 AUTH with "relay needs serviceUrl to be
        configured", so the gate can never be passed by anyone.

        The probe is the drain's own filter (``_subscribe_to_relays``) with a
        limit of one: only an ``EOSE`` (or a delivered ``EVENT``) proves the
        relay will answer it. A ``CLOSED`` and silence are both refusals —
        the same "silence is not consent" rule the publish ack follows. A
        ``NOTICE`` is read past, not scored, for the same reason it is there:
        it is the relay explaining itself, not answering.

        Verdicts are cached process-wide for ``_DM_READ_PROBE_TTL`` seconds.

        Returns:
            ``(serves, detail)``.
        """
        now = time.monotonic()
        with self._lock:
            cached = self._dm_read_probe_cache.get(relay_url)
            if cached is not None and now < cached[1]:
                return cached[0], cached[2]

        serves, detail = self._probe_dm_reads(relay_url)
        with self._lock:
            self._dm_read_probe_cache[relay_url] = (
                serves, now + _DM_READ_PROBE_TTL, detail,
            )
        return serves, detail

    def _probe_dm_reads(self, relay_url: str) -> tuple[bool, str]:
        """Uncached half of :meth:`_relay_serves_dm_reads` — one REQ, one verdict.

        A relay that says (NIP-11) it keeps events only in memory is refused
        first: it would answer this REQ and the publish, then lose the DM.
        """
        refusal = relay_refusal(
            relay_url,
            dm_kinds=(_KIND_ENCRYPTED_DM, _KIND_GIFT_WRAP),
            min_retention_seconds=DM_EXPIRES_IN,
        )
        if refusal is not None:
            return False, f"will not hold DMs: {refusal}"
        sub_id = f"rvz-{int(time.time() * 1000) % 10_000_000}"
        filt = {
            "kinds": [_KIND_ENCRYPTED_DM, _KIND_GIFT_WRAP],
            "#p": [self._pubkey_hex],
            "limit": 1,
        }
        try:
            ws = create_connection(
                relay_url, timeout=_DEFAULT_SUBSCRIBE_TIMEOUT, sslopt={},
            )
        except Exception as exc:  # noqa: BLE001
            return False, f"connect failed: {exc}"

        last_frame = ""
        try:
            ws.send(json.dumps(["REQ", sub_id, filt]))
            deadline = time.monotonic() + _DEFAULT_SUBSCRIBE_TIMEOUT
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False, f"no EOSE within {_DEFAULT_SUBSCRIBE_TIMEOUT}s"
                ws.settimeout(remaining)
                try:
                    raw = ws.recv()
                except Exception as exc:  # noqa: BLE001
                    return False, f"read failed: {type(exc).__name__}: {exc}"
                last_frame = str(raw)
                try:
                    frame = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(frame, list) or not frame:
                    continue
                if frame[0] in ("EOSE", "EVENT"):
                    return True, ""
                if frame[0] == "NOTICE":
                    logger.info(
                        "Relay %s NOTICE while probing DM reads: %s",
                        relay_url, str(frame[1:])[:200],
                    )
                    continue
                if frame[0] == "CLOSED":
                    return False, f"refused DM filter: {last_frame[:160]}"
        finally:
            try:
                ws.send(json.dumps(["CLOSE", sub_id]))
            except Exception:  # noqa: BLE001, S110
                pass
            ws.close()

