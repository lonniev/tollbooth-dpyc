"""Npub-ownership proof tool bodies (audit M2.1f Phase 2).

Extracted verbatim from the ``request_npub_proof`` / ``receive_npub_proof`` /
``check_proof_status`` closures in ``register_standard_tools``. These are
orchestrators over ``NostrCredentialExchange`` internals (the deterministic,
nonce-scoped drain loop) plus the proven-npub cache — §2-sensitive identity
code, so the move is behavior-preserving: ``resolve_npub`` became
``rt.resolve_npub`` and the ``_PROOF_SERVICE`` closure local became the module
constant below; nothing else changed. The drain loop is pinned by
``tests/test_proof_tools_characterization.py``. ``register`` (at the bottom)
puts the three tools on the wire around these bodies.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time as _time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from tollbooth.constants import ErrorCode as _EC_MODULE
from tollbooth.nostr_credentials import CourierChannelBusy, CourierUnreachableError

if TYPE_CHECKING:
    from tollbooth.runtime import OperatorRuntime

_EC_UNREACHABLE = _EC_MODULE.COURIER_RELAY_UNREACHABLE

logger = logging.getLogger(__name__)

# The credential-template service name the proof challenge/response rides on.
# Channel state is keyed by this raw service (matching open_channel and
# _resolve_pinned_record), never a resolved credential template.
PROOF_SERVICE = "npub_ownership"
# Relay-visible marker on an Allow Access challenge's kind-1059 gift wrap.
# tollbooth-watchifier subscribes
# {kinds: [1059], "#p": [<patron pubkeys>], "#t": ["dpyc-approval"]}
# and alerts only for wraps that carry it. An ordinary DM omits the tag.
APPROVAL_GIFT_WRAP_TAG = "dpyc-approval"
# The approval a patron gives to let a peer npub read their account and pay for
# them (tools/peer.py). It rides the same signed-reply machinery as the proof.
PEER_SERVICE = "peer_grant"
# A statement an npub signs by replying (tools/signature.py), on the same machinery.
SIGNATURE_SERVICE = "signature"
# A holder session confirming it may revoke another connection's grant, or every grant.
GRANT_REVOKE_SERVICE = "grant_revoke"
# A team invite the invitee (or custodian) accepts by signed reply.
GROUP_INVITE_SERVICE = "group_invite"
# A holder session confirming it may remove a member, dissolve, transfer or change a role.
GROUP_REVOKE_SERVICE = "group_revoke"
# A member consenting to a role that gains manage or fund.
TEAM_ROLE_SERVICE = "team_role"
# Every approval service whose open channels share one patron's DM queue.
_APPROVAL_SERVICES = (
    PROOF_SERVICE, PEER_SERVICE, SIGNATURE_SERVICE, GRANT_REVOKE_SERVICE,
    GROUP_INVITE_SERVICE, GROUP_REVOKE_SERVICE, TEAM_ROLE_SERVICE,
)


def _is_approval_state(state: str) -> bool:
    return any(state.startswith(f"{service}#") for service in _APPROVAL_SERVICES)


def _proof_channel(holder: str) -> str:
    """The channel name for the proof requests one holder connection asks.

    Each holder gets its own channel, so two connections proving the same
    npub at once (a background scheduler and the human logging in) never
    replace, purge or reject each other's request. The holder id is hashed:
    the name lands in vault keys and must not echo a connection credential.
    """
    return hashlib.sha256(holder.encode()).hexdigest()[:16]


def _proof_state(holder: str) -> str:
    """Where one holder's proof channel keeps its state in the courier."""
    return f"{PROOF_SERVICE}#{_proof_channel(holder)}"


async def close_proof_channels(exchange: Any, npub: str) -> None:
    """Close every proof and peer-grant channel this process holds open for ``npub``.

    A channel held only in another process's vault record is not seen here;
    the revocation watermark refuses any grant its reply could mint.
    """
    with exchange._lock:
        states = {
            state for (who, state) in exchange._pending_nonces
            if who == npub and _is_approval_state(state)
        }
    for state in states:
        await exchange.close_channel(npub, state)


def _addressed_to(event: dict[str, Any]) -> str:
    """The hex key a DM is addressed to: its first ``p`` tag."""
    return next(
        (t[1] for t in event.get("tags", []) if len(t) > 1 and t[0] == "p"), "",
    )


def _other_proof_channels(
    exchange: Any, npub: str, own_state: str,
) -> tuple[set[str], set[str]]:
    """The delivery keys and nonces of ``npub``'s other open approval channels
    (proofs and peer grants alike).

    Only channels this process holds in memory are seen. A reply to a channel
    held by another process is addressed to that channel's delivery key when
    the npub is the operator's own, and ``_find_dm_candidates`` leaves a wrap
    for a key this process does not hold alone.
    """
    now = _time.time()
    agents: set[str] = set()
    nonces: set[str] = set()
    with exchange._lock:
        for (who, state), (nonce, expiry) in exchange._pending_nonces.items():
            if (
                who != npub or state == own_state
                or not _is_approval_state(state) or expiry <= now
            ):
                continue
            nonces.add(nonce)
            agent = exchange._ephemeral_agents.get((who, state))
            if agent is not None:
                agents.add(agent.public_key.hex())
    return agents, nonces


def _belongs_elsewhere(
    exchange: Any,
    candidate: dict[str, Any],
    patron_hex: str,
    others: tuple[set[str], set[str]],
) -> bool:
    """Whether a DM answers another open proof channel, and so must be left.

    True when it is addressed to another channel's delivery key, or when it
    decrypts with the operator key to a reply carrying another channel's nonce.
    """
    from tollbooth.nostr_credentials import _parse_reply

    agents, nonces = others
    if _addressed_to(candidate) in agents:
        return True
    if not nonces:
        return False
    try:
        plaintext = exchange._decrypt_dm(
            candidate, patron_hex, decrypt_privkey_hex=exchange._privkey_hex,
        )
        payload = _parse_reply(plaintext) if plaintext else None
    except Exception:  # noqa: BLE001 — unreadable or malformed is not another's
        return False
    return payload is not None and payload.get("nonce", "") in nonces


# Real-client-IP headers, most-trustworthy first. Different fronts use different
# names; we take the first that yields a *globally routable* address.
_IP_HEADERS = (
    "true-client-ip", "cf-connecting-ip", "fly-client-ip", "fastly-client-ip",
    "x-real-ip", "x-client-ip", "x-forwarded-for", "x-envoy-external-address",
)
_GEO_COUNTRY_HEADERS = (
    "cf-ipcountry", "x-vercel-ip-country", "x-country-code",
    "fastly-geo-country-code", "x-geo-country",
)
_GEO_CITY_HEADERS = ("cf-ipcity", "x-vercel-ip-city", "x-geo-city")


def _coarsen_ip(ip: str) -> str:
    """Blunt an IP for provenance display — the recipient judges *region*, not a
    pinpoint address. IPv4 → drop the last octet; IPv6 → keep the /48 prefix."""
    ip = ip.strip().strip("[]")
    if ":" in ip:  # IPv6
        return ":".join(ip.split(":")[:3]) + "::/48"
    parts = ip.split(".")
    if len(parts) == 4:
        return ".".join(parts[:3]) + ".0/24"
    return ip


def _first_public_ip(headers: dict[str, str], req: object) -> str:
    """The first globally-routable client IP the transport reveals, or "".

    A private / loopback / link-local address (127.*, 10.*, 192.168.*, etc.) is
    the *internal proxy*, NOT the client — on Horizon the app sees
    localhost — so it is deliberately discarded: a bogus "could be anywhere"
    address is worse than none.
    """
    import ipaddress

    def _global(cand: str) -> str:
        cand = cand.split(",")[0].strip().strip("[]")
        # strip a :port on IPv4
        if cand.count(":") == 1 and "." in cand:
            cand = cand.split(":")[0]
        try:
            return cand if ipaddress.ip_address(cand).is_global else ""
        except ValueError:
            return ""

    for h in _IP_HEADERS:
        got = _global(headers.get(h, ""))
        if got:
            return got
    try:
        host = getattr(getattr(req, "client", None), "host", "") or ""
        return _global(host)
    except Exception:  # noqa: BLE001
        return ""


def _assemble_origin(headers: dict[str, str], req: object) -> str | None:
    """Compose an origin string from what the transport reveals — but ONLY when
    an *observed* signal survives (a public client IP or an edge geo). A
    self-reported ``User-Agent`` alone is NOT enough: on a platform that hides
    the client IP (Horizon → the app sees localhost) that is all that
    remains, and asserting a "trust me" origin from a self-reported string is
    exactly what we must not do. Returns ``None`` in that case so the attestation
    omits the tag rather than showing a weak, misleading hint.
    """
    observed: list[str] = []

    # Geo — present only if a front injects it.
    country = next((headers[h].strip() for h in _GEO_COUNTRY_HEADERS
                    if headers.get(h, "").strip()), "")
    city = next((headers[h].strip() for h in _GEO_CITY_HEADERS
                 if headers.get(h, "").strip()), "")
    loc = ", ".join(x for x in (city, country) if x and x.upper() != "XX")
    if loc:
        observed.append(loc)

    # A *public* client IP, coarsened. A loopback/private address is discarded.
    ip = _first_public_ip(headers, req)
    if ip:
        observed.append(_coarsen_ip(ip))

    # Nothing the operator actually OBSERVED → omit. The self-reported client
    # agent is only added as context ALONGSIDE an observed signal, never alone.
    if not observed:
        return None
    ua = (headers.get("user-agent") or "").strip()
    if ua:
        observed.append(ua[:48])
    return " · ".join(observed)


def harvest_request_origin() -> str | None:
    """Best-effort, operator-OBSERVED provenance of the client that triggered
    this tool call. Pulls the transport headers server-side and delegates to
    :func:`_assemble_origin`, which returns ``None`` unless an observed signal
    (public IP / geo) survives — so a platform that hides the client IP simply
    yields no ``origin`` tag rather than a self-reported one.
    """
    try:
        from fastmcp.server.dependencies import get_http_headers, get_http_request
        headers = {k.lower(): v for k, v in (get_http_headers() or {}).items()}
        try:
            req: object = get_http_request()
        except Exception:  # noqa: BLE001
            req = None
    except Exception:  # noqa: BLE001
        return None
    return _assemble_origin(headers, req)


def _origin_of_url(url: str) -> str:
    """The scheme://host of a URL, or "" when it has none."""
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return ""


async def harvest_wallet_grant_metadata(rt: Any) -> dict[str, str]:
    """Non-secret labels for a grant going into the calling holder's wallet.

    ``client_label`` comes from the OAuth client's registered name (or
    software id), then from a short User-Agent. ``origin`` is the request's
    Origin header, else the origin of Referer, else of the client's first
    redirect URI. ``user_agent`` is the request's User-Agent, shortened.
    Missing signals store as empty strings; nothing here is a bearer secret.
    """
    from tollbooth.holder_auth import current_client_id
    from tollbooth.vaults.holder_store import (
        CLIENT_LABEL_MAX,
        ORIGIN_MAX,
        USER_AGENT_MAX,
        sanitize_wallet_meta,
    )

    headers: dict[str, str] = {}
    try:
        from fastmcp.server.dependencies import get_http_headers
        headers = {k.lower(): v for k, v in (get_http_headers() or {}).items()}
    except Exception:  # noqa: BLE001 — a tool call with no HTTP request has no headers
        headers = {}

    user_agent = sanitize_wallet_meta(headers.get("user-agent") or "", USER_AGENT_MAX)
    origin = sanitize_wallet_meta(headers.get("origin") or "", ORIGIN_MAX)
    if not origin:
        origin = sanitize_wallet_meta(_origin_of_url(headers.get("referer") or ""), ORIGIN_MAX)

    client_label = ""
    client_id = current_client_id()
    if client_id:
        try:
            info = await (await rt.holder_store()).client(client_id)
            if info:
                import json as _json
                parsed = _json.loads(info)
                client_label = str(parsed.get("client_name") or parsed.get("software_id") or "")
                if not origin:
                    uris = parsed.get("redirect_uris") or []
                    if uris:
                        origin = sanitize_wallet_meta(_origin_of_url(str(uris[0])), ORIGIN_MAX)
        except Exception:
            logger.debug("wallet grant client metadata unavailable", exc_info=True)
    if not client_label:
        client_label = user_agent
    return {
        "client_label": sanitize_wallet_meta(client_label, CLIENT_LABEL_MAX),
        "origin": origin,
        "user_agent": user_agent,
    }


def _needs_holder(tool: str) -> dict[str, Any]:
    from tollbooth.constants import ErrorCode as _EC
    return {
        "success": False,
        "error_code": _EC.PROOF_REQUIRED,
        "error": (
            f"{tool} needs an OAuth (holder) connection to keep the proof in. "
            "Connect with OAuth and call it again; a client holding the npub's "
            "nsec needs no proof — it signs each request."
        ),
    }


async def request_npub_proof_tool(
    rt: Any,
    patron_npub: str,
    *,
    service_name: str,
    reason: str | None = None,
    verify_at: str | None = None,
) -> dict[str, Any]:
    """Send an npub-ownership challenge DM via the Secure Courier.

    ``patron_npub`` may be a bech32 ``npub1...`` *or* a NIP-05 address
    (``name@domain``); the latter is resolved to an npub before the
    challenge is sent.

    ``reason`` is an optional human-readable purpose the Operator states for
    the request ("I'm working on your request XYZ and need the Operator to do
    ABC"). It is signed into the provenance attestation (tamper-evident) and
    shown in the DM body, so the recipient sees *why* they are being asked —
    especially valuable for an unknown-signer request, where the stated
    purpose is what lets a human judge a stranger's ask.
    """
    err = rt.npub_validation_error(patron_npub, param="patron_npub")
    if err is not None:
        return err
    # Resolve after validation so NIP-05 addresses become the npub the DM
    # and channel state are keyed by — never the raw name@domain string.
    resolved = rt.resolve_npub(patron_npub)
    # The proof lands in the wallet of the connection that asked, so only a
    # holder may ask, and only it may collect the reply.
    from tollbooth.holder_auth import current_holder
    holder = current_holder() if rt.holder_auth_enabled else None
    if holder is None:
        return _needs_holder("request_npub_proof")

    courier = await rt.courier()
    if courier is None:
        from tollbooth.constants import ErrorCode as _EC
        return {
            "success": False,
            "error_code": _EC.SECURE_COURIER_UNAVAILABLE,
            "error": "Secure Courier not configured.",
        }

    _greeting = rt._npub_proof_greeting or (
        f"Hi — {service_name or 'this service'} needs to verify "
        "you own this npub. Reply with any text to confirm. "
        "Your signed Nostr DM is the proof."
    )
    return await send_approval_request(
        courier, resolved,
        service=PROOF_SERVICE, channel=_proof_channel(holder), holder=holder,
        greeting=_greeting, reason=reason, verify_at=verify_at,
        label="Proof request", receive_tool="receive_npub_proof",
    )


async def send_approval_request(
    courier: Any,
    patron_npub: str,
    *,
    service: str,
    channel: str,
    holder: str,
    greeting: str,
    reason: str | None,
    verify_at: str | None,
    label: str,
    receive_tool: str,
    peer_npub: str = "",
    asking_patron: str = "",
) -> dict[str, Any]:
    """DM *patron_npub* an approval form on the ``service#channel`` channel.

    When this channel already holds a request the patron can still answer,
    returns that request's nonce and relay and sends nothing. Otherwise purges
    the patron's stale DMs except replies to their other open approval
    channels, opens the channel bound to *holder* (only it may collect the
    reply), and returns the nonce and rendezvous relay. *label* and
    *receive_tool* word the result.

    The kind-1059 gift wrap carries ``["t", "dpyc-approval"]`` beside the
    recipient ``p`` tag, so a relay filter can see an Allow Access challenge
    without decrypting it. An ordinary DM does not.
    """
    state = f"{service}#{channel}"
    # A request still open on this channel is answered, not replaced:
    # open_channel hands its nonce back to the holder it is bound to and
    # refuses anyone else. Either way the purge must not run, because it pops
    # this patron's DMs, which would take the reply to the open request.
    try:
        still_open = await courier._exchange.open_request(patron_npub, state)
    except Exception:
        logger.debug("open request check failed", exc_info=True)
        still_open = None

    # Purge stale DMs for this patron before sending a fresh challenge, except
    # replies to another holder's open proof request: those are still wanted.
    # The fetch and NIP-09 deletes are blocking websocket I/O, so run them off
    # the event loop (same reasoning as the courier drains in 0.44.3 / M1.2).
    def _purge_stale() -> int:
        from tollbooth.npub import npub_to_hex
        exchange = courier._exchange
        patron_hex = npub_to_hex(patron_npub)
        exchange._fetch_dms_from_relays()
        others = _other_proof_channels(exchange, patron_npub, state)
        stale = [
            c for c in exchange._find_dm_candidates(patron_hex)
            if not _belongs_elsewhere(exchange, c, patron_hex, others)
        ]
        for candidate in stale:
            exchange._pop_event(candidate.get("id", ""))
        return len(stale)

    if still_open is None:
        try:
            n_purged = await asyncio.to_thread(_purge_stale)
            if n_purged:
                logger.info("Purged %d stale DM(s) for %s", n_purged, patron_npub[:20])
        except Exception:
            logger.debug("best-effort stale-DM purge failed", exc_info=True)

    try:
        _greeting = greeting
        # NOTE: `reason` is carried ONCE, in the signed attestation tag (below,
        # via open_channel → create_provenance_attestation). It is deliberately
        # NOT also spliced into the greeting or a provenance line — the payload
        # stays lean and single-sourced, and the recipient reads the reason from
        # the tamper-evident tag, not a duplicated free-text copy.
        # Stamp the request time into the preamble so the patron can see
        # when the challenge was raised. Kept to a single terse line — proof
        # DMs are succinct notifications, not documents.
        requested_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        _greeting = f"{_greeting}\nRequested: {requested_at}"
        # Best-effort operator-observed provenance of the triggering client —
        # signed into the attestation so the human can judge an unsolicited ask.
        origin = harvest_request_origin()
        result = await courier.open_channel(
            service,
            greeting=_greeting,
            recipient_npub=patron_npub,
            reason=reason,
            origin=origin,
            verify_at=verify_at,
            bound_to=holder,
            channel=channel,
            peer_npub=peer_npub,
            asking_patron=asking_patron,
            outer_tags=[["t", APPROVAL_GIFT_WRAP_TAG]],
        )
        if not result.get("success"):
            return result
    except CourierChannelBusy as busy:
        return busy.to_response()
    except CourierUnreachableError as e:
        # Every candidate relay refused the challenge. That is a relay
        # situation, not a caller mistake, and it carries a code so an agent
        # can branch instead of parsing prose.
        return {
            "success": False,
            "error_code": _EC_UNREACHABLE,
            "error": (
                f"No relay would accept the {label.lower()}, so there is no "
                f"rendezvous for the patron to reply on. This is a relay "
                f"outage, not something the patron can fix. Try again shortly. "
                f"({e})"
            ),
        }
    except Exception as e:  # noqa: BLE001
        return {"success": False, "error": f"Failed to send {label.lower()}: {e}"}

    # The challenge phrase and rendezvous relay from the channel result.
    nonce = result.get("nonce", "")
    rendezvous_relay = result.get("rendezvous_relay", "")

    if result.get("request_still_open"):
        until = datetime.fromtimestamp(result["answerable_until"], UTC).strftime("%H:%M UTC")
        open_result: dict[str, Any] = {
            "success": True,
            "nonce": nonce,
            "rendezvous_relay": rendezvous_relay,
            "request_still_open": True,
            "answerable_until": result["answerable_until"],
            "message": (
                f"A {label.lower()} to this npub is already open, and its DM is "
                f"still waiting on {rendezvous_relay} until {until}. No new DM "
                f"was sent: the patron answers that one. Call {receive_tool} "
                f"with this same nonce after the patron confirms they replied."
            ),
        }
        return _with_courier_url(open_result, result)

    response: dict[str, Any] = {
        "success": True,
        "nonce": nonce,
        "message": (
            f"{label} sent via Secure Courier. "
            f"Call {receive_tool} to complete."
        ),
    }
    if rendezvous_relay:
        response["rendezvous_relay"] = rendezvous_relay
        response["message"] = (
            f"{label} sent via Secure Courier on {rendezvous_relay}. "
            f"The patron MUST reply on that relay (it's embedded in the DM). "
            f"Call {receive_tool} after the patron confirms they replied."
        )
    if "form_delivered" in result:
        # False means the relay refused the gift wrap twice: the patron's
        # client shows a plain-text request with no form to fill in.
        response["form_delivered"] = bool(result["form_delivered"])
    return _with_courier_url(response, result)


def _with_courier_url(response: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Pass through open_channel's courier_url and its message line, when present.

    The link is built once, by ``courier_url()``. This helper only copies it:
    both a fresh request and a still-open one already carry the same hints
    (``exp`` is that request's ``answerable_until``).
    """
    link = result.get("courier_url")
    if link:
        response["courier_url"] = link
        response["message"] = (
            f"{response['message']} Or give the user this link to read and "
            f"answer it in their browser: {link}"
        )
    return response


async def receive_npub_proof_tool(
    rt: Any,
    patron_npub: str,
    nonce: str,
) -> dict[str, Any]:
    """Drain the pinned relay, verify the proof reply, and put the proven npub
    into the calling holder's wallet."""
    err = rt.npub_validation_error(patron_npub, param="patron_npub")
    if err is not None:
        return err
    from tollbooth.constants import ErrorCode as _EC
    if not nonce:
        return {
            "success": False,
            "error_code": _EC.NONCE_MISSING,
            "error": "nonce is required — pass the nonce request_npub_proof returned.",
        }
    # Refuse before draining: the reply is consumed once, and only a holder
    # connection has a wallet to keep the proof in.
    from tollbooth.holder_auth import current_holder
    holder = current_holder() if rt.holder_auth_enabled else None
    if holder is None:
        return _needs_holder("receive_npub_proof")
    resolved = rt.resolve_npub(patron_npub)

    courier = await rt.courier()
    if courier is None:
        return {
            "success": False,
            "error_code": _EC.SECURE_COURIER_UNAVAILABLE,
            "error": "Secure Courier not configured.",
        }

    state = _proof_state(holder)
    reply = await collect_signed_approval(
        rt, courier._exchange, resolved, state, nonce,
        holder=holder, request_tool="request_npub_proof",
    )
    if not isinstance(reply, ApprovalReply):
        return reply
    exchange = courier._exchange
    expected_phrase = nonce
    matched_payload = reply.payload
    popped = reply.popped
    patron_sig = reply.patron_sig
    patron_event_id = reply.patron_event_id

    # Store to vault (for cold-start recovery of proven status)
    if exchange._credential_vault is not None:
        try:
            await exchange._vault_store(
                PROOF_SERVICE, resolved, matched_payload,
            )
        except Exception:
            logger.debug(
                "best-effort proof persistence to vault failed", exc_info=True,
            )

    # Operator callback (e.g., taxsort stores passphrase hash)
    if rt._on_npub_proven is not None:
        try:
            await rt._on_npub_proven(resolved, matched_payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning("on_npub_proven callback failed: %s", exc)

    # The grant records which exchange the patron answered.
    import hashlib as _hashlib
    nonce_hash = _hashlib.sha256(expected_phrase.encode()).hexdigest()

    # The patron's consent window, from their own reply (default 2 h).
    from tollbooth.proven_npub import grant_ttl_seconds
    grant_ttl = grant_ttl_seconds(matched_payload.get("cache_duration", ""))

    # Mint the Operator-signed kind-30080 proof grant for the holder's wallet.
    from tollbooth.identity_credential import sign_proof_grant
    try:
        grant_json = sign_proof_grant(
            patron_npub=resolved,
            operator_nsec=rt._get_nsec(),
            challenge_hash=nonce_hash,
            patron_sig=patron_sig,
            patron_event_id=patron_event_id,
            ttl_seconds=grant_ttl,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("proof-grant issuance failed: %s", exc)
        return {
            "success": False,
            "error": f"Failed to issue proof grant: {exc}",
            "popped_dms": popped,
        }

    import json as _json
    envelope = _json.dumps(
        {"grant": _json.loads(grant_json)},
        separators=(",", ":"),
    )

    issued_at = int(_time.time())
    expires_at_ts = issued_at + grant_ttl

    ttl_display = grant_ttl
    hours = ttl_display / 3600
    if hours >= 1:
        duration_human = f"{hours:.0f} hour{'s' if hours != 1 else ''}"
    else:
        duration_human = f"{ttl_display // 60} minute{'s' if ttl_display >= 120 else ''}"

    expires_dt = datetime.fromtimestamp(expires_at_ts, tz=UTC)
    expires_str = expires_dt.strftime("%Y-%m-%d %H:%M UTC")

    npub_short = resolved[:16] + "..." if len(resolved) > 20 else resolved
    op_name = rt._service_name

    confirmation_msg = (
        f"Your ownership of {npub_short} is confirmed "
        f"for {op_name}. "
        f"Proof remains valid until {expires_str} "
        f"({duration_human} from now). "
        f"Cleaned {popped} DM(s) from relay."
    )

    # Send enriched confirmation DM to patron
    try:
        exchange.send_dm(resolved, confirmation_msg)
    except Exception:
        logger.debug("proof confirmation DM send failed", exc_info=True)

    proven = {
        "success": True,
        "proven_npub": resolved,
        "popped_dms": popped,
        "expires_in_seconds": ttl_display,
        "expires_at": expires_str,
        "message": confirmation_msg,
    }

    # The grant stays in the holder's wallet, so it never enters the
    # caller's transcript; paid calls then name only the npub.
    meta = await harvest_wallet_grant_metadata(rt)
    await (await rt.holder_store()).hold(
        holder, resolved, envelope, expires_at_ts,
        client_label=meta["client_label"], origin=meta["origin"],
        user_agent=meta["user_agent"], granted_at=issued_at,
    )
    return {**proven, "held_by_connection": True}


@dataclass(frozen=True)
class ApprovalReply:
    """A patron's signed reply that answered one approval channel's nonce."""

    payload: dict[str, Any]
    patron_sig: str
    patron_event_id: str
    popped: int
    #: The whole signed layer (the NIP-17 seal or the NIP-04 DM), verified.
    patron_event: dict[str, Any] = field(default_factory=dict)


async def collect_signed_approval(
    rt: Any,
    exchange: Any,
    resolved: str,
    state: str,
    nonce: str,
    *,
    holder: str,
    request_tool: str,
) -> ApprovalReply | dict[str, Any]:
    """Collect the patron's signed reply to one approval channel.

    Resolves the pinned rendezvous relay for ``(resolved, state, nonce)``
    bound to ``holder``, refuses a challenge raised before the patron last
    revoked, drains only the pinned relay, leaves replies that answer the
    patron's other open approval channels, NACKs mismatches up to the cap, and
    closes the channel. Returns the reply on a match that carries the patron's
    verified signature, else a structured error naming *request_tool* for a
    fresh challenge.
    """
    from tollbooth.constants import ErrorCode as _EC
    from tollbooth.nostr_credentials import (
        _MAX_NACKS_PER_DRAIN,
        _NACK_TOKEN,
        DuplicateFieldError,
        _courier_resolve_error,
        _parse_reply,
        _repeated_field_nack,
    )
    from tollbooth.npub import npub_to_hex

    patron_hex = npub_to_hex(resolved)
    nonce_key = (resolved, state)

    # Resolve + verify the pinned rendezvous relay for this exact
    # (patron, channel, nonce). Handles cold-start vault rehydration
    # and returns a structured error — popping nothing — when unresolved.
    pinned, error_code = await exchange._resolve_pinned_record(
        resolved, state, nonce, bound_to=holder,
    )
    if error_code is not None:
        return {
            "success": False,
            "error_code": error_code,
            "popped_dms": 0,
            "error": _courier_resolve_error(error_code, request_tool),
        }

    # A challenge raised before the patron last revoked can never mint a
    # grant, however late its reply is collected. Both times are this
    # operator's clock, so the patron's clock cannot skew the answer.
    pending = exchange._pending_nonces.get(nonce_key)
    opened_at = pending[1] - exchange._freshness_window if pending else 0.0
    try:
        revoked_before = await (await rt.proof_grant_revocations()).revoked_before(resolved)
    except Exception as exc:  # noqa: BLE001 — unknown is not "not revoked"
        logger.warning("revocation check before a collect unavailable: %s", exc)
        return {
            "success": False,
            "error_code": _EC.PROOF_REVOCATIONS_UNAVAILABLE,
            "popped_dms": 0,
            "error": (
                "Could not confirm the patron has not revoked their proofs, so "
                "nothing was collected. Try again shortly; the reply stays waiting."
            ),
        }
    if revoked_before is not None and opened_at <= revoked_before:
        await exchange.close_channel(resolved, state)
        return {
            "success": False,
            "error_code": _EC.PROOF_CHALLENGE_REVOKED,
            "popped_dms": 0,
            "error": (
                "The patron revoked their proofs after this challenge was sent, "
                f"so it can no longer be approved. Call {request_tool} for a "
                "fresh challenge."
            ),
        }

    # Single drain of ONLY the pinned relay — human-gated, no retry loop.
    # Off the event loop — blocking websocket I/O (0.44.3 / M1.2 reasoning).
    await asyncio.to_thread(exchange._fetch_dms_from_relays, [pinned])
    # A reply to another open approval channel of this patron is not this
    # drain's to take or to reject: leave it for that channel's own collect.
    others = _other_proof_channels(exchange, resolved, state)
    candidates = [
        c for c in exchange._find_dm_candidates(patron_hex)
        if c.get("_relay") in (pinned, None)
        and not _belongs_elsewhere(exchange, c, patron_hex, others)
    ]

    if not candidates:
        return {
            "success": False,
            "error_code": _EC.COURIER_NOT_FOUND,
            "popped_dms": 0,
            "error": (
                f"No reply found on the pinned relay ({pinned}). "
                f"Confirm the patron replied there, then try again."
            ),
        }

    # Drain loop, stop-at-match. The nonce phrase is the sole scoping
    # mechanism — a reply carrying the current one-time nonce is by definition
    # the right reply, regardless of wall-clock timing (no timestamp gate, which
    # raced clock skew + human-paced replies and silently dropped valid proofs).
    # Mismatched DMs are NACK'd up to the cap. For self-DM approvals the reply
    # is encrypted to the ephemeral agent npub, so decrypt with the agent key
    # (restored by the resolver) and fall back to the operator nsec.
    matched_payload = None
    matched_candidate: dict[str, Any] | None = None
    last_failure = None
    popped = 0
    nacks_sent = 0
    agent_key = exchange._ephemeral_agents.get(nonce_key)
    decrypt_key = agent_key.hex() if agent_key else exchange._privkey_hex

    for candidate in candidates:
        event_id = candidate.get("id", "")

        nack_reason: str | None = None
        payload = None
        try:
            plaintext = exchange._decrypt_dm(
                candidate, patron_hex, decrypt_privkey_hex=decrypt_key,
            )
        except Exception:  # noqa: BLE001
            plaintext = None
            nack_reason = _NACK_TOKEN
            last_failure = "undecryptable DM"

        if plaintext:
            try:
                payload = _parse_reply(plaintext)
            except DuplicateFieldError as dup:
                nack_reason = _repeated_field_nack(dup.keys)
                last_failure = "a field given twice"
            else:
                if payload is None:
                    nack_reason = _NACK_TOKEN
                    last_failure = "no @@@ fields"
                elif payload.get("nonce", "") != nonce:
                    nack_reason = _NACK_TOKEN
                    last_failure = "wrong token"
        elif nack_reason is None:
            nack_reason = _NACK_TOKEN
            last_failure = "empty DM"

        if nack_reason is None and payload is not None:
            matched_payload = payload
            matched_candidate = candidate
            exchange._pop_event(event_id)
            popped += 1
            break  # stop-at-match

        if nacks_sent < _MAX_NACKS_PER_DRAIN:
            exchange._pop_event(event_id, resolved, nack_reason, target_relay=pinned)
            nacks_sent += 1
        else:
            exchange._pop_event(event_id)
        popped += 1

    # One-time use: the channel leaves memory AND the vault, or another
    # process would rehydrate it and collect the same reply again.
    await exchange.close_channel(resolved, state)

    if matched_payload is None:
        # NACKs already went to each mismatched sender during the drain;
        # the returned error never reveals the expected phrase.
        summary = (
            f"Drained the pinned relay ({pinned}); cleaned {popped} DM(s) "
            f"but none carried the expected reply. The queue is now "
            f"empty of the sought reply — confirm the patron replied on "
            f"{pinned}, or call {request_tool} for a fresh exchange."
        )
        if last_failure:
            summary += f" (last issue: {last_failure})"
        return {
            "success": False,
            "error_code": _EC.COURIER_NOT_FOUND,
            "popped_dms": popped,
            "error": summary,
        }

    # The signature the courier verified on the reply's signed layer (the
    # NIP-17 seal, or the NIP-04 event). No verified signature, no grant:
    # a grant attests exactly this proof of possession.
    patron_sig = str((matched_candidate or {}).get("_sender_sig") or "")
    patron_event_id = str((matched_candidate or {}).get("_sender_event_id") or "")
    if not patron_sig or not patron_event_id:
        return {
            "success": False,
            "error_code": _EC.PROOF_INVALID,
            "popped_dms": popped,
            "error": (
                "The reply matched the challenge but carried no verifiable "
                "patron signature, so no grant was issued. Ask the "
                "patron to reply again from a Nostr client that signs DMs."
            ),
        }
    return ApprovalReply(
        payload=matched_payload, patron_sig=patron_sig,
        patron_event_id=patron_event_id, popped=popped,
        patron_event=dict((matched_candidate or {}).get("_sender_event") or {}),
    )


async def check_proof_status_tool(rt: Any, patron_npub: str) -> dict[str, Any]:
    """Report whether this connection proves ``patron_npub`` (no side effects).

    A request signed by the npub's key always does. A holder does while the
    grant its wallet holds is unexpired and unrevoked; expiry is read from the
    grant itself, and the only store consulted is the revocation watermark.
    """
    err = rt.npub_validation_error(patron_npub, param="patron_npub")
    if err is not None:
        return err
    resolved = rt.resolve_npub(patron_npub)

    from tollbooth.holder_auth import signed_npub
    if signed_npub() == resolved:
        return {
            "success": True,
            "status": "valid",
            "message": "This request is signed with the npub's key; it needs no grant.",
        }

    try:
        envelope = await rt._held_envelope(resolved) if rt.holder_auth_enabled else ""
    except Exception as exc:  # noqa: BLE001 — unknown is not "not held"
        logger.warning("holder wallet unavailable: %s", type(exc).__name__)
        return {
            "success": False,
            "error_code": _EC_MODULE.WARMING_UP,
            "error": "Could not read this connection's wallet right now. Retry shortly.",
        }
    from tollbooth.identity_proof import _held_grant
    grant_json = _held_grant(envelope) if envelope else None
    if grant_json is None:
        return {
            "success": True,
            "status": "not_held",
            "expires_in_seconds": 0,
            "message": (
                "This connection does not hold that npub. Sign requests with "
                "its key, or call request_npub_proof and receive_npub_proof on "
                "an OAuth connection."
            ),
        }
    from tollbooth.identity_credential import (
        IdentityCredentialError,
        verify_proof_grant,
    )
    try:
        claims = verify_proof_grant(
            grant_json,
            expected_patron_npub=resolved,
            expected_operator_hex=rt.operator_pubkey_hex(),
        )
    except IdentityCredentialError as exc:
        reason = str(exc) or "malformed"
        status = "expired" if reason == "expired" else "invalid"
        return {
            "success": True,
            "status": status,
            "expires_in_seconds": 0,
            "reason": reason,
            "message": (
                f"The held grant is {status} ({reason}). Call request_npub_proof "
                "and receive_npub_proof for a fresh one."
            ),
        }

    from tollbooth.proven_npub import RevocationStoreUnavailable
    try:
        revoked = await (await rt.proof_grant_revocations()).is_revoked(
            resolved, claims["created_at"],
        )
    except RevocationStoreUnavailable as exc:
        return {
            "success": False,
            "error_code": _EC_MODULE.WARMING_UP,
            "error": (
                "Could not read the revocation store, so the grant's status "
                f"is unknown right now. Retry shortly. ({exc})"
            ),
        }
    if revoked:
        return {
            "success": True,
            "status": "revoked",
            "expires_in_seconds": 0,
            "reason": "revoked",
            "message": (
                "The held grant was revoked by forget_credentials. Call "
                "request_npub_proof and receive_npub_proof for a fresh one."
            ),
        }

    return {
        "success": True,
        "status": "valid",
        "expires_in_seconds": max(0, int(claims["expiration"] - _time.time())),
        "jti": claims["jti"],
        "message": "This connection holds the npub; paid calls need only npub.",
    }


def register(
    mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any], *, service_name: str,
) -> None:
    """Register the npub ownership proof tools.

    They ride the Secure Courier (open_channel / receive), so relay alignment,
    vault-first lookup and DM decryption all come for free.
    """

    @tool
    async def request_npub_proof(
        patron_npub: str = "",
        reason: str = "",
        verify_at: str = "",
    ) -> dict[str, Any]:
        """Request npub ownership proof from a patron via Nostr DM.

        This is the npub-OWNERSHIP-PROOF flow — use it when a call returns
        ``proof_required``. It proves the caller controls an npub; it does
        NOT deliver any service secret. To hand an operator its API keys or
        OAuth secrets, use ``request_credential_channel`` instead.

        Sends a challenge DM that the patron must sign and reply to
        using their Nostr client. **This is a human-in-the-loop flow.**

        After calling this tool, STOP and tell the user to check their
        Nostr client and reply to the challenge. Wait for the user to
        confirm they have replied before calling ``receive_npub_proof``.
        Do NOT poll or retry — each ``receive_npub_proof`` call
        destructively drains the relay mailbox.

        **Returns** a ``nonce`` — the one-time challenge phrase shown in the
        DM. Pass it to ``receive_npub_proof`` to collect the reply. It names
        the reply; on its own it authorizes nothing.

        **Lifecycle:** ``receive_npub_proof`` puts the npub into this
        connection's wallet until the duration the patron named in their
        reply. When it expires, call ``request_npub_proof`` again for a fresh
        challenge, then wait for the user, then call ``receive_npub_proof``.

        Free.

        Args:
            patron_npub: Required. The patron's npub to request proof from.
            reason: Optional. A human-readable purpose for the request
                ("I'm working on your request XYZ and need the Operator to do
                ABC for you"). Signed into the provenance attestation and shown
                in the DM, so the recipient sees *why* they are being asked —
                especially useful when the signer is unknown to them.
            verify_at: Optional. A free-form statement of WHERE you (the
                initiating agent) already showed this proof's one-time code to
                the user — a URL, or "your Claude.ai conversation", "the Grok
                session". The OAuth 2.0 Device Grant ``verification_uri``,
                generalized: the user approves only if the code in the DM matches
                the one you displayed there, so an unsolicited request they've
                never seen is refused. Signed into the attestation.
        """
        return await request_npub_proof_tool(
            rt, patron_npub, service_name=service_name,
            reason=reason or None,
            verify_at=verify_at or None,
        )

    @tool
    async def receive_npub_proof(
        patron_npub: str = "",
        nonce: str = "",
    ) -> dict[str, Any]:
        """Receive npub ownership confirmation from a patron.

        Completes the npub-OWNERSHIP-PROOF flow (the credential-delivery
        counterpart is ``receive_credentials``). Call it on an OAuth (holder)
        connection: the proven npub goes into that connection's wallet, and
        every later call on it names only the npub.

        **Call this only after the user confirms they have replied.**
        Deterministic, one-shot retrieval: name the response with
        ``(patron_npub, nonce)`` — the ``nonce`` being the value returned by
        ``request_npub_proof``. The tool drains ONLY the pinned rendezvous
        relay that challenge was published on, stopping at the DM whose
        phrase matches. Mismatched DMs are deleted and NACK'd (without
        revealing the expected phrase). If called before the user replies,
        their message will never be found. Do NOT poll, loop, or retry.

        The signed DM itself proves npub ownership (the patron's nsec signed
        it). Free.

        Args:
            patron_npub: Required. The patron's npub to receive proof from.
            nonce: Required. The phrase ``request_npub_proof`` returned.
        """
        return await receive_npub_proof_tool(rt, patron_npub, nonce)

    @tool
    async def check_proof_status(patron_npub: str = "") -> dict[str, Any]:
        """Check whether this connection proves an npub, and until when.

        Mirrors ``check_oauth_status`` for the npub-proof flow: a calling
        agent can ask "will my next paid call be accepted?" before burning
        credits on a guaranteed failure. A request signed by the npub's key
        always proves it; a holder connection proves it while the grant its
        wallet holds is unexpired and unrevoked.

        Free, no side effects — touches no relay.

        Args:
            patron_npub: Required. The patron's npub (npub1...).
        """
        return await check_proof_status_tool(rt, patron_npub)
