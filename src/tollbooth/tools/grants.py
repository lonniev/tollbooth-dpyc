"""Patron grant visibility and multi-select revocation.

A patron lists every live holder grant and peer grant issued to their npub,
then revokes selected holder connections or peers — without wiping the
third-party credentials ``forget_credentials`` would take with them.

``list_active_grants`` and ``revoke_holder_grants`` authenticate the caller as
the patron (a Nostr-signed request, or a holder session that holds the
proof). A holder that revokes only itself is signing out; revoking any other
holder, or every holder, needs a fresh Secure Courier step-up. Direct
Nostr-signed requests skip that step-up: the key itself is the proof.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

from tollbooth.tools.proof import (
    GRANT_REVOKE_SERVICE,
    ApprovalReply,
    _proof_channel,
    collect_signed_approval,
    send_approval_request,
)

if TYPE_CHECKING:
    from tollbooth.runtime import OperatorRuntime

logger = logging.getLogger(__name__)


def _store_unavailable(what: str) -> dict[str, Any]:
    from tollbooth.constants import ErrorCode
    return {
        "success": False,
        "error_code": ErrorCode.WARMING_UP,
        "error": f"{what} could not be read just now. Retry in 10-15 seconds.",
    }


def _auth_mode() -> tuple[str, str | None]:
    """``(auth_mode, current_holder_id)`` for the request in flight."""
    from tollbooth.holder_auth import current_holder, signed_npub

    if signed_npub():
        return "direct_nostr", None
    holder = current_holder()
    if holder:
        return "holder_session", holder
    return "holder_session", None


def _courier_expires_at(result: dict[str, Any]) -> int:
    """When a step-up challenge stops being answerable."""
    if result.get("answerable_until"):
        return int(result["answerable_until"])
    link = str(result.get("courier_url") or "")
    fragment = urlparse(link).fragment
    exp = parse_qs(fragment).get("exp") or parse_qs(urlparse(link).query).get("exp")
    if exp:
        try:
            return int(exp[0])
        except (TypeError, ValueError):
            pass
    return int(time.time()) + 3600


def _needs_step_up(*, revoke_all: bool, holder_ids: list[str], current_holder_id: str | None) -> bool:
    """A holder session must step up unless it is only signing itself out."""
    from tollbooth.holder_auth import signed_npub

    if signed_npub():
        return False
    if current_holder_id is None:
        return True
    if revoke_all:
        return True
    return set(holder_ids) != {current_holder_id}


async def list_active_grants_tool(rt: Any, patron_npub: str) -> dict[str, Any]:
    """Live holder and peer grants for ``patron_npub``. Never tokens or envelopes."""
    err = rt.npub_validation_error(patron_npub, param="patron_npub")
    if err is not None:
        return err
    if refused := await rt.require_caller_proof(patron_npub):
        return refused
    patron = rt.resolve_npub(patron_npub)
    auth_mode, current_holder_id = _auth_mode()

    holder_grants: list[dict[str, Any]] = []
    if rt.holder_auth_enabled:
        try:
            rows = await (await rt.holder_store()).list_for_npub(patron)
        except Exception as exc:  # noqa: BLE001 — never surface the SQL
            logger.warning("holder store unavailable: %s", type(exc).__name__)
            return _store_unavailable("Holder grants")
        holder_grants = [
            {**row, "is_current_holder": bool(current_holder_id and row["holder_id"] == current_holder_id)}
            for row in rows
        ]

    try:
        peers = await (await rt.peer_grant_store()).peers_of(patron)
    except Exception as exc:  # noqa: BLE001
        logger.warning("peer grant store unavailable: %s", type(exc).__name__)
        return _store_unavailable("Peer grants")

    return {
        "success": True,
        "patron_npub": patron,
        "current_holder_id": current_holder_id,
        "auth_mode": auth_mode,
        "holder_grants": holder_grants,
        "peer_grants": [
            {"peer_npub": p["peer_npub"], "expires_at": int(p["expires_at"])} for p in peers
        ],
    }


async def _step_up(
    rt: Any, patron: str, holder: str, *, revoke_all: bool, holder_ids: list[str], nonce: str,
) -> dict[str, Any] | None:
    """None when the patron has approved; otherwise the challenge or pending reply."""
    from tollbooth.constants import ErrorCode

    courier = await rt.courier()
    if courier is None:
        return {
            "success": False,
            "error_code": ErrorCode.SECURE_COURIER_UNAVAILABLE,
            "error": "Secure Courier not configured.",
        }

    channel = _proof_channel(holder)
    state = f"{GRANT_REVOKE_SERVICE}#{channel}"
    scope = "every holder grant" if revoke_all else ", ".join(holder_ids)
    greeting = (
        f"{rt._service_name or 'This service'} asks to revoke {scope} "
        f"for {patron[:16]}…. Reply to confirm. Saved credentials stay."
    )

    if not nonce:
        sent = await send_approval_request(
            courier, patron,
            service=GRANT_REVOKE_SERVICE, channel=channel, holder=holder,
            greeting=greeting, reason=f"Revoke holder grants: {scope}",
            verify_at=None, label="Grant revocation request",
            receive_tool="revoke_holder_grants",
        )
        if not sent.get("success"):
            return sent
        return {
            "success": False,
            "status": "step_up_required",
            "error_code": ErrorCode.STEP_UP_REQUIRED,
            "nonce": sent.get("nonce", ""),
            "courier_url": sent.get("courier_url", ""),
            "expires_at": _courier_expires_at(sent),
            "message": (
                "Revoking another connection, or every connection, needs a fresh "
                "Secure Courier confirmation. Reply to the DM, then call "
                "revoke_holder_grants again with this nonce."
            ),
        }

    reply = await collect_signed_approval(
        rt, courier._exchange, patron, state, nonce,
        holder=holder, request_tool="revoke_holder_grants",
    )
    if isinstance(reply, ApprovalReply):
        return None
    if reply.get("error_code") == ErrorCode.COURIER_NOT_FOUND:
        return {
            "success": False,
            "status": "pending",
            "error_code": ErrorCode.APPROVAL_PENDING,
            "nonce": nonce,
        }
    return reply


async def revoke_holder_grants_tool(
    rt: Any,
    patron_npub: str,
    holder_ids: list[str] | None = None,
    revoke_all: bool = False,
    step_up_nonce: str = "",
) -> dict[str, Any]:
    """Surgically drop holder wallet rows. Never wipes vaulted credentials."""
    err = rt.npub_validation_error(patron_npub, param="patron_npub")
    if err is not None:
        return err
    if refused := await rt.require_caller_proof(patron_npub):
        return refused
    patron = rt.resolve_npub(patron_npub)
    ids = [str(h).strip() for h in (holder_ids or []) if str(h).strip()]
    if not revoke_all and not ids:
        return {
            "success": False,
            "error": "Pass holder_ids to revoke, or revoke_all=true to drop every holder grant.",
        }

    _, current_holder_id = _auth_mode()
    if _needs_step_up(revoke_all=revoke_all, holder_ids=ids, current_holder_id=current_holder_id):
        holder = current_holder_id or ""
        if not holder:
            from tollbooth.constants import ErrorCode
            return {
                "success": False,
                "error_code": ErrorCode.PROOF_REQUIRED,
                "error": "This connection cannot confirm a grant revocation.",
            }
        pending = await _step_up(
            rt, patron, holder, revoke_all=revoke_all, holder_ids=ids, nonce=step_up_nonce,
        )
        if pending is not None:
            return pending

    try:
        store = await rt.holder_store()
        revoked = await store.revoke_wallet_entries(
            patron, holder_ids=ids, revoke_all=revoke_all,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("holder store unavailable: %s", type(exc).__name__)
        return _store_unavailable("Holder grants")

    if revoke_all:
        try:
            await (await rt.proof_grant_revocations()).revoke_all(patron)
        except Exception as exc:  # noqa: BLE001
            logger.warning("proof-grant revocation watermark failed: %s", exc)
            return {
                "success": False,
                "error": (
                    "Holder wallet rows were removed, but the revocation watermark "
                    "could not be persisted. Call revoke_holder_grants again with "
                    "revoke_all=true once the persistence layer answers."
                ),
                "revoked_holder_ids": revoked,
            }

    return {
        "success": True,
        "patron_npub": patron,
        "revoked_holder_ids": revoked,
        "revoked_all": bool(revoke_all),
        "revoked_count": len(revoked),
        "revoked_current_holder": bool(current_holder_id and current_holder_id in revoked),
    }


async def revoke_peer_grants_tool(
    rt: Any,
    patron_npub: str,
    peer_npubs: list[str] | None = None,
    revoke_all: bool = False,
) -> dict[str, Any]:
    """Batch-revoke peer grants. ``revoke_peer_grant`` stays the one-peer path."""
    err = rt.npub_validation_error(patron_npub, param="patron_npub")
    if err is not None:
        return err
    if refused := await rt.require_caller_proof(patron_npub):
        return refused
    patron = rt.resolve_npub(patron_npub)
    peers_in = [str(p).strip() for p in (peer_npubs or []) if str(p).strip()]
    if not revoke_all and not peers_in:
        return {
            "success": False,
            "error": "Pass peer_npubs to revoke, or revoke_all=true to drop every peer grant.",
        }

    resolved_peers: list[str] = []
    if not revoke_all:
        for value in peers_in:
            bad = rt.npub_validation_error(value, param="peer_npubs")
            if bad is not None:
                return bad
            resolved_peers.append(rt.resolve_npub(value))

    try:
        store = await rt.peer_grant_store()
        if revoke_all:
            live = await store.peers_of(patron)
            await store.remove_all(patron)
            revoked = [p["peer_npub"] for p in live]
        else:
            revoked = []
            for peer in resolved_peers:
                if await store.remove(patron, peer):
                    revoked.append(peer)
    except Exception as exc:  # noqa: BLE001
        logger.warning("peer grant store unavailable: %s", type(exc).__name__)
        return _store_unavailable("Peer grants")

    return {
        "success": True,
        "patron_npub": patron,
        "revoked_peer_npubs": revoked,
        "revoked_all": bool(revoke_all),
        "revoked_count": len(revoked),
    }


def register(
    mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any], *, service_name: str,
) -> None:
    """Register grant visibility and multi-select revocation tools."""

    @tool
    async def list_active_grants(patron_npub: str = "") -> dict[str, Any]:
        """List a patron's live holder grants and peer grants. Free.

        The caller proves ``patron_npub`` by a Nostr-signed request or by a
        holder session that holds the proof. Returns wallet metadata only:
        never a bearer token, token hash, or encrypted envelope.

        Args:
            patron_npub: Required. The patron whose grants to list.
        """
        return await list_active_grants_tool(rt, patron_npub)

    @tool
    async def revoke_holder_grants(
        patron_npub: str = "",
        holder_ids: list[str] | None = None,
        revoke_all: bool = False,
        step_up_nonce: str = "",
    ) -> dict[str, Any]:
        """Revoke selected holder grants, or every holder grant, for a patron. Free.

        A Nostr-signed patron request revokes at once. A holder session may
        sign itself out (``holder_ids`` naming only this connection) without
        a step-up. Revoking any other holder, or ``revoke_all``, needs a
        fresh Secure Courier confirmation: call once without
        ``step_up_nonce`` to send the DM, wait for the patron to reply, then
        call again with the nonce. Saved third-party credentials stay.

        Args:
            patron_npub: Required. The patron whose holder grants to revoke.
            holder_ids: Holder ids to drop. Ignored when ``revoke_all`` is true.
            revoke_all: Drop every holder grant for this patron and bump the
                proof-grant revocation watermark.
            step_up_nonce: The nonce from a prior step-up challenge, once the
                patron has replied.
        """
        return await revoke_holder_grants_tool(
            rt, patron_npub, holder_ids=holder_ids, revoke_all=revoke_all,
            step_up_nonce=step_up_nonce,
        )

    @tool
    async def revoke_peer_grants(
        patron_npub: str = "",
        peer_npubs: list[str] | None = None,
        revoke_all: bool = False,
    ) -> dict[str, Any]:
        """Revoke selected peer grants, or every peer grant, for a patron. Free.

        Batch wrapper over the same store ``revoke_peer_grant`` uses. The
        caller must prove ``patron_npub``. ``revoke_peer_grant`` remains the
        one-peer path a peer may also call to drop its own grant.

        Args:
            patron_npub: Required. The patron whose peer grants to revoke.
            peer_npubs: Peer npubs to drop. Ignored when ``revoke_all`` is true.
            revoke_all: Drop every peer grant this patron has issued here.
        """
        return await revoke_peer_grants_tool(
            rt, patron_npub, peer_npubs=peer_npubs, revoke_all=revoke_all,
        )
