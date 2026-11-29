"""Readiness tools: is this operator (and this patron) set up to take tool calls?

``get_operator_onboarding_status`` and ``get_patron_onboarding_status`` list
which settings and credentials are configured and how to deliver the missing
ones. ``session_status`` answers whether a paid call would go through now. Its
answer is a lifecycle state read on THIS call — identity, then vault and
registration, then the pricing layer — never a clock, so ``ready`` means a paid
call would go through right now.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from tollbooth.runtime import resolve_npub

if TYPE_CHECKING:
    from tollbooth.runtime import OperatorRuntime

logger = logging.getLogger(__name__)


def register(mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any]) -> None:
    """Register the onboarding-status tools and ``session_status`` with ``tool``."""

    @tool
    async def get_operator_onboarding_status() -> dict[str, Any]:
        """Report this operator's configuration readiness.

        Shows which operator settings are configured, which are missing,
        and how to deliver each missing value. For patron-level credential
        status, use get_patron_onboarding_status instead. Free.
        """
        return await rt.onboarding_status()

    @tool
    async def get_patron_onboarding_status(patron_npub: str) -> dict[str, Any]:
        """Report a patron's credential readiness for this operator.

        For set-once services (eXcalibur, TheBrain), shows which patron
        secrets are configured and which are missing. For dynamic/OAuth2
        services (Schwab), reports that no patron credentials are needed.
        Free. Proof of npub ownership is required because credential
        presence is sensitive information about the patron's setup.

        Args:
            patron_npub: The patron's Nostr public key (npub1...).
        """
        if err := await rt.require_caller_proof(patron_npub):
            return err
        return await rt.patron_onboarding_status(patron_npub)

    @tool
    async def session_status(patron_npub: str = "") -> dict[str, Any]:
        """Check operator readiness. Returns the operator lifecycle
        state and clear guidance on what to do next. Free.

        Lifecycle states:
        - ready: Vault AND pricing model verified on this call. Proceed with
          tool calls — this is the answer the moment the vault is up.
        - warming_up: Persistence could not be reached on this call (a
          transient failure, seen, not assumed). Retry; the next call
          completes the bootstrap. Never reported on a clock.
        - misconfigured: Persistence rejected a query with a permanent SQL
          error (permission denied, missing relation). Paid tools will fail
          until the operator repairs the database — retrying does not help.
        - quota_exceeded: The persistence provider (Neon) answered HTTP 402 —
          the operator's database has exhausted its compute/storage quota, so
          the books are locked for billing. Paid tools fail; retrying does NOT
          help. The operator's Authority must restore capacity (upgrade the
          plan or wait for the quota reset). Free tools remain available.
        - not_registered: Operator has no Authority relationship yet. Call request_adoption first.
        - no_identity: Operator nsec is not configured. Deployment issue.

        Args:
            patron_npub: Optional. If supplied and the connection proves
                it, the response includes an ``upstream_oauth`` block with
                the patron's stored OAuth token expiry (runtime-derived from
                vault state) so a client can refresh proactively rather than
                reactively after a stale-token failure. Without that proof
                the block is left out and the rest of the answer is the same:
                which upstream accounts a patron linked is theirs to see.
        """
        # 1. Identity check
        try:
            npub = rt.operator_npub()
        except (RuntimeError, ValueError):
            return {
                "success": True,
                "lifecycle": "no_identity",
                "message": "Operator identity (nsec) is not configured. "
                           "This is a deployment issue — set TOLLBOOTH_NOSTR_OPERATOR_NSEC.",
            }

        # 2. Vault / registration check
        vault_ok = rt._vault is not None
        if not vault_ok:
            # Try to bring up the vault to distinguish warming_up vs not_registered
            try:
                await rt.vault()
                vault_ok = True
            except Exception as exc:  # noqa: BLE001
                exc_str = str(exc)
                exc_lower = exc_str.lower()
                # An operator that can't find ITS OWN entry in the public DPYC
                # registry is an orphan — whether it was never adopted, or an
                # Authority just approved it and the public members file hasn't
                # propagated yet (GitHub raw CDN ~5 min). Either way it stays
                # not_registered until it's discoverable, then bootstraps
                # automatically. The public registry is the source of truth —
                # "known only to the Authority" is not yet adopted — so no
                # operator-side state is tracked.
                orphan_markers = (
                    "not registered",
                    "no neon url",
                    "not found in dpyc registry",
                    "cannot resolve authority",
                )
                if any(m in exc_lower for m in orphan_markers):
                    return {
                        "success": True,
                        "lifecycle": "not_registered",
                        "operator_npub": npub,
                        "message": "Operator is not yet listed in the DPYC community "
                                   "registry. If an Authority just approved your adoption, "
                                   "the public registry is still propagating (usually a few "
                                   "minutes) — the operator bootstraps automatically once "
                                   "its entry appears. Otherwise, request adoption from an "
                                   "Authority (request_adoption).",
                        "detail": exc_str,
                    }
                # Bootstrap failed for another reason — still warming up
                return {
                    "success": True,
                    "lifecycle": "warming_up",
                    "operator_npub": npub,
                    "message": "Operator is initializing. Try a tool call — "
                               "it will warm up on demand. If this persists, "
                               "check the deployment logs.",
                    "detail": exc_str,
                }

        # 3. Pricing-layer probe — "ready means ready". The paid-tool gate
        # depends on the pricing model loading from Neon; a vault that
        # answers while the pricing table rejects queries must not report
        # ready (that green light cost a real outage its true diagnosis).
        resolver = await rt.pricing_resolver()
        await resolver._ensure_fresh()
        if not resolver.neon_available:
            if resolver.last_error_quota:
                await rt._alert_authority_quota_exceeded(resolver.last_error_summary)
                return {
                    "success": True,
                    "lifecycle": "quota_exceeded",
                    "operator_npub": npub,
                    "message": "The operator's database has reached its provider "
                               "quota (Neon HTTP 402) — the books are locked for "
                               "billing, so paid tools cannot run. This is NOT a "
                               "cold start: retrying does not help. The operator's "
                               "Authority has been notified to restore capacity "
                               "(upgrade the plan or wait for the quota reset).",
                    "detail": resolver.last_error_summary,
                }
            if resolver.last_error_permanent:
                return {
                    "success": True,
                    "lifecycle": "misconfigured",
                    "operator_npub": npub,
                    "message": "Persistence rejected the pricing-model query "
                               "with a permanent SQL error. Paid tools will "
                               "fail until the operator repairs the database — "
                               "retrying does not help.",
                    "detail": resolver.last_error_summary,
                }
            return {
                "success": True,
                "lifecycle": "warming_up",
                "operator_npub": npub,
                "message": "Operator vault is up but the pricing model has "
                           "not loaded yet. Retry shortly.",
                "detail": resolver.last_error_summary,
            }

        # 4. Fully ready
        result: dict[str, Any] = {
            "success": True,
            "lifecycle": "ready",
            "operator_npub": npub,
            "operator_credential_service": rt.operator_credential_service,
            "patron_credential_service": rt.patron_credential_service,
            "message": "Operator is ready. Proceed with tool calls.",
        }

        # Optional: per-patron upstream OAuth token expiry (runtime-derived).
        # No magic numbers in the docstring — the value comes from whatever
        # the upstream provider returned at token issuance.
        if patron_npub:
            try:
                resolved = resolve_npub(patron_npub)
            except ValueError:
                return result
            # The same proof check_oauth_status demands (F9/F10). Silent: the
            # readiness answer above never depends on it.
            try:
                if await rt.prove_caller(resolved) is not None:
                    return result
            except Exception as exc:  # noqa: BLE001
                logger.info("session_status could not check proof: %s", type(exc).__name__)
                return result
            opc = rt._oauth_provider
            if opc is not None:
                situation = ""
                try:
                    creds, situation = await rt.load_patron_session(
                        resolved, service=opc.service_name,
                    )
                except Exception as exc:  # noqa: BLE001
                    creds, situation = None, f"unreadable: {type(exc).__name__}"
                import time as _t

                from tollbooth.tools.status import build_upstream_oauth_block
                block = build_upstream_oauth_block(
                    creds,
                    service_name=opc.service_name,
                    refresh_enabled=opc.refresh_enabled,
                    now_ts=_t.time(),
                )
                if block is not None:
                    result["upstream_oauth"] = block
                elif situation:
                    # The block is absent because the vault could not ANSWER,
                    # which is a different fact from "this patron never
                    # authorized" — and the absence alone cannot tell them
                    # apart. A reader who assumes the second when the first is
                    # true concludes the connection is gone and reconnects.
                    result["upstream_oauth_unreadable"] = situation
        return result
