"""The Constraint Engine's free tools: ``check_price`` previews what a call would
cost a patron, and ``list_constraint_types`` lists what a pricing pipeline can use.

The pricing arithmetic lives in :mod:`tollbooth.tools.pricing`; these are the
wire-facing tools around it.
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
    """Register ``check_price`` and ``list_constraint_types`` with ``tool``.

    ``mcp`` is unused here; every tool module's ``register`` takes the same
    three arguments so ``register_standard_tools`` can call each the same way.
    """

    @tool
    async def check_price(tool_id: str, npub: str = "", tool_kwargs: str = "") -> dict[str, Any]:
        """Preview the effective cost of a tool call.

        Shows the base cost and any constraint effects (discounts, free
        trials, surge pricing). Free — no credits required.

        Args:
            tool_id: Either the tool's UUID (from the pricing model) or a
                bare capability string (e.g. ``"deal_scenario"``). FE
                callers usually have the capability name; this resolves
                both so the FE doesn't need to derive UUIDs locally.
            tool_kwargs: Optional JSON object with tool call parameters
                for ad valorem / categorical-multiplier pricing preview
                (e.g. '{"amount_sats": 5000}' or
                '{"difficulty": "sovereign", "mode": "live"}').
            npub: Optional patron npub; with it, the preview includes that
                patron's coupons and constraint effects. The connection must
                prove the npub; otherwise the public price is shown.
        """
        identity = rt._tool_registry.get(tool_id)
        # Fallback: caller passed a capability name instead of a UUID.
        if identity is None:
            from tollbooth.tool_identity import capability_uuid as _cap_uuid
            try:
                resolved_id = _cap_uuid(tool_id)
                identity = rt._tool_registry.get(resolved_id)
                if identity is not None:
                    tool_id = resolved_id
            except Exception:
                logger.debug(
                    "capability_uuid fallback resolution failed for %s",
                    tool_id, exc_info=True,
                )
        if identity is None:
            return {
                "success": False,
                "error": f"Unknown tool_id: {tool_id}.",
            }

        import json as _json
        parsed_kwargs: dict[str, Any] = {}
        if tool_kwargs:
            try:
                parsed_kwargs = _json.loads(tool_kwargs)
            except (ValueError, TypeError):
                return {"success": False, "error": "tool_kwargs must be valid JSON."}

        resolver = await rt.pricing_resolver()

        name = rt.mcp_name_for(tool_id)

        # Mirror debit_or_deny._resolve_pricing: a non-free tool absent from
        # (or unpriced in) the loaded model is NOT previewable as flat/0 — the
        # real call would be denied with tool_not_priced, so check_price must
        # report the same rather than a misleading 0. Only gate when Neon is
        # available; during warm-up we fall through to a best-effort preview.
        if identity.category not in ("free", "restricted"):
            from tollbooth.constants import ErrorCode

            await resolver._ensure_fresh()
            if resolver.neon_available:
                if not await resolver.has_tool(tool_id):
                    return {
                        "success": False,
                        "error_code": ErrorCode.TOOL_NOT_PRICED,
                        "error": (
                            f"Tool '{name}' is not yet in the pricing model. "
                            f"Add it to the pricing model before use."
                        ),
                    }
                if not await resolver.is_priced(tool_id):
                    return {
                        "success": False,
                        "error_code": ErrorCode.TOOL_NOT_PRICED,
                        "error": (
                            f"Tool '{name}' has not been priced yet (TBD). "
                            f"Set a price in the pricing model before use."
                        ),
                    }

        pricing = await resolver.get_tool_pricing(tool_id)
        from tollbooth.tools.pricing import (
            apply_constraint_preview,
            build_pricing_preview,
        )
        result = build_pricing_preview(tool_id, name, pricing, parsed_kwargs)

        base_cost = result.get("base_cost_api_sats") or 0
        # Preview with the chain the debit will walk — authored steps plus
        # the coupons bound to this tool — so the preview cannot say one
        # thing and the charge another. Nothing is burned here.
        # A patron's own price (their coupons, their spend tier) is theirs
        # alone: it is read only when this connection proves the npub.
        # Anyone else gets the public price.
        resolved = ""
        unproven = False
        if base_cost != 0:
            try:
                resolved = resolve_npub(npub) if npub else ""
            except ValueError:
                resolved = ""
            if resolved and await rt.prove_caller(resolved) is not None:
                resolved = ""
                unproven = True
            chain, coupon_map, gate = await rt._effective_chain(tool_id, name, resolved)
        else:
            chain, coupon_map, gate = [], None, None
        if chain:
            result["constraints_enabled"] = True
            try:
                if not resolved:
                    raise ValueError("npub required")
                usage = await rt._patron_usage(chain, name, resolved)
                if usage is None:
                    result["constraint_effects"].append({
                        "type": "info",
                        "message": "Usage could not be read; the price shown ignores the constraints.",
                    })
                    return result
                cache = await rt.ledger_cache()
                ledger = await cache.get(resolved)
                demand = await rt.get_global_demand(name)
                denial, effective, _consumed = gate.evaluate_chain(
                    chain=chain,
                    tool_name=name,
                    base_cost=int(base_cost),
                    ledger=ledger,
                    npub=resolved,
                    invocation_count=usage[0],
                    daily_calls=usage[1],
                    global_demand=demand,
                    coupon_redemptions=coupon_map,
                )
                apply_constraint_preview(
                    result, int(base_cost), effective, denial, demand.get(name, 0),
                )
            except ValueError:
                result["constraint_effects"].append({
                    "type": "info",
                    "message": (
                        "This is the public price. Your own price needs this "
                        "connection to prove your npub."
                        if unproven
                        else "npub required for constraint evaluation."
                    ),
                })

        return result

    @tool
    async def list_constraint_types() -> dict[str, Any]:
        """List all available constraint types and their parameter schemas.

        Returns the type, category, description, and parameter specs for
        every constraint that can be used in a pricing pipeline.
        Free — no credits required.
        """
        from tollbooth.tools.pricing import (
            list_constraint_types as _list,
        )
        return {"status": "ok", "constraint_types": _list()}
