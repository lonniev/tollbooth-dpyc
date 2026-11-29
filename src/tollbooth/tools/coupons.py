"""Coupon CRUD + redemption tool logic.

Extracted from ``register_standard_tools`` (audit M2.1). Each function is the
testable body behind a thin ``@tool`` shim that ``register`` defines: the shim handles
the proof gate, npub resolution, and acquiring the ``CouponsVault`` / operator
npub from the runtime, then delegates here. These functions take only resolved
primitives (a ``CouponsVault`` and plain values) so they unit-test without a
runtime or FastMCP — mirroring ``tools/credits.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from tollbooth.coupons.models import EVERY_PAID_TOOL
from tollbooth.runtime import resolve_npub

if TYPE_CHECKING:
    from tollbooth.runtime import OperatorRuntime


def _format_coupon(c: Any) -> dict[str, Any]:
    """Serialize a coupon row, adding a human "redeemed of N" progress string."""
    d = c.to_dict()
    if c.total_uses is not None:
        d["progress"] = f"{c.times_redeemed} / {c.total_uses}"
    else:
        d["progress"] = f"{c.times_redeemed} / ∞"
    d["applies_to"] = _applies_to(c.tool_ids)
    return d


def _applies_to(tool_ids: list[str]) -> str:
    """What a binding means, in words: the operator reads this, not the array."""
    if EVERY_PAID_TOOL in tool_ids:
        return "every paid tool"
    if not tool_ids:
        return "no tool — it discounts nothing until bound"
    return f"{len(tool_ids)} tool{'s' if len(tool_ids) != 1 else ''}"


def resolve_tool_ids(
    tool_ids: Any, known: Mapping[str, str],
) -> tuple[list[str], str | None]:
    """The binding as tool UUIDs, or why it was refused.

    ``known`` maps every tool id the wheel exposes to its MCP name, so a
    binding may name tools either way. ``["*"]`` is every paid tool.
    Tool input is adversarial: an id nobody exposes is refused with its
    name, not stored to discount nothing.
    """
    if not isinstance(tool_ids, list) or not all(isinstance(t, str) for t in tool_ids):
        return [], "tool_ids must be a list of tool ids or MCP tool names."
    wanted = [t.strip() for t in tool_ids if t.strip()]
    if EVERY_PAID_TOOL in wanted:
        if len(wanted) != 1:
            return [], 'tool_ids: "*" stands alone — it already means every paid tool.'
        return [EVERY_PAID_TOOL], None
    by_name = {name: tid for tid, name in known.items()}
    out: list[str] = []
    unknown: list[str] = []
    for t in wanted:
        tid = t if t in known else by_name.get(t)
        if tid is None:
            unknown.append(t)
        elif tid not in out:
            out.append(tid)
    if unknown:
        return [], f"tool_ids names tools this operator does not expose: {', '.join(unknown)}"
    return out, None


def _parse_window(value: str, label: str) -> datetime:
    """Parse an ISO-8601 datetime, defaulting a naive value to UTC.

    Raises ``ValueError`` with an operator-facing message on bad input.
    """
    try:
        dt = datetime.fromisoformat(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"{label} must be ISO-8601 (e.g. '2026-06-01T00:00:00Z'); got {value!r}."
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


async def mint_coupon_tool(
    cv: Any,
    operator: str,
    *,
    name: str,
    discount_percent: float,
    valid_from: str,
    valid_until: str,
    uses_per_patron: int | None,
    total_uses: int | None,
    tool_ids: Any = None,
    known_tools: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate inputs and mint a new operator-owned coupon."""
    if not name or not name.strip():
        return {"success": False, "error": "name is required and must be non-empty."}
    bound: list[str] = []
    if tool_ids is not None:
        bound, why = resolve_tool_ids(tool_ids, known_tools or {})
        if why:
            return {"success": False, "error": why}
    if not (0 < float(discount_percent) <= 100):
        return {"success": False, "error": "discount_percent must be in (0, 100]."}

    try:
        vf = _parse_window(valid_from, "valid_from")
        vu = _parse_window(valid_until, "valid_until")
    except ValueError as exc:
        return {"success": False, "error": str(exc)}
    if vu <= vf:
        return {
            "success": False,
            "error": "valid_until must be strictly later than valid_from.",
        }
    if uses_per_patron is not None and int(uses_per_patron) <= 0:
        return {
            "success": False,
            "error": "uses_per_patron must be a positive integer or null for unlimited.",
        }
    if total_uses is not None and int(total_uses) <= 0:
        return {
            "success": False,
            "error": "total_uses must be a positive integer or null for unlimited.",
        }

    from tollbooth.coupons.vault import CouponAlreadyExists
    try:
        coupon = await cv.mint(
            operator=operator,
            name=name.strip(),
            discount_percent=float(discount_percent),
            valid_from=vf,
            valid_until=vu,
            uses_per_patron=int(uses_per_patron) if uses_per_patron is not None else None,
            total_uses=int(total_uses) if total_uses is not None else None,
            tool_ids=bound,
        )
    except CouponAlreadyExists as exc:
        return {"success": False, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "error": f"mint failed: {exc}"}

    return {"success": True, "coupon": _format_coupon(coupon)}


async def list_coupons_tool(cv: Any, operator: str) -> dict[str, Any]:
    """List every coupon this operator has minted (newest first)."""
    try:
        coupons = await cv.list_for_operator(operator)
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "error": f"list failed: {exc}"}

    return {
        "success": True,
        "count": len(coupons),
        "coupons": [_format_coupon(c) for c in coupons],
    }


async def update_coupon_tool(
    cv: Any,
    operator: str,
    coupon_id: str,
    *,
    name: str | None,
    discount_percent: float | None,
    valid_from: str | None,
    valid_until: str | None,
    uses_per_patron: int | None,
    total_uses: int | None,
    clear_uses_per_patron: bool,
    clear_total_uses: bool,
    tool_ids: Any = None,
    known_tools: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Patch a coupon's editable fields; pass clear_* to set a cap unlimited.

    ``tool_ids`` replaces the coupon's binding: ``["*"]`` for every paid
    tool, ``[]`` to unbind it, omitted to leave it alone.
    """
    if not coupon_id:
        return {"success": False, "error": "coupon_id is required."}
    binding: dict[str, Any] = {}
    if tool_ids is not None:
        bound, why = resolve_tool_ids(tool_ids, known_tools or {})
        if why:
            return {"success": False, "error": why}
        binding["tool_ids"] = bound
    if discount_percent is not None and not (0 < float(discount_percent) <= 100):
        return {"success": False, "error": "discount_percent must be in (0, 100]."}

    vf = vu = None
    try:
        if valid_from is not None:
            vf = _parse_window(valid_from, "valid_from")
        if valid_until is not None:
            vu = _parse_window(valid_until, "valid_until")
    except ValueError as exc:
        return {"success": False, "error": str(exc)}

    # Caps are tri-state: clear_* -> set unlimited (None); an explicit value
    # -> set it; otherwise OMIT the kwarg entirely so the vault's own
    # "leave alone" sentinel applies. Never pass a sentinel from here: the
    # vault forwards unrecognised values straight into the SQL params, where
    # a stray Ellipsis would blow up Neon's JSON encoder ("Object of type
    # ellipsis is not JSON serializable").
    cap_kwargs: dict[str, Any] = {}
    if clear_uses_per_patron:
        cap_kwargs["uses_per_patron"] = None
    elif uses_per_patron is not None:
        if int(uses_per_patron) <= 0:
            return {"success": False, "error": "uses_per_patron must be a positive integer."}
        cap_kwargs["uses_per_patron"] = int(uses_per_patron)

    if clear_total_uses:
        cap_kwargs["total_uses"] = None
    elif total_uses is not None:
        if int(total_uses) <= 0:
            return {"success": False, "error": "total_uses must be a positive integer."}
        cap_kwargs["total_uses"] = int(total_uses)

    from tollbooth.coupons.vault import CouponAlreadyExists, CouponNotFound
    try:
        updated = await cv.update(
            coupon_id,
            operator,
            name=name.strip() if name else None,
            discount_percent=float(discount_percent) if discount_percent is not None else None,
            valid_from=vf,
            valid_until=vu,
            **cap_kwargs,
            **binding,
        )
    except CouponAlreadyExists as exc:
        return {"success": False, "error": str(exc)}
    except CouponNotFound:
        return {"success": False, "error": f"No coupon {coupon_id!r} owned by this operator."}
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "error": f"update failed: {exc}"}

    return {"success": True, "coupon": _format_coupon(updated)}


async def delete_coupon_tool(cv: Any, operator: str, coupon_id: str) -> dict[str, Any]:
    """Delete a coupon. Cascades to all patron redemptions."""
    if not coupon_id:
        return {"success": False, "error": "coupon_id is required."}

    try:
        deleted = await cv.delete(coupon_id, operator)
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "error": f"delete failed: {exc}"}

    if not deleted:
        return {"success": False, "error": f"No coupon {coupon_id!r} owned by this operator."}
    return {"success": True, "coupon_id": coupon_id}


async def redeem_coupon_tool(
    cv: Any, operator: str, patron_npub: str, code: str,
) -> dict[str, Any]:
    """Claim a coupon by name: validate window + total cap, record redemption."""
    if not code or not code.strip():
        return {"success": False, "error": "code is required and must be non-empty."}

    try:
        coupon = await cv.find_by_name(operator, code.strip())
        if coupon is None:
            return {
                "success": False,
                "error": f"No coupon named {code!r}. Check the spelling and try again.",
            }

        now = datetime.now(UTC)
        if now < coupon.valid_from:
            return {
                "success": False,
                "error": f"That coupon isn't active yet. It opens at {coupon.valid_from.isoformat()}.",
            }
        if now >= coupon.valid_until:
            return {
                "success": False,
                "error": (
                    f"That coupon was active until {coupon.valid_until.isoformat()}. "
                    "Window is closed."
                ),
            }
        if coupon.total_uses is not None and coupon.times_redeemed >= coupon.total_uses:
            return {"success": False, "error": "That coupon has been fully claimed."}

        pc = await cv.redeem(coupon.id, patron_npub)
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "error": f"redeem failed: {exc}"}

    uses_remaining: Any
    if coupon.uses_per_patron is None:
        uses_remaining = None
    else:
        uses_remaining = max(0, coupon.uses_per_patron - pc.use_count)

    return {
        "success": True,
        "coupon_id": coupon.id,
        "name": coupon.name,
        "discount_percent": coupon.discount_percent,
        "valid_until": coupon.valid_until.isoformat(),
        "uses_remaining": uses_remaining,
        "uses_per_patron": coupon.uses_per_patron,
    }


async def list_my_coupons_tool(
    cv: Any, operator: str, patron_npub: str,
) -> dict[str, Any]:
    """List this patron's redemptions on this operator, with per-row status."""
    try:
        views = await cv.list_redemptions_for_patron(patron_npub, operator=operator)
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "error": f"list failed: {exc}"}

    now = datetime.now(UTC)
    rows: list[dict[str, Any]] = []
    for v in views:
        ok, reason = v.is_usable(now)
        rows.append({
            "coupon_id": v.coupon_id,
            "name": v.name,
            "discount_percent": v.discount_percent,
            "valid_from": v.valid_from.isoformat(),
            "valid_until": v.valid_until.isoformat(),
            "uses_per_patron": v.uses_per_patron,
            "use_count": v.use_count,
            "uses_remaining": v.uses_remaining(),
            "total_uses": v.total_uses,
            "total_remaining": v.total_remaining(),
            "status": "active" if ok else reason,
            "applies_to": _applies_to(v.tool_ids),
        })

    return {"success": True, "count": len(rows), "coupons": rows}


async def forget_coupon_tool(
    cv: Any, patron_npub: str, coupon_id: str,
) -> dict[str, Any]:
    """Hide a coupon from this patron's redemption list; its uses stay counted."""
    if not coupon_id:
        return {"success": False, "error": "coupon_id is required."}

    try:
        removed = await cv.forget(coupon_id, patron_npub)
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "error": f"forget failed: {exc}"}

    if not removed:
        return {"success": False, "error": "You don't have that coupon to forget."}
    return {"success": True, "coupon_id": coupon_id}


def register(mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any]) -> None:
    """Register the coupon tools: the operator's CRUD and the patron's redeem, list and forget."""
    # These handle the proof gate + dependency resolution (coupons vault,
    # operator/patron npub), then delegate to the ``*_tool`` bodies above.
    # Function names are the wire API (mcp_name_for derives {slug}_{name}) —
    # keep them stable.

    @tool
    async def mint_coupon(
        name: str,
        discount_percent: float,
        valid_from: str,
        valid_until: str,
        uses_per_patron: int | None = 1,
        total_uses: int | None = None,
        tool_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create a new operator-owned discount coupon.

        The coupon owns its binding: ``tool_ids`` names the tools it
        discounts, and re-pricing a tool never touches it. A coupon bound
        to no tool discounts nothing, however many patrons redeem it.

        Args:
            name: The catchy code patrons type to redeem
                (operator-scoped uniqueness).
            discount_percent: Percentage off the base price (0-100).
            valid_from: ISO-8601 datetime when the coupon becomes active.
            valid_until: ISO-8601 datetime when the coupon expires.
            uses_per_patron: How many tool calls one patron can claim the
                discount on (default 1; pass null/None for unlimited
                within the window).
            total_uses: Aggregate cap across all patrons (default None =
                unlimited).
            tool_ids: The tools this coupon discounts — tool ids or MCP
                tool names, or ``["*"]`` for every tool priced above zero.

        Returns the new coupon row. RESTRICTED to operator — requires proof.
        """
        err = await rt.require_caller_proof(rt.operator_npub())
        if err:
            return err

        cv = await rt.coupons_vault()
        result = await mint_coupon_tool(
            cv, rt.operator_npub(),
            name=name,
            discount_percent=discount_percent,
            valid_from=valid_from,
            valid_until=valid_until,
            uses_per_patron=uses_per_patron,
            total_uses=total_uses,
            tool_ids=tool_ids,
            known_tools=rt._known_tools(),
        )
        rt._forget_bound_coupons()
        return result

    @tool
    async def list_coupons() -> dict[str, Any]:
        """List every coupon this operator has minted (newest first).

        Each row carries the current ``times_redeemed`` counter — the
        Studio renders a progress bar from this against ``total_uses``.
        RESTRICTED to operator — requires proof.
        """
        err = await rt.require_caller_proof(rt.operator_npub())
        if err:
            return err

        cv = await rt.coupons_vault()
        return await list_coupons_tool(cv, rt.operator_npub())

    @tool
    async def update_coupon(
        coupon_id: str,
        name: str | None = None,
        discount_percent: float | None = None,
        valid_from: str | None = None,
        valid_until: str | None = None,
        uses_per_patron: int | None = None,
        total_uses: int | None = None,
        clear_uses_per_patron: bool = False,
        clear_total_uses: bool = False,
        tool_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Patch a coupon's editable fields.

        Pass only the fields you want to change.  To set a cap to
        unlimited (NULL in the schema), pass ``clear_uses_per_patron=true``
        or ``clear_total_uses=true``.  Renaming the code is allowed —
        existing patron redemption rows survive (they key on coupon id).
        ``tool_ids`` replaces the coupon's binding — tool ids or MCP tool
        names, ``["*"]`` for every paid tool, ``[]`` to unbind it.

        RESTRICTED to operator — requires proof.

        Args:
            coupon_id: The id of the coupon to change (from list_coupons).
            name: A new code for patrons to type.
            discount_percent: A new percentage off the base price (0-100).
            valid_from: A new ISO-8601 datetime when the coupon becomes active.
            valid_until: A new ISO-8601 datetime when the coupon expires.
            uses_per_patron: A new number of discounted calls per patron.
            total_uses: A new number of redemptions across all patrons.
            clear_uses_per_patron: True makes discounted calls per patron unlimited.
            clear_total_uses: True makes total redemptions unlimited.
            tool_ids: The tools the coupon discounts: tool ids or MCP tool names,
                ["*"] for every paid tool, [] to unbind it.
        """
        err = await rt.require_caller_proof(rt.operator_npub())
        if err:
            return err

        cv = await rt.coupons_vault()
        result = await update_coupon_tool(
            cv, rt.operator_npub(), coupon_id,
            name=name,
            discount_percent=discount_percent,
            valid_from=valid_from,
            valid_until=valid_until,
            uses_per_patron=uses_per_patron,
            total_uses=total_uses,
            clear_uses_per_patron=clear_uses_per_patron,
            clear_total_uses=clear_total_uses,
            tool_ids=tool_ids,
            known_tools=rt._known_tools(),
        )
        rt._forget_bound_coupons()
        return result

    @tool
    async def delete_coupon(coupon_id: str) -> dict[str, Any]:
        """Delete a coupon.  Cascades to all patron redemptions.

        Any chain step referencing the deleted coupon_id becomes a
        no-op (the constraint returns neutral on unknown ids) — the
        Studio surfaces orphan references as warnings.

        RESTRICTED to operator — requires proof.

        Args:
            coupon_id: The id of the coupon to delete (from list_coupons).
        """
        err = await rt.require_caller_proof(rt.operator_npub())
        if err:
            return err

        cv = await rt.coupons_vault()
        result = await delete_coupon_tool(cv, rt.operator_npub(), coupon_id)
        rt._forget_bound_coupons()
        return result

    @tool
    async def redeem_coupon(npub: str, code: str) -> dict[str, Any]:
        """Claim a coupon by its name (the code the operator shared).

        Looks up the operator's coupon by ``code``, validates the window
        and total cap, and records a per-patron redemption row.
        Subsequent paid tool calls on this MCP auto-apply the discount
        until ``uses_per_patron`` is exhausted.

        Free — no credits required.  Requires proof of ``npub``.
        Idempotent: redeeming the same code twice returns the existing
        redemption.

        Args:
            npub: The patron's Nostr public key (npub1...).
            code: The coupon code the operator shared.
        """
        try:
            resolved = resolve_npub(npub)
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        err = await rt.require_caller_proof(resolved)
        if err:
            return err

        cv = await rt.coupons_vault()
        return await redeem_coupon_tool(
            cv, rt.operator_npub(), resolved, code,
        )

    @tool
    async def list_my_coupons(npub: str) -> dict[str, Any]:
        """List the coupons this patron has redeemed on this operator.

        Returns both active and exhausted redemptions with a per-row
        ``status`` (``active`` / ``window_closed`` / ``patron_limit`` /
        ``total_limit``).  Free — requires proof of ``npub``.

        Args:
            npub: The patron's Nostr public key (npub1...).
        """
        try:
            resolved = resolve_npub(npub)
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        err = await rt.require_caller_proof(resolved)
        if err:
            return err

        cv = await rt.coupons_vault()
        return await list_my_coupons_tool(cv, rt.operator_npub(), resolved)

    @tool
    async def forget_coupon(
        npub: str, coupon_id: str,
    ) -> dict[str, Any]:
        """Remove a coupon from this patron's redemption list.

        The discount stops applying and the coupon leaves the list. The
        coupon itself still exists at the operator, and the patron can
        re-redeem the same code while the window allows, with the uses
        already spent still counted.  Free — requires proof of ``npub``.

        Args:
            npub: The patron's Nostr public key (npub1...).
            coupon_id: The id of the redeemed coupon to remove (from
                list_my_coupons).
        """
        try:
            resolved = resolve_npub(npub)
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        err = await rt.require_caller_proof(resolved)
        if err:
            return err

        cv = await rt.coupons_vault()
        return await forget_coupon_tool(cv, resolved, coupon_id)
