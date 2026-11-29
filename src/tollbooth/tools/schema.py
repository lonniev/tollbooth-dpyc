"""``restore_neon_schema``: prepare the operator's database schema again.

A recovery tool for an operator whose Neon database keeps answering 4xx. The
schema work itself is in :mod:`tollbooth.vaults.schema`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tollbooth.runtime import OperatorRuntime


def register(mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any]) -> None:
    """Register ``restore_neon_schema``."""

    @tool
    async def restore_neon_schema() -> dict[str, Any]:
        """Prepare this operator's database schema again, ignoring the breadcrumb.

        Diagnostic / recovery tool for when Neon keeps answering 4xx and the
        operator suspects a table or grant is missing. Every statement is
        idempotent, so a clean re-run is harmless; the breadcrumb is rewritten
        at the end. Returns one step per concern, with Neon's own error text
        inline for any that failed.

        RESTRICTED to operator — requires proof (nsec-signed).
        """
        err = await rt.require_caller_proof(rt.operator_npub())
        if err:
            return err

        try:
            vault = await rt.vault()
        except Exception as exc:  # noqa: BLE001
            return {
                "success": False,
                "error_type": type(exc).__name__,
                "error": f"Could not open vault: {exc}",
            }

        from tollbooth.vaults.schema import SchemaPrepError, prepare_schema
        try:
            steps = await prepare_schema(vault, force=True)
        except SchemaPrepError as exc:
            steps = exc.steps
        all_ok = bool(steps) and all(s.get("ok") for s in steps)
        return {
            "success": all_ok,
            "steps": steps,
            "message": (
                "Schema setup re-run completed cleanly."
                if all_ok else
                "Some schema steps failed — see steps[] for per-step error messages."
            ),
        }
