"""The Oracle's free tools, relayed under the operator's own slug.

Each tool here calls the DPYC Oracle MCP-to-MCP and returns its answer, so a
patron can ask about the community (how to join, the tax rate, a member, the
Lightning wallets to pay with) from whichever operator they are talking to.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tollbooth.runtime import OperatorRuntime


async def _call_oracle(
    tool_name: str,
    args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call an Oracle tool via MCP-to-MCP against the SDK's fixed Oracle anchor.

    No registry lookup to find the Oracle — its endpoint is the one coordinate
    an operator knows a priori (``DPYC_ORACLE_MCP_URL``).
    """
    from tollbooth.oracle_client import OracleClientError, default_oracle_client

    try:
        return await default_oracle_client().call_tool(tool_name, args or {})
    except OracleClientError as e:
        return {"success": False, "error": f"Oracle delegation failed: {e}"}


def register(
    mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any], *, slug: str,
) -> None:
    """Register the Oracle's free tools under ``<slug>_oracle_``."""
    from tollbooth.slug_tools import make_slug_tool

    # Oracle-delegated tools live under the operator's namespace too —
    # e.g. `schwab_oracle_about` rather than a bare `oracle_about`. This
    # keeps every wire-exposed name under a single slug per operator so
    # downstream clients can derive the slug unambiguously.
    oracle_tool = make_slug_tool(
        mcp, f"{slug}_oracle", lambda name: rt.identity_for(f"oracle_{name}"),
    )

    @oracle_tool
    async def how_to_join() -> dict[str, Any]:
        """Get DPYC onboarding instructions from the Oracle. Free."""
        return await _call_oracle("how_to_join")

    @oracle_tool
    async def get_tax_rate() -> dict[str, Any]:
        """Get the current DPYC certification tax rate. Free."""
        return await _call_oracle("get_tax_rate")

    @oracle_tool
    async def lookup_member(npub: str) -> dict[str, Any]:
        """Look up a DPYC community member by npub. Free.

        Args:
            npub: The Nostr public key (npub1...) of the member to look up.
        """
        return await _call_oracle("lookup_member", {"npub": npub})

    @oracle_tool
    async def about() -> dict[str, Any]:
        """Describe the DPYC ecosystem via the Oracle. Free."""
        return await _call_oracle("about")

    @oracle_tool
    async def network_advisory() -> dict[str, Any]:
        """Get active network advisories from the Oracle. Free."""
        return await _call_oracle("network_advisory")

    @oracle_tool
    async def lightning_wallets() -> dict[str, Any]:
        """Lightning wallets a newcomer can install to pay an invoice. Free.

        Each comes with its App Store, Google Play and web links, a one-line
        description, whether it holds the keys for you and whether it can buy
        bitcoin in the app; the network's pick first, the rest ranked by a
        live web search when the Oracle has one.
        """
        return await _call_oracle("lightning_wallets")
