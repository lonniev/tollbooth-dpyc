"""This operator's relationship with its Authority: its tax balance there,
asking to be adopted, and checking where that request stands.

The operator calls the chosen Authority MCP-to-MCP, signed with its own key,
so the Authority acts only on what this operator asked.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tollbooth.runtime import OperatorRuntime


def register(mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any]) -> None:
    """Register the Authority tools: this operator's balance there, and its adoption."""

    @tool
    async def check_authority_balance() -> dict[str, Any]:
        """Check this operator's tax balance at the Authority.

        Returns the sats available for certifying patron credit purchases.
        When this balance reaches zero, patron top-ups cannot be certified
        and the operator must call purchase_credits on the Authority.

        This is the operator's own funding — not a patron balance. Free.
        """
        try:
            certifier, _ = await rt._certifier()
            return await certifier.check_balance()
        except Exception as e:  # noqa: BLE001
            return {
                "success": False,
                "error": f"Authority balance check failed: {e}",
            }

    async def _remote_authority_call(
        authority_npub: str, tool_suffix: str, args: dict[str, Any],
    ) -> dict[str, Any]:
        """Resolve a chosen Authority's MCP URL from the registry and call a
        tool on it MCP-to-MCP, matching by name suffix (slug-independent).

        Returns the remote tool's structured dict, or raises on failure.
        """
        from tollbooth.mcp_client import service_client
        from tollbooth.oracle_client import default_oracle_client

        service = await default_oracle_client().resolve_service(npub=authority_npub)
        if not service or not service.get("url"):
            raise RuntimeError(
                f"Authority {authority_npub[:16]}... has no service URL in the registry."
            )
        url = service["url"]

        # Signed by this operator's key: the Authority acts on what it knows
        # this operator asked.
        async with service_client(url, rt._get_nsec()) as client:
            tools = await client.list_tools()
            name = next(
                (t.name for t in tools if t.name.endswith(tool_suffix)), None
            )
            if name is None:
                raise RuntimeError(
                    f"Authority at {url} exposes no '*{tool_suffix}' tool."
                )
            result = await client.call_tool(name, args)

        data = getattr(result, "data", None)
        if isinstance(data, dict):
            return data
        import json as _json
        for block in getattr(result, "content", []) or []:
            text = getattr(block, "text", None)
            if text:
                try:
                    return _json.loads(text)
                except (ValueError, TypeError):
                    return {"raw": text}
        return {}

    @tool
    async def request_adoption(
        authority_npub: str, service_url: str = "", display_name: str = "", note: str = "",
    ) -> dict[str, Any]:
        """Ask a chosen Authority to adopt this operator (deferred courtship).

        RESTRICTED to the operator — the request must be signed with this
        operator's key. Resolves the Authority's MCP endpoint from the
        community registry and delivers the request MCP-to-MCP on a
        connection this operator signs. The Authority
        records it as pending; its owner approves on their own time. Poll
        ``adoption_status`` for progress; the operator flips to ``ready``
        once the Authority provisions it.

        Args:
            authority_npub: npub of the Authority to request adoption from.
            service_url: this operator's MCP endpoint (advertised to the Authority).
            display_name: this operator's name for the community roster.
            note: optional message for the Authority owner.
        """
        # Only the operator's own key may ask. Never a grant: checking one
        # needs the vault, and an un-adopted orphan has no vault yet;
        # bootstrapping it is precisely what adoption provisions.
        from tollbooth.holder_auth import signed_npub
        if signed_npub() != rt.operator_npub():
            return {
                "success": False,
                "error": "Only the operator can request adoption — sign the request with its key.",
            }
        if not authority_npub.startswith("npub1"):
            return {"success": False, "error": "authority_npub must be a valid npub1..."}
        try:
            result = await _remote_authority_call(
                authority_npub,
                "receive_adoption_request",
                {
                    "operator_npub": rt.operator_npub(), "service_url": service_url,
                    "display_name": display_name, "note": note,
                },
            )
        except Exception as exc:  # noqa: BLE001
            return {"success": False, "error": f"Could not reach the Authority: {exc}"}
        result.setdefault("authority_npub", authority_npub)
        return result

    @tool
    async def adoption_status(authority_npub: str) -> dict[str, Any]:
        """Check this operator's adoption-request status at a chosen Authority.

        Free. Polls the Authority MCP-to-MCP for the status of this operator's
        request (pending / rejected / provisioned / closed).

        Args:
            authority_npub: The npub of the Authority the request was sent to.
        """
        if not authority_npub.startswith("npub1"):
            return {"success": False, "error": "authority_npub must be a valid npub1..."}
        try:
            return await _remote_authority_call(
                authority_npub,
                "get_adoption_status",
                {"operator_npub": rt.operator_npub()},
            )
        except Exception as exc:  # noqa: BLE001
            return {"success": False, "error": f"Could not reach the Authority: {exc}"}
