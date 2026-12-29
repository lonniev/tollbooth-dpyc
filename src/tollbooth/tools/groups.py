"""Group tool names kept as aliases of the team tools for one release.

FolioSteward's frontend calls ``invite_group_member`` and
``list_group_members`` by name, with ``group_id``. Those names and arguments
keep working. New callers use the team tools.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from tollbooth.groups import DEFAULT_PAGE
from tollbooth.tools.teams import (
    accept_team_invite_tool,
    create_owned_team,
    create_team_tool,
    decline_team_invite_tool,
    dissolve_team_tool,
    get_team_tool,
    invite_team_member_tool,
    leave_team_tool,
    list_my_team_invites_tool,
    list_team_members_tool,
    list_teams_tool,
    remove_team_member_tool,
)

if TYPE_CHECKING:
    from tollbooth.runtime import OperatorRuntime

# FolioSteward and existing tests import this name.
create_owned_group = create_owned_team


def _as_group_record(team: dict[str, Any]) -> dict[str, Any]:
    return {
        "group_id": team.get("group_id") or team.get("team_id") or "",
        "owner_npub": team.get("owner_npub") or "",
        "kind": team.get("kind") or "",
        "name": team.get("name") or "",
        "created_at": team.get("created_at") or 0,
        "your_roles": team.get("your_roles") or [],
        "role": team.get("role"),
    }


async def create_group_tool(rt: Any, npub: str, name: str, kind: str = "") -> dict[str, Any]:
    result = await create_team_tool(rt, npub, name, kind)
    if not result.get("success"):
        return result
    team = result["team"]
    record = _as_group_record(team)
    record["your_roles"] = result["your_roles"]
    return {"success": True, "group": record, "your_roles": result["your_roles"]}


async def list_groups_tool(
    rt: Any, npub: str, limit: int = DEFAULT_PAGE, offset: int = 0,
) -> dict[str, Any]:
    result = await list_teams_tool(rt, npub, limit=limit, offset=offset)
    if not result.get("success"):
        return result
    groups = [_as_group_record(t) | {"your_roles": t.get("your_roles") or []} for t in result["teams"]]
    return {
        "success": True, "npub": result["npub"], "groups": groups,
        "total": result["total"], "limit": result["limit"], "offset": result["offset"],
    }


async def list_my_group_invites_tool(
    rt: Any, npub: str, limit: int = DEFAULT_PAGE, offset: int = 0,
) -> dict[str, Any]:
    return await list_my_team_invites_tool(rt, npub, limit=limit, offset=offset)


async def get_group_tool(rt: Any, npub: str, group_id: str) -> dict[str, Any]:
    result = await get_team_tool(rt, npub, group_id)
    if not result.get("success"):
        err = dict(result)
        if "not a member of that team" in str(err.get("error") or ""):
            err["error"] = "You are not a member of that group."
        if str(err.get("error") or "").startswith("No team "):
            err["error"] = str(err["error"]).replace("No team ", "No group ", 1)
        return err
    team = result["team"]
    record = _as_group_record(team)
    record["your_roles"] = result["your_roles"]
    return {"success": True, "group": record, "your_roles": result["your_roles"]}


async def invite_group_member_tool(
    rt: Any, npub: str, group_id: str, member_npub: str, role: str, *, service_name: str,
) -> dict[str, Any]:
    result = await invite_team_member_tool(
        rt, npub, group_id, member_npub, role, service_name=service_name,
        receive_tool="accept_group_invite",
    )
    if result.get("success") is False and "already a member of this team" in str(result.get("error") or ""):
        result = dict(result)
        result["error"] = "That npub is already a member of this group."
    return result


async def accept_group_invite_tool(
    rt: Any, npub: str, group_id: str, nonce: str,
) -> dict[str, Any]:
    result = await accept_team_invite_tool(
        rt, npub, group_id, nonce, request_tool="invite_group_member", leave_tool="leave_group",
    )
    if result.get("success") is False:
        err = dict(result)
        msg = str(err.get("error") or "")
        err["error"] = msg.replace("that team", "that group").replace("invite_team_member", "invite_group_member")
        return err
    return result


async def decline_group_invite_tool(rt: Any, npub: str, group_id: str) -> dict[str, Any]:
    result = await decline_team_invite_tool(rt, npub, group_id)
    if result.get("success"):
        result = dict(result)
        result["message"] = str(result.get("message") or "").replace("that team", "that group")
    return result


async def leave_group_tool(rt: Any, npub: str, group_id: str) -> dict[str, Any]:
    result = await leave_team_tool(rt, npub, group_id)
    if result.get("success"):
        result = dict(result)
        result["message"] = str(result.get("message") or "").replace("the team", "the group")
    elif "Transfer or dissolve the team" in str(result.get("error") or ""):
        result = dict(result)
        result["error"] = "The owner cannot leave. Dissolve the group instead."
    return result


async def remove_group_member_tool(
    rt: Any, npub: str, group_id: str, member_npub: str, step_up_nonce: str = "",
) -> dict[str, Any]:
    result = await remove_team_member_tool(
        rt, npub, group_id, member_npub, step_up_nonce=step_up_nonce,
        receive_tool="remove_group_member",
    )
    if result.get("success"):
        result = dict(result)
        result["message"] = str(result.get("message") or "").replace("that team", "that group")
    elif "Transfer or dissolve the team" in str(result.get("error") or ""):
        result = dict(result)
        result["error"] = "The owner cannot be removed. Dissolve the group instead."
    return result


async def dissolve_group_tool(
    rt: Any, npub: str, group_id: str, step_up_nonce: str = "",
) -> dict[str, Any]:
    result = await dissolve_team_tool(
        rt, npub, group_id, step_up_nonce=step_up_nonce, receive_tool="dissolve_group",
    )
    if result.get("success") is False and "dissolve the team" in str(result.get("error") or ""):
        result = dict(result)
        result["error"] = "Only the owner may dissolve the group."
    return result


async def list_group_members_tool(
    rt: Any, npub: str, group_id: str, limit: int = DEFAULT_PAGE, offset: int = 0,
    status: str = "active",
) -> dict[str, Any]:
    return await list_team_members_tool(
        rt, npub, group_id, limit=limit, offset=offset, status=status,
    )


def register(
    mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any], *, service_name: str,
) -> None:
    """Register the group membership tools as aliases of the team tools."""

    @tool
    async def create_group(npub: str = "", name: str = "", kind: str = "") -> dict[str, Any]:
        """Create a group you own. Free. Alias of ``create_team``.

        Args:
            npub: Required. Your npub. This connection must prove it.
            name: Required. What to call the group.
            kind: Optional. A short label for the sort of group.
        """
        return await create_group_tool(rt, npub, name, kind)

    @tool
    async def list_groups(
        npub: str = "", limit: int = DEFAULT_PAGE, offset: int = 0,
    ) -> dict[str, Any]:
        """List one page of groups you belong to. Free. Alias of ``list_teams``.

        Args:
            npub: Required. Your npub.
            limit: Page size, 1 to 100. Default 20.
            offset: How many groups to skip. Default 0.
        """
        return await list_groups_tool(rt, npub, limit=limit, offset=offset)

    @tool
    async def list_my_group_invites(
        npub: str = "", limit: int = DEFAULT_PAGE, offset: int = 0,
    ) -> dict[str, Any]:
        """List one page of group invites waiting for you. Free.

        Args:
            npub: Required. Your npub.
            limit: Page size, 1 to 100. Default 20.
            offset: How many invites to skip. Default 0.
        """
        return await list_my_group_invites_tool(rt, npub, limit=limit, offset=offset)

    @tool
    async def get_group(npub: str = "", group_id: str = "") -> dict[str, Any]:
        """One group you belong to, with ``your_roles``. Free.

        Args:
            npub: Required. Your npub.
            group_id: Required. The group.
        """
        return await get_group_tool(rt, npub, group_id)

    @tool
    async def invite_group_member(
        npub: str = "", group_id: str = "", member_npub: str = "", role: str = "",
    ) -> dict[str, Any]:
        """Invite an npub to a group in a named role. Free. Alias of ``invite_team_member``.

        Args:
            npub: Required. The inviter's npub.
            group_id: Required. The group.
            member_npub: Required. The npub to invite.
            role: Required. One of the operator's role names, not the owner role.
        """
        return await invite_group_member_tool(
            rt, npub, group_id, member_npub, role, service_name=service_name,
        )

    @tool
    async def accept_group_invite(
        npub: str = "", group_id: str = "", nonce: str = "",
    ) -> dict[str, Any]:
        """Collect your signed approval and join the group. Free.

        Args:
            npub: Required. The invited npub.
            group_id: Required. The group.
            nonce: Required. The phrase ``invite_group_member`` returned.
        """
        return await accept_group_invite_tool(rt, npub, group_id, nonce)

    @tool
    async def decline_group_invite(npub: str = "", group_id: str = "") -> dict[str, Any]:
        """Decline an open invite to a group. Free.

        Args:
            npub: Required. The invited npub.
            group_id: Required. The group.
        """
        return await decline_group_invite_tool(rt, npub, group_id)

    @tool
    async def leave_group(npub: str = "", group_id: str = "") -> dict[str, Any]:
        """Leave a group you belong to. Free.

        Args:
            npub: Required. Your npub.
            group_id: Required. The group.
        """
        return await leave_group_tool(rt, npub, group_id)

    @tool
    async def remove_group_member(
        npub: str = "", group_id: str = "", member_npub: str = "", step_up_nonce: str = "",
    ) -> dict[str, Any]:
        """Remove another member from a group. Free.

        Args:
            npub: Required. The caller's npub.
            group_id: Required. The group.
            member_npub: Required. The member to remove.
            step_up_nonce: The nonce from a prior step-up, once the caller replied.
        """
        return await remove_group_member_tool(
            rt, npub, group_id, member_npub, step_up_nonce=step_up_nonce,
        )

    @tool
    async def list_group_members(
        npub: str = "", group_id: str = "", limit: int = DEFAULT_PAGE, offset: int = 0,
        status: str = "active",
    ) -> dict[str, Any]:
        """List one page of a group's members. Free. Alias of ``list_team_members``.

        Args:
            npub: Required. Your npub.
            group_id: Required. The group.
            limit: Page size, 1 to 100. Default 20.
            offset: How many members to skip. Default 0.
            status: ``active`` (default) or ``invited``.
        """
        return await list_group_members_tool(
            rt, npub, group_id, limit=limit, offset=offset, status=status,
        )

    @tool
    async def dissolve_group(
        npub: str = "", group_id: str = "", step_up_nonce: str = "",
    ) -> dict[str, Any]:
        """Dissolve a group you own, and every membership in it. Free.

        Args:
            npub: Required. The owner's npub.
            group_id: Required. The group.
            step_up_nonce: The nonce from a prior step-up, once the owner replied.
        """
        return await dissolve_group_tool(rt, npub, group_id, step_up_nonce=step_up_nonce)
