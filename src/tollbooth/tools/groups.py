"""Role-scoped groups: invite, accept, and act by membership rather than by owner npub.

An operator that sets ``OperatorRuntime.group_policy`` gets these tools.
A group is owned by one npub. The owner (or a role the policy lets invite)
asks another npub to join in a named role; the invitee accepts with a signed
Secure Courier reply. Access checks then use membership
(``OperatorRuntime.require_group_role``), and records can carry ``your_roles``.

Sponsorship — seeing and funding a member's account — stays on the existing
peer-grant path (``request_peer_grant``). A group membership never pays for
anyone.

List tools take ``limit`` and ``offset``. There is no fetch-all.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from tollbooth.groups import (
    DEFAULT_PAGE,
    GroupPolicy,
    attach_your_roles,
    clip_kind,
    clip_name,
    page_bounds,
    require_group_id,
    your_roles,
)
from tollbooth.tools.proof import (
    GROUP_INVITE_SERVICE,
    GROUP_REVOKE_SERVICE,
    ApprovalReply,
    _proof_channel,
    collect_signed_approval,
    send_approval_request,
)

if TYPE_CHECKING:
    from tollbooth.runtime import OperatorRuntime

logger = logging.getLogger(__name__)

INVITE_TTL_SECONDS = 7 * 24 * 3600


def _short(npub: str) -> str:
    return npub[:16] + "…" if len(npub) > 20 else npub


def _invite_channel(group_id: str, member_npub: str) -> str:
    return hashlib.sha256(f"{group_id}:{member_npub}".encode()).hexdigest()[:16]


def _store_unavailable() -> dict[str, Any]:
    from tollbooth.constants import ErrorCode
    return {
        "success": False,
        "error_code": ErrorCode.WARMING_UP,
        "error": "Groups could not be read just now. Retry in 10-15 seconds.",
    }


def _policy(rt: Any) -> GroupPolicy:
    policy = getattr(rt, "group_policy", None)
    if policy is None:
        raise RuntimeError("group tools require OperatorRuntime.group_policy")
    return policy


def _refuse(message: str, *, code: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {"success": False, "error": message}
    if code:
        out["error_code"] = code
    return out


async def _prove(rt: Any, npub: str, *, param: str = "npub") -> tuple[str, dict[str, Any] | None]:
    err = rt.npub_validation_error(npub, param=param)
    if err is not None:
        return "", err
    if refused := await rt.require_caller_proof(npub):
        return "", refused
    return rt.resolve_npub(npub), None


async def _load_group(rt: Any, group_id: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    try:
        gid = require_group_id(group_id)
    except ValueError as exc:
        return None, _refuse(str(exc))
    try:
        group = await (await rt.group_store()).get(gid)
    except Exception as exc:  # noqa: BLE001
        logger.warning("group store unavailable: %s", type(exc).__name__)
        return None, _store_unavailable()
    if group is None:
        return None, _refuse(f"No group {gid!r} here.")
    return group, None


async def create_owned_group(
    rt: Any, owner_npub: str, name: str, kind: str = "", *, group_id: str = "",
) -> dict[str, Any]:
    """Create a group and record *owner_npub* as its owner.

    Operators that already proved the owner call this. The MCP tool
    ``create_group`` proves the caller, then calls here. Signing stays
    inside the SDK. Pass ``group_id`` when the operator's own record id
    is the group id. An existing group with that id is returned as-is
    when the same npub owns it.
    """
    err = rt.npub_validation_error(owner_npub, param="npub")
    if err is not None:
        raise ValueError(str(err.get("error") or "npub is required"))
    owner = rt.resolve_npub(owner_npub)
    cleaned = clip_name(name)
    kind_clean = clip_kind(kind)
    policy = _policy(rt)
    from tollbooth.identity_credential import (
        DEFAULT_GROUP_MEMBERSHIP_TTL_SECONDS,
        sign_group_membership,
    )
    from tollbooth.vaults.group_store import new_group_id
    store = await rt.group_store()
    if group_id:
        group_id = require_group_id(group_id)
        existing = await store.get(group_id)
        if existing is not None:
            if existing["owner_npub"] != owner:
                raise ValueError(f"Group {group_id!r} already belongs to another owner.")
            return existing
    else:
        group_id = new_group_id()
    # The owner's npub proof is the consent. The envelope still names an
    # approver signature so it verifies like every other membership.
    challenge = hashlib.sha256(f"group-owner:{group_id}:{owner}".encode()).hexdigest()
    grant_json = sign_group_membership(
        owner, owner, rt._get_nsec(),
        group_id=group_id, role=policy.owner_role, origin="owner",
        challenge_hash=challenge,
        approver_sig=challenge,
        approver_event_id=f"owner-proof:{group_id}",
        ttl_seconds=DEFAULT_GROUP_MEMBERSHIP_TTL_SECONDS,
    )
    envelope = json.dumps({"grant": json.loads(grant_json)}, separators=(",", ":"))
    expires_at = int(time.time()) + DEFAULT_GROUP_MEMBERSHIP_TTL_SECONDS
    return await store.create(
        owner, name=cleaned, kind=kind_clean, envelope=envelope,
        expires_at=expires_at, role=policy.owner_role, group_id=group_id,
    )


async def create_group_tool(rt: Any, npub: str, name: str, kind: str = "") -> dict[str, Any]:
    owner, err = await _prove(rt, npub)
    if err is not None:
        return err
    try:
        created = await create_owned_group(rt, owner, name, kind)
    except ValueError as exc:
        return _refuse(str(exc))
    except Exception as exc:  # noqa: BLE001
        logger.warning("group create failed: %s", exc)
        return _store_unavailable()
    record = attach_your_roles(created, _policy(rt).owner_role)
    return {"success": True, "group": record, "your_roles": record["your_roles"]}


async def list_groups_tool(
    rt: Any, npub: str, limit: int = DEFAULT_PAGE, offset: int = 0,
) -> dict[str, Any]:
    member, err = await _prove(rt, npub)
    if err is not None:
        return err
    try:
        size, skip = page_bounds(limit, offset)
    except ValueError as exc:
        return _refuse(str(exc))
    try:
        page = await (await rt.group_store()).list_for_member(member, limit=size, offset=skip)
    except Exception as exc:  # noqa: BLE001
        logger.warning("group store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    groups = [attach_your_roles(g, g.get("role")) for g in page["groups"]]
    return {
        "success": True, "npub": member, "groups": groups,
        "total": page["total"], "limit": page["limit"], "offset": page["offset"],
    }


async def list_my_group_invites_tool(
    rt: Any, npub: str, limit: int = DEFAULT_PAGE, offset: int = 0,
) -> dict[str, Any]:
    member, err = await _prove(rt, npub)
    if err is not None:
        return err
    try:
        size, skip = page_bounds(limit, offset)
    except ValueError as exc:
        return _refuse(str(exc))
    try:
        page = await (await rt.group_store()).list_invites_for(member, limit=size, offset=skip)
    except Exception as exc:  # noqa: BLE001
        logger.warning("group store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    return {
        "success": True, "npub": member, "invites": page["invites"],
        "total": page["total"], "limit": page["limit"], "offset": page["offset"],
    }


async def get_group_tool(rt: Any, npub: str, group_id: str) -> dict[str, Any]:
    member, err = await _prove(rt, npub)
    if err is not None:
        return err
    group, err = await _load_group(rt, group_id)
    if err is not None:
        return err
    assert group is not None
    try:
        row = await (await rt.group_store()).get_member(group["group_id"], member)
    except Exception as exc:  # noqa: BLE001
        logger.warning("group store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    if row is None or row["status"] != "active":
        return _refuse("You are not a member of that group.")
    valid = await rt.membership_valid(group, row)
    if not valid:
        return _refuse("You are not a member of that group.")
    return {"success": True, "group": attach_your_roles(group, row["role"]), "your_roles": your_roles(row["role"])}


async def invite_group_member_tool(
    rt: Any, npub: str, group_id: str, member_npub: str, role: str, *, service_name: str,
) -> dict[str, Any]:
    inviter, err = await _prove(rt, npub)
    if err is not None:
        return err
    bad = rt.npub_validation_error(member_npub, param="member_npub")
    if bad is not None:
        return bad
    invitee = rt.resolve_npub(member_npub)
    policy = _policy(rt)
    role_clean = str(role or "").strip()
    if not policy.allows(role_clean):
        return _refuse(f"role must be one of {', '.join(policy.roles)}.")
    if role_clean == policy.owner_role:
        return _refuse("The owner role is held by the group owner; invite another role.")
    group, err = await _load_group(rt, group_id)
    if err is not None:
        return err
    assert group is not None
    if invitee == group["owner_npub"]:
        return _refuse("The owner is already a member.")
    gate = await rt.require_group_role(inviter, group["group_id"], *policy.invite_roles)
    if gate is not None:
        return gate
    courier = await rt.courier()
    if courier is None:
        from tollbooth.constants import ErrorCode
        return {
            "success": False,
            "error_code": ErrorCode.SECURE_COURIER_UNAVAILABLE,
            "error": "Secure Courier not configured.",
        }
    try:
        stored = await (await rt.group_store()).put_invite(
            group["group_id"], invitee, role=role_clean, invited_by=inviter,
            expires_at=int(time.time()) + INVITE_TTL_SECONDS,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("group store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    if not stored:
        return _refuse("That npub is already a member of this group.")
    where = service_name or "this service"
    greeting = (
        f"{_short(inviter)} invites you to join {group['name'] or group['group_id']} "
        f"at {where} as {role_clean}.\n"
        "Approve only if you know them."
    )
    sent = await send_approval_request(
        courier, invitee,
        service=GROUP_INVITE_SERVICE,
        channel=_invite_channel(group["group_id"], invitee),
        holder=invitee,
        greeting=greeting,
        reason=f"Group invite: {group['group_id']} as {role_clean}",
        verify_at=None,
        label="Group invite",
        receive_tool="accept_group_invite",
    )
    return sent


async def accept_group_invite_tool(
    rt: Any, npub: str, group_id: str, nonce: str,
) -> dict[str, Any]:
    from tollbooth.constants import ErrorCode as _EC
    if not nonce:
        return {
            "success": False,
            "error_code": _EC.NONCE_MISSING,
            "error": "nonce is required — pass the nonce invite_group_member returned.",
        }
    invitee, err = await _prove(rt, npub)
    if err is not None:
        return err
    group, err = await _load_group(rt, group_id)
    if err is not None:
        return err
    assert group is not None
    try:
        store = await rt.group_store()
        pending = await store.get_member(group["group_id"], invitee)
    except Exception as exc:  # noqa: BLE001
        logger.warning("group store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    if pending is None or pending["status"] != "invited":
        return _refuse("There is no open invite for you to that group.")
    if pending["expires_at"] <= int(time.time()):
        await store.drop_invite(group["group_id"], invitee)
        return _refuse("That invite has expired. Ask to be invited again.")
    courier = await rt.courier()
    if courier is None:
        return {
            "success": False,
            "error_code": _EC.SECURE_COURIER_UNAVAILABLE,
            "error": "Secure Courier not configured.",
        }
    reply = await collect_signed_approval(
        rt, courier._exchange, invitee,
        f"{GROUP_INVITE_SERVICE}#{_invite_channel(group['group_id'], invitee)}",
        nonce, holder=invitee, request_tool="invite_group_member",
    )
    if not isinstance(reply, ApprovalReply):
        return reply

    from tollbooth.identity_credential import (
        DEFAULT_GROUP_MEMBERSHIP_TTL_SECONDS,
        sign_group_membership,
    )
    ttl = DEFAULT_GROUP_MEMBERSHIP_TTL_SECONDS
    try:
        grant_json = sign_group_membership(
            invitee, group["owner_npub"], rt._get_nsec(),
            group_id=group["group_id"], role=pending["role"], origin="invite",
            challenge_hash=hashlib.sha256(nonce.encode()).hexdigest(),
            approver_sig=reply.patron_sig,
            approver_event_id=reply.patron_event_id,
            ttl_seconds=ttl,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("group-membership issuance failed: %s", exc)
        return {"success": False, "error": f"Failed to issue the membership: {exc}"}

    expires_at = int(time.time()) + ttl
    envelope = json.dumps({"grant": json.loads(grant_json)}, separators=(",", ":"))
    if not await store.activate(group["group_id"], invitee, envelope=envelope, expires_at=expires_at):
        return _refuse("That invite is no longer open.")
    until = datetime.fromtimestamp(expires_at, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    try:
        courier._exchange.send_dm(
            invitee,
            f"You joined {group['name'] or group['group_id']} as {pending['role']}.\n"
            "Leave any time with leave_group.",
        )
    except Exception:
        logger.debug("group-invite confirmation DM failed", exc_info=True)
    return {
        "success": True,
        "group_id": group["group_id"],
        "member_npub": invitee,
        "role": pending["role"],
        "your_roles": your_roles(pending["role"]),
        "expires_at": until,
        "popped_dms": reply.popped,
    }


async def decline_group_invite_tool(rt: Any, npub: str, group_id: str) -> dict[str, Any]:
    invitee, err = await _prove(rt, npub)
    if err is not None:
        return err
    group, err = await _load_group(rt, group_id)
    if err is not None:
        return err
    assert group is not None
    try:
        dropped = await (await rt.group_store()).drop_invite(group["group_id"], invitee)
    except Exception as exc:  # noqa: BLE001
        logger.warning("group store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    courier = await rt.courier()
    if courier is not None:
        try:
            await courier._exchange.close_channel(
                invitee, f"{GROUP_INVITE_SERVICE}#{_invite_channel(group['group_id'], invitee)}",
            )
        except Exception:
            logger.debug("invite channel not closed on decline", exc_info=True)
    return {
        "success": True,
        "declined": dropped,
        "group_id": group["group_id"],
        "message": "Invite declined." if dropped else "There was no open invite for you to that group.",
    }


async def leave_group_tool(rt: Any, npub: str, group_id: str) -> dict[str, Any]:
    member, err = await _prove(rt, npub)
    if err is not None:
        return err
    group, err = await _load_group(rt, group_id)
    if err is not None:
        return err
    assert group is not None
    if member == group["owner_npub"]:
        return _refuse("The owner cannot leave. Dissolve the group instead.")
    try:
        removed = await (await rt.group_store()).remove_member(group["group_id"], member)
    except Exception as exc:  # noqa: BLE001
        logger.warning("group store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    return {
        "success": True,
        "left": removed,
        "group_id": group["group_id"],
        "message": "You left the group." if removed else "You were not a member of that group.",
    }


def _needs_group_step_up() -> bool:
    """A holder session must step up to remove someone else or dissolve a group.

    Direct Nostr-signed requests skip that step-up: the key itself is the proof.
    Leaving or declining is the caller acting on themselves, like a holder
    signing itself out, and needs no step-up.
    """
    from tollbooth.holder_auth import signed_npub
    return not bool(signed_npub())


async def _group_step_up(
    rt: Any, patron: str, *, action: str, nonce: str, receive_tool: str,
) -> dict[str, Any] | None:
    from tollbooth.constants import ErrorCode
    from tollbooth.holder_auth import current_holder
    from tollbooth.tools.grants import _courier_expires_at

    holder = current_holder() or ""
    if not holder:
        return {
            "success": False,
            "error_code": ErrorCode.PROOF_REQUIRED,
            "error": "This connection cannot confirm a group revocation.",
        }
    courier = await rt.courier()
    if courier is None:
        return {
            "success": False,
            "error_code": ErrorCode.SECURE_COURIER_UNAVAILABLE,
            "error": "Secure Courier not configured.",
        }
    channel = _proof_channel(holder)
    state = f"{GROUP_REVOKE_SERVICE}#{channel}"
    greeting = (
        f"{rt._service_name or 'This service'} asks to {action} "
        f"for {patron[:16]}…. Reply to confirm."
    )
    if not nonce:
        sent = await send_approval_request(
            courier, patron,
            service=GROUP_REVOKE_SERVICE, channel=channel, holder=holder,
            greeting=greeting, reason=action, verify_at=None,
            label="Group revocation request", receive_tool=receive_tool,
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
                "Removing another member, or dissolving a group, from a holder "
                f"session needs a fresh Secure Courier confirmation. Reply to the "
                f"DM, then call {receive_tool} again with this nonce."
            ),
        }
    reply = await collect_signed_approval(
        rt, courier._exchange, patron, state, nonce,
        holder=holder, request_tool=receive_tool,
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


async def remove_group_member_tool(
    rt: Any, npub: str, group_id: str, member_npub: str, step_up_nonce: str = "",
) -> dict[str, Any]:
    actor, err = await _prove(rt, npub)
    if err is not None:
        return err
    bad = rt.npub_validation_error(member_npub, param="member_npub")
    if bad is not None:
        return bad
    target = rt.resolve_npub(member_npub)
    policy = _policy(rt)
    group, err = await _load_group(rt, group_id)
    if err is not None:
        return err
    assert group is not None
    if target == group["owner_npub"]:
        return _refuse("The owner cannot be removed. Dissolve the group instead.")
    gate = await rt.require_group_role(actor, group["group_id"], *policy.remove_roles)
    if gate is not None:
        return gate
    if _needs_group_step_up():
        pending = await _group_step_up(
            rt, actor, action=f"remove {_short(target)} from {group['group_id']}",
            nonce=step_up_nonce, receive_tool="remove_group_member",
        )
        if pending is not None:
            return pending
    try:
        removed = await (await rt.group_store()).remove_member(group["group_id"], target)
    except Exception as exc:  # noqa: BLE001
        logger.warning("group store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    return {
        "success": True,
        "removed": removed,
        "group_id": group["group_id"],
        "member_npub": target,
        "message": (
            f"{_short(target)} is no longer a member."
            if removed else f"{_short(target)} was not a member of that group."
        ),
    }


async def dissolve_group_tool(
    rt: Any, npub: str, group_id: str, step_up_nonce: str = "",
) -> dict[str, Any]:
    owner, err = await _prove(rt, npub)
    if err is not None:
        return err
    group, err = await _load_group(rt, group_id)
    if err is not None:
        return err
    assert group is not None
    if owner != group["owner_npub"]:
        return _refuse("Only the owner may dissolve the group.")
    if _needs_group_step_up():
        pending = await _group_step_up(
            rt, owner, action=f"dissolve group {group['group_id']}",
            nonce=step_up_nonce, receive_tool="dissolve_group",
        )
        if pending is not None:
            return pending
    try:
        gone = await (await rt.group_store()).dissolve(group["group_id"])
    except Exception as exc:  # noqa: BLE001
        logger.warning("group store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    return {
        "success": True,
        "dissolved": gone,
        "group_id": group["group_id"],
    }


async def list_group_members_tool(
    rt: Any, npub: str, group_id: str, limit: int = DEFAULT_PAGE, offset: int = 0,
    status: str = "active",
) -> dict[str, Any]:
    member, err = await _prove(rt, npub)
    if err is not None:
        return err
    try:
        size, skip = page_bounds(limit, offset)
    except ValueError as exc:
        return _refuse(str(exc))
    wanted = str(status or "active").strip() or "active"
    if wanted not in ("active", "invited"):
        return _refuse("status must be active or invited.")
    group, err = await _load_group(rt, group_id)
    if err is not None:
        return err
    assert group is not None
    gate = await rt.require_group_role(member, group["group_id"])
    if gate is not None:
        # Invitees may see their own pending invite via get? They are not members yet.
        return gate
    policy = _policy(rt)
    if wanted == "invited":
        role_gate = await rt.require_group_role(member, group["group_id"], *policy.invite_roles)
        if role_gate is not None:
            return role_gate
    try:
        page = await (await rt.group_store()).list_members(
            group["group_id"], limit=size, offset=skip, status=wanted,
        )
        mine = await (await rt.group_store()).get_member(group["group_id"], member)
    except Exception as exc:  # noqa: BLE001
        logger.warning("group store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    role = mine["role"] if mine and mine["status"] == "active" else None
    # your_roles on each row is the CALLER's roles, not the row's. Task Booth
    # puts the caller's roles on the record they are looking at.
    members = [{**m, "your_roles": your_roles(role)} for m in page["members"]]
    return {
        "success": True,
        "group_id": group["group_id"],
        "members": members,
        "your_roles": your_roles(role),
        "total": page["total"],
        "limit": page["limit"],
        "offset": page["offset"],
        "status": wanted,
    }


def register(
    mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any], *, service_name: str,
) -> None:
    """Register the group membership tools. Call only when ``rt.group_policy`` is set."""

    @tool
    async def create_group(npub: str = "", name: str = "", kind: str = "") -> dict[str, Any]:
        """Create a group you own. Free.

        You become its first member, in the operator's owner role. ``kind`` is
        an optional operator-facing label (for example ``family_office``).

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
        """List one page of groups you belong to. Free.

        Each group carries ``your_roles``. Pass ``offset`` from the previous
        page to continue. There is no fetch-all.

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

        Each row names the group, the role, and who invited you. Pass
        ``offset`` from the previous page to continue. There is no fetch-all.
        Accept with ``accept_group_invite`` or decline with
        ``decline_group_invite``.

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
        """Invite an npub to a group in a named role. Free.

        The caller must hold a role the operator lets invite. The invitee
        gets an approval DM and joins only after they accept.

        **Human-in-the-loop:** after calling this, STOP and wait for the
        invitee to reply. The invitee then calls ``accept_group_invite`` once
        with the nonce (it is also in the invite DM).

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

        **Call this only after you have replied to the invite DM.** It drains
        only the pinned relay, once. The caller proves the invited npub.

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

        The owner cannot leave; they dissolve the group instead.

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

        The caller must hold a role the operator lets remove. A Nostr-signed
        request removes at once. A holder session needs a fresh Secure Courier
        confirmation: call once without ``step_up_nonce``, wait for the reply,
        then call again with the nonce. The owner cannot be removed.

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
        """List one page of a group's members. Free.

        Any active member may list active members. Listing pending invites
        needs a role the operator lets invite. Each row carries the caller's
        ``your_roles``. Pass ``offset`` to continue. There is no fetch-all.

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

        A Nostr-signed owner request dissolves at once. A holder session needs
        a Secure Courier confirmation, the same step-up ``remove_group_member``
        uses.

        Args:
            npub: Required. The owner's npub.
            group_id: Required. The group.
            step_up_nonce: The nonce from a prior step-up, once the owner replied.
        """
        return await dissolve_group_tool(rt, npub, group_id, step_up_nonce=step_up_nonce)
