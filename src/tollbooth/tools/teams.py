"""Teams: invite, accept, and act by membership rather than by owner npub.

An operator that sets ``OperatorRuntime.team_policy`` or
``OperatorRuntime.group_policy`` gets these tools. A team is owned by one
npub. A member with ``manage`` asks another npub to join in a named role;
the invitee accepts with a signed Secure Courier reply.

Sponsorship stays on the peer-grant path. A membership never pays for anyone.

List tools take ``limit`` and ``offset``. There is no fetch-all.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from tollbooth.clock import now_int
from tollbooth.teams import (
    DEFAULT_PAGE,
    as_team_policy,
    attach_team_fields,
    clip_kind,
    clip_name,
    format_team_ref,
    gains_privileged,
    invite_roles_of,
    membership_ttl_seconds,
    page_bounds,
    parse_team_handle,
    remove_roles_of,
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
TEAM_ROLE_SERVICE = "team_role"


def _short(npub: str) -> str:
    return npub[:16] + "…" if len(npub) > 20 else npub


def _invite_channel(team_id: str, member_npub: str) -> str:
    return hashlib.sha256(f"{team_id}:{member_npub}".encode()).hexdigest()[:16]


def _role_channel(team_id: str, member_npub: str) -> str:
    return hashlib.sha256(f"role:{team_id}:{member_npub}".encode()).hexdigest()[:16]


def _store_unavailable() -> dict[str, Any]:
    from tollbooth.constants import ErrorCode
    return {
        "success": False,
        "error_code": ErrorCode.WARMING_UP,
        "error": "Teams could not be read just now. Retry in 10-15 seconds.",
    }


def raw_policy(rt: Any) -> Any:
    policy = getattr(rt, "team_policy", None) or getattr(rt, "group_policy", None)
    if policy is None:
        raise RuntimeError("team tools require OperatorRuntime.team_policy or group_policy")
    return policy


def team_policy(rt: Any) -> Any:
    return as_team_policy(raw_policy(rt))


def _refuse(message: str, *, code: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {"success": False, "error": message}
    if code:
        out["error_code"] = code
    return out


def _home(rt: Any) -> str:
    return rt.operator_npub()


def _handle(rt: Any, value: str) -> str:
    return parse_team_handle(value, home_npub=_home(rt))


async def _prove(rt: Any, npub: str, *, param: str = "npub") -> tuple[str, dict[str, Any] | None]:
    err = rt.npub_validation_error(npub, param=param)
    if err is not None:
        return "", err
    if refused := await rt.require_caller_proof(npub):
        return "", refused
    return rt.resolve_npub(npub), None


async def _load_team(rt: Any, handle: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    try:
        tid = _handle(rt, handle)
    except ValueError as exc:
        return None, _refuse(str(exc))
    try:
        team = await (await rt.group_store()).get(tid)
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return None, _store_unavailable()
    if team is None:
        return None, _refuse(f"No team {tid!r} here.")
    return team, None


def _public_team(rt: Any, team: dict[str, Any], role: str | None) -> dict[str, Any]:
    policy = team_policy(rt)
    out = attach_team_fields(team, home_npub=_home(rt), role=role, policy=policy)
    parent_id = team.get("parent_id") or ""
    out["parent_team_ref"] = format_team_ref(parent_id, _home(rt)) if parent_id else ""
    out["kind_label"] = policy.kind_labels.get(team.get("kind") or "", "")
    out["role_label"] = policy.role_labels.get(role or "", "")
    return out


async def _manage_gate(rt: Any, actor: str, team: dict[str, Any], roles: tuple[str, ...]) -> dict[str, Any] | None:
    gate = await rt.require_group_role(actor, team["group_id"], *roles)
    if gate is None:
        return None
    parent_id = team.get("parent_id") or ""
    if not parent_id:
        return gate
    parent_roles = invite_roles_of(raw_policy(rt))
    parent_gate = await rt.require_group_role(actor, parent_id, *parent_roles)
    return parent_gate


async def create_owned_team(
    rt: Any, owner_npub: str, name: str, kind: str = "", *, group_id: str = "", parent_id: str = "",
) -> dict[str, Any]:
    """Create a team and record *owner_npub* as its owner."""
    err = rt.npub_validation_error(owner_npub, param="npub")
    if err is not None:
        raise ValueError(str(err.get("error") or "npub is required"))
    owner = rt.resolve_npub(owner_npub)
    cleaned = clip_name(name)
    kind_clean = clip_kind(kind)
    policy = team_policy(rt)
    from tollbooth.identity_credential import (
        DEFAULT_GROUP_MEMBERSHIP_TTL_SECONDS,
        sign_group_membership,
    )
    from tollbooth.vaults.group_store import new_group_id
    store = await rt.group_store()
    if parent_id:
        parent = await store.get(parent_id)
        if parent is None:
            raise ValueError(f"No team {parent_id!r} here.")
        if parent.get("parent_id"):
            raise ValueError("A child team cannot itself have children.")
    if group_id:
        from tollbooth.groups import require_group_id
        group_id = require_group_id(group_id)
        existing = await store.get(group_id)
        if existing is not None:
            if existing["owner_npub"] != owner:
                raise ValueError(f"Team {group_id!r} already belongs to another owner.")
            return existing
    else:
        group_id = new_group_id()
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
    expires_at = now_int() + DEFAULT_GROUP_MEMBERSHIP_TTL_SECONDS
    return await store.create(
        owner, name=cleaned, kind=kind_clean, envelope=envelope,
        expires_at=expires_at, role=policy.owner_role, group_id=group_id, parent_id=parent_id,
    )


async def create_team_tool(
    rt: Any, npub: str, name: str, kind: str = "", parent_team_ref: str = "",
) -> dict[str, Any]:
    owner, err = await _prove(rt, npub)
    if err is not None:
        return err
    parent_id = ""
    if parent_team_ref:
        parent, err = await _load_team(rt, parent_team_ref)
        if err is not None:
            return err
        assert parent is not None
        gate = await _manage_gate(rt, owner, parent, invite_roles_of(raw_policy(rt)))
        if gate is not None:
            return gate
        parent_id = parent["group_id"]
    try:
        created = await create_owned_team(rt, owner, name, kind, parent_id=parent_id)
    except ValueError as exc:
        return _refuse(str(exc))
    except Exception as exc:  # noqa: BLE001
        logger.warning("team create failed: %s", exc)
        return _store_unavailable()
    policy = team_policy(rt)
    record = _public_team(rt, created, policy.owner_role)
    return {
        "success": True, "team": record, "team_ref": record["team_ref"],
        "team_id": record["team_id"], "your_roles": record["your_roles"],
        "your_capabilities": record["your_capabilities"],
    }


async def _scope_member(rt: Any, member: str, group_id: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The scope team, when *member* owns it or holds an active membership."""
    team, err = await _load_team(rt, group_id)
    if err is not None:
        return None, err
    assert team is not None
    if team.get("owner_npub") == member:
        return team, None
    gate = await rt.require_group_role(member, team["group_id"])
    if gate is not None:
        return None, _refuse("Only a member or the owner of that team can list it.")
    return team, None


async def _with_member_counts(rt: Any, teams: list[dict[str, Any]]) -> list[dict[str, Any]]:
    store = await rt.group_store()
    out = []
    for team in teams:
        counted = dict(team)
        counted["member_count"] = await store.count_active(team["team_id"])
        out.append(counted)
    return out


async def list_teams_tool(
    rt: Any, npub: str, kind: str = "", limit: int = DEFAULT_PAGE, offset: int = 0,
    owner_npub: str = "", group_id: str = "",
) -> dict[str, Any]:
    member, err = await _prove(rt, npub)
    if err is not None:
        return err
    try:
        size, skip = page_bounds(limit, offset)
        kind_clean = clip_kind(kind) if kind else ""
    except ValueError as exc:
        return _refuse(str(exc))
    owner_scope = str(owner_npub or "").strip()
    group_scope = str(group_id or "").strip()
    if owner_scope and group_scope:
        return _refuse("Pass owner_npub or group_id, not both.")
    if owner_scope:
        owner_err = rt.npub_validation_error(owner_scope, param="owner_npub")
        if owner_err is not None:
            return owner_err
        owner_scope = rt.resolve_npub(owner_scope)
    try:
        store = await rt.group_store()
        if group_scope:
            scope, scope_err = await _scope_member(rt, member, group_scope)
            if scope_err is not None:
                return scope_err
            assert scope is not None
            page = await store.list_children(scope["group_id"], limit=size, offset=skip, kind=kind_clean)
            teams = []
            for group in page["groups"]:
                row = await store.get_member(group["group_id"], member)
                role = row["role"] if row and row.get("status") == "active" else None
                teams.append(_public_team(rt, group, role))
            teams = await _with_member_counts(rt, teams)
            return {
                "success": True, "npub": member, "teams": teams,
                "total": page["total"], "limit": page["limit"], "offset": page["offset"],
                "group_id": scope["group_id"],
            }
        if owner_scope:
            owned = await store.list_owned(owner_scope)
            if kind_clean:
                owned = [group for group in owned if group.get("kind") == kind_clean]
            if member != owner_scope:
                visible = []
                for group in owned:
                    row = await store.get_member(group["group_id"], member)
                    if row and row.get("status") == "active":
                        visible.append({**group, "role": row["role"]})
                owned = visible
            else:
                owned = [{**group, "role": (await store.get_member(group["group_id"], member) or {}).get("role")} for group in owned]
            page_rows = owned[skip: skip + size]
            teams = [_public_team(rt, group, group.get("role")) for group in page_rows]
            teams = await _with_member_counts(rt, teams)
            return {
                "success": True, "npub": member, "teams": teams,
                "total": len(owned), "limit": size, "offset": skip,
                "owner_npub": owner_scope,
            }
        page = await store.list_for_member(
            member, limit=size, offset=skip, kind=kind_clean,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    teams = [_public_team(rt, g, g.get("role")) for g in page["groups"]]
    return {
        "success": True, "npub": member, "teams": teams,
        "total": page["total"], "limit": page["limit"], "offset": page["offset"],
    }


async def list_my_team_invites_tool(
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
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    invites = []
    for row in page["invites"]:
        invites.append({
            **row,
            "team_ref": format_team_ref(row["group_id"], _home(rt)),
        })
    return {
        "success": True, "npub": member, "invites": invites,
        "total": page["total"], "limit": page["limit"], "offset": page["offset"],
    }


async def get_team_tool(rt: Any, npub: str, team_ref: str) -> dict[str, Any]:
    member, err = await _prove(rt, npub)
    if err is not None:
        return err
    team, err = await _load_team(rt, team_ref)
    if err is not None:
        return err
    assert team is not None
    try:
        row = await (await rt.group_store()).get_member(team["group_id"], member)
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    if row is None or row["status"] != "active":
        parent_id = team.get("parent_id") or ""
        if parent_id:
            parent_gate = await rt.require_group_role(member, parent_id, *invite_roles_of(raw_policy(rt)))
            if parent_gate is None:
                record = _public_team(rt, team, None)
                record["your_capabilities"] = ["manage"]
                return {
                    "success": True, "team": record, "your_roles": [],
                    "your_capabilities": ["manage"], "checkers": [],
                }
        return _refuse("You are not a member of that team.")
    valid = await rt.membership_valid(team, row)
    if not valid:
        return _refuse("You are not a member of that team.")
    record = _public_team(rt, team, row["role"])
    try:
        checkers = await (await rt.group_store()).list_checkers(team["group_id"], limit=100, offset=0)
    except Exception as exc:  # noqa: BLE001
        logger.warning("team checkers unavailable: %s", type(exc).__name__)
        checkers = {"checkers": []}
    return {
        "success": True, "team": record, "your_roles": your_roles(row["role"]),
        "your_capabilities": record["your_capabilities"], "checkers": checkers.get("checkers") or [],
    }


async def invite_team_member_tool(
    rt: Any, npub: str, team_ref: str, member_npub: str, role: str, *,
    service_name: str, expires_in: str = "", custodian_npub: str = "",
    receive_tool: str = "accept_team_invite",
) -> dict[str, Any]:
    inviter, err = await _prove(rt, npub)
    if err is not None:
        return err
    bad = rt.npub_validation_error(member_npub, param="member_npub")
    if bad is not None:
        return bad
    invitee = rt.resolve_npub(member_npub)
    policy = team_policy(rt)
    role_clean = str(role or "").strip()
    if not policy.allows(role_clean):
        return _refuse(f"role must be one of {', '.join(policy.roles)}.")
    if role_clean == policy.owner_role:
        return _refuse("The owner role is held by the team owner; invite another role.")
    try:
        ttl = membership_ttl_seconds(expires_in)
    except ValueError as exc:
        return _refuse(str(exc))
    custodian = ""
    if custodian_npub:
        bad_c = rt.npub_validation_error(custodian_npub, param="custodian_npub")
        if bad_c is not None:
            return bad_c
        custodian = rt.resolve_npub(custodian_npub)
        if custodian == invitee:
            return _refuse("custodian_npub must be a different npub from member_npub.")
    team, err = await _load_team(rt, team_ref)
    if err is not None:
        return err
    assert team is not None
    if invitee == team["owner_npub"]:
        return _refuse("The owner is already a member.")
    gate = await _manage_gate(rt, inviter, team, invite_roles_of(raw_policy(rt)))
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
            team["group_id"], invitee, role=role_clean, invited_by=inviter,
            expires_at=now_int() + INVITE_TTL_SECONDS,
            custodian_npub=custodian, membership_ttl=ttl,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    if not stored:
        return _refuse("That npub is already a member of this team.")
    recipient = custodian or invitee
    where = service_name or "this service"
    greeting = (
        f"{_short(inviter)} invites {_short(invitee)} to join {team['name'] or team['group_id']} "
        f"at {where} as {role_clean}.\n"
        "Approve only if you know them."
    )
    sent = await send_approval_request(
        courier, recipient,
        service=GROUP_INVITE_SERVICE,
        channel=_invite_channel(team["group_id"], invitee),
        holder=recipient,
        greeting=greeting,
        reason=f"Team invite: {team['group_id']} as {role_clean}",
        verify_at=None,
        label="Team invite",
        receive_tool=receive_tool,
    )
    return sent


async def accept_team_invite_tool(
    rt: Any, npub: str, team_ref: str, nonce: str, *, request_tool: str = "invite_team_member",
    leave_tool: str = "leave_team",
) -> dict[str, Any]:
    from tollbooth.constants import ErrorCode as _EC
    if not nonce:
        return {
            "success": False,
            "error_code": _EC.NONCE_MISSING,
            "error": f"nonce is required — pass the nonce {request_tool} returned.",
        }
    caller, err = await _prove(rt, npub)
    if err is not None:
        return err
    team, err = await _load_team(rt, team_ref)
    if err is not None:
        return err
    assert team is not None
    try:
        store = await rt.group_store()
        pending = await store.get_member(team["group_id"], caller)
        if pending is None or pending["status"] != "invited":
            pending = None
            invites = await store.list_invites_for(caller, limit=100, offset=0)
            for row in invites["invites"]:
                if row["group_id"] == team["group_id"] and row.get("custodian_npub") == caller:
                    pending = await store.get_member(team["group_id"], row["member_npub"])
                    break
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    if pending is None or pending["status"] != "invited":
        return _refuse("There is no open invite for you to that team.")
    invitee = pending["member_npub"]
    custodian = pending.get("custodian_npub") or ""
    if custodian:
        if caller != custodian:
            return _refuse("This invite is accepted by the named custodian.")
    elif caller != invitee:
        return _refuse("There is no open invite for you to that team.")
    if pending["expires_at"] <= now_int():
        await store.drop_invite(team["group_id"], invitee)
        return _refuse("That invite has expired. Ask to be invited again.")
    courier = await rt.courier()
    if courier is None:
        return {
            "success": False,
            "error_code": _EC.SECURE_COURIER_UNAVAILABLE,
            "error": "Secure Courier not configured.",
        }
    reply = await collect_signed_approval(
        rt, courier._exchange, caller,
        f"{GROUP_INVITE_SERVICE}#{_invite_channel(team['group_id'], invitee)}",
        nonce, holder=caller, request_tool=request_tool,
    )
    if not isinstance(reply, ApprovalReply):
        return reply

    from tollbooth.identity_credential import (
        DEFAULT_GROUP_MEMBERSHIP_TTL_SECONDS,
        sign_group_membership,
    )
    ttl = int(pending.get("membership_ttl") or 0) or DEFAULT_GROUP_MEMBERSHIP_TTL_SECONDS
    origin = "custodian" if custodian else "invite"
    try:
        grant_json = sign_group_membership(
            invitee, team["owner_npub"], rt._get_nsec(),
            group_id=team["group_id"], role=pending["role"], origin=origin,
            challenge_hash=hashlib.sha256(nonce.encode()).hexdigest(),
            approver_sig=reply.patron_sig,
            approver_event_id=reply.patron_event_id,
            ttl_seconds=ttl,
            custodian_npub=custodian,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("team-membership issuance failed: %s", exc)
        return {"success": False, "error": f"Failed to issue the membership: {exc}"}

    expires_at = now_int() + ttl
    envelope = json.dumps({"grant": json.loads(grant_json)}, separators=(",", ":"))
    if not await store.activate(team["group_id"], invitee, envelope=envelope, expires_at=expires_at):
        return _refuse("That invite is no longer open.")
    until = datetime.fromtimestamp(expires_at, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    try:
        courier._exchange.send_dm(
            invitee if not custodian else custodian,
            f"{_short(invitee)} joined {team['name'] or team['group_id']} as {pending['role']}.\n"
            f"Leave any time with {leave_tool}.",
        )
    except Exception:
        logger.debug("team-invite confirmation DM failed", exc_info=True)
    return {
        "success": True,
        "team_id": team["group_id"],
        "team_ref": format_team_ref(team["group_id"], _home(rt)),
        "group_id": team["group_id"],
        "member_npub": invitee,
        "role": pending["role"],
        "your_roles": your_roles(pending["role"]),
        "expires_at": until,
        "popped_dms": reply.popped,
    }


async def decline_team_invite_tool(rt: Any, npub: str, team_ref: str) -> dict[str, Any]:
    caller, err = await _prove(rt, npub)
    if err is not None:
        return err
    team, err = await _load_team(rt, team_ref)
    if err is not None:
        return err
    assert team is not None
    try:
        store = await rt.group_store()
        pending = await store.get_member(team["group_id"], caller)
        invitee = caller
        if pending is None or pending["status"] != "invited":
            invites = await store.list_invites_for(caller, limit=100, offset=0)
            pending = None
            for row in invites["invites"]:
                if row["group_id"] == team["group_id"] and row.get("custodian_npub") == caller:
                    invitee = row["member_npub"]
                    pending = row
                    break
        dropped = await store.drop_invite(team["group_id"], invitee) if pending else False
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    courier = await rt.courier()
    if courier is not None:
        try:
            holder = (pending or {}).get("custodian_npub") or invitee
            await courier._exchange.close_channel(
                holder, f"{GROUP_INVITE_SERVICE}#{_invite_channel(team['group_id'], invitee)}",
            )
        except Exception:
            logger.debug("invite channel not closed on decline", exc_info=True)
    return {
        "success": True,
        "declined": dropped,
        "team_id": team["group_id"],
        "team_ref": format_team_ref(team["group_id"], _home(rt)),
        "group_id": team["group_id"],
        "message": "Invite declined." if dropped else "There was no open invite for you to that team.",
    }


async def leave_team_tool(rt: Any, npub: str, team_ref: str) -> dict[str, Any]:
    member, err = await _prove(rt, npub)
    if err is not None:
        return err
    team, err = await _load_team(rt, team_ref)
    if err is not None:
        return err
    assert team is not None
    if member == team["owner_npub"]:
        return _refuse("The owner cannot leave. Transfer or dissolve the team instead.")
    try:
        removed = await (await rt.group_store()).remove_member(team["group_id"], member)
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    return {
        "success": True,
        "left": removed,
        "team_id": team["group_id"],
        "team_ref": format_team_ref(team["group_id"], _home(rt)),
        "group_id": team["group_id"],
        "message": "You left the team." if removed else "You were not a member of that team.",
    }


def _needs_step_up() -> bool:
    from tollbooth.holder_auth import signed_npub
    return not bool(signed_npub())


async def _team_step_up(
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
            "error": "This connection cannot confirm a team change.",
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
            label="Team confirmation request", receive_tool=receive_tool,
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
                "This change from a holder session needs a fresh Secure Courier "
                f"confirmation. Reply to the DM, then call {receive_tool} again with this nonce."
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


async def remove_team_member_tool(
    rt: Any, npub: str, team_ref: str, member_npub: str, step_up_nonce: str = "",
    *, receive_tool: str = "remove_team_member",
) -> dict[str, Any]:
    actor, err = await _prove(rt, npub)
    if err is not None:
        return err
    bad = rt.npub_validation_error(member_npub, param="member_npub")
    if bad is not None:
        return bad
    target = rt.resolve_npub(member_npub)
    team, err = await _load_team(rt, team_ref)
    if err is not None:
        return err
    assert team is not None
    if target == team["owner_npub"]:
        return _refuse("The owner cannot be removed. Transfer or dissolve the team instead.")
    gate = await _manage_gate(rt, actor, team, remove_roles_of(raw_policy(rt)))
    if gate is not None:
        return gate
    if _needs_step_up():
        pending = await _team_step_up(
            rt, actor, action=f"remove {_short(target)} from {team['group_id']}",
            nonce=step_up_nonce, receive_tool=receive_tool,
        )
        if pending is not None:
            return pending
    try:
        removed = await (await rt.group_store()).remove_member(team["group_id"], target)
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    return {
        "success": True,
        "removed": removed,
        "team_id": team["group_id"],
        "team_ref": format_team_ref(team["group_id"], _home(rt)),
        "group_id": team["group_id"],
        "member_npub": target,
        "message": (
            f"{_short(target)} is no longer a member."
            if removed else f"{_short(target)} was not a member of that team."
        ),
    }


async def dissolve_team_tool(
    rt: Any, npub: str, team_ref: str, step_up_nonce: str = "",
    *, receive_tool: str = "dissolve_team",
) -> dict[str, Any]:
    owner, err = await _prove(rt, npub)
    if err is not None:
        return err
    team, err = await _load_team(rt, team_ref)
    if err is not None:
        return err
    assert team is not None
    if owner != team["owner_npub"]:
        return _refuse("Only the owner may dissolve the team.")
    if _needs_step_up():
        pending = await _team_step_up(
            rt, owner, action=f"dissolve team {team['group_id']}",
            nonce=step_up_nonce, receive_tool=receive_tool,
        )
        if pending is not None:
            return pending
    try:
        gone = await (await rt.group_store()).dissolve(team["group_id"])
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    return {
        "success": True,
        "dissolved": gone,
        "team_id": team["group_id"],
        "team_ref": format_team_ref(team["group_id"], _home(rt)),
        "group_id": team["group_id"],
    }


async def _team_in_scope(
    rt: Any, member: str, *, team_ref: str, group_id: str, kind: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Resolve the team to list, and apply the scope gate when one is named."""
    group_scope = str(group_id or "").strip()
    kind_clean = ""
    if kind:
        try:
            kind_clean = clip_kind(kind)
        except ValueError as exc:
            return None, _refuse(str(exc))
    if not group_scope:
        if not str(team_ref or "").strip():
            return None, _refuse("team_ref is required.")
        return await _load_team(rt, team_ref)
    scope, scope_err = await _scope_member(rt, member, group_scope)
    if scope_err is not None:
        return None, scope_err
    assert scope is not None
    if str(team_ref or "").strip():
        team, err = await _load_team(rt, team_ref)
        if err is not None:
            return None, err
        assert team is not None
        if team["group_id"] != scope["group_id"] and (team.get("parent_id") or "") != scope["group_id"]:
            return None, _refuse("That team is not in this group.")
        return team, None
    if not kind_clean:
        return None, _refuse("Pass team_ref, or kind with group_id.")
    try:
        page = await (await rt.group_store()).list_children(
            scope["group_id"], limit=2, offset=0, kind=kind_clean,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return None, _store_unavailable()
    matches = page["groups"]
    if not matches:
        return None, _refuse(f"No team of kind {kind_clean!r} in that group.")
    if len(matches) > 1 or int(page["total"]) > 1:
        return None, _refuse("More than one team of that kind is in this group. Pass team_ref.")
    return matches[0], None


async def list_team_members_tool(
    rt: Any, npub: str, team_ref: str = "", limit: int = DEFAULT_PAGE, offset: int = 0,
    status: str = "active", group_id: str = "", kind: str = "",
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
    team, err = await _team_in_scope(rt, member, team_ref=team_ref, group_id=group_id, kind=kind)
    if err is not None:
        return err
    assert team is not None
    if not str(group_id or "").strip():
        gate = await rt.require_group_role(member, team["group_id"])
        if gate is not None:
            parent_gate = await _manage_gate(rt, member, team, invite_roles_of(raw_policy(rt)))
            if parent_gate is not None:
                return gate
    if wanted == "invited":
        role_gate = await _manage_gate(rt, member, team, invite_roles_of(raw_policy(rt)))
        if role_gate is not None:
            return role_gate
    try:
        page = await (await rt.group_store()).list_members(
            team["group_id"], limit=size, offset=skip, status=wanted,
        )
        mine = await (await rt.group_store()).get_member(team["group_id"], member)
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    role = mine["role"] if mine and mine["status"] == "active" else None
    members = [{**m, "your_roles": your_roles(role)} for m in page["members"]]
    return {
        "success": True,
        "team_id": team["group_id"],
        "team_ref": format_team_ref(team["group_id"], _home(rt)),
        "group_id": team["group_id"],
        "members": members,
        "your_roles": your_roles(role),
        "total": page["total"],
        "limit": page["limit"],
        "offset": page["offset"],
        "status": wanted,
    }


async def _resign_member(
    rt: Any, team: dict[str, Any], member_npub: str, role: str, ttl: int, *,
    origin: str, custodian: str, challenge: str, approver_sig: str, approver_event_id: str,
) -> tuple[str, int]:
    from tollbooth.identity_credential import sign_group_membership
    grant_json = sign_group_membership(
        member_npub, team["owner_npub"], rt._get_nsec(),
        group_id=team["group_id"], role=role, origin=origin,
        challenge_hash=challenge, approver_sig=approver_sig,
        approver_event_id=approver_event_id, ttl_seconds=ttl,
        custodian_npub=custodian,
    )
    envelope = json.dumps({"grant": json.loads(grant_json)}, separators=(",", ":"))
    return envelope, now_int() + ttl


async def update_team_member_tool(
    rt: Any, npub: str, team_ref: str, member_npub: str, *,
    role: str = "", expires_in: str = "", step_up_nonce: str = "", consent_nonce: str = "",
) -> dict[str, Any]:
    actor, err = await _prove(rt, npub)
    if err is not None:
        return err
    bad = rt.npub_validation_error(member_npub, param="member_npub")
    if bad is not None:
        return bad
    target = rt.resolve_npub(member_npub)
    team, err = await _load_team(rt, team_ref)
    if err is not None:
        return err
    assert team is not None
    if target == team["owner_npub"]:
        return _refuse("The owner role is changed with transfer_team.")
    gate = await _manage_gate(rt, actor, team, invite_roles_of(raw_policy(rt)))
    if gate is not None:
        return gate
    policy = team_policy(rt)
    try:
        store = await rt.group_store()
        row = await store.get_member(team["group_id"], target)
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    if row is None or row["status"] != "active" or not await rt.membership_valid(team, row):
        return _refuse("That npub is not an active member of this team.")
    new_role = str(role or "").strip() or row["role"]
    if not policy.allows(new_role):
        return _refuse(f"role must be one of {', '.join(policy.roles)}.")
    if new_role == policy.owner_role:
        return _refuse("The owner role is held by the team owner; use transfer_team.")
    try:
        ttl = membership_ttl_seconds(expires_in) if expires_in else max(1, int(row["expires_at"]) - now_int())
    except ValueError as exc:
        return _refuse(str(exc))
    needs_consent = bool(role) and gains_privileged(row["role"], new_role, policy)
    consent_holder = row.get("custodian_npub") or target
    if needs_consent:
        courier = await rt.courier()
        if courier is None:
            from tollbooth.constants import ErrorCode
            return {
                "success": False,
                "error_code": ErrorCode.SECURE_COURIER_UNAVAILABLE,
                "error": "Secure Courier not configured.",
            }
        if not consent_nonce:
            sent = await send_approval_request(
                courier, consent_holder,
                service=TEAM_ROLE_SERVICE,
                channel=_role_channel(team["group_id"], target),
                holder=consent_holder,
                greeting=(
                    f"{_short(actor)} asks to change {_short(target)} to {new_role} "
                    f"in {team['name'] or team['group_id']}. Approve only if you agree."
                ),
                reason=f"Role change: {team['group_id']} to {new_role}",
                verify_at=None,
                label="Team role change",
                receive_tool="update_team_member",
            )
            if not sent.get("success"):
                return sent
            return {
                "success": False,
                "status": "consent_required",
                "nonce": sent.get("nonce", ""),
                "courier_url": sent.get("courier_url", ""),
                "message": (
                    "This role gains manage or fund, so the member must approve. "
                    "Wait for the reply, then call update_team_member again with consent_nonce."
                ),
            }
        reply = await collect_signed_approval(
            rt, courier._exchange, consent_holder,
            f"{TEAM_ROLE_SERVICE}#{_role_channel(team['group_id'], target)}",
            consent_nonce, holder=consent_holder, request_tool="update_team_member",
        )
        if not isinstance(reply, ApprovalReply):
            return reply
        challenge = hashlib.sha256(consent_nonce.encode()).hexdigest()
        approver_sig, approver_event_id = reply.patron_sig, reply.patron_event_id
    else:
        challenge = hashlib.sha256(f"role:{team['group_id']}:{target}:{new_role}".encode()).hexdigest()
        approver_sig, approver_event_id = challenge, f"role-change:{team['group_id']}"
    if _needs_step_up():
        pending = await _team_step_up(
            rt, actor, action=f"change {_short(target)} in {team['group_id']}",
            nonce=step_up_nonce, receive_tool="update_team_member",
        )
        if pending is not None:
            return pending
    origin = "custodian" if row.get("custodian_npub") else "invite"
    try:
        envelope, expires_at = await _resign_member(
            rt, team, target, new_role, ttl,
            origin=origin, custodian=row.get("custodian_npub") or "",
            challenge=challenge, approver_sig=approver_sig, approver_event_id=approver_event_id,
        )
        updated = await store.update_member(
            team["group_id"], target, role=new_role, envelope=envelope, expires_at=expires_at,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("team member update failed: %s", exc)
        return _store_unavailable()
    if not updated:
        return _refuse("That membership could not be updated.")
    courier = await rt.courier()
    if courier is not None:
        try:
            courier._exchange.send_dm(
                consent_holder,
                f"{_short(target)} is now {new_role} in {team['name'] or team['group_id']}.",
            )
        except Exception:
            logger.debug("role-change notify DM failed", exc_info=True)
    until = datetime.fromtimestamp(expires_at, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    return {
        "success": True,
        "team_ref": format_team_ref(team["group_id"], _home(rt)),
        "member_npub": target,
        "role": new_role,
        "expires_at": until,
    }


async def transfer_team_tool(
    rt: Any, npub: str, team_ref: str, member_npub: str, *,
    role: str = "", step_up_nonce: str = "",
) -> dict[str, Any]:
    owner, err = await _prove(rt, npub)
    if err is not None:
        return err
    bad = rt.npub_validation_error(member_npub, param="member_npub")
    if bad is not None:
        return bad
    successor = rt.resolve_npub(member_npub)
    team, err = await _load_team(rt, team_ref)
    if err is not None:
        return err
    assert team is not None
    if owner != team["owner_npub"]:
        return _refuse("Only the owner may transfer the team.")
    if successor == owner:
        return _refuse("The owner already holds this team.")
    policy = team_policy(rt)
    outgoing = str(role or "").strip()
    if not outgoing:
        others = [r for r in policy.roles if r != policy.owner_role]
        outgoing = others[0] if others else ""
    if not outgoing or not policy.allows(outgoing) or outgoing == policy.owner_role:
        return _refuse("role must name the role the outgoing owner will hold.")
    try:
        store = await rt.group_store()
        row = await store.get_member(team["group_id"], successor)
        owner_row = await store.get_member(team["group_id"], owner)
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    if row is None or row["status"] != "active" or not await rt.membership_valid(team, row):
        return _refuse("The successor must already be an active member.")
    if owner_row is None or not await rt.membership_valid(team, owner_row):
        return _refuse("Only the owner may transfer the team.")
    if _needs_step_up():
        pending = await _team_step_up(
            rt, owner, action=f"transfer team {team['group_id']} to {_short(successor)}",
            nonce=step_up_nonce, receive_tool="transfer_team",
        )
        if pending is not None:
            return pending
    from tollbooth.identity_credential import DEFAULT_GROUP_MEMBERSHIP_TTL_SECONDS
    try:
        new_team = {**team, "owner_npub": successor}
        succ_env, succ_exp = await _resign_member(
            rt, new_team, successor, policy.owner_role, DEFAULT_GROUP_MEMBERSHIP_TTL_SECONDS,
            origin="owner", custodian="",
            challenge=hashlib.sha256(f"transfer:{team['group_id']}:{successor}".encode()).hexdigest(),
            approver_sig=hashlib.sha256(f"transfer:{team['group_id']}:{successor}".encode()).hexdigest(),
            approver_event_id=f"transfer:{team['group_id']}",
        )
        old_ttl = max(1, int(owner_row["expires_at"]) - now_int())
        old_env, old_exp = await _resign_member(
            rt, new_team, owner, outgoing, old_ttl,
            origin="invite", custodian="",
            challenge=hashlib.sha256(f"transfer-out:{team['group_id']}:{owner}".encode()).hexdigest(),
            approver_sig=hashlib.sha256(f"transfer-out:{team['group_id']}:{owner}".encode()).hexdigest(),
            approver_event_id=f"transfer-out:{team['group_id']}",
        )
        if not await store.set_owner(team["group_id"], successor):
            return _refuse("The team owner could not be updated.")
        await store.update_member(
            team["group_id"], successor, role=policy.owner_role, envelope=succ_env, expires_at=succ_exp,
        )
        await store.update_member(
            team["group_id"], owner, role=outgoing, envelope=old_env, expires_at=old_exp,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("team transfer failed: %s", exc)
        return _store_unavailable()
    return {
        "success": True,
        "team_ref": format_team_ref(team["group_id"], _home(rt)),
        "owner_npub": successor,
        "previous_owner_npub": owner,
        "previous_owner_role": outgoing,
    }


async def add_team_checker_tool(
    rt: Any, npub: str, team_ref: str, operator_npub: str,
) -> dict[str, Any]:
    actor, err = await _prove(rt, npub)
    if err is not None:
        return err
    bad = rt.npub_validation_error(operator_npub, param="operator_npub")
    if bad is not None:
        return bad
    checker = rt.resolve_npub(operator_npub)
    team, err = await _load_team(rt, team_ref)
    if err is not None:
        return err
    assert team is not None
    gate = await _manage_gate(rt, actor, team, invite_roles_of(raw_policy(rt)))
    if gate is not None:
        return gate
    try:
        await (await rt.group_store()).add_checker(team["group_id"], checker)
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    return {
        "success": True,
        "team_ref": format_team_ref(team["group_id"], _home(rt)),
        "operator_npub": checker,
    }


async def remove_team_checker_tool(
    rt: Any, npub: str, team_ref: str, operator_npub: str,
) -> dict[str, Any]:
    actor, err = await _prove(rt, npub)
    if err is not None:
        return err
    bad = rt.npub_validation_error(operator_npub, param="operator_npub")
    if bad is not None:
        return bad
    checker = rt.resolve_npub(operator_npub)
    team, err = await _load_team(rt, team_ref)
    if err is not None:
        return err
    assert team is not None
    gate = await _manage_gate(rt, actor, team, invite_roles_of(raw_policy(rt)))
    if gate is not None:
        return gate
    try:
        removed = await (await rt.group_store()).remove_checker(team["group_id"], checker)
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    return {
        "success": True,
        "removed": removed,
        "team_ref": format_team_ref(team["group_id"], _home(rt)),
        "operator_npub": checker,
    }


async def list_team_checkers_tool(
    rt: Any, npub: str, team_ref: str, limit: int = DEFAULT_PAGE, offset: int = 0,
) -> dict[str, Any]:
    member, err = await _prove(rt, npub)
    if err is not None:
        return err
    try:
        size, skip = page_bounds(limit, offset)
    except ValueError as exc:
        return _refuse(str(exc))
    team, err = await _load_team(rt, team_ref)
    if err is not None:
        return err
    assert team is not None
    gate = await rt.require_group_role(member, team["group_id"])
    if gate is not None:
        return gate
    try:
        page = await (await rt.group_store()).list_checkers(team["group_id"], limit=size, offset=skip)
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    return {
        "success": True,
        "team_ref": format_team_ref(team["group_id"], _home(rt)),
        "checkers": page["checkers"],
        "total": page["total"],
        "limit": page["limit"],
        "offset": page["offset"],
    }


async def check_team_member_tool(
    rt: Any, team_ref: str, member_npub: str, nonce: str,
) -> dict[str, Any]:
    """Operator-to-Operator membership check. Free. Caller is the NIP-98 signer."""
    from tollbooth.holder_auth import signed_npub
    from tollbooth.team_attestation import sign_team_attestation

    caller = signed_npub() or ""
    if not caller:
        return _refuse("check_team_member needs a NIP-98 signature from the calling Operator.")
    if not nonce:
        return _refuse("nonce is required.")
    bad = rt.npub_validation_error(member_npub, param="member_npub")
    if bad is not None:
        return bad
    member = rt.resolve_npub(member_npub)
    team, err = await _load_team(rt, team_ref)
    if err is not None:
        return err
    assert team is not None
    try:
        store = await rt.group_store()
        allowed = await store.has_checker(team["group_id"], caller)
        row = await store.get_member(team["group_id"], member)
    except Exception as exc:  # noqa: BLE001
        logger.warning("team store unavailable: %s", type(exc).__name__)
        return _store_unavailable()
    if not allowed:
        return _refuse("This Operator is not a checker for that team.")
    if row is None or row["status"] != "active" or not await rt.membership_valid(team, row):
        return _refuse("That npub is not a member of that team.")
    policy = team_policy(rt)
    caps = policy.caps_for(row["role"])
    ref = format_team_ref(team["group_id"], _home(rt))
    try:
        attestation = sign_team_attestation(
            rt._get_nsec(),
            team_ref=ref, member_npub=member, role=row["role"], caps=caps,
            aud=caller, nonce=nonce,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("team attestation issuance failed: %s", exc)
        return {"success": False, "error": f"Failed to issue the attestation: {exc}"}
    return {
        "success": True,
        "team_ref": ref,
        "member_npub": member,
        "role": row["role"],
        "caps": list(caps),
        "aud": caller,
        "nonce": nonce,
        "attestation": json.loads(attestation),
    }


async def teams_blocking_forget(rt: Any, npub: str) -> list[str]:
    """Owned teams that still have another member, so forget must wait on transfer."""
    store = await rt.group_store()
    blocked: list[str] = []
    for team in await store.list_owned(npub):
        if await store.count_active(team["group_id"]) > 1:
            blocked.append(format_team_ref(team["group_id"], _home(rt)))
    return blocked


def register(
    mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any], *, service_name: str,
) -> None:
    """Register the team membership tools."""

    @tool
    async def create_team(
        npub: str = "", name: str = "", kind: str = "", parent_team_ref: str = "",
    ) -> dict[str, Any]:
        """Create a team you own. Free.

        You become its first member, in the operator's owner role. ``kind`` is
        an optional label the operator supplies.

        Args:
            npub: Required. Your npub. This connection must prove it.
            name: Required. What to call the team.
            kind: Optional. A short label for the sort of team.
            parent_team_ref: Optional. A team at this home; manage on the parent is required.
        """
        return await create_team_tool(rt, npub, name, kind, parent_team_ref)

    @tool
    async def list_teams(
        npub: str = "", kind: str = "", limit: int = DEFAULT_PAGE, offset: int = 0,
        owner_npub: str = "", group_id: str = "",
    ) -> dict[str, Any]:
        """List one page of teams you belong to. Free.

        With no scope, this is the teams the caller belongs to. ``group_id``
        lists the child teams of that team, with each team's kind and label,
        when the caller is a member or the owner of the scope. ``owner_npub``
        lists teams that owner owns: all of them for the owner, and only the
        ones the caller belongs to for anyone else.

        Args:
            npub: Required. Your npub.
            kind: Optional. Only teams of this kind.
            limit: Page size, 1 to 100. Default 20.
            offset: How many teams to skip. Default 0.
            owner_npub: Optional. The team owner whose teams to list.
            group_id: Optional. The team whose child teams to list.
        """
        return await list_teams_tool(
            rt, npub, kind=kind, limit=limit, offset=offset,
            owner_npub=owner_npub, group_id=group_id,
        )

    @tool
    async def list_my_team_invites(
        npub: str = "", limit: int = DEFAULT_PAGE, offset: int = 0,
    ) -> dict[str, Any]:
        """List one page of team invites waiting for you. Free.

        Args:
            npub: Required. Your npub.
            limit: Page size, 1 to 100. Default 20.
            offset: How many invites to skip. Default 0.
        """
        return await list_my_team_invites_tool(rt, npub, limit=limit, offset=offset)

    @tool
    async def get_team(npub: str = "", team_ref: str = "") -> dict[str, Any]:
        """One team you belong to, with your roles and capabilities. Free.

        Args:
            npub: Required. Your npub.
            team_ref: Required. ``team_id@home_operator_npub``, or a bare team id at this home.
        """
        return await get_team_tool(rt, npub, team_ref)

    @tool
    async def invite_team_member(
        npub: str = "", team_ref: str = "", member_npub: str = "", role: str = "",
        expires_in: str = "", custodian_npub: str = "",
    ) -> dict[str, Any]:
        """Invite an npub to a team in a named role. Free.

        The caller must hold manage. The invitee (or their custodian) gets an
        approval DM and joins only after they accept. ``expires_in`` uses grant
        durations (2h, 90d). Empty means until removed.

        Args:
            npub: Required. The inviter's npub.
            team_ref: Required. The team.
            member_npub: Required. The npub to invite.
            role: Required. One of the operator's role names, not the owner role.
            expires_in: Optional. How long the membership lasts after accept.
            custodian_npub: Optional. The npub that accepts for the member.
        """
        return await invite_team_member_tool(
            rt, npub, team_ref, member_npub, role, service_name=service_name,
            expires_in=expires_in, custodian_npub=custodian_npub,
        )

    @tool
    async def accept_team_invite(
        npub: str = "", team_ref: str = "", nonce: str = "",
    ) -> dict[str, Any]:
        """Collect the signed approval and join the team. Free.

        Args:
            npub: Required. The invited npub, or the custodian named on the invite.
            team_ref: Required. The team.
            nonce: Required. The phrase ``invite_team_member`` returned.
        """
        return await accept_team_invite_tool(rt, npub, team_ref, nonce)

    @tool
    async def decline_team_invite(npub: str = "", team_ref: str = "") -> dict[str, Any]:
        """Decline an open invite to a team. Free.

        Args:
            npub: Required. The invited npub, or the custodian.
            team_ref: Required. The team.
        """
        return await decline_team_invite_tool(rt, npub, team_ref)

    @tool
    async def leave_team(npub: str = "", team_ref: str = "") -> dict[str, Any]:
        """Leave a team you belong to. Free.

        Args:
            npub: Required. Your npub.
            team_ref: Required. The team.
        """
        return await leave_team_tool(rt, npub, team_ref)

    @tool
    async def remove_team_member(
        npub: str = "", team_ref: str = "", member_npub: str = "", step_up_nonce: str = "",
    ) -> dict[str, Any]:
        """Remove another member from a team. Free.

        Args:
            npub: Required. The caller's npub.
            team_ref: Required. The team.
            member_npub: Required. The member to remove.
            step_up_nonce: The nonce from a prior step-up, once the caller replied.
        """
        return await remove_team_member_tool(
            rt, npub, team_ref, member_npub, step_up_nonce=step_up_nonce,
        )

    @tool
    async def list_team_members(
        npub: str = "", team_ref: str = "", limit: int = DEFAULT_PAGE, offset: int = 0,
        status: str = "active", group_id: str = "", kind: str = "",
    ) -> dict[str, Any]:
        """List one page of a team's members. Free.

        With no scope, the caller must belong to the team, or hold manage on
        its parent. ``group_id`` names a scope: a member or the owner of that
        team may list members of the scope itself or of one child team, named
        by ``team_ref`` or by a unique ``kind``.

        Args:
            npub: Required. Your npub.
            team_ref: The team. Required unless group_id and kind name one child team.
            limit: Page size, 1 to 100. Default 20.
            offset: How many members to skip. Default 0.
            status: ``active`` (default) or ``invited``.
            group_id: Optional. The team whose scope authorizes the listing.
            kind: Optional. With group_id, the child team's kind.
        """
        return await list_team_members_tool(
            rt, npub, team_ref, limit=limit, offset=offset, status=status,
            group_id=group_id, kind=kind,
        )

    @tool
    async def dissolve_team(
        npub: str = "", team_ref: str = "", step_up_nonce: str = "",
    ) -> dict[str, Any]:
        """Dissolve a team you own, and every membership in it. Free.

        Args:
            npub: Required. The owner's npub.
            team_ref: Required. The team.
            step_up_nonce: The nonce from a prior step-up, once the owner replied.
        """
        return await dissolve_team_tool(rt, npub, team_ref, step_up_nonce=step_up_nonce)

    @tool
    async def update_team_member(
        npub: str = "", team_ref: str = "", member_npub: str = "", role: str = "",
        expires_in: str = "", step_up_nonce: str = "", consent_nonce: str = "",
    ) -> dict[str, Any]:
        """Change a member's role or expiry. Free.

        Needs manage and a holder step-up. The member is notified by DM.
        Consent is required only when the new role gains manage or fund.

        Args:
            npub: Required. The manager's npub.
            team_ref: Required. The team.
            member_npub: Required. The member to change.
            role: Optional. The new role.
            expires_in: Optional. A new membership duration.
            step_up_nonce: The nonce from a prior step-up.
            consent_nonce: The nonce from the member's consent, when required.
        """
        return await update_team_member_tool(
            rt, npub, team_ref, member_npub, role=role, expires_in=expires_in,
            step_up_nonce=step_up_nonce, consent_nonce=consent_nonce,
        )

    @tool
    async def transfer_team(
        npub: str = "", team_ref: str = "", member_npub: str = "", role: str = "",
        step_up_nonce: str = "",
    ) -> dict[str, Any]:
        """Hand a team you own to another active member. Free.

        Args:
            npub: Required. The current owner's npub.
            team_ref: Required. The team.
            member_npub: Required. The successor, already a member.
            role: Optional. The role the outgoing owner will hold.
            step_up_nonce: The nonce from a prior step-up.
        """
        return await transfer_team_tool(
            rt, npub, team_ref, member_npub, role=role, step_up_nonce=step_up_nonce,
        )

    @tool
    async def add_team_checker(
        npub: str = "", team_ref: str = "", operator_npub: str = "",
    ) -> dict[str, Any]:
        """Allow an Operator to call check_team_member for this team. Free.

        Args:
            npub: Required. A member with manage.
            team_ref: Required. The team.
            operator_npub: Required. The Operator that may ask.
        """
        return await add_team_checker_tool(rt, npub, team_ref, operator_npub)

    @tool
    async def remove_team_checker(
        npub: str = "", team_ref: str = "", operator_npub: str = "",
    ) -> dict[str, Any]:
        """Remove an Operator from this team's checker list. Free.

        Args:
            npub: Required. A member with manage.
            team_ref: Required. The team.
            operator_npub: Required. The Operator to remove.
        """
        return await remove_team_checker_tool(rt, npub, team_ref, operator_npub)

    @tool
    async def list_team_checkers(
        npub: str = "", team_ref: str = "", limit: int = DEFAULT_PAGE, offset: int = 0,
    ) -> dict[str, Any]:
        """List one page of Operators that may check this team. Free.

        Args:
            npub: Required. A member of the team.
            team_ref: Required. The team.
            limit: Page size, 1 to 100. Default 20.
            offset: How many checkers to skip. Default 0.
        """
        return await list_team_checkers_tool(rt, npub, team_ref, limit=limit, offset=offset)

    @tool
    async def check_team_member(
        team_ref: str = "", member_npub: str = "", nonce: str = "",
    ) -> dict[str, Any]:
        """Ask whether an npub is a member, and return a signed attestation. Free.

        The calling Operator signs the request with NIP-98 and must be on the
        team's checker list. The attestation names that caller in ``aud`` and
        lasts 15 minutes.

        Args:
            team_ref: Required. The team.
            member_npub: Required. The npub to check.
            nonce: Required. A fresh nonce the attestation will echo.
        """
        return await check_team_member_tool(rt, team_ref, member_npub, nonce)
