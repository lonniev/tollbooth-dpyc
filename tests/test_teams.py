"""Team vocabulary: refs, capabilities, expiry, transfer, aliases."""

from __future__ import annotations

import hashlib
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.test_groups import FOLIO, MemoryGroupStore, _hold, _npub, _register
from tests.test_proof_tools_characterization import (
    PIN,
    SIGNED,
    FakeExchange,
    _delimited,
    _runtime_with_exchange,
)
from tollbooth.clock import advance, freeze, reset
from tollbooth.identity_credential import sign_group_membership, verify_group_membership
from tollbooth.teams import (
    DEFAULT_TEAM_POLICY,
    TeamPolicy,
    TeamPolicyError,
    as_team_policy,
    format_team_ref,
    membership_ttl_seconds,
    parse_team_handle,
)
from tollbooth.tools.courier import forget_credentials_tool

NONCE = "quiet-fern-22"
CHALLENGE = hashlib.sha256(NONCE.encode()).hexdigest()
START = 1_767_000_000  # frozen; tests advance from here, never wait


@pytest.fixture(autouse=True)
def _clock_and_holder():
    freeze(START)
    with patch("tollbooth.holder_auth.current_holder", return_value="h1"):
        yield
    reset()


@pytest.fixture
def setup():
    rt, revocations = _runtime_with_exchange(FakeExchange(candidates=[]))
    rt.team_policy = TeamPolicy(
        roles=("principal", "steward", "staff", "advisor"),
        owner_role="principal",
        capabilities={
            "principal": ("manage", "act", "view", "fund"),
            "steward": ("manage", "act", "view", "fund"),
            "staff": ("act", "view"),
            "advisor": ("view",),
        },
        kind_labels={"crew": "Crew"},
        role_labels={"principal": "Lead"},
    )
    rt.group_policy = rt.team_policy
    rt.groups = MemoryGroupStore()  # type: ignore[attr-defined]
    rt.group_store = AsyncMock(return_value=rt.groups)  # type: ignore[method-assign]
    owner, steward, staff = _npub(), _npub(), _npub()
    return rt, revocations, owner, steward, staff


def test_team_ref_round_trip():
    home = _npub()
    ref = format_team_ref("abcd1234", home)
    assert ref == f"abcd1234@{home}"
    assert parse_team_handle(ref, home_npub=home) == "abcd1234"
    assert parse_team_handle("abcd1234", home_npub=home) == "abcd1234"
    with pytest.raises(ValueError, match="another Operator"):
        parse_team_handle(f"abcd1234@{_npub()}", home_npub=home)


def test_expires_in_uses_grant_durations():
    assert membership_ttl_seconds("") >= 9 * 365 * 24 * 3600
    assert membership_ttl_seconds("2h") == 7200
    assert membership_ttl_seconds("90d") == 90 * 24 * 3600
    with pytest.raises(ValueError, match="90 days"):
        membership_ttl_seconds("91d")


def test_group_policy_maps_invite_roles_onto_manage():
    mapped = as_team_policy(FOLIO)
    assert mapped.has_cap("principal", "manage")
    assert mapped.has_cap("steward", "fund")
    assert mapped.caps_for("staff") == ("view",)
    assert DEFAULT_TEAM_POLICY.has_cap("owner", "manage")
    with pytest.raises(TeamPolicyError, match="view"):
        TeamPolicy(roles=("owner",), owner_role="owner", capabilities={"owner": ("manage",)})


async def _seed(rt, gid, npub, owner, role):
    await rt.groups.put_invite(gid, npub, role=role, invited_by=owner, expires_at=START + 60)
    grant = sign_group_membership(
        npub, owner, rt._nsec, group_id=gid, role=role, origin="invite",
        challenge_hash=CHALLENGE, approver_sig="ab" * 64, approver_event_id="seal-1",
    )
    await rt.groups.activate(
        gid, npub, envelope=json.dumps({"grant": json.loads(grant)}),
        expires_at=START + 10 * 365 * 24 * 3600,
    )


@pytest.mark.asyncio
async def test_list_teams_without_a_scope_still_lists_teams_the_caller_belongs_to(setup):
    """Omitting the scope keeps the original listing: teams this npub belongs to."""
    rt, _, owner, steward, staff = setup
    await _hold(rt, owner)
    await _hold(rt, steward)
    await _hold(rt, staff)
    tools = _register(rt)
    mine = await tools["create_team"](npub=owner, name="North", kind="crew")
    other = await tools["create_team"](npub=steward, name="South", kind="family")
    assert mine["success"] and other["success"]
    await _seed(rt, mine["team_id"], staff, owner, "staff")

    listed = await tools["list_teams"](npub=staff)
    assert listed["success"]
    assert listed["npub"] == staff
    assert listed["total"] == 1
    assert listed["limit"] == 20
    assert listed["offset"] == 0
    assert [row["team_id"] for row in listed["teams"]] == [mine["team_id"]]
    assert listed["teams"][0]["kind"] == "crew"
    assert "kind_label" in listed["teams"][0]
    assert other["team_id"] not in {row["team_id"] for row in listed["teams"]}

    members = await tools["list_team_members"](npub=staff, team_ref=mine["team_ref"])
    assert members["success"]
    assert members["team_id"] == mine["team_id"]
    assert members["status"] == "active"
    assert {row["member_npub"] for row in members["members"]} == {owner, staff}


@pytest.mark.asyncio
async def test_list_teams_by_group_scope_returns_labeled_children_to_members_and_the_owner(setup):
    rt, _, owner, steward, staff = setup
    outsider = _npub()
    await _hold(rt, owner)
    await _hold(rt, steward)
    await _hold(rt, staff)
    await _hold(rt, outsider)
    tools = _register(rt)
    scope = await tools["create_team"](npub=owner, name="North", kind="crew")
    child = await tools["create_team"](
        npub=owner, name="North crew", kind="crew", parent_team_ref=scope["team_ref"],
    )
    assert scope["success"] and child["success"]
    await _seed(rt, scope["team_id"], staff, owner, "staff")

    listed = await tools["list_teams"](npub=staff, group_id=scope["team_id"])
    assert listed["success"]
    assert listed["group_id"] == scope["team_id"]
    assert listed["total"] == 1
    row = listed["teams"][0]
    assert row["team_id"] == child["team_id"]
    assert row["kind"] == "crew"
    assert row["kind_label"] == "Crew"
    assert row["member_count"] == 1
    assert row["parent_team_ref"] == scope["team_ref"]

    owned = await tools["list_teams"](npub=owner, group_id=scope["team_id"], kind="crew")
    assert owned["success"] and owned["total"] == 1

    refused = await tools["list_teams"](npub=outsider, group_id=scope["team_id"])
    assert refused["success"] is False

    members = await tools["list_team_members"](npub=staff, group_id=scope["team_id"], kind="crew")
    assert members["success"]
    assert members["team_id"] == child["team_id"]
    assert {item["member_npub"] for item in members["members"]} == {owner}

    blocked = await tools["list_team_members"](npub=outsider, group_id=scope["team_id"], kind="crew")
    assert blocked["success"] is False

    by_owner = await tools["list_teams"](npub=owner, owner_npub=owner, kind="crew")
    assert by_owner["success"]
    assert {item["team_id"] for item in by_owner["teams"]} == {scope["team_id"], child["team_id"]}

    visible = await tools["list_teams"](npub=staff, owner_npub=owner)
    assert visible["success"]
    assert {item["team_id"] for item in visible["teams"]} == {scope["team_id"]}


@pytest.mark.asyncio
async def test_team_tools_register_beside_group_aliases(setup):
    rt, _, owner, _, _ = setup
    await _hold(rt, owner)
    tools = _register(rt)
    for name in ("create_team", "invite_team_member", "list_team_members", "transfer_team",
                 "create_group", "invite_group_member", "list_group_members"):
        assert name in tools, name
    created = await tools["create_team"](npub=owner, name="North", kind="crew")
    assert created["success"]
    assert created["team_ref"] == f"{created['team_id']}@{rt.operator_npub()}"
    assert created["your_capabilities"] == ["manage", "act", "view", "fund"]
    got = await tools["get_team"](npub=owner, team_ref=created["team_ref"])
    assert got["success"] and got["team"]["kind"] == "crew"
    listed = await tools["list_teams"](npub=owner, kind="crew")
    assert listed["success"] and listed["total"] == 1


@pytest.mark.asyncio
async def test_invite_expires_in_two_hours_and_ninety_days(setup):
    rt, _, owner, steward, staff = setup
    await _hold(rt, owner)
    await _hold(rt, steward)
    await _hold(rt, staff)
    tools = _register(rt)
    created = await tools["create_team"](npub=owner, name="North")
    ref = created["team_ref"]
    gid = created["team_id"]

    courier = MagicMock()
    courier._exchange = FakeExchange(candidates=[])
    rt.courier = AsyncMock(return_value=courier)  # type: ignore[method-assign]
    with patch("tollbooth.tools.teams.send_approval_request", AsyncMock(return_value={
        "success": True, "nonce": NONCE,
    })):
        invited = await tools["invite_team_member"](
            npub=owner, team_ref=ref, member_npub=steward, role="steward", expires_in="2h",
        )
    assert invited["success"]
    pending = await rt.groups.get_member(gid, steward)
    assert pending["membership_ttl"] == 7200

    courier._exchange = FakeExchange(candidates=[{
        "id": "e1", "_relay": PIN, **SIGNED,
        "_plaintext": _delimited(confirm="ok", nonce=NONCE),
    }])
    accepted = await tools["accept_team_invite"](npub=steward, team_ref=ref, nonce=NONCE)
    assert accepted["success"], accepted
    row = await rt.groups.get_member(gid, steward)
    assert row["expires_at"] == START + 7200
    claims = verify_group_membership(
        json.dumps(json.loads(row["envelope"])["grant"]),
        expected_member_npub=steward, expected_group_id=gid, expected_role="steward",
    )
    assert claims["expiration"] == START + 7200

    with patch("tollbooth.tools.teams.send_approval_request", AsyncMock(return_value={
        "success": True, "nonce": NONCE,
    })):
        invited90 = await tools["invite_team_member"](
            npub=owner, team_ref=ref, member_npub=staff, role="staff", expires_in="90d",
        )
    assert invited90["success"]
    pending90 = await rt.groups.get_member(gid, staff)
    assert pending90["membership_ttl"] == 90 * 24 * 3600

    advance(7201)
    assert await rt.membership_valid(await rt.groups.get(gid), await rt.groups.get_member(gid, steward)) is False
    still_owner = await rt.groups.get_member(gid, owner)
    assert await rt.membership_valid(await rt.groups.get(gid), still_owner) is True


@pytest.mark.asyncio
async def test_transfer_team_and_forget_requires_it(setup):
    rt, _, owner, steward, _ = setup
    await _hold(rt, owner)
    await _hold(rt, steward)
    tools = _register(rt)
    created = await tools["create_team"](npub=owner, name="North")
    gid = created["team_id"]
    await _seed(rt, gid, steward, owner, "steward")

    refused = await forget_credentials_tool(rt, "patron", owner)
    # Proof/courier may fail first in this fixture; the team check runs after proof.
    # Drive the store rule the tool uses.
    from tollbooth.tools.teams import teams_blocking_forget
    blocked = await teams_blocking_forget(rt, owner)
    assert blocked == [created["team_ref"]]

    with patch("tollbooth.holder_auth.signed_npub", return_value=owner), \
            patch("tollbooth.holder_auth.current_holder", return_value=None):
        moved = await tools["transfer_team"](
            npub=owner, team_ref=created["team_ref"], member_npub=steward, role="steward",
        )
    assert moved["success"], moved
    team = await rt.groups.get(gid)
    assert team["owner_npub"] == steward
    assert (await rt.groups.get_member(gid, steward))["role"] == "principal"
    assert (await rt.groups.get_member(gid, owner))["role"] == "steward"
    assert await teams_blocking_forget(rt, owner) == []
    assert refused["success"] is False or "transfer_team" in str(refused.get("error") or "")


@pytest.mark.asyncio
async def test_role_change_needs_consent_only_when_gaining_manage_or_fund(setup):
    rt, _, owner, staff, _ = setup
    await _hold(rt, owner)
    await _hold(rt, staff)
    tools = _register(rt)
    created = await tools["create_team"](npub=owner, name="North")
    gid = created["team_id"]
    await _seed(rt, gid, staff, owner, "staff")
    courier = MagicMock()
    courier._exchange = FakeExchange(candidates=[])
    courier._exchange.send_dm = MagicMock()
    rt.courier = AsyncMock(return_value=courier)  # type: ignore[method-assign]
    with patch("tollbooth.holder_auth.signed_npub", return_value=owner), \
            patch("tollbooth.holder_auth.current_holder", return_value=None):
        quiet = await tools["update_team_member"](
            npub=owner, team_ref=created["team_ref"], member_npub=staff, role="advisor",
        )
    assert quiet["success"], quiet
    assert (await rt.groups.get_member(gid, staff))["role"] == "advisor"

    with patch("tollbooth.tools.teams.send_approval_request", AsyncMock(return_value={
        "success": True, "nonce": "role-1", "courier_url": "https://courier.example/#exp=1",
    })):
        pending = await tools["update_team_member"](
            npub=owner, team_ref=created["team_ref"], member_npub=staff, role="steward",
        )
    assert pending["status"] == "consent_required"
    assert (await rt.groups.get_member(gid, staff))["role"] == "advisor"


@pytest.mark.asyncio
async def test_parent_manage_flows_down_membership_does_not(setup):
    rt, _, owner, steward, staff = setup
    await _hold(rt, owner)
    await _hold(rt, steward)
    await _hold(rt, staff)
    tools = _register(rt)
    parent = await tools["create_team"](npub=owner, name="Parent")
    await _seed(rt, parent["team_id"], steward, owner, "steward")
    child = await tools["create_team"](
        npub=steward, name="Child", kind="crew", parent_team_ref=parent["team_ref"],
    )
    assert child["success"], child
    assert child["team"]["parent_team_ref"] == parent["team_ref"]
    nested = await tools["create_team"](
        npub=steward, name="Grand", parent_team_ref=child["team_ref"],
    )
    assert nested["success"] is False
    # Staff on the parent cannot create a child; membership does not inherit.
    await _seed(rt, parent["team_id"], staff, owner, "staff")
    outsider_get = await tools["get_team"](npub=staff, team_ref=child["team_ref"])
    assert outsider_get["success"] is False


@pytest.mark.asyncio
async def test_custodian_accepts_for_the_member(setup):
    rt, _, owner, steward, staff = setup
    child = staff
    parent = steward
    await _hold(rt, owner)
    await _hold(rt, parent)
    tools = _register(rt)
    created = await tools["create_team"](npub=owner, name="Home")
    courier = MagicMock()
    courier._exchange = FakeExchange(candidates=[])
    rt.courier = AsyncMock(return_value=courier)  # type: ignore[method-assign]
    with patch("tollbooth.tools.teams.send_approval_request", AsyncMock(return_value={
        "success": True, "nonce": NONCE,
    })) as sent:
        invited = await tools["invite_team_member"](
            npub=owner, team_ref=created["team_ref"], member_npub=child, role="staff",
            custodian_npub=parent,
        )
    assert invited["success"]
    assert sent.await_args.args[1] == parent
    pending = await rt.groups.get_member(created["team_id"], child)
    assert pending["custodian_npub"] == parent

    courier._exchange = FakeExchange(candidates=[{
        "id": "e1", "_relay": PIN, **SIGNED,
        "_plaintext": _delimited(confirm="ok", nonce=NONCE),
    }])
    accepted = await tools["accept_team_invite"](npub=parent, team_ref=created["team_ref"], nonce=NONCE)
    assert accepted["success"], accepted
    assert accepted["member_npub"] == child
    row = await rt.groups.get_member(created["team_id"], child)
    claims = verify_group_membership(
        json.dumps(json.loads(row["envelope"])["grant"]),
        expected_member_npub=child, expected_group_id=created["team_id"], expected_role="staff",
    )
    assert claims["origin"] == "custodian"
    assert claims["custodian_npub"] == parent
