"""Role-scoped groups: membership, consent envelopes, guards, pagination.

Peer grants stay the sponsorship path. These tests also pin that a peer
grant does not pass ``require_group_role``.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pynostr.key import PrivateKey, PublicKey

from tests.test_holder_auth import _envelope
from tests.test_peer_grants import MemoryPeerGrantStore, _peer_envelope
from tests.test_proof_tools_characterization import (
    PIN,
    SIGNED,
    FakeExchange,
    _delimited,
    _runtime_with_exchange,
)
from tollbooth.groups import DEFAULT_GROUP_POLICY, GroupPolicy, GroupPolicyError, page_bounds
from tollbooth.identity_credential import (
    GROUP_MEMBERSHIP_TAG,
    IdentityCredentialError,
    sign_group_membership,
    sign_peer_grant,
    verify_group_membership,
    verify_peer_grant,
)
from tollbooth.runtime import register_standard_tools
from tollbooth.vaults.group_store import GroupStore

NONCE = "quiet-fern-22"
CHALLENGE = hashlib.sha256(NONCE.encode()).hexdigest()

FOLIO = GroupPolicy(
    roles=("principal", "steward", "staff", "advisor"),
    owner_role="principal",
    invite_roles=("principal", "steward"),
    remove_roles=("principal", "steward"),
)


def _npub() -> str:
    return PrivateKey().public_key.bech32()


class MemoryGroupStore:
    """GroupStore's contract, kept in memory."""

    def __init__(self) -> None:
        self.groups: dict[str, dict[str, Any]] = {}
        self.members: dict[tuple[str, str], dict[str, Any]] = {}
        self.checkers: dict[str, set[str]] = {}

    async def create(self, owner_npub, *, name, kind, envelope, expires_at, role, group_id="", parent_id=""):
        from tollbooth.clock import now_int
        group_id = group_id or "g" + str(len(self.groups))
        now = now_int()
        self.groups[group_id] = {
            "group_id": group_id, "team_id": group_id, "owner_npub": owner_npub, "kind": kind,
            "name": name, "created_at": now, "parent_id": parent_id or "",
        }
        self.members[(group_id, owner_npub)] = {
            "group_id": group_id, "member_npub": owner_npub, "role": role,
            "status": "active", "invited_by": owner_npub,
            "expires_at": int(expires_at), "envelope": envelope,
            "custodian_npub": "", "membership_ttl": 0,
        }
        return dict(self.groups[group_id])

    async def get(self, group_id):
        row = self.groups.get(group_id)
        return dict(row) if row else None

    async def list_children(self, parent_id, *, limit=20, offset=0, kind=""):
        size, skip = page_bounds(limit, offset)
        rows = [
            dict(g) for g in self.groups.values()
            if (g.get("parent_id") or "") == parent_id and (not kind or g.get("kind") == kind)
        ]
        rows.sort(key=lambda r: (r["created_at"], r["group_id"]))
        return {"groups": rows[skip: skip + size], "total": len(rows), "limit": size, "offset": skip}

    async def list_owned(self, owner_npub):
        rows = [dict(g) for g in self.groups.values() if g["owner_npub"] == owner_npub]
        rows.sort(key=lambda r: (r["created_at"], r["group_id"]))
        return rows

    async def list_for_member(self, member_npub, *, limit=20, offset=0, kind=""):
        from tollbooth.clock import now_int
        size, skip = page_bounds(limit, offset)
        now = now_int()
        rows = []
        for (gid, npub), m in self.members.items():
            if npub == member_npub and m["status"] == "active" and m["expires_at"] > now:
                g = self.groups[gid]
                if kind and g.get("kind") != kind:
                    continue
                rows.append({**g, "role": m["role"]})
        rows.sort(key=lambda r: (r["created_at"], r["group_id"]))
        page = rows[skip: skip + size]
        return {"groups": page, "total": len(rows), "limit": size, "offset": skip}

    async def list_invites_for(self, member_npub, *, limit=20, offset=0):
        from tollbooth.clock import now_int
        size, skip = page_bounds(limit, offset)
        now = now_int()
        rows = []
        for (gid, npub), m in self.members.items():
            if m["status"] != "invited" or m["expires_at"] <= now:
                continue
            if npub != member_npub and m.get("custodian_npub") != member_npub:
                continue
            if gid not in self.groups:
                continue
            rows.append({
                "group_id": gid, "team_id": gid, "member_npub": npub, "role": m["role"],
                "status": m["status"], "invited_by": m["invited_by"], "expires_at": m["expires_at"],
                "custodian_npub": m.get("custodian_npub") or "",
                "owner_npub": self.groups[gid]["owner_npub"],
            })
        rows.sort(key=lambda r: r["group_id"])
        return {"invites": rows[skip: skip + size], "total": len(rows), "limit": size, "offset": skip}

    async def put_invite(self, group_id, member_npub, *, role, invited_by, expires_at,
                         custodian_npub="", membership_ttl=0):
        from tollbooth.clock import now_int
        current = self.members.get((group_id, member_npub))
        if current and current["status"] == "active" and current["expires_at"] > now_int():
            return False
        self.members[(group_id, member_npub)] = {
            "group_id": group_id, "member_npub": member_npub, "role": role,
            "status": "invited", "invited_by": invited_by,
            "expires_at": int(expires_at), "envelope": "",
            "custodian_npub": custodian_npub or "", "membership_ttl": int(membership_ttl),
        }
        return True

    async def get_member(self, group_id, member_npub):
        row = self.members.get((group_id, member_npub))
        if not row:
            return None
        out = dict(row)
        from tollbooth.clock import now_int
        if out["status"] != "active" or out["expires_at"] <= now_int():
            out["envelope"] = "" if out["status"] != "active" else out.get("envelope", "")
            if out["status"] == "active" and out["expires_at"] <= now_int():
                out["envelope"] = ""
        out.setdefault("custodian_npub", "")
        out.setdefault("membership_ttl", 0)
        return out

    async def activate(self, group_id, member_npub, *, envelope, expires_at):
        row = self.members.get((group_id, member_npub))
        if not row or row["status"] != "invited":
            return False
        row["status"] = "active"
        row["envelope"] = envelope
        row["expires_at"] = int(expires_at)
        return True

    async def update_member(self, group_id, member_npub, *, role, envelope, expires_at):
        row = self.members.get((group_id, member_npub))
        if not row or row["status"] != "active":
            return False
        row["role"] = role
        row["envelope"] = envelope
        row["expires_at"] = int(expires_at)
        return True

    async def set_owner(self, group_id, owner_npub):
        row = self.groups.get(group_id)
        if not row:
            return False
        row["owner_npub"] = owner_npub
        return True

    async def count_active(self, group_id):
        from tollbooth.clock import now_int
        now = now_int()
        return sum(
            1 for (gid, _), m in self.members.items()
            if gid == group_id and m["status"] == "active" and m["expires_at"] > now
        )

    async def drop_invite(self, group_id, member_npub):
        row = self.members.get((group_id, member_npub))
        if not row or row["status"] != "invited":
            return False
        del self.members[(group_id, member_npub)]
        return True

    async def remove_member(self, group_id, member_npub):
        return self.members.pop((group_id, member_npub), None) is not None

    async def list_members(self, group_id, *, limit=20, offset=0, status="active"):
        from tollbooth.clock import now_int
        size, skip = page_bounds(limit, offset)
        now = now_int()
        rows = []
        for (gid, _), m in self.members.items():
            if gid != group_id or m["status"] != status:
                continue
            if status == "active" and m["expires_at"] <= now:
                continue
            rows.append({
                "member_npub": m["member_npub"], "role": m["role"], "status": m["status"],
                "invited_by": m["invited_by"], "expires_at": m["expires_at"],
                "custodian_npub": m.get("custodian_npub") or "",
            })
        rows.sort(key=lambda r: r["member_npub"])
        page = rows[skip: skip + size]
        return {"members": page, "total": len(rows), "limit": size, "offset": skip}

    async def add_checker(self, group_id, operator_npub):
        self.checkers.setdefault(group_id, set()).add(operator_npub)
        return True

    async def remove_checker(self, group_id, operator_npub):
        held = self.checkers.get(group_id) or set()
        if operator_npub not in held:
            return False
        held.discard(operator_npub)
        return True

    async def has_checker(self, group_id, operator_npub):
        return operator_npub in (self.checkers.get(group_id) or set())

    async def list_checkers(self, group_id, *, limit=20, offset=0):
        size, skip = page_bounds(limit, offset)
        rows = sorted(self.checkers.get(group_id) or [])
        return {"checkers": rows[skip: skip + size], "total": len(rows), "limit": size, "offset": skip}

    async def dissolve(self, group_id):
        existed = self.groups.pop(group_id, None) is not None
        self.members = {k: v for k, v in self.members.items() if k[0] != group_id}
        self.checkers.pop(group_id, None)
        return existed

    async def drop_npub(self, npub):
        for gid, g in list(self.groups.items()):
            if g["owner_npub"] == npub:
                if await self.count_active(gid) <= 1:
                    await self.dissolve(gid)
                else:
                    await self.remove_member(gid, npub)
        self.members = {k: v for k, v in self.members.items() if k[1] != npub}


def test_memory_store_keeps_group_store_contract():
    public = {n for n in vars(GroupStore) if not n.startswith("_")}
    assert public <= set(vars(MemoryGroupStore))


def test_policy_refuses_unknown_invite_role():
    with pytest.raises(GroupPolicyError, match="invite_roles"):
        GroupPolicy(roles=("owner",), owner_role="owner", invite_roles=("admin",), remove_roles=("owner",))


def test_page_bounds_rejects_fetch_all_shapes():
    with pytest.raises(ValueError, match="limit"):
        page_bounds(0, 0)
    with pytest.raises(ValueError, match="limit"):
        page_bounds(101, 0)
    with pytest.raises(ValueError, match="offset"):
        page_bounds(20, -1)
    assert page_bounds(20, 0) == (20, 0)


class TestMembershipSignature:
    def setup_method(self):
        self.op = PrivateKey()
        self.owner, self.member = _npub(), _npub()

    def _grant(self, **kw):
        return sign_group_membership(
            kw.pop("member", self.member), kw.pop("owner", self.owner), self.op.bech32(),
            group_id=kw.pop("group_id", "abcd1234"),
            role=kw.pop("role", "staff"),
            origin=kw.pop("origin", "invite"),
            challenge_hash=CHALLENGE,
            approver_sig="ab" * 64, approver_event_id="seal-1", **kw,
        )

    def test_verifies_for_its_member_and_group(self):
        claims = verify_group_membership(
            self._grant(), expected_member_npub=self.member, expected_group_id="abcd1234",
            expected_owner_npub=self.owner, expected_role="staff",
            expected_operator_hex=self.op.public_key.hex(),
        )
        assert claims["role"] == "staff" and claims["origin"] == "invite"
        assert claims["approver"] == PublicKey.from_npub(self.member).hex()

    def test_owner_membership_is_self_approved(self):
        grant = sign_group_membership(
            self.owner, self.owner, self.op.bech32(),
            group_id="abcd1234", role="principal", origin="owner",
            challenge_hash=CHALLENGE, approver_sig="ab" * 64, approver_event_id="owner-proof",
        )
        claims = verify_group_membership(
            grant, expected_member_npub=self.owner, expected_group_id="abcd1234",
        )
        assert claims["origin"] == "owner"

    def test_a_peer_grant_is_never_a_membership(self):
        peer = sign_peer_grant(
            self.owner, self.member, self.op.bech32(), origin="peer",
            challenge_hash=CHALLENGE, approver_sig="ab" * 64, approver_event_id="seal-1",
        )
        with pytest.raises(IdentityCredentialError, match="not_group_membership"):
            verify_group_membership(peer, expected_member_npub=self.owner, expected_group_id="abcd1234")
        with pytest.raises(IdentityCredentialError, match="not_peer_grant"):
            verify_peer_grant(self._grant(), expected_patron_npub=self.member, expected_peer_npub=self.owner)

    def test_refuses_wrong_group_role_and_expiry(self):
        with pytest.raises(IdentityCredentialError, match="wrong_group"):
            verify_group_membership(self._grant(), expected_member_npub=self.member, expected_group_id="other")
        with pytest.raises(IdentityCredentialError, match="wrong_role"):
            verify_group_membership(
                self._grant(), expected_member_npub=self.member, expected_group_id="abcd1234",
                expected_role="advisor",
            )
        with pytest.raises(IdentityCredentialError, match="expired"):
            verify_group_membership(
                self._grant(ttl_seconds=-1), expected_member_npub=self.member, expected_group_id="abcd1234",
            )

    def test_tag_is_distinct(self):
        event = json.loads(self._grant())
        assert ["t", GROUP_MEMBERSHIP_TAG] in event["tags"]


def _register(rt):
    tools: dict = {}

    def fake_slug_tool(_mcp, _slug, _identify):
        def deco(fn):
            tools[fn.__name__] = fn
            return fn
        return deco

    with patch("tollbooth.slug_tools.make_slug_tool", side_effect=fake_slug_tool):
        register_standard_tools(MagicMock(), "test", rt, service_name="test")
    return tools


@pytest.fixture(autouse=True)
def _a_holder_connection():
    with patch("tollbooth.holder_auth.current_holder", return_value="h1"):
        yield


@pytest.fixture
def setup():
    rt, revocations = _runtime_with_exchange(FakeExchange(candidates=[]))
    rt.group_policy = FOLIO
    rt.groups = MemoryGroupStore()  # type: ignore[attr-defined]
    rt.group_store = AsyncMock(return_value=rt.groups)  # type: ignore[method-assign]
    rt.peers = MemoryPeerGrantStore()  # type: ignore[attr-defined]
    rt.peer_grant_store = AsyncMock(return_value=rt.peers)  # type: ignore[method-assign]
    owner, steward, staff = _npub(), _npub(), _npub()
    return rt, revocations, owner, steward, staff


async def _hold(rt, npub):
    await rt.wallet.hold("h1", npub, _envelope(rt._nsec, npub), 2**40)


@pytest.mark.asyncio
async def test_group_tools_stay_off_without_a_policy():
    rt, _ = _runtime_with_exchange(FakeExchange(candidates=[]))
    tools = _register(rt)
    assert "create_group" not in tools
    assert "request_peer_grant" in tools


@pytest.mark.asyncio
async def test_owner_creates_invites_and_member_accepts(setup):
    rt, _, owner, steward, _ = setup
    await _hold(rt, owner)
    await _hold(rt, steward)
    tools = _register(rt)
    created = await tools["create_group"](npub=owner, name="Lower Meadow", kind="family_office")
    assert created["success"]
    gid = created["group"]["group_id"]
    assert created["your_roles"] == ["principal"]

    await rt.groups.put_invite(gid, steward, role="steward", invited_by=owner, expires_at=int(time.time()) + 60)
    ex = FakeExchange(candidates=[{
        "id": "e1", "_relay": PIN, **SIGNED,
        "_plaintext": _delimited(confirm="ok", nonce=NONCE),
    }])
    rt._courier.__dict__["_exchange"] = ex
    accepted = await tools["accept_group_invite"](npub=steward, group_id=gid, nonce=NONCE)
    assert accepted["success"], accepted
    assert accepted["role"] == "steward"
    assert accepted["your_roles"] == ["steward"]
    assert not {"grant", "envelope"} & set(accepted)
    row = await rt.groups.get_member(gid, steward)
    claims = verify_group_membership(
        json.dumps(json.loads(row["envelope"])["grant"]),
        expected_member_npub=steward, expected_group_id=gid, expected_role="steward",
    )
    assert claims["origin"] == "invite"

    listed = await tools["list_groups"](npub=steward, limit=20, offset=0)
    assert listed["success"] and listed["total"] == 1
    assert listed["groups"][0]["your_roles"] == ["steward"]

    members = await tools["list_group_members"](npub=steward, group_id=gid)
    assert members["success"] and members["total"] == 2
    assert members["your_roles"] == ["steward"]
    assert all(m["your_roles"] == ["steward"] for m in members["members"])


@pytest.mark.asyncio
async def test_invite_goes_through_send_approval(setup):
    rt, _, owner, steward, _ = setup
    await _hold(rt, owner)
    tools = _register(rt)
    created = await tools["create_group"](npub=owner, name="Office")
    gid = created["group"]["group_id"]
    courier = MagicMock()
    courier._exchange = FakeExchange(candidates=[])
    rt.courier = AsyncMock(return_value=courier)  # type: ignore[method-assign]
    with patch("tollbooth.tools.teams.send_approval_request", AsyncMock(return_value={
        "success": True, "nonce": NONCE,
    })) as sent:
        r = await tools["invite_group_member"](
            npub=owner, group_id=gid, member_npub=steward, role="steward",
        )
    assert r["success"] and r["nonce"] == NONCE
    kw = sent.await_args.kwargs
    assert kw["service"] == "group_invite"
    assert kw["holder"] == steward
    assert sent.await_args.args[1] == steward
    pending = await rt.groups.get_member(gid, steward)
    assert pending["status"] == "invited" and pending["role"] == "steward"


@pytest.mark.asyncio
async def test_advisor_cannot_invite_and_staff_cannot_remove(setup):
    rt, _, owner, _steward, staff = setup
    advisor = _npub()
    await _hold(rt, owner)
    await _hold(rt, advisor)
    await _hold(rt, staff)
    tools = _register(rt)
    gid = (await tools["create_group"](npub=owner, name="Office"))["group"]["group_id"]
    # Seed active memberships without the courier.
    for npub, role in ((advisor, "advisor"), (staff, "staff")):
        await rt.groups.put_invite(gid, npub, role=role, invited_by=owner, expires_at=int(time.time()) + 60)
        grant = sign_group_membership(
            npub, owner, rt._nsec, group_id=gid, role=role, origin="invite",
            challenge_hash=CHALLENGE, approver_sig="ab" * 64, approver_event_id="seal-1",
        )
        await rt.groups.activate(
            gid, npub, envelope=json.dumps({"grant": json.loads(grant)}), expires_at=2**40,
        )
    refused = await tools["invite_group_member"](
        npub=advisor, group_id=gid, member_npub=_npub(), role="staff",
    )
    assert refused["success"] is False
    refused_remove = await tools["remove_group_member"](npub=staff, group_id=gid, member_npub=advisor)
    assert refused_remove["success"] is False


@pytest.mark.asyncio
async def test_require_group_role_and_your_roles(setup):
    rt, _, owner, steward, _ = setup
    await _hold(rt, owner)
    await _hold(rt, steward)
    tools = _register(rt)
    gid = (await tools["create_group"](npub=owner, name="Office"))["group"]["group_id"]
    await rt.groups.put_invite(gid, steward, role="steward", invited_by=owner, expires_at=int(time.time()) + 60)
    grant = sign_group_membership(
        steward, owner, rt._nsec, group_id=gid, role="steward", origin="invite",
        challenge_hash=CHALLENGE, approver_sig="ab" * 64, approver_event_id="seal-1",
    )
    await rt.groups.activate(
        gid, steward, envelope=json.dumps({"grant": json.loads(grant)}), expires_at=2**40,
    )
    assert await rt.require_group_role(steward, gid, "steward", "principal") is None
    denied = await rt.require_group_role(steward, gid, "principal")
    assert denied is not None and "principal" in denied["error"]
    assert await rt.your_roles_in(steward, gid) == ["steward"]
    outsider = _npub()
    await _hold(rt, outsider)
    assert (await rt.require_group_role(outsider, gid)) is not None


@pytest.mark.asyncio
async def test_a_peer_grant_does_not_pass_the_group_gate(setup):
    rt, _, owner, steward, _ = setup
    await _hold(rt, owner)
    await _hold(rt, steward)
    tools = _register(rt)
    created = await tools["create_group"](npub=owner, name="Office")
    assert created["success"], created
    gid = created["group"]["group_id"]
    await rt.peers.put(owner, steward, _peer_envelope(rt._nsec, owner, steward), 2**40)
    assert await rt.require_caller_or_peer(owner) is None
    gate = await rt.require_group_role(steward, gid)
    assert gate is not None


@pytest.mark.asyncio
async def test_create_owned_group_keeps_a_chosen_id(setup):
    rt, _, owner, _, _ = setup
    from tollbooth.tools.groups import create_owned_group
    created = await create_owned_group(rt, owner, "Ashcombe", "family_office", group_id="off_ashcombe")
    assert created["group_id"] == "off_ashcombe"
    assert created["owner_npub"] == owner
    again = await create_owned_group(rt, owner, "Ashcombe", group_id="off_ashcombe")
    assert again["group_id"] == "off_ashcombe"
    member = await rt.groups.get_member("off_ashcombe", owner)
    assert member is not None and member["role"] == "principal" and member["status"] == "active"


@pytest.mark.asyncio
async def test_list_my_group_invites_pages(setup):
    rt, _, owner, steward, staff = setup
    await _hold(rt, owner)
    await _hold(rt, steward)
    tools = _register(rt)
    first = (await tools["create_group"](npub=owner, name="One"))["group"]["group_id"]
    second = (await tools["create_group"](npub=owner, name="Two"))["group"]["group_id"]
    await rt.groups.put_invite(first, steward, role="steward", invited_by=owner, expires_at=int(time.time()) + 60)
    await rt.groups.put_invite(second, steward, role="staff", invited_by=owner, expires_at=int(time.time()) + 60)
    page = await tools["list_my_group_invites"](npub=steward, limit=1, offset=0)
    assert page["success"] and page["total"] == 2 and len(page["invites"]) == 1
    rest = await tools["list_my_group_invites"](npub=steward, limit=1, offset=1)
    assert rest["success"] and len(rest["invites"]) == 1
    assert {page["invites"][0]["group_id"], rest["invites"][0]["group_id"]} == {first, second}
    empty = await tools["list_my_group_invites"](npub=staff, limit=20, offset=0)
    assert empty["success"] is False


@pytest.mark.asyncio
async def test_list_groups_paginates(setup):
    rt, _, owner, _, _ = setup
    await _hold(rt, owner)
    tools = _register(rt)
    for i in range(3):
        r = await tools["create_group"](npub=owner, name=f"Office {i}")
        assert r["success"]
    page = await tools["list_groups"](npub=owner, limit=2, offset=0)
    assert page["success"] and page["total"] == 3 and len(page["groups"]) == 2
    rest = await tools["list_groups"](npub=owner, limit=2, offset=2)
    assert len(rest["groups"]) == 1
    bad = await tools["list_groups"](npub=owner, limit=0, offset=0)
    assert bad["success"] is False


@pytest.mark.asyncio
async def test_leave_decline_and_owner_cannot_leave(setup):
    rt, _, owner, steward, _ = setup
    await _hold(rt, owner)
    await _hold(rt, steward)
    tools = _register(rt)
    gid = (await tools["create_group"](npub=owner, name="Office"))["group"]["group_id"]
    owner_leave = await tools["leave_group"](npub=owner, group_id=gid)
    assert owner_leave["success"] is False

    await rt.groups.put_invite(gid, steward, role="steward", invited_by=owner, expires_at=int(time.time()) + 60)
    declined = await tools["decline_group_invite"](npub=steward, group_id=gid)
    assert declined["success"] and declined["declined"]

    await rt.groups.put_invite(gid, steward, role="steward", invited_by=owner, expires_at=int(time.time()) + 60)
    grant = sign_group_membership(
        steward, owner, rt._nsec, group_id=gid, role="steward", origin="invite",
        challenge_hash=CHALLENGE, approver_sig="ab" * 64, approver_event_id="seal-1",
    )
    await rt.groups.activate(
        gid, steward, envelope=json.dumps({"grant": json.loads(grant)}), expires_at=2**40,
    )
    left = await tools["leave_group"](npub=steward, group_id=gid)
    assert left["success"] and left["left"]
    assert await rt.groups.get_member(gid, steward) is None


@pytest.mark.asyncio
async def test_holder_remove_needs_step_up_direct_nostr_does_not(setup):
    rt, _, owner, steward, _ = setup
    await _hold(rt, owner)
    tools = _register(rt)
    gid = (await tools["create_group"](npub=owner, name="Office"))["group"]["group_id"]
    await rt.groups.put_invite(gid, steward, role="staff", invited_by=owner, expires_at=int(time.time()) + 60)
    grant = sign_group_membership(
        steward, owner, rt._nsec, group_id=gid, role="staff", origin="invite",
        challenge_hash=CHALLENGE, approver_sig="ab" * 64, approver_event_id="seal-1",
    )
    await rt.groups.activate(
        gid, steward, envelope=json.dumps({"grant": json.loads(grant)}), expires_at=2**40,
    )
    courier = MagicMock()
    courier._exchange = FakeExchange(candidates=[])
    rt.courier = AsyncMock(return_value=courier)  # type: ignore[method-assign]
    with patch("tollbooth.tools.teams.send_approval_request", AsyncMock(return_value={
        "success": True, "nonce": "step-1", "courier_url": "https://courier.example/#exp=1",
        "answerable_until": int(time.time()) + 60,
    })):
        pending = await tools["remove_group_member"](npub=owner, group_id=gid, member_npub=steward)
    assert pending["status"] == "step_up_required"
    assert await rt.groups.get_member(gid, steward) is not None

    with patch("tollbooth.holder_auth.signed_npub", return_value=owner), \
            patch("tollbooth.holder_auth.current_holder", return_value=None):
        gone = await tools["remove_group_member"](npub=owner, group_id=gid, member_npub=steward)
    assert gone["success"] and gone["removed"]


@pytest.mark.asyncio
async def test_default_policy_owner_member():
    assert DEFAULT_GROUP_POLICY.owner_role == "owner"
    assert DEFAULT_GROUP_POLICY.may_invite("owner")
    assert not DEFAULT_GROUP_POLICY.may_invite("member")


class _GroupFakeVault:
    """Just enough vault for GroupStore SQL."""

    def __init__(self) -> None:
        self._cipher = object()
        self.groups: dict[str, dict[str, Any]] = {}
        self.members: dict[tuple[str, str], dict[str, Any]] = {}

    def _t(self, table: str) -> str:
        return table

    def _encrypt(self, value: str) -> str:
        return "enc:" + value

    def _decrypt(self, value: str) -> str:
        return value.removeprefix("enc:")

    async def _execute(self, query: str, params: list[Any] | None = None) -> dict[str, Any]:
        params = list(params or [])
        sql = " ".join(query.split())
        if sql.startswith("INSERT INTO groups"):
            gid, owner, kind, data, created, parent_id = params
            self.groups[gid] = {
                "group_id": gid, "owner_npub": owner, "kind": kind,
                "data_enc": data, "created_at": created, "parent_id": parent_id,
            }
            return {"rows": []}
        if sql.startswith("INSERT INTO group_members"):
            gid, member, role, status, envelope, invited_by, expires, custodian, ttl = params
            self.members[(gid, member)] = {
                "group_id": gid, "member_npub": member, "role": role, "status": status,
                "envelope_enc": envelope, "invited_by": invited_by, "expires_at": int(expires),
                "custodian_npub": custodian, "membership_ttl": int(ttl),
            }
            return {"rows": []}
        if sql.startswith("SELECT group_id, owner_npub, kind, data_enc, created_at, parent_id FROM groups WHERE group_id"):
            row = self.groups.get(params[0])
            return {"rows": [row] if row else []}
        if sql.startswith("SELECT group_id, owner_npub, kind, data_enc, created_at, parent_id FROM groups WHERE owner_npub"):
            rows = [row for row in self.groups.values() if row["owner_npub"] == params[0]]
            rows.sort(key=lambda r: (r["created_at"], r["group_id"]))
            return {"rows": rows}
        if "SELECT COUNT(*) AS invited FROM group_members m" in sql:
            member, status, now = params
            n = sum(
                1 for (gid, npub), m in self.members.items()
                if (npub == member or m.get("custodian_npub") == member)
                and m["status"] == status and m["expires_at"] > now and gid in self.groups
            )
            return {"rows": [{"invited": n}]}
        if sql.startswith("SELECT m.group_id, m.member_npub, m.role, m.status, m.invited_by, m.expires_at"):
            member, status, now, limit, offset = params
            rows = []
            for (gid, npub), m in self.members.items():
                if (npub == member or m.get("custodian_npub") == member) and m["status"] == status and m["expires_at"] > now and gid in self.groups:
                    rows.append({**m, "owner_npub": self.groups[gid]["owner_npub"]})
            rows.sort(key=lambda r: r["group_id"])
            return {"rows": rows[offset: offset + limit]}
        if "SELECT COUNT(*) AS n FROM group_members m" in sql:
            if "g.kind =" in sql:
                member, status, now, kind = params
                n = sum(
                    1 for (gid, npub), m in self.members.items()
                    if npub == member and m["status"] == status and m["expires_at"] > now
                    and gid in self.groups and self.groups[gid].get("kind") == kind
                )
            else:
                member, status, now = params
                n = sum(
                    1 for (gid, npub), m in self.members.items()
                    if npub == member and m["status"] == status and m["expires_at"] > now and gid in self.groups
                )
            return {"rows": [{"n": n}]}
        if "JOIN groups g" in sql:
            if "g.kind =" in sql:
                member, status, now, kind, limit, offset = params
            else:
                member, status, now, limit, offset = params
                kind = ""
            rows = []
            for (gid, npub), m in self.members.items():
                if npub == member and m["status"] == status and m["expires_at"] > now and gid in self.groups:
                    if kind and self.groups[gid].get("kind") != kind:
                        continue
                    rows.append({**self.groups[gid], "role": m["role"]})
            rows.sort(key=lambda r: (r["created_at"], r["group_id"]))
            return {"rows": rows[offset: offset + limit]}
        if sql.startswith("SELECT group_id, member_npub, role, status, envelope_enc"):
            row = self.members.get((params[0], params[1]))
            return {"rows": [row] if row else []}
        if sql.startswith("UPDATE group_members SET role"):
            role, envelope, expires, gid, member, wanted = params
            row = self.members.get((gid, member))
            if row and row["status"] == wanted:
                row.update(role=role, envelope_enc=envelope, expires_at=int(expires))
                return {"rows": [{"member_npub": member}]}
            return {"rows": []}
        if sql.startswith("UPDATE groups SET owner_npub"):
            owner, gid = params
            row = self.groups.get(gid)
            if row:
                row["owner_npub"] = owner
                return {"rows": [{"group_id": gid}]}
            return {"rows": []}
        if sql.startswith("UPDATE group_members SET status"):
            status, envelope, expires, gid, member, wanted = params
            row = self.members.get((gid, member))
            if row and row["status"] == wanted:
                row.update(status=status, envelope_enc=envelope, expires_at=int(expires))
                return {"rows": [{"member_npub": member}]}
            return {"rows": []}
        if sql.startswith("DELETE FROM group_members") and "status = $3" in sql:
            gid, member, status = params
            row = self.members.get((gid, member))
            if row and row["status"] == status:
                del self.members[(gid, member)]
                return {"rows": [{"member_npub": member}]}
            return {"rows": []}
        if sql.startswith("DELETE FROM group_members") and "member_npub = $2" in sql:
            gid, member = params
            gone = self.members.pop((gid, member), None)
            return {"rows": [{"member_npub": member}] if gone else []}
        if sql.startswith("SELECT COUNT(*) AS n FROM group_members WHERE group_id"):
            if "expires_at" in sql:
                gid, status, now = params
                n = sum(
                    1 for (g, _), m in self.members.items()
                    if g == gid and m["status"] == status and m["expires_at"] > now
                )
            else:
                gid, status = params
                n = sum(1 for (g, _), m in self.members.items() if g == gid and m["status"] == status)
            return {"rows": [{"n": n}]}
        if sql.startswith("SELECT member_npub, role, status, invited_by, expires_at, custodian_npub FROM group_members"):
            if "expires_at > $3" in sql:
                gid, status, now, limit, offset = params
                rows = [
                    m for (g, _), m in self.members.items()
                    if g == gid and m["status"] == status and m["expires_at"] > now
                ]
            else:
                gid, status, limit, offset = params
                rows = [m for (g, _), m in self.members.items() if g == gid and m["status"] == status]
            rows.sort(key=lambda r: r["member_npub"])
            return {"rows": rows[offset: offset + limit]}
        if sql.startswith("DELETE FROM team_checkers WHERE group_id"):
            return {"rows": []}
        if sql.startswith("DELETE FROM group_members WHERE group_id = $1") and "member_npub" not in sql:
            gid = params[0]
            self.members = {k: v for k, v in self.members.items() if k[0] != gid}
            return {"rows": []}
        if sql.startswith("DELETE FROM groups"):
            gid = params[0]
            gone = self.groups.pop(gid, None)
            return {"rows": [{"group_id": gid}] if gone else []}
        if sql.startswith("SELECT group_id FROM groups WHERE owner_npub"):
            return {"rows": [{"group_id": g} for g, row in self.groups.items() if row["owner_npub"] == params[0]]}
        if sql.startswith("DELETE FROM group_members WHERE member_npub"):
            npub = params[0]
            self.members = {k: v for k, v in self.members.items() if k[1] != npub}
            return {"rows": []}
        return {"rows": []}


def test_group_store_refuses_a_vault_without_a_cipher():
    vault = _GroupFakeVault()
    vault._cipher = None  # type: ignore[assignment]
    with pytest.raises(Exception, match="cipher"):
        GroupStore(vault)


@pytest.mark.asyncio
async def test_neon_group_store_pages_and_hides_envelopes():
    store = GroupStore(_GroupFakeVault())
    owner, member = "npub1owner", "npub1member"
    created = await store.create(
        owner, name="Office", kind="family_office", envelope="owner-env",
        expires_at=int(time.time()) + 60, role="principal", group_id="g1",
    )
    assert created["name"] == "Office"
    assert await store.put_invite("g1", member, role="staff", invited_by=owner, expires_at=int(time.time()) + 60)
    assert await store.put_invite("g1", owner, role="staff", invited_by=owner, expires_at=int(time.time()) + 60) is False
    pending = await store.list_members("g1", status="invited")
    assert pending["total"] == 1 and pending["members"][0]["member_npub"] == member
    assert await store.drop_invite("g1", member)
    assert await store.put_invite("g1", member, role="staff", invited_by=owner, expires_at=int(time.time()) + 60)
    assert await store.activate("g1", member, envelope="member-env", expires_at=int(time.time()) + 60)
    listed = await store.list_members("g1", limit=1, offset=0)
    assert listed["total"] == 2 and len(listed["members"]) == 1
    assert "envelope" not in listed["members"][0]
    page = await store.list_for_member(member, limit=20, offset=0)
    assert page["total"] == 1 and page["groups"][0]["role"] == "staff"
    await store.put_invite("g1", "npub1invitee", role="staff", invited_by=owner, expires_at=int(time.time()) + 60)
    invites = await store.list_invites_for("npub1invitee", limit=1, offset=0)
    assert invites["total"] == 1 and invites["invites"][0]["group_id"] == "g1"
    assert invites["invites"][0]["owner_npub"] == owner
    row = await store.get_member("g1", member)
    assert row is not None and row["envelope"] == "member-env"
    assert await store.remove_member("g1", member)
    await store.drop_npub(owner)
    assert await store.get("g1") is None


@pytest.mark.asyncio
async def test_get_group_and_dissolve(setup):
    rt, _, owner, steward, _ = setup
    await _hold(rt, owner)
    await _hold(rt, steward)
    tools = _register(rt)
    gid = (await tools["create_group"](npub=owner, name="Office"))["group"]["group_id"]
    got = await tools["get_group"](npub=owner, group_id=gid)
    assert got["success"] and got["your_roles"] == ["principal"]
    outsider = await tools["get_group"](npub=steward, group_id=gid)
    assert outsider["success"] is False
    with patch("tollbooth.holder_auth.signed_npub", return_value=owner), \
            patch("tollbooth.holder_auth.current_holder", return_value=None):
        gone = await tools["dissolve_group"](npub=owner, group_id=gid)
    assert gone["success"] and gone["dissolved"]
    assert await rt.groups.get(gid) is None


# FolioSteward production contract. The frontend calls these names and
# arguments; a later rename must keep them working as aliases.
FOLIO_GROUP_TOOLS = (
    "create_group",
    "list_groups",
    "list_my_group_invites",
    "get_group",
    "invite_group_member",
    "accept_group_invite",
    "decline_group_invite",
    "leave_group",
    "remove_group_member",
    "list_group_members",
    "dissolve_group",
)


@pytest.mark.asyncio
async def test_folio_frontend_group_tool_names_stay_registered(setup):
    rt, _, owner, _, _ = setup
    await _hold(rt, owner)
    tools = _register(rt)
    for name in FOLIO_GROUP_TOOLS:
        assert name in tools, name


@pytest.mark.asyncio
async def test_folio_invite_and_list_members_keep_group_id_and_member_npub(setup):
    """FolioSteward frontend/src/lib/mcp.ts calls these two tools by name."""
    rt, _, owner, steward, _ = setup
    await _hold(rt, owner)
    await _hold(rt, steward)
    tools = _register(rt)
    created = await tools["create_group"](npub=owner, name="Lower Meadow", kind="family_office")
    assert created["success"]
    gid = created["group"]["group_id"]
    assert created["group"]["kind"] == "family_office"
    assert created["your_roles"] == ["principal"]

    courier = MagicMock()
    courier._exchange = FakeExchange(candidates=[])
    rt.courier = AsyncMock(return_value=courier)  # type: ignore[method-assign]
    with patch("tollbooth.tools.teams.send_approval_request", AsyncMock(return_value={
        "success": True, "nonce": NONCE,
    })):
        invited = await tools["invite_group_member"](
            npub=owner, group_id=gid, member_npub=steward, role="steward",
        )
    assert invited["success"] and invited["nonce"] == NONCE
    pending = await rt.groups.get_member(gid, steward)
    assert pending is not None and pending["status"] == "invited" and pending["role"] == "steward"

    listed_invited = await tools["list_group_members"](
        npub=owner, group_id=gid, status="invited", limit=20, offset=0,
    )
    assert listed_invited["success"]
    assert listed_invited["group_id"] == gid
    assert listed_invited["members"][0]["member_npub"] == steward
    assert listed_invited["your_roles"] == ["principal"]

    await rt.groups.put_invite(gid, steward, role="steward", invited_by=owner, expires_at=int(time.time()) + 60)
    grant = sign_group_membership(
        steward, owner, rt._nsec, group_id=gid, role="steward", origin="invite",
        challenge_hash=CHALLENGE, approver_sig="ab" * 64, approver_event_id="seal-1",
    )
    await rt.groups.activate(
        gid, steward, envelope=json.dumps({"grant": json.loads(grant)}), expires_at=2**40,
    )
    listed = await tools["list_group_members"](npub=owner, group_id=gid, status="active", limit=20, offset=0)
    assert listed["success"] and listed["group_id"] == gid and listed["total"] == 2
    assert {m["member_npub"] for m in listed["members"]} == {owner, steward}
    assert all("member_npub" in m and "role" in m and "status" in m for m in listed["members"])

    got = await tools["get_group"](npub=steward, group_id=gid)
    assert got["success"] and got["group"]["group_id"] == gid
    accepted_shape = await tools["accept_group_invite"](npub=steward, group_id=gid, nonce=NONCE)
    # Already a member: invite is no longer open. The argument names still bind.
    assert accepted_shape["success"] is False


@pytest.mark.asyncio
async def test_default_membership_lasts_until_removed_ten_year_envelope(setup):
    rt, _, owner, _, _ = setup
    await _hold(rt, owner)
    tools = _register(rt)
    before = int(time.time())
    created = await tools["create_group"](npub=owner, name="Office")
    gid = created["group"]["group_id"]
    row = await rt.groups.get_member(gid, owner)
    assert row is not None
    # Until-removed is stored as a far NIP-40 expiration, not a short grant TTL.
    assert row["expires_at"] >= before + 9 * 365 * 24 * 3600
    claims = verify_group_membership(
        json.dumps(json.loads(row["envelope"])["grant"]),
        expected_member_npub=owner, expected_group_id=gid, expected_role="principal",
    )
    assert claims["expiration"] >= before + 9 * 365 * 24 * 3600


@pytest.mark.asyncio
async def test_owner_forget_dissolves_only_when_sole_member(setup):
    """An owner's forget dissolves a team only when they are its sole member."""
    rt, _, owner, steward, _ = setup
    await _hold(rt, owner)
    tools = _register(rt)
    gid = (await tools["create_group"](npub=owner, name="Office"))["group"]["group_id"]
    await rt.groups.put_invite(gid, steward, role="steward", invited_by=owner, expires_at=int(time.time()) + 60)
    grant = sign_group_membership(
        steward, owner, rt._nsec, group_id=gid, role="steward", origin="invite",
        challenge_hash=CHALLENGE, approver_sig="ab" * 64, approver_event_id="seal-1",
    )
    await rt.groups.activate(
        gid, steward, envelope=json.dumps({"grant": json.loads(grant)}), expires_at=2**40,
    )
    await rt.groups.drop_npub(owner)
    assert await rt.groups.get(gid) is not None
    assert await rt.groups.get_member(gid, steward) is not None
    sole = (await tools["create_group"](npub=owner, name="Alone"))["group"]["group_id"]
    await rt.groups.drop_npub(owner)
    assert await rt.groups.get(sole) is None


@pytest.mark.asyncio
async def test_group_policy_invite_and_remove_roles_still_gate(setup):
    rt, _, owner, steward, staff = setup
    await _hold(rt, owner)
    await _hold(rt, steward)
    await _hold(rt, staff)
    tools = _register(rt)
    gid = (await tools["create_group"](npub=owner, name="Office"))["group"]["group_id"]
    for npub, role in ((steward, "steward"), (staff, "staff")):
        await rt.groups.put_invite(gid, npub, role=role, invited_by=owner, expires_at=int(time.time()) + 60)
        grant = sign_group_membership(
            npub, owner, rt._nsec, group_id=gid, role=role, origin="invite",
            challenge_hash=CHALLENGE, approver_sig="ab" * 64, approver_event_id="seal-1",
        )
        await rt.groups.activate(
            gid, npub, envelope=json.dumps({"grant": json.loads(grant)}), expires_at=2**40,
        )
    courier = MagicMock()
    courier._exchange = FakeExchange(candidates=[])
    rt.courier = AsyncMock(return_value=courier)  # type: ignore[method-assign]
    with patch("tollbooth.tools.teams.send_approval_request", AsyncMock(return_value={
        "success": True, "nonce": NONCE,
    })):
        invited = await tools["invite_group_member"](
            npub=steward, group_id=gid, member_npub=_npub(), role="staff",
        )
    assert invited["success"]
    refused = await tools["invite_group_member"](
        npub=staff, group_id=gid, member_npub=_npub(), role="advisor",
    )
    assert refused["success"] is False
