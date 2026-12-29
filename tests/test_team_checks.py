"""Cross-service team checks: checkers, attestations, cache, fund live."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest
from pynostr.key import PrivateKey

from tests.test_groups import MemoryGroupStore, _hold, _npub, _register
from tests.test_proof_tools_characterization import FakeExchange, _runtime_with_exchange
from tests.test_teams import START, _seed
from tollbooth.clock import advance, freeze, reset
from tollbooth.identity_credential import IdentityCredentialError
from tollbooth.team_attestation import (
    ATTESTATION_TTL_SECONDS,
    sign_team_attestation,
    verify_team_attestation,
)
from tollbooth.team_check import TeamAttestationCache, verify_team_capability
from tollbooth.teams import TeamPolicy


@pytest.fixture(autouse=True)
def _clock_and_holder():
    freeze(START)
    with patch("tollbooth.holder_auth.current_holder", return_value="h1"):
        yield
    reset()


@pytest.fixture
def setup():
    rt, _ = _runtime_with_exchange(FakeExchange(candidates=[]))
    rt.team_policy = TeamPolicy(
        roles=("owner", "member"),
        owner_role="owner",
        capabilities={
            "owner": ("manage", "act", "view", "fund"),
            "member": ("act", "view"),
        },
    )
    rt.group_policy = rt.team_policy
    rt.groups = MemoryGroupStore()  # type: ignore[attr-defined]
    rt.group_store = AsyncMock(return_value=rt.groups)  # type: ignore[method-assign]
    owner, member = _npub(), _npub()
    checker = PrivateKey()
    return rt, owner, member, checker


def test_attestation_verifies_against_the_npub_in_team_ref():
    op = PrivateKey()
    member = _npub()
    checker = _npub()
    team_ref = f"abcd1234@{op.public_key.bech32()}"
    event = sign_team_attestation(
        op.bech32(), team_ref=team_ref, member_npub=member, role="member",
        caps=("act", "view"), aud=checker, nonce="n-1",
    )
    claims = verify_team_attestation(
        event, expected_team_ref=team_ref, expected_member_npub=member,
        expected_aud=checker, expected_nonce="n-1",
    )
    assert claims["role"] == "member"
    assert claims["caps"] == ["act", "view"]
    assert claims["exp"] == START + ATTESTATION_TTL_SECONDS
    with pytest.raises(IdentityCredentialError, match="wrong_aud"):
        verify_team_attestation(
            event, expected_team_ref=team_ref, expected_member_npub=member,
            expected_aud=_npub(), expected_nonce="n-1",
        )
    advance(ATTESTATION_TTL_SECONDS + 1)
    with pytest.raises(IdentityCredentialError, match="expired"):
        verify_team_attestation(
            event, expected_team_ref=team_ref, expected_member_npub=member,
            expected_aud=checker, expected_nonce="n-1",
        )


@pytest.mark.asyncio
async def test_check_team_member_requires_nip98_checker(setup):
    rt, owner, member, checker = setup
    await _hold(rt, owner)
    tools = _register(rt)
    created = await tools["create_team"](npub=owner, name="North")
    await _seed(rt, created["team_id"], member, owner, "member")
    unsigned = await tools["check_team_member"](
        team_ref=created["team_ref"], member_npub=member, nonce="n-1",
    )
    assert unsigned["success"] is False

    checker_npub = checker.public_key.bech32()
    with patch("tollbooth.holder_auth.signed_npub", return_value=checker_npub):
        refused = await tools["check_team_member"](
            team_ref=created["team_ref"], member_npub=member, nonce="n-1",
        )
    assert refused["success"] is False

    added = await tools["add_team_checker"](
        npub=owner, team_ref=created["team_ref"], operator_npub=checker_npub,
    )
    assert added["success"]
    with patch("tollbooth.holder_auth.signed_npub", return_value=checker_npub):
        checked = await tools["check_team_member"](
            team_ref=created["team_ref"], member_npub=member, nonce="n-2",
        )
    assert checked["success"], checked
    assert checked["aud"] == checker_npub
    claims = verify_team_attestation(
        json.dumps(checked["attestation"]),
        expected_team_ref=created["team_ref"],
        expected_member_npub=member,
        expected_aud=checker_npub,
        expected_nonce="n-2",
    )
    assert "view" in claims["caps"]
    listed = await tools["list_team_checkers"](npub=owner, team_ref=created["team_ref"])
    assert listed["success"] and listed["checkers"] == [checker_npub]


@pytest.mark.asyncio
async def test_cache_serves_view_not_fund_and_expires(setup):
    rt, owner, _member, checker = setup
    await _hold(rt, owner)
    tools = _register(rt)
    created = await tools["create_team"](npub=owner, name="North")
    checker_npub = checker.public_key.bech32()
    await tools["add_team_checker"](
        npub=owner, team_ref=created["team_ref"], operator_npub=checker_npub,
    )

    calls = {"n": 0}

    async def fetch(team_ref, member_npub, nonce):
        calls["n"] += 1
        with patch("tollbooth.holder_auth.signed_npub", return_value=checker_npub):
            return await tools["check_team_member"](
                team_ref=team_ref, member_npub=member_npub, nonce=nonce,
            )

    cache = TeamAttestationCache()
    first = await verify_team_capability(
        team_ref=created["team_ref"], member_npub=owner, capability="view",
        aud=checker_npub, fetch=fetch, cache=cache,
    )
    assert first["success"] and first["cached"] is False
    second = await verify_team_capability(
        team_ref=created["team_ref"], member_npub=owner, capability="view",
        aud=checker_npub, fetch=fetch, cache=cache,
    )
    assert second["success"] and second["cached"] is True
    assert calls["n"] == 1

    fund = await verify_team_capability(
        team_ref=created["team_ref"], member_npub=owner, capability="fund",
        aud=checker_npub, fetch=fetch, cache=cache,
    )
    assert fund["success"] and fund["cached"] is False
    assert calls["n"] == 2

    advance(ATTESTATION_TTL_SECONDS + 1)

    async def down(team_ref, member_npub, nonce):
        raise ConnectionError("home down")

    stale = await verify_team_capability(
        team_ref=created["team_ref"], member_npub=owner, capability="view",
        aud=checker_npub, fetch=down, cache=cache, home_label="folio.example",
    )
    assert stale["success"] is False
    assert "try later" in stale["error"]

    live_cache = TeamAttestationCache()
    fresh = await verify_team_capability(
        team_ref=created["team_ref"], member_npub=owner, capability="act",
        aud=checker_npub, fetch=fetch, cache=live_cache,
    )
    assert fresh["success"]
    down_but_cached = await verify_team_capability(
        team_ref=created["team_ref"], member_npub=owner, capability="act",
        aud=checker_npub, fetch=down, cache=live_cache,
    )
    assert down_but_cached["success"] and down_but_cached["cached"] is True
    fund_down = await verify_team_capability(
        team_ref=created["team_ref"], member_npub=owner, capability="fund",
        aud=checker_npub, fetch=down, cache=live_cache, home_label="folio.example",
    )
    assert fund_down["success"] is False
    assert "try later" in fund_down["error"]
