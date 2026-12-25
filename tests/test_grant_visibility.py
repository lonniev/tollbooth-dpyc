"""Patron grant visibility and multi-select revocation.

Pins:
  - holder_wallet metadata is stored and listed without tokens, hashes or envelopes;
  - list_active_grants for a Nostr-signed caller and for a holder session;
  - revoke_holder_grants: direct Nostr, holder self-revoke, step-up for any
    other holder or revoke_all, and saved credentials left intact;
  - revoke_peer_grants batch / revoke_all, and revoke_peer_grant unchanged.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from pynostr.key import PrivateKey

from tests.test_holder_auth import MemoryHolderStore
from tests.test_peer_grants import MemoryPeerGrantStore
from tests.test_proof_tools_characterization import (
    PIN,
    SIGNED,
    FakeExchange,
    _delimited,
    _register,
)
from tollbooth.constants import ErrorCode
from tollbooth.runtime import OperatorRuntime
from tollbooth.tools.proof import GRANT_REVOKE_SERVICE, _proof_channel
from tollbooth.vaults.holder_store import HolderStore, schema_statements

HOLDER = "h1"
OTHER = "h2"
STEP_NONCE = "brave-wolf-19"


class FakeVault:
    """Just enough vault for HolderStore SQL: records queries, stores wallet rows."""

    def __init__(self) -> None:
        self._cipher = object()
        self.queries: list[tuple[str, list[Any]]] = []
        self.wallet: dict[tuple[str, str], dict[str, Any]] = {}

    def _t(self, table: str) -> str:
        return table

    def _encrypt(self, value: str) -> str:
        return "enc:" + value

    def _decrypt(self, value: str) -> str:
        return value.removeprefix("enc:")

    async def _execute(self, query: str, params: list[Any] | None = None) -> dict[str, Any]:
        params = list(params or [])
        self.queries.append((query, params))
        sql = " ".join(query.split())
        if sql.startswith("INSERT INTO holder_wallet"):
            holder_id, npub, envelope, expires_at, label, origin, ua, granted = params
            self.wallet[(holder_id, npub)] = {
                "holder_id": holder_id, "npub": npub, "envelope_enc": envelope,
                "expires_at": expires_at, "client_label": label, "origin": origin,
                "user_agent": ua, "granted_at": granted,
            }
            return {"rows": []}
        if sql.startswith("SELECT holder_id, client_label"):
            npub, now = params
            rows = [
                {k: r[k] for k in (
                    "holder_id", "client_label", "origin", "user_agent", "granted_at", "expires_at",
                )}
                for r in self.wallet.values()
                if r["npub"] == npub and r["expires_at"] > now
            ]
            return {"rows": rows}
        if sql.startswith("DELETE FROM holder_wallet") and "RETURNING holder_id" in sql:
            npub = params[0]
            wanted = None if "holder_id IN" not in sql else set(params[1:])
            removed = []
            keep = {}
            for key, row in self.wallet.items():
                holder_id, held = key
                if held == npub and (wanted is None or holder_id in wanted):
                    removed.append({"holder_id": holder_id})
                else:
                    keep[key] = row
            self.wallet = keep
            return {"rows": removed}
        return {"rows": []}


def _npub() -> str:
    return PrivateKey().public_key.bech32()


def _runtime(patron: str) -> OperatorRuntime:
    rt = OperatorRuntime(
        tool_registry={}, service_name="Test Operator", holder_auth_url="https://op.example",
    )
    store = MemoryHolderStore()
    peers = MemoryPeerGrantStore()
    rt.holder_store = AsyncMock(return_value=store)  # type: ignore[method-assign]
    rt.peer_grant_store = AsyncMock(return_value=peers)  # type: ignore[method-assign]
    rt.wallet = store  # type: ignore[attr-defined]
    rt.peers = peers  # type: ignore[attr-defined]
    rt.require_caller_proof = AsyncMock(return_value=None)  # type: ignore[method-assign]
    rt.proof_grant_revocations = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(
            revoke_all=AsyncMock(return_value=int(time.time())),
            is_revoked=AsyncMock(return_value=False),
            revoked_before=AsyncMock(return_value=None),
        ),
    )
    rt._saved_credentials = {"api_key": "keep-me"}  # type: ignore[attr-defined]
    return rt


async def _seed_holders(rt: OperatorRuntime, patron: str) -> None:
    now = int(time.time())
    await rt.wallet.hold(
        HOLDER, patron, "envelope-secret", now + 3600,
        client_label="Claude.ai", origin="https://claude.ai",
        user_agent="Mozilla/5.0", granted_at=now - 10,
    )
    await rt.wallet.hold(
        OTHER, patron, "envelope-secret-2", now + 3600,
        client_label="Pricing Studio", origin="https://studio.example",
        user_agent="Studio/1.0", granted_at=now,
    )


# ---------------------------------------------------------------------------
# Schema and HolderStore
# ---------------------------------------------------------------------------


def test_holder_wallet_schema_adds_metadata_columns_idempotently():
    sql = schema_statements(lambda n: n, "")
    blob = "\n".join(sql)
    assert "client_label TEXT NOT NULL DEFAULT ''" in blob
    assert "ADD COLUMN IF NOT EXISTS client_label" in blob
    assert "ADD COLUMN IF NOT EXISTS origin" in blob
    assert "ADD COLUMN IF NOT EXISTS user_agent" in blob
    assert "ADD COLUMN IF NOT EXISTS granted_at" in blob
    assert "idx_holder_wallet_npub" in blob


@pytest.mark.asyncio
async def test_hold_persists_metadata_and_list_for_npub_never_leaks_secrets():
    vault = FakeVault()
    store = HolderStore(vault)
    now = int(time.time())
    await store.hold(
        HOLDER, "npub1patron", "the-envelope", now + 60,
        client_label="Claude.ai<script>", origin="https://claude.ai",
        user_agent="Mozilla/5.0 " + ("x" * 200), granted_at=now,
    )
    listed = await store.list_for_npub("npub1patron")
    assert listed == [{
        "holder_id": HOLDER,
        "client_label": "Claude.ai<script>",
        "origin": "https://claude.ai",
        "user_agent": ("Mozilla/5.0 " + ("x" * 200))[:80],
        "granted_at": now,
        "expires_at": now + 60,
    }]
    select = next(q for q, _ in vault.queries if q.strip().startswith("SELECT holder_id"))
    for secret in ("envelope", "token", "hash", "enc"):
        assert secret not in select.lower()
    dumped = str(listed)
    assert "the-envelope" not in dumped and "enc:" not in dumped


@pytest.mark.asyncio
async def test_revoke_wallet_entries_is_surgical_and_leaves_other_npubs():
    vault = FakeVault()
    store = HolderStore(vault)
    now = int(time.time())
    await store.hold(HOLDER, "npub1a", "e1", now + 60, granted_at=now)
    await store.hold(OTHER, "npub1a", "e2", now + 60, granted_at=now)
    await store.hold(OTHER, "npub1b", "e3", now + 60, granted_at=now)

    revoked = await store.revoke_wallet_entries("npub1a", holder_ids=[HOLDER])
    assert revoked == [HOLDER]
    assert (OTHER, "npub1a") in vault.wallet
    assert (OTHER, "npub1b") in vault.wallet

    revoked_all = await store.revoke_wallet_entries("npub1a", revoke_all=True)
    assert revoked_all == [OTHER]
    assert set(vault.wallet) == {(OTHER, "npub1b")}


# ---------------------------------------------------------------------------
# list_active_grants
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_active_grants_direct_nostr_and_holder_session():
    patron = _npub()
    rt = _runtime(patron)
    await _seed_holders(rt, patron)
    await rt.peers.put(patron, _npub(), "peer-envelope", int(time.time()) + 99)
    tools = _register(rt)

    with patch("tollbooth.holder_auth.signed_npub", return_value=patron), \
            patch("tollbooth.holder_auth.current_holder", return_value=None):
        listed = await tools["list_active_grants"](patron_npub=patron)
    assert listed["success"] is True
    assert listed["auth_mode"] == "direct_nostr"
    assert listed["current_holder_id"] is None
    assert {g["holder_id"] for g in listed["holder_grants"]} == {HOLDER, OTHER}
    assert all(g["is_current_holder"] is False for g in listed["holder_grants"])
    blob = str(listed)
    for secret in ("envelope-secret", "peer-envelope", "token_hash", "envelope_enc"):
        assert secret not in blob
    assert listed["peer_grants"] and listed["peer_grants"][0]["peer_npub"].startswith("npub1")

    with patch("tollbooth.holder_auth.signed_npub", return_value=None), \
            patch("tollbooth.holder_auth.current_holder", return_value=HOLDER):
        listed = await tools["list_active_grants"](patron_npub=patron)
    assert listed["auth_mode"] == "holder_session"
    assert listed["current_holder_id"] == HOLDER
    flags = {g["holder_id"]: g["is_current_holder"] for g in listed["holder_grants"]}
    assert flags == {HOLDER: True, OTHER: False}
    assert listed["holder_grants"][0]["client_label"] in {"Claude.ai", "Pricing Studio"}


@pytest.mark.asyncio
async def test_list_active_grants_requires_patron_proof():
    patron = _npub()
    rt = _runtime(patron)
    rt.require_caller_proof = AsyncMock(return_value={  # type: ignore[method-assign]
        "success": False, "error_code": ErrorCode.PROOF_REQUIRED,
    })
    tools = _register(rt)
    refused = await tools["list_active_grants"](patron_npub=patron)
    assert refused["error_code"] == ErrorCode.PROOF_REQUIRED


# ---------------------------------------------------------------------------
# revoke_holder_grants
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_direct_nostr_revokes_selected_and_all_without_step_up():
    patron = _npub()
    rt = _runtime(patron)
    await _seed_holders(rt, patron)
    tools = _register(rt)

    with patch("tollbooth.holder_auth.signed_npub", return_value=patron), \
            patch("tollbooth.holder_auth.current_holder", return_value=None):
        one = await tools["revoke_holder_grants"](patron_npub=patron, holder_ids=[OTHER])
        assert one["success"] is True
        assert one["revoked_holder_ids"] == [OTHER]
        assert one["revoked_all"] is False
        assert one["revoked_count"] == 1
        assert one["revoked_current_holder"] is False
        assert (HOLDER, patron) in rt.wallet.wallet

        gone = await tools["revoke_holder_grants"](patron_npub=patron, revoke_all=True)
        assert gone["success"] is True and gone["revoked_all"] is True
        assert gone["revoked_holder_ids"] == [HOLDER]
        assert rt.wallet.wallet == {}
        (await rt.proof_grant_revocations()).revoke_all.assert_awaited()
    assert rt._saved_credentials == {"api_key": "keep-me"}


@pytest.mark.asyncio
async def test_holder_self_revoke_needs_no_step_up():
    patron = _npub()
    rt = _runtime(patron)
    await _seed_holders(rt, patron)
    tools = _register(rt)

    with patch("tollbooth.holder_auth.signed_npub", return_value=None), \
            patch("tollbooth.holder_auth.current_holder", return_value=HOLDER):
        out = await tools["revoke_holder_grants"](
            patron_npub=patron, holder_ids=[HOLDER], revoke_all=False,
        )
    assert out["success"] is True
    assert out["revoked_holder_ids"] == [HOLDER]
    assert out["revoked_current_holder"] is True
    assert (OTHER, patron) in rt.wallet.wallet
    assert rt._saved_credentials == {"api_key": "keep-me"}


@pytest.mark.asyncio
async def test_holder_cross_session_and_revoke_all_need_step_up():
    patron = _npub()
    exchange = FakeExchange(candidates=[])
    exchange.open_req = None
    rt = _runtime(patron)
    await _seed_holders(rt, patron)

    async def open_channel(*_a, **_k):
        return {
            "success": True, "nonce": STEP_NONCE,
            "courier_url": "https://courier.example/#exp=1766680000",
            "answerable_until": 1766680000, "rendezvous_relay": PIN,
        }

    courier = SimpleNamespace(_exchange=exchange, open_channel=open_channel)
    rt.courier = AsyncMock(return_value=courier)  # type: ignore[method-assign]
    tools = _register(rt)

    with patch("tollbooth.holder_auth.signed_npub", return_value=None), \
            patch("tollbooth.holder_auth.current_holder", return_value=HOLDER):
        challenge = await tools["revoke_holder_grants"](
            patron_npub=patron, holder_ids=[OTHER],
        )
        assert challenge["success"] is False
        assert challenge["status"] == "step_up_required"
        assert challenge["error_code"] == ErrorCode.STEP_UP_REQUIRED
        assert challenge["nonce"] == STEP_NONCE
        assert challenge["courier_url"]
        assert challenge["expires_at"] == 1766680000
        assert (OTHER, patron) in rt.wallet.wallet

        pending = await tools["revoke_holder_grants"](
            patron_npub=patron, holder_ids=[OTHER], step_up_nonce=STEP_NONCE,
        )
        assert pending["success"] is False
        assert pending["status"] == "pending"
        assert pending["error_code"] == ErrorCode.APPROVAL_PENDING
        assert (OTHER, patron) in rt.wallet.wallet

        exchange._candidates = [{
            "id": "e-step", "_relay": PIN, **SIGNED,
            "_plaintext": _delimited(nonce=STEP_NONCE),
        }]
        approved = await tools["revoke_holder_grants"](
            patron_npub=patron, holder_ids=[OTHER], step_up_nonce=STEP_NONCE,
        )
        assert approved["success"] is True
        assert approved["revoked_holder_ids"] == [OTHER]
        assert (HOLDER, patron) in rt.wallet.wallet
        assert (OTHER, patron) not in rt.wallet.wallet

        # revoke_all from a holder also challenges first.
        await _seed_holders(rt, patron)
        all_challenge = await tools["revoke_holder_grants"](
            patron_npub=patron, revoke_all=True,
        )
        assert all_challenge["status"] == "step_up_required"
        exchange._candidates = [{
            "id": "e-all", "_relay": PIN, **SIGNED,
            "_plaintext": _delimited(nonce=STEP_NONCE),
        }]
        wiped = await tools["revoke_holder_grants"](
            patron_npub=patron, revoke_all=True, step_up_nonce=STEP_NONCE,
        )
        assert wiped["success"] is True and wiped["revoked_all"] is True
        assert set(wiped["revoked_holder_ids"]) == {HOLDER, OTHER}
        assert wiped["revoked_current_holder"] is True
        assert rt.wallet.wallet == {}
        (await rt.proof_grant_revocations()).revoke_all.assert_awaited()

    assert rt._saved_credentials == {"api_key": "keep-me"}
    state = f"{GRANT_REVOKE_SERVICE}#{_proof_channel(HOLDER)}"
    assert any(c[1] == state for c in exchange.closed)


# ---------------------------------------------------------------------------
# receive_npub_proof persists metadata
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_receive_npub_proof_stores_wallet_metadata():
    from tests.test_proof_tools_characterization import _runtime_with_exchange

    patron = _npub()
    nonce = "bold-hawk-42"
    ex = FakeExchange(candidates=[{
        "id": "e1", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce=nonce),
    }])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)
    meta = {"client_label": "Claude.ai", "origin": "https://claude.ai", "user_agent": "Mozilla/5.0"}
    with patch("tollbooth.holder_auth.current_holder", return_value=HOLDER), \
            patch("tollbooth.tools.proof.harvest_wallet_grant_metadata", AsyncMock(return_value=meta)):
        reply = await tools["receive_npub_proof"](patron_npub=patron, nonce=nonce)
    assert reply["success"] is True
    listed = await rt.wallet.list_for_npub(patron)
    assert listed[0]["client_label"] == "Claude.ai"
    assert listed[0]["origin"] == "https://claude.ai"
    assert listed[0]["user_agent"] == "Mozilla/5.0"
    dumped = str(listed)
    assert "envelope" not in dumped and "token" not in dumped
    assert set(listed[0]) == {
        "holder_id", "client_label", "origin", "user_agent", "granted_at", "expires_at",
    }


# ---------------------------------------------------------------------------
# revoke_peer_grants
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_revoke_peer_grants_batch_all_and_legacy_single():
    patron, peer_a, peer_b = _npub(), _npub(), _npub()
    rt = _runtime(patron)
    now = int(time.time()) + 60
    await rt.peers.put(patron, peer_a, "e", now)
    await rt.peers.put(patron, peer_b, "e", now)
    tools = _register(rt)

    with patch("tollbooth.holder_auth.current_holder", return_value=HOLDER):
        batch = await tools["revoke_peer_grants"](patron_npub=patron, peer_npubs=[peer_a])
        assert batch["success"] is True
        assert batch["revoked_peer_npubs"] == [peer_a]
        assert batch["revoked_all"] is False
        assert batch["revoked_count"] == 1
        assert await rt.peers.get(patron, peer_a) is None
        assert await rt.peers.get(patron, peer_b) is not None

        # Existing one-peer tool stays backward-compatible.
        legacy = await tools["revoke_peer_grant"](npub=patron, peer_npub=peer_b)
        assert legacy["success"] is True and legacy["revoked"] is True

        await rt.peers.put(patron, peer_a, "e", now)
        await rt.peers.put(patron, peer_b, "e", now)
        wiped = await tools["revoke_peer_grants"](patron_npub=patron, revoke_all=True)
        assert wiped["success"] is True and wiped["revoked_all"] is True
        assert set(wiped["revoked_peer_npubs"]) == {peer_a, peer_b}
        assert wiped["revoked_count"] == 2
        assert await rt.peers.peers_of(patron) == []
