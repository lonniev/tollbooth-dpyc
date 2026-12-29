"""Characterization net for the proof tools (audit M2.1f Phase 1).

receive_npub_proof's inline drain loop — decrypt, nonce-match, NACK cap,
stop-at-match, the grant kept in the holder's wallet — is security-critical and was at ~0%
coverage. These tests pin its current behavior at the tool-closure level (real
rt for validation/resolve, fake courier exchange, stubbed persistence) so the
Phase 2 extraction onto rt can be verified behavior-preserving.

NOT a redesign — every assertion captures existing behavior verbatim.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pynostr.key import PrivateKey

from tollbooth.constants import ErrorCode
from tollbooth.runtime import OperatorRuntime, register_standard_tools
from tollbooth.tools.proof import _proof_channel, _proof_state

os.environ.setdefault(
    "TOLLBOOTH_NOSTR_OPERATOR_NSEC",
    "nsec1test000000000000000000000000000000000000000000000000000000",
)

PIN = "wss://relay.pinned"
LINK = (
    "https://courier.tollbooth-dpyc.com/#v=1&relay=wss%3A%2F%2Frelay.pinned"
    "&nonce=bold-hawk-42&op=npub1op&to=npub1patron&svc=npub_ownership&exp=1730000000"
)



def _delimited(**fields) -> str:
    return "\n".join(f"{k} = @@@{v}@@@" for k, v in fields.items())


# What the real courier stamps on a candidate once it has verified the sender's
# signed layer (NIP-17 seal / NIP-04 event). The fake decrypt below does not,
# so candidates carry it up front; the no-signature case sets them to "".
SIGNED = {"_sender_sig": "ab" * 64, "_sender_event_id": "seal1"}


class FakeExchange:
    """Drives receive_npub_proof's drain loop with canned candidates."""

    def __init__(self, *, candidates, pinned=PIN, resolve_error=None, fetch_delay=0.0):
        self._candidates = candidates
        self._pinned = pinned
        self._resolve_error = resolve_error
        self._fetch_delay = fetch_delay
        self._privkey_hex = "ab" * 32
        self._lock = threading.Lock()
        self._ephemeral_agents: dict = {}
        self._pending_nonces: dict = {}
        self._pinned_relays: dict = {}
        self._credential_vault = None
        self.popped: list[tuple] = []      # (event_id, nacked: bool)
        self.sent_dms: list[str] = []
        self.open_req = None
        self.fetched = 0
        self._freshness_window = 3600
        self.closed: list[tuple] = []

    async def close_channel(self, npub, service):
        self.closed.append((npub, service))
        self._pending_nonces.pop((npub, service), None)
        self._pinned_relays.pop((npub, service), None)
        self._ephemeral_agents.pop((npub, service), None)

    async def open_request(self, npub, service):
        return self.open_req

    async def _resolve_pinned_record(self, npub, service, nonce, *, bound_to=""):
        self.resolved_for = bound_to
        if self._resolve_error is not None:
            return None, self._resolve_error
        # seed channel state so the cleanup .pop()s have something to remove
        self._pending_nonces[(npub, service)] = (nonce, time.time() + self._freshness_window)
        self._pinned_relays[(npub, service)] = self._pinned
        return self._pinned, None

    def _fetch_dms_from_relays(self, relays=None):
        self.fetched += 1
        # Simulate a slow/timing-out relay (blocking, like websocket-client).
        if self._fetch_delay:
            time.sleep(self._fetch_delay)

    def _find_dm_candidates(self, patron_hex):
        return list(self._candidates)

    def _decrypt_dm(self, candidate, patron_hex, decrypt_privkey_hex=None):
        if candidate.get("_undecryptable"):
            raise ValueError("cannot decrypt")
        return candidate.get("_plaintext")

    def _pop_event(self, event_id, reply_npub=None, reason=None, target_relay=None):
        self.popped.append((event_id, reason is not None))

    async def _vault_store(self, service, npub, payload):
        return True

    def send_dm(self, npub, msg, target_relay=None):
        self.sent_dms.append(msg)


HOLDER = "h1"


@pytest.fixture(autouse=True)
def _a_holder_connection():
    """receive_npub_proof serves holder connections; every call here is one."""
    with patch("tollbooth.holder_auth.current_holder", return_value=HOLDER):
        yield


def _runtime_with_exchange(exchange, *, on_proven=None):
    from tests.test_holder_auth import MemoryHolderStore

    rt = OperatorRuntime(tool_registry={}, service_name="Test Operator",
                         holder_auth_url="https://op.example")
    rt.wallet = MemoryHolderStore()  # type: ignore[attr-defined]
    rt.holder_store = AsyncMock(return_value=rt.wallet)  # type: ignore[method-assign]
    rt._courier = SimpleNamespace(_exchange=exchange)
    rt._on_npub_proven = on_proven
    # Operator nsec so receive_npub_proof can mint a kind-30080 grant.
    rt._nsec = PrivateKey().bech32()
    # Stub persistence the drain doesn't exercise.
    rt.load_patron_session = AsyncMock(return_value=({}, ""))  # no challenge_ts
    revocations = SimpleNamespace(
        is_revoked=AsyncMock(return_value=False),
        revoked_before=AsyncMock(return_value=None),
    )
    rt.proof_grant_revocations = AsyncMock(return_value=revocations)
    return rt, revocations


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


@pytest.fixture
def patron():
    pk = PrivateKey()
    return pk.public_key.bech32()


@pytest.mark.asyncio
async def test_match_holds_the_grant_and_never_returns_it(patron):
    nonce = "bold-hawk-42"
    ex = FakeExchange(candidates=[{
        "id": "e1", "_relay": PIN, **SIGNED,
        "_plaintext": _delimited(nonce=nonce),
    }])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce=nonce)

    assert r["success"] is True
    assert r["proven_npub"] == patron
    assert r["held_by_connection"] is True
    assert not {"grant", "nonce", "envelope"} & set(r)
    import hashlib
    import json
    held = await rt.wallet.envelope(HOLDER, patron)
    assert nonce not in held  # the wallet keeps the grant alone
    envelope = json.loads(held)
    grant = envelope["grant"]
    assert grant["kind"] == 30080
    tags = {t[0]: t[1] for t in grant["tags"]}
    # The grant binds the challenge hash and the VERIFIED reply signature —
    # never the raw nonce, never a placeholder.
    assert tags["challenge"] == hashlib.sha256(nonce.encode()).hexdigest()
    assert tags["patron_sig"] == SIGNED["_sender_sig"]
    assert tags["patron_event_id"] == SIGNED["_sender_event_id"]
    assert nonce not in json.dumps(grant)
    assert r["expires_in_seconds"] == 7200  # default consent window
    # matched DM popped without a NACK; confirmation DM sent
    assert ex.popped == [("e1", False)]
    assert ex.sent_dms and "confirmed" in ex.sent_dms[0]


@pytest.mark.asyncio
async def test_a_two_hour_grant_wallet_expiry_is_issue_time_plus_7200(patron, monkeypatch):
    issued = 1_800_000_000
    monkeypatch.setattr(time, "time", lambda: float(issued))
    nonce = "bold-hawk-42"
    ex = FakeExchange(candidates=[{
        "id": "e1", "_relay": PIN, **SIGNED,
        "_plaintext": _delimited(nonce=nonce),
    }])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce=nonce)

    assert r["success"] is True
    assert r["expires_in_seconds"] == 7200
    _envelope, expires_at, meta = rt.wallet.wallet[(HOLDER, patron)]
    assert meta["granted_at"] == issued
    assert expires_at == issued + 7200
    held = json.loads(await rt.wallet.envelope(HOLDER, patron))
    tags = {t[0]: t[1] for t in held["grant"]["tags"]}
    assert int(tags["expiration"]) == issued + 7200


@pytest.mark.asyncio
async def test_on_npub_proven_callback_fires_on_match(patron):
    nonce = "bold-hawk-42"
    cb = AsyncMock()
    ex = FakeExchange(candidates=[{"id": "e1", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce=nonce)}])
    rt, _ = _runtime_with_exchange(ex, on_proven=cb)
    tools = _register(rt)

    await tools["receive_npub_proof"](patron_npub=patron, nonce=nonce)
    cb.assert_awaited_once()
    assert cb.await_args.args[0] == patron


@pytest.mark.asyncio
async def test_wrong_nonce_nacks_and_reports_not_found(patron):
    ex = FakeExchange(candidates=[{"id": "e1", "_relay": PIN, "_plaintext": _delimited(nonce="WRONG")}])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce="bold-hawk-42")

    assert r["success"] is False
    assert r["error_code"] == ErrorCode.COURIER_NOT_FOUND
    assert "wrong token" in r["error"]
    assert ex.popped == [("e1", True)]      # NACK'd
    assert "nonce" not in r


@pytest.mark.asyncio
async def test_a_reply_giving_a_field_twice_nacks_and_proves_nothing(patron):
    nonce = "bold-hawk-42"
    reply = _delimited(nonce=nonce, cache_duration="2h") + "\ncache_duration = @@@30d@@@"
    ex = FakeExchange(candidates=[{"id": "e1", "_relay": PIN, **SIGNED, "_plaintext": reply}])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce=nonce)

    assert r["success"] is False
    assert r["error_code"] == ErrorCode.COURIER_NOT_FOUND
    assert "a field given twice" in r["error"]
    assert ex.popped == [("e1", True)]      # NACK'd


@pytest.mark.asyncio
async def test_undecryptable_dm_nacks(patron):
    ex = FakeExchange(candidates=[{"id": "e1", "_relay": PIN, "_undecryptable": True}])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce="bold-hawk-42")
    assert r["success"] is False
    assert "undecryptable DM" in r["error"]
    assert ex.popped == [("e1", True)]


@pytest.mark.asyncio
async def test_no_candidates_returns_not_found(patron):
    ex = FakeExchange(candidates=[])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce="bold-hawk-42")
    assert r["success"] is False
    assert r["error_code"] == ErrorCode.COURIER_NOT_FOUND
    assert r["popped_dms"] == 0
    assert "No reply found" in r["error"]


@pytest.mark.asyncio
async def test_pinned_resolve_error_pops_nothing(patron):
    ex = FakeExchange(candidates=[{"id": "e1", "_relay": PIN, "_plaintext": _delimited(nonce="x")}],
                      resolve_error=ErrorCode.COURIER_TOKEN_EXPIRED)
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce="bold-hawk-42")
    assert r["success"] is False
    assert r["error_code"] == ErrorCode.COURIER_TOKEN_EXPIRED
    assert r["popped_dms"] == 0
    assert ex.popped == []


@pytest.mark.asyncio
async def test_missing_nonce_rejected(patron):
    ex = FakeExchange(candidates=[])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce="")
    assert r["success"] is False
    assert r["error_code"] == ErrorCode.NONCE_MISSING


@pytest.mark.asyncio
async def test_old_timestamp_dm_with_correct_nonce_matches(patron):
    # Regression for the 0.44.10 fix: a reply whose created_at predates the
    # challenge (clock skew / human-paced reply / relay lag) used to be
    # silently dropped by a 5s timestamp gate. The one-time nonce is the sole
    # scoping mechanism now, so an old-but-correct reply MUST match.
    nonce = "bold-hawk-42"
    ex = FakeExchange(candidates=[
        {"id": "old", "_relay": PIN, "created_at": 100, **SIGNED,
         "_plaintext": _delimited(nonce=nonce)},
    ])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce=nonce)
    assert r["success"] is True
    assert r["proven_npub"] == patron
    assert ex.popped == [("old", False)]  # matched, popped without NACK
    assert r["held_by_connection"] is True


@pytest.mark.asyncio
async def test_cache_duration_overrides_ttl(patron):
    nonce = "bold-hawk-42"
    ex = FakeExchange(candidates=[
        {"id": "e1", "_relay": PIN, **SIGNED,
         "_plaintext": _delimited(nonce=nonce, cache_duration="1 day")},
    ])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce=nonce)
    # The patron's stated consent window is the grant's lifetime.
    import json
    import time as _t
    held = json.loads(await rt.wallet.envelope(HOLDER, patron))
    tags = {t[0]: t[1] for t in held["grant"]["tags"]}
    assert r["expires_in_seconds"] == 86400
    assert abs(int(tags["expiration"]) - (_t.time() + 86400)) < 5


@pytest.mark.asyncio
async def test_reply_without_a_verified_signature_issues_no_grant(patron):
    # The grant attests the patron's verified signature; if the courier could
    # not surface one, there is nothing to attest and no grant is minted.
    nonce = "bold-hawk-42"
    ex = FakeExchange(candidates=[
        {"id": "e1", "_relay": PIN, "_sender_sig": "", "_sender_event_id": "",
         "_plaintext": _delimited(nonce=nonce)},
    ])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce=nonce)
    assert r["success"] is False
    assert r["error_code"] == ErrorCode.PROOF_INVALID
    assert "grant" not in r
    assert await rt.wallet.envelope(HOLDER, patron) is None
    assert "no verifiable patron signature" in r["error"]


@pytest.mark.asyncio
async def test_match_clears_channel_state(patron):
    nonce = "bold-hawk-42"
    ex = FakeExchange(candidates=[{"id": "e1", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce=nonce)}])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    await tools["receive_npub_proof"](patron_npub=patron, nonce=nonce)
    key = (patron, _proof_state(HOLDER))
    # one-time-use cleanup removed the nonce/pin state
    assert key not in ex._pending_nonces
    assert key not in ex._pinned_relays
    # F23: closed through close_channel, which also deletes the vault copy
    assert ex.closed == [key]


@pytest.mark.asyncio
async def test_a_challenge_sent_before_a_revocation_cannot_prove(patron):
    """F23: the reply to a challenge raised before forget_credentials mints
    nothing, however late it is collected, and the channel is closed."""
    nonce = "bold-hawk-42"
    ex = FakeExchange(candidates=[{"id": "e1", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce=nonce)}])
    rt, revocations = _runtime_with_exchange(ex)
    revocations.revoked_before = AsyncMock(return_value=int(time.time()) + 5)  # revoked after it opened
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce=nonce)

    assert r["success"] is False
    assert r["error_code"] == ErrorCode.PROOF_CHALLENGE_REVOKED
    assert ex.fetched == 0 and ex.popped == []
    assert ex.closed == [(patron, _proof_state(HOLDER))]
    assert await rt.wallet.envelope(HOLDER, patron) is None


@pytest.mark.asyncio
async def test_a_challenge_sent_after_a_revocation_proves(patron):
    nonce = "bold-hawk-42"
    ex = FakeExchange(candidates=[{"id": "e1", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce=nonce)}])
    rt, revocations = _runtime_with_exchange(ex)
    revocations.revoked_before = AsyncMock(return_value=int(time.time()) - 60)
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce=nonce)
    assert r["success"] is True


@pytest.mark.asyncio
async def test_an_unanswered_revocation_check_collects_nothing(patron):
    nonce = "bold-hawk-42"
    ex = FakeExchange(candidates=[{"id": "e1", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce=nonce)}])
    rt, revocations = _runtime_with_exchange(ex)
    revocations.revoked_before = AsyncMock(side_effect=RuntimeError("neon asleep"))
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce=nonce)
    assert r["error_code"] == ErrorCode.PROOF_REVOCATIONS_UNAVAILABLE
    assert ex.fetched == 0 and ex.closed == []
    assert "neon" not in r["error"]


# ── request_npub_proof ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_request_sends_challenge_and_returns_token(patron):
    ex = FakeExchange(candidates=[])  # nothing stale to purge
    rt = OperatorRuntime(tool_registry={}, service_name="Test Operator",
                         holder_auth_url="https://op.example")
    rt._courier = SimpleNamespace(
        _exchange=ex,
        open_channel=AsyncMock(return_value={
            "success": True, "nonce": "bold-hawk-42", "rendezvous_relay": PIN,
            "courier_url": LINK,
        }),
    )
    rt.store_patron_session = AsyncMock()
    tools = _register(rt)

    r = await tools["request_npub_proof"](patron_npub=patron)
    assert r["success"] is True
    assert r["nonce"] == "bold-hawk-42"
    assert r["rendezvous_relay"] == PIN
    assert r["courier_url"] == LINK
    assert PIN in r["message"]
    assert f"Or give the user this link to read and answer it in their browser: {LINK}" in r["message"]
    # opened the channel on the proof service
    assert rt._courier.open_channel.await_args.args[0] == "npub_ownership"
    # bound to the holder that asked, so only it may collect the reply
    assert rt._courier.open_channel.await_args.kwargs["bound_to"] == HOLDER
    # on that holder's own channel, apart from any other holder's request
    assert rt._courier.open_channel.await_args.kwargs["channel"] == _proof_channel(HOLDER)
    # the kind-1059 wrap is marked so a watch can filter Allow Access only
    assert rt._courier.open_channel.await_args.kwargs["outer_tags"] == [["t", "dpyc-approval"]]


@pytest.mark.asyncio
async def test_request_greeting_includes_request_timestamp(patron):
    # Issue #120: the proof-request preamble (the greeting the courier places
    # directly above the @@@ fields) must carry the request's date/time so the
    # patron sees when the challenge was raised. Kept to one terse line.
    ex = FakeExchange(candidates=[])
    rt = OperatorRuntime(tool_registry={}, service_name="Test Operator",
                         holder_auth_url="https://op.example")
    rt._courier = SimpleNamespace(
        _exchange=ex,
        open_channel=AsyncMock(return_value={
            "success": True, "nonce": "bold-hawk-42", "rendezvous_relay": PIN,
        }),
    )
    rt.store_patron_session = AsyncMock()
    tools = _register(rt)

    r = await tools["request_npub_proof"](patron_npub=patron)
    assert r["success"] is True
    assert "courier_url" not in r
    assert "Or give the user this link" not in r["message"]

    greeting = rt._courier.open_channel.await_args.kwargs["greeting"]
    assert "Requested:" in greeting
    # A UTC date/time stamp of the shape YYYY-MM-DD HH:MM UTC.
    import re
    assert re.search(r"Requested: \d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC", greeting)


@pytest.mark.asyncio
async def test_request_propagates_open_channel_failure(patron):
    ex = FakeExchange(candidates=[])
    rt = OperatorRuntime(tool_registry={}, service_name="Test",
                         holder_auth_url="https://op.example")
    rt._courier = SimpleNamespace(
        _exchange=ex,
        open_channel=AsyncMock(return_value={"success": False, "error": "relay down"}),
    )
    rt.store_patron_session = AsyncMock()
    tools = _register(rt)

    r = await tools["request_npub_proof"](patron_npub=patron)
    assert r["success"] is False and r["error"] == "relay down"


@pytest.mark.asyncio
async def test_a_proof_channel_opened_moments_ago_is_not_replaced(patron):
    """F22: an open request is never purged; a caller it is not bound to is
    refused by open_channel, and the purge never runs."""
    from tollbooth.nostr_credentials import CourierChannelBusy, OpenRequest

    ex = FakeExchange(candidates=[])
    now = time.time()
    ex.open_req = OpenRequest(
        nonce="bold-hawk-42", rendezvous_relay=PIN, expiry=now + 3500,
        opened_at=now - 100, bound_to="someone-else",
    )
    rt = OperatorRuntime(tool_registry={}, service_name="Test",
                         holder_auth_url="https://op.example")
    rt._courier = SimpleNamespace(
        _exchange=ex, open_channel=AsyncMock(side_effect=CourierChannelBusy(500)),
    )
    rt.store_patron_session = AsyncMock()
    tools = _register(rt)

    r = await tools["request_npub_proof"](patron_npub=patron)
    assert r["error_code"] == "courier_channel_busy"
    assert r["retry_after_seconds"] == 500
    assert "bold-hawk-42" not in r["error"]
    assert ex.fetched == 0


@pytest.mark.asyncio
async def test_a_proof_request_still_open_comes_back_with_its_own_nonce(patron):
    """The holder that opened the request gets its nonce back, no new DM, no purge."""
    from tollbooth.nostr_credentials import OpenRequest

    ex = FakeExchange(candidates=[
        {"id": "reply", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce="bold-hawk-42")},
    ])
    now = time.time()
    ex.open_req = OpenRequest(
        nonce="bold-hawk-42", rendezvous_relay=PIN, expiry=now + 3500,
        opened_at=now - 227, bound_to=HOLDER,
    )
    until = int(now - 227 + 600)
    rt = OperatorRuntime(tool_registry={}, service_name="Test",
                         holder_auth_url="https://op.example")
    rt._courier = SimpleNamespace(
        _exchange=ex,
        open_channel=AsyncMock(return_value={
            "success": True, "nonce": "bold-hawk-42", "rendezvous_relay": PIN,
            "request_still_open": True, "welcome_dm_sent": False,
            "answerable_until": until,
            "courier_url": LINK,
        }),
    )
    tools = _register(rt)

    r = await tools["request_npub_proof"](patron_npub=patron)

    assert r["success"] is True
    assert r["nonce"] == "bold-hawk-42"
    assert r["request_still_open"] is True
    assert r["rendezvous_relay"] == PIN
    assert r["answerable_until"] == until
    assert r["courier_url"] == LINK
    assert "No new DM was sent" in r["message"]
    assert "receive_npub_proof" in r["message"]
    assert f"Or give the user this link to read and answer it in their browser: {LINK}" in r["message"]
    assert ex.fetched == 0 and ex.popped == []


# ── check_proof_status ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_connection_that_is_no_holder_is_refused_before_draining(patron):
    ex = FakeExchange(candidates=[{"id": "e1", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce="n")}])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    with patch("tollbooth.holder_auth.current_holder", return_value=None):
        r = await tools["receive_npub_proof"](patron_npub=patron, nonce="n")
    assert r["success"] is False
    assert r["error_code"] == ErrorCode.PROOF_REQUIRED
    assert ex.popped == []  # the reply is still there for a holder to collect


@pytest.mark.asyncio
async def test_check_proof_status_signed_request_is_valid(patron):
    rt = OperatorRuntime(tool_registry={}, service_name="Test")
    tools = _register(rt)
    with patch("tollbooth.holder_auth.signed_npub", return_value=patron):
        r = await tools["check_proof_status"](patron_npub=patron)
    assert r["success"] is True and r["status"] == "valid"


@pytest.mark.asyncio
async def test_check_proof_status_reads_the_holders_wallet(patron):
    nonce = "bold-hawk-42"
    ex = FakeExchange(candidates=[{"id": "e1", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce=nonce)}])
    rt, revocations = _runtime_with_exchange(ex)
    tools = _register(rt)

    before = await tools["check_proof_status"](patron_npub=patron)
    assert before["status"] == "not_held"

    await tools["receive_npub_proof"](patron_npub=patron, nonce=nonce)
    held = await tools["check_proof_status"](patron_npub=patron)
    assert held["status"] == "valid" and held["expires_in_seconds"] > 0

    revocations.is_revoked = AsyncMock(return_value=True)
    assert (await tools["check_proof_status"](patron_npub=patron))["status"] == "revoked"


# ── event loop not blocked by the relay drain (to_thread follow-up) ────

@pytest.mark.asyncio
async def test_receive_drain_does_not_block_event_loop(patron):
    nonce = "bold-hawk-42"
    # Slow relay fetch: if it ran inline, a concurrent coroutine couldn't run
    # until it finished. With asyncio.to_thread the loop stays responsive.
    ex = FakeExchange(
        candidates=[{"id": "e1", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce=nonce)}],
        fetch_delay=0.25,
    )
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    progressed: list[float] = []

    async def _ticker():
        await asyncio.sleep(0.05)
        progressed.append(time.monotonic())

    start = time.monotonic()
    r, _ = await asyncio.gather(
        tools["receive_npub_proof"](patron_npub=patron, nonce=nonce),
        _ticker(),
    )
    assert r["success"] is True
    assert progressed, "ticker never ran"
    # tick landed during the 0.25s drain, not after it
    assert progressed[0] - start < 0.18, (
        f"event loop blocked: tick at {progressed[0] - start:.3f}s"
    )


@pytest.mark.asyncio
async def test_request_needs_a_holder_connection(patron):
    ex = FakeExchange(candidates=[])
    rt = OperatorRuntime(tool_registry={}, service_name="Test Operator",
                         holder_auth_url="https://op.example")
    rt._courier = SimpleNamespace(_exchange=ex, open_channel=AsyncMock())
    tools = _register(rt)
    with patch("tollbooth.holder_auth.current_holder", return_value=None):
        r = await tools["request_npub_proof"](patron_npub=patron)
    assert r["success"] is False
    rt._courier.open_channel.assert_not_awaited()


@pytest.mark.asyncio
async def test_receive_collects_only_on_the_requesting_holder(patron):
    ex = FakeExchange(candidates=[])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)
    await tools["receive_npub_proof"](patron_npub=patron, nonce="bold-hawk-42")
    assert ex.resolved_for == HOLDER


# ── Two holders proving one npub at once ──────────────────────────────
# A background scheduler and the human logging in both ask the same npub for
# proof. Each holder has its own channel, and neither may take, reject or
# purge the other's reply.

OTHER = "h2"


def _open(ex, patron, holder, nonce, agent=None):
    state = _proof_state(holder)
    ex._pending_nonces[(patron, state)] = (nonce, time.time() + 600)
    if agent is not None:
        ex._ephemeral_agents[(patron, state)] = agent


@pytest.mark.asyncio
async def test_a_reply_to_another_holders_request_is_left_for_it(patron):
    ours, theirs = "bold-hawk-42", "calm-fox-7"
    ex = FakeExchange(candidates=[
        {"id": "theirs", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce=theirs)},
        {"id": "ours", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce=ours)},
    ])
    _open(ex, patron, OTHER, theirs)
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce=ours)

    assert r["success"] is True
    assert ("theirs", True) not in ex.popped and ("theirs", False) not in ex.popped
    assert ex.popped == [("ours", False)]
    # the other holder's channel is still open for its own collect
    assert (patron, _proof_state(OTHER)) in ex._pending_nonces


@pytest.mark.asyncio
async def test_a_reply_addressed_to_another_channels_key_is_left_for_it(patron):
    ours = "bold-hawk-42"
    their_agent = PrivateKey()
    ex = FakeExchange(candidates=[
        # Undecryptable with our key: it is addressed to the other channel's.
        {"id": "theirs", "_relay": PIN, **SIGNED, "_undecryptable": True,
         "tags": [["p", their_agent.public_key.hex()]]},
        {"id": "ours", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce=ours)},
    ])
    _open(ex, patron, OTHER, "calm-fox-7", agent=their_agent)
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    r = await tools["receive_npub_proof"](patron_npub=patron, nonce=ours)

    assert r["success"] is True
    assert [p for p in ex.popped if p[0] == "theirs"] == []


@pytest.mark.asyncio
async def test_a_stale_reply_with_no_open_channel_is_still_rejected(patron):
    ours = "bold-hawk-42"
    ex = FakeExchange(candidates=[
        {"id": "stale", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce="old-owl-1")},
        {"id": "ours", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce=ours)},
    ])
    rt, _ = _runtime_with_exchange(ex)
    tools = _register(rt)

    await tools["receive_npub_proof"](patron_npub=patron, nonce=ours)

    assert ("stale", True) in ex.popped


@pytest.mark.asyncio
async def test_a_new_request_does_not_purge_another_holders_reply(patron):
    ex = FakeExchange(candidates=[
        {"id": "theirs", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce="calm-fox-7")},
        {"id": "stale", "_relay": PIN, **SIGNED, "_plaintext": _delimited(nonce="old-owl-1")},
    ])
    _open(ex, patron, OTHER, "calm-fox-7")
    asked: list = []

    async def reopen(npub, state):
        asked.append((npub, state))

    ex.open_request = reopen
    rt = OperatorRuntime(tool_registry={}, service_name="Test Operator",
                         holder_auth_url="https://op.example")
    rt._courier = SimpleNamespace(
        _exchange=ex,
        open_channel=AsyncMock(return_value={
            "success": True, "nonce": "bold-hawk-42", "rendezvous_relay": PIN,
        }),
    )
    tools = _register(rt)

    r = await tools["request_npub_proof"](patron_npub=patron)

    assert r["success"] is True
    assert ex.popped == [("stale", False)]
    # the open-request check is this holder's own, never the other holder's
    assert asked == [(patron, _proof_state(HOLDER))]
