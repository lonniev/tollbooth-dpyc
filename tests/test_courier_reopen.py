"""A second request while a courier channel is open, and a process that missed it.

Task Booth, 2026-11-29 (times ET): ``request_npub_proof`` for one patron at
12:04, again on the same connection at 12:07, then ``receive_npub_proof`` at
12:13 with the first request's nonce. The second request had already replaced
the first channel's nonce, so every collect was refused with
``courier_nonce_mismatch`` before a single DM was read, though the patron's
signed reply sat on the pinned relay.

These tests drive a real ``NostrCredentialExchange`` (relay I/O stubbed at the
socket seam) through the real proof tools, with an in-memory credential vault
standing in for Neon, so two exchanges sharing one vault behave as two server
processes do.
"""

from __future__ import annotations

from unittest.mock import patch
from urllib.parse import parse_qs

import pytest
from pynostr.key import PrivateKey

from tests.test_credential_vault_backend import InMemoryVault
from tests.test_nostr_credentials import _make_nip04_event
from tests.test_proof_tools_characterization import _register, _runtime_with_exchange
from tollbooth.constants import ErrorCode
from tollbooth.credential_templates import CredentialTemplate, FieldSpec
from tollbooth.nostr_credentials import DM_EXPIRES_IN, CourierChannelBusy, NostrCredentialExchange
from tollbooth.secure_courier import SecureCourierService
from tollbooth.tools.proof import PROOF_SERVICE, _proof_state

RELAY = "wss://relay.pinned"
HOLDER = "h1"
#: 12:04:00 to 12:07:47.
BETWEEN_THE_REQUESTS = 227


def _hints(url: str) -> dict[str, str]:
    """The courier_url fragment, as the Courier page reads it."""
    return {k: v[0] for k, v in parse_qs(url.split("#", 1)[1], keep_blank_values=True).items()}


PROOF = CredentialTemplate(
    service=PROOF_SERVICE,
    version=1,
    fields={"confirm": FieldSpec(required=True, sensitive=False, description="Any text")},
    description="Npub ownership",
    kind="approval",
)
CREDENTIALS = CredentialTemplate(
    service="x",
    version=1,
    fields={"api_key": FieldSpec(required=True, sensitive=True)},
    description="X credentials",
)


@pytest.fixture(autouse=True)
def _a_holder_connection():
    with patch("tollbooth.holder_auth.current_holder", return_value=HOLDER):
        yield


class Relay:
    """The socket seam: what was published, and what the relay holds for us."""

    def __init__(self) -> None:
        self.dms: list[tuple[str, str]] = []

    def stub(self, ex: NostrCredentialExchange):
        def send_dm(recipient_npub, message, **_kw):
            self.dms.append((recipient_npub, message))
            return True

        return [
            patch.object(ex, "_start_subscription"),
            patch.object(ex, "_relay_serves_dm_reads", return_value=(True, "")),
            patch.object(ex, "_fetch_dms_from_relays"),
            patch.object(ex, "_request_deletion"),
            patch.object(ex, "send_dm", side_effect=send_dm),
        ]


def _stubbed(relay: Relay, *exchanges: NostrCredentialExchange):
    from contextlib import ExitStack

    stack = ExitStack()
    for ex in exchanges:
        for p in relay.stub(ex):
            stack.enter_context(p)
    return stack


def _exchange(operator: PrivateKey, vault: InMemoryVault) -> NostrCredentialExchange:
    return NostrCredentialExchange(
        nsec=operator.nsec, relays=[RELAY],
        templates={PROOF_SERVICE: PROOF, "x": CREDENTIALS},
        credential_vault=vault,
    )


async def _age(ex: NostrCredentialExchange, npub: str, state: str, seconds: float) -> None:
    """Let *seconds* pass for one channel, in this process and in the vault."""
    key = (npub, state)
    if key in ex._pending_nonces:
        nonce, expiry = ex._pending_nonces[key]
        ex._pending_nonces[key] = (nonce, expiry - seconds)
    blob = await ex._vault_fetch(f"__pending__{state}", npub)
    if blob is not None:
        blob["expiry"] = float(blob["expiry"]) - seconds
        await ex._vault_store(f"__pending__{state}", npub, blob)


def _proof_runtime(operator: PrivateKey, vault: InMemoryVault):
    courier = SecureCourierService(
        operator_nsec=operator.nsec, relays=[RELAY],
        templates={PROOF_SERVICE: PROOF}, credential_vault=vault,
    )
    rt, _ = _runtime_with_exchange(courier._exchange)
    rt._courier = courier
    return rt, courier._exchange


@pytest.fixture
def operator() -> PrivateKey:
    return PrivateKey()


@pytest.fixture
def patron() -> PrivateKey:
    return PrivateKey()


async def _reply(ex: NostrCredentialExchange, patron: PrivateKey, operator: PrivateKey, nonce: str) -> dict:
    """The patron's signed answer to the request with *nonce*, now on the pinned relay."""
    reply = _make_nip04_event(patron, operator.public_key.hex(), {"confirm": "yes"}, nonce=nonce)
    with ex._lock:
        ex._received_events.append(reply)
    return reply


@pytest.mark.asyncio
async def test_task_booth_double_request_collects_with_the_first_nonce(operator, patron):
    """12:04 request, 12:07 request, reply to the 12:04 DM, collect with its
    nonce: the second request hands back the first nonce and sends no DM, so
    the collect succeeds."""
    relay = Relay()
    rt, ex = _proof_runtime(operator, InMemoryVault())
    tools = _register(rt)
    npub = patron.public_key.bech32()
    state = _proof_state(HOLDER)

    with _stubbed(relay, ex):
        first = await tools["request_npub_proof"](patron_npub=npub)
        await _age(ex, npub, state, BETWEEN_THE_REQUESTS)
        second = await tools["request_npub_proof"](patron_npub=npub)
        challenges = len(relay.dms)
        reply = await _reply(ex, patron, operator, first["nonce"])
        collected = await tools["receive_npub_proof"](patron_npub=npub, nonce=first["nonce"])

    assert first["success"] is True and "request_still_open" not in first
    assert second["success"] is True
    assert second["nonce"] == first["nonce"]
    assert second["request_still_open"] is True
    assert second["rendezvous_relay"] == first["rendezvous_relay"] == RELAY
    assert "No new DM was sent" in second["message"]
    # Both responses carry the same request's link. The test ages the stored
    # expiry to stand in for elapsed time, which also slides the derived
    # opened_at, so ``exp`` (``answerable_until``) is earlier on the second
    # link; the other hints stay the same. In production the expiry is fixed,
    # and so is the link.
    assert first["courier_url"].startswith("https://")
    first_hints, second_hints = _hints(first["courier_url"]), _hints(second["courier_url"])
    for key in ("v", "relay", "nonce", "op", "to", "svc"):
        assert first_hints[key] == second_hints[key]
    assert second_hints["nonce"] == first["nonce"]
    assert second_hints["relay"] == RELAY
    assert second_hints["svc"] == PROOF_SERVICE
    assert int(second_hints["exp"]) == second["answerable_until"]
    assert f"Or give the user this link to read and answer it in their browser: {first['courier_url']}" in first["message"]
    assert second["courier_url"] in second["message"]
    assert challenges == 1, "the second request must not DM the patron again"
    assert collected["success"] is True
    assert collected["proven_npub"] == npub
    assert reply["id"] in ex._consumed_ids
    assert await rt.wallet.envelope(HOLDER, npub)


@pytest.mark.asyncio
async def test_a_reply_already_waiting_survives_the_second_request(operator, patron):
    """The patron answered at 12:06; the 12:07 request must not purge that
    reply as a stale DM."""
    relay = Relay()
    rt, ex = _proof_runtime(operator, InMemoryVault())
    tools = _register(rt)
    npub = patron.public_key.bech32()

    with _stubbed(relay, ex):
        first = await tools["request_npub_proof"](patron_npub=npub)
        await _age(ex, npub, _proof_state(HOLDER), 120)
        reply = await _reply(ex, patron, operator, first["nonce"])
        await _age(ex, npub, _proof_state(HOLDER), BETWEEN_THE_REQUESTS - 120)
        second = await tools["request_npub_proof"](patron_npub=npub)
        assert reply["id"] not in ex._consumed_ids
        collected = await tools["receive_npub_proof"](patron_npub=npub, nonce=second["nonce"])

    assert second["nonce"] == first["nonce"]
    assert collected["success"] is True


@pytest.mark.asyncio
async def test_a_request_past_its_dm_lifetime_is_replaced_by_a_fresh_one(operator, patron):
    """Once the open request's DM has left the relays it can no longer be
    answered, so a new request opens a fresh channel and DMs the patron again."""
    relay = Relay()
    rt, ex = _proof_runtime(operator, InMemoryVault())
    tools = _register(rt)
    npub = patron.public_key.bech32()

    with _stubbed(relay, ex):
        first = await tools["request_npub_proof"](patron_npub=npub)
        await _age(ex, npub, _proof_state(HOLDER), DM_EXPIRES_IN + 1)
        second = await tools["request_npub_proof"](patron_npub=npub)

    assert second["success"] is True and "request_still_open" not in second
    assert second["nonce"] != first["nonce"]
    assert len(relay.dms) == 2


@pytest.mark.asyncio
async def test_a_collected_request_is_not_handed_back(operator, patron):
    """A request whose reply was collected is closed; the next one is fresh."""
    relay = Relay()
    rt, ex = _proof_runtime(operator, InMemoryVault())
    tools = _register(rt)
    npub = patron.public_key.bech32()

    with _stubbed(relay, ex):
        first = await tools["request_npub_proof"](patron_npub=npub)
        await _reply(ex, patron, operator, first["nonce"])
        assert (await tools["receive_npub_proof"](patron_npub=npub, nonce=first["nonce"]))["success"]
        before = len(relay.dms)
        second = await tools["request_npub_proof"](patron_npub=npub)

    assert second["nonce"] != first["nonce"] and "request_still_open" not in second
    assert len(relay.dms) == before + 1


@pytest.mark.asyncio
async def test_another_process_hands_back_the_open_request(operator, patron):
    """The 12:07 request lands on a process that never saw the 12:04 one: the
    vault's record is the open request, and the collect on either process works."""
    relay = Relay()
    vault = InMemoryVault()
    a, b = _exchange(operator, vault), _exchange(operator, vault)
    npub = patron.public_key.bech32()

    with _stubbed(relay, a, b):
        first = await a.open_channel("x", greeting="Hi", recipient_npub=npub, bound_to=HOLDER)
        await _age(a, npub, "x", BETWEEN_THE_REQUESTS)
        second = await b.open_channel("x", greeting="Hi", recipient_npub=npub, bound_to=HOLDER)

        assert second["request_still_open"] is True
        assert second["nonce"] == first["nonce"]
        assert second["courier_url"].startswith("https://")
        assert len(relay.dms) == 1
        assert await b._resolve_pinned_record(npub, "x", first["nonce"], bound_to=HOLDER) == (RELAY, None)


@pytest.mark.asyncio
async def test_an_unbound_channel_is_not_handed_to_whoever_asks(operator, patron):
    """Anyone may ask for an unbound channel (a credential channel), so its
    nonce is never handed back: the second ask is refused until the open
    request can no longer be answered, and the open request stands."""
    relay = Relay()
    ex = _exchange(operator, InMemoryVault())
    npub = patron.public_key.bech32()

    with _stubbed(relay, ex):
        first = await ex.open_channel("x", greeting="Hi", recipient_npub=npub)
        await _age(ex, npub, "x", BETWEEN_THE_REQUESTS)
        with pytest.raises(CourierChannelBusy) as busy:
            await ex.open_channel("x", greeting="Hi", recipient_npub=npub)

    assert busy.value.retry_after == pytest.approx(DM_EXPIRES_IN - BETWEEN_THE_REQUESTS, abs=2)
    assert first["nonce"] not in str(busy.value)
    assert ex._pending_nonces[(npub, "x")][0] == first["nonce"]
    assert len(relay.dms) == 1


@pytest.mark.asyncio
async def test_a_request_bound_to_another_connection_is_not_handed_over(operator, patron):
    """Only the connection a request is bound to gets its nonce back."""
    relay = Relay()
    ex = _exchange(operator, InMemoryVault())
    npub = patron.public_key.bech32()

    with _stubbed(relay, ex):
        first = await ex.open_channel("x", greeting="Hi", recipient_npub=npub, bound_to="h1")
        with pytest.raises(CourierChannelBusy) as busy:
            await ex.open_channel("x", greeting="Hi", recipient_npub=npub, bound_to="h2")

    assert first["nonce"] not in str(busy.value)
    assert ex._bound_to[(npub, "x")] == "h1"


@pytest.mark.asyncio
async def test_a_process_holding_an_older_nonce_accepts_the_current_one(operator, patron):
    """Process A remembers nonce 1; process B opened nonce 2 after nonce 1's
    request lapsed. A asks the vault before refusing, and adopts nonce 2."""
    relay = Relay()
    vault = InMemoryVault()
    a, b = _exchange(operator, vault), _exchange(operator, vault)
    npub = patron.public_key.bech32()

    with _stubbed(relay, a, b):
        first = await a.open_channel("x", greeting="Hi", recipient_npub=npub)
        await _age(a, npub, "x", DM_EXPIRES_IN + 60)
        second = await b.open_channel("x", greeting="Hi", recipient_npub=npub)

        assert second["nonce"] != first["nonce"]
        assert a._pending_nonces[(npub, "x")][0] == first["nonce"]
        assert await a._resolve_pinned_record(npub, "x", second["nonce"]) == (RELAY, None)
        assert a._pending_nonces[(npub, "x")][0] == second["nonce"]


@pytest.mark.asyncio
async def test_a_stale_process_asked_for_an_unissued_nonce_keeps_the_newer_request(operator, patron):
    """Process A remembers a request that has expired; process B has since
    opened a fresh one. A is asked for a nonce nobody issued and finds its own
    record expired, but the vault now holds B's fresh request, which A must
    leave alone: A only forgets the record it created."""
    relay = Relay()
    vault = InMemoryVault()
    a, b = _exchange(operator, vault), _exchange(operator, vault)
    npub = patron.public_key.bech32()

    with _stubbed(relay, a, b):
        await a.open_channel("x", greeting="Hi", recipient_npub=npub)
        await _age(a, npub, "x", DM_EXPIRES_IN + 60)
        second = await b.open_channel("x", greeting="Hi", recipient_npub=npub)

        assert await a._resolve_pinned_record(npub, "x", "wrong-guess-1") == (
            None, ErrorCode.COURIER_TOKEN_EXPIRED,
        )
        assert (npub, "x") not in a._pending_nonces  # A drops its own lapsed record
        assert (await b._vault_fetch("__pending__x", npub))["nonce"] == second["nonce"]
        # and B's fresh request is still collectable
        assert await b._resolve_pinned_record(npub, "x", second["nonce"]) == (RELAY, None)


@pytest.mark.asyncio
async def test_an_expired_request_nobody_replaced_is_still_removed_from_the_vault(operator, patron):
    """The conditional delete still cleans up: when the vault holds the same
    expired request, it goes."""
    relay = Relay()
    vault = InMemoryVault()
    ex = _exchange(operator, vault)
    npub = patron.public_key.bech32()

    with _stubbed(relay, ex):
        first = await ex.open_channel("x", greeting="Hi", recipient_npub=npub)
        await _age(ex, npub, "x", DM_EXPIRES_IN + 60)
        assert await ex._resolve_pinned_record(npub, "x", first["nonce"]) == (
            None, ErrorCode.COURIER_TOKEN_EXPIRED,
        )
        assert await ex._vault_fetch("__pending__x", npub) is None


@pytest.mark.asyncio
async def test_a_cold_process_does_not_delete_a_newer_request_it_never_saw(operator, patron):
    """A cold process reads an expired record from the vault; before it deletes,
    another process replaces it. Modelled by a vault whose record changes
    between the read and the delete."""
    relay = Relay()
    vault = InMemoryVault()
    a, b = _exchange(operator, vault), _exchange(operator, vault)
    npub = patron.public_key.bech32()

    with _stubbed(relay, a, b):
        first = await a.open_channel("x", greeting="Hi", recipient_npub=npub)
        await _age(a, npub, "x", DM_EXPIRES_IN + 60)
        cold = _exchange(operator, vault)  # no memory of the channel
        original_fetch = cold._vault_fetch
        reads = {"n": 0}
        second: dict = {}

        async def fetch_then_replace(service, who):
            blob = await original_fetch(service, who)
            reads["n"] += 1
            if reads["n"] == 1:
                second.update(await b.open_channel("x", greeting="Hi", recipient_npub=npub))
            return blob

        cold._vault_fetch = fetch_then_replace  # type: ignore[method-assign]
        assert await cold._resolve_pinned_record(npub, "x", "whatever-1") == (
            None, ErrorCode.COURIER_TOKEN_EXPIRED,
        )
        assert second["nonce"] != first["nonce"]
        kept = await b._vault_fetch("__pending__x", npub)
        assert kept is not None and kept["nonce"] == second["nonce"]


@pytest.mark.asyncio
async def test_a_stale_expired_record_does_not_delete_the_current_one(operator, patron):
    """A remembers a channel whose nonce has expired; B opened the current one.
    Collecting with the current nonce on A must not treat it as expired and
    delete B's record from the vault."""
    relay = Relay()
    vault = InMemoryVault()
    a, b = _exchange(operator, vault), _exchange(operator, vault)
    npub = patron.public_key.bech32()

    with _stubbed(relay, a, b):
        await a.open_channel("x", greeting="Hi", recipient_npub=npub)
        await _age(a, npub, "x", a._freshness_window + 1)
        second = await b.open_channel("x", greeting="Hi", recipient_npub=npub)

        assert await a._resolve_pinned_record(npub, "x", second["nonce"]) == (RELAY, None)
        assert (await b._vault_fetch("__pending__x", npub))["nonce"] == second["nonce"]
