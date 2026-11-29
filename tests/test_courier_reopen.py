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

import pytest
from pynostr.key import PrivateKey

from tests.test_credential_vault_backend import InMemoryVault
from tests.test_nostr_credentials import _make_nip04_event
from tests.test_proof_tools_characterization import _register, _runtime_with_exchange
from tollbooth.constants import ErrorCode
from tollbooth.credential_templates import CredentialTemplate, FieldSpec
from tollbooth.nostr_credentials import NostrCredentialExchange
from tollbooth.secure_courier import SecureCourierService
from tollbooth.tools.proof import PROOF_SERVICE, _proof_state

RELAY = "wss://relay.pinned"
HOLDER = "h1"
#: 12:04:00 to 12:07:47.
BETWEEN_THE_REQUESTS = 227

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


@pytest.mark.asyncio
async def test_task_booth_double_request_today_strands_the_first_nonce(operator, patron):
    """Characterization: the second request mints a new nonce, so a collect
    with the first is refused before anything is read."""
    relay = Relay()
    rt, ex = _proof_runtime(operator, InMemoryVault())
    tools = _register(rt)
    npub = patron.public_key.bech32()
    state = _proof_state(HOLDER)

    with _stubbed(relay, ex):
        first = await tools["request_npub_proof"](patron_npub=npub)
        await _age(ex, npub, state, BETWEEN_THE_REQUESTS)
        second = await tools["request_npub_proof"](patron_npub=npub)

        reply = _make_nip04_event(
            patron, operator.public_key.hex(), {"confirm": "yes"}, nonce=first["nonce"],
        )
        with ex._lock:
            ex._received_events.append(reply)
        collected = await tools["receive_npub_proof"](patron_npub=npub, nonce=first["nonce"])

    assert first["success"] is True and second["success"] is True
    assert second["nonce"] != first["nonce"]
    assert len(relay.dms) == 2
    assert collected["error_code"] == ErrorCode.COURIER_NONCE_MISMATCH
    assert collected["popped_dms"] == 0
    assert reply["id"] not in ex._consumed_ids


@pytest.mark.asyncio
async def test_a_process_holding_an_older_nonce_refuses_the_current_one(operator, patron):
    """Characterization: process A remembers nonce 1; process B opened nonce 2
    after nonce 1's request lapsed. A refuses nonce 2 without asking the vault."""
    relay = Relay()
    vault = InMemoryVault()
    a, b = _exchange(operator, vault), _exchange(operator, vault)
    npub = patron.public_key.bech32()

    with _stubbed(relay, a, b):
        first = await a.open_channel("x", greeting="Hi", recipient_npub=npub)
        await _age(a, npub, "x", 11 * 60)
        second = await b.open_channel("x", greeting="Hi", recipient_npub=npub)

        assert second["nonce"] != first["nonce"]
        assert (await a._vault_fetch("__pending__x", npub))["nonce"] == second["nonce"]
        assert await a._resolve_pinned_record(npub, "x", second["nonce"]) == (
            None, ErrorCode.COURIER_NONCE_MISMATCH,
        )
