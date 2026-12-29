"""Characterization net for the registered purchase_credits / check_payment tools.

Pins what the two tool closures in ``tollbooth.tools.credits.register`` do today
(the certify-up step, the Authority-is-broke situation, the direct mode, the
settle + thank-you DM, and idempotent re-checks) before their bodies move into
reusable functions that the L402 top-up route shares. BTCPay is faked at the
HTTP boundary (``tests.fake_btcpay``); the ledger is a real ``LedgerCache`` over
an in-memory CAS vault. No network, no invoices, no sats.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pynostr.key import PrivateKey  # type: ignore[import-untyped]

from tests.fake_btcpay import FakeBTCPayStore, memory_cache
from tests.test_credit_tools import _TEST_AUTHORITY_NPUB, _test_certificate
from tollbooth.authority_client import AuthorityCertifyError
from tollbooth.constants import ErrorCode
from tollbooth.pricing_model import Expiry
from tollbooth.runtime import OperatorRuntime, register_standard_tools

os.environ.setdefault(
    "TOLLBOOTH_NOSTR_OPERATOR_NSEC",
    "nsec1test000000000000000000000000000000000000000000000000000000",
)

PATRON = PrivateKey().public_key.bech32()
OP = PrivateKey().public_key.bech32()


def _runtime(store: FakeBTCPayStore, *, mode: str = "certified", ttl_days: int | None = 30):
    rt = OperatorRuntime(tool_registry={}, purchase_mode=mode, service_name="Test Op")
    rt._operator_npub = OP
    rt._cashier = store.client()
    rt._ledger_cache = memory_cache()
    rt.require_caller_or_peer = AsyncMock(return_value=None)  # proof passes
    rt.resolve_expiry = AsyncMock(
        return_value=Expiry("days", ttl_days) if ttl_days else Expiry("never"))
    exchange = SimpleNamespace(send_dm=MagicMock(), has_recent_tagged_dm=MagicMock(return_value=False))
    rt.courier = AsyncMock(return_value=SimpleNamespace(_exchange=exchange))
    return rt, exchange


def _certifier(result=None, error=None):
    certifier = MagicMock()
    certifier.certify_credits = AsyncMock(return_value=result, side_effect=error)
    return certifier


def _tools(rt) -> dict:
    tools: dict = {}

    def fake_slug_tool(_mcp, _slug, _identify):
        def deco(fn):
            tools[fn.__name__] = fn
            return fn
        return deco

    with patch("tollbooth.slug_tools.make_slug_tool", side_effect=fake_slug_tool):
        register_standard_tools(MagicMock(), "test", rt, service_name="Test Op")
    return tools


@pytest.fixture(autouse=True)
def _fresh_jti():
    from tollbooth.certificate import reset_jti_store
    reset_jti_store()
    yield
    reset_jti_store()


@pytest.mark.asyncio
async def test_certified_purchase_certifies_up_then_invoices_and_records_pending():
    store = FakeBTCPayStore()
    rt, _ = _runtime(store)
    cert = _test_certificate(net_sats=1000, amount_sats=1000)
    certifier = _certifier({"certificate": cert})
    rt._certifier = AsyncMock(return_value=(certifier, {"npub": _TEST_AUTHORITY_NPUB, "name": "A"}))

    r = await _tools(rt)["purchase_credits"](PATRON, 1000)

    assert r["success"] is True
    certifier.certify_credits.assert_awaited_once_with(1000)
    inv = store.invoices[r["invoice_id"]]
    assert inv["metadata"]["user_id"] == PATRON
    assert inv["metadata"]["certificate_jti"] == r["certificate_jti"]
    assert r["lightning_invoice"] == store.bolt11s[r["invoice_id"]]
    assert r["tranche_lifetime_seconds"] == 30 * 86400
    ledger = await rt._ledger_cache.get_fresh(PATRON)
    assert ledger.pending_invoices == [r["invoice_id"]]


@pytest.mark.asyncio
async def test_direct_purchase_skips_the_certifier():
    store = FakeBTCPayStore()
    rt, _ = _runtime(store, mode="direct")
    rt._certifier = AsyncMock(side_effect=AssertionError("direct mode must not certify up"))

    r = await _tools(rt)["purchase_credits"](PATRON, 500)

    assert r["success"] is True
    assert store.invoices[r["invoice_id"]]["metadata"]["purpose"] == "direct_credit_purchase"
    assert "tranche_lifetime_seconds" not in r


@pytest.mark.asyncio
async def test_an_authority_out_of_certification_credit_is_a_be_patient_situation():
    store = FakeBTCPayStore()
    rt, _ = _runtime(store)
    err = AuthorityCertifyError("Insufficient balance: 0 sats")
    rt._certifier = AsyncMock(return_value=(_certifier(error=err), {"npub": "npub1auth", "name": "Prime"}))

    with patch("tollbooth.tools.credits._dun_self_low_cert_balance", new_callable=AsyncMock) as dun:
        dun.return_value = True
        r = await _tools(rt)["purchase_credits"](PATRON, 1000)

    assert r["success"] is False
    assert r["error_code"] == ErrorCode.AUTHORITY_INSUFFICIENT_BALANCE
    assert "(Prime)" in r["error"]
    assert "The operator has been notified to refill it." in r["error"]
    assert r["authority_npub"] == "npub1auth"
    dun.assert_called_once()
    assert dun.call_args.kwargs["patron_npub"] == PATRON
    assert dun.call_args.kwargs["amount_sats"] == 1000
    assert store.created() == 0


@pytest.mark.asyncio
async def test_no_courier_does_not_claim_the_operator_was_notified():
    store = FakeBTCPayStore()
    rt, _ = _runtime(store)
    rt.courier = AsyncMock(return_value=None)
    err = AuthorityCertifyError("Insufficient balance: 0 sats")
    rt._certifier = AsyncMock(return_value=(_certifier(error=err), {"npub": "npub1auth", "name": "Prime"}))

    r = await _tools(rt)["purchase_credits"](PATRON, 1000)

    assert r["error_code"] == ErrorCode.AUTHORITY_INSUFFICIENT_BALANCE
    assert "notified" not in r["error"]
    assert "The operator needs to refill it." in r["error"]
    assert "exhausted" in r["error"]


@pytest.mark.asyncio
async def test_a_failed_notice_does_not_claim_the_operator_was_notified():
    store = FakeBTCPayStore()
    rt, _ = _runtime(store)
    err = AuthorityCertifyError("Insufficient balance: 0 sats")
    rt._certifier = AsyncMock(return_value=(_certifier(error=err), {"npub": "npub1auth", "name": "Prime"}))

    with patch("tollbooth.tools.credits._dun_self_low_cert_balance", new_callable=AsyncMock) as dun:
        dun.return_value = False
        r = await _tools(rt)["purchase_credits"](PATRON, 1000)

    assert "notified" not in r["error"]
    assert "The operator needs to refill it." in r["error"]


@pytest.mark.asyncio
async def test_other_certification_failures_are_reported_and_create_no_invoice():
    store = FakeBTCPayStore()
    rt, _ = _runtime(store)
    rt._certifier = AsyncMock(side_effect=RuntimeError("Oracle could not resolve"))

    r = await _tools(rt)["purchase_credits"](PATRON, 1000)

    assert r == {"success": False, "error": "Authority certification failed: Oracle could not resolve"}
    assert store.created() == 0


@pytest.mark.asyncio
async def test_check_payment_credits_once_and_thanks_once():
    store = FakeBTCPayStore()
    rt, exchange = _runtime(store, mode="direct")
    tools = _tools(rt)
    bought = await tools["purchase_credits"](PATRON, 700)
    store.settle(bought["invoice_id"])

    first = await tools["check_payment"](bought["invoice_id"], PATRON)
    again = await tools["check_payment"](bought["invoice_id"], PATRON)

    assert first["credits_granted"] == 700 and first["balance_api_sats"] == 700
    assert again["credits_granted"] == 0 and again["balance_api_sats"] == 700
    assert again["message"] == "Payment already credited."
    exchange.send_dm.assert_called_once()
    assert exchange.send_dm.call_args[0][0] == PATRON
    assert "700 credits added" in exchange.send_dm.call_args[0][1]


@pytest.mark.asyncio
async def test_check_payment_refuses_an_invoice_made_for_someone_else():
    store = FakeBTCPayStore()
    rt, exchange = _runtime(store, mode="direct")
    tools = _tools(rt)
    bought = await tools["purchase_credits"](PATRON, 700)
    store.settle(bought["invoice_id"])

    r = await tools["check_payment"](bought["invoice_id"], OP)

    assert r["success"] is False and r["error_code"] == "invoice_owner_mismatch"
    exchange.send_dm.assert_not_called()


@pytest.mark.asyncio
async def test_check_payment_with_btcpay_unreachable_credits_nothing():
    store = FakeBTCPayStore()
    rt, _ = _runtime(store, mode="direct")
    tools = _tools(rt)
    bought = await tools["purchase_credits"](PATRON, 700)
    store.settle(bought["invoice_id"])
    store.down = True

    r = await tools["check_payment"](bought["invoice_id"], PATRON)

    assert r["success"] is False and r["error"].startswith("BTCPay error:")
    assert (await rt._ledger_cache.get_fresh(PATRON)).balance_api_sats == 0
