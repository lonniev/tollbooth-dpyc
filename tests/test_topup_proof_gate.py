"""Who may ask for a top-up URL, and what a caller who proved nothing may learn.

``request_topup_url`` asks for no proof of npub ownership: credits can only
land on the npub the URL names, so a stranger paying for someone is a gift. What
stays behind proof is every way of *reading* that account. These tests run the
real gate (``OperatorRuntime.require_caller_or_peer``) on a request that proves
no npub: no NIP-98 signature, no holder wallet.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import httpx
import pytest
from fastmcp import Client

from tests.test_topup_route import PATRON, STRANGER, Harness, _proof
from tollbooth.constants import ErrorCode

FAILURE_BODY = {"success", "error_code", "error"}


async def _call(h: Harness, name: str, args: dict) -> dict:
    async with Client(h.mcp) as client:
        return (await client.call_tool(name, args)).structured_content


def _private(text: str, *secrets: str) -> list[str]:
    """Which of the patron's or the operator's private details show in *text*."""
    needles = [PATRON, STRANGER, "BTCPay error", "balance_api_sats", "pending_invoice", "tranche", *secrets]
    return [n for n in needles if n.lower() in text.lower()]


# -- an unproven caller may get a URL, for any npub ----------------------------

@pytest.mark.asyncio
async def test_a_caller_who_proves_nothing_gets_a_url_that_credits_only_the_named_npub():
    h = Harness(proof_enforced=True)

    r = await h.topup_url(PATRON, amount=700)

    assert r["success"] is True and r["topup_url"].startswith("https://op.example/topup?token=")
    challenge = await h.get(r["topup_url"])
    assert challenge.status_code == 402
    h.store.settle(r["invoice_id"])
    paid = await h.get(r["topup_url"], _proof(challenge, h.store.preimages[r["invoice_id"]]))
    assert paid.status_code == 200 and paid.json()["credits_granted"] == 700
    assert await h.balance(PATRON) == 700 and await h.balance(STRANGER) == 0


@pytest.mark.asyncio
async def test_an_invalid_npub_is_still_refused_before_anything_is_invoiced():
    h = Harness(proof_enforced=True)

    r = await h.topup_url("not-an-npub")

    assert r["success"] is False and "npub" in r["error"]
    assert h.store.created() == 0


# -- every other way into the account still asks for proof ---------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("tool, args", [
    ("t_check_balance", {"npub": PATRON}),
    ("t_account_statement", {"npub": PATRON}),
    ("t_check_payment", {"npub": PATRON, "invoice_id": "any"}),
    ("t_purchase_credits", {"npub": PATRON}),
])
async def test_reading_or_paying_through_the_credit_tools_still_needs_proof(tool, args):
    h = Harness(proof_enforced=True)

    r = await _call(h, tool, args)

    assert r["success"] is False and r["error_code"] == ErrorCode.PROOF_REQUIRED
    assert h.store.requests == []
    assert "balance_api_sats" not in r


@pytest.mark.asyncio
async def test_the_proven_caller_still_passes_those_tools():
    h = Harness()  # the gate answers "proven"

    r = await _call(h, "t_check_balance", {"npub": PATRON})

    assert r["success"] is True and r["balance_api_sats"] == 0


# -- what the route says back --------------------------------------------------

@pytest.mark.asyncio
async def test_the_receipt_is_the_payment_and_nothing_about_the_account():
    h = Harness()
    await h.rt._ledger_cache.mutate(PATRON, lambda led: led.credit_deposit(5000, "earlier", ttl_seconds=None))
    r = await h.topup_url(amount=1200)
    challenge = await h.get(r["topup_url"])
    h.store.settle(r["invoice_id"])
    proof = _proof(challenge, h.store.preimages[r["invoice_id"]])

    first = (await h.get(r["topup_url"], proof)).json()
    again = (await h.get(r["topup_url"], proof)).json()

    assert first == {"success": True, "status": "credited", "invoice_id": r["invoice_id"],
                     "credits_granted": 1200, "message": "Payment settled! 1,200 credits added to your balance."}
    assert again == {"success": True, "status": "already_credited", "invoice_id": r["invoice_id"],
                     "credits_granted": 0, "message": "Payment already credited."}
    assert await h.balance() == 6200  # the account was credited; the reply says nothing of it
    assert "6200" not in json.dumps([first, again]) and "6,200" not in json.dumps([first, again])


@pytest.mark.asyncio
async def test_the_challenge_is_the_invoice_alone():
    h = Harness()
    r = await h.topup_url(amount=600)

    body = (await h.get(r["topup_url"])).json()

    assert set(body) == {"success", "error_code", "amount_sats", "invoice_id", "lightning_invoice"}
    assert PATRON not in json.dumps(body)


@pytest.mark.asyncio
async def test_a_route_failure_names_a_code_and_a_fixed_sentence_never_the_cause():
    h = Harness()
    r = await h.topup_url(amount=600)
    challenge = await h.get(r["topup_url"])
    h.store.settle(r["invoice_id"])
    proof = _proof(challenge, h.store.preimages[r["invoice_id"]])
    bodies = []

    h.store.down = True
    bodies.append(await h.get(r["topup_url"], proof))  # 503: BTCPay unreachable
    bodies.append(await h.get(r["topup_url"]))  # 503: the same, on the challenge
    h.store.down = False
    real = h.rt.ledger_cache
    h.rt.ledger_cache = AsyncMock(side_effect=RuntimeError("vault password is hunter2"))
    bodies.append(await h.get(r["topup_url"], proof))  # 503: the vault failed
    h.rt.ledger_cache = real
    bodies.append(await h.get(r["topup_url"], _proof(challenge, b"\x01" * 32)))  # 401
    bodies.append(await h.get("/topup"))  # 400
    h.store.expire(r["invoice_id"])
    bodies.append(await h.get(r["topup_url"], proof))  # 410 on redeem
    bodies.append(await h.get(r["topup_url"]))  # 410 on challenge

    assert [b.status_code for b in bodies] == [503, 503, 503, 401, 400, 410, 410]
    for resp in bodies:
        assert set(resp.json()) == FAILURE_BODY, resp.text
        assert _private(resp.text, "hunter2", "vault") == [], resp.text
    assert bodies[0].json()["error_code"] == "settle_unavailable"
    assert bodies[2].json()["error_code"] == "settle_unavailable"


# -- what the tool says back when it cannot make an invoice --------------------

@pytest.mark.asyncio
async def test_a_failed_invoice_names_a_code_and_a_fixed_sentence_never_the_cause():
    outage = Harness()
    outage.store.down = True
    certifier = Harness()
    certifier.rt._purchase_mode = "certified"
    certifier.rt._certifier = AsyncMock(side_effect=RuntimeError("authority says hunter2"))

    for h in (outage, certifier):
        r = await h.topup_url()
        assert r == {"success": False, "error_code": ErrorCode.TOPUP_UNAVAILABLE,
                     "error": "No invoice could be made right now. Please try again shortly."}


@pytest.mark.asyncio
async def test_an_authority_out_of_credits_is_a_kind_wait_that_names_no_one():
    from tollbooth.authority_client import AuthorityCertifyError
    h = Harness()
    h.rt._purchase_mode = "certified"
    err = AuthorityCertifyError("Insufficient balance: 0 sats")
    err.error_code = ErrorCode.INSUFFICIENT_BALANCE
    h.rt._certifier = AsyncMock(return_value=(
        AsyncMock(certify_credits=AsyncMock(side_effect=err)),
        {"name": "Some Authority", "npub": "npub1authority"},
    ))
    h.rt.courier = AsyncMock(return_value=None)

    r = await h.topup_url()

    assert r["success"] is False and r["error_code"] == ErrorCode.AUTHORITY_INSUFFICIENT_BALANCE
    assert set(r) == FAILURE_BODY
    assert "Some Authority" not in json.dumps(r) and "npub1authority" not in json.dumps(r)


@pytest.mark.asyncio
@pytest.mark.parametrize("amount", [0, -5, 1_000_001, 10**9])
async def test_an_amount_no_invoice_can_have_buys_no_certificate(amount):
    h = Harness()
    h.rt._purchase_mode = "certified"
    h.rt._certifier = AsyncMock(side_effect=AssertionError("must not certify up"))

    r = await h.topup_url(amount=amount)

    assert r["success"] is False and "amount_sats" in r["error"]
    assert h.store.created() == 0


@pytest.mark.asyncio
async def test_a_wrapper_that_cannot_be_made_hands_back_where_to_pay_and_nothing_more():
    h = Harness()
    real = h.store._handle

    def without_lightning(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/payment-methods"):
            return httpx.Response(200, json=[])
        return real(request)

    h.rt._cashier._client = httpx.AsyncClient(
        base_url=h.rt._cashier._client.base_url, transport=httpx.MockTransport(without_lightning))

    r = await h.topup_url(amount=400)

    assert set(r) == FAILURE_BODY | {"invoice_id", "amount_sats", "checkout_link"}
    assert r["error_code"] == "lightning_invoice_unavailable" and r["amount_sats"] == 400


@pytest.mark.asyncio
async def test_an_operator_that_cannot_sign_a_url_invoices_and_certifies_nothing():
    h = Harness()
    h.rt._get_nsec_hex = lambda: ""
    h.rt._purchase_mode = "certified"
    h.rt._certifier = AsyncMock(side_effect=AssertionError("must not certify up"))

    r = await h.topup_url()

    assert r["success"] is False and r["error_code"] == ErrorCode.TOPUP_UNAVAILABLE
    assert "nsec" not in json.dumps(r)
    assert h.store.created() == 0
