"""Who may ask for a top-up URL, and what an unproven caller may learn.

The real proof gate (``OperatorRuntime.require_caller_or_peer``) runs on a
request that proves no npub: no NIP-98 signature, no holder wallet.
"""

from __future__ import annotations

import pytest
from fastmcp import Client

from tests.test_topup_route import PATRON, Harness, _proof
from tollbooth.constants import ErrorCode


async def _call(h: Harness, name: str, args: dict) -> dict:
    async with Client(h.mcp) as client:
        return (await client.call_tool(name, args)).structured_content


@pytest.mark.asyncio
async def test_today_request_topup_url_wants_the_callers_proof():
    h = Harness(proof_enforced=True)

    r = await h.topup_url()

    assert r["success"] is False and r["error_code"] == ErrorCode.PROOF_REQUIRED
    assert h.store.created() == 0


@pytest.mark.asyncio
async def test_today_the_success_body_carries_the_balance():
    h = Harness()
    r = await h.topup_url(amount=1200)
    challenge = await h.get(r["topup_url"])
    h.store.settle(r["invoice_id"])

    body = (await h.get(r["topup_url"], _proof(challenge, h.store.preimages[r["invoice_id"]]))).json()

    assert set(body) == {"success", "invoice_id", "credits_granted", "balance_api_sats", "message"}
    assert body["balance_api_sats"] == 1200


@pytest.mark.asyncio
async def test_today_failure_bodies_repeat_the_raw_error_text():
    from unittest.mock import AsyncMock
    h = Harness()
    r = await h.topup_url(amount=600)
    challenge = await h.get(r["topup_url"])
    h.store.settle(r["invoice_id"])
    proof = _proof(challenge, h.store.preimages[r["invoice_id"]])
    h.store.down = True
    outage = await h.get(r["topup_url"], proof)
    h.store.down = False
    h.rt.ledger_cache = AsyncMock(side_effect=RuntimeError("vault detail"))
    vault = await h.get(r["topup_url"], proof)

    assert outage.json()["error"] == "BTCPay error: BTCPay is down"
    assert vault.json()["error"] == "vault detail"

    down = Harness()
    down.store.down = True
    assert (await down.topup_url())["error"] == "BTCPay error: BTCPay is down"
    certified = Harness()
    certified.rt._purchase_mode = "certified"
    certified.rt._certifier = AsyncMock(side_effect=RuntimeError("authority detail"))
    assert (await certified.topup_url())["error"] == "Authority certification failed: authority detail"
