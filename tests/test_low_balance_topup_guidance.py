"""What an agent is told when a patron's credit balance is low.

Pins the texts and fields that v0.136.0 shows, then (after the change) the
new guidance that points at the free, proof-free ``request_topup_url`` and
says the agent pays from its own wallet.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from fastmcp import FastMCP

from tests.test_credit_tools import _ledger_with_balance
from tests.test_paid_tool import VALID_NPUB, _inject_fake_cache, _make_runtime
from tollbooth.constants import ErrorCode
from tollbooth.runtime import register_standard_tools
from tollbooth.tool_identity import capability_uuid
from tollbooth.tools.credits import compute_low_balance_warning


def _instructions() -> str:
    mcp = FastMCP("guidance-test", instructions="Operator.")
    from tollbooth.runtime import OperatorRuntime
    register_standard_tools(mcp, "t", OperatorRuntime(nsec_env_var="__UNUSED__"))
    return mcp.instructions or ""


def test_today_the_warning_names_only_purchase_credits():
    ledger = _ledger_with_balance(50, credited_invoices=["seed_balance_v1"])
    warning = compute_low_balance_warning(ledger, seed_balance_sats=500)
    assert warning == {
        "balance_api_sats": 50,
        "threshold_api_sats": 100,
        "suggested_top_up_sats": 1000,
        "purchase_command": "Use purchase_credits with amount_sats=1000",
        "message": (
            "Low balance: 50 api_sats remaining (warning threshold: 100). "
            "Consider topping up with purchase_credits."
        ),
    }


def test_today_the_instructions_point_only_at_purchase_credits():
    text = _instructions()
    assert "Insufficient credit balance** → Call `purchase_credits` to top up." in text
    assert "request_topup_url" not in text
    assert "own wallet" not in text


def test_today_request_topup_url_does_not_mention_low_balance_or_whose_wallet():
    from tollbooth.tools import topup
    source = Path(topup.__file__).read_text()
    # The tool's docstring is the block beginning "Get a payable HTTPS URL".
    start = source.index('        """Get a payable HTTPS URL')
    doc = source[start:source.index('        """', start + 5)]
    assert "low balance" not in doc.lower()
    assert "own wallet" not in doc.lower()
    assert "Patron's wallet" not in doc


@pytest.mark.asyncio
async def test_today_insufficient_balance_next_steps_name_only_purchase_credits():
    rt = _make_runtime({"my_tool": 9999})
    await _inject_fake_cache(rt, balance=10)

    @rt.paid_tool(capability_uuid("my_tool"))
    async def my_tool(npub: str = "") -> dict:
        return {"unreachable": True}

    with patch("tollbooth.holder_auth.signed_npub", return_value=VALID_NPUB):
        result = await my_tool(npub=VALID_NPUB)

    assert result["error_code"] == ErrorCode.INSUFFICIENT_BALANCE
    assert result["error"] == "Insufficient balance: 10 sats available, 9999 required for my_tool."
    assert result["next_steps"] == [
        "purchase_credits(amount_sats=<at least 9989>, npub=<patron_npub>)",
        "Pay the returned Lightning invoice",
        "check_payment(invoice_id=<from purchase_credits>) to confirm settlement",
    ]
    assert "request_topup_url" not in str(result)


@pytest.mark.asyncio
async def test_today_a_paid_tool_result_carries_the_warning_dict():
    rt = _make_runtime({"my_tool": 1})
    await _inject_fake_cache(rt, balance=2)

    @rt.paid_tool(capability_uuid("my_tool"))
    async def my_tool(npub: str = "") -> dict:
        return {"data": "ok"}

    with patch("tollbooth.holder_auth.signed_npub", return_value=VALID_NPUB):
        result = await my_tool(npub=VALID_NPUB)

    assert result["data"] == "ok"
    assert result["low_balance_warning"]["purchase_command"].startswith("Use purchase_credits")
    assert "request_topup_url" not in str(result["low_balance_warning"])
