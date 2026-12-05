"""What an agent is told when a patron's credit balance is low.

The warning dict, the INSUFFICIENT_BALANCE error, the MCP instructions, and
the request_topup_url docstring all name both usual ways to top up, as equal
options: purchase_credits then check_payment, or request_topup_url. Nothing
here mints a URL.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from fastmcp import FastMCP

from tests.test_credit_tools import _ledger_with_balance
from tests.test_paid_tool import VALID_NPUB, _inject_fake_cache, _make_runtime
from tollbooth.constants import ErrorCode
from tollbooth.runtime import OperatorRuntime, register_standard_tools
from tollbooth.tool_identity import capability_uuid
from tollbooth.tools.credits import compute_low_balance_warning
from tollbooth.topup_guidance import TOPUP_TOOL, topup_command


def _instructions() -> str:
    mcp = FastMCP("guidance-test", instructions="Operator.")
    register_standard_tools(mcp, "t", OperatorRuntime(nsec_env_var="__UNUSED__"))
    return mcp.instructions or ""


def test_the_warning_names_both_top_up_paths_and_keeps_purchase_command():
    ledger = _ledger_with_balance(50, credited_invoices=["seed_balance_v1"])
    warning = compute_low_balance_warning(ledger, seed_balance_sats=500, npub=VALID_NPUB)
    command = topup_command(VALID_NPUB, 1000)
    assert warning == {
        "balance_api_sats": 50,
        "threshold_api_sats": 100,
        "suggested_top_up_sats": 1000,
        "purchase_command": "Use purchase_credits with amount_sats=1000",
        "topup_tool": TOPUP_TOOL,
        "topup_command": command,
        "message": (
            "Low balance: 50 api_sats remaining (warning threshold: 100). "
            "Top up with purchase_credits(amount_sats=1000) and "
            f"check_payment, or with {command} for an L402 URL that funds "
            "that npub."
        ),
    }
    assert "topup_url" not in warning
    assert "lnbc" not in str(warning)
    assert "wallet" not in str(warning).lower()


def test_a_warning_without_an_npub_uses_a_placeholder_and_still_does_not_mint():
    ledger = _ledger_with_balance(50)
    warning = compute_low_balance_warning(ledger, seed_balance_sats=0)
    assert warning is not None
    assert warning["topup_command"] == topup_command("<patron_npub>", 1000)
    assert "topup_url" not in warning


def test_the_instructions_an_agent_reads_name_both_top_up_paths():
    text = _instructions()
    assert text.startswith("Operator.")
    assert "## Troubleshooting Tool Failures" in text
    assert (
        "Insufficient credit balance** → Top up with `purchase_credits` "
        "then `check_payment`, or with `request_topup_url` (free, no npub proof) "
        "for an L402 URL that funds the named npub."
    ) in text
    assert "own wallet" not in text
    assert "Call `purchase_credits` to top up" not in text


def test_the_request_topup_url_docstring_names_both_paths_and_no_wallet_rule():
    from tollbooth.tools import topup
    source = Path(topup.__file__).read_text()
    start = source.index('        """Get a payable HTTPS URL')
    doc = source[start:source.index('        """', start + 5)]
    assert "purchase_credits" in doc and "check_payment" in doc
    assert "equal option" in doc
    assert "wallet" not in doc.lower()


@pytest.mark.asyncio
async def test_insufficient_balance_names_both_top_up_paths():
    rt = _make_runtime({"my_tool": 9999})
    await _inject_fake_cache(rt, balance=10)

    @rt.paid_tool(capability_uuid("my_tool"))
    async def my_tool(npub: str = "") -> dict:
        return {"unreachable": True}

    with patch("tollbooth.holder_auth.signed_npub", return_value=VALID_NPUB):
        result = await my_tool(npub=VALID_NPUB)

    assert result["error_code"] == ErrorCode.INSUFFICIENT_BALANCE
    assert result["error"] == (
        "Insufficient balance: 10 sats available, 9999 required for my_tool. "
        "Top up with purchase_credits then check_payment, "
        "or with request_topup_url."
    )
    steps = result["next_steps"]
    assert steps[0] == f"purchase_credits(amount_sats=<at least 9989>, npub={VALID_NPUB})"
    assert steps[1] == "Pay the returned Lightning invoice"
    assert steps[2].startswith("check_payment(")
    assert steps[3].startswith(topup_command(VALID_NPUB, 9989))
    assert "free, no npub proof" in steps[3]
    assert "wallet" not in str(result).lower()
    assert "topup_url=http" not in str(result)


@pytest.mark.asyncio
async def test_a_paid_tool_result_carries_the_warning_an_agent_will_see():
    rt = _make_runtime({"my_tool": 1})
    await _inject_fake_cache(rt, balance=2)

    @rt.paid_tool(capability_uuid("my_tool"))
    async def my_tool(npub: str = "") -> dict:
        return {"data": "ok"}

    with patch("tollbooth.holder_auth.signed_npub", return_value=VALID_NPUB):
        result = await my_tool(npub=VALID_NPUB)

    assert result["data"] == "ok"
    warning = result["low_balance_warning"]
    assert warning["topup_tool"] == TOPUP_TOOL
    assert warning["topup_command"] == topup_command(VALID_NPUB, 1000)
    assert warning["purchase_command"].startswith("Use purchase_credits")
    assert "purchase_credits" in warning["message"] and "check_payment" in warning["message"]
    assert "request_topup_url" in warning["message"]
    assert "topup_url" not in warning
    assert "wallet" not in str(warning).lower()
