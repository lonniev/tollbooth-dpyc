"""Shared names for the two ways an agent can top up a patron.

``purchase_credits`` then ``check_payment``, or ``request_topup_url`` for an
L402 URL, are equal options. This module only formats the latter call so the
low-balance warning and the ``INSUFFICIENT_BALANCE`` error stay in step.
Nothing here mints a URL: each mint can cost the Operator an Authority fee.
"""

from __future__ import annotations

TOPUP_TOOL = "request_topup_url"


def topup_command(npub: str, amount_sats: int) -> str:
    """A ``request_topup_url`` call an agent can issue, with this patron and amount."""
    return f"request_topup_url(npub={npub}, amount_sats={amount_sats})"
