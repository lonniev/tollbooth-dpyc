"""L402 top-up, a standard tool: a payable HTTPS URL for HTTP-402-native clients.

An MCP tool call cannot answer HTTP 402 — the status belongs to the transport,
not the JSON-RPC message inside it. So ``request_topup_url`` returns a URL
instead, and a plain GET on that URL is where the 402 lives::

    request_topup_url(npub, amount_sats)    → {"topup_url": ".../topup?token=…", "expires_at": …}
    GET  /topup?token=…                     → 402  WWW-Authenticate: L402 macaroon="…", invoice="lnbc…"
    (client pays the BOLT11, learns the preimage)
    GET  /topup?token=…  Authorization: L402 <macaroon>:<preimage>
                                            → 200  {"status": "credited", "credits_granted": …, …}

Nothing here is a second payment system. The invoice is the one
``purchase_credits`` makes (``buy_credits``: certify-up, BTCPay invoice,
pending record), and the credit is the one ``check_payment`` grants
(``settle_payment``: BTCPay confirms settlement, the invoice must belong to the
npub, ``credited_invoices`` makes it happen once). The macaroon only carries
which invoice, for whom, how much and until when — signed with a key derived
from the operator's nsec (``tollbooth.l402``). A valid preimage is checked
first, but BTCPay's word that the invoice settled is what credits; when BTCPay
cannot be reached, nothing is credited.

Anyone may ask for a URL for any npub, as anyone may ask for a Lightning
address's invoice: no proof of npub ownership is needed, because the credit can
only land on the npub the macaroon names. What a caller who has proven nothing
may read back is therefore kept to the payment itself: the invoice, what the
credit was, and whether it was already made. Never a balance, ledger entry or
identity, and never a backend's own error text. Every other patron tool still
asks for proof.

The URL's host is the operator's own, taken from the registry's ``service_url``
for its npub (the MCP endpoint, ``https://<host>/mcp``): the route lives on the
same server as ``/mcp``. When the registry cannot give a usable one, the tool
says so *before* it invoices anything.

Prefect Horizon passes GET custom routes through with their status and headers
intact (probed on tollbooth-sample, 2026-12-04); HEAD is answered by Horizon's
gateway and never reaches the app, which no L402 client needs.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from tollbooth import l402
from tollbooth.bolt11 import decode
from tollbooth.btcpay_client import BTCPayError
from tollbooth.constants import ErrorCode
from tollbooth.runtime import resolve_npub
from tollbooth.tools.credits import (
    _fetch_bolt11,
    _invoice_owner,
    buy_credits,
    invoice_amount_error,
    settle_payment,
)

if TYPE_CHECKING:
    from starlette.requests import Request
    from starlette.responses import Response

    from tollbooth.runtime import OperatorRuntime

#: A paid retry may arrive after the invoice stops being payable (a slow wallet,
#: a client that retries late). The token outlives the invoice by this much so
#: such a retry still credits; the ledger never credits an invoice twice.
SETTLE_GRACE_SECONDS = 3600

logger = logging.getLogger(__name__)

ROUTE_PATH = "/topup"
_MCP_PATH = "/mcp"

_NO_STORE = {"Cache-Control": "no-store"}

# What the route and the tool say to a caller who has proven nothing. Fixed
# text: the cause of a failure goes to the log, not to the caller.
_NOT_THIS_ACCOUNT = "This invoice was not created for that account."
_INVOICE_DEAD = "This invoice can no longer be paid. Request a new top-up URL."
_UNCONFIRMED = "The payment could not be confirmed right now. Retrying is safe."
_RETRY_LATER = {"Retry-After": "10"}


def _json(status: int, body: dict[str, Any], headers: dict[str, str] | None = None) -> Response:
    from starlette.responses import JSONResponse
    return JSONResponse(body, status_code=status, headers={**_NO_STORE, **(headers or {})})


def _problem(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> Response:
    return _json(status, {"success": False, "error_code": code, "error": message}, headers)


def _root_key(rt: OperatorRuntime) -> bytes:
    nsec_hex = rt._get_nsec_hex()
    if not nsec_hex:
        raise RuntimeError("operator nsec is not configured")
    return l402.derive_root_key(nsec_hex)


def base_url_from_service_url(service_url: str) -> str:
    """The origin the top-up route is served from, given the registry's ``service_url``.

    The registry holds the MCP endpoint, ``https://<host>/mcp``; ``/topup`` is a
    sibling route on that same server. Anything else — no URL, plain http, a
    path other than ``/mcp`` (a front end or proxy rather than the MCP host),
    a query or credentials — could send a client to a place that does not
    serve the route, so it is refused rather than guessed at.

    Raises:
        ValueError: with a message naming what is wrong with *service_url*.
    """
    if not service_url:
        raise ValueError("the registry lists no service_url for this operator")
    parts = urlsplit(service_url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError(f"the registry's service_url ({service_url}) is not an https:// URL")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError(f"the registry's service_url ({service_url}) carries credentials, a query or a fragment")
    if parts.path.rstrip("/") != _MCP_PATH:
        raise ValueError(
            f"the registry's service_url ({service_url}) is not this server's {_MCP_PATH} "
            "endpoint, so the host that serves it may not serve the top-up route"
        )
    return f"https://{parts.netloc}"


async def _service_base_url(rt: OperatorRuntime) -> str:
    """This operator's own origin from the Oracle's registry answer, cached once good.

    Asks the way ``_effective_purchase_mode`` does: the Oracle's ``resolve_service``
    for this operator's npub. Raises ``ValueError`` (a situation for the caller
    to report) when the Oracle cannot answer or the answer is unusable; nothing
    is cached then, so the next call asks again.
    """
    if rt._topup_base_url is not None:
        return rt._topup_base_url
    from tollbooth.oracle_client import default_oracle_client

    try:
        service = await default_oracle_client().resolve_service(npub=rt.operator_npub())
    except Exception as exc:
        raise ValueError(f"the Oracle could not be reached to look up this service's URL ({exc})") from exc
    if service is None:
        raise ValueError("this operator is not listed in the registry")
    rt._topup_base_url = base_url_from_service_url(str(service.get("url") or ""))
    return rt._topup_base_url


def _refusal(bought: dict[str, Any]) -> dict[str, Any]:
    """What a caller who has proven nothing learns of a purchase that failed.

    That it failed and, for the one case that is a kind "be patient", why. Not
    BTCPay's, the Authority's or the vault's own text, which says more about
    this operator than a stranger needs; that goes to the log.
    """
    logger.warning("top-up invoice refused: %s", bought.get("error"))
    if bought.get("error_code") == ErrorCode.AUTHORITY_INSUFFICIENT_BALANCE:
        return {
            "success": False, "error_code": ErrorCode.AUTHORITY_INSUFFICIENT_BALANCE,
            "error": "This service cannot take a new top-up right now. Please try again soon.",
        }
    return {
        "success": False, "error_code": ErrorCode.TOPUP_UNAVAILABLE,
        "error": "No invoice could be made right now. Please try again shortly.",
    }


async def mint_topup_url(
    rt: OperatorRuntime, npub: str, amount_sats: int, *, slug: str, service_name: str,
) -> dict[str, Any]:
    """Invoice *npub* through the standard purchase path and wrap it in a payable URL.

    Asked of anyone, so everything that can be checked for free is checked
    before a certificate is bought: the amount, the URL, the signing key.
    """
    if (refusal := invoice_amount_error(amount_sats)) is not None:
        return {"success": False, "error": refusal}
    try:
        base_url = await _service_base_url(rt)
        root_key = _root_key(rt)
    except ValueError as exc:
        # Before anything is invoiced or certified: a URL we cannot name would
        # leave a paid-for certificate and an invoice nobody can reach.
        return {
            "success": False,
            "error_code": ErrorCode.TOPUP_URL_UNAVAILABLE,
            "error": f"No payable URL could be made: {exc}. Use purchase_credits instead.",
        }
    except RuntimeError as exc:
        logger.warning("top-up URL not made: %s", exc)
        return _refusal({})
    bought = await buy_credits(rt, npub, amount_sats, slug=slug, service_name=service_name)
    if not bought.get("success"):
        return _refusal(bought)
    bolt11 = bought.get("lightning_invoice")
    if not bolt11:
        # The invoice exists; only the L402 wrapper is missing. Hand back where
        # to pay it, so the patron can still.
        return {
            "success": False, "error_code": "lightning_invoice_unavailable",
            "error": "BTCPay has not produced a Lightning invoice yet, so no L402 URL "
                     "could be made. Pay at checkout_link, then call check_payment.",
            "invoice_id": bought["invoice_id"], "amount_sats": bought["amount_sats"],
            "checkout_link": bought["checkout_link"],
        }
    invoice = decode(bolt11)
    token = l402.mint(
        root_key,
        payment_hash=bytes.fromhex(invoice.payment_hash),
        npub=npub, invoice_id=bought["invoice_id"], amount_sats=bought["amount_sats"],
        valid_until=invoice.expires_at + SETTLE_GRACE_SECONDS,
    )
    return {
        "success": True,
        "protocol": "L402",
        "topup_url": f"{base_url}{ROUTE_PATH}?token={token.url_value}",
        "expires_at": datetime.fromtimestamp(invoice.expires_at, UTC).isoformat(),
        "invoice_id": bought["invoice_id"],
        "amount_sats": bought["amount_sats"],
        "message": (
            f"GET the topup_url with any L402 client: it answers HTTP 402 with a "
            f"{bought['amount_sats']:,}-sat Lightning invoice. After paying, retry with "
            "Authorization: L402 <macaroon>:<preimage> to credit the balance. "
            "check_payment with the invoice_id credits it too."
        ),
    }


async def _challenge(rt: OperatorRuntime, token: l402.L402Token) -> Response:
    try:
        cashier = await rt.ensure_cashier()
        invoice = await cashier.get_invoice(token.invoice_id)
    except (BTCPayError, ValueError, RuntimeError):
        return _problem(503, "btcpay_unavailable", "BTCPay could not be reached. Try again shortly.",
                        _RETRY_LATER)
    if _invoice_owner(invoice) != token.npub:
        return _problem(403, "invoice_owner_mismatch", _NOT_THIS_ACCOUNT)
    status = invoice.get("status")
    if status in ("Expired", "Invalid"):
        return _problem(410, "invoice_" + str(status).lower(), _INVOICE_DEAD)
    bolt11 = await _fetch_bolt11(cashier, token.invoice_id)
    if not bolt11:
        return _problem(503, "btcpay_unavailable", "BTCPay has no Lightning invoice ready. Try again shortly.",
                        _RETRY_LATER)
    return _json(
        402,
        {"success": False, "error_code": "payment_required", "amount_sats": token.amount_sats,
         "invoice_id": token.invoice_id, "lightning_invoice": bolt11},
        {"WWW-Authenticate": f'L402 macaroon="{token.header_value}", invoice="{bolt11}"'},
    )


async def _redeem(
    rt: OperatorRuntime, token: l402.L402Token, *, slug: str, service_name: str,
) -> Response:
    result = await settle_payment(
        rt, token.npub, token.invoice_id, slug=slug, service_name=service_name)
    if result.get("error_code") == "invoice_owner_mismatch":
        return _problem(403, "invoice_owner_mismatch", _NOT_THIS_ACCOUNT)
    if not result.get("success"):
        # BTCPay unreachable, the vault cold, or anything else that did not
        # persist a credit: fail closed, and say a retry is safe. What went
        # wrong is for the operator's log.
        logger.warning("top-up %s not settled: %s", token.invoice_id, result.get("error"))
        return _problem(503, result.get("error_code") or "settle_unavailable", _UNCONFIRMED, _RETRY_LATER)
    status = result.get("status")
    if status == "Settled":
        # The payment's own receipt: no balance, ledger entry or identity.
        credited = result.get("credits_granted", 0)
        return _json(200, {
            "success": True,
            "status": "credited" if credited else "already_credited",
            "invoice_id": token.invoice_id,
            "credits_granted": credited,
            "message": result.get("message", ""),
        })
    if status in ("Expired", "Invalid"):
        return _problem(410, "invoice_" + str(status).lower(), _INVOICE_DEAD)
    # The preimage is real but BTCPay has not marked the invoice settled yet.
    return _problem(503, "settlement_pending",
                    "Payment seen but not yet settled at BTCPay. Retry shortly.", {"Retry-After": "5"})


async def topup_endpoint(
    rt: OperatorRuntime, request: Request, *, slug: str, service_name: str,
) -> Response:
    """GET handler: challenge without proof of payment, credit with it."""
    raw = request.query_params.get("token", "")
    if not raw:
        return _problem(400, "invalid_token", "Missing token. Get a URL from request_topup_url.")
    try:
        root_key = _root_key(rt)
    except RuntimeError:
        return _problem(503, "operator_unconfigured", "This operator cannot mint or check L402 tokens yet.")
    try:
        token = l402.verify(root_key, raw, now=int(time.time()))
    except l402.L402Error as exc:
        if str(exc) == "expired":
            return _problem(410, "token_expired",
                            "This top-up URL has expired. If you already paid, call check_payment "
                            "with the invoice_id; otherwise request a new URL.")
        return _problem(400, "invalid_token", "This top-up URL is not valid.")

    auth = request.headers.get("authorization", "")
    if not auth:
        return await _challenge(rt, token)
    try:
        presented, preimage = l402.parse_authorization(auth)
    except l402.L402Error:
        return await _challenge(rt, token)
    # A client may replay a token it cached for this host from an earlier
    # top-up. Proof for a different invoice is not proof for this one: answer
    # with this URL's challenge instead of crediting (or refusing) the old one.
    if presented != token.raw:
        return await _challenge(rt, token)
    if not l402.preimage_matches(token, preimage):
        return _problem(401, "invalid_preimage", "The preimage does not match this invoice's payment hash.")
    return await _redeem(rt, token, slug=slug, service_name=service_name)


def register(
    mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any], *,
    slug: str, service_name: str,
) -> None:
    """Register ``request_topup_url`` and the ``GET /topup`` route it points at."""

    @tool
    async def request_topup_url(npub: str, amount_sats: int = 1000) -> dict[str, Any]:
        """Get a payable HTTPS URL for a credit top-up, for HTTP 402 (L402) clients.

        Creates the same Lightning invoice purchase_credits does and returns a
        URL that answers HTTP 402 with an L402 challenge for it. Any L402
        client can pay it and retry with its proof of payment to credit the
        balance; check_payment with the returned invoice_id credits it too.
        No proof of npub ownership is needed to get a URL, as none is needed to
        pay someone's Lightning address: the credits land on the npub given,
        and the URL's replies carry no balance. Reading a balance or invoice
        history still needs that proof. A low-balance warning or an
        insufficient-balance error also names this tool, as an equal option
        alongside purchase_credits and check_payment.

        Free — no credits required to call.

        Args:
            npub: The Nostr public key (npub1...) the credits will fund.
            amount_sats: Satoshis to top up (default 1000).
        """
        try:
            npub = resolve_npub(npub)
        except ValueError as e:
            return {"success": False, "error": str(e)}
        return await mint_topup_url(rt, npub, amount_sats, slug=slug, service_name=service_name)

    @mcp.custom_route(ROUTE_PATH, methods=["GET"])
    async def _topup(request: Request) -> Response:
        return await topup_endpoint(rt, request, slug=slug, service_name=service_name)
