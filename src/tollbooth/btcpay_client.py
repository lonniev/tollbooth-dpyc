"""Async HTTP client for BTCPay Server's Greenfield API."""

from __future__ import annotations

import re
from typing import Any, Self

import httpx


def _num(value: Any) -> float:
    """A BTCPay amount as a number, whatever it arrived as.

    Every amount in the Lightning balance response is a JSON *string*, and any
    of them may be null on a node that has no channels. `int("")` raises and
    `int(None)` raises, and a balance check that throws is a balance check that
    stops a payout for the wrong reason.
    """
    if value is None or value == "":
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------


class BTCPayError(Exception):
    """Base exception for BTCPay operations."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class BTCPayAuthError(BTCPayError):
    """401/403 — authentication or authorization failure."""


class BTCPayNotFoundError(BTCPayError):
    """404 — resource not found."""


class BTCPayValidationError(BTCPayError):
    """422 — request validation failure."""


class BTCPayServerError(BTCPayError):
    """5xx — server-side error (retryable)."""


class BTCPayConnectionError(BTCPayError):
    """Network/DNS failure (retryable)."""


class BTCPayTimeoutError(BTCPayError):
    """Request timeout (retryable)."""


# BTCPay invoice ids are short alphanumeric tokens. Anything else is refused
# before it reaches a URL: '#', '?', '/' or '%' would let many spellings of one
# id fetch the same invoice, and callers key credit idempotency on the id.
_INVOICE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _checked_invoice_id(invoice_id: str) -> str:
    if not isinstance(invoice_id, str) or not _INVOICE_ID.fullmatch(invoice_id):
        raise BTCPayValidationError("Malformed invoice_id.")
    return invoice_id


def _unix_seconds(value: Any) -> int:
    """BTCPay invoice date filters are unix seconds."""
    if hasattr(value, "timestamp"):
        return int(value.timestamp())
    return int(value)


# ---------------------------------------------------------------------------
# Sats → BTC conversion
# ---------------------------------------------------------------------------

# Default ceiling: 1 BTC.  Any single payout above this is almost certainly
# a unit-mismatch bug (sats confused with BTC → 10^8× overpayment).
_SATS_CONVERSION_MAX_DEFAULT = 100_000_000


def sats_to_btc_string(sats: int, *, max_sats: int = _SATS_CONVERSION_MAX_DEFAULT) -> str:
    """Convert satoshis to an 8-decimal-place BTC string for the BTCPay API.

    Raises ValueError on negative values or values exceeding *max_sats*.
    """
    if sats < 0:
        raise ValueError(f"sats must be non-negative, got {sats}")
    if sats > max_sats:
        raise ValueError(
            f"sats ({sats:,}) exceeds ceiling ({max_sats:,})"
        )
    return f"{sats / 100_000_000:.8f}"


# ---------------------------------------------------------------------------
# Status code → exception mapping
# ---------------------------------------------------------------------------

_STATUS_MAP: dict[int, type[BTCPayError]] = {
    401: BTCPayAuthError,
    403: BTCPayAuthError,
    404: BTCPayNotFoundError,
    422: BTCPayValidationError,
}


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class BTCPayClient:
    """Async client for BTCPay Server Greenfield API v1.

    Constructor accepts explicit params — no env-var loading.
    Uses ``token`` auth header (not Bearer) per BTCPay convention.
    """

    def __init__(self, host: str, api_key: str, store_id: str) -> None:
        base_url = host.rstrip("/") + "/api/v1"
        self._store_id = store_id
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"token {api_key}"},
            timeout=httpx.Timeout(connect=5.0, read=15.0, write=10.0, pool=5.0),
        )

    # -- internal request dispatcher -----------------------------------------

    async def _request(
        self,
        method: str,
        endpoint: str,
        json_data: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Send a request and map errors to the BTCPay exception hierarchy."""
        try:
            kwargs: dict[str, Any] = {"json": json_data}
            if params:
                kwargs["params"] = params
            response = await self._client.request(method, endpoint, **kwargs)
        except httpx.ConnectError as exc:
            raise BTCPayConnectionError(str(exc)) from exc
        except httpx.TimeoutException as exc:
            raise BTCPayTimeoutError(str(exc)) from exc

        if response.status_code >= 400:
            body = response.text
            exc_cls = _STATUS_MAP.get(response.status_code)
            if exc_cls is not None:
                raise exc_cls(body, status_code=response.status_code)
            if response.status_code >= 500:
                raise BTCPayServerError(body, status_code=response.status_code)
            raise BTCPayError(body, status_code=response.status_code)

        return response.json()

    # -- public API methods ---------------------------------------------------

    async def health_check(self) -> dict[str, Any]:
        """GET /health — server health status."""
        return await self._request("GET", "/health")

    async def get_store(self) -> dict[str, Any]:
        """GET /stores/{storeId} — store details."""
        return await self._request("GET", f"/stores/{self._store_id}")

    async def create_invoice(
        self,
        amount_sats: int,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """POST /stores/{storeId}/invoices — create a Lightning invoice."""
        payload: dict[str, Any] = {
            "amount": str(amount_sats),
            "currency": "SATS",
        }
        if metadata is not None:
            payload["metadata"] = metadata
        return await self._request(
            "POST", f"/stores/{self._store_id}/invoices", json_data=payload
        )

    async def list_invoices(
        self,
        *,
        status: str | None = None,
        start_date: Any = None,
        end_date: Any = None,
        take: int = 50,
    ) -> list[dict[str, Any]]:
        """GET /stores/{storeId}/invoices — walk skip/take pages.

        BTCPay paginates with ``skip`` and ``take``. This follows every page
        until a short page, so a 30-day settled-invoice window is complete
        without a separate "fetch all" tool. ``start_date`` / ``end_date``
        accept unix seconds or a timezone-aware datetime.
        """
        invoices: list[dict[str, Any]] = []
        skip = 0
        page_size = max(int(take), 1)
        while True:
            params: dict[str, Any] = {"skip": skip, "take": page_size}
            if status:
                params["status"] = status
            if start_date is not None:
                params["startDate"] = _unix_seconds(start_date)
            if end_date is not None:
                params["endDate"] = _unix_seconds(end_date)
            page = await self._request(
                "GET",
                f"/stores/{self._store_id}/invoices",
                params=params,
            )
            if not isinstance(page, list):
                raise BTCPayValidationError("BTCPay invoice list was not an array.")
            for item in page:
                if isinstance(item, dict):
                    invoices.append(item)
            if len(page) < page_size:
                break
            skip += page_size
        return invoices

    async def get_invoice(self, invoice_id: str) -> dict[str, Any]:
        """GET /stores/{storeId}/invoices/{invoiceId} — invoice details.

        The returned invoice is the one asked for, id for id, so a caller may
        key idempotency on *invoice_id* without a second spelling slipping by.
        """
        invoice = await self._request(
            "GET", f"/stores/{self._store_id}/invoices/{_checked_invoice_id(invoice_id)}"
        )
        if not isinstance(invoice, dict) or invoice.get("id") != invoice_id:
            raise BTCPayValidationError("BTCPay returned a different invoice than requested.")
        return invoice

    async def get_invoice_payment_methods(self, invoice_id: str) -> list[dict[str, Any]]:
        """GET /stores/{storeId}/invoices/{invoiceId}/payment-methods — payment method details.

        Returns a list of payment method dicts. The Lightning entry contains
        a ``destination`` field with the BOLT11 invoice string.
        """
        return await self._request(
            "GET",
            f"/stores/{self._store_id}/invoices/{_checked_invoice_id(invoice_id)}/payment-methods",
        )

    async def get_lightning_invoice(
        self, invoice_id: str, *, retries: int = 3, delay: float = 0.5,
    ) -> str | None:
        """Extract the BOLT11 Lightning invoice string for a BTCPay invoice.

        BTCPay may not populate the Lightning ``destination`` immediately
        after invoice creation.  This method retries up to *retries* times
        with exponential backoff (*delay* doubles each attempt) to give
        the Lightning node time to generate the BOLT11.

        Returns the BOLT11 string (``lnbc...``) or None if no Lightning
        payment method is available after all attempts.
        """
        import asyncio

        for attempt in range(retries):
            try:
                methods = await self.get_invoice_payment_methods(invoice_id)
            except BTCPayError:
                return None
            for method in methods:
                pm_id = method.get("paymentMethodId", "") or method.get("paymentMethod", "")
                if "LN" in pm_id.upper() or "LIGHTNING" in pm_id.upper():
                    dest = method.get("destination", "")
                    if dest and dest.lower().startswith("lnbc"):
                        return dest
            if attempt < retries - 1:
                await asyncio.sleep(delay)
                delay *= 2
        return None

    async def get_api_key_info(self) -> dict[str, Any]:
        """GET /api-keys/current — current API key metadata and permissions."""
        return await self._request("GET", "/api-keys/current")

    async def create_payout(
        self,
        destination: str,
        amount_sats: int,
        payout_method: str = "BTC-LN",
    ) -> dict[str, Any]:
        """POST /stores/{storeId}/payouts — create a store payout.

        Amount is converted from sats to BTC decimal (BTCPay expects BTC).
        """
        amount_btc = sats_to_btc_string(amount_sats)
        payload: dict[str, Any] = {
            "destination": destination,
            "amount": amount_btc,
            "payoutMethodId": payout_method,
        }
        return await self._request(
            "POST", f"/stores/{self._store_id}/payouts", json_data=payload
        )

    # -- the operator's own money --------------------------------------------
    #
    # Everything above is about taking sats IN. These two are about sending
    # them out, which is the same API and an entirely different risk: an
    # invoice that fails costs nobody anything, and a payment that succeeds
    # twice cannot be taken back.

    async def get_lightning_balance(self, crypto_code: str = "BTC") -> dict[str, int]:
        """GET /stores/{storeId}/lightning/{crypto}/balance — what the node holds.

        Returned in **satoshis throughout**, which the API itself is not: BTCPay
        reports off-chain amounts in millisatoshi and on-chain amounts in
        satoshi, both as strings, in one response object. A caller that reads
        `offchain.local` as sats is wrong by a factor of a thousand — in the
        direction that says a nearly empty node is richly funded. Normalising
        here means no operator has to know that.

        `sendable` is the number that answers "can we pay this": the local end
        of active channels, which is the only balance a Lightning payment can
        actually draw on. On-chain funds are real and are reported, but they
        cannot settle a Lightning invoice without opening a channel first.

        Requires the `btcpay.store.canuselightningnode` permission, which an
        invoice-only API key does not carry.
        """
        raw = await self._request(
            "GET", f"/stores/{self._store_id}/lightning/{crypto_code}/balance"
        )
        off = raw.get("offchain") or {}
        on = raw.get("onchain") or {}

        def msat(key: str) -> int:
            return int(_num(off.get(key)) // 1000)

        def sat(key: str) -> int:
            return int(_num(on.get(key)))

        return {
            "sendable_sats": msat("local"),
            "receivable_sats": msat("remote"),
            "opening_sats": msat("opening"),
            "closing_sats": msat("closing"),
            "onchain_confirmed_sats": sat("confirmed"),
            "onchain_unconfirmed_sats": sat("unconfirmed"),
        }

    async def pay_lightning_invoice(
        self,
        bolt11: str,
        *,
        max_fee_sats: int,
        max_fee_percent: float = 3.0,
        send_timeout_seconds: int = 30,
        crypto_code: str = "BTC",
    ) -> dict[str, Any]:
        """POST /stores/{storeId}/lightning/{crypto}/invoices/pay — send sats.

        A routing fee is charged ON TOP of the invoice amount, so a payment
        always costs more than it pays and the caller must have said how much
        more it may cost. Both limits are required rather than defaulted to
        nothing: BTCPay will otherwise accept whatever route it finds, and an
        expensive route on a small payout can cost a meaningful share of it.

        The API answers 200 when the payment settled and **202 when it is only
        under way** — this returns the body either way, with `status` carrying
        BTCPay's own word for it, because treating "initiated" as "paid" is how
        a payment gets sent twice. A well-known 400 here is
        `could-not-find-route`, which means no route existed, not that anything
        was spent.

        Requires the `btcpay.store.cancreatelightninginvoice` permission.
        """
        payload: dict[str, Any] = {
            "BOLT11": bolt11,
            "maxFeePercent": str(max_fee_percent),
            "maxFeeFlat": str(int(max_fee_sats)),
            "sendTimeout": int(send_timeout_seconds),
        }
        return await self._request(
            "POST",
            f"/stores/{self._store_id}/lightning/{crypto_code}/invoices/pay",
            json_data=payload,
        )

    async def get_payout_processors(self) -> list[dict[str, Any]]:
        """GET /stores/{storeId}/payout-processors — list configured payout processors."""
        return await self._request(
            "GET", f"/stores/{self._store_id}/payout-processors"
        )

    # -- lifecycle ------------------------------------------------------------

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()
