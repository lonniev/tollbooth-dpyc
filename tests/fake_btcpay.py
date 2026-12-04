"""A BTCPay Greenfield store faked at the HTTP boundary, plus an in-memory vault.

The real :class:`~tollbooth.btcpay_client.BTCPayClient` is used unchanged; only
its ``httpx.AsyncClient`` transport is swapped for an ``httpx.MockTransport``
that answers the four endpoints the credit flow touches. Nothing here talks to
a network, creates a real invoice, or moves a sat.

Each fake invoice carries a real, checksum-valid BOLT11 whose payment hash is
``sha256(preimage)`` for a preimage the test can read back, so a Lightning
payment proof can be checked exactly as it would be against a real invoice.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from typing import Any

import httpx
from pynostr.bech32 import Encoding, bech32_encode, convertbits  # type: ignore[import-untyped]

from tollbooth.btcpay_client import BTCPayClient
from tollbooth.ledger_cache import LedgerCache
from tollbooth.vault_backend import LedgerVersionConflict

STORE = "store1"
HOST = "https://btcpay.test"


def _tagged(tag: int, groups: list[int]) -> list[int]:
    return [tag, len(groups) >> 5, len(groups) & 31, *groups]


def make_bolt11(payment_hash: bytes, amount_sats: int, *, expiry: int = 900) -> str:
    """A checksum-valid mainnet BOLT11 naming *payment_hash* and *amount_sats*.

    The signature groups are zeros; the ``n`` (payee) field is present so a
    reader never needs to recover the signer. Good enough for any decoder that
    reads, not pays.
    """
    ts = int(time.time())
    data = [(ts >> (5 * (6 - i))) & 31 for i in range(7)]
    data += _tagged(1, convertbits(payment_hash, 8, 5, True))
    data += _tagged(19, convertbits(b"\x02" + b"\x11" * 32, 8, 5, True))
    data += _tagged(6, [(expiry >> 10) & 31, (expiry >> 5) & 31, expiry & 31])
    data += [0] * 104
    return bech32_encode(f"lnbc{amount_sats * 10}n", data, Encoding.BECH32)


class FakeBTCPayStore:
    """In-memory BTCPay store. ``settle(id)`` marks an invoice paid; ``down``
    makes every request fail to connect."""

    def __init__(self) -> None:
        self.invoices: dict[str, dict[str, Any]] = {}
        self.preimages: dict[str, bytes] = {}
        self.bolt11s: dict[str, str] = {}
        self.requests: list[tuple[str, str]] = []
        self.down = False

    # -- test controls ---------------------------------------------------
    def settle(self, invoice_id: str) -> None:
        self.invoices[invoice_id]["status"] = "Settled"

    def expire(self, invoice_id: str) -> None:
        self.invoices[invoice_id]["status"] = "Expired"

    def client(self) -> BTCPayClient:
        btcpay = BTCPayClient(HOST, "test-key", STORE)
        btcpay._client = httpx.AsyncClient(
            base_url=f"{HOST}/api/v1", transport=httpx.MockTransport(self._handle),
        )
        return btcpay

    # -- the Greenfield endpoints the credit flow uses -------------------
    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.method, request.url.path))
        if self.down:
            raise httpx.ConnectError("BTCPay is down", request=request)
        prefix = f"/api/v1/stores/{STORE}/invoices"
        path = request.url.path
        if request.method == "POST" and path == prefix:
            body = json.loads(request.content)
            invoice_id = secrets.token_hex(8)
            amount = int(body["amount"])
            preimage = secrets.token_bytes(32)
            self.preimages[invoice_id] = preimage
            self.bolt11s[invoice_id] = make_bolt11(hashlib.sha256(preimage).digest(), amount)
            self.invoices[invoice_id] = {
                "id": invoice_id,
                "status": "New",
                "amount": str(amount),
                "currency": "SATS",
                "checkoutLink": f"{HOST}/i/{invoice_id}",
                "expirationTime": int(time.time()) + 900,
                "metadata": body.get("metadata") or {},
            }
            return httpx.Response(200, json=self.invoices[invoice_id])
        if request.method == "GET" and path.startswith(prefix + "/"):
            rest = path[len(prefix) + 1:]
            invoice_id, _, tail = rest.partition("/")
            if invoice_id not in self.invoices:
                return httpx.Response(404, text="invoice not found")
            if tail == "payment-methods":
                return httpx.Response(200, json=[
                    {"paymentMethodId": "BTC-LN", "destination": self.bolt11s[invoice_id]},
                ])
            return httpx.Response(200, json=self.invoices[invoice_id])
        return httpx.Response(404, text="no such endpoint")

    def created(self) -> int:
        return sum(1 for m, p in self.requests if m == "POST")


class MemoryVault:
    """The ledger half of a VaultBackend, with real CAS versions."""

    def __init__(self) -> None:
        self.rows: dict[str, tuple[str, int]] = {}

    async def fetch_ledger(self, user_id: str) -> tuple[str, int] | None:
        return self.rows.get(user_id)

    async def store_ledger(self, user_id: str, ledger_json: str, expected_version: int | None) -> int:
        current = self.rows.get(user_id)
        if (current[1] if current else None) != expected_version:
            raise LedgerVersionConflict(user_id)
        version = (expected_version or 0) + 1
        self.rows[user_id] = (ledger_json, version)
        return version


def memory_cache() -> LedgerCache:
    return LedgerCache(MemoryVault(), maxsize=20, fold_interval_secs=600)  # type: ignore[arg-type]
