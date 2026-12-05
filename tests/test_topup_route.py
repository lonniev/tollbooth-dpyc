"""The standard L402 top-up: ``request_topup_url`` plus ``GET /topup``.

Driven end to end through a real FastMCP app: the tool through FastMCP's
in-memory ``Client``, the route through ``httpx.ASGITransport`` against
``mcp.http_app()``. BTCPay is the real ``BTCPayClient`` over a faked Greenfield
HTTP boundary (``tests.fake_btcpay``) whose invoices carry real BOLT11s, so
the preimage check is the real one. The ledger is a real ``LedgerCache`` over
an in-memory CAS vault. No network, no invoices, no sats.
"""

from __future__ import annotations

import base64
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastmcp import Client, FastMCP
from pynostr.key import PrivateKey  # type: ignore[import-untyped]

from tests.fake_btcpay import FakeBTCPayStore, memory_cache
from tollbooth import l402
from tollbooth.bolt11 import decode
from tollbooth.constants import ErrorCode
from tollbooth.pricing_model import Expiry
from tollbooth.runtime import OperatorRuntime, register_standard_tools
from tollbooth.tool_identity import REQUEST_TOPUP_URL_UUID, STANDARD_IDENTITIES
from tollbooth.tools.topup import SETTLE_GRACE_SECONDS, base_url_from_service_url

OPERATOR_KEY = PrivateKey()
PATRON = PrivateKey().public_key.bech32()
STRANGER = PrivateKey().public_key.bech32()
BASE = "https://op.example"
SERVICE_URL = f"{BASE}/mcp"  # what the registry lists: the MCP endpoint
# lnget's own challenge regex (lightninglabs/lnget l402/header.go)
LNGET_CHALLENGE = re.compile(r'(?i)(LSAT|L402)\s+macaroon="([^"]+)",\s*invoice="([^"]+)"')


def oracle_answering(service) -> MagicMock:
    """Patch target for default_oracle_client → client.resolve_service → *service*."""
    client = MagicMock()
    if isinstance(service, Exception):
        client.resolve_service = AsyncMock(side_effect=service)
    else:
        client.resolve_service = AsyncMock(return_value=service)
    factory = MagicMock(return_value=client)
    factory.client = client
    return factory


def registry_entry(url: str) -> dict:
    return {"npub": "npub1op", "url": url, "name": "op", "role": "operator", "purchase_mode": "direct"}


_LISTED = object()


class Harness:
    def __init__(self, service=_LISTED, *, proof_enforced: bool = False) -> None:
        self.store = FakeBTCPayStore()
        rt = OperatorRuntime(tool_registry=dict(STANDARD_IDENTITIES), purchase_mode="direct",
                             service_name="Test Op", nsec_env_var="__UNUSED__")
        rt._nsec = OPERATOR_KEY.bech32()
        rt._operator_npub = OPERATOR_KEY.public_key.bech32()
        rt._cashier = self.store.client()
        rt._ledger_cache = memory_cache()
        if proof_enforced:
            # The real gate, on a request that proves no npub (no NIP-98 signature, no holder wallet).
            rt.proof_grant_revocations = AsyncMock(return_value=SimpleNamespace(
                is_revoked=AsyncMock(return_value=False), revoked_before=AsyncMock(return_value=None)))
        else:
            rt.require_caller_or_peer = AsyncMock(return_value=None)  # proof passes
        rt.resolve_expiry = AsyncMock(return_value=Expiry("never"))
        self.dm = MagicMock()
        rt.courier = AsyncMock(return_value=SimpleNamespace(_exchange=SimpleNamespace(send_dm=self.dm)))
        self.rt = rt
        self.mcp = FastMCP("topup-test")
        register_standard_tools(self.mcp, "t", rt, service_name="Test Op")
        self.oracle = oracle_answering(registry_entry(SERVICE_URL) if service is _LISTED else service)
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.mcp.http_app()),
                                      base_url=BASE)

    async def topup_url(self, npub: str = PATRON, amount: int = 1000) -> dict:
        with patch("tollbooth.oracle_client.default_oracle_client", self.oracle):
            async with Client(self.mcp) as client:
                result = await client.call_tool("t_request_topup_url", {"npub": npub, "amount_sats": amount})
        return result.structured_content

    async def get(self, url: str, auth: str | None = None) -> httpx.Response:
        headers = {"Authorization": auth} if auth else {}
        return await self.http.get(url.removeprefix(BASE), headers=headers, follow_redirects=False)

    def root_key(self) -> bytes:
        return l402.derive_root_key(OPERATOR_KEY.hex())

    async def balance(self, npub: str = PATRON) -> int:
        return (await self.rt._ledger_cache.get_fresh(npub)).balance_api_sats


def _proof(resp: httpx.Response, preimage: bytes) -> str:
    _scheme, mac, _invoice = LNGET_CHALLENGE.search(resp.headers["www-authenticate"]).groups()
    return f"L402 {mac}:{preimage.hex()}"


@pytest.fixture
def h() -> Harness:
    return Harness()


@pytest.mark.asyncio
async def test_every_operator_gets_the_tool_and_the_route_from_standard_registration(h):
    async with Client(h.mcp) as client:
        listed = {t.name: t for t in await client.list_tools()}
    assert listed["t_request_topup_url"].title == "Top-up URL"
    assert h.rt._tool_registry[REQUEST_TOPUP_URL_UUID].capability == "request_topup_url"
    assert (await h.get("/topup")).status_code == 400  # the route is mounted: it answers, not 404


@pytest.mark.asyncio
async def test_request_topup_url_invoices_through_the_standard_purchase_path(h):
    r = await h.topup_url(amount=1500)

    assert r["success"] is True and r["protocol"] == "L402"
    assert r["topup_url"].startswith(f"{BASE}/topup?token=")
    invoice_id = r["invoice_id"]
    assert h.store.invoices[invoice_id]["metadata"]["user_id"] == PATRON
    assert h.store.invoices[invoice_id]["amount"] == "1500"
    assert (await h.rt._ledger_cache.get_fresh(PATRON)).pending_invoices == [invoice_id]
    token = l402.verify(h.root_key(), r["topup_url"].split("token=")[1], now=0)
    bolt11 = decode(h.store.bolt11s[invoice_id])
    assert token.payment_hash.hex() == bolt11.payment_hash
    assert (token.npub, token.invoice_id, token.amount_sats) == (PATRON, invoice_id, 1500)
    assert token.valid_until == bolt11.expires_at + SETTLE_GRACE_SECONDS


@pytest.mark.asyncio
async def test_get_answers_402_with_an_l402_challenge_lnget_can_parse(h):
    r = await h.topup_url()
    resp = await h.get(r["topup_url"])

    assert resp.status_code == 402
    assert resp.headers["cache-control"] == "no-store"
    scheme, mac, invoice = LNGET_CHALLENGE.search(resp.headers["www-authenticate"]).groups()
    assert scheme == "L402"
    assert invoice == h.store.bolt11s[r["invoice_id"]]
    token = l402.verify(h.root_key(), mac, now=0)
    assert token.payment_hash.hex() == decode(invoice).payment_hash
    assert resp.json()["amount_sats"] == 1000
    assert await h.balance() == 0


@pytest.mark.asyncio
async def test_a_paid_retry_credits_exactly_once(h):
    r = await h.topup_url(amount=1200)
    challenge = await h.get(r["topup_url"])
    h.store.settle(r["invoice_id"])  # the wallet paid
    proof = _proof(challenge, h.store.preimages[r["invoice_id"]])

    first = await h.get(r["topup_url"], proof)
    again = await h.get(r["topup_url"], proof)

    assert first.status_code == 200
    assert first.json()["credits_granted"] == 1200 and first.json()["status"] == "credited"
    assert again.status_code == 200
    assert again.json()["credits_granted"] == 0 and again.json()["status"] == "already_credited"
    assert await h.balance() == 1200
    h.dm.assert_called_once()  # the same thank-you check_payment sends, once


@pytest.mark.asyncio
async def test_check_payment_and_the_route_share_one_credit(h):
    r = await h.topup_url(amount=800)
    challenge = await h.get(r["topup_url"])
    h.store.settle(r["invoice_id"])
    async with Client(h.mcp) as client:
        await client.call_tool("t_check_payment", {"invoice_id": r["invoice_id"], "npub": PATRON})

    resp = await h.get(r["topup_url"], _proof(challenge, h.store.preimages[r["invoice_id"]]))

    assert resp.status_code == 200 and resp.json()["credits_granted"] == 0
    assert await h.balance() == 800


@pytest.mark.asyncio
async def test_a_bad_preimage_is_refused_before_btcpay_is_asked(h):
    r = await h.topup_url()
    challenge = await h.get(r["topup_url"])
    h.store.settle(r["invoice_id"])
    asked = len(h.store.requests)

    resp = await h.get(r["topup_url"], _proof(challenge, b"\x09" * 32))

    assert resp.status_code == 401 and resp.json()["error_code"] == "invalid_preimage"
    assert len(h.store.requests) == asked
    assert await h.balance() == 0


@pytest.mark.asyncio
async def test_an_expired_token_is_gone_and_credits_nothing(h):
    r = await h.topup_url()
    h.store.settle(r["invoice_id"])
    preimage = h.store.preimages[r["invoice_id"]]
    expired = l402.mint(h.root_key(), payment_hash=bytes.fromhex(decode(h.store.bolt11s[r["invoice_id"]]).payment_hash),
                        npub=PATRON, invoice_id=r["invoice_id"], amount_sats=1000, valid_until=1)
    url = f"/topup?token={expired.url_value}"
    asked = len(h.store.requests)

    bare = await h.get(url)
    paid = await h.get(url, f"L402 {expired.header_value}:{preimage.hex()}")

    assert bare.status_code == paid.status_code == 410
    assert paid.json()["error_code"] == "token_expired" and "check_payment" in paid.json()["error"]
    assert len(h.store.requests) == asked
    assert await h.balance() == 0


@pytest.mark.asyncio
async def test_a_token_naming_another_npub_credits_no_one(h):
    r = await h.topup_url()  # the invoice belongs to PATRON
    h.store.settle(r["invoice_id"])
    invoice_id = r["invoice_id"]
    forged = l402.mint(h.root_key(), payment_hash=bytes.fromhex(decode(h.store.bolt11s[invoice_id]).payment_hash),
                       npub=STRANGER, invoice_id=invoice_id, amount_sats=1000, valid_until=2**40)
    url = f"/topup?token={forged.url_value}"

    bare = await h.get(url)
    paid = await h.get(url, f"L402 {forged.header_value}:{h.store.preimages[invoice_id].hex()}")

    assert bare.status_code == paid.status_code == 403
    assert paid.json()["error_code"] == "invoice_owner_mismatch"
    assert await h.balance(STRANGER) == 0 and await h.balance(PATRON) == 0


@pytest.mark.asyncio
async def test_a_tampered_token_is_invalid(h):
    r = await h.topup_url()
    token = l402.verify(h.root_key(), r["topup_url"].split("token=")[1], now=0)
    raw = bytearray(token.raw)
    raw[raw.index(b"amount_sats=1000") + 12] = ord("9")  # 1000 -> 9000

    url = "/topup?token=" + base64.urlsafe_b64encode(bytes(raw)).rstrip(b"=").decode()

    resp = await h.get(url)

    assert resp.status_code == 400 and resp.json()["error_code"] == "invalid_token"


@pytest.mark.asyncio
async def test_btcpay_unreachable_fails_closed_then_a_retry_credits(h):
    r = await h.topup_url(amount=600)
    challenge = await h.get(r["topup_url"])
    h.store.settle(r["invoice_id"])
    proof = _proof(challenge, h.store.preimages[r["invoice_id"]])
    h.store.down = True

    down = await h.get(r["topup_url"], proof)
    bare = await h.get(r["topup_url"])

    assert down.status_code == 503 and down.headers["retry-after"] == "10"
    assert bare.status_code == 503 and bare.json()["error_code"] == "btcpay_unavailable"
    assert await h.balance() == 0

    h.store.down = False
    up = await h.get(r["topup_url"], proof)
    assert up.status_code == 200 and up.json()["credits_granted"] == 600


@pytest.mark.asyncio
async def test_a_paid_retry_before_btcpay_settles_says_retry(h):
    r = await h.topup_url()
    challenge = await h.get(r["topup_url"])  # still "New" at BTCPay

    resp = await h.get(r["topup_url"], _proof(challenge, h.store.preimages[r["invoice_id"]]))

    assert resp.status_code == 503 and resp.json()["error_code"] == "settlement_pending"
    assert resp.headers["retry-after"] == "5"
    assert await h.balance() == 0


@pytest.mark.asyncio
async def test_a_token_cached_from_an_earlier_topup_gets_this_urls_challenge(h):
    old = await h.topup_url(amount=300)
    old_challenge = await h.get(old["topup_url"])
    h.store.settle(old["invoice_id"])
    stale = _proof(old_challenge, h.store.preimages[old["invoice_id"]])
    assert (await h.get(old["topup_url"], stale)).status_code == 200

    new = await h.get((await h.topup_url(amount=500))["topup_url"], stale)

    assert new.status_code == 402
    assert await h.balance() == 300


@pytest.mark.asyncio
async def test_an_expired_invoice_is_gone(h):
    r = await h.topup_url()
    h.store.expire(r["invoice_id"])

    resp = await h.get(r["topup_url"])

    assert resp.status_code == 410 and resp.json()["error_code"] == "invoice_expired"


@pytest.mark.asyncio
async def test_a_missing_token_is_a_bad_request(h):
    resp = await h.get("/topup")
    assert resp.status_code == 400 and resp.json()["error_code"] == "invalid_token"


# -- the URL's host comes from the registry's service_url ----------------------

@pytest.mark.parametrize("service_url, origin", [
    ("https://roastify-mcp.fastmcp.app/mcp", "https://roastify-mcp.fastmcp.app"),
    ("https://personal-brain.fastmcp.app/mcp/", "https://personal-brain.fastmcp.app"),
    ("https://mcp.example.com:8443/mcp", "https://mcp.example.com:8443"),
])
def test_the_origin_is_the_mcp_hosts_as_the_registry_lists_it(service_url, origin):
    assert base_url_from_service_url(service_url) == origin


@pytest.mark.parametrize("service_url, why", [
    ("", "lists no service_url"),
    ("http://op.example/mcp", "not an https://"),
    ("op.example/mcp", "not an https://"),
    ("https://op.example/", "not this server's /mcp endpoint"),
    ("https://op.example/api/mcp", "not this server's /mcp endpoint"),
    ("https://op.example/mcp?x=1", "credentials, a query or a fragment"),
    ("https://user:pw@op.example/mcp", "credentials, a query or a fragment"),
])
def test_a_service_url_that_may_not_be_the_mcp_host_is_refused(service_url, why):
    with pytest.raises(ValueError, match=why):
        base_url_from_service_url(service_url)


@pytest.mark.asyncio
@pytest.mark.parametrize("service", [
    None,
    registry_entry(""),
    registry_entry("http://op.example/mcp"),
    registry_entry("https://front-end.example/"),
    RuntimeError("oracle down"),
])
async def test_an_unusable_service_url_is_a_situation_that_invoices_and_certifies_nothing(service):
    h = Harness(service=service)
    h.rt._certifier = AsyncMock(side_effect=AssertionError("must not certify up"))
    h.rt._purchase_mode = "certified"

    r = await h.topup_url()

    assert r["success"] is False and r["error_code"] == ErrorCode.TOPUP_URL_UNAVAILABLE
    assert "purchase_credits" in r["error"]
    assert h.store.created() == 0
    assert await h.balance() == 0
    assert (await h.rt._ledger_cache.get_fresh(PATRON)).pending_invoices == []


@pytest.mark.asyncio
async def test_the_registry_is_asked_once_for_the_service_url_and_a_failure_is_not_remembered(h):
    first = await h.topup_url(amount=100)
    second = await h.topup_url(amount=200)
    assert first["success"] and second["success"]
    assert h.oracle.client.resolve_service.await_count == 1
    h.oracle.client.resolve_service.assert_awaited_with(npub=h.rt.operator_npub())

    flaky = Harness(service=RuntimeError("oracle down"))
    assert (await flaky.topup_url())["error_code"] == ErrorCode.TOPUP_URL_UNAVAILABLE
    flaky.oracle.client.resolve_service = AsyncMock(return_value=registry_entry(SERVICE_URL))
    assert (await flaky.topup_url())["success"] is True
