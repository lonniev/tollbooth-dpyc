"""Tests for BTCPay Greenfield API client."""

from unittest.mock import AsyncMock

import httpx
import pytest

from tollbooth.btcpay_client import (
    BTCPayAuthError,
    BTCPayClient,
    BTCPayConnectionError,
    BTCPayError,
    BTCPayNotFoundError,
    BTCPayServerError,
    BTCPayTimeoutError,
    BTCPayValidationError,
    sats_to_btc_string,
)

# ---------------------------------------------------------------------------
# sats_to_btc_string
# ---------------------------------------------------------------------------


class TestSatsToBtcString:
    def test_20_sats(self) -> None:
        assert sats_to_btc_string(20) == "0.00000020"

    def test_1000_sats(self) -> None:
        assert sats_to_btc_string(1000) == "0.00001000"

    def test_zero(self) -> None:
        assert sats_to_btc_string(0) == "0.00000000"

    def test_one_btc(self) -> None:
        assert sats_to_btc_string(100_000_000) == "1.00000000"

    def test_rejects_negative(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            sats_to_btc_string(-1)

    def test_rejects_above_default_ceiling(self) -> None:
        with pytest.raises(ValueError, match="exceeds ceiling"):
            sats_to_btc_string(100_000_001)

    def test_custom_ceiling(self) -> None:
        # Custom ceiling allows values above default
        assert sats_to_btc_string(200_000_000, max_sats=300_000_000) == "2.00000000"

    def test_custom_ceiling_rejects_above(self) -> None:
        with pytest.raises(ValueError, match="exceeds ceiling"):
            sats_to_btc_string(200, max_sats=100)

    def test_8_decimal_precision(self) -> None:
        """1 sat = 0.00000001 BTC — verify no floating-point drift."""
        assert sats_to_btc_string(1) == "0.00000001"
        assert sats_to_btc_string(99_999_999) == "0.99999999"


# ---------------------------------------------------------------------------
# Init / constructor
# ---------------------------------------------------------------------------


class TestBTCPayClientInit:
    def test_fields_stored(self) -> None:
        client = BTCPayClient("https://btcpay.example.com", "key123", "store-abc")
        assert client._store_id == "store-abc"
        assert str(client._client.base_url).rstrip("/") == "https://btcpay.example.com/api/v1"

    def test_trailing_slash_stripped(self) -> None:
        client = BTCPayClient("https://btcpay.example.com/", "key123", "store-abc")
        assert str(client._client.base_url).rstrip("/") == "https://btcpay.example.com/api/v1"

    def test_auth_header_format(self) -> None:
        client = BTCPayClient("https://btcpay.example.com", "my-api-key", "s1")
        assert client._client.headers["authorization"] == "token my-api-key"

    def test_timeout_configured(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        t = client._client.timeout
        assert t.connect == 5.0
        assert t.read == 15.0
        assert t.write == 10.0
        assert t.pool == 5.0


# ---------------------------------------------------------------------------
# Request methods (mocked transport)
# ---------------------------------------------------------------------------


def _mock_response(status: int = 200, json_data: dict | None = None) -> httpx.Response:
    resp = httpx.Response(
        status_code=status,
        json=json_data or {},
        request=httpx.Request("GET", "https://example.com"),
    )
    return resp


class TestBTCPayClientRequests:
    @pytest.mark.asyncio
    async def test_health_check(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        client._client.request = AsyncMock(
            return_value=_mock_response(200, {"synchronized": True})
        )
        result = await client.health_check()
        assert result == {"synchronized": True}
        client._client.request.assert_called_once_with("GET", "/health", json=None)

    @pytest.mark.asyncio
    async def test_get_store(self) -> None:
        client = BTCPayClient("https://x.com", "k", "my-store")
        client._client.request = AsyncMock(
            return_value=_mock_response(200, {"id": "my-store", "name": "Test"})
        )
        result = await client.get_store()
        assert result["id"] == "my-store"
        client._client.request.assert_called_once_with(
            "GET", "/stores/my-store", json=None
        )

    @pytest.mark.asyncio
    async def test_create_invoice_minimal(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s1")
        client._client.request = AsyncMock(
            return_value=_mock_response(200, {"id": "inv-1"})
        )
        result = await client.create_invoice(1000)
        assert result["id"] == "inv-1"
        call_args = client._client.request.call_args
        assert call_args[0] == ("POST", "/stores/s1/invoices")
        payload = call_args[1]["json"]
        assert payload["amount"] == "1000"
        assert payload["currency"] == "SATS"
        assert "metadata" not in payload

    @pytest.mark.asyncio
    async def test_create_invoice_with_metadata(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s1")
        client._client.request = AsyncMock(
            return_value=_mock_response(200, {"id": "inv-2"})
        )
        meta = {"user": "u1", "purpose": "credits"}
        result = await client.create_invoice(500, metadata=meta)
        assert result["id"] == "inv-2"
        payload = client._client.request.call_args[1]["json"]
        assert payload["metadata"] == meta

    @pytest.mark.asyncio
    async def test_get_invoice(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s1")
        client._client.request = AsyncMock(
            return_value=_mock_response(200, {"id": "inv-3", "status": "Settled"})
        )
        result = await client.get_invoice("inv-3")
        assert result["status"] == "Settled"
        client._client.request.assert_called_once_with(
            "GET", "/stores/s1/invoices/inv-3", json=None
        )

    @pytest.mark.asyncio
    async def test_list_invoices_walks_skip_take_pages(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s1")
        pages = [
            [{"id": "a"}, {"id": "b"}],
            [{"id": "c"}],
        ]
        client._client.request = AsyncMock(side_effect=lambda *a, **k: _mock_response(
            200, pages[0] if (k.get("params") or {}).get("skip", 0) == 0 else pages[1],
        ))
        result = await client.list_invoices(status="Settled", take=2)
        assert [row["id"] for row in result] == ["a", "b", "c"]
        assert client._client.request.await_count == 2
        first_params = client._client.request.await_args_list[0].kwargs["params"]
        assert first_params["status"] == "Settled"
        assert first_params["take"] == 2
        second_params = client._client.request.await_args_list[1].kwargs["params"]
        assert second_params["skip"] == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "spelling",
        ["inv-3#1", "inv-3?n=1", "x/../inv-3", "inv-3/", "inv%2D3", "inv-3 ", "", "a" * 65],
    )
    async def test_get_invoice_refuses_other_spellings(self, spelling: str) -> None:
        """A second spelling of a settled id must never reach BTCPay: credit
        idempotency is keyed on the id string, so each spelling would credit again."""
        client = BTCPayClient("https://x.com", "k", "s1")
        client._client.request = AsyncMock(
            return_value=_mock_response(200, {"id": "inv-3", "status": "Settled"})
        )
        with pytest.raises(BTCPayValidationError):
            await client.get_invoice(spelling)
        client._client.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_invoice_refuses_a_different_invoice(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s1")
        client._client.request = AsyncMock(
            return_value=_mock_response(200, {"id": "inv-4", "status": "Settled"})
        )
        with pytest.raises(BTCPayValidationError):
            await client.get_invoice("inv-3")

    @pytest.mark.asyncio
    async def test_payment_methods_refuses_malformed_id(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s1")
        client._client.request = AsyncMock(return_value=_mock_response(200, []))
        with pytest.raises(BTCPayValidationError):
            await client.get_invoice_payment_methods("inv-3/../other")
        client._client.request.assert_not_called()

# ---------------------------------------------------------------------------
# Exception mapping
# ---------------------------------------------------------------------------


class TestBTCPayExceptionMapping:
    @pytest.mark.asyncio
    async def test_401_raises_auth_error(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        client._client.request = AsyncMock(return_value=_mock_response(401))
        with pytest.raises(BTCPayAuthError) as exc_info:
            await client.health_check()
        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_403_raises_auth_error(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        client._client.request = AsyncMock(return_value=_mock_response(403))
        with pytest.raises(BTCPayAuthError) as exc_info:
            await client.health_check()
        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_404_raises_not_found(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        client._client.request = AsyncMock(return_value=_mock_response(404))
        with pytest.raises(BTCPayNotFoundError) as exc_info:
            await client.health_check()
        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_422_raises_validation(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        client._client.request = AsyncMock(return_value=_mock_response(422))
        with pytest.raises(BTCPayValidationError) as exc_info:
            await client.health_check()
        assert exc_info.value.status_code == 422

    @pytest.mark.asyncio
    async def test_500_raises_server_error(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        client._client.request = AsyncMock(return_value=_mock_response(500))
        with pytest.raises(BTCPayServerError) as exc_info:
            await client.health_check()
        assert exc_info.value.status_code == 500

    @pytest.mark.asyncio
    async def test_connect_error(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        client._client.request = AsyncMock(side_effect=httpx.ConnectError("DNS failed"))
        with pytest.raises(BTCPayConnectionError, match="DNS failed"):
            await client.health_check()

    @pytest.mark.asyncio
    async def test_timeout_error(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        client._client.request = AsyncMock(
            side_effect=httpx.ReadTimeout("read timed out")
        )
        with pytest.raises(BTCPayTimeoutError, match="read timed out"):
            await client.health_check()

    @pytest.mark.asyncio
    async def test_unknown_4xx_raises_base(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        client._client.request = AsyncMock(return_value=_mock_response(418))
        with pytest.raises(BTCPayError) as exc_info:
            await client.health_check()
        assert exc_info.value.status_code == 418
        assert type(exc_info.value) is BTCPayError


# ---------------------------------------------------------------------------
# get_api_key_info
# ---------------------------------------------------------------------------


class TestGetApiKeyInfo:
    @pytest.mark.asyncio
    async def test_success(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        client._client.request = AsyncMock(
            return_value=_mock_response(200, {
                "apiKey": "k",
                "permissions": ["btcpay.store.cancreateinvoice", "btcpay.store.canviewinvoices"],
            })
        )
        result = await client.get_api_key_info()
        assert "permissions" in result
        assert len(result["permissions"]) == 2
        client._client.request.assert_called_once_with("GET", "/api-keys/current", json=None)

    @pytest.mark.asyncio
    async def test_auth_error(self) -> None:
        client = BTCPayClient("https://x.com", "bad-key", "s")
        client._client.request = AsyncMock(return_value=_mock_response(401))
        with pytest.raises(BTCPayAuthError) as exc_info:
            await client.get_api_key_info()
        assert exc_info.value.status_code == 401


# ---------------------------------------------------------------------------
# create_payout
# ---------------------------------------------------------------------------


class TestCreatePayout:
    @pytest.mark.asyncio
    async def test_success(self) -> None:
        client = BTCPayClient("https://x.com", "k", "my-store")
        client._client.request = AsyncMock(
            return_value=_mock_response(200, {"id": "payout-1", "state": "AwaitingApproval"})
        )
        result = await client.create_payout("user@ln.addr", 100)
        assert result["id"] == "payout-1"
        assert result["state"] == "AwaitingApproval"
        call_args = client._client.request.call_args
        assert call_args[0] == ("POST", "/stores/my-store/payouts")
        payload = call_args[1]["json"]
        assert payload["destination"] == "user@ln.addr"
        assert payload["amount"] == "0.00000100"
        assert payload["payoutMethodId"] == "BTC-LN"

    @pytest.mark.asyncio
    async def test_custom_payment_method(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        client._client.request = AsyncMock(
            return_value=_mock_response(200, {"id": "payout-2"})
        )
        await client.create_payout("addr", 50, payout_method="BTC-CHAIN")
        payload = client._client.request.call_args[1]["json"]
        assert payload["payoutMethodId"] == "BTC-CHAIN"

    @pytest.mark.asyncio
    async def test_validation_error(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        client._client.request = AsyncMock(return_value=_mock_response(422))
        with pytest.raises(BTCPayValidationError) as exc_info:
            await client.create_payout("bad", 0)
        assert exc_info.value.status_code == 422

    @pytest.mark.asyncio
    async def test_auth_error(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        client._client.request = AsyncMock(return_value=_mock_response(403))
        with pytest.raises(BTCPayAuthError) as exc_info:
            await client.create_payout("addr", 100)
        assert exc_info.value.status_code == 403


# ---------------------------------------------------------------------------
# get_payout_processors
# ---------------------------------------------------------------------------


class TestGetPayoutProcessors:
    @pytest.mark.asyncio
    async def test_success(self) -> None:
        client = BTCPayClient("https://x.com", "k", "my-store")
        processors = [
            {"name": "AutomatedPayoutBlob", "friendlyName": "Automated Lightning Sender"},
        ]
        resp = httpx.Response(
            status_code=200,
            json=processors,
            request=httpx.Request("GET", "https://example.com"),
        )
        client._client.request = AsyncMock(return_value=resp)
        result = await client.get_payout_processors()
        assert result == processors
        client._client.request.assert_called_once_with(
            "GET", "/stores/my-store/payout-processors", json=None
        )

    @pytest.mark.asyncio
    async def test_empty_list(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        resp = httpx.Response(
            status_code=200,
            json=[],
            request=httpx.Request("GET", "https://example.com"),
        )
        client._client.request = AsyncMock(return_value=resp)
        result = await client.get_payout_processors()
        assert result == []

    @pytest.mark.asyncio
    async def test_auth_error(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        client._client.request = AsyncMock(return_value=_mock_response(403))
        with pytest.raises(BTCPayAuthError) as exc_info:
            await client.get_payout_processors()
        assert exc_info.value.status_code == 403


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------


class TestBTCPayClientContextManager:
    @pytest.mark.asyncio
    async def test_async_with(self) -> None:
        async with BTCPayClient("https://x.com", "k", "s") as client:
            assert isinstance(client, BTCPayClient)
        assert client._client.is_closed

    @pytest.mark.asyncio
    async def test_close(self) -> None:
        client = BTCPayClient("https://x.com", "k", "s")
        assert not client._client.is_closed
        await client.close()
        assert client._client.is_closed


# ---------------------------------------------------------------------------
# The operator's own money
# ---------------------------------------------------------------------------


def _ok(payload: object) -> httpx.Response:
    return httpx.Response(200, json=payload)


class TestLightningBalance:
    """One response object, two units, and a factor of a thousand between them."""

    @pytest.mark.asyncio
    async def test_offchain_is_millisats_and_onchain_is_sats(self) -> None:
        client = BTCPayClient("https://btcpay.example.com", "k", "s1")
        client._client.request = AsyncMock(
            return_value=_ok(
                {
                    # BTCPay reports these in MILLISATOSHI, as strings.
                    "offchain": {
                        "local": "250000000",
                        "remote": "75000000",
                        "opening": "0",
                        "closing": "0",
                    },
                    # ...and these in SATOSHI, in the same response.
                    "onchain": {"confirmed": "41000", "unconfirmed": "0", "reserved": "0"},
                }
            )
        )

        b = await client.get_lightning_balance()

        # 250,000,000 msat is 250,000 sats. Read as sats it would be a quarter
        # of a bitcoin, and an operator with 250k sats would be told they could
        # pay out a thousand times what they hold.
        assert b["sendable_sats"] == 250_000
        assert b["receivable_sats"] == 75_000
        # On-chain is already sats and must NOT be divided again.
        assert b["onchain_confirmed_sats"] == 41_000

    @pytest.mark.asyncio
    async def test_a_node_with_no_channels_reads_as_empty_not_as_an_error(self) -> None:
        """A balance check that throws stops a payout for the wrong reason."""
        client = BTCPayClient("https://btcpay.example.com", "k", "s1")
        client._client.request = AsyncMock(
            return_value=_ok({"offchain": {"local": None, "remote": ""}, "onchain": None})
        )

        b = await client.get_lightning_balance()

        assert b["sendable_sats"] == 0
        assert b["onchain_confirmed_sats"] == 0

    @pytest.mark.asyncio
    async def test_it_asks_the_store_it_was_built_for(self) -> None:
        client = BTCPayClient("https://btcpay.example.com", "k", "store-abc")
        client._client.request = AsyncMock(return_value=_ok({}))

        await client.get_lightning_balance()

        client._client.request.assert_called_once_with(
            "GET", "/stores/store-abc/lightning/BTC/balance", json=None
        )


class TestPayLightningInvoice:
    @pytest.mark.asyncio
    async def test_both_fee_limits_are_sent_because_a_route_costs_extra(self) -> None:
        """A routing fee is charged ON TOP, so an unbounded payment is unbounded."""
        client = BTCPayClient("https://btcpay.example.com", "k", "store-abc")
        client._client.request = AsyncMock(
            return_value=_ok({"status": "Complete", "totalAmount": "1000"})
        )

        await client.pay_lightning_invoice("lnbc1...", max_fee_sats=25, max_fee_percent=2.5)

        method, path = client._client.request.call_args[0]
        body = client._client.request.call_args[1]["json"]
        assert (method, path) == ("POST", "/stores/store-abc/lightning/BTC/invoices/pay")
        assert body["BOLT11"] == "lnbc1..."
        assert body["maxFeeFlat"] == "25"
        assert body["maxFeePercent"] == "2.5"

    @pytest.mark.asyncio
    async def test_an_initiated_payment_is_returned_as_it_came_back(self) -> None:
        """202 means UNDER WAY, not paid.

        The caller has to be able to tell the difference, because treating
        "initiated" as "settled" is how a payment gets sent a second time.
        """
        client = BTCPayClient("https://btcpay.example.com", "k", "s1")
        client._client.request = AsyncMock(
            return_value=httpx.Response(202, json={"status": "Pending", "paymentHash": "ab"})
        )

        out = await client.pay_lightning_invoice("lnbc1...", max_fee_sats=10)

        assert out["status"] == "Pending"
