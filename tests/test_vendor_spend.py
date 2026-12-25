"""Fleet vendor spend — adapters, cache, isolation, and the owner-gated tool."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tollbooth.authority.neon_admin import ProjectUsage
from tollbooth.authority.vendor_spend import (
    VENDOR_IDS,
    collect_vendor_spend,
    fetch_anthropic,
    fetch_btcpay,
    fetch_cloudflare,
    fetch_horizon,
    fetch_modal,
    fetch_neon,
    fetch_openrouter,
    operator_slug,
    reset_vendor_spend_cache,
)
from tollbooth.constants import ErrorCode


@pytest.fixture(autouse=True)
def _clear_cache():
    reset_vendor_spend_cache()
    yield
    reset_vendor_spend_cache()


def _resp(payload, *, status=200, error=False, text=""):
    r = MagicMock()
    r.is_error = error or status >= 400
    r.status_code = status
    r.text = text
    r.content = b"{}" if payload is not None else b""
    r.json = MagicMock(return_value=payload)
    return r


class _Http:
    """Minimal stand-in for httpx.AsyncClient.request."""

    def __init__(self, handler):
        self.handler = handler
        self.calls: list[tuple] = []

    async def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return self.handler(method, url, kwargs)

    async def aclose(self):
        return None


# --------------------------------------------------------------------------
# Horizon
# --------------------------------------------------------------------------


def test_horizon_unset_is_not_configured():
    row = fetch_horizon(monthly_plan_usd=0.0, fetched_at="t")
    assert row["configured"] is False
    assert row["status"] == "not_configured"
    assert row["daily_cost_usd"] is None


def test_horizon_static_plan_is_idle_floor():
    row = fetch_horizon(monthly_plan_usd=30.0, fetched_at="t")
    assert row["configured"] is True
    assert row["status"] == "ok"
    assert row["estimated"] is True
    assert row["idle_floor_usd"] == pytest.approx(1.0)
    assert row["daily_cost_usd"] == pytest.approx(1.0)
    assert row["demand_cost_usd"] == 0.0
    assert row["projected_30d_usd"] == pytest.approx(30.0)


# --------------------------------------------------------------------------
# Neon — reuse NeonAdminClient
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_neon_absent_key_is_calm():
    row = await fetch_neon(
        api_key="", org_id="", compute_usd_per_cu_hour=0.106,
        storage_usd_per_gb_month=0.35, fetched_at="t",
    )
    assert row["status"] == "not_configured"
    assert row["configured"] is False


@pytest.mark.asyncio
async def test_neon_attributes_projects_and_estimates_cost():
    usage = [
        ProjectUsage(
            project_id="p1", name="Good Earth",
            compute_seconds_used=3600, allowance_seconds=100000,
            quota_reset_at=None, storage_bytes=1_000_000_000,
        )
    ]
    fake = MagicMock()
    fake.project_usage = AsyncMock(return_value=usage)
    fake.last_usage_note = ""
    with patch("tollbooth.authority.neon_admin.NeonAdminClient", return_value=fake):
        row = await fetch_neon(
            api_key="neon-key", org_id="org-1",
            compute_usd_per_cu_hour=0.106,
            storage_usd_per_gb_month=0.35,
            fetched_at="t",
        )
    assert row["status"] == "ok"
    assert row["estimated"] is True
    assert row["details"]["project_count"] == 1
    assert "good-earth" in row["by_operator"]
    fake.project_usage.assert_awaited()
    # vendor spend wants every project, not the Authority-only narrowing
    assert fake.project_usage.await_args.kwargs.get("own_db_host", "") == ""


@pytest.mark.asyncio
async def test_neon_api_failure_is_isolated():
    fake = MagicMock()
    fake.project_usage = AsyncMock(side_effect=RuntimeError("neon down"))
    with patch("tollbooth.authority.neon_admin.NeonAdminClient", return_value=fake):
        row = await fetch_neon(
            api_key="k", org_id="", compute_usd_per_cu_hour=0.1,
            storage_usd_per_gb_month=0.35, fetched_at="t",
        )
    assert row["status"] == "error"
    assert "neon down" in row["error"]


# --------------------------------------------------------------------------
# BTCPay
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_btcpay_absent_creds_are_calm():
    row = await fetch_btcpay(
        host="", api_key="", store_id="", btc_usd=0.0, fetched_at="t",
    )
    assert row["status"] == "not_configured"


@pytest.mark.asyncio
async def test_btcpay_read_failure_is_isolated():
    fake = MagicMock()
    fake.list_invoices = AsyncMock(side_effect=RuntimeError("btcpay down"))
    fake.close = AsyncMock()
    row = await fetch_btcpay(
        host="https://btcpay.test", api_key="k", store_id="s",
        btc_usd=0.0, fetched_at="t", client=fake,
    )
    assert row["status"] == "error"
    assert "btcpay down" in row["error"]


@pytest.mark.asyncio
async def test_btcpay_converts_btc_invoices_and_iso_timestamps():
    from tollbooth.authority.vendor_spend import _invoice_created, _invoice_sats

    now = datetime.now(UTC)
    invoices = [
        {"id": "btc", "amount": "0.00001000", "currency": "BTC",
         "createdTime": now.isoformat().replace("+00:00", "Z")},
        {"id": "usd", "amount": "12.00", "currency": "USD",
         "createdTime": int(now.timestamp() * 1000)},
    ]
    fake = MagicMock()
    fake.list_invoices = AsyncMock(return_value=invoices)
    fake.close = AsyncMock()
    row = await fetch_btcpay(
        host="https://btcpay.test", api_key="k", store_id="s",
        btc_usd=0.0, fetched_at="t", client=fake,
    )
    assert row["details"]["settled_sats_24h"] == 1000
    assert _invoice_sats({"amount": "nope", "currency": "SATS"}) == 0
    assert _invoice_created({"createdTime": "not-a-date"}) is None


@pytest.mark.asyncio
async def test_btcpay_sums_settled_sats_and_pages():
    now = datetime.now(UTC)
    invoices = [
        {"id": "a", "amount": "1000", "currency": "SATS",
         "createdTime": int((now - timedelta(hours=2)).timestamp())},
        {"id": "b", "amount": "500", "currency": "SATS",
         "createdTime": int((now - timedelta(days=3)).timestamp())},
    ]
    fake = MagicMock()
    fake.list_invoices = AsyncMock(return_value=invoices)
    fake.close = AsyncMock()
    row = await fetch_btcpay(
        host="https://btcpay.test", api_key="k", store_id="s",
        btc_usd=100_000.0, fetched_at="t", client=fake,
    )
    assert row["status"] == "ok"
    assert row["details"]["settled_sats_24h"] == 1000
    assert row["details"]["settled_sats_30d"] == 1500
    assert row["details"]["patron_revenue_usd_24h"] == pytest.approx(1.0)
    fake.list_invoices.assert_awaited()
    assert fake.list_invoices.await_args.kwargs["status"] == "Settled"


# --------------------------------------------------------------------------
# OpenRouter
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_openrouter_reads_key_and_credits():
    def handler(method, url, kwargs):
        if url.endswith("/key"):
            return _resp({"data": {
                "usage": 10.0, "usage_daily": 1.25, "usage_weekly": 4.0,
                "usage_monthly": 10.0, "limit": 50, "limit_remaining": 40,
                "limit_reset": "monthly",
            }})
        if url.endswith("/credits"):
            return _resp({"data": {"total_credits": 100.0, "total_usage": 10.0}})
        raise AssertionError(url)

    row = await fetch_openrouter(_Http(handler), api_key="or-key", fetched_at="t")
    assert row["status"] == "ok"
    assert row["estimated"] is False
    assert row["daily_cost_usd"] == pytest.approx(1.25)
    assert row["details"]["total_credits"] == 100.0
    assert row["projected_30d_usd"] == pytest.approx(10.0)


@pytest.mark.asyncio
async def test_openrouter_credits_failure_still_reports_key_usage():
    def handler(method, url, kwargs):
        if url.endswith("/key"):
            return _resp({"data": {"usage_daily": 0.5, "usage_monthly": 2.0}})
        return _resp(None, status=403, error=True, text="management key required")

    row = await fetch_openrouter(_Http(handler), api_key="or-key", fetched_at="t")
    assert row["status"] == "ok"
    assert row["daily_cost_usd"] == pytest.approx(0.5)
    assert "credits_note" in row["details"]


@pytest.mark.asyncio
async def test_openrouter_missing_key():
    row = await fetch_openrouter(_Http(lambda *a: None), api_key="", fetched_at="t")
    assert row["status"] == "not_configured"


# --------------------------------------------------------------------------
# Anthropic — pagination via next_page
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_anthropic_pages_cost_and_usage():
    pages = {"cost": 0, "usage": 0}

    def handler(method, url, kwargs):
        params = kwargs.get("params") or {}
        if "analytics/cost" in url:
            pages["cost"] += 1
            if not params.get("page"):
                return _resp({
                    "data": [{"cost": {"amount": "250.000000", "currency": "USD"}}],
                    "has_more": True,
                    "next_page": "page_2",
                })
            return _resp({
                "data": [{"cost": {"amount": "50.000000", "currency": "USD"}}],
                "has_more": False,
            })
        if "analytics/usage" in url:
            pages["usage"] += 1
            return _resp({
                "data": [{"usage": {
                    "requests": 3, "total_tokens": 100,
                    "uncached_input_tokens": 40, "output_tokens": 60,
                }}],
                "has_more": False,
            })
        raise AssertionError(url)

    row = await fetch_anthropic(_Http(handler), admin_api_key="adm", fetched_at="t")
    assert row["status"] == "ok"
    # 250 + 50 cents = $3.00, counted twice (24h and 30d windows share the mock)
    assert row["daily_cost_usd"] == pytest.approx(3.0)
    assert pages["cost"] >= 2  # followed next_page
    assert row["details"]["usage"]["requests"] >= 3


@pytest.mark.asyncio
async def test_anthropic_falls_back_to_legacy_reports():
    def handler(method, url, kwargs):
        if "analytics/" in url:
            return _resp(None, status=404, error=True, text="no analytics")
        if "cost_report" in url:
            return _resp({
                "data": [{"results": [{"amount": "100.000000"}]}],
                "has_more": False,
            })
        if "usage_report" in url:
            return _resp({
                "data": [{"results": [{
                    "uncached_input_tokens": 10,
                    "output_tokens": 5,
                    "cache_read_input_tokens": 1,
                }]}],
                "has_more": False,
            })
        raise AssertionError(url)

    row = await fetch_anthropic(_Http(handler), admin_api_key="adm", fetched_at="t")
    assert row["status"] == "ok"
    assert row["daily_cost_usd"] == pytest.approx(1.0)
    assert row["details"]["usage"]["output_tokens"] == 5


@pytest.mark.asyncio
async def test_anthropic_missing_key():
    row = await fetch_anthropic(_Http(lambda *a: None), admin_api_key="", fetched_at="t")
    assert row["status"] == "not_configured"


# --------------------------------------------------------------------------
# Cloudflare
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cloudflare_estimates_from_list_price():
    def handler(method, url, kwargs):
        return _resp({
            "data": {"viewer": {"accounts": [{
                "workersInvocationsAdaptive": [{
                    "dimensions": {"scriptName": "goodearth-web"},
                    "sum": {"requests": 1_000_000, "errors": 2, "subrequests": 0},
                    "quantiles": {"cpuTimeP50": 2000},
                }]
            }]}}
        })

    row = await fetch_cloudflare(
        _Http(handler),
        api_token="tok", account_id="acct",
        monthly_plan_usd=5.0,
        request_usd_per_million=0.30,
        cpu_ms_usd_per_million=0.02,
        fetched_at="t",
    )
    assert row["status"] == "ok"
    assert row["estimated"] is True
    assert row["idle_floor_usd"] == pytest.approx(5.0 / 30.0, abs=1e-6)
    assert "goodearth-web" in row["by_operator"]
    assert row["details"]["requests_24h"] == 1_000_000
    # 1e6 requests * 2000 µs p50 / 1000 = 2e6 CPU ms
    assert row["details"]["cpu_ms_24h"] == pytest.approx(2_000_000.0)


@pytest.mark.asyncio
async def test_cloudflare_graphql_errors_are_vendor_errors():
    def handler(method, url, kwargs):
        return _resp({"errors": [{"message": "not authorized"}]})

    row = await fetch_cloudflare(
        _Http(handler), api_token="tok", account_id="acct",
        monthly_plan_usd=5.0, request_usd_per_million=0.3,
        cpu_ms_usd_per_million=0.02, fetched_at="t",
    )
    assert row["status"] == "error"
    assert "not authorized" in row["error"]


@pytest.mark.asyncio
async def test_cloudflare_missing_token():
    row = await fetch_cloudflare(
        _Http(lambda *a: None), api_token="", account_id="",
        monthly_plan_usd=5.0, request_usd_per_million=0.3,
        cpu_ms_usd_per_million=0.02, fetched_at="t",
    )
    assert row["status"] == "not_configured"


# --------------------------------------------------------------------------
# Modal
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_modal_missing_tokens():
    row = await fetch_modal(token_id="", token_secret="", fetched_at="t")
    assert row["status"] == "not_configured"


@pytest.mark.asyncio
async def test_modal_sums_billing_report():
    report = [
        {"object_id": "ap-1", "description": "excalibur-runner",
         "environment_name": "main", "cost": 1.5},
        {"object_id": "ap-2", "description": "excalibur-runner",
         "environment_name": "main", "cost": 0.5},
    ]
    with patch(
        "tollbooth.authority.vendor_spend.modal_billing_report",
        AsyncMock(return_value=report),
    ):
        row = await fetch_modal(token_id="ak", token_secret="as", fetched_at="t")
    assert row["status"] == "ok"
    assert row["daily_cost_usd"] == pytest.approx(2.0)
    assert row["by_operator"]["excalibur-runner"] == pytest.approx(2.0)


@pytest.mark.asyncio
async def test_modal_billing_report_without_sdk_raises():
    from tollbooth.authority.vendor_spend import modal_billing_report

    with patch.dict("sys.modules", {"modal": None}), pytest.raises(
        RuntimeError, match="Modal SDK is not installed",
    ):
        await modal_billing_report(
            "ak", "as", datetime.now(UTC), datetime.now(UTC),
        )


@pytest.mark.asyncio
async def test_modal_sdk_missing_is_vendor_error():
    with patch(
        "tollbooth.authority.vendor_spend.modal_billing_report",
        AsyncMock(side_effect=RuntimeError("Modal SDK is not installed")),
    ):
        row = await fetch_modal(token_id="ak", token_secret="as", fetched_at="t")
    assert row["status"] == "error"
    assert row["configured"] is True


# --------------------------------------------------------------------------
# Snapshot: cache, isolation, contract
# --------------------------------------------------------------------------


def _all_unconfigured_http():
    def handler(method, url, kwargs):
        raise AssertionError(f"unexpected HTTP {method} {url}")
    return _Http(handler)


@pytest.mark.asyncio
async def test_unconfigured_vendors_never_fail_the_call():
    snap = await collect_vendor_spend(
        creds={}, http_client=_all_unconfigured_http(),
    )
    assert snap["success"] is True
    assert snap["vendor_spend_version"] == 1
    assert snap["cached"] is False
    assert set(snap["vendors"]) == set(VENDOR_IDS)
    for vendor_id in VENDOR_IDS:
        assert snap["vendors"][vendor_id]["status"] == "not_configured"
        assert snap["vendors"][vendor_id]["configured"] is False
    assert snap["summary"]["configured_vendors"] == 0
    assert snap["summary"]["total_vendors"] == 7
    assert snap["summary"]["patron_revenue_sats_24h"] == 0
    assert snap["summary"]["daily_burn_usd"] == 0.0


@pytest.mark.asyncio
async def test_partial_vendor_failure_does_not_fail_the_snapshot():
    def handler(method, url, kwargs):
        if "openrouter.ai" in url:
            return _resp(None, status=500, error=True, text="boom")
        if "cloudflare.com" in url:
            return _resp({"data": {"viewer": {"accounts": [{"workersInvocationsAdaptive": []}]}}})
        if "anthropic.com" in url:
            return _resp({"data": [], "has_more": False})
        raise AssertionError(url)

    snap = await collect_vendor_spend(
        creds={
            "openrouter_api_key": "or",
            "cloudflare_api_token": "cf",
            "cloudflare_account_id": "acct",
            "anthropic_admin_api_key": "adm",
        },
        horizon_monthly_plan_usd=30.0,
        http_client=_Http(handler),
    )
    assert snap["success"] is True
    assert snap["vendors"]["openrouter"]["status"] == "error"
    assert snap["vendors"]["horizon"]["status"] == "ok"
    assert snap["vendors"]["cloudflare"]["status"] == "ok"
    assert snap["vendors"]["anthropic"]["status"] == "ok"
    assert snap["summary"]["daily_burn_usd"] == pytest.approx(1.0 + 5.0 / 30.0)


@pytest.mark.asyncio
async def test_cache_hit_stale_refresh_and_force_refresh():
    calls = {"n": 0}

    def handler(method, url, kwargs):
        calls["n"] += 1
        if "openrouter.ai" in url and url.endswith("/key"):
            return _resp({"data": {"usage_daily": 2.0, "usage_monthly": 8.0}})
        if "openrouter.ai" in url:
            return _resp({"data": {"total_credits": 1, "total_usage": 1}})
        raise AssertionError(url)

    http = _Http(handler)
    first = await collect_vendor_spend(
        creds={"openrouter_api_key": "or"},
        cache_ttl_seconds=3600,
        http_client=http,
    )
    assert first["cached"] is False
    n_after_first = calls["n"]
    second = await collect_vendor_spend(
        creds={"openrouter_api_key": "or"},
        cache_ttl_seconds=3600,
        http_client=http,
    )
    assert second["cached"] is True
    assert second["fetched_at"] == first["fetched_at"]
    assert calls["n"] == n_after_first

    forced = await collect_vendor_spend(
        creds={"openrouter_api_key": "or"},
        cache_ttl_seconds=3600,
        force_refresh=True,
        http_client=http,
    )
    assert forced["cached"] is False
    assert calls["n"] > n_after_first
    replaced = await collect_vendor_spend(
        creds={"openrouter_api_key": "or"},
        cache_ttl_seconds=3600,
        http_client=http,
    )
    assert replaced["cached"] is True
    assert replaced["fetched_at"] == forced["fetched_at"]

    # TTL 0 means every call is stale.
    reset_vendor_spend_cache()
    stale_http = _Http(handler)
    await collect_vendor_spend(
        creds={"openrouter_api_key": "or"}, cache_ttl_seconds=0, http_client=stale_http,
    )
    before = calls["n"]
    again = await collect_vendor_spend(
        creds={"openrouter_api_key": "or"}, cache_ttl_seconds=0, http_client=stale_http,
    )
    assert again["cached"] is False
    assert calls["n"] > before


@pytest.mark.asyncio
async def test_horizon_vault_price_overrides_settings():
    snap = await collect_vendor_spend(
        creds={"horizon_monthly_plan_usd": "60"},
        horizon_monthly_plan_usd=30.0,
        http_client=_all_unconfigured_http(),
    )
    assert snap["vendors"]["horizon"]["projected_30d_usd"] == pytest.approx(60.0)


def test_operator_slug():
    assert operator_slug("Good Earth") == "good-earth"
    assert operator_slug("") == "unnamed"


# --------------------------------------------------------------------------
# Owner gate + registration
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_network_vendor_spend_requires_owner():
    import os
    from unittest.mock import patch as _patch

    import tollbooth.authority.tools as at

    tools: dict = {}

    def fake_slug_tool(_m, _s, _identify):
        def deco(fn):
            tools[fn.__name__] = fn
            return fn
        return deco

    from types import MethodType

    from tollbooth.runtime import OperatorRuntime

    def _passthrough_paid_tool(*_a, **_k):
        def deco(fn):
            return fn
        return deco

    rt = SimpleNamespace(
        identity_for=MagicMock(),
        operator_npub=MagicMock(return_value="npub1self"),
        _load_vault_creds=AsyncMock(return_value=({}, "")),
        holder_auth_enabled=False,
        paid_tool=_passthrough_paid_tool,
        proof_grant_revocations=AsyncMock(return_value=MagicMock()),
        operator_pubkey_hex=MagicMock(return_value="ab" * 32),
    )
    rt.prove_caller = MethodType(OperatorRuntime.prove_caller, rt)
    with _patch.dict("os.environ"), _patch.multiple(
        at, make_slug_tool=MagicMock(side_effect=fake_slug_tool),
    ):
        os.environ.pop("NEON_DATABASE_URL", None)
        at.register_authority_tools(MagicMock(), rt)
        with _patch("tollbooth.runtime.require_held_grant", AsyncMock(return_value={"err": 1})):
            refused = await tools["network_vendor_spend"]()
        assert refused["error_code"] == ErrorCode.AUTHORITY_CONSENT_REQUIRED

        with _patch("tollbooth.runtime.require_held_grant", AsyncMock(return_value=None)), \
             _patch.object(at, "_get_settings", return_value=SimpleNamespace(
                 vendor_spend_cache_ttl_seconds=3600,
                 horizon_monthly_plan_usd=0.0,
                 neon_compute_usd_per_cu_hour=0.106,
                 neon_storage_usd_per_gb_month=0.35,
                 cloudflare_workers_monthly_usd=5.0,
                 cloudflare_request_usd_per_million=0.30,
                 cloudflare_cpu_ms_usd_per_million=0.02,
                 btc_usd=0.0,
             )), \
             _patch(
                 "tollbooth.authority.vendor_spend.collect_vendor_spend",
                 AsyncMock(return_value={"success": True, "vendor_spend_version": 1}),
             ):
            ok = await tools["network_vendor_spend"](force_refresh=True)
    assert ok["success"] is True
    assert "network_vendor_spend" in tools


def test_network_vendor_spend_is_registered_as_restricted():
    from tollbooth.authority.tools import (
        AUTHORITY_TOOL_REGISTRY,
        NETWORK_VENDOR_SPEND_UUID,
    )

    identity = AUTHORITY_TOOL_REGISTRY[NETWORK_VENDOR_SPEND_UUID]
    assert identity.capability == "network_vendor_spend"
    assert identity.category == "restricted"
    assert identity.title == "Network vendor spend"
