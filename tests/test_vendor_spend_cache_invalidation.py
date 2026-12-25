"""Vendor-spend cache drops when Authority operator credentials change.

``network_vendor_spend`` keeps a one-hour process snapshot. Delivering or
forgetting operator secrets must drop that snapshot so the next read sees
the vault immediately. ``force_refresh`` must skip a still-fresh cache and
replace the stored snapshot.
"""

from __future__ import annotations

import os
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tollbooth.authority import vendor_spend
from tollbooth.authority.vendor_spend import collect_vendor_spend, reset_vendor_spend_cache
from tollbooth.credential_templates import CredentialTemplate, FieldSpec
from tollbooth.runtime import OperatorRuntime
from tollbooth.tools.courier import forget_credentials_tool, receive_credentials_tool

os.environ.setdefault(
    "TOLLBOOTH_NOSTR_OPERATOR_NSEC",
    "nsec1test000000000000000000000000000000000000000000000000000000",
)

OP = "npub1operatortestxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
SENDER = "npub1sendertestxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
OPERATOR_SERVICE = "tollbooth-authority-operator"

OP_TEMPLATE = CredentialTemplate(
    service=OPERATOR_SERVICE,
    version=1,
    fields={
        "btcpay_host": FieldSpec(required=True, sensitive=True),
        "btcpay_api_key": FieldSpec(required=True, sensitive=True),
        "btcpay_store_id": FieldSpec(required=True, sensitive=True),
        "openrouter_api_key": FieldSpec(required=False, sensitive=True),
    },
    description="Authority operator creds",
)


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
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[tuple] = []

    async def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return self.handler(method, url, kwargs)

    async def aclose(self):
        return None


def _openrouter_http():
    def handler(method, url, kwargs):
        if "openrouter.ai" in url and url.endswith("/key"):
            return _resp({"data": {"usage_daily": 2.0, "usage_monthly": 8.0}})
        if "openrouter.ai" in url:
            return _resp({"data": {"total_credits": 1, "total_usage": 1}})
        raise AssertionError(url)

    return _Http(handler)


class FakeCourier:
    def __init__(self, *, receive_result=None, forget_result=None):
        self.receive_result = receive_result or {
            "success": True, "service": OPERATOR_SERVICE,
        }
        self.forget_result = (
            forget_result if forget_result is not None else {"success": True}
        )
        self.sent: list[str] = []
        self.store_credentials = AsyncMock()
        self._exchange = SimpleNamespace(
            _credential_vault=SimpleNamespace(
                store_credentials=self.store_credentials,
                _vault_store=AsyncMock(return_value=True),
            ),
            _vault_store=AsyncMock(return_value=True),
        )
        self.forget = AsyncMock(return_value=self.forget_result)

    async def receive(self, sender_npub, service=None, nonce=None, request_tool=None):
        return dict(self.receive_result)

    async def send(self, recipient_npub, message):
        self.sent.append(message)


def _runtime(courier, *, validator=None):
    rt = OperatorRuntime(
        tool_registry={},
        operator_credential_template=OP_TEMPLATE,
        service_name="Test Authority",
    )
    rt._operator_npub = OP
    rt._courier = courier
    rt._credential_validator = validator
    rt.load_credentials = AsyncMock(return_value={
        "btcpay_host": "https://btcpay.example",
        "btcpay_api_key": "k",
        "btcpay_store_id": "s",
    })
    rt.require_caller_proof = AsyncMock(return_value=None)
    rt.proof_grant_revocations = AsyncMock(
        return_value=SimpleNamespace(revoke_all=AsyncMock()),
    )
    rt.property_store = AsyncMock(
        return_value=SimpleNamespace(clear=AsyncMock(return_value=0)),
    )
    rt.peer_grant_store = AsyncMock(
        return_value=SimpleNamespace(remove_all=AsyncMock()),
    )
    return rt


async def _seed_unconfigured_cache():
    snap = await collect_vendor_spend(creds={}, cache_ttl_seconds=3600)
    assert snap["cached"] is False
    assert snap["vendors"]["openrouter"]["configured"] is False
    assert vendor_spend._cache_payload is not None
    return snap


def _register_vendor_spend(runtime):
    import tollbooth.authority.tools as at

    tools: dict = {}

    def fake_slug_tool(_m, _s, _identify):
        def deco(fn):
            tools[fn.__name__] = fn
            return fn
        return deco

    def _passthrough_paid_tool(*_a, **_k):
        def deco(fn):
            return fn
        return deco

    runtime.identity_for = MagicMock()
    runtime.operator_npub = MagicMock(return_value=OP)
    runtime.paid_tool = _passthrough_paid_tool
    runtime.prove_caller = MethodType(OperatorRuntime.prove_caller, runtime)
    runtime.operator_pubkey_hex = MagicMock(return_value="ab" * 32)

    with patch.dict("os.environ"), patch.multiple(
        at, make_slug_tool=MagicMock(side_effect=fake_slug_tool),
    ):
        os.environ.pop("NEON_DATABASE_URL", None)
        at.register_authority_tools(MagicMock(), runtime)
    return tools


_SETTINGS = SimpleNamespace(
    vendor_spend_cache_ttl_seconds=3600,
    horizon_monthly_plan_usd=0.0,
    neon_compute_usd_per_cu_hour=0.106,
    neon_storage_usd_per_gb_month=0.35,
    cloudflare_workers_monthly_usd=5.0,
    cloudflare_request_usd_per_million=0.30,
    cloudflare_cpu_ms_usd_per_million=0.02,
    btc_usd=0.0,
)


@pytest.mark.asyncio
async def test_receive_credentials_drops_vendor_spend_cache():
    await _seed_unconfigured_cache()
    rt = _runtime(FakeCourier())

    result = await receive_credentials_tool(
        rt, SENDER, OPERATOR_SERVICE, "nonce",
        service_name="Authority", slug="authority",
    )
    assert result["success"] is True
    assert vendor_spend._cache_payload is None

    refreshed = await collect_vendor_spend(
        creds={"openrouter_api_key": "or"},
        cache_ttl_seconds=3600,
        http_client=_openrouter_http(),
    )
    assert refreshed["cached"] is False
    assert refreshed["vendors"]["openrouter"]["configured"] is True
    assert refreshed["vendors"]["openrouter"]["status"] == "ok"


@pytest.mark.asyncio
async def test_forget_credentials_drops_vendor_spend_cache():
    await collect_vendor_spend(
        creds={"openrouter_api_key": "or"},
        cache_ttl_seconds=3600,
        http_client=_openrouter_http(),
    )
    assert vendor_spend._cache_payload is not None
    assert vendor_spend._cache_payload["vendors"]["openrouter"]["configured"] is True

    rt = _runtime(FakeCourier())
    result = await forget_credentials_tool(rt, OPERATOR_SERVICE, OP)
    assert result["success"] is True
    assert vendor_spend._cache_payload is None

    refreshed = await collect_vendor_spend(creds={}, cache_ttl_seconds=3600)
    assert refreshed["cached"] is False
    assert refreshed["vendors"]["openrouter"]["configured"] is False


@pytest.mark.asyncio
async def test_rejected_receive_drops_vendor_spend_cache():
    await _seed_unconfigured_cache()
    rt = _runtime(FakeCourier(), validator=lambda creds: ["api_key looks wrong"])

    result = await receive_credentials_tool(
        rt, SENDER, OPERATOR_SERVICE, "nonce",
        service_name="Authority", slug="authority",
    )
    assert result["success"] is False
    assert vendor_spend._cache_payload is None


@pytest.mark.asyncio
async def test_operator_vault_write_drops_vendor_spend_cache():
    await _seed_unconfigured_cache()
    courier = FakeCourier()
    rt = _runtime(courier)

    ok = await rt.store_patron_session(
        OP, {"openrouter_api_key": "or"}, service=OPERATOR_SERVICE,
    )
    assert ok is True
    assert vendor_spend._cache_payload is None


@pytest.mark.asyncio
async def test_patron_vault_write_leaves_vendor_spend_cache():
    seeded = await _seed_unconfigured_cache()
    courier = FakeCourier()
    rt = _runtime(courier)
    rt._patron_credential_template = CredentialTemplate(
        service="patron-svc",
        version=1,
        fields={"token": FieldSpec(required=True, sensitive=True)},
    )

    ok = await rt.store_patron_session(
        SENDER, {"token": "t"}, service="patron-svc",
    )
    assert ok is True
    assert vendor_spend._cache_payload is not None
    assert vendor_spend._cache_payload["fetched_at"] == seeded["fetched_at"]


@pytest.mark.asyncio
async def test_force_refresh_replaces_fresh_hour_cache():
    first = await collect_vendor_spend(creds={}, cache_ttl_seconds=3600)
    assert first["cached"] is False
    assert first["vendors"]["openrouter"]["configured"] is False

    cached = await collect_vendor_spend(
        creds={"openrouter_api_key": "or"},
        cache_ttl_seconds=3600,
        http_client=_openrouter_http(),
    )
    assert cached["cached"] is True
    assert cached["vendors"]["openrouter"]["configured"] is False
    assert cached["fetched_at"] == first["fetched_at"]

    forced = await collect_vendor_spend(
        creds={"openrouter_api_key": "or"},
        cache_ttl_seconds=3600,
        force_refresh=True,
        http_client=_openrouter_http(),
    )
    assert forced["cached"] is False
    assert forced["vendors"]["openrouter"]["configured"] is True
    assert forced["vendors"]["openrouter"]["status"] == "ok"

    replaced = await collect_vendor_spend(
        creds={},
        cache_ttl_seconds=3600,
    )
    assert replaced["cached"] is True
    assert replaced["vendors"]["openrouter"]["configured"] is True
    assert replaced["fetched_at"] == forced["fetched_at"]


@pytest.mark.asyncio
async def test_network_vendor_spend_sees_delivered_secrets_without_waiting():
    creds_box = {"creds": {}}
    rt = _runtime(FakeCourier())
    rt._load_vault_creds = AsyncMock(side_effect=lambda *_a, **_k: (creds_box["creds"], ""))
    tools = _register_vendor_spend(rt)

    import tollbooth.authority.tools as at

    with patch("tollbooth.runtime.require_held_grant", AsyncMock(return_value=None)), \
         patch.object(at, "_get_settings", return_value=_SETTINGS):
        first = await tools["network_vendor_spend"]()
        assert first["success"] is True
        assert first["cached"] is False
        assert first["vendors"]["openrouter"]["configured"] is False

        stale = await tools["network_vendor_spend"]()
        assert stale["cached"] is True
        assert stale["vendors"]["openrouter"]["configured"] is False

        creds_box["creds"] = {"openrouter_api_key": "or"}
        delivered = await receive_credentials_tool(
            rt, SENDER, OPERATOR_SERVICE, "nonce",
            service_name="Authority", slug="authority",
        )
        assert delivered["success"] is True

        with patch("httpx.AsyncClient", return_value=_openrouter_http()):
            after = await tools["network_vendor_spend"]()
        assert after["cached"] is False
        assert after["vendors"]["openrouter"]["configured"] is True

        forced_http = _openrouter_http()
        with patch("httpx.AsyncClient", return_value=forced_http):
            forced = await tools["network_vendor_spend"](force_refresh=True)
        assert forced["cached"] is False
        assert forced["vendors"]["openrouter"]["configured"] is True
        assert forced_http.calls
