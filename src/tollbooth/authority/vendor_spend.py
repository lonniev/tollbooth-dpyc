"""Fleet vendor spend — owner view of daily burn across the DPYC stack.

``network_vendor_spend`` is the Authority's companion to
``network_persistence_health``: one owner-gated read that prices Horizon,
Neon, Cloudflare, OpenRouter, Anthropic, Modal, and BTCPay into a stable
JSON contract (``vendor_spend_version: 1``) Pricing Studio can render.

A missing key is a calm ``configured: false`` on that vendor, never a
failed call. One vendor's HTTP error stays on that vendor. The snapshot
is cached in process memory (default one hour) and refreshed on the next
request when stale; ``force_refresh`` skips the cache and replaces the
stored snapshot. Operator credential writes (Secure Courier delivery,
field rotation, or forget) drop the cache so the next read sees the vault
immediately. There is no background daemon — Horizon freezes a process
between requests.

Secrets are OPTIONAL Authority credentials delivered via Secure Courier
and read from the operator vault, never from the iPad and never required
as env. Read-only scopes only. Non-secret list prices and the Horizon
plan floor live on :class:`~tollbooth.authority.settings.AuthoritySettings`.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import UTC, datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)

VENDOR_SPEND_VERSION = 1
VENDOR_IDS: tuple[str, ...] = (
    "horizon",
    "neon",
    "cloudflare",
    "openrouter",
    "anthropic",
    "modal",
    "btcpay",
)
VENDOR_NAMES: dict[str, str] = {
    "horizon": "Prefect Horizon",
    "neon": "Neon",
    "cloudflare": "Cloudflare",
    "openrouter": "OpenRouter",
    "anthropic": "Anthropic",
    "modal": "Modal",
    "btcpay": "BTCPay Server",
}

OPENROUTER_API = "https://openrouter.ai/api/v1"
ANTHROPIC_API = "https://api.anthropic.com"
CLOUDFLARE_GRAPHQL = "https://api.cloudflare.com/client/v4/graphql"
ANTHROPIC_VERSION = "2023-06-01"
ANTHROPIC_ANALYTICS_BETA = "analytics-usage-cost-2026-08-24"

_SLUG_RE = re.compile(r"[^a-z0-9]+")

# Process-local snapshot. One Authority per process; a cold start simply
# refetches. Tests call :func:`reset_vendor_spend_cache`.
_cache_payload: dict[str, Any] | None = None
_cache_stored_at: float = 0.0


def reset_vendor_spend_cache() -> None:
    """Drop the in-memory snapshot.

    Called by tests, by ``force_refresh``, and whenever Authority operator
    credentials are stored, rotated, or forgotten.
    """
    global _cache_payload, _cache_stored_at
    _cache_payload = None
    _cache_stored_at = 0.0


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso(moment: datetime | None = None) -> str:
    stamp = moment or _utc_now()
    return stamp.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    number = _as_float(value)
    return None if number is None else int(number)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def operator_slug(name: str) -> str:
    """Turn a vendor resource name into a stable operator slug."""
    slug = _SLUG_RE.sub("-", (name or "").strip().lower()).strip("-")
    return slug or "unnamed"


def _blank_vendor(
    vendor_id: str,
    *,
    configured: bool,
    status: str,
    fetched_at: str,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "id": vendor_id,
        "name": VENDOR_NAMES[vendor_id],
        "configured": configured,
        "status": status,
        "error": error,
        "fetched_at": fetched_at,
        "daily_cost_usd": None,
        "idle_floor_usd": None,
        "demand_cost_usd": None,
        "projected_30d_usd": None,
        "estimated": False,
        "details": {},
        "by_operator": {},
    }


def _not_configured(vendor_id: str, fetched_at: str, hint: str) -> dict[str, Any]:
    row = _blank_vendor(
        vendor_id, configured=False, status="not_configured", fetched_at=fetched_at,
    )
    row["details"] = {"hint": hint}
    return row


def _failed(vendor_id: str, fetched_at: str, error: str) -> dict[str, Any]:
    return _blank_vendor(
        vendor_id,
        configured=True,
        status="error",
        fetched_at=fetched_at,
        error=error[:300],
    )


def _priced(
    vendor_id: str,
    fetched_at: str,
    *,
    daily_cost_usd: float | None,
    idle_floor_usd: float | None,
    demand_cost_usd: float | None,
    projected_30d_usd: float | None,
    estimated: bool,
    details: dict[str, Any],
    by_operator: dict[str, float] | None = None,
) -> dict[str, Any]:
    row = _blank_vendor(
        vendor_id, configured=True, status="ok", fetched_at=fetched_at,
    )
    row.update(
        daily_cost_usd=daily_cost_usd,
        idle_floor_usd=idle_floor_usd,
        demand_cost_usd=demand_cost_usd,
        projected_30d_usd=projected_30d_usd,
        estimated=estimated,
        details=details,
        by_operator=by_operator or {},
    )
    return row


def _cred(creds: dict[str, str], *keys: str) -> str:
    for key in keys:
        value = (creds.get(key) or "").strip()
        if value:
            return value
    return ""


async def _http_json(
    client: Any,
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> Any:
    resp = await client.request(
        method, url, headers=headers, params=params, json=json_body,
    )
    if resp.is_error:
        body = (resp.text or "")[:200].strip()
        raise RuntimeError(f"{method} {url} {resp.status_code}: {body}")
    if not resp.content:
        return None
    return resp.json()


# ---------------------------------------------------------------------------
# Vendor adapters
# ---------------------------------------------------------------------------


def fetch_horizon(
    *,
    monthly_plan_usd: float,
    fetched_at: str,
) -> dict[str, Any]:
    """Static Horizon plan floor. Unset or 0 means the vendor is not configured."""
    if monthly_plan_usd <= 0:
        return _not_configured(
            "horizon",
            fetched_at,
            "Set HORIZON_MONTHLY_PLAN_USD (or deliver horizon_monthly_plan_usd "
            "via Secure Courier) to the Horizon plan's monthly price.",
        )
    daily = monthly_plan_usd / 30.0
    return _priced(
        "horizon",
        fetched_at,
        daily_cost_usd=daily,
        idle_floor_usd=daily,
        demand_cost_usd=0.0,
        projected_30d_usd=monthly_plan_usd,
        estimated=True,
        details={
            "monthly_plan_usd": monthly_plan_usd,
            "source": "static_plan_price",
        },
    )


async def fetch_neon(
    *,
    api_key: str,
    org_id: str,
    compute_usd_per_cu_hour: float,
    storage_usd_per_gb_month: float,
    fetched_at: str,
) -> dict[str, Any]:
    """Reuse NeonAdminClient; estimate dollars from consumption × list price."""
    if not api_key:
        return _not_configured(
            "neon",
            fetched_at,
            "Deliver neon_api_key (org-scoped, read-only) via Secure Courier "
            "to price Neon projects. Pairs with neon_org_id.",
        )
    from tollbooth.authority.neon_admin import NeonAdminClient

    client = NeonAdminClient(api_key, org_id=org_id)
    try:
        usage = await client.project_usage()
    except Exception as exc:  # noqa: BLE001 — isolate this vendor
        return _failed("neon", fetched_at, f"Neon API read failed: {exc}")

    now = _utc_now()
    day = max(now.day, 1)
    projects: list[dict[str, Any]] = []
    by_operator: dict[str, float] = {}
    mtd_cost = 0.0
    storage_daily = 0.0
    compute_daily = 0.0
    for row in usage:
        compute_hours = (
            None if row.compute_seconds_used is None
            else row.compute_seconds_used / 3600.0
        )
        storage_gb = (
            None if row.storage_bytes is None
            else row.storage_bytes / 1_000_000_000.0
        )
        compute_cost = (
            0.0 if compute_hours is None
            else compute_hours * compute_usd_per_cu_hour
        )
        storage_cost = (
            0.0 if storage_gb is None
            else storage_gb * storage_usd_per_gb_month
        )
        project_mtd = compute_cost + storage_cost
        project_daily = project_mtd / day
        mtd_cost += project_mtd
        compute_daily += compute_cost / day
        storage_daily += storage_cost / day
        slug = operator_slug(row.name)
        by_operator[slug] = round(by_operator.get(slug, 0.0) + project_daily, 6)
        detail = row.to_dict()
        detail["estimated_mtd_usd"] = round(project_mtd, 6)
        detail["estimated_daily_usd"] = round(project_daily, 6)
        projects.append(detail)

    daily = mtd_cost / day
    details: dict[str, Any] = {
        "projects": projects,
        "project_count": len(projects),
        "compute_usd_per_cu_hour": compute_usd_per_cu_hour,
        "storage_usd_per_gb_month": storage_usd_per_gb_month,
        "month_to_date_usd": round(mtd_cost, 6),
    }
    if client.last_usage_note:
        details["usage_note"] = client.last_usage_note
    return _priced(
        "neon",
        fetched_at,
        daily_cost_usd=round(daily, 6),
        idle_floor_usd=round(storage_daily, 6),
        demand_cost_usd=round(compute_daily, 6),
        projected_30d_usd=round(daily * 30.0, 6),
        estimated=True,
        details=details,
        by_operator=by_operator,
    )


async def fetch_btcpay(
    *,
    host: str,
    api_key: str,
    store_id: str,
    btc_usd: float,
    fetched_at: str,
    client: Any | None = None,
) -> dict[str, Any]:
    """Read-only settled invoices; reports patron revenue, not a vendor bill."""
    if not (host and api_key and store_id):
        return _not_configured(
            "btcpay",
            fetched_at,
            "Deliver BTCPay host, API key (btcpay.store.canviewinvoices), and "
            "store id via Secure Courier to read settled invoices.",
        )
    from tollbooth.btcpay_client import BTCPayClient

    own_client = client is None
    btcpay = client or BTCPayClient(host, api_key, store_id)
    try:
        now = _utc_now()
        day_ago = now - timedelta(hours=24)
        month_ago = now - timedelta(days=30)
        invoices_30d = await btcpay.list_invoices(
            status="Settled",
            start_date=month_ago,
            end_date=now,
        )
    except Exception as exc:  # noqa: BLE001
        return _failed("btcpay", fetched_at, f"BTCPay invoice read failed: {exc}")
    finally:
        if own_client:
            await btcpay.close()

    sats_24h = 0
    sats_30d = 0
    count_24h = 0
    count_30d = 0
    cutoff_24h = day_ago.timestamp()
    for invoice in invoices_30d:
        if not isinstance(invoice, dict):
            continue
        sats = _invoice_sats(invoice)
        created = _invoice_created(invoice)
        count_30d += 1
        sats_30d += sats
        if created is None or created >= cutoff_24h:
            count_24h += 1
            sats_24h += sats

    usd_24h = None if btc_usd <= 0 else round(sats_24h / 100_000_000.0 * btc_usd, 6)
    return _priced(
        "btcpay",
        fetched_at,
        daily_cost_usd=0.0,
        idle_floor_usd=0.0,
        demand_cost_usd=0.0,
        projected_30d_usd=0.0,
        estimated=False,
        details={
            "settled_invoices_24h": count_24h,
            "settled_invoices_30d": count_30d,
            "settled_sats_24h": sats_24h,
            "settled_sats_30d": sats_30d,
            "patron_revenue_usd_24h": usd_24h,
        },
    )


def _invoice_created(invoice: dict[str, Any]) -> float | None:
    raw = invoice.get("createdTime", invoice.get("created_time"))
    if isinstance(raw, (int, float)):
        # BTCPay uses unix seconds; tolerate milliseconds.
        return float(raw) / 1000.0 if raw > 10_000_000_000 else float(raw)
    if isinstance(raw, str) and raw:
        try:
            return datetime.fromisoformat(raw).timestamp()
        except ValueError:
            return None
    return None


def _invoice_sats(invoice: dict[str, Any]) -> int:
    amount = _as_float(invoice.get("amount")) or 0.0
    currency = str(invoice.get("currency") or "SATS").upper()
    if currency in {"SATS", "SAT", "SATOSHIS"}:
        return int(amount)
    if currency == "BTC":
        return int(amount * 100_000_000)
    if currency == "USD":
        # Dollar invoices cannot be turned into sats without a rate; count 0
        # sats and leave the dollar figure in details via the raw amount.
        return 0
    return int(amount)


async def fetch_openrouter(
    client: Any,
    *,
    api_key: str,
    fetched_at: str,
) -> dict[str, Any]:
    if not api_key:
        return _not_configured(
            "openrouter",
            fetched_at,
            "Deliver a read-only openrouter_api_key via Secure Courier to read "
            "key usage and account credits.",
        )
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    try:
        key_payload = await _http_json(
            client, "GET", f"{OPENROUTER_API}/key", headers=headers,
        )
        credits_payload: Any = None
        credits_error = ""
        try:
            credits_payload = await _http_json(
                client, "GET", f"{OPENROUTER_API}/credits", headers=headers,
            )
        except Exception as exc:  # noqa: BLE001 — credits needs a management key
            credits_error = str(exc)[:200]
    except Exception as exc:  # noqa: BLE001
        return _failed("openrouter", fetched_at, f"OpenRouter read failed: {exc}")

    key_data = key_payload.get("data") if isinstance(key_payload, dict) else {}
    if not isinstance(key_data, dict):
        key_data = {}
    credits_data = {}
    if isinstance(credits_payload, dict):
        inner = credits_payload.get("data", credits_payload)
        if isinstance(inner, dict):
            credits_data = inner

    daily = _as_float(key_data.get("usage_daily")) or 0.0
    monthly = _as_float(key_data.get("usage_monthly"))
    details = {
        "usage": _as_float(key_data.get("usage")),
        "usage_daily": daily,
        "usage_weekly": _as_float(key_data.get("usage_weekly")),
        "usage_monthly": monthly,
        "limit": _as_float(key_data.get("limit")),
        "limit_remaining": _as_float(key_data.get("limit_remaining")),
        "limit_reset": key_data.get("limit_reset"),
        "total_credits": _as_float(credits_data.get("total_credits")),
        "total_usage": _as_float(credits_data.get("total_usage")),
    }
    if credits_error:
        details["credits_note"] = credits_error
    projected = monthly if monthly is not None else daily * 30.0
    return _priced(
        "openrouter",
        fetched_at,
        daily_cost_usd=daily,
        idle_floor_usd=0.0,
        demand_cost_usd=daily,
        projected_30d_usd=projected,
        estimated=False,
        details=details,
    )


async def fetch_anthropic(
    client: Any,
    *,
    admin_api_key: str,
    fetched_at: str,
) -> dict[str, Any]:
    if not admin_api_key:
        return _not_configured(
            "anthropic",
            fetched_at,
            "Deliver a read-only anthropic_admin_api_key via Secure Courier "
            "to read organization usage and cost reports.",
        )
    now = _utc_now()
    start_24h = now - timedelta(hours=24)
    start_30d = now - timedelta(days=30)
    headers = {
        "x-api-key": admin_api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "anthropic-beta": ANTHROPIC_ANALYTICS_BETA,
        "Accept": "application/json",
    }
    try:
        cost_24h, usage_24h = await _anthropic_window(
            client, headers, start_24h, now,
        )
        cost_30d, _usage_30d = await _anthropic_window(
            client, headers, start_30d, now,
        )
    except Exception as exc:  # noqa: BLE001
        # Fall back to the legacy cost/usage reports when analytics is unavailable.
        try:
            cost_24h, usage_24h = await _anthropic_legacy_window(
                client, admin_api_key, start_24h, now,
            )
            cost_30d, _usage_30d = await _anthropic_legacy_window(
                client, admin_api_key, start_30d, now,
            )
        except Exception as legacy_exc:  # noqa: BLE001
            return _failed(
                "anthropic",
                fetched_at,
                f"Anthropic read failed: {exc}; legacy: {legacy_exc}",
            )

    daily = cost_24h
    projected = cost_30d if cost_30d else daily * 30.0
    return _priced(
        "anthropic",
        fetched_at,
        daily_cost_usd=round(daily, 6),
        idle_floor_usd=0.0,
        demand_cost_usd=round(daily, 6),
        projected_30d_usd=round(projected, 6),
        estimated=False,
        details={
            "cost_usd_24h": round(cost_24h, 6),
            "cost_usd_30d": round(cost_30d, 6),
            "usage": usage_24h,
        },
    )


async def _anthropic_pages(
    client: Any,
    url: str,
    headers: dict[str, str],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    page = ""
    seen: set[str] = set()
    while True:
        page_params = dict(params)
        if page:
            page_params["page"] = page
        data = await _http_json(
            client, "GET", url, headers=headers, params=page_params,
        )
        chunk = (data.get("data") if isinstance(data, dict) else None) or []
        for row in chunk:
            if isinstance(row, dict):
                rows.append(row)
        next_page = ""
        if isinstance(data, dict):
            next_page = str(data.get("next_page") or "")
            if not next_page and data.get("has_more") and chunk:
                # Some pages expose only has_more; stop rather than invent a cursor.
                break
        if not next_page or next_page in seen:
            break
        seen.add(next_page)
        page = next_page
    return rows


def _cents_to_usd(amount: Any) -> float:
    value = _as_float(amount) or 0.0
    return value / 100.0


async def _anthropic_window(
    client: Any,
    headers: dict[str, str],
    start: datetime,
    end: datetime,
) -> tuple[float, dict[str, Any]]:
    params = {
        "starting_at": _iso(start),
        "ending_at": _iso(end),
        "limit": 100,
    }
    cost_rows = await _anthropic_pages(
        client, f"{ANTHROPIC_API}/v1/organizations/analytics/cost", headers, params,
    )
    usage_rows = await _anthropic_pages(
        client, f"{ANTHROPIC_API}/v1/organizations/analytics/usage", headers, params,
    )
    cost_usd = 0.0
    for row in cost_rows:
        cost = _as_dict(row.get("cost"))
        cost_usd += _cents_to_usd(cost.get("amount"))
    usage = {
        "requests": 0,
        "total_tokens": 0,
        "uncached_input_tokens": 0,
        "output_tokens": 0,
    }
    for row in usage_rows:
        metrics = _as_dict(row.get("usage"))
        for key in usage:
            usage[key] += _as_int(metrics.get(key)) or 0
    return cost_usd, usage


async def _anthropic_legacy_window(
    client: Any,
    admin_api_key: str,
    start: datetime,
    end: datetime,
) -> tuple[float, dict[str, Any]]:
    headers = {
        "x-api-key": admin_api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "Accept": "application/json",
    }
    params = {
        "starting_at": _iso(start),
        "ending_at": _iso(end),
        "bucket_width": "1d",
        "limit": 31,
    }
    cost_rows = await _anthropic_pages(
        client, f"{ANTHROPIC_API}/v1/organizations/cost_report", headers, params,
    )
    usage_rows = await _anthropic_pages(
        client,
        f"{ANTHROPIC_API}/v1/organizations/usage_report/messages",
        headers,
        {**params, "bucket_width": "1d"},
    )
    cost_usd = 0.0
    for row in cost_rows:
        # Legacy buckets nest results; tolerate both shapes.
        raw_results = row.get("results")
        results = raw_results if isinstance(raw_results, list) else [row]
        for item in results:
            if isinstance(item, dict):
                cost_usd += _cents_to_usd(item.get("amount") or item.get("cost"))
    usage = {"requests": 0, "total_tokens": 0, "uncached_input_tokens": 0, "output_tokens": 0}
    for row in usage_rows:
        raw_results = row.get("results")
        results = raw_results if isinstance(raw_results, list) else [row]
        for item in results:
            if not isinstance(item, dict):
                continue
            usage["uncached_input_tokens"] += _as_int(item.get("uncached_input_tokens")) or 0
            usage["output_tokens"] += _as_int(item.get("output_tokens")) or 0
            usage["total_tokens"] += (
                (_as_int(item.get("uncached_input_tokens")) or 0)
                + (_as_int(item.get("output_tokens")) or 0)
                + (_as_int(item.get("cache_read_input_tokens")) or 0)
            )
    return cost_usd, usage


_WORKERS_QUERY = """
query GetWorkersAnalytics($accountTag: string, $datetimeStart: string, $datetimeEnd: string, $limit: Int!) {
  viewer {
    accounts(filter: {accountTag: $accountTag}) {
      workersInvocationsAdaptive(limit: $limit, filter: {
        datetime_geq: $datetimeStart,
        datetime_leq: $datetimeEnd
      }) {
        sum { requests errors subrequests }
        quantiles { cpuTimeP50 }
        dimensions { scriptName }
      }
    }
  }
}
"""


async def fetch_cloudflare(
    client: Any,
    *,
    api_token: str,
    account_id: str,
    monthly_plan_usd: float,
    request_usd_per_million: float,
    cpu_ms_usd_per_million: float,
    fetched_at: str,
) -> dict[str, Any]:
    if not (api_token and account_id):
        return _not_configured(
            "cloudflare",
            fetched_at,
            "Deliver a read-only cloudflare_api_token (Account Analytics Read) "
            "and cloudflare_account_id via Secure Courier.",
        )
    now = _utc_now()
    start = now - timedelta(hours=24)
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    limit = 10000
    try:
        payload = await _http_json(
            client,
            "POST",
            CLOUDFLARE_GRAPHQL,
            headers=headers,
            json_body={
                "query": _WORKERS_QUERY,
                "variables": {
                    "accountTag": account_id,
                    "datetimeStart": _iso(start),
                    "datetimeEnd": _iso(now),
                    "limit": limit,
                },
            },
        )
    except Exception as exc:  # noqa: BLE001
        return _failed("cloudflare", fetched_at, f"Cloudflare GraphQL failed: {exc}")

    if isinstance(payload, dict) and payload.get("errors"):
        return _failed(
            "cloudflare",
            fetched_at,
            f"Cloudflare GraphQL errors: {str(payload.get('errors'))[:200]}",
        )

    rows: list[Any] = []
    try:
        accounts = payload["data"]["viewer"]["accounts"]
        if accounts:
            rows = accounts[0].get("workersInvocationsAdaptive") or []
    except (KeyError, TypeError, IndexError):
        rows = []

    by_script: dict[str, dict[str, float]] = {}
    total_requests = 0.0
    total_errors = 0.0
    total_cpu_ms = 0.0
    for row in rows:
        if not isinstance(row, dict):
            continue
        dims = _as_dict(row.get("dimensions"))
        sums = _as_dict(row.get("sum"))
        quants = _as_dict(row.get("quantiles"))
        name = str(dims.get("scriptName") or "unnamed")
        requests = _as_float(sums.get("requests")) or 0.0
        errors = _as_float(sums.get("errors")) or 0.0
        cpu_p50 = _as_float(quants.get("cpuTimeP50")) or 0.0
        # Cloudflare reports CPU quantiles in microseconds.
        cpu_ms = requests * cpu_p50 / 1000.0
        bucket = by_script.setdefault(
            name, {"requests": 0.0, "errors": 0.0, "cpu_ms": 0.0},
        )
        bucket["requests"] += requests
        bucket["errors"] += errors
        bucket["cpu_ms"] += cpu_ms
        total_requests += requests
        total_errors += errors
        total_cpu_ms += cpu_ms

    demand = (
        (total_requests / 1_000_000.0) * request_usd_per_million
        + (total_cpu_ms / 1_000_000.0) * cpu_ms_usd_per_million
    )
    idle = monthly_plan_usd / 30.0 if monthly_plan_usd > 0 else 0.0
    daily = idle + demand
    by_operator: dict[str, float] = {}
    workers = []
    for name, metrics in sorted(by_script.items()):
        worker_demand = (
            (metrics["requests"] / 1_000_000.0) * request_usd_per_million
            + (metrics["cpu_ms"] / 1_000_000.0) * cpu_ms_usd_per_million
        )
        slug = operator_slug(name)
        by_operator[slug] = round(by_operator.get(slug, 0.0) + worker_demand, 6)
        workers.append({
            "script_name": name,
            "requests": int(metrics["requests"]),
            "errors": int(metrics["errors"]),
            "cpu_ms": round(metrics["cpu_ms"], 3),
            "estimated_demand_usd": round(worker_demand, 6),
        })
    details: dict[str, Any] = {
        "requests_24h": int(total_requests),
        "errors_24h": int(total_errors),
        "cpu_ms_24h": round(total_cpu_ms, 3),
        "workers": workers,
        "monthly_plan_usd": monthly_plan_usd,
        "request_usd_per_million": request_usd_per_million,
        "cpu_ms_usd_per_million": cpu_ms_usd_per_million,
    }
    if len(rows) >= limit:
        details["truncated"] = True
        details["limit"] = limit
    return _priced(
        "cloudflare",
        fetched_at,
        daily_cost_usd=round(daily, 6),
        idle_floor_usd=round(idle, 6),
        demand_cost_usd=round(demand, 6),
        projected_30d_usd=round(daily * 30.0, 6),
        estimated=True,
        details=details,
        by_operator=by_operator,
    )


async def fetch_modal(
    *,
    token_id: str,
    token_secret: str,
    fetched_at: str,
) -> dict[str, Any]:
    if not (token_id and token_secret):
        return _not_configured(
            "modal",
            fetched_at,
            "Deliver modal_token_id and modal_token_secret via Secure Courier "
            "to read workspace billing. Billing reports need a Team or "
            "Enterprise plan.",
        )
    now = _utc_now()
    start = now - timedelta(hours=24)
    try:
        report = await modal_billing_report(token_id, token_secret, start, now)
    except Exception as exc:  # noqa: BLE001
        return _failed("modal", fetched_at, f"Modal billing read failed: {exc}")

    daily = 0.0
    by_operator: dict[str, float] = {}
    items = []
    for item in report:
        cost = _as_float(item.get("cost")) or 0.0
        daily += cost
        label = str(item.get("description") or item.get("object_id") or "unnamed")
        slug = operator_slug(label)
        by_operator[slug] = round(by_operator.get(slug, 0.0) + cost, 6)
        items.append({
            "object_id": item.get("object_id"),
            "description": item.get("description"),
            "environment_name": item.get("environment_name"),
            "cost_usd": cost,
        })
    return _priced(
        "modal",
        fetched_at,
        daily_cost_usd=round(daily, 6),
        idle_floor_usd=0.0,
        demand_cost_usd=round(daily, 6),
        projected_30d_usd=round(daily * 30.0, 6),
        estimated=False,
        details={"items": items, "item_count": len(items)},
        by_operator=by_operator,
    )


async def modal_billing_report(
    token_id: str,
    token_secret: str,
    start: datetime,
    end: datetime,
) -> list[dict[str, Any]]:
    """Read Modal workspace billing through the optional SDK.

    Modal exposes billing over gRPC, not a public REST route. The adapter
    lazy-imports ``modal`` so Authorities that never opt in do not need it.
    Tests replace this function.
    """
    import asyncio
    import os

    try:
        import modal
    except ImportError as exc:
        raise RuntimeError(
            "Modal SDK is not installed on this Authority; install the "
            "tollbooth-dpyc[modal] extra to read workspace billing."
        ) from exc

    def _run() -> list[dict[str, Any]]:
        previous_id = os.environ.get("MODAL_TOKEN_ID")
        previous_secret = os.environ.get("MODAL_TOKEN_SECRET")
        os.environ["MODAL_TOKEN_ID"] = token_id
        os.environ["MODAL_TOKEN_SECRET"] = token_secret
        try:
            workspace = modal.Workspace.from_context()
            rows = workspace.billing.report(start=start, end=end, resolution="h")
        finally:
            if previous_id is None:
                os.environ.pop("MODAL_TOKEN_ID", None)
            else:
                os.environ["MODAL_TOKEN_ID"] = previous_id
            if previous_secret is None:
                os.environ.pop("MODAL_TOKEN_SECRET", None)
            else:
                os.environ["MODAL_TOKEN_SECRET"] = previous_secret
        out: list[dict[str, Any]] = []
        for row in rows:
            out.append({
                "object_id": getattr(row, "object_id", None),
                "description": getattr(row, "description", None),
                "environment_name": getattr(row, "environment_name", None),
                "cost": float(getattr(row, "cost", 0) or 0),
            })
        return out

    return await asyncio.to_thread(_run)


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------


def _horizon_monthly(creds: dict[str, str], settings_monthly: float) -> float:
    vaulted = _as_float(_cred(creds, "horizon_monthly_plan_usd"))
    if vaulted is not None and vaulted > 0:
        return vaulted
    return float(settings_monthly or 0.0)


def _summarize(
    vendors: dict[str, dict[str, Any]],
    *,
    btc_usd: float,
) -> dict[str, Any]:
    daily = 0.0
    idle = 0.0
    demand = 0.0
    projected = 0.0
    configured = 0
    for vendor_id, row in vendors.items():
        if row.get("configured"):
            configured += 1
        if vendor_id == "btcpay":
            continue
        if row.get("status") != "ok":
            continue
        daily += float(row.get("daily_cost_usd") or 0.0)
        idle += float(row.get("idle_floor_usd") or 0.0)
        demand += float(row.get("demand_cost_usd") or 0.0)
        projected += float(row.get("projected_30d_usd") or 0.0)
    btcpay = vendors.get("btcpay") or {}
    details = _as_dict(btcpay.get("details"))
    sats = int(details.get("settled_sats_24h") or 0) if btcpay.get("status") == "ok" else 0
    usd = None
    if btcpay.get("status") == "ok":
        usd = details.get("patron_revenue_usd_24h")
        if usd is None and btc_usd > 0:
            usd = round(sats / 100_000_000.0 * btc_usd, 6)
    return {
        "daily_burn_usd": round(daily, 6),
        "idle_floor_usd": round(idle, 6),
        "demand_cost_usd": round(demand, 6),
        "projected_30d_usd": round(projected, 6),
        "patron_revenue_sats_24h": sats,
        "patron_revenue_usd_24h": usd,
        "configured_vendors": configured,
        "total_vendors": len(VENDOR_IDS),
    }


async def collect_vendor_spend(
    *,
    creds: dict[str, str],
    cache_ttl_seconds: int = 3600,
    force_refresh: bool = False,
    horizon_monthly_plan_usd: float = 0.0,
    neon_compute_usd_per_cu_hour: float = 0.106,
    neon_storage_usd_per_gb_month: float = 0.35,
    cloudflare_workers_monthly_usd: float = 5.0,
    cloudflare_request_usd_per_million: float = 0.30,
    cloudflare_cpu_ms_usd_per_million: float = 0.02,
    btc_usd: float = 0.0,
    http_client: Any | None = None,
) -> dict[str, Any]:
    """Return the version-1 vendor spend snapshot, from cache when fresh."""
    global _cache_payload, _cache_stored_at

    ttl = max(int(cache_ttl_seconds), 0)
    now_mono = time.monotonic()
    if force_refresh:
        reset_vendor_spend_cache()
    elif (
        _cache_payload is not None
        and ttl > 0
        and (now_mono - _cache_stored_at) < ttl
    ):
        cached = dict(_cache_payload)
        cached["cached"] = True
        cached["success"] = True
        return cached

    fetched_at = _iso()
    monthly = _horizon_monthly(creds, horizon_monthly_plan_usd)

    import httpx

    own_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=15.0)
    try:
        vendors: dict[str, dict[str, Any]] = {}
        vendors["horizon"] = fetch_horizon(
            monthly_plan_usd=monthly, fetched_at=fetched_at,
        )
        vendors["neon"] = await fetch_neon(
            api_key=_cred(creds, "neon_api_key"),
            org_id=_cred(creds, "neon_org_id"),
            compute_usd_per_cu_hour=neon_compute_usd_per_cu_hour,
            storage_usd_per_gb_month=neon_storage_usd_per_gb_month,
            fetched_at=fetched_at,
        )
        vendors["cloudflare"] = await fetch_cloudflare(
            client,
            api_token=_cred(creds, "cloudflare_api_token"),
            account_id=_cred(creds, "cloudflare_account_id"),
            monthly_plan_usd=cloudflare_workers_monthly_usd,
            request_usd_per_million=cloudflare_request_usd_per_million,
            cpu_ms_usd_per_million=cloudflare_cpu_ms_usd_per_million,
            fetched_at=fetched_at,
        )
        vendors["openrouter"] = await fetch_openrouter(
            client,
            api_key=_cred(creds, "openrouter_api_key"),
            fetched_at=fetched_at,
        )
        vendors["anthropic"] = await fetch_anthropic(
            client,
            admin_api_key=_cred(creds, "anthropic_admin_api_key"),
            fetched_at=fetched_at,
        )
        vendors["modal"] = await fetch_modal(
            token_id=_cred(creds, "modal_token_id"),
            token_secret=_cred(creds, "modal_token_secret"),
            fetched_at=fetched_at,
        )
        vendors["btcpay"] = await fetch_btcpay(
            host=_cred(creds, "btcpay_host"),
            api_key=_cred(creds, "btcpay_api_key"),
            store_id=_cred(creds, "btcpay_store_id"),
            btc_usd=btc_usd,
            fetched_at=fetched_at,
        )
    finally:
        if own_client:
            await client.aclose()

    payload = {
        "success": True,
        "vendor_spend_version": VENDOR_SPEND_VERSION,
        "fetched_at": fetched_at,
        "cached": False,
        "summary": _summarize(vendors, btc_usd=btc_usd),
        "vendors": vendors,
    }
    _cache_payload = dict(payload)
    _cache_stored_at = time.monotonic()
    return payload
