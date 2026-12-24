"""Configuration via pydantic-settings. Loaded at runtime, never at import time."""

from __future__ import annotations

from pydantic_settings import BaseSettings


class AuthoritySettings(BaseSettings):
    """All env vars for a Tollbooth Authority service.

    Read lazily so test code can patch the environment before the first
    settings access. Each Authority deployment instantiates this (or a
    subclass) on first tool invocation.
    """

    # TheBrain vault for operator ledger persistence (legacy fallback)
    thebrain_api_key: str = ""
    thebrain_vault_brain_id: str = ""
    thebrain_vault_home_id: str = ""

    # Certificate TTL
    certificate_ttl_seconds: int = 600

    # NeonVault (replaces TheBrainVault for ledger persistence)
    neon_database_url: str = ""

    # NOTE: neon_api_key / neon_org_id are NOT env settings. They are OPTIONAL Authority
    # secrets delivered via Secure Courier and read from the operator credential vault by
    # network_persistence_health (the proactive compute-quota watch). See OPERATOR_CREDENTIAL_TEMPLATE
    # in authority/tools.py — an Authority enables the watch by delivering them, not by env.
    #
    # Vendor-spend secrets (OpenRouter, Anthropic Admin, Cloudflare, Modal, Horizon
    # plan price) follow the same rule: Secure Courier into the Authority vault,
    # read-only scopes, never on the iPad. The non-secret knobs below are list
    # prices and the snapshot cache TTL.

    # network_vendor_spend snapshot cache. Refreshed on request when stale.
    vendor_spend_cache_ttl_seconds: int = 3600
    # Prefect Horizon plan floor. 0 / unset → horizon reports configured=false.
    horizon_monthly_plan_usd: float = 0.0
    # Neon Launch list prices used when estimating project spend from consumption.
    neon_compute_usd_per_cu_hour: float = 0.106
    neon_storage_usd_per_gb_month: float = 0.35
    # Cloudflare Workers Paid list prices for estimated request/CPU cost.
    cloudflare_workers_monthly_usd: float = 5.0
    cloudflare_request_usd_per_million: float = 0.30
    cloudflare_cpu_ms_usd_per_million: float = 0.02
    # Optional BTC/USD rate so patron revenue can be shown in dollars. 0 → unknown.
    btc_usd: float = 0.0

    # Nostr audit (optional — enabled when both are set). Relays are governed
    # by the DPYC community registry (relay_registry), not a per-Authority env.
    tollbooth_nostr_audit_enabled: str = ""
    tollbooth_nostr_operator_nsec: str = ""

    # DPYC Registry enforcement (URL comes from tollbooth-dpyc DEFAULT_REGISTRY_URL)
    dpyc_registry_cache_ttl_seconds: int = 300
    dpyc_enforce_membership: bool = False  # opt-in; safe default

    model_config = {"env_file": ".env", "extra": "ignore"}
