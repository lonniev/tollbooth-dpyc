"""service_status response assembly (audit M2.1d).

``register`` (at the bottom) defines the ``service_status`` tool, which keeps
the rt/infra probing (vault + courier lazy-init, wheel version, operator npub,
pid) because those have side effects and runtime coupling; the pure assembler
here shapes the result, parses Horizon build-info from the environment, and
fingerprints the operator npub — all testable without a runtime. ``register``
also defines ``held_identities``, what this connection proves.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from tollbooth.runtime import _holder_store_unavailable

if TYPE_CHECKING:
    from tollbooth.runtime import OperatorRuntime

logger = logging.getLogger(__name__)

_BUILD_INFO_KEYS = (
    "FASTMCP_CLOUD_URL",
    "FASTMCP_CLOUD_GIT_COMMIT_SHA",
    "FASTMCP_CLOUD_GIT_REPO",
)


def build_docket_diagnostic(env: Mapping[str, str]) -> dict[str, Any]:
    """Report the FastMCP background-task (Docket) backend — presence and scheme
    only, NEVER the URL (a ``redis://`` URL carries credentials).

    FastMCP falls back to an in-process ``memory://`` backend when
    ``FASTMCP_DOCKET_URL`` is unset; that backend does not survive a container
    recycle, so durable async jobs (the claim-check / ``start_async_job`` path)
    require a ``redis``/``valkey`` URL. This block lets an operator confirm at a
    glance whether their deployment can actually run long jobs to completion.
    """
    raw = (env.get("FASTMCP_DOCKET_URL") or "").strip()
    if not raw:
        return {
            "docket_url_set": False,
            "backend": "memory (default)",
            "durable_across_recycles": False,
        }
    scheme = raw.split("://", 1)[0].lower() if "://" in raw else "unknown"
    return {
        "docket_url_set": True,
        "backend": scheme,
        # valkey speaks the redis wire protocol and uses redis(s):// URLs.
        "durable_across_recycles": scheme in {"redis", "rediss"},
    }


def build_service_status(
    *,
    service: str,
    slug: str,
    version: str,
    tollbooth_version: str,
    vault_ok: bool,
    courier_ok: bool,
    operator_npub: str | None,
    process_id: int,
    env: Mapping[str, str],
    include_async_jobs: bool = False,
) -> dict[str, Any]:
    """Assemble the service_status payload.

    ``operator_npub`` is ``None`` only when the runtime could not resolve it
    (the shim caught an exception); a resolved value — even an empty string —
    is fingerprinted, preserving the original closure's behavior.

    ``include_async_jobs`` gates the background-task diagnostic: it is emitted
    only when the server has actually opted into the async-job path (see
    ``OperatorRuntime.uses_async_jobs``). A server that runs no background work
    omits the block entirely rather than reporting an inert ``memory (default)``
    backend that an agent would misread as a live, denial-capable subsystem.

    ``telemetry_version`` and ``telemetry`` are always present so Pricing
    Studio's ``callServiceStatus`` can decode one shape. When the
    ``[telemetry]`` extra is absent the snapshot reports ``enabled: false``
    and empty metric maps; process stats are still filled from the stdlib.
    """
    build_info: dict[str, str] = {}
    for key in _BUILD_INFO_KEYS:
        val = env.get(key)
        if val:
            build_info[key.lower()] = val

    op_npub_hash = ""
    if operator_npub is not None:
        op_npub_hash = hashlib.sha256(operator_npub.encode()).hexdigest()[:12]

    status: dict[str, Any] = {
        "success": True,
        "service": service,
        "slug": slug,
        "version": version,
        "tollbooth_dpyc_version": tollbooth_version,
        "vault_configured": vault_ok,
        "courier_has_vault": courier_ok,
        "operator_npub_hash": op_npub_hash,
        "process_id": process_id,
        "build_info": build_info or None,
    }
    if include_async_jobs:
        status["async_jobs"] = build_docket_diagnostic(env)
    from tollbooth.telemetry import TELEMETRY_VERSION, snapshot

    status["telemetry_version"] = TELEMETRY_VERSION
    status["telemetry"] = snapshot()
    return status


def build_upstream_oauth_block(
    creds: Mapping[str, Any] | None,
    *,
    service_name: str,
    refresh_enabled: bool,
    now_ts: float,
) -> dict[str, Any] | None:
    """Build the ``session_status`` ``upstream_oauth`` block from stored creds.

    Returns ``None`` when there is no usable access token (the caller then
    omits the block). Expiry math is runtime-derived: ``expires_at`` is parsed
    defensively (stored as a string), and ``expires_in_seconds`` is clamped at
    zero. Extracted from the session_status closure (audit M2.1e) so the
    token-expiry arithmetic is testable without a runtime.
    """
    if not creds or not creds.get("access_token"):
        return None

    try:
        expires_at = float(creds.get("expires_at", "0") or 0)
    except (TypeError, ValueError):
        expires_at = 0.0

    block: dict[str, Any] = {
        "service": service_name,
        "has_access_token": True,
        "has_refresh_token": bool(creds.get("refresh_token")),
        "refresh_enabled": refresh_enabled,
    }
    if expires_at > 0:
        block["access_token_expires_at"] = expires_at
        block["access_token_expires_in_seconds"] = max(0, int(expires_at - now_ts))
    return block


def register(
    mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any], *, slug: str, service_name: str, service_version: str,
) -> None:
    """Register service_status and held_identities: is this service up, and what does this connection prove."""

    @tool
    async def service_status() -> dict[str, Any]:
        """Check the health and configuration of this service. Free."""
        import os
        # Trigger lazy init so the field reflects whether the vault CAN
        # be opened (config present + reachable), not whether some prior
        # tool happened to touch it. ``rt.vault()`` raises on missing
        # NEON_DATABASE_URL or unreachable backend; we catch and report
        # false so service_status stays a non-failing diagnostic.
        vault_ok = False
        try:
            v = await rt.vault()
            vault_ok = v is not None
        except Exception:  # noqa: BLE001
            vault_ok = rt._vault is not None
        # Trigger late-attach of credential vault if courier exists without one
        try:
            c = await rt.courier()
            courier_ok = (c is not None
                          and hasattr(c, '_exchange')
                          and c._exchange._credential_vault is not None)
        except Exception:  # noqa: BLE001
            courier_ok = False

        wheel_version = "unknown"
        try:
            import importlib.metadata
            wheel_version = importlib.metadata.version("tollbooth-dpyc")
        except Exception:
            logger.debug("wheel version lookup failed", exc_info=True)

        # Operator npub: None signals "couldn't resolve" so the assembler can
        # distinguish that from a resolved-but-empty value (still fingerprinted).
        try:
            op_npub: str | None = rt.operator_npub()
        except Exception:  # noqa: BLE001
            op_npub = None

        # Only servers that opted into the claim-check async-job path report
        # background-task diagnostics; the rest omit async_jobs/durable_jobs so
        # an idle subsystem never reads as a live, denial-capable one.
        uses_async = rt.uses_async_jobs()

        status = build_service_status(
            service=service_name or slug,
            slug=slug,
            version=service_version,
            tollbooth_version=wheel_version,
            vault_ok=vault_ok,
            courier_ok=courier_ok,
            operator_npub=op_npub,
            process_id=os.getpid(),
            env=os.environ,
            include_async_jobs=uses_async,
        )
        # What a patron must supply beyond npub proof (oauth / secure_courier /
        # none). Free and unauthenticated so an agent can answer "do I need
        # credentials here?" before proving anything.
        status["patron_auth"] = rt.patron_auth_block()
        # How many calls since this process started still carried their proof
        # in a tool argument rather than on the connection.
        # Durable long-runner diagnostics: the non-secret key_id names the
        # operator's Prefect Secret block (dpyc-closure-key-<key_id>), and
        # whether a detached executor is currently installed. Helps an operator
        # provision the matching block without guessing. Gated on uses_async so
        # a server with no background jobs never advertises a detached executor.
        if op_npub and uses_async:
            from tollbooth.async_executor import InProcessExecutor

            status["durable_jobs"] = {
                "modal_app": getattr(rt._async_executor, "_app_name", None),
                "detached_executor_active": not isinstance(
                    rt._async_executor, InProcessExecutor
                ),
                "detached_executor_resolved": rt._async_executor_resolved,
                "detached_executor_error": rt._async_executor_error,
                # `detached_executor_active` says an executor is INSTALLED, not
                # that it works. An installed executor holding a dead credential
                # reports active while every dispatch falls back in-process —
                # which is indistinguishable from healthy unless the last
                # dispatch outcome is published too.
                "last_dispatch_error": rt._async_dispatch_error,
                "dispatching": (
                    not isinstance(rt._async_executor, InProcessExecutor)
                    and rt._async_dispatch_error is None
                ),
            }
        return status

    @tool
    async def held_identities() -> dict[str, Any]:
        """List the npubs this connection holds, with when each proof expires. Free.

        A connection that authenticates with a holder bearer keeps every npub
        proven through it; a paid call then needs only `npub`. Nothing secret
        is returned.

        ``peer_of`` lists the patrons who let one of those npubs see their
        account and pay for them (``request_peer_grant``).
        """
        from tollbooth.holder_auth import current_holder

        holder = current_holder() if rt.holder_auth_enabled else None
        if holder is None:
            return {
                "success": True,
                "holder": False,
                "identities": [],
                "message": (
                    "This connection is no holder: it proves an npub only by "
                    "signing each request with that npub's key."
                ),
            }
        try:
            identities = await (await rt.holder_store()).holdings(holder)
        except Exception as exc:  # noqa: BLE001 — never surface the SQL
            logger.warning("holder wallet unavailable: %s", type(exc).__name__)
            return _holder_store_unavailable()
        result: dict[str, Any] = {"success": True, "holder": True, "identities": identities}
        # The patrons who let one of these npubs see and fund their account.
        # Extra news, so a store that cannot answer leaves it out.
        try:
            store = await rt.peer_grant_store()
            result["peer_of"] = [
                {**grant, "peer_npub": held["npub"]}
                for held in identities
                for grant in await store.patrons_of(held["npub"])
            ]
        except Exception as exc:  # noqa: BLE001
            logger.warning("peer grants unavailable: %s", type(exc).__name__)
        return result
