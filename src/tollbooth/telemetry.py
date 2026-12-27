"""Optional, request-driven OpenTelemetry metrics for a Tollbooth process.

Horizon is serverless: this module never starts a background thread or a
periodic exporter. When the ``[telemetry]`` extra is installed, instruments
write into an in-memory reader and :func:`snapshot` collects on demand —
``service_status`` is the collection point Pricing Studio already calls.

When the extra is absent every hook is a no-op and process behaviour is
unchanged. Operators install the extra; they do not change per-MCP code.

OTLP push is optional and request-driven too: only when
``OTEL_EXPORTER_OTLP_ENDPOINT`` is set *and* an OTLP metric exporter is
importable does :func:`snapshot` export the collection it just read. No
``PeriodicExportingMetricReader`` is constructed.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

#: Snapshot schema version published on ``service_status``.
TELEMETRY_VERSION = 1

_PROCESS_START_UNIX = time.time()

_lock = threading.Lock()
_started = False
_enabled = False
_force_disabled = False
_meter: Any = None
_reader: Any = None
_provider: Any = None
_instruments: dict[str, Any] = {}
_httpx_instrumented = False
_otlp_exporter: Any = None
_otlp_warned = False

# Last-known demand gauges, keyed by tool name. Updated on increment and on
# ``get_global_demand`` so a snapshot can report the surge baseline without
# a background sampler.
_demand_minute: dict[str, int] = {}
_demand_hour: dict[str, int] = {}
_demand_minute_key: str = ""
# Hosts an operator uses even before this process has called them. Pricing
# Studio draws Layer 1 vendor edges from ``http.hosts``, so a declared host
# with a zero count is enough for the uses edge to appear after a recycle.
_declared_http_hosts: set[str] = set()


def enabled() -> bool:
    """True when the OpenTelemetry SDK is importable and telemetry is live."""
    _ensure_started()
    return _enabled


def force_disabled_for_tests(disabled: bool = True) -> None:
    """Turn the SDK path off so absence of ``[telemetry]`` can be tested."""
    global _force_disabled
    reset_for_tests()
    _force_disabled = disabled


def reset_for_tests() -> None:
    """Drop process-local telemetry state. Tests only."""
    global _started, _enabled, _force_disabled, _meter, _reader, _provider
    global _httpx_instrumented, _otlp_exporter, _otlp_warned, _demand_minute_key
    with _lock:
        _uninstrument_httpx()
        if _provider is not None:
            try:
                _provider.shutdown()
            except Exception:
                logger.debug("telemetry provider shutdown failed", exc_info=True)
        _started = False
        _enabled = False
        _force_disabled = False
        _meter = None
        _reader = None
        _provider = None
        _instruments.clear()
        _httpx_instrumented = False
        _otlp_exporter = None
        _otlp_warned = False
        _demand_minute.clear()
        _demand_hour.clear()
        _demand_minute_key = ""
        _declared_http_hosts.clear()


def declare_http_host(host: str) -> None:
    """Publish ``host`` on the next snapshot even before this process calls it.

    Pricing Studio's Layer 1 vendor edges are read from ``telemetry.http.hosts``.
    A declared host with ``count: 0`` is a uses edge, not a billed call.
    """
    cleaned = (host or "").strip().lower()
    if not cleaned:
        return
    with _lock:
        _declared_http_hosts.add(cleaned)


def declare_llm_endpoint(endpoint: str | None = None) -> str:
    """Declare the host of the configured model-router endpoint.

    Defaults to ``tollbooth.llm_route``'s endpoint (OpenRouter unless
    ``TOLLBOOTH_LLM_ENDPOINT`` overrides it). Returns the host that was declared,
    or ``""`` when the URL has none.
    """
    from tollbooth.llm_route import DEFAULT_ENDPOINT, ENV_ENDPOINT

    url = endpoint or os.environ.get(ENV_ENDPOINT) or DEFAULT_ENDPOINT
    host = (urlparse(url).hostname or "").lower()
    if host:
        declare_http_host(host)
    return host


def llm_system_for_endpoint(endpoint: str) -> str:
    """``anthropic`` or ``openrouter`` from the route URL ``llm_route`` resolved."""
    host = (urlparse(endpoint).hostname or "").lower()
    if "anthropic.com" in host:
        return "anthropic"
    return "openrouter"


def record_tool_call(*, tool_id: str, operator: str, outcome: str = "ok") -> None:
    """Count one paid-tool invocation."""
    _add("tollbooth.tool.calls", 1, _tool_attrs(tool_id, operator, outcome=outcome))


def record_tool_duration(*, tool_id: str, operator: str, seconds: float) -> None:
    """Record paid-tool wall time, in seconds."""
    _record("tollbooth.tool.duration", seconds, _tool_attrs(tool_id, operator))


def record_sats_debited(*, tool_id: str, operator: str, sats: int) -> None:
    """Count sats actually taken by a successful debit."""
    if sats <= 0:
        return
    _add("tollbooth.sats.debited", int(sats), _tool_attrs(tool_id, operator))


def record_debit_denied(*, tool_id: str, operator: str) -> None:
    """Count a ``debit_or_deny`` refusal (proof, price, constraint, balance, …)."""
    _add("tollbooth.debit.denied", 1, _tool_attrs(tool_id, operator))


def record_demand_increment(*, tool_name: str, minute_key: str) -> None:
    """Note one call in the current UTC minute — the surge baseline source."""
    global _demand_minute_key
    if minute_key != _demand_minute_key:
        _demand_minute.clear()
        _demand_minute_key = minute_key
    _demand_minute[tool_name] = _demand_minute.get(tool_name, 0) + 1
    _set_gauge(
        "tollbooth.tool.demand.rate",
        float(_demand_minute[tool_name]),
        {"tool_name": tool_name, "window": "minute"},
    )


def record_demand_hour(*, tool_name: str, hourly: int) -> None:
    """Record the hour's demand read from Neon ``tool_demand`` rows."""
    _demand_hour[tool_name] = int(hourly)
    _set_gauge(
        "tollbooth.tool.demand.rate",
        float(hourly),
        {"tool_name": tool_name, "window": "hour"},
    )


def record_llm(
    *,
    system: str,
    duration_s: float,
    input_tokens: int = 0,
    output_tokens: int = 0,
    model: str = "",
) -> None:
    """Record one LLM generation: billed tokens and wall time.

    ``input_tokens`` is the billed figure from :func:`tollbooth.llm_call.usage_of`,
    which already folds prompt-cache reads and writes into the input total.
    """
    attrs: dict[str, str] = {"gen_ai.system": system}
    if model:
        attrs["gen_ai.request.model"] = model
    _record("gen_ai.client.operation.duration", duration_s, attrs)
    if input_tokens:
        _record(
            "gen_ai.client.token.usage",
            float(input_tokens),
            {**attrs, "gen_ai.token.type": "input"},
        )
    if output_tokens:
        _record(
            "gen_ai.client.token.usage",
            float(output_tokens),
            {**attrs, "gen_ai.token.type": "output"},
        )


def record_db_operation(*, seconds: float, system: str = "postgresql") -> None:
    """Record one Neon SQL-over-HTTP statement."""
    _record("db.client.operation.duration", seconds, {"db.system": system})


def record_job_run(*, executor: str) -> None:
    """Count one async-job dispatch."""
    _add("tollbooth.job.runs", 1, {"executor": executor})


def record_job_duration(*, seconds: float, executor: str = "runtime") -> None:
    """Record async-job wall time, in seconds."""
    _record("tollbooth.job.duration", seconds, {"executor": executor})


@contextmanager
def timed_db_operation() -> Iterator[None]:
    """Time a Neon statement; a no-op body still runs when telemetry is off."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        record_db_operation(seconds=time.perf_counter() - t0)


def process_stats() -> dict[str, float | int]:
    """CPU time, RSS, and process start — collected on the calling request."""
    cpu = time.process_time()
    rss = _rss_bytes()
    now = time.time()
    return {
        "cpu_seconds": round(cpu, 6),
        "rss_bytes": rss,
        "start_time_unix": round(_PROCESS_START_UNIX, 3),
        "uptime_seconds": round(now - _PROCESS_START_UNIX, 3),
    }


def snapshot() -> dict[str, Any]:
    """Collect the in-memory reader and return a compact, JSON-typed dict.

    Always includes process stats. Metric maps are empty when the extra is
    absent, so Pricing Studio can decode one shape either way.
    """
    _ensure_started()
    stats = process_stats()
    empty = _empty_metrics()
    if not _enabled or _reader is None:
        empty["demand"] = _demand_snapshot()
        empty["http"] = _merge_declared_hosts(empty["http"])
        return {
            "enabled": False,
            "otlp": False,
            **empty,
            "process": stats,
        }

    collected = _collect_points()
    payload = {
        "enabled": True,
        "otlp": _otlp_exporter is not None,
        "tools": _tools_snapshot(collected),
        "demand": _demand_snapshot(),
        "llm": _llm_snapshot(collected),
        "http": _merge_declared_hosts(_http_snapshot(collected)),
        "db": _db_snapshot(collected),
        "jobs": _jobs_snapshot(collected),
        "process": stats,
    }
    _maybe_export_otlp()
    return payload


# ── internals ────────────────────────────────────────────────────────────


def _tool_attrs(tool_id: str, operator: str, **extra: str) -> dict[str, str]:
    attrs = {"tool_id": tool_id, "operator": operator or ""}
    attrs.update(extra)
    return attrs


def _empty_metrics() -> dict[str, Any]:
    return {
        "tools": {
            "calls": 0,
            "denied": 0,
            "sats_debited": 0,
            "duration": _empty_hist(),
            "by_tool": {},
        },
        "demand": {},
        "llm": {
            "input_tokens": 0,
            "output_tokens": 0,
            "duration": _empty_hist(),
            "by_system": {},
        },
        "http": {"hosts": {}},
        "db": {"operations": 0, "duration": _empty_hist()},
        "jobs": {"runs": 0, "duration": _empty_hist()},
    }


def _empty_hist() -> dict[str, float | int]:
    return {"count": 0, "sum": 0.0}


def _ensure_started() -> None:
    global _started, _enabled, _meter, _reader, _provider, _otlp_exporter
    if _started:
        return
    with _lock:
        if _started:
            return
        _started = True
        if _force_disabled:
            _enabled = False
            return
        try:
            from opentelemetry.sdk.metrics import MeterProvider
            from opentelemetry.sdk.metrics.export import InMemoryMetricReader
        except ImportError:
            _enabled = False
            return
        try:
            _reader = InMemoryMetricReader()
            _provider = MeterProvider(metric_readers=[_reader])
            _meter = _provider.get_meter("tollbooth", str(TELEMETRY_VERSION))
            _bind_instruments()
            _ensure_http_semconv()
            _instrument_httpx()
            _otlp_exporter = _maybe_otlp_exporter()
            _enabled = True
        except Exception:
            logger.debug("telemetry SDK failed to start; hooks stay no-op", exc_info=True)
            _enabled = False
            _meter = None
            _reader = None
            _provider = None


def _bind_instruments() -> None:
    meter = _meter
    _instruments["tollbooth.tool.calls"] = meter.create_counter(
        "tollbooth.tool.calls", unit="1", description="Paid tool invocations",
    )
    _instruments["tollbooth.tool.duration"] = meter.create_histogram(
        "tollbooth.tool.duration", unit="s", description="Paid tool wall time",
    )
    _instruments["tollbooth.sats.debited"] = meter.create_counter(
        "tollbooth.sats.debited", unit="1", description="Sats debited from patron balances",
    )
    _instruments["tollbooth.debit.denied"] = meter.create_counter(
        "tollbooth.debit.denied", unit="1", description="Paid tool calls refused before execution",
    )
    _instruments["tollbooth.tool.demand.rate"] = meter.create_gauge(
        "tollbooth.tool.demand.rate", unit="1", description="Observed tool demand (surge baseline)",
    )
    _instruments["gen_ai.client.token.usage"] = meter.create_histogram(
        "gen_ai.client.token.usage", unit="1", description="LLM billed token usage",
    )
    _instruments["gen_ai.client.operation.duration"] = meter.create_histogram(
        "gen_ai.client.operation.duration", unit="s", description="LLM generation wall time",
    )
    _instruments["db.client.operation.duration"] = meter.create_histogram(
        "db.client.operation.duration", unit="s", description="Neon SQL-over-HTTP duration",
    )
    _instruments["tollbooth.job.runs"] = meter.create_counter(
        "tollbooth.job.runs", unit="1", description="Async job dispatches",
    )
    _instruments["tollbooth.job.duration"] = meter.create_histogram(
        "tollbooth.job.duration", unit="s", description="Async job wall time",
    )


def _ensure_http_semconv() -> None:
    """Ask the httpx instrumentor for ``http.client.request.duration``.

    The default stability mode still emits the retired ``http.client.duration``
    histogram, whose attributes omit ``server.address``. Fleet snapshots group
    upstream calls by host, so the HTTP opt-in is required.
    """
    current = os.environ.get("OTEL_SEMCONV_STABILITY_OPT_IN", "")
    parts = [p.strip() for p in current.split(",") if p.strip()]
    lowered = {p.lower() for p in parts}
    if "http" in lowered or "http/dup" in lowered:
        return
    parts.append("http")
    os.environ["OTEL_SEMCONV_STABILITY_OPT_IN"] = ",".join(parts)


def _instrument_httpx() -> None:
    global _httpx_instrumented
    if _httpx_instrumented or _provider is None:
        return
    try:
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
    except ImportError:
        logger.debug("opentelemetry-instrumentation-httpx not installed")
        return
    try:
        HTTPXClientInstrumentor().instrument(meter_provider=_provider)
        _httpx_instrumented = True
    except Exception:
        logger.debug("httpx instrumentation failed", exc_info=True)


def _uninstrument_httpx() -> None:
    global _httpx_instrumented
    if not _httpx_instrumented:
        return
    try:
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

        HTTPXClientInstrumentor().uninstrument()
    except Exception:
        logger.debug("httpx uninstrument failed", exc_info=True)
    _httpx_instrumented = False


def _maybe_otlp_exporter() -> Any:
    endpoint = (os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "").strip()
    if not endpoint:
        return None
    try:
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
            OTLPMetricExporter,
        )
    except ImportError:
        logger.debug(
            "OTEL_EXPORTER_OTLP_ENDPOINT is set but the OTLP metric exporter "
            "is not installed; snapshot stays in-process",
        )
        return None
    try:
        return OTLPMetricExporter()
    except Exception:
        logger.debug("OTLP metric exporter failed to construct", exc_info=True)
        return None


def _maybe_export_otlp() -> None:
    """Push the collection just read. Request-driven; no periodic thread."""
    global _otlp_warned
    if _otlp_exporter is None or _reader is None:
        return
    try:
        data = _reader.get_metrics_data()
        if data is not None:
            _otlp_exporter.export(data)
    except Exception:
        if not _otlp_warned:
            logger.debug("OTLP metric export failed", exc_info=True)
            _otlp_warned = True


def _add(name: str, amount: int, attrs: Mapping[str, str]) -> None:
    _ensure_started()
    inst = _instruments.get(name)
    if inst is None:
        return
    try:
        inst.add(amount, attributes=dict(attrs))
    except Exception:
        logger.debug("telemetry counter %s failed", name, exc_info=True)


def _record(name: str, value: float, attrs: Mapping[str, str]) -> None:
    _ensure_started()
    inst = _instruments.get(name)
    if inst is None:
        return
    try:
        inst.record(value, attributes=dict(attrs))
    except Exception:
        logger.debug("telemetry histogram %s failed", name, exc_info=True)


def _set_gauge(name: str, value: float, attrs: Mapping[str, str]) -> None:
    _ensure_started()
    inst = _instruments.get(name)
    if inst is None:
        return
    try:
        inst.set(value, attributes=dict(attrs))
    except Exception:
        logger.debug("telemetry gauge %s failed", name, exc_info=True)


def _rss_bytes() -> int:
    status = "/proc/self/status"
    try:
        with open(status, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    # VmRSS is reported in kB on Linux.
                    return int(parts[1]) * 1024
    except (OSError, IndexError, ValueError):
        pass
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux: kilobytes. macOS: bytes.
        if sys.platform == "darwin":
            return int(usage)
        return int(usage) * 1024
    except Exception:  # noqa: BLE001
        return 0


def _collect_points() -> list[tuple[str, dict[str, Any], Any]]:
    """Flatten InMemoryMetricReader output to ``(name, attrs, point)``."""
    points: list[tuple[str, dict[str, Any], Any]] = []
    try:
        data = _reader.get_metrics_data()
    except Exception:
        logger.debug("telemetry collect failed", exc_info=True)
        return points
    if data is None:
        return points
    for resource_metric in getattr(data, "resource_metrics", []) or []:
        for scope_metric in getattr(resource_metric, "scope_metrics", []) or []:
            for metric in getattr(scope_metric, "metrics", []) or []:
                name = getattr(metric, "name", "")
                payload = getattr(metric, "data", None)
                for point in getattr(payload, "data_points", []) or []:
                    attrs = dict(getattr(point, "attributes", None) or {})
                    points.append((name, attrs, point))
    return points


def _point_value(point: Any) -> float:
    if hasattr(point, "sum") and hasattr(point, "count"):
        return float(point.sum)
    if hasattr(point, "value"):
        return float(point.value)
    return 0.0


def _point_count(point: Any) -> int:
    if hasattr(point, "count"):
        return int(point.count)
    return 1


def _hist_add(hist: dict[str, float | int], point: Any) -> None:
    hist["count"] = int(hist["count"]) + _point_count(point)
    hist["sum"] = float(hist["sum"]) + float(getattr(point, "sum", 0.0) or 0.0)


def _tools_snapshot(points: list[tuple[str, dict[str, Any], Any]]) -> dict[str, Any]:
    calls = 0
    denied = 0
    sats = 0
    duration = _empty_hist()
    by_tool: dict[str, dict[str, Any]] = {}

    def bucket(tool_id: str) -> dict[str, Any]:
        slot = by_tool.get(tool_id)
        if slot is None:
            slot = {"calls": 0, "denied": 0, "sats_debited": 0, "duration": _empty_hist()}
            by_tool[tool_id] = slot
        return slot

    for name, attrs, point in points:
        tool_id = str(attrs.get("tool_id") or "")
        if name == "tollbooth.tool.calls":
            n = int(_point_value(point))
            calls += n
            if tool_id:
                bucket(tool_id)["calls"] += n
        elif name == "tollbooth.debit.denied":
            n = int(_point_value(point))
            denied += n
            if tool_id:
                bucket(tool_id)["denied"] += n
        elif name == "tollbooth.sats.debited":
            n = int(_point_value(point))
            sats += n
            if tool_id:
                bucket(tool_id)["sats_debited"] += n
        elif name == "tollbooth.tool.duration":
            _hist_add(duration, point)
            if tool_id:
                _hist_add(bucket(tool_id)["duration"], point)
    return {
        "calls": calls,
        "denied": denied,
        "sats_debited": sats,
        "duration": duration,
        "by_tool": by_tool,
    }


def _demand_snapshot() -> dict[str, dict[str, int]]:
    names = set(_demand_minute) | set(_demand_hour)
    return {
        name: {
            "minute": int(_demand_minute.get(name, 0)),
            "hour": int(_demand_hour.get(name, 0)),
        }
        for name in sorted(names)
    }


def _llm_snapshot(points: list[tuple[str, dict[str, Any], Any]]) -> dict[str, Any]:
    input_tokens = 0
    output_tokens = 0
    duration = _empty_hist()
    by_system: dict[str, dict[str, Any]] = {}

    def bucket(system: str) -> dict[str, Any]:
        slot = by_system.get(system)
        if slot is None:
            slot = {
                "input_tokens": 0,
                "output_tokens": 0,
                "duration": _empty_hist(),
            }
            by_system[system] = slot
        return slot

    for name, attrs, point in points:
        system = str(attrs.get("gen_ai.system") or "")
        if name == "gen_ai.client.token.usage":
            n = int(_point_value(point))
            token_type = str(attrs.get("gen_ai.token.type") or "")
            if token_type == "input":
                input_tokens += n
                if system:
                    bucket(system)["input_tokens"] += n
            elif token_type == "output":
                output_tokens += n
                if system:
                    bucket(system)["output_tokens"] += n
        elif name == "gen_ai.client.operation.duration":
            _hist_add(duration, point)
            if system:
                _hist_add(bucket(system)["duration"], point)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "duration": duration,
        "by_system": by_system,
    }


def _http_snapshot(points: list[tuple[str, dict[str, Any], Any]]) -> dict[str, Any]:
    hosts: dict[str, dict[str, float | int]] = {}
    for name, attrs, point in points:
        if name not in {"http.client.request.duration", "http.client.duration"}:
            continue
        host = str(
            attrs.get("server.address")
            or attrs.get("http.host")
            or attrs.get("net.peer.name")
            or ""
        )
        if not host:
            continue
        slot = hosts.get(host)
        if slot is None:
            slot = _empty_hist()
            hosts[host] = slot
        if name == "http.client.duration":
            # Old semconv records milliseconds; the snapshot is seconds.
            slot["count"] = int(slot["count"]) + _point_count(point)
            slot["sum"] = float(slot["sum"]) + float(getattr(point, "sum", 0.0) or 0.0) / 1000.0
        else:
            _hist_add(slot, point)
    return {"hosts": hosts}


def _merge_declared_hosts(http: dict[str, Any]) -> dict[str, Any]:
    """Keep observed hosts and add declared ones that have not been called yet."""
    hosts = dict(http.get("hosts") or {})
    with _lock:
        declared = tuple(sorted(_declared_http_hosts))
    for host in declared:
        hosts.setdefault(host, _empty_hist())
    return {"hosts": hosts}


def _db_snapshot(points: list[tuple[str, dict[str, Any], Any]]) -> dict[str, Any]:
    duration = _empty_hist()
    for name, _attrs, point in points:
        if name == "db.client.operation.duration":
            _hist_add(duration, point)
    return {"operations": int(duration["count"]), "duration": duration}


def _jobs_snapshot(points: list[tuple[str, dict[str, Any], Any]]) -> dict[str, Any]:
    runs = 0
    duration = _empty_hist()
    for name, _attrs, point in points:
        if name == "tollbooth.job.runs":
            runs += int(_point_value(point))
        elif name == "tollbooth.job.duration":
            _hist_add(duration, point)
    return {"runs": runs, "duration": duration}
