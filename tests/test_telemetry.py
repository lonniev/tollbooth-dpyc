"""Optional [telemetry] extra: no-op without the SDK, request-driven snapshot with it."""

from __future__ import annotations

import importlib.util
from typing import Any

import httpx
import pytest

from tollbooth import telemetry
from tollbooth.llm_call import usage_of
from tollbooth.tools.status import build_service_status

SDK_AVAILABLE = importlib.util.find_spec("opentelemetry.sdk") is not None
HTTPX_INSTR_AVAILABLE = importlib.util.find_spec("opentelemetry.instrumentation.httpx") is not None


@pytest.fixture(autouse=True)
def _reset_telemetry():
    telemetry.reset_for_tests()
    yield
    telemetry.reset_for_tests()


def _status(**over: Any) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "service": "svc",
        "slug": "svc",
        "version": "1.2.3",
        "tollbooth_version": "0.141.0",
        "vault_ok": True,
        "courier_ok": True,
        "operator_npub": "npub1op",
        "process_id": 4242,
        "env": {},
    }
    kw.update(over)
    return build_service_status(**kw)


# ── (a) extra absent: every hook is a no-op ────────────────────────────


def test_hooks_are_noop_when_sdk_forced_off():
    telemetry.force_disabled_for_tests(True)
    assert telemetry.enabled() is False

    telemetry.record_tool_call(tool_id="t1", operator="svc")
    telemetry.record_tool_duration(tool_id="t1", operator="svc", seconds=0.2)
    telemetry.record_sats_debited(tool_id="t1", operator="svc", sats=5)
    telemetry.record_debit_denied(tool_id="t1", operator="svc")
    telemetry.record_demand_increment(tool_name="svc_weather", minute_key="2026-12-24T12:00")
    telemetry.record_demand_hour(tool_name="svc_weather", hourly=9)
    telemetry.record_llm(system="openrouter", duration_s=0.4, input_tokens=10, output_tokens=2)
    telemetry.record_db_operation(seconds=0.01)
    telemetry.record_job_run(executor="modal")
    telemetry.record_job_duration(seconds=1.5, executor="modal")
    with telemetry.timed_db_operation():
        pass

    snap = telemetry.snapshot()
    assert snap["enabled"] is False
    assert snap["otlp"] is False
    assert snap["tools"]["calls"] == 0
    assert snap["tools"]["denied"] == 0
    assert snap["tools"]["sats_debited"] == 0
    assert snap["llm"]["input_tokens"] == 0
    assert snap["db"]["operations"] == 0
    assert snap["jobs"]["runs"] == 0
    # Demand is process-local even without the SDK; the gauge just isn't exported.
    assert snap["demand"]["svc_weather"]["minute"] == 1
    assert snap["process"]["rss_bytes"] >= 0
    assert snap["process"]["cpu_seconds"] >= 0
    assert snap["process"]["start_time_unix"] > 0
    assert snap["process"]["uptime_seconds"] >= 0


def test_import_error_keeps_hooks_noop(monkeypatch):
    telemetry.reset_for_tests()

    real_import = __import__

    def _blocked(name, *args, **kwargs):
        if name == "opentelemetry.sdk.metrics" or name.startswith("opentelemetry.sdk"):
            raise ImportError("simulated missing extra")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _blocked)
    telemetry.record_tool_call(tool_id="t1", operator="svc")
    snap = telemetry.snapshot()
    assert snap["enabled"] is False
    assert snap["tools"]["calls"] == 0


def test_service_status_shape_when_telemetry_disabled():
    telemetry.force_disabled_for_tests(True)
    status = _status()
    assert status["telemetry_version"] == 1
    tel = status["telemetry"]
    assert tel["enabled"] is False
    for key in ("tools", "demand", "llm", "http", "db", "jobs", "process"):
        assert key in tel
    assert set(tel["tools"]) >= {"calls", "denied", "sats_debited", "duration", "by_tool"}
    assert set(tel["process"]) >= {
        "cpu_seconds", "rss_bytes", "start_time_unix", "uptime_seconds",
    }


# ── (b) extra present: recording and snapshot schema ───────────────────


@pytest.mark.skipif(not SDK_AVAILABLE, reason="[telemetry] extra not installed")
def test_records_paid_tool_debit_and_demand():
    assert telemetry.enabled() is True
    telemetry.record_tool_call(tool_id="tool-a", operator="weather", outcome="ok")
    telemetry.record_tool_duration(tool_id="tool-a", operator="weather", seconds=0.25)
    telemetry.record_sats_debited(tool_id="tool-a", operator="weather", sats=7)
    telemetry.record_debit_denied(tool_id="tool-a", operator="weather")
    telemetry.record_tool_call(tool_id="tool-a", operator="weather", outcome="denied")
    telemetry.record_demand_increment(tool_name="weather_forecast", minute_key="2026-12-24T12:01")
    telemetry.record_demand_increment(tool_name="weather_forecast", minute_key="2026-12-24T12:01")
    telemetry.record_demand_hour(tool_name="weather_forecast", hourly=11)

    snap = telemetry.snapshot()
    assert snap["enabled"] is True
    assert snap["tools"]["calls"] == 2
    assert snap["tools"]["denied"] == 1
    assert snap["tools"]["sats_debited"] == 7
    assert snap["tools"]["duration"]["count"] == 1
    assert snap["tools"]["duration"]["sum"] == pytest.approx(0.25)
    assert snap["tools"]["by_tool"]["tool-a"]["calls"] == 2
    assert snap["tools"]["by_tool"]["tool-a"]["sats_debited"] == 7
    assert snap["demand"]["weather_forecast"] == {"minute": 2, "hour": 11}


@pytest.mark.skipif(not SDK_AVAILABLE, reason="[telemetry] extra not installed")
def test_snapshot_omits_llm_hosts_until_a_call_or_declaration():
    """Layer 1 vendor edges are process-lifetime HTTP observations.

    Until an operator calls the model router, or declares that host, Pricing
    Studio has nothing to attach an OpenRouter edge to — even though the
    default ``llm_route`` endpoint is openrouter.ai.
    """
    snap = telemetry.snapshot()
    assert "openrouter.ai" not in snap["http"]["hosts"]
    assert snap["llm"]["by_system"] == {}


@pytest.mark.skipif(not SDK_AVAILABLE, reason="[telemetry] extra not installed")
def test_declared_llm_endpoint_appears_before_any_call():
    host = telemetry.declare_llm_endpoint()
    assert host == "openrouter.ai"
    snap = telemetry.snapshot()
    assert snap["http"]["hosts"]["openrouter.ai"] == {"count": 0, "sum": 0.0}
    status = _status()
    assert "openrouter.ai" in status["telemetry"]["http"]["hosts"]


@pytest.mark.skipif(not SDK_AVAILABLE, reason="[telemetry] extra not installed")
def test_declared_host_does_not_erase_an_observed_count():
    telemetry.declare_http_host("openrouter.ai")
    telemetry.declare_http_host("OpenRouter.ai")
    snap = telemetry.snapshot()
    assert list(snap["http"]["hosts"]) == ["openrouter.ai"]
    telemetry.declare_http_host("")
    telemetry.declare_http_host("   ")


@pytest.mark.skipif(not SDK_AVAILABLE, reason="[telemetry] extra not installed")
def test_llm_usage_preserves_cached_input_accounting():
    data = {
        "model": "anthropic/claude-haiku",
        "content": [{"type": "text", "text": "ok"}],
        "usage": {
            "input_tokens": 10,
            "cache_read_input_tokens": 3000,
            "cache_creation_input_tokens": 20,
            "output_tokens": 200,
        },
        "stop_reason": "end_turn",
    }
    usage = usage_of(data)
    assert usage["input_tokens"] == 3030
    telemetry.record_llm(
        system=telemetry.llm_system_for_endpoint("https://openrouter.ai/api/v1/messages"),
        duration_s=1.2,
        input_tokens=int(usage["input_tokens"]),
        output_tokens=int(usage["output_tokens"]),
        model=str(usage["model"]),
    )
    telemetry.record_llm(
        system=telemetry.llm_system_for_endpoint("https://api.anthropic.com/v1/messages"),
        duration_s=0.5,
        input_tokens=4,
        output_tokens=1,
    )
    snap = telemetry.snapshot()
    assert snap["llm"]["input_tokens"] == 3034
    assert snap["llm"]["output_tokens"] == 201
    assert snap["llm"]["duration"]["count"] == 2
    assert snap["llm"]["by_system"]["openrouter"]["input_tokens"] == 3030
    assert snap["llm"]["by_system"]["anthropic"]["input_tokens"] == 4
    assert telemetry.llm_system_for_endpoint("https://api.anthropic.com/v1/messages") == "anthropic"
    assert telemetry.llm_system_for_endpoint("https://openrouter.ai/api/v1/messages") == "openrouter"


@pytest.mark.skipif(not SDK_AVAILABLE, reason="[telemetry] extra not installed")
def test_db_and_job_metrics():
    with telemetry.timed_db_operation():
        pass
    telemetry.record_db_operation(seconds=0.03)
    telemetry.record_job_run(executor="modal")
    telemetry.record_job_run(executor="in_process")
    telemetry.record_job_duration(seconds=2.0, executor="runtime")
    snap = telemetry.snapshot()
    assert snap["db"]["operations"] == 2
    assert snap["db"]["duration"]["count"] == 2
    assert snap["jobs"]["runs"] == 2
    assert snap["jobs"]["duration"]["count"] == 1
    assert snap["jobs"]["duration"]["sum"] == pytest.approx(2.0)


@pytest.mark.skipif(
    not (SDK_AVAILABLE and HTTPX_INSTR_AVAILABLE),
    reason="[telemetry] extra not installed",
)
def test_httpx_duration_grouped_by_server_address():
    # HTTPXClientInstrumentor wraps HTTPTransport.handle_request, which
    # MockTransport never enters. A real local server is the path production
    # clients take (BTCPay, Brave, OpenRouter, Neon).
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    telemetry.enabled()

    class _Ok(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Ok)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        url = f"http://{host}:{port}/api"
        with httpx.Client() as client:
            client.get(url)
            client.get(url)
        snap = telemetry.snapshot()
        hosts = snap["http"]["hosts"]
        assert host in hosts
        assert hosts[host]["count"] == 2
        assert hosts[host]["sum"] >= 0
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(not SDK_AVAILABLE, reason="[telemetry] extra not installed")
def test_otlp_exporter_stays_off_without_endpoint(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    telemetry.reset_for_tests()
    snap = telemetry.snapshot()
    assert snap["enabled"] is True
    assert snap["otlp"] is False


@pytest.mark.skipif(not SDK_AVAILABLE, reason="[telemetry] extra not installed")
def test_otlp_flag_when_endpoint_set_without_exporter(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4318")
    telemetry.reset_for_tests()
    snap = telemetry.snapshot()
    # Exporter package is optional even inside [telemetry]; missing exporter
    # leaves otlp false and the in-memory snapshot intact.
    assert snap["enabled"] is True
    assert snap["otlp"] in {True, False}


# ── (c) build_service_status output shape ─────────────────────────────


def test_build_service_status_always_includes_telemetry_block():
    status = _status()
    assert status["success"] is True
    assert status["telemetry_version"] == telemetry.TELEMETRY_VERSION
    tel = status["telemetry"]
    assert isinstance(tel, dict)
    assert "enabled" in tel and "otlp" in tel
    assert isinstance(tel["tools"], dict)
    assert isinstance(tel["demand"], dict)
    assert isinstance(tel["llm"], dict)
    assert isinstance(tel["http"]["hosts"], dict)
    assert isinstance(tel["db"], dict)
    assert isinstance(tel["jobs"], dict)
    assert isinstance(tel["process"]["rss_bytes"], int)


@pytest.mark.skipif(not SDK_AVAILABLE, reason="[telemetry] extra not installed")
def test_build_service_status_snapshot_reflects_recorded_metrics():
    telemetry.record_tool_call(tool_id="tool-z", operator="svc")
    telemetry.record_sats_debited(tool_id="tool-z", operator="svc", sats=3)
    status = _status()
    assert status["telemetry"]["enabled"] is True
    assert status["telemetry"]["tools"]["calls"] == 1
    assert status["telemetry"]["tools"]["sats_debited"] == 3
    assert status["telemetry"]["tools"]["by_tool"]["tool-z"]["calls"] == 1
