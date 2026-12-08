"""A relay that says it keeps events only in memory cannot be a rendezvous.

``wss://relay.snort.social`` runs memlay, "a high-performance in-memory Nostr
relay": it answers ``OK`` to the write and ``EOSE`` to the read, then loses the
DM on its own schedule. Neither probe can see that, but its NIP-11 document says
so. Every case in ``TestRendezvousSelection`` was previously a usable rendezvous.
"""

from __future__ import annotations

import json

import httpx
import pytest
from pynostr.key import PrivateKey

from tollbooth import relay_info, relay_reports
from tollbooth.credential_templates import CredentialTemplate, FieldSpec
from tollbooth.nostr_credentials import NostrCredentialExchange

pytestmark = pytest.mark.reads_relay_info

DM_KINDS = (4, 1059)

# What relay.snort.social serves, 2026-12-08.
MEMLAY = {
    "name": "memlay",
    "description": "High-performance in-memory Nostr relay",
    "software": "https://github.com/v0l/memlay",
    "version": "0.2.0",
    "supported_nips": [1, 9, 11],
    "limitation": {"idle_timeout": 10, "max_limit": 5000},
}
# What relay.primal.net serves (strfry).
STRFRY = {
    "name": "Primal Public Relay",
    "software": "git+https://github.com/hoytech/strfry.git",
    "version": "1.1.3",
    "supported_nips": [1, 2, 4, 9, 11, 28, 40, 45, 70],
    "retention": None,
}


@pytest.fixture(autouse=True)
def _reset():
    relay_reports.reset_relay_reports()
    yield
    relay_reports.reset_relay_reports()


def _reason(info):
    return relay_info.memory_only_reason(info, dm_kinds=DM_KINDS, min_retention_seconds=600)


class TestVerdict:
    def test_memlay_is_refused_by_its_software(self):
        assert "in-memory" in _reason({"software": "https://github.com/v0l/memlay"})

    def test_the_real_memlay_document_is_refused(self):
        assert _reason(MEMLAY) is not None

    @pytest.mark.parametrize("field", ["software", "name", "description"])
    def test_every_text_field_is_read(self, field):
        assert _reason({field: "A Fast In-Memory relay"}) is not None

    def test_a_strfry_relay_is_fine(self):
        assert _reason(STRFRY) is None

    def test_an_empty_document_is_fine(self):
        assert _reason({}) is None

    def test_non_text_fields_are_ignored(self):
        assert _reason({"software": 7, "name": None, "description": ["memlay"]}) is None

    def test_the_marker_list_is_the_only_denylist(self):
        for marker in relay_info.IN_MEMORY_RELAY_MARKERS:
            assert _reason({"software": f"x-{marker}-y"}) is not None


class TestRetention:
    def test_a_policy_that_keeps_no_time_for_dms_is_refused(self):
        assert "keeps DMs only 0s" in _reason({"retention": [{"kinds": [4], "time": 0}]})

    def test_a_policy_shorter_than_a_courier_dm_is_refused(self):
        assert _reason({"retention": [{"kinds": [1059], "time": 599}]}) is not None

    def test_a_policy_as_long_as_a_courier_dm_is_fine(self):
        assert _reason({"retention": [{"kinds": [1059], "time": 600}]}) is None

    def test_a_zero_count_is_refused(self):
        assert "keeps no DMs" in _reason({"retention": [{"kinds": [[0, 9999]], "count": 0}]})

    def test_a_policy_without_kinds_covers_every_kind(self):
        assert _reason({"retention": [{"time": 60}]}) is not None

    def test_a_kind_range_is_honoured(self):
        assert _reason({"retention": [{"kinds": [[1000, 1100]], "time": 0}]}) is not None
        assert _reason({"retention": [{"kinds": [[1060, 1100]], "time": 0}]}) is None

    def test_a_policy_for_other_kinds_is_not_about_dms(self):
        assert _reason({"retention": [{"kinds": [1], "time": 0}]}) is None

    def test_unbounded_time_is_fine(self):
        assert _reason({"retention": [{"kinds": [4], "time": None}]}) is None

    def test_a_malformed_policy_is_ignored(self):
        assert _reason({"retention": "forever"}) is None
        assert _reason({"retention": ["x", {"kinds": "4", "time": 0}]}) is None


class TestFetch:
    def test_it_asks_for_the_nostr_json_document_over_https(self, monkeypatch):
        seen = {}

        def _get(url, **kwargs):
            seen["url"], seen["kwargs"] = url, kwargs
            return httpx.Response(200, json=MEMLAY, request=httpx.Request("GET", url))

        monkeypatch.setattr(relay_info.httpx, "get", _get)
        assert relay_info.fetch_relay_info("wss://relay.test") == MEMLAY
        assert seen["url"] == "https://relay.test"
        assert seen["kwargs"]["headers"] == {"Accept": "application/nostr+json"}
        assert seen["kwargs"]["timeout"] == relay_info.NIP11_TIMEOUT_SECONDS

    def test_a_plain_ws_relay_is_read_over_http(self, monkeypatch):
        seen = []
        monkeypatch.setattr(
            relay_info.httpx, "get",
            lambda url, **_k: (seen.append(url), httpx.Response(
                200, json={}, request=httpx.Request("GET", url)))[1],
        )
        relay_info.fetch_relay_info("ws://localhost:7777")
        assert seen == ["http://localhost:7777"]

    @pytest.mark.parametrize("failure", [
        httpx.ConnectTimeout("slow"),
        httpx.ConnectError("down"),
    ])
    def test_an_unreachable_document_is_unknown_not_refused(self, monkeypatch, failure):
        def _boom(*_a, **_k):
            raise failure

        monkeypatch.setattr(relay_info.httpx, "get", _boom)
        assert relay_info.fetch_relay_info("wss://relay.test") is None
        assert relay_info.relay_refusal(
            "wss://relay.test", dm_kinds=DM_KINDS, min_retention_seconds=600,
        ) is None

    def test_an_error_status_is_unknown(self, monkeypatch):
        monkeypatch.setattr(
            relay_info.httpx, "get",
            lambda url, **_k: httpx.Response(503, request=httpx.Request("GET", url)),
        )
        assert relay_info.fetch_relay_info("wss://relay.test") is None

    @pytest.mark.parametrize("body", ["not json", "[1, 2]", "null"])
    def test_a_document_that_is_not_an_object_is_unknown(self, monkeypatch, body):
        monkeypatch.setattr(
            relay_info.httpx, "get",
            lambda url, **_k: httpx.Response(200, text=body, request=httpx.Request("GET", url)),
        )
        assert relay_info.fetch_relay_info("wss://relay.test") is None


TEMPLATES = {"svc": CredentialTemplate(service="svc", version=1, fields={"api_key": FieldSpec()})}
EPHEMERAL = "wss://relay.snort.test"
DURABLE = "wss://relay.primal.test"


class FakeWS:
    def __init__(self, frames):
        self._frames = list(frames)

    def send(self, _msg):
        pass

    def settimeout(self, _t):
        pass

    def recv(self):
        if not self._frames:
            raise TimeoutError("timed out")
        return self._frames.pop(0)

    def close(self):
        pass


def _exchange(relays):
    return NostrCredentialExchange(nsec=PrivateKey().nsec, templates=TEMPLATES, relays=relays)


def _documents(monkeypatch, by_relay):
    """Serve NIP-11 documents by relay; a relay not listed serves none."""
    def _get(url, **_k):
        relay = "wss://" + url[len("https://"):]
        if relay not in by_relay:
            raise httpx.ConnectError("no document")
        return httpx.Response(200, json=by_relay[relay], request=httpx.Request("GET", url))

    monkeypatch.setattr(relay_info.httpx, "get", _get)


def _every_relay_serves_reads(monkeypatch):
    monkeypatch.setattr(
        "tollbooth.nostr_credentials.create_connection",
        lambda *_a, **_k: FakeWS([json.dumps(["EOSE", "rvz"])]),
    )


class TestRendezvousSelection:
    def test_an_in_memory_relay_does_not_serve_dms(self, monkeypatch):
        _documents(monkeypatch, {EPHEMERAL: MEMLAY})
        _every_relay_serves_reads(monkeypatch)
        serves, detail = _exchange([EPHEMERAL])._relay_serves_dm_reads(EPHEMERAL)
        assert serves is False
        assert "will not hold DMs" in detail
        assert "in-memory" in detail

    def test_a_durable_relay_still_serves_dms(self, monkeypatch):
        _documents(monkeypatch, {DURABLE: STRFRY})
        _every_relay_serves_reads(monkeypatch)
        assert _exchange([DURABLE])._relay_serves_dm_reads(DURABLE) == (True, "")

    def test_a_relay_with_no_document_keeps_the_current_behaviour(self, monkeypatch):
        _documents(monkeypatch, {})
        _every_relay_serves_reads(monkeypatch)
        assert _exchange([DURABLE])._relay_serves_dm_reads(DURABLE) == (True, "")

    def test_the_document_is_read_once_per_verdict(self, monkeypatch):
        reads = []
        monkeypatch.setattr(
            "tollbooth.nostr_credentials.relay_refusal",
            lambda url, **_k: (reads.append(url), None)[1],
        )
        _every_relay_serves_reads(monkeypatch)
        exchange = _exchange([DURABLE])
        exchange._relay_serves_dm_reads(DURABLE)
        exchange._relay_serves_dm_reads(DURABLE)
        assert reads == [DURABLE]

    def test_the_refusal_never_opens_a_socket(self, monkeypatch):
        _documents(monkeypatch, {EPHEMERAL: MEMLAY})

        def _no_socket(*_a, **_k):
            raise AssertionError("an in-memory relay must be refused before any REQ")

        monkeypatch.setattr("tollbooth.nostr_credentials.create_connection", _no_socket)
        assert _exchange([EPHEMERAL])._relay_serves_dm_reads(EPHEMERAL)[0] is False

    async def test_an_in_memory_relay_is_never_pinned_even_first_in_line(self, monkeypatch):
        """snort sat second in relays.json; first or second, it must lose."""
        _documents(monkeypatch, {EPHEMERAL: MEMLAY, DURABLE: STRFRY})
        _every_relay_serves_reads(monkeypatch)
        published = []
        monkeypatch.setattr(
            NostrCredentialExchange, "_publish_to_one_relay",
            lambda _self, _msg, url: (published.append(url), (True, ""))[1],
        )
        result = await _exchange([EPHEMERAL, DURABLE]).open_channel(
            "svc", greeting="hi", recipient_npub=PrivateKey().public_key.bech32(),
        )
        assert result["rendezvous_relay"] == DURABLE
        assert EPHEMERAL not in published

    async def test_only_in_memory_relays_is_unreachable_not_success(self, monkeypatch):
        from tollbooth.nostr_credentials import CourierUnreachableError

        _documents(monkeypatch, {EPHEMERAL: MEMLAY})
        _every_relay_serves_reads(monkeypatch)
        with pytest.raises(CourierUnreachableError) as excinfo:
            await _exchange([EPHEMERAL]).open_channel(
                "svc", greeting="hi", recipient_npub=PrivateKey().public_key.bech32(),
            )
        assert "will not hold DMs" in str(excinfo.value)
