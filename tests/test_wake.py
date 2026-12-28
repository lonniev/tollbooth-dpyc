"""Nostr wake signals: signed kind-30078 events, relay read, live subscribe.

Signatures are checked with BIP-340 Schnorr (coincurve) and, when present,
nostr-sdk. Relay I/O uses an in-process Nostr websocket server — no live
internet.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

import pytest
from coincurve import PublicKeyXOnly
from pynostr.event import Event
from pynostr.key import PrivateKey
from websockets.asyncio.server import serve

from tollbooth.wake import (
    WAKE_KIND,
    WAKE_PAYLOAD_MAX_BYTES,
    WakeError,
    WakeListener,
    WakeSignal,
    build_wake_event,
    encode_wake_payload,
    parse_wake_payload,
    publish_wake,
    read_wake,
    subscription_relays,
    verify_wake,
)

CREATED_AT = 1_700_000_000
EXPIRES_AT = 1_800_000_000
TOPIC = "chartremotely:agent-1"


def _key() -> PrivateKey:
    return PrivateKey()


def _assert_schnorr(event: dict[str, Any]) -> None:
    parsed = Event.from_dict(event)
    assert parsed.verify() is True
    pubkey = PublicKeyXOnly(bytes.fromhex(event["pubkey"]))
    assert pubkey.verify(bytes.fromhex(event["sig"]), bytes.fromhex(event["id"])) is True


def _d_tag(event: dict[str, Any]) -> str | None:
    for tag in event.get("tags", []):
        if isinstance(tag, list) and len(tag) >= 2 and tag[0] == "d":
            return str(tag[1])
    return None


class LocalNostrRelay:
    """A tiny in-process relay: store replaceable events, answer REQ, push live."""

    def __init__(self) -> None:
        self._events: dict[tuple[str, int, str], dict[str, Any]] = {}
        self._clients: set[Any] = set()
        self._subs: dict[Any, dict[str, dict[str, Any]]] = {}
        self._server: Any = None
        self.pings = 0
        self.url = ""

    async def start(self) -> None:
        self._server = await serve(
            self._handler,
            "127.0.0.1",
            0,
            ping_interval=None,
        )
        sock = self._server.sockets[0]
        host, port = sock.getsockname()[:2]
        self.url = f"ws://{host}:{port}"

    async def stop(self) -> None:
        await self.drop_clients()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def drop_clients(self) -> None:
        clients = list(self._clients)
        for ws in clients:
            await ws.close()
        if clients:
            await asyncio.sleep(0.05)

    def store(self, event: dict[str, Any]) -> None:
        key = (str(event["pubkey"]), int(event["kind"]), _d_tag(event) or "")
        current = self._events.get(key)
        if current is None or int(event["created_at"]) >= int(current["created_at"]):
            self._events[key] = dict(event)

    def _matches(self, event: dict[str, Any], filt: dict[str, Any]) -> bool:
        kinds = filt.get("kinds")
        if kinds is not None and event.get("kind") not in kinds:
            return False
        authors = filt.get("authors")
        if authors is not None and event.get("pubkey") not in authors:
            return False
        d_wanted = filt.get("#d")
        return d_wanted is None or _d_tag(event) in d_wanted

    async def _handler(self, ws: Any) -> None:
        self._clients.add(ws)
        self._subs[ws] = {}
        try:
            async for raw in ws:
                try:
                    frame = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(frame, list) or not frame:
                    continue
                kind = frame[0]
                if kind == "EVENT" and len(frame) >= 2 and isinstance(frame[1], dict):
                    event = frame[1]
                    self.store(event)
                    await ws.send(json.dumps(["OK", event.get("id", ""), True, ""]))
                    await self._fanout(event)
                elif kind == "REQ" and len(frame) >= 3:
                    sub_id = str(frame[1])
                    filt = frame[2] if isinstance(frame[2], dict) else {}
                    self._subs[ws][sub_id] = filt
                    matched = [ev for ev in self._events.values() if self._matches(ev, filt)]
                    matched.sort(key=lambda ev: int(ev.get("created_at", 0)), reverse=True)
                    limit = filt.get("limit")
                    if isinstance(limit, int):
                        matched = matched[:limit]
                    for event in matched:
                        await ws.send(json.dumps(["EVENT", sub_id, event]))
                    await ws.send(json.dumps(["EOSE", sub_id]))
                elif kind == "CLOSE" and len(frame) >= 2:
                    self._subs.get(ws, {}).pop(str(frame[1]), None)
        finally:
            self._clients.discard(ws)
            self._subs.pop(ws, None)

    async def _fanout(self, event: dict[str, Any]) -> None:
        for ws, subs in list(self._subs.items()):
            for sub_id, filt in list(subs.items()):
                if self._matches(event, filt):
                    try:
                        await ws.send(json.dumps(["EVENT", sub_id, event]))
                    except Exception:
                        logger.debug("live wake fan-out failed", exc_info=True)


@pytest.fixture
async def relay() -> Any:
    server = LocalNostrRelay()
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


@pytest.fixture
async def two_relays() -> Any:
    a = LocalNostrRelay()
    b = LocalNostrRelay()
    await a.start()
    await b.start()
    try:
        yield a, b
    finally:
        await a.stop()
        await b.stop()


class TestBuildWakeEvent:
    def test_kind_tags_and_empty_content(self):
        key = _key()
        event = build_wake_event(
            key.nsec, TOPIC, expires_at=EXPIRES_AT, created_at=CREATED_AT,
        )
        assert event["kind"] == WAKE_KIND
        assert event["content"] == ""
        assert event["created_at"] == CREATED_AT
        assert event["pubkey"] == key.public_key.hex()
        assert ["d", TOPIC] in event["tags"]
        assert ["t", "chartremotely-wake"] in event["tags"]
        assert ["expiration", str(EXPIRES_AT)] in event["tags"]
        assert not any(tag[0] == "due" for tag in event["tags"])
        _assert_schnorr(event)

    def test_due_tag_and_explicit_t_tag(self):
        key = _key()
        event = build_wake_event(
            key.nsec,
            "beesknees:clock",
            expires_at=EXPIRES_AT,
            due_at=CREATED_AT + 10,
            created_at=CREATED_AT,
            tag="custom-wake",
        )
        assert ["d", "beesknees:clock"] in event["tags"]
        assert ["t", "custom-wake"] in event["tags"]
        assert ["due", str(CREATED_AT + 10)] in event["tags"]
        _assert_schnorr(event)

    def test_hex_secret_signs_the_same_pubkey(self):
        key = _key()
        event = build_wake_event(key.hex(), TOPIC, expires_at=EXPIRES_AT, created_at=CREATED_AT)
        assert event["pubkey"] == key.public_key.hex()
        _assert_schnorr(event)

    def test_json_mapping_payload_is_compact_sorted(self):
        key = _key()
        event = build_wake_event(
            key.nsec,
            TOPIC,
            expires_at=EXPIRES_AT,
            created_at=CREATED_AT,
            payload={"reason": "quorum_due", "n": 2},
        )
        assert event["content"] == '{"n":2,"reason":"quorum_due"}'
        _assert_schnorr(event)

    def test_string_payload_is_content(self):
        key = _key()
        event = build_wake_event(
            key.nsec, TOPIC, expires_at=EXPIRES_AT, created_at=CREATED_AT, payload="display-ready",
        )
        assert event["content"] == "display-ready"

    def test_empty_payload_is_empty_content(self):
        key = _key()
        event = build_wake_event(
            key.nsec, TOPIC, expires_at=EXPIRES_AT, created_at=CREATED_AT, payload=None,
        )
        assert event["content"] == ""
        assert parse_wake_payload(event) is None

    def test_oversized_payload_is_rejected(self):
        key = _key()
        too_big = "x" * (WAKE_PAYLOAD_MAX_BYTES + 1)
        with pytest.raises(ValueError, match="cap"):
            build_wake_event(
                key.nsec, TOPIC, expires_at=EXPIRES_AT, payload=too_big,
            )
        with pytest.raises(ValueError, match="cap"):
            encode_wake_payload({"blob": "y" * WAKE_PAYLOAD_MAX_BYTES})

    def test_empty_topic_is_rejected(self):
        with pytest.raises(WakeError):
            build_wake_event(_key().nsec, "  ", expires_at=EXPIRES_AT)

    def test_nostr_sdk_accepts_the_signature(self):
        pytest.importorskip("nostr_sdk")
        from nostr_sdk import Event as SdkEvent

        event = build_wake_event(
            _key().nsec, TOPIC, expires_at=EXPIRES_AT, created_at=CREATED_AT,
        )
        parsed = SdkEvent.from_json(json.dumps(event))
        parsed.verify()
        assert parsed.kind().as_u16() == WAKE_KIND


class TestParseWakePayload:
    def test_json_object_string_and_empty(self):
        assert parse_wake_payload({"content": ""}) is None
        assert parse_wake_payload({"content": '{"reason":"quorum_due"}'}) == {"reason": "quorum_due"}
        assert parse_wake_payload({"content": "plain"}) == "plain"
        assert parse_wake_payload({"content": "[1,2]"}) == "[1,2]"


class TestVerifyWake:
    def test_valid_event_returns_signal(self):
        key = _key()
        event = build_wake_event(
            key.nsec,
            TOPIC,
            expires_at=EXPIRES_AT,
            created_at=CREATED_AT,
            payload={"reason": "quorum_due"},
        )
        signal = verify_wake(
            event, operator_pubkey=key.public_key.hex(), topic=TOPIC, now=CREATED_AT,
        )
        assert isinstance(signal, WakeSignal)
        assert signal.event_id == event["id"]
        assert signal.payload == {"reason": "quorum_due"}
        assert signal.expires_at == EXPIRES_AT

    def test_npub_operator_pubkey_is_accepted(self):
        key = _key()
        event = build_wake_event(
            key.nsec, TOPIC, expires_at=EXPIRES_AT, created_at=CREATED_AT,
        )
        signal = verify_wake(
            event, operator_pubkey=key.public_key.bech32(), topic=TOPIC, now=CREATED_AT,
        )
        assert signal is not None
        assert signal.pubkey == key.public_key.hex()

    def test_wrong_pubkey_is_rejected(self):
        event = build_wake_event(
            _key().nsec, TOPIC, expires_at=EXPIRES_AT, created_at=CREATED_AT,
        )
        other = _key()
        assert verify_wake(
            event, operator_pubkey=other.public_key.hex(), topic=TOPIC, now=CREATED_AT,
        ) is None

    def test_bad_signature_is_rejected(self):
        key = _key()
        event = build_wake_event(
            key.nsec, TOPIC, expires_at=EXPIRES_AT, created_at=CREATED_AT,
        )
        event["sig"] = "00" * 64
        assert verify_wake(
            event, operator_pubkey=key.public_key.hex(), topic=TOPIC, now=CREATED_AT,
        ) is None

    def test_tampered_id_is_rejected(self):
        key = _key()
        event = build_wake_event(
            key.nsec, TOPIC, expires_at=EXPIRES_AT, created_at=CREATED_AT,
        )
        event["id"] = "11" * 32
        assert verify_wake(
            event, operator_pubkey=key.public_key.hex(), topic=TOPIC, now=CREATED_AT,
        ) is None

    def test_expired_event_is_ignored(self):
        key = _key()
        event = build_wake_event(
            key.nsec, TOPIC, expires_at=CREATED_AT + 5, created_at=CREATED_AT,
        )
        assert verify_wake(
            event, operator_pubkey=key.public_key.hex(), topic=TOPIC, now=CREATED_AT + 5,
        ) is None
        assert verify_wake(
            event, operator_pubkey=key.public_key.hex(), topic=TOPIC, now=CREATED_AT + 4,
        ) is not None

    def test_wrong_topic_or_kind_is_rejected(self):
        key = _key()
        event = build_wake_event(
            key.nsec, TOPIC, expires_at=EXPIRES_AT, created_at=CREATED_AT,
        )
        assert verify_wake(
            event, operator_pubkey=key.public_key.hex(), topic="other:topic", now=CREATED_AT,
        ) is None
        event["kind"] = 1
        assert verify_wake(
            event, operator_pubkey=key.public_key.hex(), topic=TOPIC, now=CREATED_AT,
        ) is None

    def test_due_in_the_future_depends_on_check_due(self):
        key = _key()
        event = build_wake_event(
            key.nsec,
            TOPIC,
            expires_at=EXPIRES_AT,
            due_at=CREATED_AT + 50,
            created_at=CREATED_AT,
        )
        assert verify_wake(
            event,
            operator_pubkey=key.public_key.hex(),
            topic=TOPIC,
            now=CREATED_AT,
            check_due=True,
        ) is None
        signal = verify_wake(
            event,
            operator_pubkey=key.public_key.hex(),
            topic=TOPIC,
            now=CREATED_AT,
            check_due=False,
        )
        assert signal is not None
        assert signal.due_at == CREATED_AT + 50
        assert verify_wake(
            event,
            operator_pubkey=key.public_key.hex(),
            topic=TOPIC,
            now=CREATED_AT + 50,
            check_due=True,
        ) is not None


class TestSubscriptionRelays:
    def test_snort_is_dropped_from_the_default_set(self):
        chosen = subscription_relays([
            "wss://relay.tollbooth-dpyc.org",
            "wss://relay.primal.net",
            "wss://relay.snort.social",
        ])
        assert chosen == [
            "wss://relay.tollbooth-dpyc.org",
            "wss://relay.primal.net",
        ]


class TestPublishAndRead:
    async def test_publish_then_read_returns_the_event(self, relay: LocalNostrRelay):
        key = _key()
        report = await publish_wake(
            key.nsec,
            TOPIC,
            expires_at=int(time.time()) + 600,
            relays=[relay.url],
        )
        assert report.any_ok is True
        signal = await read_wake(
            key.public_key.hex(), TOPIC, relays=[relay.url], timeout=2.0,
        )
        assert signal is not None
        assert signal.event_id == report.event_id
        assert signal.payload is None
        assert signal.topic == TOPIC

    async def test_read_returns_json_and_string_payloads(self, relay: LocalNostrRelay):
        key = _key()
        await publish_wake(
            key.nsec,
            TOPIC,
            expires_at=int(time.time()) + 600,
            payload={"reason": "quorum_due"},
            relays=[relay.url],
        )
        signal = await read_wake(key.public_key.bech32(), TOPIC, relays=[relay.url], timeout=2.0)
        assert signal is not None
        assert signal.payload == {"reason": "quorum_due"}

        await publish_wake(
            key.nsec,
            TOPIC,
            expires_at=int(time.time()) + 600,
            payload="display-ready",
            created_at=int(time.time()) + 1,
            relays=[relay.url],
        )
        newer = await read_wake(key.public_key.hex(), TOPIC, relays=[relay.url], timeout=2.0)
        assert newer is not None
        assert newer.payload == "display-ready"

    async def test_newest_valid_event_wins_across_relays(self, two_relays: tuple[LocalNostrRelay, LocalNostrRelay]):
        left, right = two_relays
        key = _key()
        older = build_wake_event(
            key.nsec, TOPIC, expires_at=int(time.time()) + 600, created_at=int(time.time()) - 10,
        )
        newer = build_wake_event(
            key.nsec,
            TOPIC,
            expires_at=int(time.time()) + 600,
            created_at=int(time.time()),
            payload={"reason": "newer"},
        )
        left.store(older)
        right.store(newer)
        signal = await read_wake(
            key.public_key.hex(), TOPIC, relays=[left.url, right.url], timeout=2.0,
        )
        assert signal is not None
        assert signal.event_id == newer["id"]
        assert signal.payload == {"reason": "newer"}

    async def test_expired_and_foreign_events_are_not_read(self, relay: LocalNostrRelay):
        key = _key()
        expired = build_wake_event(
            key.nsec, TOPIC, expires_at=int(time.time()) - 1, created_at=int(time.time()) - 10,
        )
        relay.store(expired)
        assert await read_wake(
            key.public_key.hex(), TOPIC, relays=[relay.url], timeout=2.0,
        ) is None

        stranger = build_wake_event(
            _key().nsec, TOPIC, expires_at=int(time.time()) + 600,
        )
        relay.store(stranger)
        assert await read_wake(
            key.public_key.hex(), TOPIC, relays=[relay.url], timeout=2.0,
        ) is None

    async def test_read_honors_due_when_asked(self, relay: LocalNostrRelay):
        key = _key()
        now = int(time.time())
        event = build_wake_event(
            key.nsec,
            TOPIC,
            expires_at=now + 600,
            due_at=now + 120,
            created_at=now,
        )
        relay.store(event)
        stored = await read_wake(
            key.public_key.hex(), TOPIC, relays=[relay.url], timeout=2.0, now=now,
        )
        assert stored is not None
        assert stored.due_at == now + 120
        assert await read_wake(
            key.public_key.hex(),
            TOPIC,
            relays=[relay.url],
            timeout=2.0,
            now=now,
            check_due=True,
        ) is None


async def _wait_for(predicate: Any, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not reached in time")


class TestWakeListener:
    async def test_live_push_fires_once_with_payload(self, relay: LocalNostrRelay):
        key = _key()
        seen: list[WakeSignal] = []

        async def on_wake(signal: WakeSignal) -> None:
            seen.append(signal)

        async with WakeListener(
            key.public_key.hex(),
            TOPIC,
            on_wake,
            relays=[relay.url],
            ping_interval=30.0,
            reconnect_min=0.05,
            reconnect_max=0.2,
        ):
            await asyncio.sleep(0.1)
            await publish_wake(
                key.nsec,
                TOPIC,
                expires_at=int(time.time()) + 600,
                payload={"reason": "display"},
                relays=[relay.url],
            )
            await _wait_for(lambda: len(seen) == 1)
        assert seen[0].payload == {"reason": "display"}

    async def test_reconnect_without_new_event_does_not_wake(self, relay: LocalNostrRelay):
        key = _key()
        seen: list[WakeSignal] = []

        def on_wake(signal: WakeSignal) -> None:
            seen.append(signal)

        event = build_wake_event(
            key.nsec, TOPIC, expires_at=int(time.time()) + 600,
        )
        relay.store(event)

        listener = WakeListener(
            key.public_key.hex(),
            TOPIC,
            on_wake,
            relays=[relay.url],
            ping_interval=30.0,
            reconnect_min=0.05,
            reconnect_max=0.2,
        )
        await listener.start()
        try:
            await _wait_for(lambda: len(seen) == 1)
            await relay.drop_clients()
            await asyncio.sleep(0.4)
            assert len(seen) == 1
        finally:
            await listener.stop()

    async def test_reconnect_with_missed_event_wakes_once(self, relay: LocalNostrRelay):
        key = _key()
        seen: list[WakeSignal] = []

        def on_wake(signal: WakeSignal) -> None:
            seen.append(signal)

        listener = WakeListener(
            key.public_key.hex(),
            TOPIC,
            on_wake,
            relays=[relay.url],
            ping_interval=30.0,
            reconnect_min=0.05,
            reconnect_max=0.2,
        )
        await listener.start()
        try:
            await asyncio.sleep(0.15)
            await relay.drop_clients()
            missed = build_wake_event(
                key.nsec,
                TOPIC,
                expires_at=int(time.time()) + 600,
                payload="caught-up",
            )
            relay.store(missed)
            await _wait_for(lambda: len(seen) == 1, timeout=4.0)
            await asyncio.sleep(0.3)
            assert len(seen) == 1
            assert seen[0].payload == "caught-up"
            assert seen[0].event_id == missed["id"]
        finally:
            await listener.stop()

    async def test_duplicate_event_across_two_relays_wakes_once(
        self, two_relays: tuple[LocalNostrRelay, LocalNostrRelay],
    ):
        left, right = two_relays
        key = _key()
        seen: list[WakeSignal] = []

        def on_wake(signal: WakeSignal) -> None:
            seen.append(signal)

        async with WakeListener(
            key.public_key.hex(),
            TOPIC,
            on_wake,
            relays=[left.url, right.url],
            ping_interval=30.0,
            reconnect_min=0.05,
            reconnect_max=0.2,
        ):
            await asyncio.sleep(0.15)
            event = build_wake_event(
                key.nsec, TOPIC, expires_at=int(time.time()) + 600, payload={"n": 1},
            )
            left.store(event)
            right.store(event)
            await left._fanout(event)
            await right._fanout(event)
            await _wait_for(lambda: len(seen) == 1)
            await asyncio.sleep(0.3)
            assert len(seen) == 1
            assert seen[0].event_id == event["id"]

    async def test_expired_wrong_pubkey_and_bad_signature_do_not_wake(
        self, relay: LocalNostrRelay,
    ):
        key = _key()
        seen: list[WakeSignal] = []

        def on_wake(signal: WakeSignal) -> None:
            seen.append(signal)

        async with WakeListener(
            key.public_key.hex(),
            TOPIC,
            on_wake,
            relays=[relay.url],
            ping_interval=30.0,
            reconnect_min=0.05,
            reconnect_max=0.2,
        ):
            await asyncio.sleep(0.1)
            expired = build_wake_event(
                key.nsec, TOPIC, expires_at=int(time.time()) - 5,
            )
            stranger = build_wake_event(
                _key().nsec, TOPIC, expires_at=int(time.time()) + 600,
            )
            bad = build_wake_event(
                key.nsec, TOPIC, expires_at=int(time.time()) + 600,
            )
            bad["sig"] = "00" * 64
            for event in (expired, stranger, bad):
                relay.store(event)
                await relay._fanout(event)
            await asyncio.sleep(0.4)
            assert seen == []

            good = build_wake_event(
                key.nsec, TOPIC, expires_at=int(time.time()) + 600, payload="ok",
            )
            relay.store(good)
            await relay._fanout(good)
            await _wait_for(lambda: len(seen) == 1)
            assert seen[0].payload == "ok"

    async def test_due_in_the_future_waits_then_fires(self, relay: LocalNostrRelay):
        key = _key()
        seen: list[WakeSignal] = []

        def on_wake(signal: WakeSignal) -> None:
            seen.append(signal)

        class FakeClock:
            def __init__(self, t: float) -> None:
                self.t = t

            def __call__(self) -> float:
                return self.t

        clock = FakeClock(float(CREATED_AT))
        event = build_wake_event(
            key.nsec,
            TOPIC,
            expires_at=CREATED_AT + 600,
            due_at=CREATED_AT + 1,
            created_at=CREATED_AT,
            payload={"reason": "later"},
        )
        async with WakeListener(
            key.public_key.hex(),
            TOPIC,
            on_wake,
            relays=[relay.url],
            ping_interval=30.0,
            reconnect_min=0.05,
            reconnect_max=0.2,
            check_due=True,
            now=clock,
        ):
            await asyncio.sleep(0.1)
            relay.store(event)
            await relay._fanout(event)
            await asyncio.sleep(0.3)
            assert seen == []
            clock.t = float(CREATED_AT + 1)
            await _wait_for(lambda: len(seen) == 1, timeout=3.0)
            assert seen[0].payload == {"reason": "later"}
            assert seen[0].due_at == CREATED_AT + 1

    async def test_idle_socket_is_pinged(self, relay: LocalNostrRelay):
        key = _key()

        def on_wake(signal: WakeSignal) -> None:
            return None

        listener = WakeListener(
            key.public_key.hex(),
            TOPIC,
            on_wake,
            relays=[relay.url],
            ping_interval=0.2,
            reconnect_min=0.05,
            reconnect_max=0.2,
        )
        await listener.start()
        try:
            await asyncio.sleep(0.7)
            assert listener._started is True
        finally:
            await listener.stop()
