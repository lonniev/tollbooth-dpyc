"""Shared Nostr publishing: signed builders, NIP-19 pointers, relay fan-out.

Signatures are checked with BIP-340 Schnorr (coincurve), not only pynostr's
wrapper. Relay I/O uses a local fake websocket — no live internet.
"""

from __future__ import annotations

import json
import time
from typing import Any
from unittest.mock import patch

import pytest
from coincurve import PublicKeyXOnly
from pynostr.bech32 import Encoding, bech32_decode, convertbits
from pynostr.event import Event
from pynostr.key import PrivateKey

from tollbooth import (
    build_note_event as exported_build_note_event,
)
from tollbooth.nostr_publish import (
    KIND_LONG_FORM,
    KIND_METADATA,
    KIND_RELAY_LIST,
    KIND_TEXT_NOTE,
    NostrPublishError,
    build_article_event,
    build_note_event,
    build_profile_metadata_event,
    build_relay_list_event,
    decode_naddr,
    decode_nevent,
    encode_naddr,
    encode_nevent,
    load_private_key,
    publish_event,
)

CREATED_AT = 1_700_000_000
EVENT_ID = "3bf0c63fcb93463407af97a5e5ee64fa883d107ef9e558472c4eb9aaaefa459d"
AUTHOR = "7e7e9c42a91bfef19fa929e5fda1b72e0ebc1a4c1141673e2794234d86addf4e"


def _key() -> PrivateKey:
    return PrivateKey()


def _assert_schnorr(event: dict[str, Any]) -> None:
    parsed = Event.from_dict(event)
    assert parsed.verify() is True
    pubkey = PublicKeyXOnly(bytes.fromhex(event["pubkey"]))
    assert pubkey.verify(bytes.fromhex(event["sig"]), bytes.fromhex(event["id"])) is True


def _tlv_items(bech: str, hrp: str) -> list[tuple[int, bytes]]:
    got_hrp, data, spec = bech32_decode(bech)
    assert got_hrp == hrp
    assert spec == Encoding.BECH32
    raw = bytes(convertbits(data, 5, 8, pad=False))
    items: list[tuple[int, bytes]] = []
    i = 0
    while i < len(raw):
        typ, length = raw[i], raw[i + 1]
        items.append((typ, raw[i + 2 : i + 2 + length]))
        i += 2 + length
    return items


class TestKeyLoading:
    def test_nsec_and_hex_load_the_same_key(self):
        key = _key()
        assert load_private_key(key.nsec).hex() == key.hex()
        assert load_private_key(key.hex()).hex() == key.hex()

    def test_empty_or_malformed_secret_is_refused(self):
        with pytest.raises(NostrPublishError):
            load_private_key("")
        with pytest.raises(NostrPublishError):
            load_private_key("not-a-key")
        with pytest.raises(NostrPublishError):
            load_private_key("nsec1invalid")


def test_package_export_builds_the_same_note():
    key = _key()
    event = exported_build_note_event(key.nsec, "exported", created_at=CREATED_AT)
    assert event["content"] == "exported"
    _assert_schnorr(event)


class TestNoteEvent:
    def test_plain_note_is_kind_1_and_schnorr_valid(self):
        key = _key()
        event = build_note_event(key.nsec, "hello nostr", created_at=CREATED_AT)
        assert event["kind"] == KIND_TEXT_NOTE
        assert event["content"] == "hello nostr"
        assert event["created_at"] == CREATED_AT
        assert event["pubkey"] == key.public_key.hex()
        assert event["tags"] == []
        _assert_schnorr(event)

    def test_hex_secret_signs_the_same_pubkey(self):
        key = _key()
        event = build_note_event(key.hex(), "hex signed", created_at=CREATED_AT)
        assert event["pubkey"] == key.public_key.hex()
        _assert_schnorr(event)

    def test_direct_reply_uses_a_single_root_marker(self):
        key = _key()
        parent = "aa" * 32
        author = "bb" * 32
        event = build_note_event(
            key.nsec,
            "replying",
            reply_to_event_id=parent,
            reply_to_pubkey=author,
            relay_hint="wss://relay.example",
            created_at=CREATED_AT,
        )
        assert event["tags"] == [
            ["e", parent, "wss://relay.example", "root", author],
            ["p", author],
        ]
        _assert_schnorr(event)

    def test_nested_reply_emits_root_then_reply(self):
        key = _key()
        root = "11" * 32
        parent = "22" * 32
        author = "33" * 32
        event = build_note_event(
            key.hex(),
            "nested",
            reply_to_event_id=parent,
            root_event_id=root,
            reply_to_pubkey=author,
            relay_hint="wss://nos.lol",
            created_at=CREATED_AT,
        )
        assert event["tags"][:2] == [
            ["e", root, "wss://nos.lol", "root", author],
            ["e", parent, "wss://nos.lol", "reply", author],
        ]
        assert ["p", author] in event["tags"]
        _assert_schnorr(event)

    def test_image_hashtag_and_extra_tags(self):
        key = _key()
        event = build_note_event(
            key.nsec,
            "photo https://cdn.example/a.jpg",
            image_urls=["https://cdn.example/a.jpg"],
            imeta=[{"url": "https://cdn.example/a.jpg", "m": "image/jpeg", "alt": "a bloom"}],
            hashtags=["#farm", "frost"],
            extra_tags=[["client", "tollbooth"]],
            created_at=CREATED_AT,
        )
        assert ["r", "https://cdn.example/a.jpg"] in event["tags"]
        assert [
            "imeta",
            "url https://cdn.example/a.jpg",
            "m image/jpeg",
            "alt a bloom",
        ] in event["tags"]
        assert ["t", "farm"] in event["tags"]
        assert ["t", "frost"] in event["tags"]
        assert ["client", "tollbooth"] in event["tags"]
        _assert_schnorr(event)

    def test_bad_reply_id_is_refused(self):
        with pytest.raises(NostrPublishError):
            build_note_event(_key().nsec, "x", reply_to_event_id="short")
        with pytest.raises(NostrPublishError):
            build_note_event(_key().nsec, "x", reply_to_event_id="zz" * 32)

    def test_bare_imeta_url_gets_a_mime_field(self):
        event = build_note_event(
            _key().nsec,
            "see https://cdn.example/a.jpg",
            imeta=["https://cdn.example/a.jpg", ["url https://cdn.example/b.jpg", "m image/png"]],
            created_at=CREATED_AT,
        )
        assert ["imeta", "url https://cdn.example/a.jpg", "m application/octet-stream"] in event["tags"]
        assert ["imeta", "url https://cdn.example/b.jpg", "m image/png"] in event["tags"]
        _assert_schnorr(event)

    def test_empty_imeta_is_refused(self):
        with pytest.raises(NostrPublishError):
            build_note_event(_key().nsec, "x", imeta=[""])
        with pytest.raises(NostrPublishError):
            build_note_event(_key().nsec, "x", imeta=[{}])


class TestArticleEvent:
    def test_kind_30023_carries_nip23_tags(self):
        key = _key()
        event = build_article_event(
            key.nsec,
            identifier="lorem-ipsum",
            title="Lorem Ipsum",
            content="# Hello\n\nMarkdown body.",
            summary="A short summary",
            image="https://cdn.example/cover.jpg",
            published_at=1_296_962_229,
            hashtags=["placeholder"],
            created_at=CREATED_AT,
        )
        assert event["kind"] == KIND_LONG_FORM
        assert event["content"] == "# Hello\n\nMarkdown body."
        assert event["tags"] == [
            ["d", "lorem-ipsum"],
            ["title", "Lorem Ipsum"],
            ["summary", "A short summary"],
            ["image", "https://cdn.example/cover.jpg"],
            ["published_at", "1296962229"],
            ["t", "placeholder"],
        ]
        _assert_schnorr(event)

    def test_empty_identifier_is_refused(self):
        with pytest.raises(NostrPublishError):
            build_article_event(_key().nsec, "  ", "Title", "Body")


class TestRelayListEvent:
    def test_kind_10002_omits_marker_when_read_and_write(self):
        key = _key()
        event = build_relay_list_event(
            key.nsec,
            [
                "wss://alicerelay.example.com",
                ("wss://expensive-relay.example2.com", "write"),
                {"url": "wss://nostr-relay.example.com", "marker": "read"},
                {"url": "wss://both.example", "read": True, "write": True},
            ],
            created_at=CREATED_AT,
        )
        assert event["kind"] == KIND_RELAY_LIST
        assert event["content"] == ""
        assert event["tags"] == [
            ["r", "wss://alicerelay.example.com"],
            ["r", "wss://expensive-relay.example2.com", "write"],
            ["r", "wss://nostr-relay.example.com", "read"],
            ["r", "wss://both.example"],
        ]
        _assert_schnorr(event)

    def test_unknown_marker_is_refused(self):
        with pytest.raises(NostrPublishError):
            build_relay_list_event(_key().nsec, [("wss://r.example", "admin")])

    def test_read_or_write_flags_and_empty_url(self):
        event = build_relay_list_event(
            _key().hex(),
            [
                {"relay": "wss://read.example", "read": True, "write": False},
                {"url": "wss://write.example", "read": False, "write": True},
            ],
            extra_tags=[["client", "tollbooth"]],
            created_at=CREATED_AT,
        )
        assert event["tags"] == [
            ["r", "wss://read.example", "read"],
            ["r", "wss://write.example", "write"],
            ["client", "tollbooth"],
        ]
        with pytest.raises(NostrPublishError):
            build_relay_list_event(_key().nsec, [""])
        with pytest.raises(NostrPublishError):
            build_relay_list_event(_key().nsec, [()])


class TestProfileMetadataEvent:
    def test_kind_0_bot_metadata(self):
        key = _key()
        event = build_profile_metadata_event(
            key.nsec,
            name="excalibur",
            display_name="eXcalibur",
            about="Agent npub",
            nip05="excalibur@tollbooth-dpyc.com",
            picture="https://cdn.example/p.png",
            banner="https://cdn.example/b.png",
            bot=True,
            created_at=CREATED_AT,
        )
        assert event["kind"] == KIND_METADATA
        meta = json.loads(event["content"])
        assert meta == {
            "name": "excalibur",
            "display_name": "eXcalibur",
            "about": "Agent npub",
            "nip05": "excalibur@tollbooth-dpyc.com",
            "picture": "https://cdn.example/p.png",
            "banner": "https://cdn.example/b.png",
            "bot": True,
        }
        _assert_schnorr(event)

    def test_bot_flag_can_be_cleared(self):
        event = build_profile_metadata_event(_key().hex(), name="human", bot=False)
        assert json.loads(event["content"])["bot"] is False
        _assert_schnorr(event)

    def test_extra_profile_fields_are_kept(self):
        event = build_profile_metadata_event(
            _key().nsec,
            extra={"website": "https://tollbooth-dpyc.com"},
            extra_tags=[["imeta", "url https://cdn.example/p.png", "m image/png"]],
        )
        meta = json.loads(event["content"])
        assert meta["website"] == "https://tollbooth-dpyc.com"
        assert meta["bot"] is True
        assert event["tags"] == [["imeta", "url https://cdn.example/p.png", "m image/png"]]
        _assert_schnorr(event)


class TestNip19:
    def test_nevent_round_trip_with_all_tlv_types(self):
        encoded = encode_nevent(
            EVENT_ID,
            relays=["wss://r.x.com", "wss://djbas.sadkb.com"],
            author_hex=AUTHOR,
            kind=1,
        )
        assert encoded.startswith("nevent1")
        decoded = decode_nevent(encoded)
        assert decoded.event_id == EVENT_ID
        assert decoded.relays == ("wss://r.x.com", "wss://djbas.sadkb.com")
        assert decoded.author == AUTHOR
        assert decoded.kind == 1

        items = _tlv_items(encoded, "nevent")
        assert items[0] == (0, bytes.fromhex(EVENT_ID))
        assert items[1] == (1, b"wss://r.x.com")
        assert items[2] == (1, b"wss://djbas.sadkb.com")
        assert items[3] == (2, bytes.fromhex(AUTHOR))
        assert items[4] == (3, (1).to_bytes(4, "big"))

    def test_nevent_minimal_is_just_type_0(self):
        encoded = encode_nevent(EVENT_ID)
        decoded = decode_nevent(encoded)
        assert decoded.event_id == EVENT_ID
        assert decoded.relays == ()
        assert decoded.author is None
        assert decoded.kind is None
        assert _tlv_items(encoded, "nevent") == [(0, bytes.fromhex(EVENT_ID))]

    def test_naddr_round_trip_with_all_tlv_types(self):
        encoded = encode_naddr(
            "lorem-ipsum",
            AUTHOR,
            kind=30023,
            relays=["wss://relay.example.com"],
        )
        assert encoded.startswith("naddr1")
        decoded = decode_naddr(encoded)
        assert decoded.identifier == "lorem-ipsum"
        assert decoded.pubkey == AUTHOR
        assert decoded.kind == 30023
        assert decoded.relays == ("wss://relay.example.com",)

        items = _tlv_items(encoded, "naddr")
        assert items[0] == (0, b"lorem-ipsum")
        assert items[1] == (1, b"wss://relay.example.com")
        assert items[2] == (2, bytes.fromhex(AUTHOR))
        assert items[3] == (3, (30023).to_bytes(4, "big"))

    def test_naddr_default_kind_is_30023(self):
        decoded = decode_naddr(encode_naddr("slug", AUTHOR))
        assert decoded.kind == KIND_LONG_FORM

    def test_wrong_hrp_or_truncated_tlv_is_refused(self):
        with pytest.raises(NostrPublishError):
            decode_nevent(encode_naddr("slug", AUTHOR))
        with pytest.raises(NostrPublishError):
            decode_naddr("naddr1qqq")
        with pytest.raises(NostrPublishError):
            encode_nevent("not-hex")

    def test_oversized_relay_hint_is_refused(self):
        with pytest.raises(NostrPublishError):
            encode_nevent(EVENT_ID, relays=["wss://" + ("a" * 250)])

    def test_empty_nevent_string_is_refused(self):
        with pytest.raises(NostrPublishError):
            decode_nevent("")

    def test_unknown_tlv_types_are_ignored_on_decode(self):
        from pynostr.bech32 import bech32_encode

        payload = bytes((0, 32)) + bytes.fromhex(EVENT_ID) + bytes((99, 1, 7))
        converted = convertbits(payload, 8, 5)
        encoded = bech32_encode("nevent", converted, Encoding.BECH32)
        decoded = decode_nevent(encoded)
        assert decoded.event_id == EVENT_ID


class FakeWS:
    """A websocket that records the EVENT and replies from a script."""

    def __init__(self, frames: list[Any], delay: float = 0.0):
        self._frames = list(frames)
        self.delay = delay
        self.sent: list[str] = []
        self.timeouts: list[float] = []
        self.closed = False

    def send(self, msg: str) -> None:
        self.sent.append(msg)

    def settimeout(self, timeout: float) -> None:
        self.timeouts.append(timeout)

    def recv(self) -> str:
        if self.delay:
            time.sleep(self.delay)
        if not self._frames:
            raise TimeoutError("timed out")
        frame = self._frames.pop(0)
        if isinstance(frame, Exception):
            raise frame
        return frame if isinstance(frame, str) else json.dumps(frame)

    def close(self) -> None:
        self.closed = True


def _ok(event_id: str, accepted: bool = True, message: str = "") -> str:
    return json.dumps(["OK", event_id, accepted, message])


@pytest.fixture
def signed_note() -> dict[str, Any]:
    return build_note_event(_key().nsec, "fan-out", created_at=CREATED_AT)


class TestPublishEvent:
    async def test_mixed_ok_reject_timeout(self, signed_note: dict[str, Any]):
        event_id = signed_note["id"]
        sockets = {
            "wss://ok.example": FakeWS([
                json.dumps(["NOTICE", "hello"]),
                _ok(event_id, True, "saved"),
            ]),
            "wss://reject.example": FakeWS([_ok(event_id, False, "rate-limited")]),
            "wss://timeout.example": FakeWS([], delay=0.05),
        }

        def connect(url: str, timeout: float | None = None) -> FakeWS:
            return sockets[url]

        with patch("websocket.create_connection", side_effect=connect):
            report = await publish_event(
                signed_note,
                ["wss://ok.example", "wss://reject.example", "wss://timeout.example"],
                timeout_seconds=0.2,
            )

        assert report.event_id == event_id
        assert report.succeeded_count == 1
        assert report.failed_count == 2
        assert report.any_ok is True
        by_relay = {item.relay: item for item in report.relays}
        assert by_relay["wss://ok.example"].ok is True
        assert by_relay["wss://ok.example"].message == "saved"
        assert by_relay["wss://reject.example"].ok is False
        assert "rate-limited" in (by_relay["wss://reject.example"].error or "")
        assert by_relay["wss://timeout.example"].ok is False
        assert by_relay["wss://timeout.example"].error
        sent = json.loads(sockets["wss://ok.example"].sent[0])
        assert sent[0] == "EVENT"
        assert sent[1]["id"] == event_id

    async def test_one_timeout_does_not_crash_the_publish(self, signed_note: dict[str, Any]):
        event_id = signed_note["id"]

        def connect(url: str, timeout: float | None = None) -> FakeWS:
            if "dead" in url:
                raise OSError("connection refused")
            return FakeWS([_ok(event_id, True, "")])

        with patch("websocket.create_connection", side_effect=connect):
            report = await publish_event(
                signed_note,
                ["wss://live.example", "wss://dead.example"],
                timeout_seconds=1,
            )
        assert report.any_ok is True
        assert report.succeeded_count == 1
        assert report.failed_count == 1

    async def test_ok_for_another_event_is_not_acceptance(self, signed_note: dict[str, Any]):
        def connect(url: str, timeout: float | None = None) -> FakeWS:
            return FakeWS([_ok("ff" * 32, True, "other")])

        with patch("websocket.create_connection", side_effect=connect):
            report = await publish_event(signed_note, ["wss://confused.example"], timeout_seconds=0.2)
        assert report.any_ok is False
        assert report.relays[0].ok is False

    async def test_relays_are_asked_together(self, signed_note: dict[str, Any]):
        event_id = signed_note["id"]

        def connect(url: str, timeout: float | None = None) -> FakeWS:
            return FakeWS([_ok(event_id, True, "")], delay=0.15)

        relays = [f"wss://r{i}.example" for i in range(4)]
        started = time.monotonic()
        with patch("websocket.create_connection", side_effect=connect):
            report = await publish_event(signed_note, relays, timeout_seconds=2)
        elapsed = time.monotonic() - started
        assert report.succeeded_count == 4
        assert elapsed < 0.5, f"four 0.15s relays took {elapsed:.2f}s — that is a series"

    async def test_json_string_event_and_empty_relays(self, signed_note: dict[str, Any]):
        empty = await publish_event(signed_note, [])
        assert empty.any_ok is False
        assert empty.relays == ()

        event_id = signed_note["id"]

        def connect(url: str, timeout: float | None = None) -> FakeWS:
            return FakeWS([_ok(event_id, True, "ok")])

        with patch("websocket.create_connection", side_effect=connect):
            report = await publish_event(json.dumps(signed_note), ["wss://ok.example"])
        assert report.any_ok is True

    async def test_malformed_event_json_is_refused(self):
        with pytest.raises(NostrPublishError):
            await publish_event("{not json", ["wss://ok.example"])
        with pytest.raises(NostrPublishError):
            await publish_event(["not", "an", "object"], ["wss://ok.example"])  # type: ignore[arg-type]

    async def test_unparseable_and_non_list_frames_are_skipped(self, signed_note: dict[str, Any]):
        event_id = signed_note["id"]

        def connect(url: str, timeout: float | None = None) -> FakeWS:
            return FakeWS(["not-json", json.dumps({"OK": True}), _ok(event_id, True, "saved")])

        with patch("websocket.create_connection", side_effect=connect):
            report = await publish_event(signed_note, ["wss://noisy.example"], timeout_seconds=1)
        assert report.any_ok is True
        assert report.relays[0].message == "saved"

    async def test_send_failure_is_recorded_not_raised(self, signed_note: dict[str, Any]):
        class BoomWS(FakeWS):
            def send(self, msg: str) -> None:
                raise OSError("broken pipe")

        def connect(url: str, timeout: float | None = None) -> BoomWS:
            return BoomWS([])

        with patch("websocket.create_connection", side_effect=connect):
            report = await publish_event(signed_note, ["wss://boom.example"], timeout_seconds=1)
        assert report.any_ok is False
        assert "broken pipe" in (report.relays[0].error or "")
