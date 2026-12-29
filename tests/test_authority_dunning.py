"""Tests for the low-cert-balance notice path.

When an actor's ``purchase_credits`` is refused because *its own* balance at
its certifying Authority is exhausted, the SDK returns a kind
``authority_insufficient_balance`` situation to the patron and sends one
marker-tagged reminder to the actor's own npub. The reminder is signed by a
fresh ephemeral key, the same delivery a login request to the operator uses,
because clients do not surface a DM from yourself. Dedup matches the marker
and the recipient, not the author, so a later ephemeral sender still sees the
reminder that is already queued.
"""

from __future__ import annotations

import json
import time

import pytest
from pynostr.key import PrivateKey

from tollbooth import runtime as rt_mod
from tollbooth.nostr_credentials import NostrCredentialExchange


def _make_exchange(**kwargs) -> NostrCredentialExchange:
    return NostrCredentialExchange(
        nsec=kwargs.pop("nsec", PrivateKey().nsec),
        relays=kwargs.pop("relays", ["wss://relay.test.com"]),
        templates={},
        **kwargs,
    )


# ── NIP-04 marker tag ────────────────────────────────────────────────


def test_nip04_dm_carries_extra_tags():
    """extra_tags are appended to the kind-4 event alongside p + expiration."""
    ex = _make_exchange()
    recipient_hex = PrivateKey().public_key.hex()

    msg = ex._build_nip04_dm(
        recipient_hex, "hello", extra_tags=[["t", "dpyc-dunning"]],
    )
    _, event = json.loads(msg)

    assert event["kind"] == 4
    assert ["t", "dpyc-dunning"] in event["tags"]
    assert ["p", recipient_hex] in event["tags"]
    assert any(t[0] == "expiration" for t in event["tags"])


def test_nip04_dm_without_extra_tags_unchanged():
    """Omitting extra_tags leaves only the canonical p + expiration tags."""
    ex = _make_exchange()
    recipient_hex = PrivateKey().public_key.hex()

    _, event = json.loads(ex._build_nip04_dm(recipient_hex, "hi"))

    tag_names = [t[0] for t in event["tags"]]
    assert tag_names == ["p", "expiration"]


def test_ephemeral_send_signs_the_kind4_leg_with_a_throwaway_key(monkeypatch):
    """The notice author is not the operator key, and the marker stays queryable."""
    ex = _make_exchange()
    recipient = PrivateKey().public_key.bech32()
    published: list[str] = []

    def capture(message, target_relay=None):
        published.append(message)
        return True, ""

    monkeypatch.setattr(ex, "_publish_event", capture)
    ex.send_dm_from_ephemeral(
        recipient, "refill", extra_tags=[["t", "dpyc-dunning"]],
    )
    kind4 = [
        json.loads(msg)[1] for msg in published
        if json.loads(msg)[0] == "EVENT" and json.loads(msg)[1].get("kind") == 4
    ]
    assert kind4
    event = kind4[0]
    assert event["pubkey"] != ex._pubkey_hex
    assert ["t", "dpyc-dunning"] in event["tags"]
    from tollbooth.npub import npub_to_hex
    assert ["p", npub_to_hex(recipient)] in event["tags"]


# ── relay-as-cache query ─────────────────────────────────────────────


def test_has_recent_tagged_dm_disabled_returns_false():
    """A disabled exchange cannot query; it answers False (caller may send)."""
    ex = _make_exchange(nsec="definitely-not-a-valid-nsec")
    assert ex._enabled is False
    assert ex.has_recent_tagged_dm("npub1whatever", "dpyc-dunning") is False


def test_has_recent_tagged_dm_matches_recipient_and_tag_not_author(monkeypatch):
    """An ephemeral sender changes the author, so dedup ignores authorship."""
    ex = _make_exchange()
    recipient_npub = PrivateKey().public_key.bech32()
    captured: dict = {}

    def fake_query(relay_url, sub_id, filt):
        captured["filt"] = filt
        return True

    monkeypatch.setattr(ex, "_query_one_relay_has_event", fake_query)

    assert ex.has_recent_tagged_dm(
        recipient_npub, "dpyc-dunning", within_seconds=600,
    ) is True

    f = captured["filt"]
    assert f["kinds"] == [4]
    assert "authors" not in f
    assert f["#t"] == ["dpyc-dunning"]
    assert f["#p"]
    assert "since" in f and f["limit"] == 1


def test_has_recent_tagged_dm_false_when_no_relay_has_event(monkeypatch):
    ex = _make_exchange(relays=["wss://a.test", "wss://b.test"])
    recipient_npub = PrivateKey().public_key.bech32()
    monkeypatch.setattr(
        ex, "_query_one_relay_has_event", lambda *a, **k: False,
    )
    assert ex.has_recent_tagged_dm(recipient_npub, "dpyc-dunning") is False


# ── dunning dispatcher ───────────────────────────────────────────────


class _FakeExchange:
    def __init__(self, has_recent: bool):
        self._has_recent = has_recent
        self.recent_args = None
        self.sent: list = []
        self.sent_as: list = []

    def has_recent_tagged_dm(self, npub, tag, *, within_seconds=600):
        self.recent_args = (npub, tag, within_seconds)
        return self._has_recent

    def send_dm(self, npub, message, *, extra_tags=None):
        self.sent.append((npub, message, extra_tags))

    def send_dm_from_ephemeral(self, npub, message, *, extra_tags=None, expires_in=600):
        self.sent_as.append((npub, message, extra_tags))
        return True


class _FakeCourier:
    def __init__(self, exchange):
        self._exchange = exchange


@pytest.fixture
def no_aliases(monkeypatch):
    monkeypatch.setattr(rt_mod, "_known_nip05", lambda npub: "")


@pytest.mark.asyncio
async def test_dun_sends_from_an_ephemeral_key_to_the_operator(no_aliases):
    ex = _FakeExchange(has_recent=False)
    patron = "npub1patronxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
    notified = await rt_mod._dun_self_low_cert_balance(
        _FakeCourier(ex), "npub1self", "NorthAmerica", "optionality",
        patron_npub=patron, amount_sats=1500, authority_npub="npub1auth",
    )
    assert notified is True

    assert ex.sent == []
    assert len(ex.sent_as) == 1
    npub, message, extra_tags = ex.sent_as[0]
    assert npub == "npub1self"
    assert extra_tags == [["t", rt_mod._AUTHORITY_DUNNING_TAG]]
    assert "1500 sats" in message
    assert patron[:16] in message
    assert "optionality" in message
    assert "NorthAmerica" in message
    assert "purchase_credits" in message
    assert "NIP-" not in message
    assert ex.recent_args == ("npub1self", rt_mod._AUTHORITY_DUNNING_TAG, 600)


def test_notice_includes_aliases_only_when_known():
    with_alias = rt_mod._low_cert_notice(
        patron_npub="npub1patronxxxxxxxx",
        amount_sats=42,
        operator_label="Good Earth",
        authority_name="Prime",
        patron_nip05="pat@example.com",
        operator_nip05="earth@example.com",
        authority_nip05="prime@example.com",
    )
    assert "pat@example.com" in with_alias
    assert "Good Earth / earth@example.com" in with_alias
    assert "prime@example.com" in with_alias
    assert "Prime" not in with_alias.split("Authority", 1)[1]

    bare = rt_mod._low_cert_notice(
        patron_npub="npub1patronxxxxxxxx",
        amount_sats=42,
        operator_label="Good Earth",
        authority_name="Prime",
    )
    assert "@" not in bare
    assert "Prime" in bare
    assert "Good Earth" in bare


@pytest.mark.asyncio
async def test_dun_skips_send_when_reminder_already_queued(no_aliases):
    ex = _FakeExchange(has_recent=True)
    notified = await rt_mod._dun_self_low_cert_balance(
        _FakeCourier(ex), "npub1self", "NorthAmerica", "optionality",
    )
    assert notified is True
    assert ex.sent_as == []


@pytest.mark.asyncio
async def test_dun_noop_without_courier(no_aliases):
    assert await rt_mod._dun_self_low_cert_balance(None, "npub1self", "NA", "optionality") is False
    assert await rt_mod._dun_self_low_cert_balance(
        _FakeCourier(_FakeExchange(False)), "", "NA", "x",
    ) is False


@pytest.mark.asyncio
async def test_dun_finishes_the_send_before_it_returns(no_aliases):
    """Horizon freezes the process when the response returns, so the send
    has to complete on this call."""
    finished = []

    class _Slow(_FakeExchange):
        def send_dm_from_ephemeral(self, npub, message, *, extra_tags=None, expires_in=600):
            time.sleep(0.05)
            finished.append(True)
            return super().send_dm_from_ephemeral(
                npub, message, extra_tags=extra_tags, expires_in=expires_in,
            )

    ex = _Slow(has_recent=False)
    notified = await rt_mod._dun_self_low_cert_balance(
        _FakeCourier(ex), "npub1self", "NA", "op",
        patron_npub="npub1p", amount_sats=1,
    )
    assert notified is True
    assert finished == [True]
    assert len(ex.sent_as) == 1


@pytest.mark.asyncio
async def test_dun_gives_up_within_the_notice_budget(no_aliases, monkeypatch):
    monkeypatch.setattr(rt_mod, "SELF_NOTICE_TIMEOUT_S", 0.2)

    class _Hung(_FakeExchange):
        def send_dm_from_ephemeral(self, npub, message, *, extra_tags=None, expires_in=600):
            time.sleep(2)
            return True

    started = time.monotonic()
    notified = await rt_mod._dun_self_low_cert_balance(
        _FakeCourier(_Hung(has_recent=False)), "npub1self", "NA", "op",
        patron_npub="npub1p", amount_sats=1,
    )
    elapsed = time.monotonic() - started
    assert notified is False
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_a_slow_nip05_lookup_falls_back_to_the_short_npub(monkeypatch):
    monkeypatch.setattr(rt_mod, "_NIP05_LOOKUP_TIMEOUT_S", 0.05)

    def slow(npub):
        time.sleep(1)
        return "late@example.com"

    monkeypatch.setattr(rt_mod, "_known_nip05", slow)
    ex = _FakeExchange(has_recent=False)
    patron = "npub1patronxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
    notified = await rt_mod._dun_self_low_cert_balance(
        _FakeCourier(ex), "npub1self", "NorthAmerica", "optionality",
        patron_npub=patron, amount_sats=9, authority_npub="npub1auth",
    )
    assert notified is True
    message = ex.sent_as[0][1]
    assert "late@example.com" not in message
    assert patron[:16] in message
