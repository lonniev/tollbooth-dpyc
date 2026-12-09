"""A courier request DM stays on the relays as long as its nonce can be claimed.

``DM_EXPIRES_IN`` was ten minutes while the nonce (``_DEFAULT_FRESHNESS``) was an
hour, so the request left the relays, and the courier link said "expired",
while the nonce was still good. Every other DM keeps its ten minutes.
"""

from __future__ import annotations

import json
import time

import pytest
from pynostr.key import PrivateKey

from tollbooth.credential_templates import CredentialTemplate, FieldSpec
from tollbooth.nostr_credentials import (
    _DEFAULT_FRESHNESS,
    DM_EXPIRES_IN,
    OTHER_DM_EXPIRES_IN,
    NostrCredentialExchange,
)

RELAY = "wss://relay.example"
TEMPLATES = {"svc": CredentialTemplate(service="svc", version=1, fields={"api_key": FieldSpec()})}


def _expiry(message: str) -> int:
    _, event = json.loads(message)
    return int(next(t[1] for t in event["tags"] if t[0] == "expiration"))


def _exchange() -> NostrCredentialExchange:
    return NostrCredentialExchange(nsec=PrivateKey().nsec, relays=[RELAY], templates=TEMPLATES)


def test_the_courier_dm_lives_as_long_as_the_nonce():
    assert DM_EXPIRES_IN == _DEFAULT_FRESHNESS == 3600


def test_every_other_dm_keeps_ten_minutes():
    assert OTHER_DM_EXPIRES_IN == 600
    ex = _exchange()
    to = PrivateKey().public_key.hex()
    now = int(time.time())
    assert abs(_expiry(ex._build_nip04_dm(to, "hi")) - (now + 600)) <= 2
    assert abs(_expiry(ex._build_gift_wrap_with(ex._privkey_hex, ex._pubkey_hex, to, "hi")) - (now + 600)) <= 2


@pytest.mark.asyncio
async def test_the_courier_request_dm_and_its_link_last_an_hour(monkeypatch):
    ex = _exchange()
    patron = PrivateKey().public_key.bech32()
    published: list[tuple[str, int]] = []

    def _publish(_self, message, _relay):
        event = json.loads(message)[1]
        published.append((event["kind"], _expiry(message)))
        return True, ""

    monkeypatch.setattr(NostrCredentialExchange, "_relay_serves_dm_reads", lambda *_a: (True, ""))
    monkeypatch.setattr(NostrCredentialExchange, "_publish_to_one_relay", _publish)
    before = int(time.time())
    result = await ex.open_channel("svc", greeting="hi", recipient_npub=patron)
    after = int(time.time())

    assert {kind for kind, _ in published} == {4, 1059}, "both legs of the request went out"
    for _kind, expiry in published:
        assert before + 3600 <= expiry <= after + 3600

    from urllib.parse import parse_qs, urlsplit
    exp = int(parse_qs(urlsplit(result["courier_url"]).fragment)["exp"][0])
    assert before + 3600 <= exp <= after + 3600


@pytest.mark.asyncio
async def test_a_self_dm_request_lasts_an_hour_too(monkeypatch):
    """The operator onboarding itself is delivered from a throwaway key."""
    ex = _exchange()
    published: list[int] = []

    def _publish(_self, message, _relay):
        published.append(_expiry(message))
        return True, ""

    monkeypatch.setattr(NostrCredentialExchange, "_relay_serves_dm_reads", lambda *_a: (True, ""))
    monkeypatch.setattr(NostrCredentialExchange, "_publish_to_one_relay", _publish)
    before = int(time.time())
    await ex.open_channel("svc", greeting="hi", recipient_npub=ex._npub)
    assert published
    assert all(before + 3600 <= e <= int(time.time()) + 3600 for e in published)
