"""open_channel links the patron to the Courier web client.

The link's fragment carries only hints for finding the request: the
rendezvous relay, nonce, operator and patron npubs, service and expiry. It
never carries a secret, a template field or a reply value.
"""

from __future__ import annotations

import time
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest
from pynostr.key import PrivateKey  # type: ignore[import-untyped]

from tollbooth.credential_templates import CredentialTemplate, FieldSpec
from tollbooth.nostr_credentials import (
    DEFAULT_COURIER_WEB_URL,
    DM_EXPIRES_IN,
    ENV_COURIER_WEB_URL,
    NostrCredentialExchange,
    courier_url,
)

RELAY = "wss://relay.example"
TEMPLATE = CredentialTemplate(
    service="schwab-operator",
    version=1,
    fields={
        "app_key": FieldSpec(required=True, sensitive=True, title="App key"),
        "secret": FieldSpec(required=True, sensitive=True, title="Secret"),
    },
    description="Schwab operator credentials",
)


def _fragment(url: str) -> dict[str, str]:
    """The link's fragment fields, each exactly once."""
    parsed = parse_qs(urlsplit(url).fragment, strict_parsing=True)
    assert all(len(v) == 1 for v in parsed.values()), parsed
    return {k: v[0] for k, v in parsed.items()}


def _link(**overrides: object) -> str:
    fields: dict[str, object] = {
        "relay": RELAY,
        "nonce": "bold-hawk-42",
        "operator_npub": "npub1operator",
        "recipient_npub": "npub1patron",
        "service": "schwab-operator",
        "expires_at": 1_800_000_000,
    }
    fields.update(overrides)
    return courier_url(**fields)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _no_deployment_override(monkeypatch):
    monkeypatch.delenv(ENV_COURIER_WEB_URL, raising=False)


@pytest.fixture(autouse=True)
def _fake_relays_serve_dm_reads(monkeypatch):
    """Fictional relay hosts: answer the DM-read probe yes."""
    monkeypatch.setattr(
        NostrCredentialExchange, "_relay_serves_dm_reads",
        lambda _self, _url: (True, ""),
    )


# ---------------------------------------------------------------------------
# The link
# ---------------------------------------------------------------------------


def test_link_is_the_default_page_with_every_hint_in_the_fragment():
    assert _link() == (
        "https://courier.tollbooth-dpyc.com/#v=1"
        "&relay=wss%3A%2F%2Frelay.example"
        "&nonce=bold-hawk-42&op=npub1operator&to=npub1patron"
        "&svc=schwab-operator&exp=1800000000"
    )


def test_link_has_no_query_so_a_server_never_sees_the_hints():
    parts = urlsplit(_link())
    assert (parts.scheme, parts.netloc, parts.path, parts.query) == (
        "https", "courier.tollbooth-dpyc.com", "/", "",
    )


def test_reserved_characters_round_trip_through_the_fragment():
    relay = "wss://relay.example:7447/inbox?mode=dm&x=a b#c"
    service = "svc#chan&more=1"
    fields = _fragment(_link(relay=relay, service=service))
    assert fields["relay"] == relay
    assert fields["svc"] == service
    assert "#" not in urlsplit(_link(relay=relay, service=service)).fragment


def test_deployment_points_the_link_elsewhere(monkeypatch):
    monkeypatch.setenv(ENV_COURIER_WEB_URL, " https://courier.example.org/app/#old ")
    url = _link()
    assert url.startswith("https://courier.example.org/app/#v=1&")
    assert _fragment(url)["nonce"] == "bold-hawk-42"


def test_an_empty_setting_falls_back_to_the_default(monkeypatch):
    monkeypatch.setenv(ENV_COURIER_WEB_URL, "")
    assert _link().startswith(DEFAULT_COURIER_WEB_URL + "/#v=1&")


# ---------------------------------------------------------------------------
# open_channel
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_open_channel_links_the_request_it_sent():
    op, patron = PrivateKey(), PrivateKey()
    npub = patron.public_key.bech32()
    ex = NostrCredentialExchange(
        nsec=op.nsec, relays=[RELAY], templates={"schwab-operator": TEMPLATE},
    )
    before = int(time.time())
    with patch.object(ex, "_start_subscription"), patch.object(ex, "send_dm"):
        result = await ex.open_channel(
            "schwab-operator", greeting="Paste your Schwab keys",
            recipient_npub=npub,
        )
    after = int(time.time())

    url = result["courier_url"]
    fields = _fragment(url)
    exp = int(fields.pop("exp"))
    assert fields == {
        "v": "1",
        "relay": RELAY,
        "nonce": result["nonce"],
        "op": op.public_key.bech32(),
        "to": npub,
        "svc": "schwab-operator",
    }
    # Answerable until the DM leaves the relays, well inside the nonce window.
    assert before + DM_EXPIRES_IN <= exp <= after + DM_EXPIRES_IN
    assert url.startswith(DEFAULT_COURIER_WEB_URL + "/#")
    assert url in result["message"]
    # Hints only: no template field or greeting text rides in the link.
    for absent in ("app_key", "secret", "Paste", "Schwab"):
        assert absent not in url


@pytest.mark.asyncio
async def test_a_channel_without_a_recipient_has_no_link():
    op = PrivateKey()
    ex = NostrCredentialExchange(
        nsec=op.nsec, relays=[RELAY], templates={"schwab-operator": TEMPLATE},
    )
    with patch.object(ex, "_start_subscription"), patch.object(ex, "send_dm"):
        result = await ex.open_channel("schwab-operator", greeting="Hi")

    assert result["welcome_dm_sent"] is False
    assert "courier_url" not in result
    assert "courier.tollbooth-dpyc.com" not in result["message"]
