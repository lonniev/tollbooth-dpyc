"""Allow Access gift wraps carry a relay-visible marker; ordinary DMs do not.

tollbooth-watchifier subscribes
``{kinds: [1059], "#p": [<patron>], "#t": ["dpyc-approval"]}`` so a
content-free alert fires only for an approval challenge. The marker is an
outer tag on the kind-1059 wrap, beside the recipient ``p`` tag. The rumor
stays encrypted, and a credential DM's wrap is left unmarked.
"""

from __future__ import annotations

import json

import pytest
from pynostr.key import PrivateKey

from tollbooth.credential_templates import CredentialTemplate, FieldSpec
from tollbooth.nip44 import decrypt as nip44_decrypt
from tollbooth.nostr_credentials import NostrCredentialExchange
from tollbooth.secure_courier import SecureCourierService
from tollbooth.tools.proof import send_approval_request

RELAY = "wss://relay.example"
APPROVAL_TAG = ["t", "dpyc-approval"]

PROOF = CredentialTemplate(
    service="npub_ownership",
    version=1,
    fields={
        "confirm": FieldSpec(
            required=True, sensitive=False,
            description="Any text — your signed DM is the proof",
        ),
    },
    description="Npub ownership",
    kind="approval",
)
CREDENTIALS = CredentialTemplate(
    service="svc",
    version=1,
    fields={"api_key": FieldSpec()},
)


def _service(template: CredentialTemplate) -> SecureCourierService:
    return SecureCourierService(
        operator_nsec=PrivateKey().nsec,
        relays=[RELAY],
        templates={template.service: template},
    )


def _silence_relays(monkeypatch: pytest.MonkeyPatch, published: list[dict]) -> None:
    def _publish(_self, message, _relay):
        published.append(json.loads(message)[1])
        return True, ""

    monkeypatch.setattr(NostrCredentialExchange, "_relay_serves_dm_reads", lambda *_a: (True, ""))
    monkeypatch.setattr(NostrCredentialExchange, "_publish_to_one_relay", _publish)
    monkeypatch.setattr(NostrCredentialExchange, "_start_subscription", lambda *_a, **_k: None)
    monkeypatch.setattr(NostrCredentialExchange, "_fetch_dms_from_relays", lambda *_a, **_k: None)


def _tag_names(event: dict) -> list[str]:
    return [tag[0] for tag in event["tags"]]


def _gift_wrap(published: list[dict]) -> dict:
    wraps = [event for event in published if event["kind"] == 1059]
    assert len(wraps) == 1
    return wraps[0]


def _rumor(wrap: dict, recipient: PrivateKey) -> dict:
    seal = json.loads(nip44_decrypt(wrap["content"], recipient.hex(), wrap["pubkey"]))
    return json.loads(nip44_decrypt(seal["content"], recipient.hex(), seal["pubkey"]))


def test_outer_tags_land_on_the_gift_wrap_beside_the_recipient():
    ex = NostrCredentialExchange(nsec=PrivateKey().nsec, relays=[RELAY], templates={})
    recipient = PrivateKey()
    message = ex._build_gift_wrap_with(
        ex._privkey_hex, ex._pubkey_hex, recipient.public_key.hex(), "hello",
        outer_tags=[APPROVAL_TAG],
    )
    wrap = json.loads(message)[1]

    assert wrap["kind"] == 1059
    assert _tag_names(wrap) == ["p", "expiration", "t"]
    assert wrap["tags"][0] == ["p", recipient.public_key.hex()]
    assert wrap["tags"][2] == APPROVAL_TAG


def test_a_gift_wrap_without_outer_tags_keeps_p_and_expiration_only():
    ex = NostrCredentialExchange(nsec=PrivateKey().nsec, relays=[RELAY], templates={})
    recipient = PrivateKey().public_key.hex()
    plain = json.loads(ex._build_gift_wrap(recipient, "hi"))[1]
    empty = json.loads(ex._build_gift_wrap(recipient, "hi", outer_tags=[]))[1]
    omitted = json.loads(
        ex._build_gift_wrap_with(ex._privkey_hex, ex._pubkey_hex, recipient, "hi")
    )[1]

    assert _tag_names(plain) == ["p", "expiration"]
    assert _tag_names(empty) == ["p", "expiration"]
    assert _tag_names(omitted) == ["p", "expiration"]
    assert APPROVAL_TAG not in plain["tags"]


@pytest.mark.asyncio
async def test_an_approval_challenge_gift_wrap_carries_the_marker_and_still_unwraps(monkeypatch):
    published: list[dict] = []
    _silence_relays(monkeypatch, published)
    service = _service(PROOF)
    patron = PrivateKey()

    result = await send_approval_request(
        service, patron.public_key.bech32(),
        service=PROOF.service, channel="holder", holder="h1",
        greeting="Prove you own this npub.", reason=None, verify_at=None,
        label="Proof request", receive_tool="receive_npub_proof",
    )

    assert result["success"] is True
    wrap = _gift_wrap(published)
    assert wrap["tags"][0] == ["p", patron.public_key.hex()]
    assert APPROVAL_TAG in wrap["tags"]
    kind4 = next(event for event in published if event["kind"] == 4)
    assert _tag_names(kind4) == ["p", "expiration"]

    rumor = _rumor(wrap, patron)
    assert "Prove you own this npub." in rumor["content"]
    assert APPROVAL_TAG not in rumor["tags"]
    plaintext = service.exchange._unwrap_gift_wrap(
        wrap, service.exchange._pubkey_hex, decrypt_privkey_hex=patron.hex(),
    )
    assert plaintext == rumor["content"]


@pytest.mark.asyncio
async def test_a_self_addressed_approval_challenge_is_marked_too(monkeypatch):
    """The operator proving their own npub is delivered from a throwaway key."""
    published: list[dict] = []
    _silence_relays(monkeypatch, published)
    service = _service(PROOF)
    operator = PrivateKey(bytes.fromhex(service.exchange._privkey_hex))

    result = await send_approval_request(
        service, service.npub,
        service=PROOF.service, channel="self", holder="h1",
        greeting="Prove you own this npub.", reason=None, verify_at=None,
        label="Proof request", receive_tool="receive_npub_proof",
    )

    assert result["success"] is True
    wrap = _gift_wrap(published)
    assert wrap["tags"][0] == ["p", operator.public_key.hex()]
    assert APPROVAL_TAG in wrap["tags"]
    assert wrap["pubkey"] != operator.public_key.hex()
    rumor = _rumor(wrap, operator)
    assert "Prove you own this npub." in rumor["content"]


@pytest.mark.asyncio
async def test_an_ordinary_courier_request_gift_wrap_is_not_marked(monkeypatch):
    published: list[dict] = []
    _silence_relays(monkeypatch, published)
    service = _service(CREDENTIALS)
    patron = PrivateKey()

    result = await service.open_channel(
        CREDENTIALS.service, greeting="Send your key.", recipient_npub=patron.public_key.bech32(),
    )

    assert result["success"] is True
    wrap = _gift_wrap(published)
    assert wrap["tags"][0] == ["p", patron.public_key.hex()]
    assert _tag_names(wrap) == ["p", "expiration"]
    rumor = _rumor(wrap, patron)
    assert "Send your key." in rumor["content"]
