"""Tests for the Nostr credential exchange (Secure Courier Service)."""

import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pynostr.key import PrivateKey

from tollbooth.constants import ErrorCode
from tollbooth.credential_templates import CredentialTemplate, FieldSpec
from tollbooth.nip04 import _get_shared_secret
from tollbooth.nip44 import encrypt as nip44_encrypt
from tollbooth.nostr_credentials import (
    _KIND_ENCRYPTED_DM,
    _KIND_GIFT_WRAP,
    _KIND_METADATA,
    _KIND_PRIVATE_DM,
    _KIND_SEAL,
    _PEER_WRAP_BACKDATE_SECONDS,
    DM_EXPIRES_IN,
    CourierChannelBusy,
    CourierError,
    CourierNotReady,
    CourierValidationError,
    NostrCredentialExchange,
    NostrProfile,
    _nip44_decrypt,
    _parse_delimited_credentials,
)

# ── Fixtures ──────────────────────────────────────────────────────────

def _test_template() -> dict[str, CredentialTemplate]:
    """Single-service test template."""
    return {
        "x": CredentialTemplate(
            service="x",
            version=1,
            fields={
                "api_key": FieldSpec(required=True, sensitive=True),
                "api_secret": FieldSpec(required=True, sensitive=True),
            },
            description="Test X API credentials",
        ),
    }


@pytest.fixture(autouse=True)
def _fake_relays_serve_dm_reads(monkeypatch):
    """These tests point at fictional relay hosts.

    ``open_channel`` will not pin a rendezvous it cannot read the reply back
    out of, which means a live DM-subscription probe per candidate relay.
    Nothing here is about that gate — it has its own suite in
    ``test_rendezvous_must_serve_dms.py`` — so answer it yes and let each test
    stay about its own subject.
    """
    monkeypatch.setattr(
        NostrCredentialExchange, "_relay_serves_dm_reads",
        lambda _self, _url: (True, ""),
    )


def _make_exchange(
    nsec: str | None = None,
    relays: list[str] | None = None,
    templates: dict[str, CredentialTemplate] | None = None,
    **kwargs,
) -> NostrCredentialExchange:
    """Create an exchange with test defaults."""
    if nsec is None:
        nsec = PrivateKey().nsec
    if relays is None:
        relays = ["wss://relay.test.com"]
    return NostrCredentialExchange(
        nsec=nsec,
        relays=relays,
        templates=templates or _test_template(),
        **kwargs,
    )


def _to_delimited(payload: dict) -> str:
    """Serialize a dict as @@@ delimited text for testing."""
    return "\n".join(f"{k} = @@@{v}@@@" for k, v in payload.items())


# Default open-channel parameters shared across receive() tests. The
# deterministic retrieve contract requires (sender_npub, service, nonce) and a
# pinned rendezvous relay, so tests seed a channel with these before receiving.
_TEST_NONCE = "bold-hawk-42"
_TEST_RELAY = "wss://relay.test.com"


def _seed_channel(
    ex: NostrCredentialExchange,
    sender_bech32: str,
    *,
    service: str = "x",
    nonce: str = _TEST_NONCE,
    relay: str = _TEST_RELAY,
    expiry_offset: float = 600,
) -> None:
    """Seed an open Secure Courier channel so receive() can resolve the pin."""
    ex._pending_nonces[(sender_bech32, service)] = (nonce, time.time() + expiry_offset)
    ex._pinned_relays[(sender_bech32, service)] = relay


def _event_p_tag(event: dict) -> str:
    """The recipient hex a DM names in its first ``p`` tag."""
    return next((t[1] for t in event.get("tags", []) if len(t) > 1 and t[0] == "p"), "")


def _relay_serving_p_tagged_events(events: list[dict]) -> MagicMock:
    """A relay that returns *events* only when the REQ ``#p`` names their recipient.

    Production self-DM replies are addressed to the channel's one-time
    delivery key. A drain that queries only the operator pubkey sees none
    of those events, which is the empty-mailbox symptom this mock reproduces.
    """
    queued: list[dict] = []

    def send(msg: str) -> None:
        parsed = json.loads(msg)
        if not parsed or parsed[0] != "REQ":
            return
        listen: set[str] = set()
        for filt in parsed[2:]:
            listen.update(filt.get("#p") or [])
        queued[:] = [event for event in events if _event_p_tag(event) in listen]

    def recv() -> str:
        if queued:
            return json.dumps(["EVENT", "courier", queued.pop(0)])
        return json.dumps(["EOSE", "courier"])

    mock_ws = MagicMock()
    mock_ws.send = MagicMock(side_effect=send)
    mock_ws.recv = MagicMock(side_effect=recv)
    return mock_ws


def _make_nip04_event(
    sender_privkey: PrivateKey,
    recipient_pubkey_hex: str,
    payload: dict | str,
    created_at: int | None = None,
    nonce: str | None = _TEST_NONCE,
) -> dict:
    """Build a kind 4 NIP-04 event dict for testing.

    When *payload* is a dict and *nonce* is set, the nonce is folded into the
    payload (unless already present) so the DM carries the channel's session
    phrase. Pass ``nonce=None`` to omit it (e.g. missing-nonce tests).
    """
    if isinstance(payload, dict) and nonce is not None and "nonce" not in payload:
        payload = {**payload, "nonce": nonce}

    import base64
    import os

    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    from cryptography.hazmat.primitives.padding import PKCS7

    raw = payload if isinstance(payload, str) else _to_delimited(payload)
    plaintext = raw.encode("utf-8")

    shared_secret = _get_shared_secret(sender_privkey.hex(), recipient_pubkey_hex)
    iv = os.urandom(16)

    padder = PKCS7(128).padder()
    padded = padder.update(plaintext) + padder.finalize()
    cipher = Cipher(algorithms.AES(shared_secret), modes.CBC(iv))
    encryptor = cipher.encryptor()
    ciphertext = encryptor.update(padded) + encryptor.finalize()

    ct_b64 = base64.b64encode(ciphertext).decode()
    iv_b64 = base64.b64encode(iv).decode()

    # A real signature: the courier verifies the sender's signed layer and a
    # proof grant later attests it, so the fixture must sign like a client.
    return _signed_event(
        sender_privkey,
        kind=_KIND_ENCRYPTED_DM,
        content=f"{ct_b64}?iv={iv_b64}",
        tags=[["p", recipient_pubkey_hex]],
        created_at=created_at or int(time.time()),
    )


def _signed_event(privkey: PrivateKey, *, kind: int, content: str, tags: list, created_at: int) -> dict:
    """A genuinely signed Nostr event dict, as a client would publish it."""
    from pynostr.event import Event

    event = Event(kind=kind, content=content, tags=tags, pubkey=privkey.public_key.hex(), created_at=created_at)
    event.sign(privkey.hex())
    return event.to_dict()


def _make_gift_wrap_event(
    sender_privkey: PrivateKey,
    recipient_privkey_hex: str,
    recipient_pubkey_hex: str,
    payload: dict,
    created_at: int | None = None,
    nonce: str | None = _TEST_NONCE,
) -> dict:
    """Build a kind 1059 NIP-17 gift wrap event dict for testing.

    Three layers:
    1. DM (kind 14): plaintext JSON payload
    2. Seal (kind 13): DM encrypted with NIP-44 (sender → recipient)
    3. Gift wrap (kind 1059): Seal encrypted with NIP-44 (random → recipient)

    When *nonce* is set it is folded into the payload (unless already present).
    """
    if isinstance(payload, dict) and nonce is not None and "nonce" not in payload:
        payload = {**payload, "nonce": nonce}
    now = created_at or int(time.time())

    # Layer 3: The actual DM content
    dm_event = {
        "kind": _KIND_PRIVATE_DM,
        "content": _to_delimited(payload),
        "pubkey": sender_privkey.public_key.hex(),
        "created_at": now,
        "tags": [["p", recipient_pubkey_hex]],
    }

    # Layer 2: Seal — DM encrypted to recipient with sender's key
    seal_content = nip44_encrypt(
        json.dumps(dm_event),
        sender_privkey.hex(),
        recipient_pubkey_hex,
    )
    # The seal is the layer the SENDER signs — the courier verifies it.
    seal_event = _signed_event(
        sender_privkey, kind=_KIND_SEAL, content=seal_content, tags=[], created_at=now,
    )

    # Layer 1: Gift wrap — Seal encrypted to recipient with random key
    random_key = PrivateKey()
    wrap_content = nip44_encrypt(
        json.dumps(seal_event),
        random_key.hex(),
        recipient_pubkey_hex,
    )

    return _signed_event(
        random_key, kind=_KIND_GIFT_WRAP, content=wrap_content,
        tags=[["p", recipient_pubkey_hex]], created_at=now,
    )


# ── Initialization Tests ─────────────────────────────────────────────

class TestExchangeInit:
    """Tests for NostrCredentialExchange initialization."""

    def test_valid_init(self):
        """Exchange initializes with valid nsec."""
        ex = _make_exchange()
        assert ex.enabled
        assert ex.npub.startswith("npub1")
        assert len(ex.relays) == 1

    def test_invalid_nsec_disables(self):
        """Invalid nsec disables the exchange."""
        ex = _make_exchange(nsec="nsec1invalid")
        assert not ex.enabled

    def test_no_relays_disables(self):
        """Empty relay list disables the exchange."""
        ex = _make_exchange(relays=[])
        assert not ex.enabled

    @patch("tollbooth.nostr_credentials._HAS_PYNOSTR", False)
    def test_missing_pynostr_disables(self):
        """Missing pynostr disables the exchange."""
        ex = NostrCredentialExchange(
            nsec="ignored",
            relays=["wss://relay.test.com"],
            templates=_test_template(),
        )
        assert not ex.enabled

    @patch("tollbooth.nostr_credentials._HAS_WEBSOCKET", False)
    def test_missing_websocket_disables(self):
        """Missing websocket-client disables the exchange."""
        ex = _make_exchange()
        assert not ex.enabled


# ── open_channel Tests ────────────────────────────────────────────────

class TestOpenChannel:
    """Tests for open_channel()."""

    @pytest.mark.asyncio
    async def test_returns_npub_and_instructions(self):
        """open_channel returns npub, relays, and template instructions."""
        ex = _make_exchange()
        # Mock the subscription to avoid real WebSocket
        with patch.object(ex, "_start_subscription"):
            result = await ex.open_channel("x", greeting="Test greeting")

        assert result["success"] is True
        assert result["npub"] == ex.npub
        assert result["relays"] == ex.relays
        assert result["service"] == "x"
        assert "api_key" in result["instructions"]
        assert "api_secret" in result["instructions"]

    @pytest.mark.asyncio
    async def test_unknown_service_raises(self):
        """open_channel with unknown service raises CourierValidationError."""
        ex = _make_exchange()
        with pytest.raises(CourierValidationError, match="Unknown service"):
            await ex.open_channel("nonexistent", greeting="Test greeting")

    @pytest.mark.asyncio
    async def test_disabled_exchange_raises(self):
        """open_channel on disabled exchange raises CourierNotReady."""
        ex = _make_exchange(nsec="nsec1invalid")
        with pytest.raises(CourierNotReady):
            await ex.open_channel("x", greeting="Test greeting")


# ── receive Tests — NIP-04 ───────────────────────────────────────────

class TestReceiveNip04:
    """Tests for receive() with NIP-04 kind 4 DMs."""

    @pytest.mark.asyncio
    async def test_receive_nip04_dm(self):
        """Receive and decrypt a NIP-04 DM."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        payload = {"api_key": "sk-test-123", "api_secret": "secret-456"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        # Inject into buffer
        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        # Mock relay fetch (already in buffer) and deletion
        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is True
        assert result["service"] == "x"
        assert result["fields_received"] == 2
        assert result["encryption"] == "nip04"
        assert result["credentials"]["api_key"] == "sk-test-123"

    @pytest.mark.asyncio
    async def test_nip04_rejected_when_nip44_only(self):
        """NIP-04 DM popped and rejected when nip44_only=True."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec, nip44_only=True)

        payload = {"api_key": "key", "api_secret": "secret"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        # NIP-04 popped + NACK'd, no match → structured not-found
        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_NOT_FOUND
        assert result["popped"] == 1
        # Event should be purged from the queue
        assert len(ex._received_events) == 0


# ── receive Tests — NIP-17 Gift Wrap ─────────────────────────────────

class TestReceiveNip17:
    """Tests for receive() with NIP-17 gift-wrapped DMs."""

    @pytest.mark.asyncio
    async def test_receive_gift_wrap_dm(self):
        """Receive and unwrap a NIP-17 gift-wrapped DM."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        payload = {"api_key": "sk-wrapped-123", "api_secret": "wrapped-secret"}
        event = _make_gift_wrap_event(
            sender, operator.hex(), operator.public_key.hex(), payload,
        )

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is True
        assert result["service"] == "x"
        assert result["encryption"] == "nip44"
        assert result["credentials"]["api_key"] == "sk-wrapped-123"

    @pytest.mark.asyncio
    async def test_gift_wrap_wrong_sender_skipped(self):
        """F21: another npub's fresh gift wrap is left for that npub's drain."""
        operator = PrivateKey()
        sender = PrivateKey()
        impersonator = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        payload = {"api_key": "key", "api_secret": "secret"}
        # Wrap is created by impersonator but we claim it's from sender
        event = _make_gift_wrap_event(
            impersonator, operator.hex(), operator.public_key.hex(), payload,
        )

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        # The seal names the impersonator, who may have a channel of their
        # own open: their wrap is theirs to drain, never popped or NACK'd here.
        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "_pop_event") as mock_pop:
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_NOT_FOUND
        mock_pop.assert_not_called()


# ── receive Tests — Validation ────────────────────────────────────────

class TestReceiveValidation:
    """Tests for payload validation during receive."""

    @pytest.mark.asyncio
    async def test_invalid_json_rejected(self):
        """Non-JSON DM content is rejected."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        # Manually build a NIP-04 event with non-JSON content
        import base64
        import os

        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
        from cryptography.hazmat.primitives.padding import PKCS7

        plaintext = b"this is not json"
        shared_secret = _get_shared_secret(
            sender.hex(), operator.public_key.hex(),
        )
        iv = os.urandom(16)
        padder = PKCS7(128).padder()
        padded = padder.update(plaintext) + padder.finalize()
        cipher = Cipher(algorithms.AES(shared_secret), modes.CBC(iv))
        ct = cipher.encryptor().update(padded) + cipher.encryptor().finalize()
        content = f"{base64.b64encode(ct).decode()}?iv={base64.b64encode(iv).decode()}"

        event = {
            "id": "bad_json",
            "kind": _KIND_ENCRYPTED_DM,
            "pubkey": sender.public_key.hex(),
            "content": content,
            "tags": [["p", operator.public_key.hex()]],
            "created_at": int(time.time()),
            "sig": "fake",
        }

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )
        # Non-@@@ content can't carry the nonce → popped, NACK'd, not found
        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_NOT_FOUND

    @pytest.mark.asyncio
    async def test_unknown_fields_silently_dropped(self):
        """Payload with unknown fields has them stripped silently."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        payload = {
            "api_key": "key",
            "api_secret": "secret",
            "rogue_field": "evil",
        }
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )
        assert result["success"] is True
        creds = result["credentials"]
        assert "rogue_field" not in creds
        assert creds["api_key"] == "key"
        assert creds["api_secret"] == "secret"

    @pytest.mark.asyncio
    async def test_partial_payload_accepted_merge_on_receive(self):
        """Merge-on-receive: a payload missing some required fields is ACCEPTED
        (not rejected); the response reports what's still needed. Completeness
        is the readiness gate's job, not a per-delivery rejection."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        payload = {"api_key": "key"}  # missing api_secret
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is True
        assert result["fields_received"] == 1
        assert "api_secret" in result["still_missing_required"]

    @pytest.mark.asyncio
    async def test_partial_delivery_merges_into_existing_vault(self):
        """A single-field delivery merges into existing vault creds without
        clobbering the fields it didn't carry."""
        operator = PrivateKey()
        sender = PrivateKey()
        vault = MockCredentialVault()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)
        npub = sender.public_key.bech32()

        # Pre-seed a complete prior credential set.
        await ex._vault_store("x", npub, {"api_key": "old", "api_secret": "kept"})

        # Deliver ONLY api_key now.
        event = _make_nip04_event(sender, operator.public_key.hex(), {"api_key": "new"})
        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, npub)

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(npub, service="x", nonce=_TEST_NONCE)

        assert result["success"] is True
        assert result["still_missing_required"] == []  # api_secret was preserved
        from tollbooth.credential_meta import get_delivered_at, strip_meta

        merged = await ex._vault_fetch("x", npub)
        assert strip_meta(merged) == {"api_key": "new", "api_secret": "kept"}
        # Partial re-delivery stamps the new field; the kept field retains its stamp.
        assert get_delivered_at(merged, "api_key") is not None
        assert get_delivered_at(merged, "api_secret") is not None


# ── Freshness and Replay Tests ────────────────────────────────────────

class TestFreshnessAndReplay:
    """Tests for freshness window and double-pickup prevention."""

    @pytest.mark.asyncio
    async def test_old_event_still_processed(self):
        """Events are processed regardless of age — no time-based filtering."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec, freshness_window=60)

        payload = {"api_key": "key", "api_secret": "secret"}
        event = _make_nip04_event(
            sender, operator.public_key.hex(), payload,
            created_at=int(time.time()) - 120,  # 2 minutes ago
        )

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )
            assert result["success"] is True

    @pytest.mark.asyncio
    async def test_double_pickup_prevented(self):
        """Same event cannot be received twice."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        payload = {"api_key": "key", "api_secret": "secret"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            # First receive succeeds and consumes the channel + event
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )
            assert result["success"]

            # Re-seed the channel; the event itself is consumed, so the
            # second drain finds nothing → not-found (double-pickup prevented)
            _seed_channel(ex, sender.public_key.bech32())
            result2 = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )
            assert result2["success"] is False
            assert result2["error_code"] == ErrorCode.COURIER_NOT_FOUND

    @pytest.mark.asyncio
    async def test_no_dm_found_returns_not_found(self):
        """No matching DM returns a structured not-found result."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )
        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_NOT_FOUND


# ── Relay Subscription Tests ─────────────────────────────────────────

class TestRelaySubscription:
    """Tests for relay WebSocket subscription."""

    def test_subscribe_parses_events(self):
        """Subscription collects EVENT messages from relay."""
        operator = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        fake_event = {
            "id": "test123",
            "kind": 4,
            "pubkey": "abc",
            "content": "encrypted",
            "created_at": int(time.time()),
            "tags": [],
        }

        mock_ws = MagicMock()
        mock_ws.recv = MagicMock(side_effect=[
            json.dumps(["EVENT", "sub1", fake_event]),
            json.dumps(["EOSE", "sub1"]),
        ])

        with patch("tollbooth.nostr_credentials.create_connection", return_value=mock_ws):
            ex._subscribe_to_relays()

        with ex._lock:
            assert len(ex._received_events) == 1
            assert ex._received_events[0]["id"] == "test123"

    def test_relay_failure_non_fatal(self):
        """Relay connection failure doesn't crash."""
        operator = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        with patch(
            "tollbooth.nostr_credentials.create_connection",
            side_effect=ConnectionError("relay down"),
        ):
            # Should not raise
            ex._subscribe_to_relays()

        with ex._lock:
            assert len(ex._received_events) == 0


# ── NIP-09 Deletion Tests ────────────────────────────────────────────

class TestDeletion:
    """Tests for NIP-09 deletion requests."""

    def test_deletion_event_published(self):
        """Deletion request is published to relays."""
        operator = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        mock_ws = MagicMock()
        mock_ws.recv = MagicMock(return_value='["OK","del1",true,""]')

        with patch(
            "tollbooth.nostr_credentials.create_connection",
            return_value=mock_ws,
        ):
            ex._publish_to_relays("test_message")

        mock_ws.send.assert_called_once_with("test_message")

    def test_deletion_failure_non_fatal(self):
        """Deletion relay failure doesn't raise."""
        operator = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        with patch(
            "tollbooth.nostr_credentials.create_connection",
            side_effect=ConnectionError("relay down"),
        ):
            # Should not raise
            ex._publish_to_relays("test_message")


# ── Template Matching Tests ───────────────────────────────────────────

class TestTemplateMatching:
    """Tests for template auto-matching logic."""

    @pytest.mark.asyncio
    async def test_match_by_service_field(self):
        """Payload with service field matches correct template."""
        operator = PrivateKey()
        sender = PrivateKey()

        templates = {
            "x": CredentialTemplate(
                service="x", version=1,
                fields={"api_key": FieldSpec(), "api_secret": FieldSpec()},
            ),
            "openai": CredentialTemplate(
                service="openai", version=1,
                fields={"openai_key": FieldSpec()},
            ),
        }
        ex = _make_exchange(nsec=operator.nsec, templates=templates)

        payload = {"service": "openai", "openai_key": "sk-test"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32(), service="openai")

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="openai", nonce=_TEST_NONCE,
            )
            assert result["service"] == "openai"

    @pytest.mark.asyncio
    async def test_single_template_auto_match(self):
        """Single template matches without service field."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        payload = {"api_key": "key", "api_secret": "secret"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )
            assert result["service"] == "x"


# ── Mock Credential Vault ────────────────────────────────────────────

class MockCredentialVault:
    """In-memory credential vault for testing."""

    def __init__(self):
        self._store: dict[str, str] = {}

    def _key(self, service: str, npub: str) -> str:
        return f"{service}:{npub}"

    async def store_credentials(
        self, service: str, npub: str, encrypted_blob: str,
    ) -> None:
        self._store[self._key(service, npub)] = encrypted_blob

    async def fetch_credentials(
        self, service: str, npub: str,
    ) -> str | None:
        return self._store.get(self._key(service, npub))

    async def delete_credentials(
        self, service: str, npub: str,
    ) -> bool:
        key = self._key(service, npub)
        if key in self._store:
            del self._store[key]
            return True
        return False


# ── Credential Vault Tests ───────────────────────────────────────────

class TestCredentialVault:
    """Tests for vault-first credential lookup and storage."""

    @pytest.mark.asyncio
    async def test_vault_store_after_first_receive(self):
        """Credentials are stored in vault after first relay pickup."""
        operator = PrivateKey()
        sender = PrivateKey()
        vault = MockCredentialVault()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)

        payload = {"api_key": "sk-first-123", "api_secret": "secret-456"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is True
        assert result["encryption"] == "nip04"
        assert result["credentials"]["api_key"] == "sk-first-123"
        # Vault should have the blob
        blob = await vault.fetch_credentials("x", sender.public_key.bech32())
        assert blob is not None

    @pytest.mark.asyncio
    async def test_vault_hit_skips_relay(self):
        """receive_from_vault returns the vaulted blob without relay I/O."""
        operator = PrivateKey()
        sender = PrivateKey()
        vault = MockCredentialVault()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)

        payload = {"api_key": "sk-cached", "api_secret": "cached-secret"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        # First receive — from relay (nonce-scoped drain)
        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result1 = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        assert result1["encryption"] == "nip04"

        # Returning session — vault-only read, no nonce, no relay I/O
        with patch.object(ex, "_fetch_dms_from_relays") as mock_fetch, \
             patch.object(ex, "_find_dm_candidates") as mock_find:
            result2 = await ex.receive_from_vault(
                sender.public_key.bech32(), service="x",
            )

        assert result2["success"] is True
        assert result2["encryption"] == "vault"
        assert result2["credentials"]["api_key"] == "sk-cached"
        assert result2["credentials"]["api_secret"] == "cached-secret"
        # Relay methods should NOT have been called
        mock_fetch.assert_not_called()
        mock_find.assert_not_called()

    @pytest.mark.asyncio
    async def test_vault_blob_is_encrypted(self):
        """Vault blob is not plaintext JSON — it's AES-256-GCM encrypted."""
        operator = PrivateKey()
        sender = PrivateKey()
        vault = MockCredentialVault()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)

        payload = {"api_key": "sk-secret", "api_secret": "top-secret"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        blob = await vault.fetch_credentials("x", sender.public_key.bech32())
        assert blob is not None
        # Blob is AES-256-GCM (VaultCipher), not legacy NIP-04 CBC ("?iv=").
        assert "?iv=" not in blob
        # Blob should NOT contain plaintext credentials
        assert "sk-secret" not in blob
        assert "top-secret" not in blob
        # ...but round-trips back through the operator's GCM cipher.
        assert "sk-secret" in ex._vault_decrypt(blob)

    def test_vault_decrypt_reads_legacy_nip04_and_new_gcm(self):
        """Migration: legacy NIP-04 CBC blobs still decrypt; new writes are GCM.

        Pre-0.62.1 credential blobs were unauthenticated NIP-04 AES-256-CBC.
        _vault_decrypt must still read them (so nothing bricks) while
        _vault_encrypt writes authenticated AES-256-GCM going forward.
        """
        from tollbooth.nip04 import encrypt as nip04_encrypt

        operator = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=MockCredentialVault())

        # Legacy blob written the old way still round-trips via the fallback.
        legacy = nip04_encrypt(
            '{"api_key": "legacy"}', ex._privkey_hex, ex._pubkey_hex,
        )
        assert "?iv=" in legacy  # NIP-04 CBC framing
        assert ex._vault_decrypt(legacy) == '{"api_key": "legacy"}'

        # New writes are GCM (no "?iv=") and round-trip through the same reader.
        gcm = ex._vault_encrypt('{"api_key": "new"}')
        assert "?iv=" not in gcm
        assert ex._vault_decrypt(gcm) == '{"api_key": "new"}'

    @pytest.mark.asyncio
    async def test_forget_clears_vault(self):
        """forget() deletes credentials from vault."""
        operator = PrivateKey()
        sender = PrivateKey()
        vault = MockCredentialVault()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)

        payload = {"api_key": "key", "api_secret": "secret"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        # Vault should have credentials
        assert await vault.fetch_credentials("x", sender.public_key.bech32()) is not None

        # Forget them
        result = await ex.forget(sender.public_key.bech32())
        assert result["success"] is True
        assert result["deleted"] is True

        # Vault should be empty
        assert await vault.fetch_credentials("x", sender.public_key.bech32()) is None

    @pytest.mark.asyncio
    async def test_forget_nonexistent_returns_false(self):
        """forget() returns deleted=False when no credentials exist."""
        operator = PrivateKey()
        sender = PrivateKey()
        vault = MockCredentialVault()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)

        result = await ex.forget(sender.public_key.bech32())
        assert result["success"] is True
        assert result["deleted"] is False

    @pytest.mark.asyncio
    async def test_forget_without_vault(self):
        """forget() without vault returns failure message."""
        ex = _make_exchange()
        sender = PrivateKey()

        result = await ex.forget(sender.public_key.bech32())
        assert result["success"] is False
        assert "No credential vault" in result["message"]

    @pytest.mark.asyncio
    async def test_no_vault_preserves_existing_behavior(self):
        """Without a vault, receive() works identically to v0.1.30."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)  # No vault

        payload = {"api_key": "key", "api_secret": "secret"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is True
        assert result["encryption"] == "nip04"
        # No vault mention in message
        assert "vault" not in result["message"].lower()

    @pytest.mark.asyncio
    async def test_vault_miss_falls_through_to_relay(self):
        """Empty vault falls through to relay DM flow."""
        operator = PrivateKey()
        sender = PrivateKey()
        vault = MockCredentialVault()  # Empty vault
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)

        payload = {"api_key": "fresh-key", "api_secret": "fresh-secret"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is True
        assert result["encryption"] == "nip04"  # Came from relay, not vault
        assert result["credentials"]["api_key"] == "fresh-key"

    @pytest.mark.asyncio
    async def test_forget_then_receive_uses_relay(self):
        """After forget(), receive() falls back to relay."""
        operator = PrivateKey()
        sender = PrivateKey()
        vault = MockCredentialVault()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)

        payload = {"api_key": "original", "api_secret": "secret"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        # First receive stores in vault
        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        # Forget
        await ex.forget(sender.public_key.bech32())

        # New DM with rotated credentials
        new_payload = {"api_key": "rotated", "api_secret": "new-secret"}
        new_event = _make_nip04_event(
            sender, operator.public_key.hex(), new_payload,
        )
        new_event["id"] = "event_rotated"

        with ex._lock:
            ex._received_events.append(new_event)
        # Re-open the channel for the rotated delivery
        _seed_channel(ex, sender.public_key.bech32())

        # Second receive should use relay (vault is empty)
        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        assert result["credentials"]["api_key"] == "rotated"
        assert result["encryption"] == "nip04"

    @pytest.mark.asyncio
    async def test_receive_restores_pending_state_from_vault(self):
        """Cold-start recovery: pending nonce + agent key restored from vault."""
        operator = PrivateKey()
        sender = PrivateKey()
        vault = MockCredentialVault()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)

        # 1) open_channel — stores pending state in-memory AND vault
        with patch.object(ex, "send_dm"), \
             patch.object(ex, "_send_dm_as"):
            channel = await ex.open_channel(
                "x",
                greeting="Hello",
                recipient_npub=sender.public_key.bech32(),
            )

        nonce = channel["nonce"]

        # Verify vault received the pending blob
        vault_blob = await vault.fetch_credentials(
            "__pending__x", sender.public_key.bech32(),
        )
        assert vault_blob is not None

        # 2) Simulate cold start — wipe in-memory state
        ex._pending_nonces.clear()
        ex._ephemeral_agents.clear()

        # 3) Inject a valid DM containing the nonce
        payload = {"api_key": "restored-key", "api_secret": "restored-secret"}
        delimited = _to_delimited({**payload, "nonce": nonce})
        event = _make_nip04_event(
            sender, operator.public_key.hex(), delimited,
        )

        with ex._lock:
            ex._received_events.append(event)

        # 4) receive — should restore from vault and succeed
        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=nonce,
            )

        assert result["success"] is True
        assert result["credentials"]["api_key"] == "restored-key"

        # 5) Vault pending entry should be cleaned up
        pending_after = await vault.fetch_credentials(
            "__pending__x", sender.public_key.bech32(),
        )
        assert pending_after is None

    @pytest.mark.asyncio
    async def test_receive_restores_ephemeral_agent_from_vault(self):
        """Cold-start recovery: ephemeral agent key restored for self-DM."""
        operator = PrivateKey()
        vault = MockCredentialVault()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)

        # 1) open_channel as self-DM (recipient == operator)
        with patch.object(ex, "send_dm"), \
             patch.object(ex, "_send_dm_as"):
            channel = await ex.open_channel(
                "x",
                greeting="Hello",
                recipient_npub=operator.public_key.bech32(),
            )

        nonce = channel["nonce"]
        agent_npub = channel.get("agent_npub")
        assert agent_npub is not None  # self-DM creates an agent

        # Verify vault has agent_nsec_hex in the pending blob
        vault_blob_raw = await vault.fetch_credentials(
            "__pending__x", operator.public_key.bech32(),
        )
        assert vault_blob_raw is not None

        # Grab the agent key before clearing (we need it for encryption)
        nonce_key = (operator.public_key.bech32(), "x")
        agent_key = ex._ephemeral_agents[nonce_key]
        agent_pubkey_hex = agent_key.public_key.hex()

        # 2) Simulate cold start
        ex._pending_nonces.clear()
        ex._ephemeral_agents.clear()

        # 3) Inject DM encrypted to the ephemeral agent (self-DM scenario)
        payload = {"api_key": "agent-key", "api_secret": "agent-secret"}
        delimited = _to_delimited({**payload, "nonce": nonce})
        event = _make_nip04_event(
            operator, agent_pubkey_hex, delimited,
        )

        with ex._lock:
            ex._received_events.append(event)

        # 4) receive — should restore agent from vault and decrypt
        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                operator.public_key.bech32(), service="x", nonce=nonce,
            )

        assert result["success"] is True
        assert result["credentials"]["api_key"] == "agent-key"

        # 5) Vault pending entry cleaned up
        pending_after = await vault.fetch_credentials(
            "__pending__x", operator.public_key.bech32(),
        )
        assert pending_after is None


# ── NostrProfile tests ────────────────────────────────────────────────


class TestNostrProfile:
    def test_to_metadata_full(self):
        profile = NostrProfile(
            name="excalibur-mcp",
            display_name="eXcalibur MCP",
            about="Sword-swift tweets",
            picture="https://example.com/avatar.png",
            nip05="excalibur@dpyc.community",
            website="https://github.com/lonniev/excalibur-mcp",
        )
        meta = profile.to_metadata()
        assert meta["name"] == "excalibur-mcp"
        assert meta["display_name"] == "eXcalibur MCP"
        assert meta["about"] == "Sword-swift tweets"
        assert meta["picture"] == "https://example.com/avatar.png"
        assert meta["nip05"] == "excalibur@dpyc.community"
        assert meta["website"] == "https://github.com/lonniev/excalibur-mcp"

    def test_to_metadata_minimal(self):
        profile = NostrProfile(name="test-mcp")
        meta = profile.to_metadata()
        assert meta == {"name": "test-mcp"}
        assert "display_name" not in meta
        assert "picture" not in meta

    def test_extra_fields(self):
        profile = NostrProfile(
            name="test",
            extra={"custom_field": "value"},
        )
        meta = profile.to_metadata()
        assert meta["custom_field"] == "value"


class TestPublishProfile:
    def test_publishes_kind_0_event(self):
        ex = _make_exchange()
        profile = NostrProfile(name="test-mcp", about="Test service")

        published = []
        _original_publish = ex._publish_to_relays

        def capture_publish(message: str) -> None:
            published.append(message)

        with patch.object(ex, "_publish_to_relays", side_effect=capture_publish):
            ex.publish_profile(profile)

            # Wait for daemon thread
            import time
            time.sleep(0.2)

        assert len(published) == 1
        msg = json.loads(published[0])
        assert msg[0] == "EVENT"
        event = msg[1]
        assert event["kind"] == _KIND_METADATA
        content = json.loads(event["content"])
        assert content["name"] == "test-mcp"
        assert content["about"] == "Test service"

    def test_publish_profile_disabled(self):
        """No error when exchange is disabled."""
        ex = _make_exchange(relays=[])
        ex._enabled = False
        ex.publish_profile(NostrProfile(name="test"))
        # Should not raise


class TestSendDm:
    def test_sends_dual_protocol_dm(self):
        """send_dm publishes both a kind 1059 gift wrap and a kind 4 NIP-04 DM."""
        ex = _make_exchange()
        patron = PrivateKey()

        published = []

        def capture_publish(message: str) -> list:
            published.append(message)
            return [("wss://relay.test.com", True, "")]

        with patch.object(ex, "_publish_to_relays", side_effect=capture_publish):
            ex.send_dm(patron.public_key.bech32(), "Hello patron!")

        assert len(published) == 2
        events = [json.loads(m)[1] for m in published]
        kinds = {e["kind"] for e in events}
        # Both protocols sent
        assert _KIND_GIFT_WRAP in kinds
        assert _KIND_ENCRYPTED_DM in kinds

        # Gift wrap has ephemeral pubkey
        wrap = next(e for e in events if e["kind"] == _KIND_GIFT_WRAP)
        assert wrap["pubkey"] != ex._pubkey_hex
        p_tags = [t for t in wrap["tags"] if t[0] == "p"]
        assert p_tags[0][1] == patron.public_key.hex()

        # NIP-04 DM has operator pubkey and NIP-04 format
        dm = next(e for e in events if e["kind"] == _KIND_ENCRYPTED_DM)
        assert dm["pubkey"] == ex._pubkey_hex
        assert "?iv=" in dm["content"]
        p_tags = [t for t in dm["tags"] if t[0] == "p"]
        assert p_tags[0][1] == patron.public_key.hex()

    def test_send_dm_unwrappable(self):
        """Patron can unwrap the gift wrap to recover the plaintext."""
        from tollbooth.nip44 import decrypt as nip44_decrypt

        ex = _make_exchange()
        patron = PrivateKey()

        published = []

        def capture_publish(message: str) -> list:
            published.append(message)
            return [("wss://relay.test.com", True, "")]

        with patch.object(ex, "_publish_to_relays", side_effect=capture_publish):
            ex.send_dm(patron.public_key.bech32(), "Test message")

        # Find the NIP-17 gift wrap (kind 1059) among published messages
        wrap_event = next(
            json.loads(m)[1] for m in published
            if json.loads(m)[1]["kind"] == _KIND_GIFT_WRAP
        )

        # Layer 1: Decrypt gift wrap → seal JSON
        seal_json = nip44_decrypt(
            wrap_event["content"], patron.hex(), wrap_event["pubkey"],
        )
        seal = json.loads(seal_json)
        assert seal["kind"] == _KIND_SEAL
        assert seal["pubkey"] == ex._pubkey_hex  # Seal is from the real sender

        # Layer 2: Decrypt seal → rumor JSON
        dm_json = nip44_decrypt(
            seal["content"], patron.hex(), seal["pubkey"],
        )
        dm = json.loads(dm_json)
        assert dm["kind"] == _KIND_PRIVATE_DM
        assert dm["content"] == "Test message"
        assert dm["pubkey"] == ex._pubkey_hex

    def test_send_dm_invalid_npub(self):
        ex = _make_exchange()
        with pytest.raises(CourierValidationError, match="Invalid recipient"):
            ex.send_dm("not-an-npub", "hello")

    def test_send_dm_all_relays_reject(self):
        """Raises CourierError when every relay rejects both protocols."""

        ex = _make_exchange()
        patron = PrivateKey()

        def reject_all(message: str) -> list:
            return [("wss://relay.test.com", False, "blocked: kind not allowed")]

        with patch.object(ex, "_publish_to_relays", side_effect=reject_all):  # noqa: SIM117
            with pytest.raises(CourierError, match="All relay sends failed"):
                ex.send_dm(patron.public_key.bech32(), "Rejected")


class TestGiftWrapRetry:
    """The gift wrap carries the form; a refused one is retried, then warned."""

    @staticmethod
    def _kind(message: str) -> int:
        return json.loads(message)[1]["kind"]

    def test_retries_a_refused_gift_wrap_with_a_fresh_one(self):
        ex = _make_exchange()
        patron = PrivateKey()
        sent: list[tuple[int, str]] = []

        def publish(message: str, relay: str) -> tuple[bool, str]:
            kind = self._kind(message)
            first_wrap = kind == 1059 and not any(k == 1059 for k, _ in sent)
            sent.append((kind, json.loads(message)[1]["id"]))
            return (False, "rate-limited") if first_wrap else (True, "")

        with patch.object(ex, "_publish_to_one_relay", side_effect=publish):
            delivered = ex.send_dm(
                patron.public_key.bech32(), "hi", target_relay="wss://relay.test",
            )

        assert delivered is True
        wraps = [i for k, i in sent if k == 1059]
        assert len(wraps) == 2 and wraps[0] != wraps[1]  # rebuilt, not resent
        assert [k for k, _ in sent].count(4) == 1

    def test_twice_refused_gift_wrap_warns_and_reports_text_only(self, caplog):
        ex = _make_exchange()
        patron = PrivateKey()
        kinds: list[int] = []

        def publish(message: str, relay: str) -> tuple[bool, str]:
            kinds.append(self._kind(message))
            return (kinds[-1] == 4), "" if kinds[-1] == 4 else "blocked"

        with caplog.at_level("WARNING", logger="tollbooth.nostr_credentials"), \
             patch.object(ex, "_publish_to_one_relay", side_effect=publish):
            delivered = ex._send_dm_as(
                PrivateKey(), patron.public_key.bech32(), "hi",
                target_relay="wss://relay.test",
            )

        assert delivered is False
        assert kinds == [1059, 1059, 4]
        assert "only the NIP-04 text copy can arrive" in caplog.text

    @pytest.mark.asyncio
    async def test_open_channel_reports_form_delivery(self):
        ex = _make_exchange()
        patron = PrivateKey()
        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "_relay_serves_dm_reads", return_value=(True, "")), \
             patch.object(ex, "send_dm", return_value=False):
            result = await ex.open_channel(
                "x", greeting="hi", recipient_npub=patron.public_key.bech32(),
            )
        assert result["form_delivered"] is False


class TestOpenChannelWithWelcomeDm:
    @pytest.mark.asyncio
    async def test_sends_welcome_dm_when_npub_provided(self):
        ex = _make_exchange()
        patron = PrivateKey()

        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "send_dm") as mock_send:
            result = await ex.open_channel(
                "x", greeting="Test greeting", recipient_npub=patron.public_key.bech32(),
            )

        assert result["success"] is True
        assert result["welcome_dm_sent"] is True
        mock_send.assert_called_once()
        call_args = mock_send.call_args
        assert call_args[0][0] == patron.public_key.bech32()
        assert "credentials" in call_args[0][1].lower()

    @pytest.mark.asyncio
    async def test_no_welcome_dm_without_npub(self):
        ex = _make_exchange()

        with patch.object(ex, "_start_subscription"):
            result = await ex.open_channel("x", greeting="Test greeting")

        assert result["success"] is True
        assert result["welcome_dm_sent"] is False
        assert self._npub_in_message(result, ex.npub)

    @pytest.mark.asyncio
    async def test_raises_unreachable_when_every_relay_rejects(self):
        """Rendezvous-pin protocol: no fallback to a relay-less manual flow.

        When every configured relay rejects the publish, the courier
        cannot commit a rendezvous and the responder has nowhere to
        reply. Surface CourierUnreachableError as a lifecycle state
        — the caller must investigate relay connectivity and re-issue.
        """
        from tollbooth.nostr_credentials import CourierUnreachableError

        ex = _make_exchange()
        patron = PrivateKey()

        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "send_dm", side_effect=Exception("relay down")), \
             pytest.raises(CourierUnreachableError, match="No configured relay"):
            await ex.open_channel(
                "x", greeting="Test greeting", recipient_npub=patron.public_key.bech32(),
            )

    @staticmethod
    def _npub_in_message(result: dict, npub: str) -> bool:
        return npub in result.get("message", "")


# ── Rendezvous Relay Pinning Tests ──────────────────────────────────────


class TestRendezvousRelayPinning:
    """Tests for the per-conversation transport relay pin.

    The courier commits the first relay that accepts the challenge as
    the rendezvous and embeds that URL in the DM body so the responder
    knows where to reply. This eliminates the symmetric-relay failure
    mode where sender and receiver disagreed on which relay to use.
    """

    @pytest.mark.asyncio
    async def test_open_channel_returns_rendezvous_relay(self):
        """The committed rendezvous relay is surfaced to the caller."""
        ex = _make_exchange()
        patron = PrivateKey()
        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "send_dm"):
            result = await ex.open_channel(
                "x", greeting="Hi", recipient_npub=patron.public_key.bech32(),
            )

        assert result["welcome_dm_sent"] is True
        assert result["rendezvous_relay"] == "wss://relay.test.com"
        # Single configured relay → that's what gets pinned.

    @pytest.mark.asyncio
    async def test_dm_body_embeds_rendezvous_relay(self):
        """The welcome DM body includes ``rendezvous_relay = @@@<url>@@@``."""
        ex = _make_exchange()
        patron = PrivateKey()
        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "send_dm") as mock_send:
            await ex.open_channel(
                "x", greeting="Hi", recipient_npub=patron.public_key.bech32(),
            )

        # send_dm(recipient_npub, welcome_text, target_relay=...)
        welcome_text = mock_send.call_args[0][1]
        assert "rendezvous_relay = @@@wss://relay.test.com@@@" in welcome_text
        # And the target_relay kwarg is the same URL.
        assert mock_send.call_args[1]["target_relay"] == "wss://relay.test.com"

    @pytest.mark.asyncio
    async def test_pin_falls_through_when_first_relay_rejects(self):
        """If the first relay errors, the courier rebuilds the DM with the
        next relay's URL and commits whichever one accepts.

        Self-healing under outages: a dead relay just rotates the pin.
        """
        # Multi-relay fixture so the loop actually has somewhere to go
        operator = PrivateKey()
        ex = NostrCredentialExchange(
            nsec=operator.nsec,
            relays=["wss://relay.down", "wss://relay.up"],
            templates=_test_template(),
        )
        patron = PrivateKey()

        # First call (wss://relay.down) raises; second (wss://relay.up) succeeds.
        call_state = {"n": 0}

        def fake_send(_npub, _text, *, target_relay, rumor_tags=None, expires_in=None, outer_tags=None):
            call_state["n"] += 1
            if target_relay == "wss://relay.down":
                raise Exception("ECONNREFUSED")  # noqa: TRY002
            # success on the second relay

        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "send_dm", side_effect=fake_send):
            result = await ex.open_channel(
                "x", greeting="Hi", recipient_npub=patron.public_key.bech32(),
            )

        assert result["rendezvous_relay"] == "wss://relay.up"
        assert call_state["n"] == 2  # tried both, committed the second
        # And in-memory pin matches.
        pin_key = (patron.public_key.bech32(), "x")
        assert ex._pinned_relays[pin_key] == "wss://relay.up"

    @pytest.mark.asyncio
    async def test_vault_blob_persists_rendezvous_relay(self):
        """Cold-start recovery needs the pin too — persist it in the blob."""
        operator = PrivateKey()
        vault = MockCredentialVault()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)
        patron = PrivateKey()

        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "send_dm"):
            await ex.open_channel(
                "x", greeting="Hi", recipient_npub=patron.public_key.bech32(),
            )

        # Use the exchange's own decrypt path so we see the original dict
        pending = await ex._vault_fetch(
            "__pending__x", patron.public_key.bech32(),
        )
        assert pending is not None
        assert pending["rendezvous_relay"] == "wss://relay.test.com"

    @pytest.mark.asyncio
    async def test_pinned_relay_cleared_on_receive_success(self):
        """One-time-use semantics: the pin is released alongside the nonce."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        # Simulate state from a prior open_channel
        sender_npub = sender.public_key.bech32()
        ex._pending_nonces[(sender_npub, "x")] = ("bold-hawk-42", time.time() + 600)
        ex._pinned_relays[(sender_npub, "x")] = "wss://relay.test.com"

        payload = {"api_key": "k", "api_secret": "s", "nonce": "bold-hawk-42"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)
        with ex._lock:
            ex._received_events.append(event)

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender_npub, service="x", nonce="bold-hawk-42",
            )

        assert result["success"] is True
        assert (sender_npub, "x") not in ex._pinned_relays


# ── Dpop_token Slug (Anti-Replay) Tests ──────────────────────────────────────


class TestDpop_tokenSlug:
    """Tests for the anti-replay nonce token in the Secure Courier flow."""

    @pytest.mark.asyncio
    async def test_open_channel_returns_nonce(self):
        """open_channel includes a nonce slug in the result."""
        ex = _make_exchange()

        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "send_dm"):
            result = await ex.open_channel(
                "x", greeting="Test greeting", recipient_npub="npub1test123",
            )

        assert "nonce" in result
        # Format: adjective-noun-number
        parts = result["nonce"].split("-")
        assert len(parts) == 3
        assert parts[2].isdigit()

    @pytest.mark.asyncio
    async def test_nonce_validated_on_receive(self):
        """Receive pops + NACKs a wrong-nonce DM without leaking the phrase."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        # Open a channel with the expected nonce
        sender_npub = sender.public_key.bech32()
        _seed_channel(ex, sender_npub)

        # Build a NIP-04 event with wrong nonce
        payload = {"api_key": "k", "api_secret": "s", "nonce": "wrong-slug-99"}
        event = _make_nip04_event(
            sender, operator.public_key.hex(), payload, nonce=None,
        )
        with ex._lock:
            ex._received_events.append(event)

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "_pop_event") as mock_pop:
            result = await ex.receive(
                sender_npub, service="x", nonce=_TEST_NONCE,
            )

        # Wrong nonce → not found, DM popped with a redacted NACK
        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_NOT_FOUND
        mock_pop.assert_called_once()
        reason = mock_pop.call_args[0][2]
        # The NACK must NOT reveal the expected phrase or echo the wrong one
        assert _TEST_NONCE not in reason
        assert "wrong-slug-99" not in reason
        assert "session phrase" in reason

    @pytest.mark.asyncio
    async def test_nonce_accepted_on_match(self):
        """Receive accepts payload with correct nonce."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        sender_npub = sender.public_key.bech32()
        _seed_channel(ex, sender_npub)

        payload = {"api_key": "k", "api_secret": "s", "nonce": _TEST_NONCE}
        event = _make_nip04_event(
            sender, operator.public_key.hex(), payload, nonce=None,
        )
        with ex._lock:
            ex._received_events.append(event)

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender_npub, service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is True
        # Dpop_token should be consumed
        assert (sender_npub, "x") not in ex._pending_nonces

    @pytest.mark.asyncio
    async def test_nonce_expired(self):
        """Receive returns token-expired when the channel window has elapsed."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        sender_npub = sender.public_key.bech32()
        # Expired 10 seconds ago
        _seed_channel(ex, sender_npub, expiry_offset=-10)

        payload = {"api_key": "k", "api_secret": "s", "nonce": _TEST_NONCE}
        event = _make_nip04_event(
            sender, operator.public_key.hex(), payload, nonce=None,
        )
        with ex._lock:
            ex._received_events.append(event)

        with patch.object(ex, "_fetch_dms_from_relays"):
            result = await ex.receive(
                sender_npub, service="x", nonce=_TEST_NONCE,
            )
        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_TOKEN_EXPIRED

    @pytest.mark.asyncio
    async def test_no_open_channel_returns_not_found(self):
        """Receive returns no-pending-record when no channel was opened."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        payload = {"api_key": "k", "api_secret": "s"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)
        with ex._lock:
            ex._received_events.append(event)

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_NO_PENDING_RECORD
        assert result["popped"] == 0

    @pytest.mark.asyncio
    async def test_nonce_picks_correct_dm_from_multiple(self):
        """When multiple DMs exist, receive picks the one with matching nonce."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        sender_npub = sender.public_key.bech32()
        _seed_channel(ex, sender_npub)

        # Stale DM with old/wrong nonce (injected first)
        stale_payload = {"api_key": "old_k", "api_secret": "old_s", "nonce": "true-quill-26"}
        stale_event = _make_nip04_event(
            sender, operator.public_key.hex(), stale_payload, nonce=None,
        )
        stale_event["id"] = "stale_event_001"

        # Valid DM with correct nonce (injected second)
        valid_payload = {"api_key": "correct_k", "api_secret": "correct_s", "nonce": _TEST_NONCE}
        valid_event = _make_nip04_event(
            sender, operator.public_key.hex(), valid_payload, nonce=None,
        )
        valid_event["id"] = "valid_event_002"

        with ex._lock:
            ex._received_events.append(stale_event)
            ex._received_events.append(valid_event)

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion") as _mock_delete:
            result = await ex.receive(
                sender_npub, service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is True
        assert result["credentials"]["api_key"] == "correct_k"
        # Dpop_token should be consumed
        assert (sender_npub, "x") not in ex._pending_nonces

    @pytest.mark.asyncio
    async def test_stale_dms_get_deletion_requests(self):
        """Wrong-nonce DMs scanned before the match get NIP-09 deletions."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        sender_npub = sender.public_key.bech32()
        _seed_channel(ex, sender_npub)

        # Two stale DMs (older timestamps so they sort before the match)
        now = int(time.time())
        stale1 = _make_nip04_event(
            sender, operator.public_key.hex(),
            {"api_key": "k", "api_secret": "s", "nonce": "old-slug-01"},
            created_at=now - 20, nonce=None,
        )
        stale1["id"] = "stale_001"
        stale2 = _make_nip04_event(
            sender, operator.public_key.hex(),
            {"api_key": "k", "api_secret": "s", "nonce": "old-slug-02"},
            created_at=now - 10, nonce=None,
        )
        stale2["id"] = "stale_002"

        # Valid DM (newest → scanned first, but we want the stale ones
        # scanned, so make it oldest)
        valid = _make_nip04_event(
            sender, operator.public_key.hex(),
            {"api_key": "k", "api_secret": "s", "nonce": _TEST_NONCE},
            created_at=now - 30, nonce=None,
        )
        valid["id"] = "valid_003"

        with ex._lock:
            ex._received_events.extend([stale1, stale2, valid])

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion") as mock_delete:
            result = await ex.receive(
                sender_npub, service="x", nonce=_TEST_NONCE,
            )

        # newest-first: stale_002, stale_001 (wrong → popped) then valid (match)
        assert result["success"] is True
        deleted_ids = [call.args[0] for call in mock_delete.call_args_list]
        assert "stale_001" in deleted_ids
        assert "stale_002" in deleted_ids
        assert "stale_001" in ex._consumed_ids
        assert "stale_002" in ex._consumed_ids

    @pytest.mark.asyncio
    async def test_no_nonce_match_returns_not_found(self):
        """When no DM matches, all are popped + NACK'd without leaking phrases."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        sender_npub = sender.public_key.bech32()
        _seed_channel(ex, sender_npub)

        # Two DMs, neither with the correct nonce
        dm1 = _make_nip04_event(
            sender, operator.public_key.hex(),
            {"api_key": "k", "api_secret": "s", "nonce": "true-quill-26"},
            nonce=None,
        )
        dm1["id"] = "dm_001"
        dm2 = _make_nip04_event(
            sender, operator.public_key.hex(),
            {"api_key": "k", "api_secret": "s", "nonce": "lazy-fox-99"},
            nonce=None,
        )
        dm2["id"] = "dm_002"

        with ex._lock:
            ex._received_events.extend([dm1, dm2])

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "_pop_event") as mock_pop:
            result = await ex.receive(
                sender_npub, service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_NOT_FOUND
        assert result["popped"] == 2
        # Both DMs were popped with redacted NACK reasons (no leaked phrases)
        assert mock_pop.call_count == 2
        reasons = [c[0][2] for c in mock_pop.call_args_list if len(c[0]) > 2]
        assert all(_TEST_NONCE not in r for r in reasons)
        assert all("true-quill-26" not in r and "lazy-fox-99" not in r for r in reasons)
        # The returned error must not reveal the expected phrase either
        assert _TEST_NONCE not in result["error"]


# ── Concurrent Multi-Service Exchange Tests ──────────────────────────────


class TestConcurrentExchanges:
    """Tests for multi-service nonce independence."""

    @staticmethod
    def _two_service_templates() -> dict[str, CredentialTemplate]:
        return {
            "x": CredentialTemplate(
                service="x",
                version=1,
                fields={
                    "api_key": FieldSpec(required=True, sensitive=True),
                    "api_secret": FieldSpec(required=True, sensitive=True),
                },
                description="X API credentials",
            ),
            "openai": CredentialTemplate(
                service="openai",
                version=1,
                fields={
                    "api_key": FieldSpec(required=True, sensitive=True),
                },
                description="OpenAI API credentials",
            ),
        }

    @pytest.mark.asyncio
    async def test_two_services_independent_nonces(self):
        """Two open_channel calls for different services store separate nonces."""
        ex = _make_exchange(templates=self._two_service_templates())
        npub = "npub1test123"

        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "send_dm"):
            r1 = await ex.open_channel(
                "x", greeting="X greeting", recipient_npub=npub,
            )
            r2 = await ex.open_channel(
                "openai", greeting="OpenAI greeting", recipient_npub=npub,
            )

        assert r1["nonce"] != r2["nonce"]
        assert (npub, "x") in ex._pending_nonces
        assert (npub, "openai") in ex._pending_nonces
        assert ex._pending_nonces[(npub, "x")][0] == r1["nonce"]
        assert ex._pending_nonces[(npub, "openai")][0] == r2["nonce"]

    @pytest.mark.asyncio
    async def test_receive_matches_correct_service_nonce(self):
        """Receive for service X uses X's nonce, leaving OpenAI's intact."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(
            nsec=operator.nsec, templates=self._two_service_templates(),
        )

        sender_npub = sender.public_key.bech32()
        _seed_channel(ex, sender_npub, service="x", nonce="x-hawk-42")
        _seed_channel(ex, sender_npub, service="openai", nonce="ai-fox-99")

        payload = {"api_key": "k", "api_secret": "s", "nonce": "x-hawk-42"}
        event = _make_nip04_event(
            sender, operator.public_key.hex(), payload, nonce=None,
        )
        with ex._lock:
            ex._received_events.append(event)

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(sender_npub, service="x", nonce="x-hawk-42")

        assert result["success"] is True
        # X nonce consumed
        assert (sender_npub, "x") not in ex._pending_nonces
        # OpenAI nonce still intact
        assert (sender_npub, "openai") in ex._pending_nonces

    @pytest.mark.asyncio
    async def test_receive_uses_service_hint_for_template_matching(self):
        """receive(service=...) selects the correct template even when payload has no service field.

        Both templates share an 'api_key' field. Without the service hint,
        field-subset matching would pick whichever template comes first.
        The resolved_service from the service arg must drive selection.
        """
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(
            nsec=operator.nsec, templates=self._two_service_templates(),
        )

        sender_npub = sender.public_key.bech32()
        # Only open the OpenAI channel — we're testing service="openai"
        _seed_channel(ex, sender_npub, service="openai", nonce="ai-fox-99")

        # Payload has only api_key — valid for openai, also subset of x
        # No "service" field in payload
        payload = {"api_key": "sk-test-key", "nonce": "ai-fox-99"}
        event = _make_nip04_event(
            sender, operator.public_key.hex(), payload, nonce=None,
        )
        with ex._lock:
            ex._received_events.append(event)

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender_npub, service="openai", nonce="ai-fox-99",
            )

        assert result["success"] is True
        # Template matched should be openai (validated field is api_key)
        assert result["service"] == "openai"

    @pytest.mark.asyncio
    async def test_second_open_channel_same_service_replaces_nonce(self):
        """Re-opening a channel for the same service overwrites the old nonce,
        once the old request can no longer be answered (F22). Until then an
        unbound channel refuses the second ask without disclosing the nonce."""
        ex = _make_exchange(templates=self._two_service_templates())
        npub = "npub1test123"

        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "send_dm"):
            r1 = await ex.open_channel(
                "x", greeting="First attempt", recipient_npub=npub,
            )
            with pytest.raises(CourierChannelBusy) as busy:
                await ex.open_channel("x", greeting="Too soon", recipient_npub=npub)
            assert DM_EXPIRES_IN - 5 < busy.value.retry_after <= DM_EXPIRES_IN
            assert r1["nonce"] not in str(busy.value)
            assert ex._pending_nonces[(npub, "x")][0] == r1["nonce"]

            nonce, expiry = ex._pending_nonces[(npub, "x")]
            ex._pending_nonces[(npub, "x")] = (nonce, expiry - DM_EXPIRES_IN)
            r2 = await ex.open_channel(
                "x", greeting="Second attempt", recipient_npub=npub,
            )

        # Only the second nonce should be stored
        assert ex._pending_nonces[(npub, "x")][0] == r2["nonce"]
        assert ex._pending_nonces[(npub, "x")][0] != r1["nonce"]

    @pytest.mark.asyncio
    async def test_a_channel_another_process_opened_is_also_spaced(self):
        """F22: the pending record in the vault counts, not only this process's."""
        relay = "wss://relay.test.com"

        async def open_request_seen(blob):
            ex = _make_exchange(templates=self._two_service_templates())
            ex._credential_vault = object()
            with patch.object(ex, "_vault_fetch", AsyncMock(return_value=blob)):
                return ex, await ex.open_request("npub1x", "x")

        opened_now = {
            "nonce": "n", "expiry": time.time() + 3600, "rendezvous_relay": relay,
        }
        ex, found = await open_request_seen(opened_now)
        assert found is not None and found.nonce == "n" and found.rendezvous_relay == relay
        # adopted, so this process now answers for the channel without the vault
        assert ex._pending_nonces[("npub1x", "x")][0] == "n"
        lapsed = {"nonce": "n", "expiry": time.time() - 1, "rendezvous_relay": relay}
        assert (await open_request_seen(lapsed))[1] is None
        assert (await open_request_seen(None))[1] is None


# ── Conversational DM Flow Tests ──────────────────────────────────────────


class TestConversationalDmFlow:
    """Tests for conversational welcome, success, and error DMs."""

    @pytest.mark.asyncio
    async def test_welcome_dm_is_conversational(self):
        """Welcome message contains the operator greeting and standard elements."""
        ex = _make_exchange()
        patron = PrivateKey()
        greeting = "Hi — I'm eXcalibur, a Tollbooth MCP service."

        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "send_dm") as mock_send:
            await ex.open_channel(
                "x", greeting=greeting, recipient_npub=patron.public_key.bech32(),
            )

        mock_send.assert_called_once()
        welcome_text = mock_send.call_args[0][1]
        assert greeting in welcome_text
        assert "--- Credential Payload ---" in welcome_text
        assert "--- Message Provenance ---" in welcome_text
        assert "DPYC Secure Courier v" in welcome_text
        assert "If you didn't request this" in welcome_text

    @pytest.mark.asyncio
    async def test_success_dm_sent_after_receive(self):
        """After a successful receive, a success DM is sent to the patron."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        payload = {"api_key": "sk-test-123", "api_secret": "secret-456"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "_request_deletion"), \
             patch.object(ex, "send_dm") as mock_send:
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is True
        mock_send.assert_called_once()
        success_text = mock_send.call_args[0][1]
        assert "securely stored" in success_text

    @pytest.mark.asyncio
    async def test_error_dm_sent_on_validation_failure(self):
        """When credential parsing fails, a rejection DM is sent via pop."""
        import base64
        import os

        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
        from cryptography.hazmat.primitives.padding import PKCS7

        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        plaintext = b"this is not json"
        shared_secret = _get_shared_secret(
            sender.hex(), operator.public_key.hex(),
        )
        iv = os.urandom(16)
        padder = PKCS7(128).padder()
        padded = padder.update(plaintext) + padder.finalize()
        cipher = Cipher(algorithms.AES(shared_secret), modes.CBC(iv))
        ct = cipher.encryptor().update(padded) + cipher.encryptor().finalize()
        content = (
            f"{base64.b64encode(ct).decode()}"
            f"?iv={base64.b64encode(iv).decode()}"
        )

        event = {
            "id": "bad_json_dm",
            "kind": _KIND_ENCRYPTED_DM,
            "pubkey": sender.public_key.hex(),
            "content": content,
            "tags": [["p", operator.public_key.hex()]],
            "created_at": int(time.time()),
            "sig": "fake",
        }

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        # Pop-and-NACK: _pop_event sends the redacted rejection via send_dm
        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm") as mock_send, \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_NOT_FOUND
        mock_send.assert_called_once()
        error_text = mock_send.call_args[0][1]
        assert "@@@" in error_text

    @pytest.mark.asyncio
    async def test_success_dm_failure_nonfatal(self):
        """If the success DM fails to send, receive still succeeds."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        payload = {"api_key": "sk-test-123", "api_secret": "secret-456"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "_request_deletion"), \
             patch.object(ex, "send_dm", side_effect=Exception("relay down")):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is True
        assert result["credentials"]["api_key"] == "sk-test-123"

    @pytest.mark.asyncio
    async def test_error_dm_failure_nonfatal(self):
        """If the NACK DM fails to send, receive still returns not-found."""
        import base64
        import os

        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
        from cryptography.hazmat.primitives.padding import PKCS7

        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        plaintext = b"not json at all"
        shared_secret = _get_shared_secret(
            sender.hex(), operator.public_key.hex(),
        )
        iv = os.urandom(16)
        padder = PKCS7(128).padder()
        padded = padder.update(plaintext) + padder.finalize()
        cipher = Cipher(algorithms.AES(shared_secret), modes.CBC(iv))
        ct = cipher.encryptor().update(padded) + cipher.encryptor().finalize()
        content = (
            f"{base64.b64encode(ct).decode()}"
            f"?iv={base64.b64encode(iv).decode()}"
        )

        event = {
            "id": "bad_json_dm_2",
            "kind": _KIND_ENCRYPTED_DM,
            "pubkey": sender.public_key.hex(),
            "content": content,
            "tags": [["p", operator.public_key.hex()]],
            "created_at": int(time.time()),
            "sig": "fake",
        }

        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        # _pop_event catches send_dm failure internally; receive still returns
        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "_request_deletion"), \
             patch.object(ex, "send_dm", side_effect=Exception("relay down")):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )
        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_NOT_FOUND


# ── NIP-17 Subscription Tests ────────────────────────────────────────


class TestNip17Subscription:
    """Tests for NIP-17 gift-wrap subscription and filter handling."""

    def test_subscription_includes_both_kinds(self):
        """REQ message sent to relay includes both kind 4 and kind 1059."""
        operator = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        sent_messages: list[str] = []
        mock_ws = MagicMock()
        mock_ws.recv = MagicMock(side_effect=[
            json.dumps(["EOSE", "sub1"]),
        ])
        mock_ws.send = MagicMock(side_effect=lambda msg: sent_messages.append(msg))

        with patch("tollbooth.nostr_credentials.create_connection", return_value=mock_ws):
            ex._subscribe_to_relays()

        # The first send call is the REQ message
        req_msg = json.loads(sent_messages[0])
        assert req_msg[0] == "REQ"
        # Collect all kinds from all filters (elements after sub_id)
        all_kinds: set[int] = set()
        for filt in req_msg[2:]:
            for k in filt.get("kinds", []):
                all_kinds.add(k)
        assert _KIND_ENCRYPTED_DM in all_kinds, "kind 4 (NIP-04) missing from REQ"
        assert _KIND_GIFT_WRAP in all_kinds, "kind 1059 (NIP-17) missing from REQ"

    def test_gift_wrap_with_operator_ptag_collected(self):
        """Gift wrap event with the operator’s p-tag is collected in the buffer."""
        operator = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        gift_wrap_event = {
            "id": "gw_ptag_test",
            "kind": _KIND_GIFT_WRAP,
            "pubkey": PrivateKey().public_key.hex(),
            "content": "encrypted-content-placeholder",
            "created_at": int(time.time()),
            "tags": [["p", operator.public_key.hex()]],  # operator p-tag
            "sig": "fake_sig",
        }

        mock_ws = MagicMock()
        mock_ws.recv = MagicMock(side_effect=[
            json.dumps(["EVENT", "sub1", gift_wrap_event]),
            json.dumps(["EOSE", "sub1"]),
        ])

        with patch("tollbooth.nostr_credentials.create_connection", return_value=mock_ws):
            ex._subscribe_to_relays()

        with ex._lock:
            assert len(ex._received_events) == 1
            assert ex._received_events[0]["id"] == "gw_ptag_test"

    def test_gift_wrap_events_in_buffer_included_as_candidates(self):
        """A gift wrap addressed to a key this process does not hold is left
        alone: it can be neither read nor called junk."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        gift_wrap_event = {
            "id": "gw_candidate_test",
            "kind": _KIND_GIFT_WRAP,
            "pubkey": PrivateKey().public_key.hex(),  # random wrap pubkey
            "content": "encrypted-gift-wrap",
            "created_at": int(time.time()),
            "tags": [["p", PrivateKey().public_key.hex()]],  # random p-tag
            "sig": "fake_sig",
        }

        with ex._lock:
            ex._received_events.append(gift_wrap_event)

        assert ex._find_dm_candidates(sender.public_key.hex()) == []
        assert [e["id"] for e in ex._received_events] == ["gw_candidate_test"]

    def test_multiple_filters_in_req(self):
        """REQ message contains two filter objects: NIP-04 and NIP-17 (p-tagged)."""
        operator = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        sent_messages: list[str] = []
        mock_ws = MagicMock()
        mock_ws.recv = MagicMock(side_effect=[
            json.dumps(["EOSE", "sub1"]),
        ])
        mock_ws.send = MagicMock(side_effect=lambda msg: sent_messages.append(msg))

        with patch("tollbooth.nostr_credentials.create_connection", return_value=mock_ws):
            ex._subscribe_to_relays()

        req_msg = json.loads(sent_messages[0])
        assert req_msg[0] == "REQ"
        # sub_id is req_msg[1], filters start at req_msg[2:]
        filters = req_msg[2:]
        assert len(filters) == 2, f"Expected 2 filters, got {len(filters)}"

        # Filter 1: NIP-04 with p-tag
        assert filters[0]["kinds"] == [_KIND_ENCRYPTED_DM]
        assert "#p" in filters[0]

        # Filter 2: NIP-17 gift wrap with p-tag
        assert filters[1]["kinds"] == [_KIND_GIFT_WRAP]
        assert "#p" in filters[1]



class TestReceiveFormatEnforcement:
    """End-to-end tests verifying @@@ format is required."""

    @pytest.mark.asyncio
    async def test_receive_rejects_json_payload(self):
        """receive() rejects raw JSON (@@@ format required), popped with ack."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        raw = '{"api_key": "sk-test", "api_secret": "secret"}'
        event = _make_nip04_event(sender, operator.public_key.hex(), raw)
        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "_pop_event") as mock_pop:
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        # JSON payload (no @@@) popped with the @@@ hint in the NACK reason
        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_NOT_FOUND
        mock_pop.assert_called_once()
        reason = mock_pop.call_args[0][2] if len(mock_pop.call_args[0]) > 2 else ""
        assert "@@@" in reason

    @pytest.mark.asyncio
    async def test_receive_delimited_payload(self):
        """receive() parses @@@ delimited credentials."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        raw = (
            "api_key = @@@sk-test@@@\napi_secret = @@@secret@@@\n"
            f"nonce = @@@{_TEST_NONCE}@@@"
        )
        event = _make_nip04_event(sender, operator.public_key.hex(), raw)
        with ex._lock:
            ex._received_events.append(event)
        _seed_channel(ex, sender.public_key.bech32())

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender.public_key.bech32(), service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is True
        assert result["credentials"]["api_key"] == "sk-test"


class TestParseDelimitedCredentials:
    """Tests for _parse_delimited_credentials()."""

    def test_a_long_reply_with_no_fields_parses_in_linear_time(self):
        """F20: 40 KB of letters took 8 s of the event loop; now about 1 ms."""
        import time

        for junk in ("a" * 40_000, "a " * 20_000, "a=" * 20_000, "a=@@@" + "x" * 40_000):
            started = time.perf_counter()
            assert _parse_delimited_credentials(junk) is None
            assert time.perf_counter() - started < 1.0

    def test_a_key_is_the_whole_word_before_the_equals(self):
        assert _parse_delimited_credentials("xapi_key = @@@v@@@") == {"xapi_key": "v"}

    def test_basic_single_field(self):
        """Extract a single field."""
        result = _parse_delimited_credentials("api_key = @@@sk-123@@@")
        assert result == {"api_key": "sk-123"}

    def test_multiline_fields(self):
        """Extract multiple fields across lines."""
        text = "api_key = @@@sk-123@@@\napi_secret = @@@sec-456@@@"
        result = _parse_delimited_credentials(text)
        assert result == {"api_key": "sk-123", "api_secret": "sec-456"}

    def test_with_preamble(self):
        """Surrounding text is ignored — only @@@ pairs extracted."""
        text = "Here are my creds:\napi_key = @@@sk-123@@@\nThanks!"
        result = _parse_delimited_credentials(text)
        assert result == {"api_key": "sk-123"}

    def test_with_nonce(self):
        """Dpop_token field extracted alongside credentials."""
        text = (
            "api_key = @@@sk-123@@@\n"
            "api_secret = @@@sec-456@@@\n"
            "nonce = @@@bold-hawk-42@@@"
        )
        result = _parse_delimited_credentials(text)
        assert result is not None
        assert result["nonce"] == "bold-hawk-42"
        assert result["api_key"] == "sk-123"

    def test_whitespace_stripped(self):
        """Whitespace around keys and values is stripped."""
        text = "  api_key  =  @@@ sk-123 @@@  "
        result = _parse_delimited_credentials(text)
        assert result == {"api_key": "sk-123"}

    def test_returns_none_without_markers(self):
        """Returns None when no @@@ patterns found."""
        assert _parse_delimited_credentials("just some text") is None
        assert _parse_delimited_credentials('{"json": "data"}') is None

    def test_no_spacing_around_equals(self):
        """Works without spaces around =."""
        text = "api_key=@@@sk-123@@@"
        result = _parse_delimited_credentials(text)
        assert result == {"api_key": "sk-123"}


# ── NIP-17 Timestamp Hardening Tests ─────────────────────────────────


class TestNip17TimestampHardening:
    """Tests for gift wrap timestamp fuzz handling."""

    def test_giftwrap_filter_includes_fuzz_window(self):
        """Gift wrap filter uses wider since window for NIP-17 timestamp fuzz."""
        ex = _make_exchange()
        filters_sent = []

        def capture_subscribe(relay_url, sub_id, filters):
            filters_sent.append(filters)

        with patch.object(ex, "_subscribe_one_relay", side_effect=capture_subscribe):
            ex._subscribe_to_relays()

        assert len(filters_sent) > 0
        nip04_filter, giftwrap_filter = filters_sent[0]

        # NIP-04 filter uses normal freshness window
        nip04_since = nip04_filter["since"]
        # Gift wrap filter reaches 48h further back: peers backdate their wraps
        giftwrap_since = giftwrap_filter["since"]
        assert giftwrap_since < nip04_since
        assert nip04_since - giftwrap_since == _PEER_WRAP_BACKDATE_SECONDS

    def test_backdated_peer_gift_wrap_found_by_candidate_filter(self):
        """A peer's gift wrap backdated 3h is still returned."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec, freshness_window=900)  # 15 min

        gift_wrap_event = _make_gift_wrap_event(
            sender, operator.hex(), operator.public_key.hex(), {"api_key": "k"},
        )
        gift_wrap_event["created_at"] = int(time.time()) - 3 * 60 * 60

        with ex._lock:
            ex._received_events.append(gift_wrap_event)

        results = ex._find_dm_candidates(sender.public_key.hex())
        assert [r["id"] for r in results] == [gift_wrap_event["id"]]

    def test_our_gift_wrap_and_seal_carry_the_real_time(self):
        """Ours are never backdated: an ephemeral relay drops old-dated events."""
        operator = PrivateKey()
        recipient = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)
        before = int(time.time())
        wrap = json.loads(ex._build_gift_wrap(recipient.public_key.hex(), "hi"))[1]
        after = int(time.time())
        assert before <= wrap["created_at"] <= after
        seal = json.loads(_nip44_decrypt(
            wrap["content"], recipient.hex(), wrap["pubkey"],
        ))
        assert before <= seal["created_at"] <= after

    def test_nip04_old_event_still_found(self):
        """NIP-04 events are found regardless of age — no time filtering."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec, freshness_window=60)

        old_event = {
            "id": "nip04_old",
            "kind": _KIND_ENCRYPTED_DM,
            "pubkey": sender.public_key.hex(),
            "content": "encrypted-content",
            "created_at": int(time.time()) - 120,  # 2 min ago
            "tags": [["p", operator.public_key.hex()]],
            "sig": "fake_sig",
        }

        with ex._lock:
            ex._received_events.append(old_event)

        results = ex._find_dm_candidates(sender.public_key.hex())
        assert len(results) == 1


# ── Ephemeral Agent (Self-DM Avoidance) Tests ───────────────────────


class TestEphemeralAgentSelfDm:
    """Tests for ephemeral agent keypair when operator self-onboards."""

    @pytest.mark.asyncio
    async def test_self_dm_generates_ephemeral_agent(self):
        """open_channel with recipient == operator npub populates _ephemeral_agents."""
        ex = _make_exchange()
        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "_send_dm_as"), \
             patch.object(ex, "send_dm"):
            result = await ex.open_channel(
                "x", greeting="Self-onboard", recipient_npub=ex.npub,
            )

        assert ("x" in result["service"])
        assert "agent_npub" in result
        agent_npub = result["agent_npub"]
        assert agent_npub.startswith("npub1")
        assert agent_npub != ex.npub

        # Ephemeral agent stored internally
        key = (ex.npub, "x")
        assert key in ex._ephemeral_agents
        assert ex._ephemeral_agents[key].public_key.bech32() == agent_npub

    @pytest.mark.asyncio
    async def test_self_dm_welcome_uses_ephemeral_key(self):
        """Self-DM calls _send_dm_as (not send_dm) with the ephemeral key."""
        ex = _make_exchange()
        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "_send_dm_as") as mock_agent_send, \
             patch.object(ex, "send_dm") as mock_normal_send:
            await ex.open_channel(
                "x", greeting="Self-onboard", recipient_npub=ex.npub,
            )

        mock_agent_send.assert_called_once()
        mock_normal_send.assert_not_called()

        # Verify the agent key was passed as first arg
        agent_key_arg = mock_agent_send.call_args[0][0]
        assert isinstance(agent_key_arg, PrivateKey)
        # Verify recipient is operator's npub
        assert mock_agent_send.call_args[0][1] == ex.npub

    @pytest.mark.asyncio
    async def test_non_self_dm_unchanged(self):
        """Normal (non-self) DM uses send_dm, not _send_dm_as."""
        ex = _make_exchange()
        other = PrivateKey()
        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "_send_dm_as") as mock_agent_send, \
             patch.object(ex, "send_dm") as mock_normal_send:
            result = await ex.open_channel(
                "x", greeting="Hello", recipient_npub=other.public_key.bech32(),
            )

        mock_normal_send.assert_called_once()
        mock_agent_send.assert_not_called()
        assert "agent_npub" not in result
        assert (other.public_key.bech32(), "x") not in ex._ephemeral_agents

    def test_subscription_includes_ephemeral_pubkeys(self):
        """Relay subscription #p filter includes ephemeral agent pubkeys."""
        ex = _make_exchange()

        # Inject an ephemeral agent
        agent_key = PrivateKey()
        ex._ephemeral_agents[(ex.npub, "x")] = agent_key

        # Capture the filters sent to the relay
        mock_ws = MagicMock()
        mock_ws.recv = MagicMock(side_effect=[
            json.dumps(["EOSE", "sub1"]),
        ])

        with patch("tollbooth.nostr_credentials.create_connection", return_value=mock_ws):
            ex._subscribe_to_relays()

        # Parse the REQ message
        sent = mock_ws.send.call_args_list[0][0][0]
        req = json.loads(sent)
        # req = ["REQ", sub_id, filter1, filter2, ...]
        assert req[0] == "REQ"
        filter_nip04 = req[2]
        filter_giftwrap = req[3]

        # Both filters should include operator + ephemeral pubkeys
        expected_pubkeys = [ex._pubkey_hex, agent_key.public_key.hex()]
        assert filter_nip04["#p"] == expected_pubkeys
        assert filter_giftwrap["#p"] == expected_pubkeys

    @pytest.mark.asyncio
    async def test_receive_decrypts_with_ephemeral_key(self):
        """NIP-04 DM encrypted to ephemeral agent key decrypts correctly."""
        operator = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        # Simulate self-DM: operator is both sender and recipient
        agent_key = PrivateKey()
        ex._ephemeral_agents[(operator.public_key.bech32(), "x")] = agent_key
        _seed_channel(ex, operator.public_key.bech32(), nonce="test-nonce-42")

        # Patron (operator) sends DM encrypted to the ephemeral agent's pubkey
        payload = {
            "api_key": "sk-self-123",
            "api_secret": "self-secret",
            "nonce": "test-nonce-42",
        }
        event = _make_nip04_event(
            operator, agent_key.public_key.hex(), payload, nonce=None,
        )

        with ex._lock:
            ex._received_events.append(event)

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                operator.public_key.bech32(), service="x", nonce="test-nonce-42",
            )

        assert result["success"] is True
        assert result["credentials"]["api_key"] == "sk-self-123"
        assert result["encryption"] == "nip04"

    @pytest.mark.asyncio
    async def test_receive_decrypts_nip17_with_ephemeral_key(self):
        """NIP-17 gift wrap encrypted to ephemeral agent key decrypts correctly."""
        operator = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        agent_key = PrivateKey()
        ex._ephemeral_agents[(operator.public_key.bech32(), "x")] = agent_key
        _seed_channel(ex, operator.public_key.bech32(), nonce="test-nonce-99")

        payload = {
            "api_key": "sk-wrapped-self",
            "api_secret": "wrapped-secret",
            "nonce": "test-nonce-99",
        }
        # Gift wrap encrypted to agent key (not operator key)
        event = _make_gift_wrap_event(
            operator, agent_key.hex(), agent_key.public_key.hex(), payload,
            nonce=None,
        )

        with ex._lock:
            ex._received_events.append(event)

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                operator.public_key.bech32(), service="x", nonce="test-nonce-99",
            )

        assert result["success"] is True
        assert result["credentials"]["api_key"] == "sk-wrapped-self"
        assert result["encryption"] == "nip44"

    @pytest.mark.asyncio
    async def test_ephemeral_agent_cleaned_up_after_receive(self):
        """Ephemeral agent key is deleted after successful receive."""
        operator = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)

        agent_key = PrivateKey()
        nonce_key = (operator.public_key.bech32(), "x")
        ex._ephemeral_agents[nonce_key] = agent_key
        _seed_channel(ex, operator.public_key.bech32(), nonce="cleanup-test-11")

        payload = {
            "api_key": "key",
            "api_secret": "secret",
            "nonce": "cleanup-test-11",
        }
        event = _make_nip04_event(
            operator, agent_key.public_key.hex(), payload, nonce=None,
        )

        with ex._lock:
            ex._received_events.append(event)

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            await ex.receive(
                operator.public_key.bech32(), service="x", nonce="cleanup-test-11",
            )

        # Both nonce and ephemeral agent should be cleaned up
        assert nonce_key not in ex._ephemeral_agents
        assert nonce_key not in ex._pending_nonces

    @pytest.mark.asyncio
    async def test_self_dm_pending_always_persists_delivery_key(self):
        """A self-DM channel writes agent_nsec_hex into the vault pending record."""
        operator = PrivateKey()
        vault = MockCredentialVault()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)
        operator_npub = operator.public_key.bech32()

        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_send_dm_as"):
            await ex.open_channel(
                "x", greeting="Hello", recipient_npub=operator_npub,
            )

        pending = await ex._vault_fetch("__pending__x", operator_npub)
        assert pending is not None
        agent_key = ex._ephemeral_agents[(operator_npub, "x")]
        assert pending.get("agent_nsec_hex") == agent_key.hex()

    @pytest.mark.asyncio
    async def test_self_dm_reply_found_after_cold_start_drain(self):
        """A reply addressed to the delivery key is found after a cold start.

        The drain must restore agent_nsec_hex from the vault before querying
        the pinned relay, or the #p filter never names the delivery key and
        the reply is invisible.
        """
        operator = PrivateKey()
        vault = MockCredentialVault()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)
        operator_npub = operator.public_key.bech32()

        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_send_dm_as"):
            channel = await ex.open_channel(
                "x", greeting="Hello", recipient_npub=operator_npub,
            )

        nonce = channel["nonce"]
        nonce_key = (operator_npub, "x")
        agent_key = ex._ephemeral_agents[nonce_key]
        payload = {"api_key": "cold-start-key", "api_secret": "cold-start-secret"}
        event = _make_nip04_event(
            operator, agent_key.public_key.hex(),
            {**payload, "nonce": nonce}, nonce=None,
        )

        # Cold start: this process remembers nothing about the channel.
        ex._pending_nonces.clear()
        ex._pinned_relays.clear()
        ex._bound_to.clear()
        ex._ephemeral_agents.clear()

        mock_ws = _relay_serving_p_tagged_events([event])
        with patch("tollbooth.nostr_credentials.create_connection", return_value=mock_ws), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(operator_npub, service="x", nonce=nonce)

        assert result["success"] is True
        assert result["credentials"]["api_key"] == "cold-start-key"

    @pytest.mark.asyncio
    async def test_self_dm_reply_found_when_delivery_key_lost_from_memory(self):
        """Pending nonce in memory is not enough: a lost delivery key is restored.

        ``_resolve_pinned_record`` used to skip the vault whenever the pending
        record and nonce already matched in memory. A process that still held
        the nonce but had lost the one-time key then drained with only the
        operator pubkey and reported 0 messages.
        """
        operator = PrivateKey()
        vault = MockCredentialVault()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)
        operator_npub = operator.public_key.bech32()

        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_send_dm_as"):
            channel = await ex.open_channel(
                "x", greeting="Hello", recipient_npub=operator_npub,
            )

        nonce = channel["nonce"]
        nonce_key = (operator_npub, "x")
        agent_key = ex._ephemeral_agents[nonce_key]
        payload = {"api_key": "restored-key", "api_secret": "restored-secret"}
        event = _make_nip04_event(
            operator, agent_key.public_key.hex(),
            {**payload, "nonce": nonce}, nonce=None,
        )

        # Pending record and matching nonce stay in memory; only the key is gone.
        assert nonce_key in ex._pending_nonces
        assert nonce_key in ex._pinned_relays
        ex._ephemeral_agents.clear()

        mock_ws = _relay_serving_p_tagged_events([event])
        with patch("tollbooth.nostr_credentials.create_connection", return_value=mock_ws), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(operator_npub, service="x", nonce=nonce)

        assert result["success"] is True
        assert result["credentials"]["api_key"] == "restored-key"

    @pytest.mark.asyncio
    async def test_self_dm_missing_delivery_key_is_a_specific_error(self):
        """A self-DM channel with no delivery key must not report 0 messages."""
        operator = PrivateKey()
        vault = MockCredentialVault()
        ex = _make_exchange(nsec=operator.nsec, credential_vault=vault)
        operator_npub = operator.public_key.bech32()

        with patch.object(ex, "_start_subscription"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_send_dm_as"):
            channel = await ex.open_channel(
                "x", greeting="Hello", recipient_npub=operator_npub,
            )

        nonce = channel["nonce"]
        pending = await ex._vault_fetch("__pending__x", operator_npub)
        assert pending is not None
        pending.pop("agent_nsec_hex", None)
        pending.pop("__meta__", None)
        await ex._vault_store("__pending__x", operator_npub, pending)
        ex._ephemeral_agents.clear()

        with patch.object(ex, "_fetch_dms_from_relays") as mock_fetch, \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(operator_npub, service="x", nonce=nonce)

        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_SELF_DM_DELIVERY_KEY_MISSING
        assert "delivery key could not be restored" in result["error"]
        assert "fresh courier channel" in result["error"]
        assert "0 message(s)" not in result["error"]
        mock_fetch.assert_not_called()

    def test_build_gift_wrap_with_explicit_key(self):
        """_build_gift_wrap_with uses the provided key for rumor + seal."""
        ex = _make_exchange()
        explicit_key = PrivateKey()
        recipient = PrivateKey()

        message = ex._build_gift_wrap_with(
            explicit_key.hex(),
            explicit_key.public_key.hex(),
            recipient.public_key.hex(),
            "test message",
        )

        # The message is a JSON-encoded EVENT
        parsed = json.loads(message)
        assert parsed[0] == "EVENT"
        wrap_event = parsed[1]
        assert wrap_event["kind"] == _KIND_GIFT_WRAP

        # Unwrap to verify the explicit key was used in the seal
        from tollbooth.nip44 import decrypt as nip44_decrypt
        seal_json = nip44_decrypt(
            wrap_event["content"],
            recipient.hex(),
            wrap_event["pubkey"],
        )
        seal = json.loads(seal_json)
        assert seal["kind"] == _KIND_SEAL
        assert seal["pubkey"] == explicit_key.public_key.hex()

        # Decrypt seal to verify rumor pubkey
        dm_json = nip44_decrypt(
            seal["content"], recipient.hex(), seal["pubkey"],
        )
        dm = json.loads(dm_json)
        assert dm["kind"] == _KIND_PRIVATE_DM
        assert dm["pubkey"] == explicit_key.public_key.hex()
        assert dm["content"] == "test message"

    def test_build_nip04_dm_with_explicit_key(self):
        """_build_nip04_dm_with uses the provided key for event + encryption."""
        ex = _make_exchange()
        explicit_key = PrivateKey()
        recipient = PrivateKey()

        message = ex._build_nip04_dm_with(
            explicit_key.hex(),
            explicit_key.public_key.hex(),
            recipient.public_key.hex(),
            "test nip04 message",
        )

        parsed = json.loads(message)
        assert parsed[0] == "EVENT"
        event = parsed[1]
        assert event["kind"] == _KIND_ENCRYPTED_DM
        assert event["pubkey"] == explicit_key.public_key.hex()

        # Decrypt with recipient's key + explicit sender pubkey
        from tollbooth.nip04 import decrypt as nip04_decrypt
        plaintext = nip04_decrypt(
            event["content"],
            recipient.hex(),
            explicit_key.public_key.hex(),
        )
        assert plaintext == "test nip04 message"


# ── Strict Pinned-Relay Drain Tests ──────────────────────────────────────


class TestStrictPinnedRelayDrain:
    """Tests for the deterministic, pinned-relay-only receive contract."""

    @pytest.mark.asyncio
    async def test_match_on_non_pinned_relay_not_found(self):
        """A matching DM that arrived on a non-pinned relay is NOT drained."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)
        sender_npub = sender.public_key.bech32()
        _seed_channel(ex, sender_npub)  # pinned to _TEST_RELAY

        payload = {"api_key": "k", "api_secret": "s"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)
        event["_relay"] = "wss://some-other.relay"  # arrived elsewhere

        with ex._lock:
            ex._received_events.append(event)

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender_npub, service="x", nonce=_TEST_NONCE,
            )

        # Strict pinned drain ignores the other-relay copy → not found
        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_NOT_FOUND

    @pytest.mark.asyncio
    async def test_unreachable_pinned_relay_is_not_blamed_on_the_sender(self):
        """A dead rendezvous must not read as "the patron never replied".

        The bug: the drain swallowed connect failures, so an outage and an
        empty mailbox produced the same COURIER_NOT_FOUND — and the recovery
        text told the patron to confirm they had replied, which they had.
        """
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)
        sender_npub = sender.public_key.bech32()
        _seed_channel(ex, sender_npub)

        with patch.object(
            ex, "_fetch_dms_from_relays",
            return_value={_TEST_RELAY: (False, "Connection refused")},
        ), patch.object(ex, "send_dm"), patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender_npub, service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_RELAY_UNREACHABLE
        assert result["relay"] == _TEST_RELAY
        assert "Connection refused" in result["relay_error"]
        # Nothing was drained, so nothing may be claimed popped — the mailbox
        # is left intact for a retry against a live rendezvous.
        assert result["popped"] == 0
        assert "do not re-send" in result["error"]

    @pytest.mark.asyncio
    async def test_an_unreachable_pinned_relay_is_reported_to_the_oracle(self):
        """The operator just learned something the whole fleet needs."""
        from tollbooth import relay_reports

        relay_reports.reset_relay_reports()
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)
        sender_npub = sender.public_key.bech32()
        _seed_channel(ex, sender_npub)

        with patch.object(
            ex, "_fetch_dms_from_relays",
            return_value={_TEST_RELAY: (False, "Connection refused")},
        ), patch.object(ex, "send_dm"), patch.object(ex, "_request_deletion"):
            await ex.receive(sender_npub, service="x", nonce=_TEST_NONCE)

        assert relay_reports.pending_relay_failures() == {_TEST_RELAY: "read"}
        relay_reports.reset_relay_reports()

    @pytest.mark.asyncio
    async def test_a_reachable_pinned_relay_with_no_match_is_still_not_found(self):
        """The distinction must be evidence-based, not a blanket relabel."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)
        sender_npub = sender.public_key.bech32()
        _seed_channel(ex, sender_npub)

        with patch.object(
            ex, "_fetch_dms_from_relays", return_value={_TEST_RELAY: (True, "")},
        ), patch.object(ex, "send_dm"), patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender_npub, service="x", nonce=_TEST_NONCE,
            )

        assert result["error_code"] == ErrorCode.COURIER_NOT_FOUND

    @pytest.mark.asyncio
    async def test_missing_reachability_information_does_not_accuse_the_relay(self):
        """Only positive evidence of a failed connect may blame a relay."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)
        sender_npub = sender.public_key.bech32()
        _seed_channel(ex, sender_npub)

        with patch.object(ex, "_fetch_dms_from_relays", return_value={}), \
             patch.object(ex, "send_dm"), patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender_npub, service="x", nonce=_TEST_NONCE,
            )

        assert result["error_code"] == ErrorCode.COURIER_NOT_FOUND

    @pytest.mark.asyncio
    async def test_match_on_pinned_relay_found(self):
        """A matching DM tagged with the pinned relay is accepted."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)
        sender_npub = sender.public_key.bech32()
        _seed_channel(ex, sender_npub)

        payload = {"api_key": "k", "api_secret": "s"}
        event = _make_nip04_event(sender, operator.public_key.hex(), payload)
        event["_relay"] = _TEST_RELAY

        with ex._lock:
            ex._received_events.append(event)

        with patch.object(ex, "_fetch_dms_from_relays"), \
             patch.object(ex, "send_dm"), \
             patch.object(ex, "_request_deletion"):
            result = await ex.receive(
                sender_npub, service="x", nonce=_TEST_NONCE,
            )

        assert result["success"] is True

    @pytest.mark.asyncio
    async def test_no_pinned_relay_returns_error(self):
        """A pending record without a pinned relay returns a strict error."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)
        sender_npub = sender.public_key.bech32()
        # Dpop_token present but NO pin (and no vault to rehydrate one)
        ex._pending_nonces[(sender_npub, "x")] = (_TEST_NONCE, time.time() + 600)

        result = await ex.receive(
            sender_npub, service="x", nonce=_TEST_NONCE,
        )
        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_NO_PINNED_RELAY
        assert result["popped"] == 0

    @pytest.mark.asyncio
    async def test_nonce_mismatch_pops_nothing(self):
        """A nonce that doesn't match the open channel pops nothing."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)
        sender_npub = sender.public_key.bech32()
        _seed_channel(ex, sender_npub, nonce="the-right-one-12")

        with patch.object(ex, "_pop_event") as mock_pop:
            result = await ex.receive(
                sender_npub, service="x", nonce="a-wrong-guess-99",
            )

        assert result["success"] is False
        assert result["error_code"] == ErrorCode.COURIER_NONCE_MISMATCH
        assert result["popped"] == 0
        mock_pop.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_nonce_returns_error(self):
        """An empty nonce argument is rejected before any drain."""
        operator = PrivateKey()
        sender = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec)
        result = await ex.receive(
            sender.public_key.bech32(), service="x", nonce="",
        )
        assert result["success"] is False
        assert result["error_code"] == ErrorCode.NONCE_MISSING


class TestSignedLayerSurfaced:
    """The courier verifies the SENDER's signature on a DM and surfaces it (#267).

    For NIP-17 that is the kind-13 seal — the wrap is signed by a throwaway
    key — and for NIP-04 the kind-4 event itself. A proof grant later attests
    exactly this signature, so it must be the patron's and it must verify.
    """

    def _wrap_from(self, ex, sender, text="nonce = @@@bold-hawk-42@@@"):
        message = ex._build_gift_wrap_with(
            sender.hex(), sender.public_key.hex(), ex._pubkey_hex, text,
        )
        return json.loads(message)[1]

    def test_gift_wrap_surfaces_the_seal_signature_not_the_wrap_signature(self):
        ex = _make_exchange()
        patron = PrivateKey()
        wrap = self._wrap_from(ex, patron)

        plaintext = ex._unwrap_gift_wrap(wrap, patron.public_key.hex())

        assert "bold-hawk-42" in plaintext
        assert wrap["_sender_sig"] != wrap["sig"]  # never the throwaway key's
        # Cross-check against the seal the wrap actually carries.
        from tollbooth.nip44 import decrypt as nip44_decrypt
        seal = json.loads(nip44_decrypt(wrap["content"], ex._privkey_hex, wrap["pubkey"]))
        assert wrap["_sender_sig"] == seal["sig"]
        assert wrap["_sender_event_id"] == seal["id"]
        # The whole seal is kept, so a reply can stand as a signature later.
        assert wrap["_sender_event"] == {k: seal[k] for k in ("id", "pubkey", "created_at", "kind", "tags", "content", "sig")}
        assert seal["pubkey"] == patron.public_key.hex()

    def test_gift_wrap_with_a_forged_seal_signature_is_refused(self):
        ex = _make_exchange()
        patron = PrivateKey()
        impostor = PrivateKey()
        # Build a seal that CLAIMS the patron's pubkey but is signed by the
        # impostor, then wrap it exactly as a client would.
        from pynostr.event import Event

        from tollbooth.nostr_credentials import _KIND_GIFT_WRAP, _KIND_PRIVATE_DM, _KIND_SEAL
        rumor = {"kind": _KIND_PRIVATE_DM, "content": "x", "tags": [],
                 "pubkey": patron.public_key.hex(), "created_at": int(time.time())}
        seal = Event(kind=_KIND_SEAL, content=nip44_encrypt(json.dumps(rumor), impostor.hex(), ex._pubkey_hex),
                     tags=[], pubkey=impostor.public_key.hex(), created_at=int(time.time()))
        seal.sign(impostor.hex())
        seal_dict = seal.to_dict()
        seal_dict["pubkey"] = patron.public_key.hex()  # the lie
        ephemeral = PrivateKey()
        wrap = Event(kind=_KIND_GIFT_WRAP,
                     content=nip44_encrypt(json.dumps(seal_dict), ephemeral.hex(), ex._pubkey_hex),
                     tags=[["p", ex._pubkey_hex]], pubkey=ephemeral.public_key.hex(),
                     created_at=int(time.time()))
        wrap.sign(ephemeral.hex())

        with pytest.raises(CourierValidationError, match="signature"):
            ex._unwrap_gift_wrap(wrap.to_dict(), patron.public_key.hex())

    def test_nip04_surfaces_the_event_signature(self):
        ex = _make_exchange()
        patron = PrivateKey()
        message = ex._build_nip04_dm_with(
            patron.hex(), patron.public_key.hex(), ex._pubkey_hex, "hello",
        )
        event = json.loads(message)[1]

        plaintext = ex._decrypt_nip04_dm(event, patron.public_key.hex())

        assert plaintext == "hello"
        assert event["_sender_sig"] == event["sig"]
        assert event["_sender_event_id"] == event["id"]
        assert event["_sender_event"]["sig"] == event["sig"] and "_relay" not in event["_sender_event"]

    def test_nip04_with_a_bad_signature_is_refused(self):
        ex = _make_exchange()
        patron = PrivateKey()
        message = ex._build_nip04_dm_with(
            patron.hex(), patron.public_key.hex(), ex._pubkey_hex, "hello",
        )
        event = json.loads(message)[1]
        event["sig"] = "00" * 64

        with pytest.raises(CourierValidationError, match="signature"):
            ex._decrypt_nip04_dm(event, patron.public_key.hex())


class TestHolderBoundChannel:
    """A challenge raised on one holder connection resolves only there."""

    def _seed(self, ex, sender_npub: str, bound_to: str) -> None:
        _seed_channel(ex, sender_npub, nonce=_TEST_NONCE)
        ex._bound_to[(sender_npub, "x")] = bound_to

    @pytest.mark.asyncio
    async def test_the_requesting_holder_resolves_its_channel(self):
        ex = _make_exchange()
        sender_npub = PrivateKey().public_key.bech32()
        self._seed(ex, sender_npub, "holder-a")
        pinned, code = await ex._resolve_pinned_record(sender_npub, "x", _TEST_NONCE, bound_to="holder-a")
        assert code is None and pinned == _TEST_RELAY

    @pytest.mark.asyncio
    @pytest.mark.parametrize("caller", ["holder-b", ""])
    async def test_another_caller_with_the_nonce_cannot(self, caller):
        ex = _make_exchange()
        sender_npub = PrivateKey().public_key.bech32()
        self._seed(ex, sender_npub, "holder-a")
        pinned, code = await ex._resolve_pinned_record(sender_npub, "x", _TEST_NONCE, bound_to=caller)
        assert pinned is None
        assert code == ErrorCode.COURIER_NONCE_MISMATCH

    @pytest.mark.asyncio
    async def test_the_binding_survives_a_cold_start(self):
        vault = AsyncMock()
        vault.fetch_credentials = AsyncMock(return_value=None)
        ex = _make_exchange(credential_vault=vault)
        sender_npub = PrivateKey().public_key.bech32()
        blob = {"nonce": _TEST_NONCE, "expiry": time.time() + 600,
                "rendezvous_relay": _TEST_RELAY, "bound_to": "holder-a"}
        with patch.object(ex, "_vault_fetch", AsyncMock(return_value=blob)):
            _, other = await ex._resolve_pinned_record(sender_npub, "x", _TEST_NONCE, bound_to="holder-b")
            pinned, mine = await ex._resolve_pinned_record(sender_npub, "x", _TEST_NONCE, bound_to="holder-a")
        assert other == ErrorCode.COURIER_NONCE_MISMATCH
        assert mine is None and pinned == _TEST_RELAY


# ── F21: each drain takes only its own sender's DMs ─────────────────


class TestDrainTakesOnlyItsOwn:
    """One patron's drain neither steals nor NACKs another's replies, and
    still empties the queue of junk."""

    def _exchange_with(self, *events):
        operator = PrivateKey()
        ex = _make_exchange(nsec=operator.nsec, freshness_window=3600)
        built = [make(operator) for make in events]
        with ex._lock:
            ex._received_events.extend(built)
        return ex, built

    @staticmethod
    def _wrap_from(sender, *, sent=None):
        return lambda op: _make_gift_wrap_event(
            sender, op.hex(), op.public_key.hex(), {"api_key": "k"}, created_at=sent,
        )

    def test_another_patrons_fresh_reply_survives(self):
        alice, bob = PrivateKey(), PrivateKey()
        ex, (alices, bobs) = self._exchange_with(self._wrap_from(alice), self._wrap_from(bob))
        with patch.object(ex, "_request_deletion"):
            taken = ex._find_dm_candidates(bob.public_key.hex())
        assert [e["id"] for e in taken] == [bobs["id"]]
        assert alices["id"] not in ex._consumed_ids
        assert ex._find_dm_candidates(alice.public_key.hex())[0]["id"] == alices["id"]

    def test_junk_is_popped_so_the_queue_drains(self):
        alice, bob = PrivateKey(), PrivateKey()
        now = int(time.time())

        def garbage(op):
            return {"id": "garbage", "kind": _KIND_GIFT_WRAP, "pubkey": PrivateKey().public_key.hex(),
                    "content": "not-nip44", "created_at": now, "tags": [["p", op.public_key.hex()]]}

        ex, built = self._exchange_with(
            garbage,
            self._wrap_from(alice, sent=now - 2 * 3600),  # older than any open channel
            self._wrap_from(alice, sent=now + 3600),      # dated past the clock
        )
        with patch.object(ex, "_request_deletion") as deleted:
            assert ex._find_dm_candidates(bob.public_key.hex()) == []
        assert {e["id"] for e in built} <= ex._consumed_ids
        assert deleted.call_count == 3
        assert ex._received_events == []

    def test_a_skewed_clock_is_still_fresh(self):
        alice, bob = PrivateKey(), PrivateKey()
        ex, (alices,) = self._exchange_with(self._wrap_from(alice, sent=int(time.time()) + 60))
        with patch.object(ex, "_request_deletion"):
            ex._find_dm_candidates(bob.public_key.hex())
        assert alices["id"] not in ex._consumed_ids


# ── F23: a closed channel leaves the vault too ──────────────────────


class TestCloseChannel:
    @pytest.mark.asyncio
    async def test_close_channel_forgets_memory_and_vault(self):
        ex = _make_exchange()
        vault = SimpleNamespace(delete_credentials=AsyncMock())
        ex._credential_vault = vault
        key = ("npub1x", "npub_ownership")
        ex._pending_nonces[key] = ("n", time.time() + 60)
        ex._pinned_relays[key] = "wss://r"
        ex._bound_to[key] = "h1"
        await ex.close_channel(*key)
        assert key not in ex._pending_nonces and key not in ex._pinned_relays and key not in ex._bound_to
        vault.delete_credentials.assert_awaited_once_with("__pending__npub_ownership", "npub1x")
