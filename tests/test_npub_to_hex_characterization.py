"""What every npub → hex conversion in the wheel does today, pinned before they become one.

Eight modules each carried a private ``_npub_to_hex``, and they do not agree. One
checks the ``npub1`` prefix and reports a bad checksum as a ``ValueError``; five
hand the string straight to pynostr, which decodes ANY bech32 (an ``nsec1`` or a
``note1`` included) and raises a bare ``TypeError`` on anything it cannot read;
the audit publisher never raises at all; the OAuth collector also takes hex.

Two layers pin that behavior:

- ``CONVERSIONS`` × ``EXPECTED``: each conversion, fed the same inputs, must
  return exactly the same value or raise exactly the same exception type with
  exactly the same message.
- The call-site tests drive the public functions that use each conversion, so
  what a caller (and its user) sees is pinned independently of how the
  conversion is spelled.

Some of what is pinned looks wrong (a valid nsec decodes to its secret key's
hex where a pubkey is expected). It is pinned anyway: this file exists so the
consolidation changes nothing, and any fix to that is its own decision.
"""

from __future__ import annotations

import importlib
import json
import time

import pytest
from pynostr.event import Event  # type: ignore[import-untyped]
from pynostr.key import PrivateKey  # type: ignore[import-untyped]

from tollbooth.authority.nostr_signing import AuthorityNostrSigner
from tollbooth.certificate import CertificateError, reset_jti_store
from tollbooth.identity_credential import IdentityCredentialError, sign_identity_credential
from tollbooth.identity_proof import sign_signature_witness
from tollbooth.nostr_certificate import NOSTR_CERT_KIND, NOSTR_CERT_LABEL, NOSTR_CERT_TAG, verify_nostr_certificate
from tollbooth.nostr_credentials import CourierValidationError, NostrCredentialExchange
from tollbooth.nostr_diagnostics import courier_ping
from tollbooth.nostr_profile import fetch_profile, publish_profile_event
from tollbooth.oauth2_collector import OAuthCollectorError, decrypt_collector_code, encrypt_collector_code
from tollbooth.tools.signature import verify_signature_record

# One fixed key, so every value below is a literal.
SECRET_HEX = "07" * 32
HEX = "989c0b76cb563971fdc9bef31ec06c3560f3249d6ee9e5d83c57625596e05f6f"
NPUB = "npub1nzwqkakt2cuhrlwfhme3asrvx4s0xfyadm57tkpu2a39t9hqtahs7fsn89"
NSEC = "nsec1qurswpc8qurswpc8qurswpc8qurswpc8qurswpc8qurswpc8qursl6edet"  # the same key's secret
NOTE = "note1yg3zyg3zyg3zyg3zyg3zyg3zyg3zyg3zyg3zyg3zyg3zyg3zyg3qmtdh3n"  # 32 bytes of 0x22
NPUB_33_BYTES = "npub1xvenxvenxvenxvenxvenxvenxvenxvenxvenxvenxvenxvenxvenx35fdaa"  # valid bech32, 33 bytes of 0x33
BAD_CHECKSUM = NPUB[:-1] + "q"

INPUTS: dict[str, str | None] = {
    "valid": NPUB,
    "uppercase": NPUB.upper(),
    "hex": HEX,
    "hex_uppercase": HEX.upper(),
    "leading_space": " " + NPUB,
    "trailing_whitespace": NPUB + " \n",
    "bad_checksum": BAD_CHECKSUM,
    "nsec": NSEC,
    "note": NOTE,
    "npub_33_bytes": NPUB_33_BYTES,
    "truncated": "npub1abc123",
    "empty": "",
    "none": None,
    "not_a_key": "user_01KGZ",
}

_PYNOSTR = (TypeError, "'NoneType' object is not iterable")


def _expected_npub(value: str | None) -> tuple[type[BaseException], str]:
    return (ValueError, f"Expected an npub (npub1...), got: {value!r}")


def _bad_checksum(value: str) -> tuple[type[BaseException], str]:
    return (ValueError, f"Invalid npub — bech32 checksum failed for '{value[:16]}...'. Verify the npub is correct.")


_COLLECTOR_SHAPE = (OAuthCollectorError, "operator_pubkey must be an npub1... bech32 or 64-char hex pubkey.")

# An outcome is ("ok", value) or (exception type, exact message).
EXPECTED: dict[str, dict[str, tuple]] = {
    # nostr_credentials: prefix-checked, checksum failure as ValueError.
    "strict": {
        "valid": ("ok", HEX),
        "uppercase": _expected_npub(NPUB.upper()),
        "hex": _expected_npub(HEX),
        "hex_uppercase": _expected_npub(HEX.upper()),
        "leading_space": _expected_npub(" " + NPUB),
        "trailing_whitespace": _bad_checksum(NPUB + " \n"),
        "bad_checksum": _bad_checksum(BAD_CHECKSUM),
        "nsec": _expected_npub(NSEC),
        "note": _expected_npub(NOTE),
        "npub_33_bytes": ("ok", "33" * 33),
        "truncated": _bad_checksum("npub1abc123"),
        "empty": _expected_npub(""),
        "none": _expected_npub(None),
        "not_a_key": _expected_npub("user_01KGZ"),
    },
    # pynostr's PublicKey.from_npub(...).hex(), unguarded.
    "pynostr": {
        "valid": ("ok", HEX),
        "uppercase": ("ok", HEX),
        "hex": _PYNOSTR,
        "hex_uppercase": _PYNOSTR,
        "leading_space": _PYNOSTR,
        "trailing_whitespace": _PYNOSTR,
        "bad_checksum": _PYNOSTR,
        "nsec": ("ok", SECRET_HEX),
        "note": ("ok", "22" * 32),
        "npub_33_bytes": ("ok", "33" * 33),
        "truncated": _PYNOSTR,
        "empty": _PYNOSTR,
        "none": _PYNOSTR,
        "not_a_key": _PYNOSTR,
    },
    # nostr_audit: best effort, the input back whenever it cannot convert.
    "audit": {
        "valid": ("ok", HEX),
        "uppercase": ("ok", NPUB.upper()),
        "hex": ("ok", HEX),
        "hex_uppercase": ("ok", HEX.upper()),
        "leading_space": ("ok", " " + NPUB),
        "trailing_whitespace": ("ok", NPUB + " \n"),
        "bad_checksum": ("ok", BAD_CHECKSUM),
        "nsec": ("ok", NSEC),
        "note": ("ok", NOTE),
        "npub_33_bytes": ("ok", "33" * 33),
        "truncated": ("ok", "npub1abc123"),
        "empty": ("ok", ""),
        "none": (AttributeError, "'NoneType' object has no attribute 'startswith'"),
        "not_a_key": ("ok", "user_01KGZ"),
    },
    # oauth2_collector: trims, takes npub or 64-char hex, refuses the rest.
    "collector": {
        "valid": ("ok", HEX),
        "uppercase": _COLLECTOR_SHAPE,
        "hex": ("ok", HEX),
        "hex_uppercase": ("ok", HEX),
        "leading_space": ("ok", HEX),
        "trailing_whitespace": ("ok", HEX),
        "bad_checksum": _PYNOSTR,
        "nsec": _COLLECTOR_SHAPE,
        "note": _COLLECTOR_SHAPE,
        "npub_33_bytes": ("ok", "33" * 33),
        "truncated": _PYNOSTR,
        "empty": _COLLECTOR_SHAPE,
        "none": _COLLECTOR_SHAPE,
        "not_a_key": _COLLECTOR_SHAPE,
    },
}

# The conversion each module uses (module, function, keyword arguments) and the
# behavior it had when each module carried its own private copy.
CONVERSIONS: dict[str, tuple[str, str, dict[str, bool], str]] = {
    "nostr_credentials": ("tollbooth.npub", "npub_to_hex", {}, "strict"),
    "nostr_audit": ("tollbooth.nostr_audit", "_hex_or_as_is", {}, "audit"),
    "nostr_diagnostics": ("tollbooth.npub", "npub_to_hex", {"strict": False}, "pynostr"),
    "oauth2_collector": ("tollbooth.oauth2_collector", "_operator_pubkey_hex", {}, "collector"),
    "identity_credential": ("tollbooth.npub", "npub_to_hex", {"strict": False}, "pynostr"),
    "nostr_certificate": ("tollbooth.npub", "npub_to_hex", {"strict": False}, "pynostr"),
    "nostr_profile": ("tollbooth.npub", "npub_to_hex", {"strict": False}, "pynostr"),
    "authority.nostr_signing": ("tollbooth.npub", "npub_to_hex", {"strict": False}, "pynostr"),
}


def _conversion(name: str):
    module, attr, kwargs, _ = CONVERSIONS[name]
    function = getattr(importlib.import_module(module), attr)
    return lambda value: function(value, **kwargs)


@pytest.mark.parametrize("input_name", list(INPUTS))
@pytest.mark.parametrize("conversion", list(CONVERSIONS))
def test_conversion_outcome(conversion: str, input_name: str) -> None:
    expected = EXPECTED[CONVERSIONS[conversion][3]][input_name]
    convert = _conversion(conversion)
    value = INPUTS[input_name]
    if expected[0] == "ok":
        assert convert(value) == expected[1]
        return
    exc_type, message = expected
    with pytest.raises(BaseException) as raised:
        convert(value)
    assert type(raised.value) is exc_type
    assert str(raised.value) == message


# ── Call sites: what a caller sees ───────────────────────────────────────

OPERATOR_NSEC = PrivateKey(bytes.fromhex("0b" * 32)).bech32()


def test_send_dm_reports_a_bad_recipient_as_a_courier_validation_error() -> None:
    exchange = NostrCredentialExchange(nsec=OPERATOR_NSEC, relays=["wss://relay.test.invalid"], templates={})
    for recipient, detail in (
        ("npub1abc123", "Invalid npub — bech32 checksum failed for 'npub1abc123...'. Verify the npub is correct."),
        (NSEC, f"Expected an npub (npub1...), got: {NSEC!r}"),
        (HEX, f"Expected an npub (npub1...), got: {HEX!r}"),
    ):
        with pytest.raises(CourierValidationError) as raised:
            exchange.send_dm(recipient, "hello")
        assert str(raised.value) == f"Invalid recipient npub: {detail}"


def test_signature_witness_p_tag_is_the_signer_hex() -> None:
    witness = json.loads(sign_signature_witness(
        OPERATOR_NSEC, signer_npub=NPUB, statement_hash="s", reply_event_id="e", challenge_hash="c",
    ))
    assert ["p", HEX] in witness["tags"]


def test_signature_witness_lets_a_non_npub_signer_raise() -> None:
    with pytest.raises(ValueError, match=r"^Expected an npub \(npub1\.\.\.\), got: 'nsec1"):
        sign_signature_witness(OPERATOR_NSEC, signer_npub=NSEC, statement_hash="s", reply_event_id="e", challenge_hash="c")


def test_verify_signature_record_lets_a_bad_signer_npub_raise() -> None:
    with pytest.raises(ValueError, match="bech32 checksum failed"):
        verify_signature_record({"statement_hash": "h"}, statement_hash="h", signer_npub=BAD_CHECKSUM)


async def test_courier_ping_reports_an_unreadable_recipient() -> None:
    result = await courier_ping(BAD_CHECKSUM, [], OPERATOR_NSEC)
    assert result == {"success": False, "error": "Invalid recipient npub: 'NoneType' object is not iterable"}


@pytest.mark.parametrize("recipient", [NPUB, NPUB.upper(), NSEC])
async def test_courier_ping_accepts_what_pynostr_decodes(recipient: str) -> None:
    # Past the recipient check, an empty relay list is the next refusal.
    result = await courier_ping(recipient, [], OPERATOR_NSEC)
    assert result == {"success": False, "error": "No relays configured."}


@pytest.mark.parametrize("pubkey", [NPUB, HEX, HEX.upper(), f"  {NPUB}\n"])
def test_collector_code_seals_to_an_npub_or_hex_operator(pubkey: str) -> None:
    sealed = encrypt_collector_code("auth-code-1", pubkey)
    assert decrypt_collector_code(sealed, NSEC) == "auth-code-1"


@pytest.mark.parametrize(("pubkey", "message"), [
    (BAD_CHECKSUM, "Invalid operator pubkey: 'NoneType' object is not iterable"),
    (NSEC, "operator_pubkey must be an npub1... bech32 or 64-char hex pubkey."),
    (NPUB.upper(), "operator_pubkey must be an npub1... bech32 or 64-char hex pubkey."),
    ("", "operator_pubkey must be an npub1... bech32 or 64-char hex pubkey."),
])
def test_collector_code_refuses_an_unreadable_operator(pubkey: str, message: str) -> None:
    with pytest.raises(OAuthCollectorError) as raised:
        encrypt_collector_code("auth-code-1", pubkey)
    assert str(raised.value) == message


@pytest.mark.parametrize(("citizen", "p_tag"), [(NPUB, HEX), (NPUB.upper(), HEX), (NSEC, SECRET_HEX)])
def test_identity_credential_p_tag(citizen: str, p_tag: str) -> None:
    event = json.loads(sign_identity_credential(citizen, OPERATOR_NSEC))
    assert ["p", p_tag] in event["tags"]


def test_identity_credential_refuses_an_unreadable_citizen() -> None:
    with pytest.raises(IdentityCredentialError) as raised:
        sign_identity_credential(BAD_CHECKSUM, OPERATOR_NSEC)
    assert str(raised.value) == "Invalid citizen npub: 'NoneType' object is not iterable"


def _certificate_signed_by_the_fixed_key(jti: str) -> str:
    event = Event(
        kind=NOSTR_CERT_KIND,
        content=json.dumps({
            "sub": "npub1operator", "amount_sats": 1000, "fee_sats": 20, "net_sats": 980,
            "dpyc_protocol": "dpyp-01-base-certificate",
        }),
        tags=[["d", jti], ["t", NOSTR_CERT_TAG], ["L", NOSTR_CERT_LABEL],
              ["expiration", str(int(time.time()) + 600)]],
        pubkey=HEX,
        created_at=int(time.time()),
    )
    event.sign(SECRET_HEX)
    return json.dumps(event.to_dict())


@pytest.fixture()
def _fresh_jti_store():
    reset_jti_store()
    yield
    reset_jti_store()


@pytest.mark.usefixtures("_fresh_jti_store")
@pytest.mark.parametrize("authority", [NPUB, NPUB.upper()])
def test_certificate_verifies_against_the_authority_npub(authority: str) -> None:
    claims = verify_nostr_certificate(_certificate_signed_by_the_fixed_key(f"jti-{authority[:8]}"), authority)
    assert claims["amount_sats"] == 1000


@pytest.mark.usefixtures("_fresh_jti_store")
@pytest.mark.parametrize(("authority", "message"), [
    (BAD_CHECKSUM, "Invalid authority npub: 'NoneType' object is not iterable"),
    (HEX, "Invalid authority npub: 'NoneType' object is not iterable"),
    (NSEC, "Certificate not signed by registered Authority."),
])
def test_certificate_refuses_another_authority(authority: str, message: str) -> None:
    with pytest.raises(CertificateError) as raised:
        verify_nostr_certificate(_certificate_signed_by_the_fixed_key("jti-refused"), authority)
    assert str(raised.value) == message


def _profile_event_by_another_key() -> dict:
    other = PrivateKey(bytes.fromhex("0d" * 32))
    event = Event(kind=0, content=json.dumps({"name": "x"}), tags=[], pubkey=other.public_key.hex())
    event.sign(other.hex())
    return event.to_dict()


@pytest.mark.parametrize(("npub", "error"), [
    ("npub1abc123", "Invalid npub: 'npub1abc123'"),
    (HEX, f"Invalid npub: {HEX!r}"),
    (NPUB, "Event pubkey does not match the claimed npub — refusing to relay."),
    (NPUB.upper(), "Event pubkey does not match the claimed npub — refusing to relay."),
    (NSEC, "Event pubkey does not match the claimed npub — refusing to relay."),
])
def test_publish_profile_event_checks_the_claimed_npub(npub: str, error: str) -> None:
    assert publish_profile_event(_profile_event_by_another_key(), npub) == {"success": False, "error": error}


@pytest.mark.parametrize("npub", [BAD_CHECKSUM, HEX, ""])
def test_fetch_profile_of_an_unreadable_npub_is_none(npub: str) -> None:
    assert fetch_profile(npub, relays=["wss://relay.test.invalid"]) is None


@pytest.mark.parametrize(("operator", "p_tag"), [
    (NPUB, HEX), (NPUB.upper(), HEX), (NSEC, SECRET_HEX), (BAD_CHECKSUM, BAD_CHECKSUM), ("", ""),
])
def test_authority_certificate_p_tag(operator: str, p_tag: str) -> None:
    signer = AuthorityNostrSigner(OPERATOR_NSEC)
    event = json.loads(signer.sign_certificate_event(claims={}, jti="j", operator_npub=operator, expiration=1))
    assert ["p", p_tag] in event["tags"]
