"""The L402 macaroon codec, checked against a macaroon another library baked.

``GO_BAKED`` was produced by ``gopkg.in/macaroon.v2`` (the library Lightning
Labs' lnget and Aperture use) with root key 0x11*32, an L402 identifier
(version 0, payment hash sha256(0x07*32), token id 0xab*32) and our four
caveats. If our encoder, signature chain or reader drifted from the format,
these tests say so without needing Go at test time.
"""

from __future__ import annotations

import base64
import hashlib

import pytest

from tollbooth import l402

ROOT = b"\x11" * 32
PREIMAGE = b"\x07" * 32
PAYMENT_HASH = hashlib.sha256(PREIMAGE).digest()
GO_BAKED = (
    "AgJCAABLsG+OTjp3FdIB1XPQqkI3YuVdq9YaLAInj6VsxtKU4Kurq6urq6urq6urq6urq6urq6urq6ur"
    "q6urq6urq6urAAIadG9sbGJvb3RoX25wdWI9bnB1YjFwYXRyb24AAht0b2xsYm9vdGhfaW52b2ljZV9p"
    "ZD1pbnYxMjMAAhp0b2xsYm9vdGhfYW1vdW50X3NhdHM9MTAwMAACI3RvbGxib290aF92YWxpZF91bnRp"
    "bD0xMDk5NTExNjI3Nzc2AAAGIG8o45GgpcXWRQr6E1WvVFL43lbpymtl6A9+xb0Jybem"
)
CAVEATS = [
    b"tollbooth_npub=npub1patron", b"tollbooth_invoice_id=inv123",
    b"tollbooth_amount_sats=1000", b"tollbooth_valid_until=1099511627776",
]


def _mint(**over):
    kw = {"payment_hash": PAYMENT_HASH, "npub": "npub1patron", "invoice_id": "inv123",
              "amount_sats": 1000, "valid_until": 2_000_000_000}
    kw.update(over)
    return l402.mint(ROOT, **kw)


def test_a_macaroon_baked_by_go_macaroon_v2_verifies_here():
    token = l402.verify(ROOT, GO_BAKED, now=0)
    assert token.payment_hash == PAYMENT_HASH
    assert token.token_id == b"\xab" * 32
    assert (token.npub, token.invoice_id, token.amount_sats) == ("npub1patron", "inv123", 1000)
    assert token.valid_until == 1099511627776


def test_our_encoder_and_signature_chain_reproduce_the_go_bytes_exactly():
    identifier = b"\x00\x00" + PAYMENT_HASH + b"\xab" * 32
    raw = l402._encode(identifier, CAVEATS, l402._signature(ROOT, identifier, CAVEATS))
    assert raw == base64.b64decode(GO_BAKED)


def test_mint_then_verify_round_trips_through_both_base64_spellings():
    token = _mint()
    for text in (token.url_value, token.header_value):
        back = l402.verify(ROOT, text, now=1_000)
        assert back == token
    assert "=" not in token.url_value and "+" not in token.url_value


def test_every_mint_gets_a_fresh_token_id():
    assert _mint().token_id != _mint().token_id


def test_a_changed_caveat_breaks_the_signature():
    raw = bytearray(_mint().raw)
    at = raw.index(b"npub1patron")
    raw[at + 5] ^= 0x01  # npub1patron -> npub1qatron
    with pytest.raises(l402.L402Error, match="signature does not verify"):
        l402.verify(ROOT, bytes(raw), now=0)


def test_another_operators_key_does_not_verify():
    with pytest.raises(l402.L402Error, match="signature does not verify"):
        l402.verify(b"\x22" * 32, _mint().raw, now=0)


def test_past_valid_until_is_expired():
    token = _mint(valid_until=100)
    assert l402.verify(ROOT, token.raw, now=100).valid_until == 100
    with pytest.raises(l402.L402Error, match="^expired$"):
        l402.verify(ROOT, token.raw, now=101)


@pytest.mark.parametrize("raw", [
    b"", b"\x01" + b"\x00" * 40, base64.b64decode(GO_BAKED)[:-5], base64.b64decode(GO_BAKED) + b"\x00",
])
def test_malformed_macaroons_are_refused(raw):
    with pytest.raises(l402.L402Error):
        l402.verify(ROOT, raw, now=0)


def test_a_signed_macaroon_with_caveats_we_do_not_mint_is_refused():
    identifier = b"\x00\x00" + PAYMENT_HASH + b"\x01" * 32
    caveats = CAVEATS[:3]  # no valid_until: would never expire
    raw = l402._encode(identifier, caveats, l402._signature(ROOT, identifier, caveats))
    with pytest.raises(l402.L402Error, match="caveats"):
        l402.verify(ROOT, raw, now=0)


def test_authorization_parses_l402_and_legacy_lsat():
    token = _mint()
    for scheme, mac in (("L402", token.header_value), ("LSAT", token.url_value), ("l402", token.header_value)):
        presented, preimage = l402.parse_authorization(f"{scheme} {mac}:{PREIMAGE.hex()}")
        assert presented == token.raw and preimage == PREIMAGE


@pytest.mark.parametrize("header", [
    "Bearer abc", "L402 onlymacaroon", f"L402 :{PREIMAGE.hex()}", "L402 AgJC:zz", "L402 AgJC:abcd",
])
def test_bad_authorization_headers_are_refused(header):
    with pytest.raises(l402.L402Error):
        l402.parse_authorization(header)


def test_preimage_matches_only_the_invoices_payment_hash():
    token = _mint()
    assert l402.preimage_matches(token, PREIMAGE)
    assert not l402.preimage_matches(token, b"\x08" * 32)


def test_root_key_is_derived_from_the_nsec_and_differs_per_operator():
    a, b = l402.derive_root_key("01" * 32), l402.derive_root_key("02" * 32)
    assert len(a) == 32 and a != b and a == l402.derive_root_key("01" * 32)
