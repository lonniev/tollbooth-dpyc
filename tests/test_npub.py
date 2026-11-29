"""Tests for tollbooth.npub — the one npub → hex conversion.

``test_npub_to_hex_characterization.py`` pins what each call site sees; these
pin the helper's own contract: both modes agree on every real npub, strict
mode names what was wrong, and non-strict mode is pynostr's decode untouched.
"""

from __future__ import annotations

import pytest
from pynostr.key import PrivateKey, PublicKey  # type: ignore[import-untyped]

from tollbooth.npub import npub_to_hex


@pytest.mark.parametrize("strict", [True, False])
def test_round_trips_freshly_generated_keys(strict: bool) -> None:
    for _ in range(25):
        pub = PrivateKey().public_key
        assert npub_to_hex(pub.bech32(), strict=strict) == pub.hex()


def test_strict_is_the_default() -> None:
    with pytest.raises(ValueError, match="Expected an npub"):
        npub_to_hex(PrivateKey().bech32())


@pytest.mark.parametrize("value", ["", None, "nsec1abc123", "NPUB1ABC", " npub1abc", "abcdef" * 10])
def test_strict_refuses_anything_without_the_npub1_prefix(value: str) -> None:
    with pytest.raises(ValueError) as raised:
        npub_to_hex(value)
    assert str(raised.value) == f"Expected an npub (npub1...), got: {value!r}"


def test_strict_reports_a_bad_checksum_as_value_error_over_pynostrs_type_error() -> None:
    npub = PrivateKey().public_key.bech32()
    bad = npub[:-1] + ("q" if npub[-1] != "q" else "p")
    with pytest.raises(ValueError) as raised:
        npub_to_hex(bad)
    assert str(raised.value) == f"Invalid npub — bech32 checksum failed for '{bad[:16]}...'. Verify the npub is correct."
    assert isinstance(raised.value.__context__, TypeError)


@pytest.mark.parametrize("strict", [True, False])
def test_an_error_pynostr_raises_other_than_type_error_passes_through(strict: bool, monkeypatch) -> None:
    # The Wasm host's pynostr shim raises ValueError for a short payload; neither
    # mode may turn that into something else.
    refusal = ValueError("npub does not decode to 32 bytes")

    def refuse(_npub: str) -> PublicKey:
        raise refusal

    monkeypatch.setattr(PublicKey, "from_npub", staticmethod(refuse))
    with pytest.raises(ValueError) as raised:
        npub_to_hex("npub1" + "q" * 58, strict=strict)
    assert raised.value is refusal


def test_non_strict_raises_pynostrs_own_type_error() -> None:
    with pytest.raises(TypeError, match="'NoneType' object is not iterable"):
        npub_to_hex("npub1abc123", strict=False)


def test_non_strict_decodes_any_bech32_prefix() -> None:
    # Documented, not endorsed: pynostr ignores the human-readable part, so an
    # nsec decodes to its secret. Strict mode exists to refuse exactly this.
    secret = PrivateKey()
    assert npub_to_hex(secret.bech32(), strict=False) == secret.hex()
