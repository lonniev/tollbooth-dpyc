"""One npub → hex conversion for the whole wheel.

Eight modules once each carried a private ``_npub_to_hex``, and they did not
agree. They agree now on where the conversion lives; what each caller accepts
is still its own and is spelled out at the call:

- ``npub_to_hex(npub)`` checks the ``npub1`` prefix and reports any value it
  cannot read as a ``ValueError`` that says what was wrong.
- ``npub_to_hex(npub, strict=False)`` is pynostr's own decode, untouched: it
  reads any bech32 string, whatever its prefix, and raises whatever pynostr
  raises (a bare ``TypeError`` for a bad checksum). The modules that used it
  keep it, because their messages and fallbacks were written around it.

Neither checks that the payload is 32 bytes. ``tests/test_npub_to_hex_characterization.py``
pins exactly what both do.
"""

from __future__ import annotations


def npub_to_hex(npub: str, *, strict: bool = True) -> str:
    """The hex public key a bech32 ``npub1...`` names.

    Args:
        npub: A bech32 npub.
        strict: When true (the default), anything that is not an ``npub1...``
            with a valid checksum raises ``ValueError``. When false, the value
            goes to pynostr as it is (see the module docstring).

    Raises:
        ValueError: ``strict`` and the value is empty, lacks the ``npub1``
            prefix, or fails its bech32 checksum.
    """
    from pynostr.key import PublicKey  # type: ignore[import-untyped]

    if not strict:
        return PublicKey.from_npub(npub).hex()
    if not npub or not npub.startswith("npub1"):
        raise ValueError(
            f"Expected an npub (npub1...), got: {npub!r}"
        )
    try:
        return PublicKey.from_npub(npub).hex()
    except TypeError:
        # pynostr raises TypeError when the bech32 checksum fails
        # (bech32_decode returns None, which convertbits iterates).
        raise ValueError(
            f"Invalid npub — bech32 checksum failed for "
            f"'{npub[:16]}...'. Verify the npub is correct."
        )
