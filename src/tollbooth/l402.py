"""L402 tokens: real v2 macaroons, minted and checked by the operator itself.

An L402 challenge is ``WWW-Authenticate: L402 macaroon="<base64>",
invoice="<bolt11>"``; the paid retry is ``Authorization: L402
<base64 macaroon>:<hex preimage>``. Standard clients do more than echo the
macaroon back: Lightning Labs' ``lnget`` (the client behind
lightning-agent-tools) unmarshals it as a v2 binary macaroon and reads the
payment hash out of its identifier. So the token here is a genuine macaroon
in the libmacaroons v2 binary format with Aperture's L402 identifier layout,
not a look-alike HMAC blob:

- identifier: ``version (uint16 BE, 0) || payment_hash (32) || token_id (32)``
- first-party caveats: ``key=value`` strings, Aperture style
- signature: ``HMAC(HMAC("macaroons-key-generator", root_key), id)``, then
  ``sig = HMAC(sig, caveat)`` per caveat — the chain every macaroon library
  verifies, so a library holding the root key would accept these too.

Only first-party caveats are supported; that is all an L402 top-up needs, and
it keeps this a ~100-line codec instead of a new runtime dependency.

The root key is derived from the operator's nsec by HKDF (the same pattern as
``tollbooth.vault_encryption``), so there is no new secret to store or deliver.
Tokens are stateless: everything the route needs to credit a payment rides in
the HMAC-protected caveats, and crediting itself stays idempotent in the ledger.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from dataclasses import dataclass

__all__ = [
    "L402Error",
    "L402Token",
    "derive_root_key",
    "mint",
    "parse_authorization",
    "preimage_matches",
    "verify",
]

_KEY_GENERATOR = b"macaroons-key-generator"
_V2 = 2
_EOS, _LOCATION, _IDENTIFIER, _VID, _SIGNATURE = 0, 1, 2, 4, 6
_ID_VERSION = 0
_ID_LENGTH = 2 + 32 + 32
_MAX_TOKEN_BYTES = 4096

CAVEAT_NPUB = "tollbooth_npub"
CAVEAT_INVOICE = "tollbooth_invoice_id"
CAVEAT_AMOUNT = "tollbooth_amount_sats"
CAVEAT_VALID_UNTIL = "tollbooth_valid_until"
_REQUIRED = (CAVEAT_NPUB, CAVEAT_INVOICE, CAVEAT_AMOUNT, CAVEAT_VALID_UNTIL)


class L402Error(ValueError):
    """The token or Authorization header is malformed, forged or out of date."""


@dataclass(frozen=True, slots=True)
class L402Token:
    """What a verified token says."""

    payment_hash: bytes
    token_id: bytes
    npub: str
    invoice_id: str
    amount_sats: int
    valid_until: int
    raw: bytes  # the macaroon bytes, for re-encoding

    @property
    def header_value(self) -> str:
        """Standard base64, as the L402 spec writes it in WWW-Authenticate."""
        return base64.b64encode(self.raw).decode()

    @property
    def url_value(self) -> str:
        """URL-safe, unpadded base64 for a query parameter."""
        return base64.urlsafe_b64encode(self.raw).rstrip(b"=").decode()


def derive_root_key(nsec_hex: str) -> bytes:
    """The operator's L402 root key: HKDF-SHA256 over its nsec."""
    prk = hmac.new(b"tollbooth-l402-v1", bytes.fromhex(nsec_hex), hashlib.sha256).digest()
    return hmac.new(prk, b"l402-macaroon-root-key\x01", hashlib.sha256).digest()


def _hmac(key: bytes, msg: bytes) -> bytes:
    return hmac.new(key, msg, hashlib.sha256).digest()


def _uvarint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _field(kind: int, data: bytes) -> bytes:
    return _uvarint(kind) + _uvarint(len(data)) + data


def _signature(root_key: bytes, identifier: bytes, caveats: list[bytes]) -> bytes:
    sig = _hmac(_hmac(_KEY_GENERATOR, root_key), identifier)
    for caveat in caveats:
        sig = _hmac(sig, caveat)
    return sig


def _encode(identifier: bytes, caveats: list[bytes], sig: bytes) -> bytes:
    out = bytearray([_V2])
    out += _field(_IDENTIFIER, identifier) + bytes([_EOS])
    for caveat in caveats:
        out += _field(_IDENTIFIER, caveat) + bytes([_EOS])
    out += bytes([_EOS]) + _field(_SIGNATURE, sig)
    return bytes(out)


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data, self.pos = data, 0

    def uvarint(self) -> int:
        shift = value = 0
        while True:
            if self.pos >= len(self.data) or shift > 28:
                raise L402Error("macaroon is truncated")
            byte = self.data[self.pos]
            self.pos += 1
            value |= (byte & 0x7F) << shift
            if not byte & 0x80:
                return value
            shift += 7

    def field(self) -> tuple[int, bytes]:
        kind = self.uvarint()
        if kind == _EOS:
            return _EOS, b""
        length = self.uvarint()
        end = self.pos + length
        if end > len(self.data):
            raise L402Error("macaroon is truncated")
        chunk = self.data[self.pos:end]
        self.pos = end
        return kind, chunk

    def section(self) -> dict[int, bytes]:
        """Fields up to an EOS. An empty dict means the EOS came first."""
        fields: dict[int, bytes] = {}
        while True:
            kind, chunk = self.field()
            if kind == _EOS:
                return fields
            if kind in fields or kind not in (_LOCATION, _IDENTIFIER, _VID):
                raise L402Error("macaroon has an unexpected field")
            fields[kind] = chunk


def _decode(raw: bytes) -> tuple[bytes, list[bytes], bytes]:
    if not raw or raw[0] != _V2:
        raise L402Error("not a v2 macaroon")
    r = _Reader(raw)
    r.pos = 1
    head = r.section()
    if _IDENTIFIER not in head:
        raise L402Error("macaroon has no identifier")
    caveats: list[bytes] = []
    while True:
        section = r.section()
        if not section:
            break
        if _VID in section or _LOCATION in section:
            raise L402Error("third-party caveats are not accepted")
        caveats.append(section[_IDENTIFIER])
    kind, sig = r.field()
    if kind != _SIGNATURE or len(sig) != 32 or r.pos != len(raw):
        raise L402Error("macaroon signature is malformed")
    return head[_IDENTIFIER], caveats, sig


def _b64decode(text: str) -> bytes:
    if len(text) > _MAX_TOKEN_BYTES * 2:
        raise L402Error("token is too long")
    try:
        if "-" in text or "_" in text:
            return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
        return base64.b64decode(text + "=" * (-len(text) % 4), validate=True)
    except (ValueError, TypeError) as exc:
        raise L402Error("token is not base64") from exc


def mint(
    root_key: bytes, *, payment_hash: bytes, npub: str, invoice_id: str,
    amount_sats: int, valid_until: int,
) -> L402Token:
    """A macaroon binding one invoice's payment hash to who is credited, how much, until when."""
    if len(payment_hash) != 32:
        raise L402Error("payment hash must be 32 bytes")
    token_id = secrets.token_bytes(32)
    identifier = _ID_VERSION.to_bytes(2, "big") + payment_hash + token_id
    values = {
        CAVEAT_NPUB: npub, CAVEAT_INVOICE: invoice_id,
        CAVEAT_AMOUNT: str(int(amount_sats)), CAVEAT_VALID_UNTIL: str(int(valid_until)),
    }
    caveats = [f"{k}={v}".encode() for k, v in values.items()]
    raw = _encode(identifier, caveats, _signature(root_key, identifier, caveats))
    return L402Token(payment_hash, token_id, npub, invoice_id, int(amount_sats), int(valid_until), raw)


def verify(root_key: bytes, token: str | bytes, *, now: int) -> L402Token:
    """Check a token's signature, shape and expiry, and return what it binds.

    Raises:
        L402Error: malformed, forged (signature chain does not verify), missing
            a caveat, or past ``tollbooth_valid_until`` (message ``"expired"``).
    """
    raw = _b64decode(token) if isinstance(token, str) else token
    identifier, caveats, sig = _decode(raw)
    if not hmac.compare_digest(sig, _signature(root_key, identifier, caveats)):
        raise L402Error("macaroon signature does not verify")
    if len(identifier) != _ID_LENGTH or int.from_bytes(identifier[:2], "big") != _ID_VERSION:
        raise L402Error("not an L402 identifier")
    values: dict[str, str] = {}
    for caveat in caveats:
        key, sep, value = caveat.decode("utf-8", "replace").partition("=")
        if not sep or key in values:
            raise L402Error("caveat is malformed")
        values[key] = value
    if set(values) != set(_REQUIRED):
        raise L402Error("caveats are not the ones this operator mints")
    try:
        amount, valid_until = int(values[CAVEAT_AMOUNT]), int(values[CAVEAT_VALID_UNTIL])
    except ValueError as exc:
        raise L402Error("caveat is malformed") from exc
    if now > valid_until:
        raise L402Error("expired")
    return L402Token(
        identifier[2:34], identifier[34:], values[CAVEAT_NPUB], values[CAVEAT_INVOICE],
        amount, valid_until, raw,
    )


def parse_authorization(header: str) -> tuple[bytes, bytes]:
    """``(macaroon bytes, preimage)`` from ``L402 <mac>:<preimage hex>`` (LSAT too)."""
    scheme, _, credentials = header.strip().partition(" ")
    if scheme.upper() not in ("L402", "LSAT"):
        raise L402Error("not an L402 Authorization header")
    mac, sep, preimage_hex = credentials.strip().rpartition(":")
    if not sep or not mac:
        raise L402Error("L402 credentials must be <macaroon>:<preimage>")
    try:
        preimage = bytes.fromhex(preimage_hex)
    except ValueError as exc:
        raise L402Error("preimage is not hex") from exc
    if len(preimage) != 32:
        raise L402Error("preimage must be 32 bytes")
    return _b64decode(mac), preimage


def preimage_matches(token: L402Token, preimage: bytes) -> bool:
    """Proof of payment: sha256(preimage) is the invoice's payment hash."""
    return hmac.compare_digest(hashlib.sha256(preimage).digest(), token.payment_hash)
