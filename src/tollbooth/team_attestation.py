"""Short-lived team attestations a home Operator signs for a listed checker.

The wire format is a kind-30080 event tagged ``dpyc-team-attestation``. It is
never published. The npub inside ``team_ref`` is the key that verifies it.
"""

from __future__ import annotations

import json
from typing import Any

from tollbooth.clock import now_int
from tollbooth.identity_credential import IDENTITY_CREDENTIAL_KIND, IdentityCredentialError
from tollbooth.npub import npub_to_hex
from tollbooth.teams import CORE_CAPABILITIES, parse_team_handle

TEAM_ATTESTATION_TAG = "dpyc-team-attestation"
TEAM_ATTESTATION_LABEL = "dpyc.team_attestation"
ATTESTATION_TTL_SECONDS = 15 * 60


def _hex_to_npub(hex_pubkey: str) -> str:
    from pynostr.key import PublicKey  # type: ignore[import-untyped]

    return PublicKey(bytes.fromhex(hex_pubkey)).bech32()


def _tag(tags: list[list[str]], name: str) -> str:
    for tag in tags:
        if tag and tag[0] == name and len(tag) > 1:
            return str(tag[1])
    return ""


def _tag_values(tags: list[list[str]], name: str) -> list[str]:
    for tag in tags:
        if tag and tag[0] == name:
            return [str(v) for v in tag[1:]]
    return []


def sign_team_attestation(
    operator_nsec: str,
    *,
    team_ref: str,
    member_npub: str,
    role: str,
    caps: tuple[str, ...] | list[str],
    aud: str,
    nonce: str,
    ttl_seconds: int = ATTESTATION_TTL_SECONDS,
) -> str:
    """Sign one attestation. ``aud`` is the asking Operator's npub."""
    from pynostr.event import Event  # type: ignore[import-untyped]
    from pynostr.key import PrivateKey  # type: ignore[import-untyped]

    if not nonce:
        raise IdentityCredentialError("nonce is required.")
    if not role:
        raise IdentityCredentialError("role is required.")
    granted = tuple(caps)
    if not granted or any(c not in CORE_CAPABILITIES for c in granted):
        raise IdentityCredentialError("caps must be core capabilities.")
    if operator_nsec.startswith("nsec1"):
        private_key = PrivateKey.from_nsec(operator_nsec)
    else:
        private_key = PrivateKey(bytes.fromhex(operator_nsec))
    home_npub = private_key.public_key.bech32()
    team_id = parse_team_handle(team_ref, home_npub=home_npub)
    expected_ref = f"{team_id}@{home_npub}"
    member_hex = npub_to_hex(member_npub, strict=False)
    now = now_int()
    expiration = now + int(ttl_seconds)
    event = Event(
        kind=IDENTITY_CREDENTIAL_KIND,
        content="",
        pubkey=private_key.public_key.hex(),
        created_at=now,
        tags=[
            ["d", nonce],
            ["t", TEAM_ATTESTATION_TAG],
            ["L", TEAM_ATTESTATION_LABEL],
            ["team", expected_ref],
            ["p", member_hex],
            ["role", role],
            ["caps", *granted],
            ["aud", aud],
            ["expiration", str(expiration)],
        ],
    )
    event.sign(private_key.hex())
    return json.dumps(event.to_dict())


def verify_team_attestation(
    event_json: str,
    *,
    expected_team_ref: str,
    expected_member_npub: str,
    expected_aud: str,
    expected_nonce: str,
) -> dict[str, Any]:
    """Verify signature, team_ref, member, aud, nonce, and expiry."""
    from pynostr.event import Event  # type: ignore[import-untyped]

    try:
        event_dict = json.loads(event_json)
        event = Event.from_dict(event_dict)
    except Exception as exc:
        raise IdentityCredentialError("malformed") from exc
    try:
        if not event.verify():
            raise IdentityCredentialError("bad_signature")
    except IdentityCredentialError:
        raise
    except Exception as exc:
        raise IdentityCredentialError("bad_signature") from exc
    if event.kind != IDENTITY_CREDENTIAL_KIND:
        raise IdentityCredentialError("wrong_kind")
    tags = event.tags
    if _tag(tags, "t") != TEAM_ATTESTATION_TAG:
        raise IdentityCredentialError("not_team_attestation")
    home_npub = _hex_to_npub(event.pubkey)
    team_ref = _tag(tags, "team")
    if team_ref != expected_team_ref:
        raise IdentityCredentialError("wrong_team")
    try:
        parse_team_handle(team_ref, home_npub=home_npub)
    except ValueError as exc:
        raise IdentityCredentialError("wrong_team") from exc
    if _tag(tags, "d") != expected_nonce:
        raise IdentityCredentialError("wrong_nonce")
    if _tag(tags, "aud") != expected_aud:
        raise IdentityCredentialError("wrong_aud")
    try:
        member_hex = npub_to_hex(expected_member_npub, strict=False)
    except Exception as exc:
        raise IdentityCredentialError("wrong_npub") from exc
    if _tag(tags, "p") != member_hex:
        raise IdentityCredentialError("wrong_npub")
    expiration_str = _tag(tags, "expiration")
    try:
        expiration = int(expiration_str)
    except (TypeError, ValueError) as exc:
        raise IdentityCredentialError("malformed") from exc
    if expiration <= now_int():
        raise IdentityCredentialError("expired")
    role = _tag(tags, "role")
    caps = tuple(_tag_values(tags, "caps"))
    if not role or not caps or any(c not in CORE_CAPABILITIES for c in caps):
        raise IdentityCredentialError("malformed")
    return {
        "team_ref": team_ref,
        "member_npub": expected_member_npub,
        "role": role,
        "caps": list(caps),
        "aud": expected_aud,
        "nonce": expected_nonce,
        "iat": int(event.created_at),
        "exp": expiration,
        "home_npub": home_npub,
        "event": event_dict,
    }
