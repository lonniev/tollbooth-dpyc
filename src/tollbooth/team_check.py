"""Verify a home Operator's team attestation, with a short cache.

Other services call this. ``fund`` is always checked live. A cached
attestation may serve ``manage``, ``act`` and ``view`` until ``exp``. After
``exp`` nothing is used, even when the home is down.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Awaitable, Callable
from typing import Any

from tollbooth.clock import now_int
from tollbooth.identity_credential import IdentityCredentialError
from tollbooth.team_attestation import verify_team_attestation
from tollbooth.teams import CORE_CAPABILITIES

FetchAttestation = Callable[[str, str, str], Awaitable[dict[str, Any]]]


class TeamAttestationCache:
    """In-memory cache keyed by (team_ref, member_npub, aud)."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str, str], dict[str, Any]] = {}

    def get(self, team_ref: str, member_npub: str, aud: str) -> dict[str, Any] | None:
        row = self._rows.get((team_ref, member_npub, aud))
        if row is None:
            return None
        if int(row["exp"]) <= now_int():
            self._rows.pop((team_ref, member_npub, aud), None)
            return None
        return dict(row)

    def put(self, claims: dict[str, Any]) -> None:
        key = (str(claims["team_ref"]), str(claims["member_npub"]), str(claims["aud"]))
        self._rows[key] = dict(claims)

    def drop(self, team_ref: str, member_npub: str, aud: str) -> None:
        self._rows.pop((team_ref, member_npub, aud), None)


def home_unavailable(home: str) -> dict[str, Any]:
    label = home or "the home Operator"
    return {
        "success": False,
        "available": False,
        "error": f"{label} isn't available, try later",
    }


async def verify_team_capability(
    *,
    team_ref: str,
    member_npub: str,
    capability: str,
    aud: str,
    fetch: FetchAttestation,
    cache: TeamAttestationCache,
    home_label: str = "",
) -> dict[str, Any]:
    """Return the member's live or cached capabilities, or a refusal.

    *fetch* is called as ``fetch(team_ref, member_npub, nonce)`` and must
    return the home's ``check_team_member`` result. ``fund`` never reads the
    cache. After ``exp`` a cached row is gone.
    """
    if capability not in CORE_CAPABILITIES:
        return {"success": False, "error": f"capability must be one of {', '.join(CORE_CAPABILITIES)}."}
    cached = None if capability == "fund" else cache.get(team_ref, member_npub, aud)
    if cached is not None and capability in cached.get("caps", []):
        return {"success": True, "cached": True, **cached}

    nonce = secrets.token_hex(16)
    try:
        result = await fetch(team_ref, member_npub, nonce)
    except Exception:  # noqa: BLE001 — home down is a degrade, not a crash
        if cached is not None and capability in cached.get("caps", []):
            return {"success": True, "cached": True, **cached}
        return home_unavailable(home_label)

    if not isinstance(result, dict) or result.get("success") is False:
        if result and result.get("error_code") in {"warming_up", "vault_unavailable"}:
            if cached is not None and capability in cached.get("caps", []):
                return {"success": True, "cached": True, **cached}
            return home_unavailable(home_label)
        if cached is not None and capability != "fund" and capability in cached.get("caps", []):
            return {"success": True, "cached": True, **cached}
        return result if isinstance(result, dict) else home_unavailable(home_label)

    event = result.get("attestation")
    event_json = event if isinstance(event, str) else json.dumps(event)
    try:
        claims = verify_team_attestation(
            event_json,
            expected_team_ref=team_ref,
            expected_member_npub=member_npub,
            expected_aud=aud,
            expected_nonce=nonce,
        )
    except IdentityCredentialError as exc:
        return {"success": False, "error": str(exc)}
    cache.put(claims)
    if capability not in claims["caps"]:
        return {
            "success": False,
            "error": f"This action needs {capability}.",
            **claims,
        }
    return {"success": True, "cached": False, **claims}
