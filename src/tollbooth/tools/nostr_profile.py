"""The patron-profile tools: read any npub's public kind-0, relay a client-signed one.

Profiles are self-sovereign. The wheel READS any npub's public kind-0 and
RELAYS a kind-0 the client signed (after checking pubkey and signature); it
never holds a patron nsec. Frontends call these instead of doing relay I/O.
The relay work itself is in :mod:`tollbooth.nostr_profile`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tollbooth.runtime import OperatorRuntime


def register(mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any]) -> None:
    """Register ``get_nostr_profile`` and ``publish_nostr_profile``."""

    @tool
    async def get_nostr_profile(npub: str = "") -> dict[str, Any]:
        """Read an npub's public Nostr profile (NIP-01 kind-0 metadata).

        Free, no proof — the data is already public on relays. Returns the
        latest metadata fields (name, display_name, about, picture, banner,
        nip05, website, lud16) or an empty profile if none is published.

        Args:
            npub: The Nostr public key (npub1...) whose profile to read.
        """
        if not npub:
            return {"success": False, "error": "npub is required."}
        from tollbooth.nostr_profile import fetch_profile
        prof = await asyncio.to_thread(fetch_profile, npub, None)
        return {"success": True, "npub": npub, "profile": prof or {}}

    @tool
    async def publish_nostr_profile(npub: str = "", signed_event: str = "") -> dict[str, Any]:
        """Publish a CLIENT-SIGNED kind-0 profile to relays for an npub.

        The wheel never holds a patron nsec. The frontend signs the kind-0
        metadata event with the patron's session key or a NIP-07 extension and
        passes the signed event (JSON) here; the wheel verifies the signature
        matches the npub, then relays it to public relays. The signature is the
        authorization — no proof token, no key custody. Free.

        Args:
            npub: The patron's Nostr public key the event must be signed by.
            signed_event: A JSON-encoded, client-signed kind-0 event.
        """
        if not npub:
            return {"success": False, "error": "npub is required."}
        if not signed_event:
            return {
                "success": False,
                "error": "signed_event is required — a client-signed kind-0 event (JSON).",
            }
        from tollbooth.nostr_profile import publish_profile_event
        return await asyncio.to_thread(publish_profile_event, signed_event, npub, None)
