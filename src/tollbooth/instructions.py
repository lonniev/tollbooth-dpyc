"""The DPYC text every operator's MCP instructions carry.

``register_standard_tools`` adds it once. For a holder-auth service a
"Connecting" section follows the operator's opening words, because some clients
cut long instructions short and every paid tool's ``npub`` refers to it. The
troubleshooting and Secure Courier guidance, which an agent needs only after a
failure, comes last.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

_DPYC_AGENT_GUIDANCE = (
    "\n\n## Troubleshooting Tool Failures\n\n"
    "When a tool call fails, **read the error message** — it tells you "
    "what went wrong and what to do next. Common causes:\n\n"
    "- **proof is required** → Call `request_npub_proof` then "
    "`receive_npub_proof` to prove npub ownership. The proof lasts as "
    "long as the patron chose in their reply (2 hours by default, at most "
    "90 days); `check_proof_status` says until when. Renew with a fresh "
    "request/receive cycle.\n"
    "- **Insufficient credit balance** → Top up with `purchase_credits` "
    "then `check_payment`, or with `request_topup_url` (free, no npub proof) "
    "for an L402 URL that funds the named npub.\n"
    "- **Operator credentials not delivered yet** → This is a lifecycle state, "
    "not an error. The operator needs to deliver API credentials via Secure Courier. "
    "Do NOT tell the patron to 'fix the deployment' or 'inject environment variables' — "
    "credential delivery is a Secure Courier flow, not a platform configuration issue.\n"
    "- **Service unavailable / persistence layer unreachable / only bootstrap tools** → "
    "The MCP is warming up after idle (serverless cold start). This is normal — "
    "retry in 10-15 seconds. Do NOT diagnose as an infrastructure outage or suggest "
    "the operator check their deployment. The second request almost always succeeds.\n"
    "- **Upstream API authentication failure** → Only if the error "
    "explicitly mentions token expiry or an upstream auth error.\n\n"
    "**IMPORTANT — Don't Pester Your Customer:** Do NOT ask the patron "
    "to re-authenticate, re-authorize, or re-do OAuth unless the error "
    "message specifically says the upstream token is expired or invalid. "
    "Token expiry is only one of many possible causes. Speculatively "
    "re-running OAuth or credential flows wastes the patron's time and "
    "is the opposite of what DPYC stands for.\n\n"
    "## Secure Courier — Human in the Loop\n\n"
    "All Secure Courier flows (`request_credential_channel` / "
    "`receive_credentials`, `request_npub_proof` / `receive_npub_proof`) "
    "require a human to read a Nostr DM and reply manually. "
    "After calling a `request_*` tool, **STOP and wait** for the user "
    "to confirm they have replied. Do NOT poll, retry, or speculatively "
    "call `receive_*` — each receive call **destructively drains** all "
    "DMs from the relay. If you call it before the human replies, their "
    "message will be lost. One request, one wait, one receive."
)


def _connecting_guidance(slug: str) -> str:
    """The instructions' "Connecting" section for a holder-auth service.

    Each line states what ``holder_auth`` and the proof tools actually do, so
    an agent learns the working path in one read: free tools need only a
    placeholder bearer, paid tools need a signed request or a holder
    connection with the npub proven into it.
    """
    return (
        "\n\n## Connecting\n\n"
        "- **Free tools and `tools/list`** need no sign-in: send any bearer "
        "this server did not issue, e.g. `Authorization: Bearer anonymous`. "
        "A request with no `Authorization` header gets 401, whose "
        "`WWW-Authenticate` names the OAuth metadata.\n"
        "- **Paid tools act as an npub**, and the connection must prove it, "
        "one of two ways:\n"
        "  - **Sign each request** with the npub's key (NIP-98): "
        "`Authorization: Nostr <base64 kind-27235 event>` with `u`, `method` "
        "and `payload` (body sha256) tags, or `Bearer nostr.<same>` for a "
        "client that sends only Bearer. No proof step.\n"
        "  - **Connect with OAuth** (a *holder* connection): register at "
        "`/register`, then `/authorize` with PKCE S256. It approves at once; "
        "there is no login page. With `Accept: application/json`, "
        "`/authorize` answers `{\"redirect_uri\": …}` carrying the code "
        "instead of redirecting. Exchange the code at `/token`; that access "
        "token is the holder. Then call "
        f"`{slug}_request_npub_proof(patron_npub)`, wait for the human to "
        "reply to the DM, and call "
        f"`{slug}_receive_npub_proof(patron_npub, nonce)` once. Both refuse "
        "a connection that is not a holder.\n"
        "- After either, paid calls pass only `npub`. "
        f"`{slug}_check_proof_status(patron_npub)` and "
        f"`{slug}_held_identities` say what this connection proves."
    )


def _after_opening(text: str, section: str) -> str:
    """``text`` with ``section`` set before its first ``##`` heading, or at its end when it has none."""
    opening, heading, rest = text.partition("\n## ")
    return opening.rstrip() + section + (f"\n\n## {rest}" if heading else "")


def append_agent_guidance(mcp: Any, slug: str, *, holder_auth: bool) -> None:
    """Put the Connecting section (holder-auth services only) after the opening
    of ``mcp``'s instructions, and the DPYC agent guidance at their end."""
    # How to connect, for a client that speaks raw HTTP rather than an MCP
    # client with OAuth built in: every step is in the standard metadata, but
    # an agent reading only the instructions should not have to find each by
    # trial. Only a holder-auth service has these paths.
    connecting = _connecting_guidance(slug) if holder_auth else ""

    # FastMCP exposes instructions as a read-only property backed by
    # _mcp_server.instructions. Write through the internal server object.
    try:
        current = str(mcp.instructions or "")
        if connecting:
            current = _after_opening(current, connecting)
        mcp._mcp_server.instructions = current + _DPYC_AGENT_GUIDANCE
    except AttributeError:
        logger.debug("Could not append DPYC agent guidance to MCP instructions")
