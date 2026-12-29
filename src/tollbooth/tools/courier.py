"""Secure Courier credential tool bodies (audit M2.1g Phase 2).

Extracted verbatim from the courier closures in register_standard_tools. These
orchestrate the Secure Courier (rt.courier()) — the relay drain itself lives in
courier.receive / open_channel / forget. §2-sensitive credential flow, so the
move is behavior-preserving: the only closure variables that became parameters
are ``service_name`` / ``slug`` (used in receive_credentials' rejection DM).
Behavior is pinned by tests/test_courier_tools_characterization.py and the
credential-no-echo (S1) regression test. ``register`` (at the bottom) puts
the courier tools on the wire around these bodies.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from tollbooth.nostr_credentials import CourierChannelBusy
from tollbooth.tool_identity import capability_uuid

if TYPE_CHECKING:
    from tollbooth.runtime import OperatorRuntime

logger = logging.getLogger(__name__)


async def request_credential_channel_tool(
    rt: Any, sender_npub: str, service: str,
) -> dict[str, Any]:
    """Open a Secure Courier channel and send the operator credential template."""
    if not sender_npub:
        return {
            "success": False,
            "error": "sender_npub is required.",
        }
    if not service:
        return {
            "success": False,
            "error": (
                "service is required. Use the credential_service "
                "from get_operator_onboarding_status or get_patron_onboarding_status. Available: "
                + ", ".join(
                    s for s in [
                        rt.operator_credential_service,
                        rt.patron_credential_service,
                    ] if s
                )
            ),
        }
    credential_services = [
        s for s in (rt.operator_credential_service, rt.patron_credential_service) if s
    ]
    if service not in credential_services:
        # The npub_ownership proof channel is opened only by request_npub_proof,
        # which binds it to the holder that asked. Opening it here let anyone
        # replace a patron's pending proof.
        return {
            "success": False,
            "error": (
                f"Unknown service {service!r}. Available: "
                + ", ".join(credential_services)
            ),
        }
    courier = await rt.courier()
    if courier is None:
        return {"success": False, "error": "Secure Courier not configured."}
    try:
        return await courier.open_channel(
            service,
            greeting=rt._operator_credential_greeting,
            recipient_npub=sender_npub,
        )
    except CourierChannelBusy as busy:
        return busy.to_response()
    except Exception as e:  # noqa: BLE001
        return {"success": False, "error": str(e)}


async def receive_credentials_tool(
    rt: Any,
    sender_npub: str,
    service: str,
    nonce: str,
    *,
    service_name: str,
    slug: str,
) -> dict[str, Any]:
    """Pick up operator credentials (nonce drain) + validate."""
    if not sender_npub:
        return {
            "success": False,
            "error": "sender_npub is required.",
        }
    # Bound untrusted string args before any parsing. A nonce is a short
    # phrase; anything larger is an adversarial payload from AI tool input.
    if len(nonce or "") > 1024:
        return {
            "success": False,
            "error": "Argument too large.",
        }
    if not service:
        return {
            "success": False,
            "error": (
                "service is required. Use the same service from "
                "request_credential_channel. Available: "
                + ", ".join(
                    s for s in [
                        rt.operator_credential_service,
                        rt.patron_credential_service,
                    ] if s
                )
            ),
        }
    if not nonce:
        from tollbooth.constants import ErrorCode as _EC
        return {
            "success": False,
            "error_code": _EC.NONCE_MISSING,
            "error": (
                "nonce is required — pass the session phrase returned by "
                "request_credential_channel."
            ),
        }
    courier = await rt.courier()
    if courier is None:
        return {"success": False, "error": "Secure Courier not configured."}
    try:
        result = await courier.receive(
            sender_npub, service=service, nonce=nonce,
        )
        result.pop("credentials", None)

        # Validate credentials via operator callback before accepting.
        # The courier strips credentials from the result for security,
        # so reload them from the vault where they were just stored.
        #
        # Merge-on-receive: a partial delivery (one secret of several) leaves
        # the merged set incomplete on purpose. Only run the operator's
        # validator once EVERY required field is present — otherwise an
        # incomplete-but-valid interim state would be flagged "missing X" and
        # the freshly-stored secret wiped. Completeness/readiness is gated
        # separately by session_status; the validator catches malformed VALUES,
        # which is only meaningful on the complete set.
        fields = rt._operator_credential_template.fields if rt._operator_credential_template else {}
        required = [n for n, s in fields.items() if s.required]
        if result.get("success") and service == rt.operator_credential_service and rt._credential_validator:
            try:
                creds = await rt.load_credentials(list(fields.keys()))
            except Exception:  # noqa: BLE001
                creds = {}
            complete = all(str(creds.get(n, "")).strip() for n in required)
            errors = rt._credential_validator(creds) if complete else []
            if errors:
                # Reject: forget the bad creds
                try:
                    vault = courier._exchange._credential_vault
                    if vault:
                        await vault.store_credentials(service, rt.operator_npub(), "")
                except Exception:
                    logger.debug(
                        "best-effort forget of rejected credentials failed",
                        exc_info=True,
                    )
                try:
                    rt.invalidate_credential_dependent_caches()
                except Exception:  # never fail a receive over this
                    logger.debug(
                        "credential-dependent cache invalidation failed",
                        exc_info=True,
                    )
                # DM the sender about the problem
                rejection_msg = (
                    "Credential rejection from " + (service_name or slug) + ":\n\n"
                    + "\n".join(f"  - {e}" for e in errors)
                    + "\n\nPlease correct and resend."
                )
                try:
                    await courier.send(
                        recipient_npub=sender_npub,
                        message=rejection_msg,
                    )
                    result["rejection_dm_sent"] = True
                except Exception:
                    logger.debug("rejection DM send failed", exc_info=True)
                return {
                    "success": False,
                    "validation_errors": errors,
                    "error": "Credentials received but failed validation: " + "; ".join(errors),
                    "message": "A rejection DM has been sent. Please correct and resend.",
                }
            rt._cashier = None
        # Operator secrets just changed, so anything built FROM them is stale.
        # The cashier is dropped above; the async executor needs the same
        # treatment and did not get it — it caches both its resolution and the
        # API key it was constructed with, so a delivered or rotated
        # long-runner credential had no effect until the container was
        # replaced. Runs on every successful operator receive, not only the
        # validated path, because a partial delivery of just the long-runner
        # secrets is exactly the case that needs it.
        if result.get("success") and service == rt.operator_credential_service:
            try:
                rt.invalidate_async_executor()
            except Exception:  # never fail a receive over this
                logger.debug("async-executor invalidation failed", exc_info=True)
            try:
                rt.invalidate_credential_dependent_caches()
            except Exception:  # never fail a receive over this
                logger.debug(
                    "credential-dependent cache invalidation failed",
                    exc_info=True,
                )
        return result
    except Exception as e:  # noqa: BLE001
        return {"success": False, "error": str(e)}


async def forget_credentials_tool(
    rt: Any, service: str, npub: str,
) -> dict[str, Any]:
    """Delete vaulted credentials for (service, npub); proof of ownership required."""
    if not service:
        return {
            "success": False,
            "error": (
                "service is required. Available: "
                + ", ".join(
                    s for s in [
                        rt.operator_credential_service,
                        rt.patron_credential_service,
                    ] if s
                )
            ),
        }
    if err := await rt.require_caller_proof(npub):
        return err
    target_npub = npub
    if getattr(rt, "group_policy", None) is not None or getattr(rt, "team_policy", None) is not None:
        try:
            from tollbooth.tools.teams import teams_blocking_forget
            blocked = await teams_blocking_forget(rt, rt.resolve_npub(target_npub))
        except Exception:
            logger.warning("owned teams not read on forget", exc_info=True)
            blocked = []
        if blocked:
            return {
                "success": False,
                "error": (
                    "Hand each owned team to another member with transfer_team "
                    "before forgetting credentials: " + ", ".join(blocked)
                ),
                "teams_need_transfer": blocked,
            }
    courier = await rt.courier()
    if courier is None:
        return {"success": False, "error": "Secure Courier not configured."}
    try:
        result = await courier.forget(target_npub, service)
        if service == rt.operator_credential_service:
            rt._cashier = None
            if result.get("success"):
                try:
                    rt.invalidate_credential_dependent_caches()
                except Exception:  # never fail a forget over this
                    logger.debug(
                        "credential-dependent cache invalidation failed",
                        exc_info=True,
                    )
        # Forgetting a patron revokes every proof grant issued to them: the
        # watermark refuses any grant minted up to now. The vault write is
        # authoritative — say so if it did not take, never pretend it did.
        if result.get("success"):
            try:
                await (await rt.proof_grant_revocations()).revoke_all(target_npub)
                result["proof_grants_revoked"] = True
            except Exception as exc:  # noqa: BLE001
                logger.warning("proof-grant revocation on forget failed: %s", exc)
                result["proof_grants_revoked"] = False
                result["proof_grant_revocation_error"] = (
                    "Credentials were forgotten, but the revocation of proof "
                    "grants could not be persisted; call forget_credentials "
                    "again once the persistence layer answers."
                )
        # A proof challenge still open would let a reply already sent mint a
        # new grant; close them too. The watermark refuses that grant as well.
        if result.get("success"):
            from tollbooth.tools.proof import close_proof_channels
            try:
                await close_proof_channels(courier._exchange, target_npub)
            except Exception:
                logger.warning("open proof challenge not closed on forget", exc_info=True)
        # A patron who forgets their credentials here forgets their settings
        # too: properties are theirs, kept by npub. The operator's own are not
        # a patron's, and stay.
        if result.get("success") and service != rt.operator_credential_service:
            try:
                result["properties_cleared"] = await (await rt.property_store()).clear(target_npub)
            except Exception as exc:  # noqa: BLE001
                logger.warning("properties not cleared on forget: %s", exc)
        # The watermark refuses the patron's peer grants too; dropping them is
        # housekeeping, so a failure here changes no answer.
        if result.get("proof_grants_revoked"):
            try:
                await (await rt.peer_grant_store()).remove_all(target_npub)
            except Exception:
                logger.warning("peer grants not dropped on forget", exc_info=True)
        # Membership envelopes minted before the watermark no longer verify;
        # dropping the rows is housekeeping, same as peer grants. An owner
        # who still shares a team with someone else must transfer first.
        if result.get("proof_grants_revoked") and (
            getattr(rt, "group_policy", None) is not None or getattr(rt, "team_policy", None) is not None
        ):
            try:
                await (await rt.group_store()).drop_npub(target_npub)
            except Exception:
                logger.warning("team memberships not dropped on forget", exc_info=True)
        # The watermark already refuses every held grant; dropping them from
        # the wallets is housekeeping, so a failure here changes no answer.
        if result.get("proof_grants_revoked") and rt.holder_auth_enabled:
            try:
                await (await rt.holder_store()).release(target_npub)
            except Exception:
                logger.debug("wallet release on forget failed", exc_info=True)
        # Fire on_forget callback so operators can clear caches
        if rt._on_forget and result.get("success"):
            try:
                rt._on_forget(service, target_npub)
            except Exception:
                logger.warning(
                    "on_forget callback failed for service %s", service, exc_info=True,
                )
        return result
    except Exception as e:  # noqa: BLE001
        return {"success": False, "error": str(e)}


async def request_patron_credentials_tool(
    rt: Any, sender_npub: str,
) -> dict[str, Any]:
    """Open a Secure Courier channel for patron credential delivery."""
    if not sender_npub:
        return {"success": False, "error": "sender_npub is required."}
    courier = await rt.courier()
    if courier is None:
        return {"success": False, "error": "Secure Courier not configured."}
    try:
        return await courier.open_channel(
            rt.patron_credential_service,
            greeting=rt._patron_credential_greeting,
            recipient_npub=sender_npub,
        )
    except CourierChannelBusy as busy:
        return busy.to_response()
    except Exception as e:  # noqa: BLE001
        return {"success": False, "error": str(e)}


async def receive_patron_credentials_tool(
    rt: Any, sender_npub: str, nonce: str,
) -> dict[str, Any]:
    """Pick up patron credentials (nonce drain)."""
    if not sender_npub:
        return {"success": False, "error": "sender_npub is required."}
    if not nonce:
        from tollbooth.constants import ErrorCode as _EC
        return {
            "success": False,
            "error_code": _EC.NONCE_MISSING,
            "error": (
                "nonce is required — pass the session phrase returned "
                "by request_patron_credentials."
            ),
        }
    courier = await rt.courier()
    if courier is None:
        return {"success": False, "error": "Secure Courier not configured."}
    try:
        service = rt.patron_credential_service
        result = await courier.receive(
            sender_npub, service, nonce=nonce,
            request_tool="request_patron_credentials",
        )
        result.pop("credentials", None)
        return result
    except Exception as e:  # noqa: BLE001
        return {"success": False, "error": str(e)}


def register(
    mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any], *, slug: str, service_name: str,
) -> None:
    """Register the Secure Courier tools; the patron pair only when ``rt`` has a patron credential template."""

    @tool
    async def request_credential_channel(
        sender_npub: str = "",
        service: str = "",
    ) -> dict[str, Any]:
        """Open a Secure Courier channel for credential delivery.

        This is the CREDENTIAL-DELIVERY flow — use it to hand over a service
        secret (API keys, tokens). To merely prove you control an npub (the
        usual answer to a ``proof_required`` error), use ``request_npub_proof``
        instead. Note: dynamic/OAuth2 services (e.g. Schwab) need NO couriered
        secret — check ``service_status`` first.

        Sends a welcome DM with a credential template. The recipient
        must read the DM in their Nostr client, fill in the fields,
        and reply manually. **This is a human-in-the-loop flow.**

        After calling this tool, STOP and tell the user what to do.
        Wait for the user to confirm they have replied before calling
        ``receive_credentials``. Do NOT poll or retry — each
        ``receive_credentials`` call destructively drains the relay
        mailbox.

        Args:
            sender_npub: Required. The npub to send the template to.
            service: Required. The credential service name (e.g.,
                from get_operator_onboarding_status or get_patron_onboarding_status).
        Free.
        """
        return await request_credential_channel_tool(rt, sender_npub, service)

    @tool
    async def receive_credentials(
        sender_npub: str = "",
        service: str = "",
        nonce: str = "",
    ) -> dict[str, Any]:
        """Pick up credentials from the Secure Courier.

        Completes the CREDENTIAL-DELIVERY flow (the ownership-proof
        counterpart is ``receive_npub_proof``).

        **Call this only after the user confirms they have replied.**
        Deterministic, one-shot retrieval: name the response you want with
        ``(sender_npub, service, nonce)`` and the tool drains ONLY the
        rendezvous relay that channel was pinned to. Every popped DM with the
        wrong session phrase is deleted and its sender is NACK'd; the first DM
        with the matching phrase is accepted (ACK'd) and the scan stops. If
        none match, the queue is drained and a ``courier_not_found`` result is
        returned. Do NOT poll, loop, or retry.

        On success, the payment processor client is reinitialized from the
        new credentials — no server restart needed.

        Args:
            sender_npub: Required. The npub that sent the credentials.
            service: Required. The credential service name (must match
                the service used in request_credential_channel).
            nonce: Required. The session phrase request_credential_channel
                returned (and the welcome DM shows); it names the reply to
                collect.
        Free.
        """
        return await receive_credentials_tool(
            rt, sender_npub, service, nonce,
            service_name=service_name, slug=slug,
        )

    @tool
    async def forget_credentials(
        service: str,
        npub: str,
    ) -> dict[str, Any]:
        """Delete vaulted credentials for a specific service and npub.

        For operator credentials, pass the operator's own npub. For patron
        credentials, pass the patron's npub. Always requires proof of
        npub ownership — a deletion is as destructive as a write.

        Args:
            service: The credential service to forget.
            npub: The Nostr public key (npub1...) whose credentials to forget.
        Free.
        """
        return await forget_credentials_tool(rt, service, npub)

    # -- Patron credential tools (only if patron template is set) ------

    if rt._patron_credential_template is not None:
        @tool
        async def request_patron_credentials(
            sender_npub: str = "",
        ) -> dict[str, Any]:
            """Open a Secure Courier channel for patron credential delivery.

            Sends a welcome DM with a credential template to the patron.
            Free.

            Args:
                sender_npub: The patron's Nostr public key (npub1...); the
                    welcome DM goes to this npub.
            """
            return await request_patron_credentials_tool(rt, sender_npub)

        @tool
        async def receive_patron_credentials(
            sender_npub: str = "",
            nonce: str = "",
        ) -> dict[str, Any]:
            """Pick up patron credentials from the Secure Courier.

            Deterministic, one-shot retrieval: name the response with
            ``(sender_npub, nonce)`` and the tool drains ONLY the pinned
            rendezvous relay for that channel, stopping at the matching DM.
            Do NOT poll or retry.
            Free.

            Args:
                sender_npub: The patron's Nostr public key (npub1...) that sent
                    the credential reply.
                nonce: The session phrase from the welcome DM; it names
                    the reply to collect.
            """
            return await receive_patron_credentials_tool(
                rt, sender_npub, nonce,
            )

    # Prune registry entries for conditionally-skipped tools so they
    # don't appear in the pricing model or mismatch detection.
    if rt._patron_credential_template is None:
        for cap in ("request_patron_credentials", "receive_patron_credentials"):
            rt._tool_registry.pop(capability_uuid(cap), None)
