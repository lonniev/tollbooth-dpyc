"""Field-level credential tools: set, remove or list ONE stored secret at a time.

The Secure Courier (:mod:`tollbooth.tools.courier`) delivers a whole credential
bundle; these change a single field of a patron's or the operator's vaulted
credentials without restating the rest. Every write needs the connection to
prove the npub it touches, and no tool ever echoes a value back.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tollbooth.runtime import OperatorRuntime


def register(mcp: Any, rt: OperatorRuntime, tool: Callable[[Callable[..., Any]], Any]) -> None:
    """Register the field-level credential tools for patrons and the operator."""

    @tool
    async def update_patron_credential(
        npub: str, field: str, value: str,
    ) -> dict[str, Any]:
        """Add or update a single patron credential field.

        Merges into existing stored credentials without affecting
        other fields. Useful for setting an account identifier
        after OAuth, changing a default brain, etc. Free. Proof of
        npub ownership is required — this is a write to the patron's
        sensitive credential vault.

        Args:
            npub: The patron's Nostr public key (npub1...).
            field: The credential field name to set.
            value: The value to store.
        """
        if err := await rt.require_caller_proof(npub):
            return err
        if not field:
            return {"success": False, "error": "field is required."}
        if not value:
            return {"success": False, "error": "value is required."}
        try:
            ok = await rt.update_patron_credential(npub, field, value)
            if ok:
                return {
                    "success": True,
                    "message": f"Field '{field}' updated.",
                }
            return {"success": False, "error": "No credential service configured."}
        except Exception as e:  # noqa: BLE001
            return {"success": False, "error": str(e)}

    @tool
    async def update_operator_credential(
        field: str, value: str,
    ) -> dict[str, Any]:
        """Add or update a single operator secret field.

        Merges into the operator's stored credentials without touching the
        others — the field-level counterpart to re-delivering the whole
        bundle over Secure Courier. Use it to rotate one secret (a reissued
        ``btcpay_api_key``, say) without restating the six you did not
        change, where any field omitted from a courier reply is destroyed.

        The value is never echoed back. RESTRICTED to the operator —
        the connection must prove the operator's npub.

        Args:
            field: The operator credential field to set. Must be declared
                in the operator's credential template.
            value: The value to store.
        """
        npub = rt.operator_npub()
        if not npub:
            return {"success": False, "error": "No operator identity configured."}
        if err := await rt.require_caller_proof(npub):
            return err
        if not field:
            return {"success": False, "error": "field is required."}
        if not value:
            return {"success": False, "error": "value is required."}
        template = rt._courier_operator_template()
        known = set(getattr(template, "fields", {}) or {})
        if known and field not in known:
            # A typo would otherwise write an orphan key into the vault that
            # nothing reads and onboarding never reports as missing.
            return {
                "success": False,
                "error": f"Unknown operator credential field '{field}'.",
                "known_fields": sorted(known),
            }
        try:
            ok = await rt.update_operator_credential(field, value)
        except Exception as e:  # noqa: BLE001
            return {"success": False, "error": str(e)}
        if ok:
            return {"success": True, "message": f"Operator field '{field}' updated."}
        return {
            "success": False,
            "error": "Operator credential service unconfigured, or the vault "
                     "could not be read — refusing to merge into an unread blob.",
        }

    @tool
    async def delete_patron_credential(
        npub: str, field: str,
    ) -> dict[str, Any]:
        """Remove a single patron credential field.

        Deletes one field from stored credentials without affecting
        other fields. Free. Proof of npub ownership is required —
        this is a write to the patron's sensitive credential vault.

        Args:
            npub: The patron's Nostr public key (npub1...).
            field: The credential field name to remove.
        """
        if err := await rt.require_caller_proof(npub):
            return err
        if not field:
            return {"success": False, "error": "field is required."}
        try:
            ok = await rt.delete_patron_credential(npub, field)
            if ok:
                return {
                    "success": True,
                    "message": f"Field '{field}' removed.",
                }
            return {"success": False, "error": "No credential service configured."}
        except Exception as e:  # noqa: BLE001
            return {"success": False, "error": str(e)}

    @tool
    async def delete_operator_credential(
        field: str,
    ) -> dict[str, Any]:
        """Remove a single operator secret field.

        Deletes one key from the operator's encrypted credential blob without
        touching the others — the field-level counterpart to
        ``forget_credentials``, which wipes the whole row. Use it to retire a
        leftover after an SDK cutover (a Prefect key after Modal, or a stored
        but untemplated orphan like ``anthropic_api_key``) without taking the
        operator down for a full re-delivery.

        Stored-but-untemplated fields are first-class: the delete is keyed on
        what is vaulted, not on what the current template declares. Idempotent
        — already-absent fields report ``removed: false`` without rewriting
        the vault. RESTRICTED to the operator — the connection must
        prove the operator's npub.
        A deletion is as destructive as a write.

        Args:
            field: The operator credential field to remove (templated or not).
        """
        npub = rt.operator_npub()
        if not npub:
            return {"success": False, "error": "No operator identity configured."}
        if err := await rt.require_caller_proof(npub):
            return err
        if not field:
            return {"success": False, "error": "field is required."}
        try:
            ok, removed = await rt.delete_operator_credential(field)
        except Exception as e:  # noqa: BLE001
            return {"success": False, "error": str(e)}
        if ok:
            return {
                "success": True,
                "field": field,
                "removed": removed,
                "removed_fields": [field] if removed else [],
                "message": (
                    f"Operator field '{field}' removed."
                    if removed
                    else f"Operator field '{field}' was already absent."
                ),
            }
        return {
            "success": False,
            "field": field,
            "removed": False,
            "removed_fields": [],
            "error": "Operator credential service unconfigured, or the vault "
                     "could not be read — refusing to rewrite an unread blob.",
        }

    @tool
    async def get_patron_credential_fields(
        npub: str,
    ) -> dict[str, Any]:
        """List stored patron credential field names (not values).

        Returns the names of fields stored for a patron, plus each
        field's ``delivered_at`` ISO-8601 timestamp when known (null
        for secrets vaulted before timestamps were recorded). Values
        are never exposed — use this to verify which fields are
        configured and how old each one is. Free. Proof of npub
        ownership is required: the list of configured fields is itself
        sensitive (reveals which integrations a patron has set up).

        Args:
            npub: The patron's Nostr public key (npub1...).
        """
        if err := await rt.require_caller_proof(npub):
            return err
        try:
            details = await rt.list_patron_credential_field_details(npub)
            fields = [d["field"] for d in details]
            delivered_at = {
                d["field"]: d["delivered_at"] for d in details
            }
            return {
                "success": True,
                "fields": fields,
                "delivered_at": delivered_at,
                "count": len(fields),
            }
        except Exception as e:  # noqa: BLE001
            return {"success": False, "error": str(e)}
