"""Tool identity layer — explicit UUIDs that survive renames.

Each tool's identity is a UUID string that the operator picks once at
tool birth and never changes. UUIDs are treated as opaque by the wheel:
not parsed, not derived from any other string. The pricing model in
Neon references these UUIDs as primary keys.

What this enables:
    The operator can rename a function (``def get_thought_by_name`` →
    ``def lookup_node``), rebrand a slug (``brain`` → ``personal-brain``),
    or change a display label — the UUID stays. Pricing-model rows
    never orphan from refactoring.

Historical note:
    Prior versions derived ``tool_id`` from ``capability_uuid(string)``
    where ``string`` was an in-code capability label. Renaming that
    label changed the UUID and orphaned every pricing-model row keyed
    by the old UUID. The fix is to declare UUIDs as frozen constants.
    ``capability_uuid()`` remains in this module as a one-time helper
    operators can call at the REPL to generate an initial UUID seed
    from a name they like — but the wheel itself never calls it.

Code declares tool_id + category + intent. Neon owns the economics.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

# Fixed namespace for UUID v5 generation — never change this.
DPYC_NAMESPACE = uuid.UUID("d9a3f1c7-4e2b-4a8f-b6d5-1c3e7f9a2b4d")


def capability_uuid(capability: str) -> str:
    """One-time UUID seed helper. NOT called at runtime by the wheel.

    Operators can use this at the REPL to generate a starting UUID from
    a name they like, then paste the result into their ToolIdentity
    declaration. After that, the UUID is opaque — renaming ``capability``
    in the source doesn't change ``tool_id``.

    For brand-new tools with no historical UUID, ``uuid.uuid4()`` is
    equally fine.
    """
    return str(uuid.uuid5(DPYC_NAMESPACE, capability))


@dataclass(frozen=True)
class ToolBehavior:
    """What calling a tool does to the world — MCP's tool annotations.

    An agent reads these to decide how carefully to call a tool: whether it
    only reads, whether a repeat call is harmless, whether it deletes or
    overwrites, and whether it reaches past this operator's own store (Nostr
    relays, Lightning, GitHub, an upstream API). Billing is not a behaviour:
    a paid read is still a read.

    Attributes:
        read_only: Changes nothing anywhere.
        destructive: May delete or overwrite something that existed before.
        idempotent: Calling again with the same arguments changes nothing more.
        open_world: Reaches systems beyond this operator's own store.
    """

    read_only: bool
    destructive: bool
    idempotent: bool
    open_world: bool

    def annotations(self) -> dict[str, bool]:
        """The MCP ``ToolAnnotations`` hints for this behaviour."""
        return {
            "readOnlyHint": self.read_only,
            "destructiveHint": self.destructive,
            "idempotentHint": self.idempotent,
            "openWorldHint": self.open_world,
        }


# The behaviours DPYC tools share, named for what they do.
READS = ToolBehavior(read_only=True, destructive=False, idempotent=True, open_world=False)
READS_REMOTE = ToolBehavior(read_only=True, destructive=False, idempotent=True, open_world=True)
WRITES = ToolBehavior(read_only=False, destructive=False, idempotent=True, open_world=False)
WRITES_REMOTE = ToolBehavior(read_only=False, destructive=False, idempotent=True, open_world=True)
CREATES = ToolBehavior(read_only=False, destructive=False, idempotent=False, open_world=False)
CREATES_REMOTE = ToolBehavior(read_only=False, destructive=False, idempotent=False, open_world=True)
REPLACES = ToolBehavior(read_only=False, destructive=True, idempotent=True, open_world=False)
REPLACES_REMOTE = ToolBehavior(read_only=False, destructive=True, idempotent=True, open_world=True)
DELETES = ToolBehavior(read_only=False, destructive=True, idempotent=True, open_world=False)
DELETES_REMOTE = ToolBehavior(read_only=False, destructive=True, idempotent=True, open_world=True)
CONSUMES_REMOTE = ToolBehavior(read_only=False, destructive=True, idempotent=False, open_world=True)
"""Reads messages from relays and drains them — a second call finds nothing."""


@dataclass(frozen=True)
class ToolIdentity:
    """Declares what a tool IS — not what it costs.

    Attributes:
        tool_id: Opaque, frozen UUID string. Author picks once at tool
            birth (via ``capability_uuid("...")`` or ``uuid.uuid4()``)
            and never changes. The wheel treats this as ``str`` and
            does not parse it. Renaming any other field never changes
            the identity.
        capability: Human-readable short label (e.g. ``"check_balance"``).
            Used for display only — NOT for UUID derivation. Safe to
            rename. Defaults to empty.
        category: Access/billing category.
            ``"free"`` and ``"restricted"`` are gated by the runtime
            without consulting Neon. All others (``"read"``, ``"write"``,
            ``"heavy"``, etc.) require a price entry in Neon.
        intent: Human-readable purpose.
        title: The tool's display name in plain words (``"Check balance"``).
        behavior: What calling the tool does — see :class:`ToolBehavior`.
        mcp_name: Full namespace-scoped MCP tool name
            (e.g. ``"taxsort_check_balance"``). Set during
            ``register_standard_tools`` when the slug is known.
            This is the display name used everywhere outside the
            server process.
    """

    tool_id: str
    category: str  # "free" | "read" | "write" | "heavy" | "restricted"
    intent: str
    title: str
    behavior: ToolBehavior
    capability: str = ""
    mcp_name: str = ""

    # Pricing hints — seed defaults for _build_initial_pricing_model.
    # Neon pricing model is the runtime source of truth.
    pricing_hint_type: str = "flat"    # "flat" | "percent"
    pricing_hint_value: int = 0        # flat sats or percent rate
    pricing_hint_param: str = ""       # kwarg name for percent base (e.g. "amount_sats")
    pricing_hint_min: int = 0          # floor in sats
    # Categorical-multiplier hint for tools whose price scales by enum-
    # valued kwargs (e.g. Optionality's deal_scenario: ``difficulty`` ×
    # ``mode``). Shape: ``(("difficulty", (("apprentice", 1.0), …)), …)``.
    # Frozen tuple form keeps the dataclass hashable.
    pricing_hint_multipliers: tuple[tuple[str, tuple[tuple[str, float], ...]], ...] = ()

    @property
    def display_name(self) -> str:
        """The human-visible tool name — always the full MCP name."""
        return self.mcp_name or self.capability or self.tool_id


# ======================================================================
# Standard identities for all wheel-provided tools.
#
# Keyed by UUID (tool_id). Every operator inherits these via the wheel.
# ======================================================================

# Frozen UUIDs for every wheel-provided standard tool. These values
# were derived from `capability_uuid("<capability>")` at the time of
# this refactor, then pinned as constants. They MUST NOT be regenerated
# from any string going forward — operators' pricing-model rows in Neon
# reference these UUIDs as primary keys.

# Credit tools
CHECK_BALANCE_UUID                   = "f09d5935-e58d-52a6-a5d3-ff82794ec7fb"
PURCHASE_CREDITS_UUID                = "969d9474-1336-578a-ae57-fc7da2376bf9"
CHECK_PAYMENT_UUID                   = "3153ee9a-75fc-5ade-9438-6b6ec6aff87e"
RESTORE_CREDITS_UUID                 = "b6ecce2e-e465-5f3e-a900-0d830e13d583"
ACCOUNT_STATEMENT_UUID               = "c72d17a3-7938-57ab-aa4c-32cc760bcf8f"
ACCOUNT_STATEMENT_INFOGRAPHIC_UUID   = "a864c193-a360-5621-b2b6-80694ea5cf2c"

# Service status
SERVICE_STATUS_UUID                  = "20a7c4aa-1e30-5b2e-b6e9-083524d9b324"

# Onboarding
GET_OPERATOR_ONBOARDING_STATUS_UUID  = "3d2324db-146e-5322-8cb6-a72dcac06286"
GET_PATRON_ONBOARDING_STATUS_UUID    = "cf068462-ee01-54f3-b0ab-a8289a2b64e8"
SESSION_STATUS_UUID                  = "5580628c-81c1-582e-9977-406d25b7b972"

# Secure Courier
REQUEST_CREDENTIAL_CHANNEL_UUID      = "e9fda3d1-998d-5317-88e8-86b8d29ff826"
RECEIVE_CREDENTIALS_UUID             = "20c06e15-ab91-569e-99f1-c9b2b7d80816"
FORGET_CREDENTIALS_UUID              = "4c0d5cbb-0ce2-5382-9104-969642a2a9e4"
REQUEST_PATRON_CREDENTIALS_UUID      = "0048005c-ccd5-5d71-a36c-2f5dca126cef"
RECEIVE_PATRON_CREDENTIALS_UUID      = "c2ff1869-c70b-53ef-bc16-d2f36744c76b"

# OAuth2 (conditional)
BEGIN_OAUTH_UUID                     = "f9a51b5a-e557-5345-a8cc-3df7355d51bd"
CHECK_OAUTH_STATUS_UUID              = "25acf3be-327d-53c1-94f1-c704d5354a96"

# Npub ownership proof
REQUEST_NPUB_PROOF_UUID              = "dbd9e8fb-d5f6-5015-8345-1c36229e420c"
RECEIVE_NPUB_PROOF_UUID              = "922ad409-7d07-5cb3-9f66-a6c4eecc24a1"
CHECK_PROOF_STATUS_UUID              = "4a41f606-b1cf-5ca2-8e56-74daebc092fb"

# Peer grants: a patron lets another npub see their account and pay for them
REQUEST_PEER_GRANT_UUID              = "f17327d7-ebd9-5aa9-9d48-ff6e09b2f23d"
RECEIVE_PEER_GRANT_UUID              = "5ba38ae5-7ab2-564c-9bb3-c0ff1a07b602"
LIST_PEER_GRANTS_UUID                = "1f527646-da88-51dc-89e5-06264d6c1eec"
REVOKE_PEER_GRANT_UUID               = "acea8098-4919-53cf-8896-fc100d7fd7d2"
LIST_ACTIVE_GRANTS_UUID              = "f082d784-cc44-57f8-9965-e9bcf476bce0"
REVOKE_HOLDER_GRANTS_UUID            = "4f65c1da-5fb1-52de-9ceb-5f2b8fb9c164"
REVOKE_PEER_GRANTS_UUID              = "47e92c6d-4517-5558-9d03-2f693684fad5"

# Groups: opt-in. Registered only when OperatorRuntime.group_policy is set.
CREATE_GROUP_UUID                    = "be5e10e7-cbab-5c7f-80b6-3b5a2763dbfd"
LIST_GROUPS_UUID                     = "ccaff2ed-b0bf-5ea4-9e50-566a263f1f45"
LIST_MY_GROUP_INVITES_UUID           = "06801e6d-8398-5d84-bd92-39176fbd0f08"
GET_GROUP_UUID                       = "d47293e6-04b0-5fee-b8e4-934a9c1a3992"
INVITE_GROUP_MEMBER_UUID             = "fe5f341d-c63c-5aa4-9a3b-bc6d85da103d"
ACCEPT_GROUP_INVITE_UUID             = "5d483a41-3a99-5e15-ae7e-074e012c8d57"
DECLINE_GROUP_INVITE_UUID            = "f29c5b4e-b4ea-5378-a197-b3ee244e76e8"
LEAVE_GROUP_UUID                     = "bb6f4e80-5948-5344-a751-3b63244b9254"
REMOVE_GROUP_MEMBER_UUID             = "296cda21-0396-51be-a059-010cb3c9075f"
LIST_GROUP_MEMBERS_UUID              = "addcf01d-9998-5945-81b9-b7417c469d84"
DISSOLVE_GROUP_UUID                  = "55114b25-06ee-5fcb-a635-5d26354b50e0"

# Teams: opt-in. Registered with the group aliases when a policy is set.
CREATE_TEAM_UUID                     = "848603ce-6c64-5067-a8db-aed679ec1d9c"
GET_TEAM_UUID                        = "2ad2e135-7783-5284-97da-24e78f56f98a"
LIST_TEAMS_UUID                      = "84b2999f-ac87-5d14-9e8e-90c352b26b4c"
INVITE_TEAM_MEMBER_UUID              = "7dbd1fb0-aab1-5e8d-9e79-913098e45687"
ACCEPT_TEAM_INVITE_UUID              = "c41d1502-f463-5e0e-9f4c-546c36bf054a"
DECLINE_TEAM_INVITE_UUID             = "6ab15203-03c4-5437-85c3-17e8e226c6fb"
LIST_MY_TEAM_INVITES_UUID            = "cef56002-3d62-5521-b7b0-99a13696d2af"
UPDATE_TEAM_MEMBER_UUID              = "98e3113b-9dce-5cb7-9af7-5bbfb999bb19"
LIST_TEAM_MEMBERS_UUID               = "8b3f5b64-e422-56bb-bf56-6b59d90bdcc7"
REMOVE_TEAM_MEMBER_UUID              = "cefbf918-45ce-51b7-9302-e649765f8c4f"
LEAVE_TEAM_UUID                      = "1d089814-e292-5741-b2f1-f793c459b887"
DISSOLVE_TEAM_UUID                   = "ab0d0fd4-1f0d-5fd6-a9e9-b901314cac4d"
TRANSFER_TEAM_UUID                   = "1a8baddd-f6bb-52a5-80fd-cb44e85401fb"
ADD_TEAM_CHECKER_UUID                = "ea60d2bf-f5c4-5788-85cf-90989e5ffb5e"
REMOVE_TEAM_CHECKER_UUID             = "c4a307ee-458f-5c7a-b2f0-3c4666534f4a"
LIST_TEAM_CHECKERS_UUID              = "f706f28d-d0fe-5ece-962a-f7fb37cac3dc"
CHECK_TEAM_MEMBER_UUID               = "be8bbb85-9b7f-5d7c-a0bf-b074d4179139"

# Oracle delegation
ORACLE_ABOUT_UUID                    = "0acf5be2-48de-56b1-a3c4-ff3e981f3e80"
ORACLE_GET_TAX_RATE_UUID             = "290f77f4-6a6c-5aa1-b2a9-382cb50dc687"
ORACLE_HOW_TO_JOIN_UUID              = "170bd982-daaa-52c1-be78-52100d6311a0"
ORACLE_LOOKUP_MEMBER_UUID            = "b1e75f58-24f1-5f8b-b52b-01e957aa1d61"
ORACLE_NETWORK_ADVISORY_UUID         = "d4d20c39-3582-53e4-812d-e7f49bdcd98a"
ORACLE_LIGHTNING_WALLETS_UUID        = "5e18f870-2a71-5c4e-a68b-8f272b2107c9"

# Authority delegation
CHECK_AUTHORITY_BALANCE_UUID         = "e5bfa0f5-772b-538e-809e-9e0f69d656d2"

# Pricing CRUD
GET_PRICING_MODEL_UUID               = "2be47909-70c7-5dcc-b0f4-50198c1f86bd"
SET_PRICING_MODEL_UUID               = "1b2449d0-521e-52b5-b087-eba0b9948889"
RESET_PRICING_MODEL_UUID             = "4735520b-e1e3-5d47-bb71-c26c394f50c1"
CHECK_PRICE_UUID                     = "f0e43654-5dd1-5a67-a8f7-59e2c168a9a2"
LIST_CONSTRAINT_TYPES_UUID           = "9855b0a8-f458-5e79-a0ca-207f142d7800"

# Introspection of canonical identities. Originally minted as a fresh v4
# literal so it would not collide with any historical capability_uuid
# derivation; that made it the sole v4 outlier in the network catalog
# (issues #174, #175). Corrected to the v5 capability_uuid scheme every other
# standard tool uses.
#
# The legacy value is KEPT and rewritten on pricing-model load via
# LEGACY_TOOL_ID_ALIASES. Without that alias an operator's stored row keyed on
# the old v4 stops matching any live tool, and Reconcile shows it as one
# spurious removal plus one spurious addition — noise in the very surface
# these issues exist to make trustworthy.
LIST_CANONICAL_IDENTITIES_LEGACY_UUID = "e7a9c2f6-1d4b-4c3e-8f7a-5b9d2c1e8f3a"
LIST_CANONICAL_IDENTITIES_UUID       = "cc0d5da7-aeb8-5aae-8e33-d998858ff722"

# Patron credential CRUD
UPDATE_PATRON_CREDENTIAL_UUID        = "e896e938-c9f1-5d76-9489-dc928ca907e5"
DELETE_PATRON_CREDENTIAL_UUID        = "daf3ffe7-f5a6-5e38-bf4f-b68580a66e45"
GET_PATRON_CREDENTIAL_FIELDS_UUID    = "16dac337-6482-5c55-9710-ca7aceaa02b6"
UPDATE_OPERATOR_CREDENTIAL_UUID      = "2e4d6f1b-5a89-527a-8324-4f7b7344e7e9"
DELETE_OPERATOR_CREDENTIAL_UUID      = "a752e8c2-314c-59f6-85ab-7995f2b1df13"

# Properties (tollbooth.properties)
GET_OPERATOR_PROPERTIES_UUID         = "09b852df-667b-549e-824e-9daa3691b807"
SET_OPERATOR_PROPERTY_UUID           = "95c90ae4-6b22-5b45-a9e5-43e9ba85e6b3"
GET_MY_PROPERTIES_UUID               = "0ea86533-d32e-5834-9e19-73511b61dcc3"
SET_MY_PROPERTY_UUID                 = "90b2cced-68a3-543b-8b86-173ce17d6508"

# Live standard tools that were on the wire without STANDARD_IDENTITIES rows
# (same Reconcile blind spot as a missing domain declaration — issue #175).
RESTORE_NEON_SCHEMA_UUID             = "dec2a287-e5f1-5b33-a4ca-2d04de4de0f1"
GET_NOSTR_PROFILE_UUID               = "47c8d865-647e-5136-9364-c6b8afc5ba8c"
PUBLISH_NOSTR_PROFILE_UUID           = "6a90b67e-5934-55aa-ab8a-ee594e01cfa0"

# Old tool_id → current tool_id. Applied when deserializing pricing-model
# rows so a deliberate identity correction does not orphan Neon economics.
LEGACY_TOOL_ID_ALIASES: dict[str, str] = {
    LIST_CANONICAL_IDENTITIES_LEGACY_UUID: LIST_CANONICAL_IDENTITIES_UUID,
}

# Coupon CRUD (wheel 0.41.0+)
MINT_COUPON_UUID                     = "b2f6a56c-6641-52ec-9e83-934a011dca4e"
LIST_COUPONS_UUID                    = "3e5c6e5c-6a49-5646-8d17-a6fff6c72e5b"
UPDATE_COUPON_UUID                   = "566cc15c-e449-5f18-8a71-35f4e7e2f62e"
DELETE_COUPON_UUID                   = "5b7656d5-bbd0-5c4a-af6d-7999c41f54bb"
REDEEM_COUPON_UUID                   = "359cdb8d-3e39-58ef-91b4-42f786891b1e"
LIST_MY_COUPONS_UUID                 = "6f41dfc6-9141-518c-84c9-07b0fdb3fa34"
FORGET_COUPON_UUID                   = "08fc1a2b-5924-5761-9f8d-bc334001776e"

# Operator adoption (deferred courtship) — operator-side
REQUEST_ADOPTION_UUID                = "26114c4d-eeb4-50dd-9dec-024fc7a76fda"
ADOPTION_STATUS_UUID                 = "4b966aa3-e1ca-5615-bb2b-33d600ac702d"

# Field reports — patron-filed GitHub issues on the operator's repo (wheel 0.64.0+)
REPORT_ISSUE_UUID                    = "49ade49c-884b-5085-8a5b-5e20eb12a8f6"

# Diagnostics
REQUEST_ECHO_UUID                    = "b1738058-aa8b-50a8-a8c3-10edeea9dd3c"

# Holder bearer — npubs proven into the calling connection's wallet
HELD_IDENTITIES_UUID                 = "15c0578e-17bc-5704-9bcc-a4c24b5155df"

# L402 payable top-up URL (tollbooth.tools.topup)
REQUEST_TOPUP_URL_UUID               = "d9317c37-60f9-500c-9249-5b055f780c2b"


_STANDARD_LIST: list[ToolIdentity] = [
    # -- Credit tools --
    ToolIdentity(tool_id=CHECK_BALANCE_UUID, capability="check_balance", category="free",
                 title="Check balance", behavior=READS,
                 intent="Check a patron's credit balance."),
    ToolIdentity(tool_id=PURCHASE_CREDITS_UUID, capability="purchase_credits", category="free",
                 title="Buy credits", behavior=CREATES_REMOTE,
                 intent="Buy credits via Bitcoin Lightning."),
    ToolIdentity(tool_id=CHECK_PAYMENT_UUID, capability="check_payment", category="free",
                 title="Check payment", behavior=WRITES_REMOTE,
                 intent="Check payment status of a Lightning invoice."),
    ToolIdentity(tool_id=REQUEST_TOPUP_URL_UUID, capability="request_topup_url", category="free",
                 title="Top-up URL", behavior=CREATES_REMOTE,
                 intent="Get an HTTPS URL that answers HTTP 402 with an L402 Lightning "
                        "challenge for a credit top-up."),
    ToolIdentity(tool_id=RESTORE_CREDITS_UUID, capability="restore_credits", category="restricted",
                 title="Restore credits", behavior=WRITES_REMOTE,
                 intent="Operator-only: credit a patron's ledger from a "
                        "BTCPay-settled invoice. Discretionary recovery for "
                        "support escalations and infrastructure incidents."),
    ToolIdentity(tool_id=ACCOUNT_STATEMENT_UUID, capability="account_statement", category="free",
                 title="Account statement", behavior=READS,
                 intent="Generate a patron's account statement."),
    ToolIdentity(tool_id=ACCOUNT_STATEMENT_INFOGRAPHIC_UUID, capability="account_statement_infographic", category="read",
                 title="Account statement infographic", behavior=READS,
                 intent="Generate a visual SVG infographic of account statement."),

    # -- Service status --
    ToolIdentity(tool_id=SERVICE_STATUS_UUID, capability="service_status", category="free",
                 title="Service status", behavior=READS,
                 intent="Check health and configuration of this service."),
    ToolIdentity(tool_id=REQUEST_ECHO_UUID, capability="request_echo", category="free",
                 title="Request echo", behavior=READS,
                 intent="Echo what the client sent with this request, values fingerprinted."),
    ToolIdentity(tool_id=HELD_IDENTITIES_UUID, capability="held_identities", category="free",
                 title="Held identities", behavior=READS,
                 intent="List the npubs proven into this connection, with their expiries."),

    # -- Onboarding --
    ToolIdentity(tool_id=GET_OPERATOR_ONBOARDING_STATUS_UUID, capability="get_operator_onboarding_status", category="free",
                 title="Operator onboarding status", behavior=READS,
                 intent="Report operator configuration readiness."),
    ToolIdentity(tool_id=GET_PATRON_ONBOARDING_STATUS_UUID, capability="get_patron_onboarding_status", category="free",
                 title="Patron onboarding status", behavior=READS,
                 intent="Report a patron's credential readiness."),
    ToolIdentity(tool_id=SESSION_STATUS_UUID, capability="session_status", category="free",
                 title="Session status", behavior=READS,
                 intent="Check operator lifecycle state and readiness."),

    # -- Secure Courier --
    ToolIdentity(tool_id=REQUEST_CREDENTIAL_CHANNEL_UUID, capability="request_credential_channel", category="free",
                 title="Open credential channel", behavior=CREATES_REMOTE,
                 intent="Open a Secure Courier channel for credential delivery."),
    ToolIdentity(tool_id=RECEIVE_CREDENTIALS_UUID, capability="receive_credentials", category="free",
                 title="Receive credentials", behavior=CONSUMES_REMOTE,
                 intent="Pick up credentials from the Secure Courier."),
    ToolIdentity(tool_id=FORGET_CREDENTIALS_UUID, capability="forget_credentials", category="free",
                 title="Forget credentials", behavior=DELETES,
                 intent="Delete vaulted credentials for a service."),
    ToolIdentity(tool_id=REQUEST_PATRON_CREDENTIALS_UUID, capability="request_patron_credentials", category="free",
                 title="Request patron credentials", behavior=CREATES_REMOTE,
                 intent="Open a Secure Courier channel for patron credentials."),
    ToolIdentity(tool_id=RECEIVE_PATRON_CREDENTIALS_UUID, capability="receive_patron_credentials", category="free",
                 title="Receive patron credentials", behavior=CONSUMES_REMOTE,
                 intent="Pick up patron credentials from the Secure Courier."),

    # -- OAuth2 (conditional — only if oauth_provider is configured) --
    ToolIdentity(tool_id=BEGIN_OAUTH_UUID, capability="begin_oauth", category="free",
                 title="Begin sign-in", behavior=CREATES_REMOTE,
                 intent="Start OAuth2 authorization flow."),
    ToolIdentity(tool_id=CHECK_OAUTH_STATUS_UUID, capability="check_oauth_status", category="free",
                 title="Check sign-in status", behavior=WRITES_REMOTE,
                 intent="Check OAuth2 authorization status."),

    # -- Npub ownership proof --
    ToolIdentity(tool_id=REQUEST_NPUB_PROOF_UUID, capability="request_npub_proof", category="free",
                 title="Request npub proof", behavior=CREATES_REMOTE,
                 intent="Request npub ownership proof from patron via DM."),
    ToolIdentity(tool_id=RECEIVE_NPUB_PROOF_UUID, capability="receive_npub_proof", category="free",
                 title="Receive npub proof", behavior=CONSUMES_REMOTE,
                 intent="Receive and cache npub ownership proof."),
    ToolIdentity(tool_id=CHECK_PROOF_STATUS_UUID, capability="check_proof_status", category="free",
                 title="Check proof status", behavior=READS,
                 intent="Read-only check of whether the connection proves an npub, and until when."),

    # -- Peer grants --
    ToolIdentity(tool_id=REQUEST_PEER_GRANT_UUID, capability="request_peer_grant", category="free",
                 title="Request peer grant", behavior=CREATES_REMOTE,
                 intent="Ask a patron by DM to let a peer npub see their account and pay for them."),
    ToolIdentity(tool_id=RECEIVE_PEER_GRANT_UUID, capability="receive_peer_grant", category="free",
                 title="Receive peer grant", behavior=CONSUMES_REMOTE,
                 intent="Collect the patron's signed approval and record the peer grant."),
    ToolIdentity(tool_id=LIST_PEER_GRANTS_UUID, capability="list_peer_grants", category="free",
                 title="List peer grants", behavior=READS,
                 intent="List the peers a patron lets see and fund their account, with expiry."),
    ToolIdentity(tool_id=REVOKE_PEER_GRANT_UUID, capability="revoke_peer_grant", category="free",
                 title="Revoke peer grant", behavior=DELETES,
                 intent="Withdraw one peer's grant to see and fund a patron's account."),
    ToolIdentity(tool_id=LIST_ACTIVE_GRANTS_UUID, capability="list_active_grants", category="free",
                 title="List active grants", behavior=READS,
                 intent="List a patron's live holder grants and peer grants, without tokens or envelopes."),
    ToolIdentity(tool_id=REVOKE_HOLDER_GRANTS_UUID, capability="revoke_holder_grants", category="free",
                 title="Revoke holder grants", behavior=DELETES_REMOTE,
                 intent="Revoke selected holder grants, or every holder grant, without wiping saved credentials."),
    ToolIdentity(tool_id=REVOKE_PEER_GRANTS_UUID, capability="revoke_peer_grants", category="free",
                 title="Revoke peer grants", behavior=DELETES,
                 intent="Revoke selected peer grants, or every peer grant, for a patron."),

    # -- Oracle delegation --
    # Wire-exposed under the operator's `_oracle_` namespace (e.g.
    # `optionality_oracle_about`). Routed through a separate free
    # decorator that bypasses pricing/gating entirely, so the price
    # here is informational only — the wheel does not consult it at
    # call time. Included in STANDARD_IDENTITIES anyway so the
    # initial pricing model is a complete inventory of what's exposed
    # (otherwise Studio's Reconcile keeps offering them as "new tools"
    # on every reset).
    ToolIdentity(tool_id=ORACLE_ABOUT_UUID, capability="oracle_about", category="free",
                 title="About DPYC", behavior=READS_REMOTE,
                 intent="Describe the DPYC ecosystem via the Oracle."),
    ToolIdentity(tool_id=ORACLE_GET_TAX_RATE_UUID, capability="oracle_get_tax_rate", category="free",
                 title="DPYC tax rate", behavior=READS_REMOTE,
                 intent="Get the current DPYC certification tax rate."),
    ToolIdentity(tool_id=ORACLE_HOW_TO_JOIN_UUID, capability="oracle_how_to_join", category="free",
                 title="How to join DPYC", behavior=READS_REMOTE,
                 intent="Get DPYC onboarding instructions from the Oracle."),
    ToolIdentity(tool_id=ORACLE_LOOKUP_MEMBER_UUID, capability="oracle_lookup_member", category="free",
                 title="Look up a DPYC member", behavior=READS_REMOTE,
                 intent="Look up a DPYC community member by npub."),
    ToolIdentity(tool_id=ORACLE_NETWORK_ADVISORY_UUID, capability="oracle_network_advisory", category="free",
                 title="Network advisories", behavior=READS_REMOTE,
                 intent="Get active network advisories from the Oracle."),
    ToolIdentity(tool_id=ORACLE_LIGHTNING_WALLETS_UUID, capability="oracle_lightning_wallets", category="free",
                 title="Lightning wallets", behavior=READS_REMOTE,
                 intent="List Lightning wallets a newcomer can install, with their store links."),

    # -- Authority delegation --
    ToolIdentity(tool_id=CHECK_AUTHORITY_BALANCE_UUID, capability="check_authority_balance", category="free",
                 title="Authority balance", behavior=READS_REMOTE,
                 intent="Check operator's tax balance at the Authority."),

    # -- Pricing CRUD --
    ToolIdentity(tool_id=GET_PRICING_MODEL_UUID, capability="get_pricing_model", category="free",
                 title="Pricing model", behavior=READS,
                 intent="Get the active pricing model."),
    ToolIdentity(tool_id=SET_PRICING_MODEL_UUID, capability="set_pricing_model", category="restricted",
                 title="Set pricing model", behavior=REPLACES,
                 intent="Set the active pricing model. Operator only."),
    ToolIdentity(tool_id=RESET_PRICING_MODEL_UUID, capability="reset_pricing_model", category="restricted",
                 title="Reset pricing model", behavior=DELETES,
                 intent="Delete all pricing models and re-initialize. Operator only."),
    ToolIdentity(tool_id=CHECK_PRICE_UUID, capability="check_price", category="free",
                 title="Check price", behavior=READS,
                 intent="Preview the effective cost of a tool call."),
    ToolIdentity(tool_id=LIST_CONSTRAINT_TYPES_UUID, capability="list_constraint_types", category="free",
                 title="Constraint types", behavior=READS,
                 intent="List available constraint types and parameter schemas."),
    ToolIdentity(tool_id=LIST_CANONICAL_IDENTITIES_UUID, capability="list_canonical_identities", category="free",
                 title="Tool identities", behavior=READS,
                 intent="Return the canonical (tool_id, mcp_name, category, intent) tuples for "
                        "every tool the running wheel exposes. Source of truth for Reconcile."),
    ToolIdentity(tool_id=RESTORE_NEON_SCHEMA_UUID, capability="restore_neon_schema", category="restricted",
                 title="Restore database schema", behavior=WRITES,
                 intent="Operator-only: re-run ensure_schema on every NeonVault this operator uses."),
    ToolIdentity(tool_id=GET_NOSTR_PROFILE_UUID, capability="get_nostr_profile", category="free",
                 title="Nostr profile", behavior=READS_REMOTE,
                 intent="Read an npub's public Nostr profile (NIP-01 kind-0 metadata)."),
    ToolIdentity(tool_id=PUBLISH_NOSTR_PROFILE_UUID, capability="publish_nostr_profile", category="free",
                 title="Publish Nostr profile", behavior=REPLACES_REMOTE,
                 intent="Relay a client-signed kind-0 Nostr profile to public relays."),

    # -- Patron credential CRUD --
    ToolIdentity(tool_id=UPDATE_PATRON_CREDENTIAL_UUID, capability="update_patron_credential", category="free",
                 title="Update patron credential", behavior=WRITES,
                 intent="Add or update a single patron credential field."),
    ToolIdentity(tool_id=DELETE_PATRON_CREDENTIAL_UUID, capability="delete_patron_credential", category="free",
                 title="Delete patron credential", behavior=DELETES,
                 intent="Remove a single patron credential field."),
    ToolIdentity(tool_id=GET_PATRON_CREDENTIAL_FIELDS_UUID, capability="get_patron_credential_fields", category="free",
                 title="Patron credential fields", behavior=READS,
                 intent="List stored patron credential field names."),

    # -- Operator credential CRUD (field-level) --
    ToolIdentity(tool_id=UPDATE_OPERATOR_CREDENTIAL_UUID, capability="update_operator_credential",
                 category="restricted",
                 title="Update operator credential", behavior=WRITES,
                 intent="Operator-only: add or update one operator secret field, "
                        "preserving the rest of the bundle."),
    ToolIdentity(tool_id=DELETE_OPERATOR_CREDENTIAL_UUID, capability="delete_operator_credential",
                 category="restricted",
                 title="Delete operator credential", behavior=DELETES,
                 intent="Operator-only: remove one operator secret field, "
                        "including stored-but-untemplated leftovers, without "
                        "wiping the rest of the bundle."),

    # -- Properties --
    ToolIdentity(tool_id=GET_OPERATOR_PROPERTIES_UUID, capability="get_operator_properties",
                 category="free", title="Operator properties", behavior=READS,
                 intent="List what the operator may tune, and what each is set to."),
    ToolIdentity(tool_id=SET_OPERATOR_PROPERTY_UUID, capability="set_operator_property",
                 category="restricted", title="Set operator property", behavior=WRITES,
                 intent="Operator-only: set one tunable property, or return it to its default."),
    ToolIdentity(tool_id=GET_MY_PROPERTIES_UUID, capability="get_my_properties",
                 category="free", title="My properties", behavior=READS,
                 intent="List what a patron may tune here, and what they set."),
    ToolIdentity(tool_id=SET_MY_PROPERTY_UUID, capability="set_my_property",
                 category="free", title="Set my property", behavior=WRITES,
                 intent="Set one of the patron's own properties, or return it to its default."),

    # -- Coupon CRUD (wheel 0.41.0+) --
    # Operator-restricted: mint / list / update / delete.  Patrons hit
    # these tools through the Pricing Studio; the wheel verifies an
    # operator-signed kind-27235 proof against the runtime name.
    ToolIdentity(tool_id=MINT_COUPON_UUID, capability="mint_coupon", category="restricted",
                 title="Mint coupon", behavior=CREATES,
                 intent="Operator-only: mint a new discount coupon."),
    ToolIdentity(tool_id=LIST_COUPONS_UUID, capability="list_coupons", category="restricted",
                 title="Coupons", behavior=READS,
                 intent="Operator-only: list this operator's coupons."),
    ToolIdentity(tool_id=UPDATE_COUPON_UUID, capability="update_coupon", category="restricted",
                 title="Update coupon", behavior=WRITES,
                 intent="Operator-only: patch a coupon's editable fields."),
    ToolIdentity(tool_id=DELETE_COUPON_UUID, capability="delete_coupon", category="restricted",
                 title="Delete coupon", behavior=DELETES,
                 intent="Operator-only: delete a coupon and cascade patron redemptions."),
    # Patron-facing free tools — npub proof against the caller, not the operator.
    ToolIdentity(tool_id=REDEEM_COUPON_UUID, capability="redeem_coupon", category="free",
                 title="Redeem coupon", behavior=WRITES,
                 intent="Claim a coupon by name; subsequent paid calls apply the discount."),
    ToolIdentity(tool_id=LIST_MY_COUPONS_UUID, capability="list_my_coupons", category="free",
                 title="My coupons", behavior=READS,
                 intent="List the patron's redeemed coupons on this operator."),
    ToolIdentity(tool_id=FORGET_COUPON_UUID, capability="forget_coupon", category="free",
                 title="Forget coupon", behavior=DELETES,
                 intent="Remove a coupon from the patron's redemption list."),

    # -- Operator adoption (deferred courtship) --
    # request_adoption is operator-restricted: only someone proving the
    # operator's own npub may ask an Authority to adopt this service.
    # adoption_status is a free read of the operator's own request state.
    ToolIdentity(tool_id=REQUEST_ADOPTION_UUID, capability="request_adoption", category="restricted",
                 title="Request adoption", behavior=CREATES_REMOTE,
                 intent="Operator-only: ask a chosen Authority to adopt this operator."),
    ToolIdentity(tool_id=ADOPTION_STATUS_UUID, capability="adoption_status", category="free",
                 title="Adoption status", behavior=READS_REMOTE,
                 intent="Check this operator's pending adoption request at a chosen Authority."),

    # -- Field reports --
    # Patron-facing and metered: npub proof gates WHO may file, and a small fee
    # ("balance is the cap") keeps a free write to the operator's issue tracker from
    # being abused. Seeds at 1 sat; the operator can raise it in Pricing Studio.
    ToolIdentity(tool_id=REPORT_ISSUE_UUID, capability="report_issue", category="write",
                 title="Report an issue", behavior=CREATES_REMOTE,
                 pricing_hint_type="flat", pricing_hint_value=1, pricing_hint_min=1,
                 intent="Patron files a field report as a GitHub issue on the operator's repo."),
]

# Build the UUID-keyed dict from the list.
STANDARD_IDENTITIES: dict[str, ToolIdentity] = {
    ti.tool_id: ti for ti in _STANDARD_LIST
}

# Opt-in group tools. Not in STANDARD_IDENTITIES: an operator that never sets
# group_policy does not expose them, and Reconcile does not offer them as new.
_GROUP_LIST = [
    ToolIdentity(tool_id=CREATE_GROUP_UUID, capability="create_group", category="free",
                 title="Create group", behavior=CREATES,
                 intent="Create a group the caller owns and join it in the owner role."),
    ToolIdentity(tool_id=LIST_GROUPS_UUID, capability="list_groups", category="free",
                 title="List groups", behavior=READS,
                 intent="List one page of groups the caller belongs to, with your_roles."),
    ToolIdentity(tool_id=LIST_MY_GROUP_INVITES_UUID, capability="list_my_group_invites", category="free",
                 title="List my group invites", behavior=READS,
                 intent="List one page of group invites waiting for the caller."),
    ToolIdentity(tool_id=GET_GROUP_UUID, capability="get_group", category="free",
                 title="Get group", behavior=READS,
                 intent="Read one group the caller belongs to, with your_roles."),
    ToolIdentity(tool_id=INVITE_GROUP_MEMBER_UUID, capability="invite_group_member", category="free",
                 title="Invite group member", behavior=CREATES_REMOTE,
                 intent="Invite an npub to a group in a named role, by Secure Courier DM."),
    ToolIdentity(tool_id=ACCEPT_GROUP_INVITE_UUID, capability="accept_group_invite", category="free",
                 title="Accept group invite", behavior=CONSUMES_REMOTE,
                 intent="Collect the invitee's signed approval and record the membership."),
    ToolIdentity(tool_id=DECLINE_GROUP_INVITE_UUID, capability="decline_group_invite", category="free",
                 title="Decline group invite", behavior=DELETES,
                 intent="Decline an open invite to a group."),
    ToolIdentity(tool_id=LEAVE_GROUP_UUID, capability="leave_group", category="free",
                 title="Leave group", behavior=DELETES,
                 intent="Leave a group the caller belongs to."),
    ToolIdentity(tool_id=REMOVE_GROUP_MEMBER_UUID, capability="remove_group_member", category="free",
                 title="Remove group member", behavior=DELETES_REMOTE,
                 intent="Remove another member from a group; a holder session steps up first."),
    ToolIdentity(tool_id=LIST_GROUP_MEMBERS_UUID, capability="list_group_members", category="free",
                 title="List group members", behavior=READS,
                 intent="List one page of a group's members, with the caller's your_roles."),
    ToolIdentity(tool_id=DISSOLVE_GROUP_UUID, capability="dissolve_group", category="free",
                 title="Dissolve group", behavior=DELETES_REMOTE,
                 intent="Dissolve a group the caller owns; a holder session steps up first."),
]

GROUP_IDENTITIES: dict[str, ToolIdentity] = {
    ti.tool_id: ti for ti in _GROUP_LIST
}

_TEAM_LIST = [
    ToolIdentity(tool_id=CREATE_TEAM_UUID, capability="create_team", category="free",
                 title="Create team", behavior=CREATES,
                 intent="Create a team the caller owns and join it in the owner role."),
    ToolIdentity(tool_id=LIST_TEAMS_UUID, capability="list_teams", category="free",
                 title="List teams", behavior=READS,
                 intent="List one page of teams the caller belongs to, or the child teams of a group or owner scope."),
    ToolIdentity(tool_id=LIST_MY_TEAM_INVITES_UUID, capability="list_my_team_invites", category="free",
                 title="List my team invites", behavior=READS,
                 intent="List one page of team invites waiting for the caller."),
    ToolIdentity(tool_id=GET_TEAM_UUID, capability="get_team", category="free",
                 title="Get team", behavior=READS,
                 intent="Read one team the caller belongs to, with roles and capabilities."),
    ToolIdentity(tool_id=INVITE_TEAM_MEMBER_UUID, capability="invite_team_member", category="free",
                 title="Invite team member", behavior=CREATES_REMOTE,
                 intent="Invite an npub to a team in a named role, by Secure Courier DM."),
    ToolIdentity(tool_id=ACCEPT_TEAM_INVITE_UUID, capability="accept_team_invite", category="free",
                 title="Accept team invite", behavior=CONSUMES_REMOTE,
                 intent="Collect the invitee's signed approval and record the membership."),
    ToolIdentity(tool_id=DECLINE_TEAM_INVITE_UUID, capability="decline_team_invite", category="free",
                 title="Decline team invite", behavior=DELETES,
                 intent="Decline an open invite to a team."),
    ToolIdentity(tool_id=LEAVE_TEAM_UUID, capability="leave_team", category="free",
                 title="Leave team", behavior=DELETES,
                 intent="Leave a team the caller belongs to."),
    ToolIdentity(tool_id=REMOVE_TEAM_MEMBER_UUID, capability="remove_team_member", category="free",
                 title="Remove team member", behavior=DELETES_REMOTE,
                 intent="Remove another member from a team; a holder session steps up first."),
    ToolIdentity(tool_id=LIST_TEAM_MEMBERS_UUID, capability="list_team_members", category="free",
                 title="List team members", behavior=READS,
                 intent="List one page of a team's members, including a child team named by group scope and kind."),
    ToolIdentity(tool_id=DISSOLVE_TEAM_UUID, capability="dissolve_team", category="free",
                 title="Dissolve team", behavior=DELETES_REMOTE,
                 intent="Dissolve a team the caller owns; a holder session steps up first."),
    ToolIdentity(tool_id=UPDATE_TEAM_MEMBER_UUID, capability="update_team_member", category="free",
                 title="Update team member", behavior=WRITES_REMOTE,
                 intent="Change a member's role or expiry; consent when the role gains manage or fund."),
    ToolIdentity(tool_id=TRANSFER_TEAM_UUID, capability="transfer_team", category="free",
                 title="Transfer team", behavior=WRITES_REMOTE,
                 intent="Hand a team the caller owns to another active member."),
    ToolIdentity(tool_id=ADD_TEAM_CHECKER_UUID, capability="add_team_checker", category="free",
                 title="Add team checker", behavior=WRITES,
                 intent="Allow an Operator to call check_team_member for this team."),
    ToolIdentity(tool_id=REMOVE_TEAM_CHECKER_UUID, capability="remove_team_checker", category="free",
                 title="Remove team checker", behavior=DELETES,
                 intent="Remove an Operator from this team's checker list."),
    ToolIdentity(tool_id=LIST_TEAM_CHECKERS_UUID, capability="list_team_checkers", category="free",
                 title="List team checkers", behavior=READS,
                 intent="List one page of Operators that may check this team."),
    ToolIdentity(tool_id=CHECK_TEAM_MEMBER_UUID, capability="check_team_member", category="free",
                 title="Check team member", behavior=READS,
                 intent="Return a signed attestation that an npub holds a role on this team."),
]

TEAM_IDENTITIES: dict[str, ToolIdentity] = {
    ti.tool_id: ti for ti in _TEAM_LIST
}
