"""Tollbooth DPYC — Don't Pester Your Customer.

Bitcoin Lightning micropayments for MCP servers.
"""

from tollbooth.version import resolve_service_version

__version__ = resolve_service_version("tollbooth-dpyc", __file__)

from tollbooth.actor_types import ActorRole, ObsoletePractice, ToolPath, ToolPathInfo
from tollbooth.authority_protocol import AUTHORITY_BASE_CATALOG, AuthorityProtocol
from tollbooth.bootstrap import BootstrapClient, BootstrapResult, ensure_bootstrapped
from tollbooth.btcpay_client import BTCPayAuthError, BTCPayClient, BTCPayError
from tollbooth.certificate import UNDERSTOOD_PROTOCOLS, CertificateError, verify_certificate_auto
from tollbooth.config import TollboothConfig
from tollbooth.constants import LOW_BALANCE_FLOOR_API_SATS, MAX_INVOICE_SATS
from tollbooth.credential_vault_backend import CredentialVaultBackend, SessionBindingBackend
from tollbooth.groups import DEFAULT_GROUP_POLICY, GroupPolicy
from tollbooth.identity_credential import (
    GROUP_MEMBERSHIP_LABEL,
    GROUP_MEMBERSHIP_TAG,
    IDENTITY_CREDENTIAL_KIND,
    IDENTITY_CREDENTIAL_LABEL,
    IDENTITY_CREDENTIAL_TAG,
    PEER_GRANT_LABEL,
    PEER_GRANT_SCOPE,
    PEER_GRANT_TAG,
    PROOF_GRANT_LABEL,
    PROOF_GRANT_TAG,
    IdentityCredentialError,
    sign_group_membership,
    sign_identity_credential,
    sign_peer_grant,
    sign_proof_grant,
    verify_credential_chain,
    verify_group_membership,
    verify_identity_credential,
    verify_peer_grant,
    verify_proof_grant,
)
from tollbooth.ledger import InvoiceRecord, ToolUsage, Tranche, UserLedger
from tollbooth.ledger_cache import LedgerCache
from tollbooth.nostr_certificate import NOSTR_CERT_KIND, verify_nostr_certificate
from tollbooth.oauth_config import OAuthProviderConfig
from tollbooth.oauth_situation import OAuthSituation
from tollbooth.operator_protocol import (
    OPERATOR_BASE_CATALOG,
    OPERATOR_OBSOLETE_PRACTICES,
    OperatorConformanceError,
    OperatorProtocol,
    async_validate_operator_tools,
    validate_operator_tools,
)
from tollbooth.oracle_protocol import OracleProtocol
from tollbooth.patron_session import PatronSessionCache
from tollbooth.pricing import ToolPricing
from tollbooth.pricing_model import PipelineStep, PricingModel, ToolPrice
from tollbooth.registry import (
    DEFAULT_REGISTRY_URL,
    DPYCRegistry,
    RegistryError,
    resolve_oracle_service,
)
from tollbooth.runtime import OperatorRuntime, resolve_npub
from tollbooth.session_cache import SessionCache
from tollbooth.shortlinks import create_shortlink
from tollbooth.slug_tools import make_slug_tool
from tollbooth.teams import DEFAULT_TEAM_POLICY, TeamPolicy
from tollbooth.tool_identity import (
    GROUP_IDENTITIES,
    STANDARD_IDENTITIES,
    TEAM_IDENTITIES,
    ToolIdentity,
    capability_uuid,
)
from tollbooth.vault_backend import VaultBackend
from tollbooth.vault_encryption import VaultCipher
from tollbooth.vaults import NeonQueryError, NeonVault, TheBrainVault

try:
    from tollbooth.authority_client import AuthorityCertifier, AuthorityCertifyError
except ImportError:
    AuthorityCertifier = None  # type: ignore[assignment,misc]
    AuthorityCertifyError = None  # type: ignore[assignment,misc]

try:
    from tollbooth.oracle_client import OracleClient, OracleClientError
except ImportError:
    OracleClient = None  # type: ignore[assignment,misc]
    OracleClientError = None  # type: ignore[assignment,misc]

try:
    from tollbooth.pricing_store import PricingModelStore
except ImportError:
    PricingModelStore = None  # type: ignore[assignment,misc]

try:
    from tollbooth.pricing_resolver import PricingResolver
except ImportError:
    PricingResolver = None  # type: ignore[assignment,misc]

try:
    from tollbooth.nostr_audit import AuditedVault, NostrAuditPublisher
except ImportError:
    NostrAuditPublisher = None  # type: ignore[assignment,misc]
    AuditedVault = None  # type: ignore[assignment,misc]

try:
    from tollbooth.nostr_publish import (
        PublishReport,
        RelayResult,
        build_article_event,
        build_note_event,
        build_profile_metadata_event,
        build_relay_list_event,
        decode_naddr,
        decode_nevent,
        encode_naddr,
        encode_nevent,
        publish_event,
    )
except ImportError:
    PublishReport = None  # type: ignore[assignment,misc]
    RelayResult = None  # type: ignore[assignment,misc]
    build_article_event = None  # type: ignore[assignment,misc]
    build_note_event = None  # type: ignore[assignment,misc]
    build_profile_metadata_event = None  # type: ignore[assignment,misc]
    build_relay_list_event = None  # type: ignore[assignment,misc]
    decode_naddr = None  # type: ignore[assignment,misc]
    decode_nevent = None  # type: ignore[assignment,misc]
    encode_naddr = None  # type: ignore[assignment,misc]
    encode_nevent = None  # type: ignore[assignment,misc]
    publish_event = None  # type: ignore[assignment,misc]

try:
    from tollbooth.identity_proof import (
        PROOF_EVENT_KIND,
        sign_request,
        verify_request_signature,
    )
    from tollbooth.proven_npub import ProofGrantRevocations
except ImportError:
    sign_request = None  # type: ignore[assignment,misc]
    verify_request_signature = None  # type: ignore[assignment,misc]
    PROOF_EVENT_KIND = None  # type: ignore[assignment,misc]
    ProofGrantRevocations = None  # type: ignore[assignment,misc]

try:
    from tollbooth.credential_templates import (
        CredentialTemplate,
        FieldSpec,
        TemplateValidationError,
    )
    from tollbooth.nostr_credentials import (
        CourierError,
        CourierNotReady,
        CourierTimeout,
        CourierValidationError,
        NostrCredentialExchange,
        NostrProfile,
    )
except ImportError:
    NostrCredentialExchange = None  # type: ignore[assignment,misc]
    NostrProfile = None  # type: ignore[assignment,misc]
    CourierError = None  # type: ignore[assignment,misc]
    CourierNotReady = None  # type: ignore[assignment,misc]
    CourierTimeout = None  # type: ignore[assignment,misc]
    CourierValidationError = None  # type: ignore[assignment,misc]
    CredentialTemplate = None  # type: ignore[assignment,misc]
    FieldSpec = None  # type: ignore[assignment,misc]
    TemplateValidationError = None  # type: ignore[assignment,misc]

try:
    from tollbooth.secure_courier import SecureCourierService
except ImportError:
    SecureCourierService = None  # type: ignore[assignment,misc]

try:
    from tollbooth.nostr_diagnostics import (
        courier_health,
        courier_ping,
        probe_relay_liveness,
        resolve_relays,
    )
except ImportError:
    courier_health = None  # type: ignore[assignment,misc]
    courier_ping = None  # type: ignore[assignment,misc]
    probe_relay_liveness = None  # type: ignore[assignment,misc]
    resolve_relays = None  # type: ignore[assignment,misc]

try:
    from tollbooth.relay_registry import (
        RelayRegistry,
        RelayRegistryError,
        get_relays,
    )
except ImportError:
    RelayRegistry = None  # type: ignore[assignment,misc]
    RelayRegistryError = None  # type: ignore[assignment,misc]
    get_relays = None  # type: ignore[assignment,misc]

try:
    from tollbooth.nostr_notifications import NotificationManager, NotificationPreferences
except ImportError:
    NotificationManager = None  # type: ignore[assignment,misc]
    NotificationPreferences = None  # type: ignore[assignment,misc]

try:
    from tollbooth.wake import (
        WAKE_KIND,
        WakeListener,
        WakeSignal,
        build_wake_event,
        parse_wake_payload,
        publish_wake,
        read_wake,
        verify_wake,
    )
except ImportError:
    WAKE_KIND = None  # type: ignore[assignment,misc]
    WakeListener = None  # type: ignore[assignment,misc]
    WakeSignal = None  # type: ignore[assignment,misc]
    build_wake_event = None  # type: ignore[assignment,misc]
    parse_wake_payload = None  # type: ignore[assignment,misc]
    publish_wake = None  # type: ignore[assignment,misc]
    read_wake = None  # type: ignore[assignment,misc]
    verify_wake = None  # type: ignore[assignment,misc]

try:
    from tollbooth.x402_client import X402Client, x402_wallet_template
except ImportError:
    X402Client = None  # type: ignore[assignment,misc]
    x402_wallet_template = None  # type: ignore[assignment,misc]

from tollbooth.async_situation import (
    AsyncJobSituation,
    situation_response_from_row,
)
from tollbooth.llm_route import (
    LlmRoute,
    build_messages_request,
    classify_llm_failure,
    llm_failure_situation,
    model_for,
    resolve_route,
    web_fetch_tool,
    web_search_tool,
)
from tollbooth.properties import (
    PropertySpec,
    llm_model_property,
)
from tollbooth.upstream_payment import (
    classify_upstream_payment,
    is_x402_payment_challenge,
    upstream_payment_situation,
)
from tollbooth.web_search import (
    BraveSearch,
    WebSearchError,
    fetch_text,
    passages,
)

try:
    from tollbooth.constraints import (
        BulkBonusConstraint,
        ConstraintContext,
        ConstraintGate,
        ConstraintResult,
        CouponConstraint,
        EnvironmentSnapshot,
        FiniteSupplyConstraint,
        FreeTrialConstraint,
        HappyHourConstraint,
        JsonExpressionConstraint,
        LedgerSnapshot,
        LoyaltyDiscountConstraint,
        PatronIdentity,
        PeriodicRefreshConstraint,
        PriceModifier,
        SurgePricingConstraint,
        TemporalWindowConstraint,
        ToolConstraint,
        validate_step,
    )
except ImportError:
    ToolConstraint = None  # type: ignore[assignment,misc]
    ConstraintContext = None  # type: ignore[assignment,misc]
    ConstraintResult = None  # type: ignore[assignment,misc]
    PriceModifier = None  # type: ignore[assignment,misc]
    LedgerSnapshot = None  # type: ignore[assignment,misc]
    PatronIdentity = None  # type: ignore[assignment,misc]
    EnvironmentSnapshot = None  # type: ignore[assignment,misc]
    ConstraintGate = None  # type: ignore[assignment,misc]
    TemporalWindowConstraint = None  # type: ignore[assignment,misc]
    FiniteSupplyConstraint = None  # type: ignore[assignment,misc]
    PeriodicRefreshConstraint = None  # type: ignore[assignment,misc]
    CouponConstraint = None  # type: ignore[assignment,misc]
    FreeTrialConstraint = None  # type: ignore[assignment,misc]
    LoyaltyDiscountConstraint = None  # type: ignore[assignment,misc]
    BulkBonusConstraint = None  # type: ignore[assignment,misc]
    HappyHourConstraint = None  # type: ignore[assignment,misc]
    JsonExpressionConstraint = None  # type: ignore[assignment,misc]
    SurgePricingConstraint = None  # type: ignore[assignment,misc]
    validate_step = None  # type: ignore[assignment,misc]

__all__ = [
    "AUTHORITY_BASE_CATALOG",
    "DEFAULT_GROUP_POLICY",
    # Credential Card
    "DEFAULT_REGISTRY_URL",
    "DEFAULT_TEAM_POLICY",
    "GROUP_IDENTITIES",
    "GROUP_MEMBERSHIP_LABEL",
    "GROUP_MEMBERSHIP_TAG",
    "IDENTITY_CREDENTIAL_KIND",
    "IDENTITY_CREDENTIAL_LABEL",
    "IDENTITY_CREDENTIAL_TAG",
    "LOW_BALANCE_FLOOR_API_SATS",
    "MAX_INVOICE_SATS",
    "NOSTR_CERT_KIND",
    "OPERATOR_BASE_CATALOG",
    "OPERATOR_OBSOLETE_PRACTICES",
    "PEER_GRANT_LABEL",
    "PEER_GRANT_SCOPE",
    "PEER_GRANT_TAG",
    "PROOF_EVENT_KIND",
    "PROOF_GRANT_LABEL",
    "PROOF_GRANT_TAG",
    "STANDARD_IDENTITIES",
    "TEAM_IDENTITIES",
    "UNDERSTOOD_PROTOCOLS",
    "WAKE_KIND",
    # Actor Protocols
    "ActorRole",
    "AsyncJobSituation",
    "AuditedVault",
    # Authority Client
    "AuthorityCertifier",
    "AuthorityCertifyError",
    "AuthorityProtocol",
    "BTCPayAuthError",
    "BTCPayClient",
    "BTCPayError",
    # Bootstrap & Runtime
    "BootstrapClient",
    "BootstrapResult",
    "BraveSearch",
    "BulkBonusConstraint",
    "CertificateError",
    "ConstraintContext",
    # Constraint Engine
    "ConstraintGate",
    "ConstraintResult",
    "CouponConstraint",
    "CourierError",
    "CourierNotReady",
    "CourierTimeout",
    "CourierValidationError",
    "CredentialTemplate",
    "CredentialVaultBackend",
    "DPYCRegistry",
    "EnvironmentSnapshot",
    "FieldSpec",
    "FiniteSupplyConstraint",
    "FreeTrialConstraint",
    "GroupPolicy",
    "HappyHourConstraint",
    "IdentityCredentialError",
    "InvoiceRecord",
    "JsonExpressionConstraint",
    "LedgerCache",
    "LedgerSnapshot",
    "LlmRoute",
    "LoyaltyDiscountConstraint",
    "NeonQueryError",
    "NeonVault",
    "NostrAuditPublisher",
    "NostrCredentialExchange",
    "NostrProfile",
    "NotificationManager",
    "NotificationPreferences",
    "OAuthProviderConfig",
    "OAuthSituation",
    "ObsoletePractice",
    "OperatorConformanceError",
    "OperatorProtocol",
    "OperatorRuntime",
    # Oracle Client
    "OracleClient",
    "OracleClientError",
    "OracleProtocol",
    "PatronIdentity",
    "PatronSessionCache",
    "PeriodicRefreshConstraint",
    "PipelineStep",
    "PriceModifier",
    "PricingModel",
    "PricingModelStore",
    "PricingResolver",
    "ProofGrantRevocations",
    "PropertySpec",
    "PublishReport",
    "RegistryError",
    "RelayRegistry",
    "RelayRegistryError",
    "RelayResult",
    "SecureCourierService",
    "SessionBindingBackend",
    # Session Caches
    "SessionCache",
    "SurgePricingConstraint",
    "TeamPolicy",
    "TemplateValidationError",
    "TemporalWindowConstraint",
    "TheBrainVault",
    "TollboothConfig",
    "ToolConstraint",
    "ToolIdentity",
    "ToolPath",
    "ToolPathInfo",
    "ToolPrice",
    "ToolPricing",
    "ToolUsage",
    "Tranche",
    "UserLedger",
    "VaultBackend",
    "VaultCipher",
    "WakeListener",
    "WakeSignal",
    "WebSearchError",
    "X402Client",
    "async_validate_operator_tools",
    "build_article_event",
    "build_messages_request",
    "build_note_event",
    "build_profile_metadata_event",
    "build_relay_list_event",
    "build_wake_event",
    "capability_uuid",
    "classify_llm_failure",
    "classify_upstream_payment",
    "courier_health",
    "courier_ping",
    # Shortlinks
    "create_shortlink",
    "decode_naddr",
    "decode_nevent",
    "encode_naddr",
    "encode_nevent",
    "ensure_bootstrapped",
    "fetch_text",
    "get_relays",
    "is_x402_payment_challenge",
    "llm_failure_situation",
    "llm_model_property",
    "make_slug_tool",
    "model_for",
    "parse_wake_payload",
    "passages",
    "probe_relay_liveness",
    "publish_event",
    "publish_wake",
    "read_wake",
    "resolve_npub",
    "resolve_oracle_service",
    "resolve_relays",
    "resolve_route",
    "sign_group_membership",
    # Identity Credential
    "sign_identity_credential",
    "sign_peer_grant",
    "sign_proof_grant",
    "sign_request",
    "situation_response_from_row",
    "upstream_payment_situation",
    "validate_operator_tools",
    "validate_step",
    "verify_certificate_auto",
    "verify_credential_chain",
    "verify_group_membership",
    "verify_identity_credential",
    "verify_nostr_certificate",
    "verify_peer_grant",
    "verify_proof_grant",
    "verify_request_signature",
    "verify_wake",
    "web_fetch_tool",
    "web_search_tool",
    "x402_wallet_template",
]
