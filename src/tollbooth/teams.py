"""Domain-neutral teams: npubs that act together under one home Operator.

A *team* is the SDK membership primitive. Services supply the kind label
and the role names; the SDK maps each role onto four capabilities:
``manage``, ``act``, ``view`` and ``fund``. Neon table names stay
``groups`` and ``group_members`` so live rows do not move.

``team_ref`` is ``team_id@home_operator_npub``. The npub in it is the key
that signs every membership and, later, every attestation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from tollbooth.groups import (
    DEFAULT_PAGE,
    GROUP_ID,
    MAX_KIND,
    MAX_NAME,
    MAX_PAGE,
    ROLE_NAME,
    GroupPolicy,
    attach_your_roles,
    clip_kind,
    clip_name,
    page_bounds,
    require_group_id,
    your_roles,
)
from tollbooth.identity_credential import DEFAULT_GROUP_MEMBERSHIP_TTL_SECONDS
from tollbooth.proven_npub import MAX_PROVEN_TTL, parse_duration

CORE_CAPABILITIES = ("manage", "act", "view", "fund")
PRIVILEGED_CAPABILITIES = frozenset({"manage", "fund"})
TEAM_REF = re.compile(r"^([A-Za-z0-9._:-]{1,80})@(npub1[a-z0-9]{20,})$")

# Re-export the page and clip helpers so team tools share one bound.
__all__ = [
    "CORE_CAPABILITIES",
    "DEFAULT_PAGE",
    "DEFAULT_TEAM_POLICY",
    "MAX_KIND",
    "MAX_NAME",
    "MAX_PAGE",
    "TeamPolicy",
    "TeamPolicyError",
    "as_team_policy",
    "attach_your_roles",
    "clip_kind",
    "clip_name",
    "format_team_ref",
    "gains_privileged",
    "membership_ttl_seconds",
    "page_bounds",
    "parse_team_handle",
    "require_team_id",
    "your_roles",
]


class TeamPolicyError(ValueError):
    """The operator's team role policy is not usable."""


@dataclass(frozen=True)
class TeamPolicy:
    """Roles this Operator's teams use, and the capabilities each role grants.

    Attributes:
        roles: Every role name a membership may hold.
        owner_role: The role the creating npub holds. Must be in ``roles``.
        capabilities: Role name → capabilities drawn from
            :data:`CORE_CAPABILITIES`. Every role needs ``view``. The owner
            role needs ``manage``.
        kind_labels: Optional display labels for kinds this Operator uses.
        role_labels: Optional display labels for roles this Operator uses.
    """

    roles: tuple[str, ...]
    owner_role: str
    capabilities: dict[str, tuple[str, ...]]
    kind_labels: dict[str, str] = field(default_factory=dict)
    role_labels: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        roles = tuple(self.roles)
        if not roles:
            raise TeamPolicyError("roles must name at least the owner role.")
        for role in roles:
            if not ROLE_NAME.match(role):
                raise TeamPolicyError(
                    f"role {role!r} must be lowercase letters, digits or underscore, "
                    "starting with a letter, at most 40 characters."
                )
        if len(set(roles)) != len(roles):
            raise TeamPolicyError("roles must be unique.")
        if self.owner_role not in roles:
            raise TeamPolicyError("owner_role must be one of roles.")
        caps_in = dict(self.capabilities)
        unknown_roles = [r for r in caps_in if r not in roles]
        if unknown_roles:
            raise TeamPolicyError(
                "capabilities names roles that are not in roles: " + ", ".join(unknown_roles)
            )
        cleaned: dict[str, tuple[str, ...]] = {}
        for role in roles:
            granted = tuple(caps_in.get(role) or ())
            if not granted:
                raise TeamPolicyError(f"role {role!r} must grant at least view.")
            bad = [c for c in granted if c not in CORE_CAPABILITIES]
            if bad:
                raise TeamPolicyError(
                    f"role {role!r} names unknown capabilities: {', '.join(bad)}"
                )
            if len(set(granted)) != len(granted):
                raise TeamPolicyError(f"role {role!r} repeats a capability.")
            if "view" not in granted:
                raise TeamPolicyError(f"role {role!r} must grant view.")
            cleaned[role] = granted
        if "manage" not in cleaned[self.owner_role]:
            raise TeamPolicyError("owner_role must grant manage.")
        object.__setattr__(self, "roles", roles)
        object.__setattr__(self, "capabilities", cleaned)
        object.__setattr__(self, "kind_labels", dict(self.kind_labels))
        object.__setattr__(self, "role_labels", dict(self.role_labels))

    def allows(self, role: str) -> bool:
        return role in self.roles

    def caps_for(self, role: str) -> tuple[str, ...]:
        return self.capabilities.get(role, ())

    def has_cap(self, role: str, cap: str) -> bool:
        return cap in self.caps_for(role)

    def roles_with(self, cap: str) -> tuple[str, ...]:
        return tuple(role for role in self.roles if self.has_cap(role, cap))

    def may_invite(self, role: str) -> bool:
        return self.has_cap(role, "manage")

    def may_remove(self, role: str) -> bool:
        return self.has_cap(role, "manage")


DEFAULT_TEAM_POLICY = TeamPolicy(
    roles=("owner", "member"),
    owner_role="owner",
    capabilities={
        "owner": ("manage", "act", "view", "fund"),
        "member": ("act", "view"),
    },
)


def as_team_policy(policy: Any) -> TeamPolicy:
    """A :class:`TeamPolicy` from either policy type.

    A :class:`~tollbooth.groups.GroupPolicy` keeps its invite and remove
    roles as ``manage``. Every role gets ``view``. Roles that may invite
    also get ``act`` and ``fund``, matching the previous invite/remove gate.
    """
    if isinstance(policy, TeamPolicy):
        return policy
    if isinstance(policy, GroupPolicy):
        manage = tuple(dict.fromkeys([*policy.invite_roles, *policy.remove_roles, policy.owner_role]))
        caps: dict[str, tuple[str, ...]] = {}
        for role in policy.roles:
            granted = ["view"]
            if role in manage:
                granted = ["manage", "act", "view", "fund"]
            caps[role] = tuple(granted)
        return TeamPolicy(roles=policy.roles, owner_role=policy.owner_role, capabilities=caps)
    raise TeamPolicyError("team_policy or group_policy is required.")


def invite_roles_of(policy: Any) -> tuple[str, ...]:
    """Roles that may invite. GroupPolicy keeps its own invite_roles."""
    if isinstance(policy, GroupPolicy):
        return policy.invite_roles
    return as_team_policy(policy).roles_with("manage")


def remove_roles_of(policy: Any) -> tuple[str, ...]:
    """Roles that may remove. GroupPolicy keeps its own remove_roles."""
    if isinstance(policy, GroupPolicy):
        return policy.remove_roles
    return as_team_policy(policy).roles_with("manage")


def gains_privileged(old_role: str, new_role: str, policy: TeamPolicy) -> bool:
    """True when *new_role* adds ``manage`` or ``fund`` that *old_role* lacked."""
    before = set(policy.caps_for(old_role))
    after = set(policy.caps_for(new_role))
    return bool((after - before) & PRIVILEGED_CAPABILITIES)


def membership_ttl_seconds(expires_in: str | None) -> int:
    """Membership lifetime. Empty means until removed (the long envelope TTL).

    A named duration uses the grant parser and is capped at 90 days.
    """
    raw = str(expires_in or "").strip()
    if not raw:
        return DEFAULT_GROUP_MEMBERSHIP_TTL_SECONDS
    try:
        parsed = parse_duration(raw)
    except ValueError as exc:
        raise ValueError(f"expires_in is not a duration: {expires_in!r}.") from exc
    if parsed is None:
        return DEFAULT_GROUP_MEMBERSHIP_TTL_SECONDS
    if parsed < 1:
        raise ValueError("expires_in must be at least one second.")
    # parse_duration clamps at 90 days. Refuse a named duration the clamp hid.
    if parsed == MAX_PROVEN_TTL and _named_seconds(raw) > MAX_PROVEN_TTL:
        raise ValueError("expires_in is at most 90 days.")
    return int(parsed)


def _named_seconds(text: str) -> int:
    """Seconds a duration names, without the grant cap. 0 if it cannot be read."""
    cleaned = text.strip().lower()
    units = (
        ("seconds", 1), ("second", 1), ("secs", 1), ("sec", 1), ("s", 1),
        ("minutes", 60), ("minute", 60), ("mins", 60), ("min", 60), ("m", 60),
        ("hours", 3600), ("hour", 3600), ("hrs", 3600), ("hr", 3600), ("h", 3600),
        ("days", 86400), ("day", 86400), ("d", 86400),
        ("weeks", 604800), ("week", 604800), ("wks", 604800), ("wk", 604800), ("w", 604800),
    )
    for suffix, size in units:
        if cleaned.endswith(suffix):
            head = cleaned[: -len(suffix)].strip()
            if head.isdigit():
                return int(head) * size
    return 0


def require_team_id(value: str) -> str:
    return require_group_id(value)


def format_team_ref(team_id: str, home_npub: str) -> str:
    return f"{require_team_id(team_id)}@{home_npub}"


def parse_team_handle(value: str, *, home_npub: str) -> str:
    """A team id from a bare id or a ``team_id@home`` ref at this home."""
    text = str(value or "").strip()
    if not text:
        raise ValueError("team_ref is missing or malformed.")
    if "@" in text:
        matched = TEAM_REF.match(text)
        if not matched:
            raise ValueError("team_ref is missing or malformed.")
        team_id, npub = matched.group(1), matched.group(2)
        if npub != home_npub:
            raise ValueError("That team lives at another Operator.")
        return team_id
    if not GROUP_ID.match(text):
        raise ValueError("team_ref is missing or malformed.")
    return text


def attach_team_fields(record: dict[str, Any], *, home_npub: str, role: str | None, policy: TeamPolicy) -> dict[str, Any]:
    """Copy a store record with team_id, team_ref, your_roles and your_capabilities."""
    team_id = record.get("team_id") or record.get("group_id") or ""
    caps = list(policy.caps_for(role)) if role else []
    out = {
        **record,
        "team_id": team_id,
        "group_id": team_id,
        "team_ref": format_team_ref(team_id, home_npub) if team_id else "",
        "your_roles": your_roles(role),
        "your_capabilities": caps,
    }
    return out
