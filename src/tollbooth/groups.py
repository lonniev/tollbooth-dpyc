"""Role-scoped membership: one npub owns a team; members hold operator-defined roles.

A team is the reusable membership primitive operators otherwise roll
themselves. It sits beside peer grants: membership decides who may act on
the team's records; a peer grant still decides who may see and fund a
patron's account. Sponsorship is not duplicated here.

The operator names the roles and which of them may invite or remove. People
are known only by npub. Friendly names stay device-local.

``GroupPolicy`` remains so an Operator that already set ``group_policy``
keeps working. New Operators set ``team_policy`` with a capability map.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

ROLE_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
GROUP_ID = re.compile(r"^[A-Za-z0-9._:-]{1,80}$")
MAX_PAGE = 100
DEFAULT_PAGE = 20
MAX_NAME = 80
MAX_KIND = 40


class GroupPolicyError(ValueError):
    """The operator's role policy is not usable."""


@dataclass(frozen=True)
class GroupPolicy:
    """Which roles this operator's groups use, and who may invite or remove.

    Attributes:
        roles: Every role name a membership may hold.
        owner_role: The role the creating npub holds. Must be in ``roles``.
        invite_roles: Roles that may invite another npub.
        remove_roles: Roles that may remove another member.
    """

    roles: tuple[str, ...]
    owner_role: str
    invite_roles: tuple[str, ...]
    remove_roles: tuple[str, ...]

    def __post_init__(self) -> None:
        roles = tuple(self.roles)
        if not roles:
            raise GroupPolicyError("roles must name at least the owner role.")
        for role in roles:
            if not ROLE_NAME.match(role):
                raise GroupPolicyError(
                    f"role {role!r} must be lowercase letters, digits or underscore, "
                    "starting with a letter, at most 40 characters."
                )
        if len(set(roles)) != len(roles):
            raise GroupPolicyError("roles must be unique.")
        if self.owner_role not in roles:
            raise GroupPolicyError("owner_role must be one of roles.")
        for label, chosen in (("invite_roles", self.invite_roles), ("remove_roles", self.remove_roles)):
            if not chosen:
                raise GroupPolicyError(f"{label} must name at least one role.")
            unknown = [r for r in chosen if r not in roles]
            if unknown:
                raise GroupPolicyError(f"{label} names roles that are not in roles: {', '.join(unknown)}")
        object.__setattr__(self, "roles", roles)
        object.__setattr__(self, "invite_roles", tuple(self.invite_roles))
        object.__setattr__(self, "remove_roles", tuple(self.remove_roles))

    def allows(self, role: str) -> bool:
        return role in self.roles

    def may_invite(self, role: str) -> bool:
        return role in self.invite_roles

    def may_remove(self, role: str) -> bool:
        return role in self.remove_roles


DEFAULT_GROUP_POLICY = GroupPolicy(
    roles=("owner", "member"),
    owner_role="owner",
    invite_roles=("owner",),
    remove_roles=("owner",),
)


def page_bounds(limit: int, offset: int) -> tuple[int, int]:
    """Clamp a list tool's page. Raises ValueError the tool turns into a refusal."""
    try:
        size = int(limit)
        skip = int(offset)
    except (TypeError, ValueError) as exc:
        raise ValueError("limit and offset must be integers.") from exc
    if size < 1 or size > MAX_PAGE:
        raise ValueError(f"limit must be between 1 and {MAX_PAGE}.")
    if skip < 0:
        raise ValueError("offset must be 0 or greater.")
    return size, skip


def clip_name(value: str, *, field: str = "name", limit: int = MAX_NAME) -> str:
    cleaned = " ".join(str(value or "").split())
    if not cleaned:
        raise ValueError(f"{field} is required.")
    if len(cleaned) > limit:
        raise ValueError(f"{field} is at most {limit} characters.")
    return cleaned


def clip_kind(value: str) -> str:
    cleaned = " ".join(str(value or "").split()).lower().replace("-", "_").replace(" ", "_")
    if not cleaned:
        return ""
    if len(cleaned) > MAX_KIND or not ROLE_NAME.match(cleaned):
        raise ValueError(
            "kind must be lowercase letters, digits or underscore, starting with a letter, "
            f"at most {MAX_KIND} characters."
        )
    return cleaned


def require_group_id(value: str) -> str:
    text = str(value or "").strip()
    if not GROUP_ID.match(text):
        raise ValueError("group_id is missing or malformed.")
    return text


def your_roles(role: str | None) -> list[str]:
    """The caller's roles on a record, as Task Booth returns ``your_roles``.

    A membership holds one role; the list is what a frontend filters on.
    """
    return [role] if role else []


def attach_your_roles(record: dict[str, Any], role: str | None) -> dict[str, Any]:
    """Copy *record* with ``your_roles`` set from the caller's membership role."""
    return {**record, "your_roles": your_roles(role)}
