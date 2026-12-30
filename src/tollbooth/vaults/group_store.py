"""Neon persistence for teams and their memberships.

A *team* is owned by one npub. Each membership is an Operator-signed
kind-30080 envelope (``identity_credential.sign_group_membership``). The
envelope is self-verifying; this store only finds it.

Table names stay ``groups`` and ``group_members``. Pure persistence: the
rules live in ``tools.teams`` and ``OperatorRuntime.require_group_role``.
Names and envelopes are encrypted with the vault's cipher. List methods
take ``limit`` and ``offset``; there is no fetch-all.
"""

from __future__ import annotations

import json
import secrets
from typing import Any

from tollbooth.clock import now_int
from tollbooth.groups import DEFAULT_PAGE, page_bounds


class GroupStoreUnavailable(Exception):
    """The team store cannot answer; the caller should retry, never assume."""


def new_group_id() -> str:
    return secrets.token_hex(8)


def schema_statements(t: Any, idx: str) -> list[str]:
    """Teams, memberships (invited or active) and the indexes list tools use."""
    return [
        (
            f"CREATE TABLE IF NOT EXISTS {t('groups')} ("
            "    group_id TEXT PRIMARY KEY,"
            "    owner_npub TEXT NOT NULL,"
            "    kind TEXT NOT NULL DEFAULT '',"
            "    data_enc TEXT NOT NULL,"
            "    created_at BIGINT NOT NULL,"
            "    parent_id TEXT NOT NULL DEFAULT ''"
            ")"
        ),
        f"ALTER TABLE {t('groups')} ADD COLUMN IF NOT EXISTS parent_id TEXT NOT NULL DEFAULT ''",
        f"CREATE INDEX IF NOT EXISTS {idx}idx_groups_owner ON {t('groups')}(owner_npub)",
        f"CREATE INDEX IF NOT EXISTS {idx}idx_groups_parent ON {t('groups')}(parent_id)",
        (
            f"CREATE TABLE IF NOT EXISTS {t('group_members')} ("
            "    group_id TEXT NOT NULL,"
            "    member_npub TEXT NOT NULL,"
            "    role TEXT NOT NULL,"
            "    status TEXT NOT NULL,"
            "    envelope_enc TEXT NOT NULL,"
            "    invited_by TEXT NOT NULL DEFAULT '',"
            "    expires_at BIGINT NOT NULL,"
            "    custodian_npub TEXT NOT NULL DEFAULT '',"
            "    membership_ttl BIGINT NOT NULL DEFAULT 0,"
            "    PRIMARY KEY (group_id, member_npub)"
            ")"
        ),
        f"ALTER TABLE {t('group_members')} ADD COLUMN IF NOT EXISTS custodian_npub TEXT NOT NULL DEFAULT ''",
        f"ALTER TABLE {t('group_members')} ADD COLUMN IF NOT EXISTS membership_ttl BIGINT NOT NULL DEFAULT 0",
        f"CREATE INDEX IF NOT EXISTS {idx}idx_group_members_member ON {t('group_members')}(member_npub)",
        f"CREATE INDEX IF NOT EXISTS {idx}idx_group_members_group ON {t('group_members')}(group_id, status)",
        f"CREATE INDEX IF NOT EXISTS {idx}idx_group_members_custodian ON {t('group_members')}(custodian_npub)",
        (
            f"CREATE TABLE IF NOT EXISTS {t('team_checkers')} ("
            "    group_id TEXT NOT NULL,"
            "    operator_npub TEXT NOT NULL,"
            "    PRIMARY KEY (group_id, operator_npub)"
            ")"
        ),
        f"CREATE INDEX IF NOT EXISTS {idx}idx_team_checkers_operator ON {t('team_checkers')}(operator_npub)",
    ]


class GroupStore:
    """Neon-backed teams. All state lives in Postgres."""

    def __init__(self, vault: Any) -> None:
        if getattr(vault, "_cipher", None) is None:
            raise GroupStoreUnavailable("the vault has no cipher; teams would be stored in the clear")
        self._vault = vault

    def _t(self, table: str) -> str:
        return self._vault._t(table)

    async def _rows(self, query: str, params: list[Any]) -> list[dict[str, Any]]:
        result = await self._vault._execute(query, params)
        return list(result.get("rows") or [])

    def _open(self, sealed: str) -> dict[str, Any]:
        opened = json.loads(self._vault._decrypt(sealed))
        return opened if isinstance(opened, dict) else {}

    def _seal(self, data: dict[str, Any]) -> str:
        return self._vault._encrypt(json.dumps(data, separators=(",", ":")))

    def _group_row(self, row: dict[str, Any]) -> dict[str, Any]:
        data = self._open(row["data_enc"])
        team_id = row["group_id"]
        return {
            "group_id": team_id,
            "team_id": team_id,
            "owner_npub": row["owner_npub"],
            "kind": row.get("kind") or "",
            "name": data.get("name") or "",
            "created_at": int(row["created_at"]),
            "parent_id": row.get("parent_id") or "",
        }

    async def create(
        self, owner_npub: str, *, name: str, kind: str, envelope: str, expires_at: int, role: str,
        group_id: str = "", parent_id: str = "",
    ) -> dict[str, Any]:
        """Create a team and record the owner as its first active member."""
        group_id = group_id or new_group_id()
        now = now_int()
        await self._vault._execute(
            f"INSERT INTO {self._t('groups')} (group_id, owner_npub, kind, data_enc, created_at, parent_id) "
            "VALUES ($1, $2, $3, $4, $5, $6)",
            [group_id, owner_npub, kind, self._seal({"name": name}), now, parent_id or ""],
        )
        await self._vault._execute(
            f"INSERT INTO {self._t('group_members')} "
            "(group_id, member_npub, role, status, envelope_enc, invited_by, expires_at, "
            "custodian_npub, membership_ttl) "
            "VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)",
            [group_id, owner_npub, role, "active", self._vault._encrypt(envelope), owner_npub,
             int(expires_at), "", 0],
        )
        return {
            "group_id": group_id, "team_id": group_id, "owner_npub": owner_npub, "kind": kind,
            "name": name, "created_at": now, "parent_id": parent_id or "",
        }

    async def get(self, group_id: str) -> dict[str, Any] | None:
        rows = await self._rows(
            f"SELECT group_id, owner_npub, kind, data_enc, created_at, parent_id FROM {self._t('groups')} "
            "WHERE group_id = $1",
            [group_id],
        )
        return self._group_row(rows[0]) if rows else None

    async def list_children(
        self, parent_id: str, *, limit: int = DEFAULT_PAGE, offset: int = 0, kind: str = "",
    ) -> dict[str, Any]:
        """One page of teams whose parent is *parent_id*."""
        size, skip = page_bounds(limit, offset)
        kind_clean = str(kind or "")
        if kind_clean:
            counted = await self._rows(
                f"SELECT COUNT(*) AS n FROM {self._t('groups')} WHERE parent_id = $1 AND kind = $2",
                [parent_id, kind_clean],
            )
            rows = await self._rows(
                f"SELECT group_id, owner_npub, kind, data_enc, created_at, parent_id FROM {self._t('groups')} "
                "WHERE parent_id = $1 AND kind = $2 ORDER BY created_at, group_id LIMIT $3 OFFSET $4",
                [parent_id, kind_clean, size, skip],
            )
        else:
            counted = await self._rows(
                f"SELECT COUNT(*) AS n FROM {self._t('groups')} WHERE parent_id = $1",
                [parent_id],
            )
            rows = await self._rows(
                f"SELECT group_id, owner_npub, kind, data_enc, created_at, parent_id FROM {self._t('groups')} "
                "WHERE parent_id = $1 ORDER BY created_at, group_id LIMIT $2 OFFSET $3",
                [parent_id, size, skip],
            )
        total = int(counted[0]["n"]) if counted else 0
        return {"groups": [self._group_row(r) for r in rows], "total": total, "limit": size, "offset": skip}

    async def list_owned(self, owner_npub: str) -> list[dict[str, Any]]:
        rows = await self._rows(
            f"SELECT group_id, owner_npub, kind, data_enc, created_at, parent_id FROM {self._t('groups')} "
            "WHERE owner_npub = $1 ORDER BY created_at, group_id",
            [owner_npub],
        )
        return [self._group_row(r) for r in rows]

    async def list_for_member(
        self, member_npub: str, *, limit: int = DEFAULT_PAGE, offset: int = 0, kind: str = "",
    ) -> dict[str, Any]:
        """One page of teams *member_npub* belongs to (active memberships)."""
        size, skip = page_bounds(limit, offset)
        now = now_int()
        kind_clean = str(kind or "")
        if kind_clean:
            counted = await self._rows(
                f"SELECT COUNT(*) AS n FROM {self._t('group_members')} m "
                f"JOIN {self._t('groups')} g ON g.group_id = m.group_id "
                "WHERE m.member_npub = $1 AND m.status = $2 AND m.expires_at > $3 AND g.kind = $4",
                [member_npub, "active", now, kind_clean],
            )
            rows = await self._rows(
                f"SELECT g.group_id, g.owner_npub, g.kind, g.data_enc, g.created_at, g.parent_id, m.role "
                f"FROM {self._t('group_members')} m "
                f"JOIN {self._t('groups')} g ON g.group_id = m.group_id "
                "WHERE m.member_npub = $1 AND m.status = $2 AND m.expires_at > $3 AND g.kind = $4 "
                "ORDER BY g.created_at, g.group_id LIMIT $5 OFFSET $6",
                [member_npub, "active", now, kind_clean, size, skip],
            )
        else:
            counted = await self._rows(
                f"SELECT COUNT(*) AS n FROM {self._t('group_members')} m "
                f"JOIN {self._t('groups')} g ON g.group_id = m.group_id "
                "WHERE m.member_npub = $1 AND m.status = $2 AND m.expires_at > $3",
                [member_npub, "active", now],
            )
            rows = await self._rows(
                f"SELECT g.group_id, g.owner_npub, g.kind, g.data_enc, g.created_at, g.parent_id, m.role "
                f"FROM {self._t('group_members')} m "
                f"JOIN {self._t('groups')} g ON g.group_id = m.group_id "
                "WHERE m.member_npub = $1 AND m.status = $2 AND m.expires_at > $3 "
                "ORDER BY g.created_at, g.group_id LIMIT $4 OFFSET $5",
                [member_npub, "active", now, size, skip],
            )
        total = int(counted[0]["n"]) if counted else 0
        groups = [{**self._group_row(r), "role": r["role"]} for r in rows]
        return {"groups": groups, "total": total, "limit": size, "offset": skip}

    async def list_invites_for(
        self, member_npub: str, *, limit: int = DEFAULT_PAGE, offset: int = 0,
    ) -> dict[str, Any]:
        """One page of pending invites waiting for *member_npub* or their custodian."""
        size, skip = page_bounds(limit, offset)
        now = now_int()
        counted = await self._rows(
            f"SELECT COUNT(*) AS invited FROM {self._t('group_members')} m "
            f"JOIN {self._t('groups')} g ON g.group_id = m.group_id "
            "WHERE (m.member_npub = $1 OR m.custodian_npub = $1) AND m.status = $2 AND m.expires_at > $3",
            [member_npub, "invited", now],
        )
        total = int(counted[0]["invited"]) if counted else 0
        rows = await self._rows(
            f"SELECT m.group_id, m.member_npub, m.role, m.status, m.invited_by, m.expires_at, "
            f"m.custodian_npub, g.owner_npub "
            f"FROM {self._t('group_members')} m "
            f"JOIN {self._t('groups')} g ON g.group_id = m.group_id "
            "WHERE (m.member_npub = $1 OR m.custodian_npub = $1) AND m.status = $2 AND m.expires_at > $3 "
            "ORDER BY m.group_id LIMIT $4 OFFSET $5",
            [member_npub, "invited", now, size, skip],
        )
        invites = [
            {
                "group_id": r["group_id"],
                "team_id": r["group_id"],
                "member_npub": r["member_npub"],
                "role": r["role"],
                "status": r["status"],
                "invited_by": r.get("invited_by") or "",
                "expires_at": int(r["expires_at"]),
                "custodian_npub": r.get("custodian_npub") or "",
                "owner_npub": r["owner_npub"],
            }
            for r in rows
        ]
        return {"invites": invites, "total": total, "limit": size, "offset": skip}

    async def put_invite(
        self, group_id: str, member_npub: str, *, role: str, invited_by: str, expires_at: int,
        custodian_npub: str = "", membership_ttl: int = 0,
    ) -> bool:
        """Record a pending invite. False if that npub is already an active member."""
        current = await self.get_member(group_id, member_npub)
        if current is not None and current["status"] == "active" and current["expires_at"] > now_int():
            return False
        await self._vault._execute(
            f"INSERT INTO {self._t('group_members')} "
            "(group_id, member_npub, role, status, envelope_enc, invited_by, expires_at, "
            "custodian_npub, membership_ttl) "
            "VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) "
            "ON CONFLICT (group_id, member_npub) DO UPDATE SET "
            "role = EXCLUDED.role, status = EXCLUDED.status, envelope_enc = EXCLUDED.envelope_enc, "
            "invited_by = EXCLUDED.invited_by, expires_at = EXCLUDED.expires_at, "
            "custodian_npub = EXCLUDED.custodian_npub, membership_ttl = EXCLUDED.membership_ttl",
            [group_id, member_npub, role, "invited", self._vault._encrypt("{}"), invited_by,
             int(expires_at), custodian_npub or "", int(membership_ttl)],
        )
        return True

    async def get_member(self, group_id: str, member_npub: str) -> dict[str, Any] | None:
        rows = await self._rows(
            f"SELECT group_id, member_npub, role, status, envelope_enc, invited_by, expires_at, "
            f"custodian_npub, membership_ttl "
            f"FROM {self._t('group_members')} WHERE group_id = $1 AND member_npub = $2",
            [group_id, member_npub],
        )
        if not rows:
            return None
        row = rows[0]
        envelope = ""
        if row["status"] == "active" and int(row["expires_at"]) > now_int():
            envelope = self._vault._decrypt(row["envelope_enc"])
        return {
            "group_id": row["group_id"],
            "member_npub": row["member_npub"],
            "role": row["role"],
            "status": row["status"],
            "invited_by": row.get("invited_by") or "",
            "expires_at": int(row["expires_at"]),
            "custodian_npub": row.get("custodian_npub") or "",
            "membership_ttl": int(row.get("membership_ttl") or 0),
            "envelope": envelope,
        }

    async def activate(
        self, group_id: str, member_npub: str, *, envelope: str, expires_at: int,
    ) -> bool:
        """Turn a pending invite into an active membership. False if none was pending."""
        rows = await self._rows(
            f"UPDATE {self._t('group_members')} SET status = $1, envelope_enc = $2, expires_at = $3 "
            "WHERE group_id = $4 AND member_npub = $5 AND status = $6 RETURNING member_npub",
            ["active", self._vault._encrypt(envelope), int(expires_at), group_id, member_npub, "invited"],
        )
        return bool(rows)

    async def update_member(
        self, group_id: str, member_npub: str, *, role: str, envelope: str, expires_at: int,
    ) -> bool:
        """Re-sign an active membership. False if that npub is not an active member."""
        rows = await self._rows(
            f"UPDATE {self._t('group_members')} SET role = $1, envelope_enc = $2, expires_at = $3 "
            "WHERE group_id = $4 AND member_npub = $5 AND status = $6 RETURNING member_npub",
            [role, self._vault._encrypt(envelope), int(expires_at), group_id, member_npub, "active"],
        )
        return bool(rows)

    async def set_owner(self, group_id: str, owner_npub: str) -> bool:
        rows = await self._rows(
            f"UPDATE {self._t('groups')} SET owner_npub = $1 WHERE group_id = $2 RETURNING group_id",
            [owner_npub, group_id],
        )
        return bool(rows)

    async def drop_invite(self, group_id: str, member_npub: str) -> bool:
        rows = await self._rows(
            f"DELETE FROM {self._t('group_members')} "
            "WHERE group_id = $1 AND member_npub = $2 AND status = $3 RETURNING member_npub",
            [group_id, member_npub, "invited"],
        )
        return bool(rows)

    async def remove_member(self, group_id: str, member_npub: str) -> bool:
        """Drop one membership, invited or active. True if a row was there."""
        rows = await self._rows(
            f"DELETE FROM {self._t('group_members')} "
            "WHERE group_id = $1 AND member_npub = $2 RETURNING member_npub",
            [group_id, member_npub],
        )
        return bool(rows)

    async def count_active(self, group_id: str) -> int:
        counted = await self._rows(
            f"SELECT COUNT(*) AS n FROM {self._t('group_members')} "
            "WHERE group_id = $1 AND status = $2 AND expires_at > $3",
            [group_id, "active", now_int()],
        )
        return int(counted[0]["n"]) if counted else 0

    async def list_members(
        self, group_id: str, *, limit: int = DEFAULT_PAGE, offset: int = 0, status: str = "active",
    ) -> dict[str, Any]:
        """One page of memberships in *group_id*. Never the envelope."""
        size, skip = page_bounds(limit, offset)
        now = now_int()
        if status == "active":
            counted = await self._rows(
                f"SELECT COUNT(*) AS n FROM {self._t('group_members')} "
                "WHERE group_id = $1 AND status = $2 AND expires_at > $3",
                [group_id, "active", now],
            )
            rows = await self._rows(
                f"SELECT member_npub, role, status, invited_by, expires_at, custodian_npub "
                f"FROM {self._t('group_members')} "
                "WHERE group_id = $1 AND status = $2 AND expires_at > $3 "
                "ORDER BY member_npub LIMIT $4 OFFSET $5",
                [group_id, "active", now, size, skip],
            )
        else:
            counted = await self._rows(
                f"SELECT COUNT(*) AS n FROM {self._t('group_members')} "
                "WHERE group_id = $1 AND status = $2",
                [group_id, status],
            )
            rows = await self._rows(
                f"SELECT member_npub, role, status, invited_by, expires_at, custodian_npub "
                f"FROM {self._t('group_members')} "
                "WHERE group_id = $1 AND status = $2 "
                "ORDER BY member_npub LIMIT $3 OFFSET $4",
                [group_id, status, size, skip],
            )
        total = int(counted[0]["n"]) if counted else 0
        members = [
            {
                "member_npub": r["member_npub"],
                "role": r["role"],
                "status": r["status"],
                "invited_by": r.get("invited_by") or "",
                "expires_at": int(r["expires_at"]),
                "custodian_npub": r.get("custodian_npub") or "",
            }
            for r in rows
        ]
        return {"members": members, "total": total, "limit": size, "offset": skip}

    async def add_checker(self, group_id: str, operator_npub: str) -> bool:
        await self._vault._execute(
            f"INSERT INTO {self._t('team_checkers')} (group_id, operator_npub) "
            "VALUES ($1, $2) ON CONFLICT (group_id, operator_npub) DO NOTHING",
            [group_id, operator_npub],
        )
        return True

    async def remove_checker(self, group_id: str, operator_npub: str) -> bool:
        rows = await self._rows(
            f"DELETE FROM {self._t('team_checkers')} "
            "WHERE group_id = $1 AND operator_npub = $2 RETURNING operator_npub",
            [group_id, operator_npub],
        )
        return bool(rows)

    async def has_checker(self, group_id: str, operator_npub: str) -> bool:
        rows = await self._rows(
            f"SELECT operator_npub FROM {self._t('team_checkers')} "
            "WHERE group_id = $1 AND operator_npub = $2",
            [group_id, operator_npub],
        )
        return bool(rows)

    async def list_checkers(
        self, group_id: str, *, limit: int = DEFAULT_PAGE, offset: int = 0,
    ) -> dict[str, Any]:
        size, skip = page_bounds(limit, offset)
        counted = await self._rows(
            f"SELECT COUNT(*) AS n FROM {self._t('team_checkers')} WHERE group_id = $1",
            [group_id],
        )
        total = int(counted[0]["n"]) if counted else 0
        rows = await self._rows(
            f"SELECT operator_npub FROM {self._t('team_checkers')} WHERE group_id = $1 "
            "ORDER BY operator_npub LIMIT $2 OFFSET $3",
            [group_id, size, skip],
        )
        return {
            "checkers": [r["operator_npub"] for r in rows],
            "total": total, "limit": size, "offset": skip,
        }

    async def dissolve(self, group_id: str) -> bool:
        """Drop the team and every membership. True if the team was there."""
        await self._vault._execute(
            f"DELETE FROM {self._t('team_checkers')} WHERE group_id = $1", [group_id],
        )
        await self._vault._execute(
            f"DELETE FROM {self._t('group_members')} WHERE group_id = $1", [group_id],
        )
        rows = await self._rows(
            f"DELETE FROM {self._t('groups')} WHERE group_id = $1 RETURNING group_id",
            [group_id],
        )
        return bool(rows)

    async def drop_npub(self, npub: str) -> None:
        """Forget this npub: leave every team, and dissolve an owned team only when they are its sole member."""
        owned = await self._rows(
            f"SELECT group_id FROM {self._t('groups')} WHERE owner_npub = $1", [npub],
        )
        for row in owned:
            gid = row["group_id"]
            if await self.count_active(gid) <= 1:
                await self.dissolve(gid)
            else:
                await self.remove_member(gid, npub)
        await self._vault._execute(
            f"DELETE FROM {self._t('group_members')} WHERE member_npub = $1", [npub],
        )
