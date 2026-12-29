"""Neon persistence for role-scoped groups and their memberships.

A *group* is owned by one npub. Each membership is an Operator-signed
kind-30080 envelope (``identity_credential.sign_group_membership``). The
envelope is self-verifying; this store only finds it.

Pure persistence: the rules live in ``tools.groups`` and
``OperatorRuntime.require_group_role``. Names and envelopes are encrypted
with the vault's cipher. List methods take ``limit`` and ``offset``; there
is no fetch-all.
"""

from __future__ import annotations

import json
import secrets
import time
from typing import Any

from tollbooth.groups import DEFAULT_PAGE, page_bounds


class GroupStoreUnavailable(Exception):
    """The group store cannot answer; the caller should retry, never assume."""


def new_group_id() -> str:
    return secrets.token_hex(8)


def schema_statements(t: Any, idx: str) -> list[str]:
    """Groups, memberships (invited or active) and the indexes list tools use."""
    return [
        (
            f"CREATE TABLE IF NOT EXISTS {t('groups')} ("
            "    group_id TEXT PRIMARY KEY,"
            "    owner_npub TEXT NOT NULL,"
            "    kind TEXT NOT NULL DEFAULT '',"
            "    data_enc TEXT NOT NULL,"
            "    created_at BIGINT NOT NULL"
            ")"
        ),
        f"CREATE INDEX IF NOT EXISTS {idx}idx_groups_owner ON {t('groups')}(owner_npub)",
        (
            f"CREATE TABLE IF NOT EXISTS {t('group_members')} ("
            "    group_id TEXT NOT NULL,"
            "    member_npub TEXT NOT NULL,"
            "    role TEXT NOT NULL,"
            "    status TEXT NOT NULL,"
            "    envelope_enc TEXT NOT NULL,"
            "    invited_by TEXT NOT NULL DEFAULT '',"
            "    expires_at BIGINT NOT NULL,"
            "    PRIMARY KEY (group_id, member_npub)"
            ")"
        ),
        f"CREATE INDEX IF NOT EXISTS {idx}idx_group_members_member ON {t('group_members')}(member_npub)",
        f"CREATE INDEX IF NOT EXISTS {idx}idx_group_members_group ON {t('group_members')}(group_id, status)",
    ]


class GroupStore:
    """Neon-backed groups. All state lives in Postgres."""

    def __init__(self, vault: Any) -> None:
        if getattr(vault, "_cipher", None) is None:
            raise GroupStoreUnavailable("the vault has no cipher; groups would be stored in the clear")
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
        return {
            "group_id": row["group_id"],
            "owner_npub": row["owner_npub"],
            "kind": row.get("kind") or "",
            "name": data.get("name") or "",
            "created_at": int(row["created_at"]),
        }

    async def create(
        self, owner_npub: str, *, name: str, kind: str, envelope: str, expires_at: int, role: str,
        group_id: str = "",
    ) -> dict[str, Any]:
        """Create a group and record the owner as its first active member."""
        group_id = group_id or new_group_id()
        now = int(time.time())
        await self._vault._execute(
            f"INSERT INTO {self._t('groups')} (group_id, owner_npub, kind, data_enc, created_at) "
            "VALUES ($1, $2, $3, $4, $5)",
            [group_id, owner_npub, kind, self._seal({"name": name}), now],
        )
        await self._vault._execute(
            f"INSERT INTO {self._t('group_members')} "
            "(group_id, member_npub, role, status, envelope_enc, invited_by, expires_at) "
            "VALUES ($1, $2, $3, $4, $5, $6, $7)",
            [group_id, owner_npub, role, "active", self._vault._encrypt(envelope), owner_npub, int(expires_at)],
        )
        return {
            "group_id": group_id, "owner_npub": owner_npub, "kind": kind,
            "name": name, "created_at": now,
        }

    async def get(self, group_id: str) -> dict[str, Any] | None:
        rows = await self._rows(
            f"SELECT group_id, owner_npub, kind, data_enc, created_at FROM {self._t('groups')} "
            "WHERE group_id = $1",
            [group_id],
        )
        return self._group_row(rows[0]) if rows else None

    async def list_for_member(
        self, member_npub: str, *, limit: int = DEFAULT_PAGE, offset: int = 0,
    ) -> dict[str, Any]:
        """One page of groups *member_npub* belongs to (active memberships)."""
        size, skip = page_bounds(limit, offset)
        now = int(time.time())
        counted = await self._rows(
            f"SELECT COUNT(*) AS n FROM {self._t('group_members')} m "
            f"JOIN {self._t('groups')} g ON g.group_id = m.group_id "
            "WHERE m.member_npub = $1 AND m.status = $2 AND m.expires_at > $3",
            [member_npub, "active", now],
        )
        total = int(counted[0]["n"]) if counted else 0
        rows = await self._rows(
            f"SELECT g.group_id, g.owner_npub, g.kind, g.data_enc, g.created_at, m.role "
            f"FROM {self._t('group_members')} m "
            f"JOIN {self._t('groups')} g ON g.group_id = m.group_id "
            "WHERE m.member_npub = $1 AND m.status = $2 AND m.expires_at > $3 "
            "ORDER BY g.created_at, g.group_id LIMIT $4 OFFSET $5",
            [member_npub, "active", now, size, skip],
        )
        groups = [{**self._group_row(r), "role": r["role"]} for r in rows]
        return {"groups": groups, "total": total, "limit": size, "offset": skip}

    async def list_invites_for(
        self, member_npub: str, *, limit: int = DEFAULT_PAGE, offset: int = 0,
    ) -> dict[str, Any]:
        """One page of pending invites waiting for *member_npub*."""
        size, skip = page_bounds(limit, offset)
        now = int(time.time())
        counted = await self._rows(
            f"SELECT COUNT(*) AS invited FROM {self._t('group_members')} m "
            f"JOIN {self._t('groups')} g ON g.group_id = m.group_id "
            "WHERE m.member_npub = $1 AND m.status = $2 AND m.expires_at > $3",
            [member_npub, "invited", now],
        )
        total = int(counted[0]["invited"]) if counted else 0
        rows = await self._rows(
            f"SELECT m.group_id, m.role, m.status, m.invited_by, m.expires_at, g.owner_npub "
            f"FROM {self._t('group_members')} m "
            f"JOIN {self._t('groups')} g ON g.group_id = m.group_id "
            "WHERE m.member_npub = $1 AND m.status = $2 AND m.expires_at > $3 "
            "ORDER BY m.group_id LIMIT $4 OFFSET $5",
            [member_npub, "invited", now, size, skip],
        )
        invites = [
            {
                "group_id": r["group_id"],
                "role": r["role"],
                "status": r["status"],
                "invited_by": r.get("invited_by") or "",
                "expires_at": int(r["expires_at"]),
                "owner_npub": r["owner_npub"],
            }
            for r in rows
        ]
        return {"invites": invites, "total": total, "limit": size, "offset": skip}

    async def put_invite(
        self, group_id: str, member_npub: str, *, role: str, invited_by: str, expires_at: int,
    ) -> bool:
        """Record a pending invite. False if that npub is already an active member."""
        current = await self.get_member(group_id, member_npub)
        if current is not None and current["status"] == "active" and current["expires_at"] > int(time.time()):
            return False
        await self._vault._execute(
            f"INSERT INTO {self._t('group_members')} "
            "(group_id, member_npub, role, status, envelope_enc, invited_by, expires_at) "
            "VALUES ($1, $2, $3, $4, $5, $6, $7) "
            "ON CONFLICT (group_id, member_npub) DO UPDATE SET "
            "role = EXCLUDED.role, status = EXCLUDED.status, envelope_enc = EXCLUDED.envelope_enc, "
            "invited_by = EXCLUDED.invited_by, expires_at = EXCLUDED.expires_at",
            [group_id, member_npub, role, "invited", self._vault._encrypt("{}"), invited_by, int(expires_at)],
        )
        return True

    async def get_member(self, group_id: str, member_npub: str) -> dict[str, Any] | None:
        rows = await self._rows(
            f"SELECT group_id, member_npub, role, status, envelope_enc, invited_by, expires_at "
            f"FROM {self._t('group_members')} WHERE group_id = $1 AND member_npub = $2",
            [group_id, member_npub],
        )
        if not rows:
            return None
        row = rows[0]
        envelope = ""
        if row["status"] == "active" and int(row["expires_at"]) > int(time.time()):
            envelope = self._vault._decrypt(row["envelope_enc"])
        return {
            "group_id": row["group_id"],
            "member_npub": row["member_npub"],
            "role": row["role"],
            "status": row["status"],
            "invited_by": row.get("invited_by") or "",
            "expires_at": int(row["expires_at"]),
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

    async def list_members(
        self, group_id: str, *, limit: int = DEFAULT_PAGE, offset: int = 0, status: str = "active",
    ) -> dict[str, Any]:
        """One page of memberships in *group_id*. Never the envelope."""
        size, skip = page_bounds(limit, offset)
        now = int(time.time())
        if status == "active":
            counted = await self._rows(
                f"SELECT COUNT(*) AS n FROM {self._t('group_members')} "
                "WHERE group_id = $1 AND status = $2 AND expires_at > $3",
                [group_id, "active", now],
            )
            rows = await self._rows(
                f"SELECT member_npub, role, status, invited_by, expires_at FROM {self._t('group_members')} "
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
                f"SELECT member_npub, role, status, invited_by, expires_at FROM {self._t('group_members')} "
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
            }
            for r in rows
        ]
        return {"members": members, "total": total, "limit": size, "offset": skip}

    async def dissolve(self, group_id: str) -> bool:
        """Drop the group and every membership. True if the group was there."""
        await self._vault._execute(
            f"DELETE FROM {self._t('group_members')} WHERE group_id = $1", [group_id],
        )
        rows = await self._rows(
            f"DELETE FROM {self._t('groups')} WHERE group_id = $1 RETURNING group_id",
            [group_id],
        )
        return bool(rows)

    async def drop_npub(self, npub: str) -> None:
        """Forget this npub: leave every group, and dissolve every group it owns."""
        owned = await self._rows(
            f"SELECT group_id FROM {self._t('groups')} WHERE owner_npub = $1", [npub],
        )
        for row in owned:
            await self.dissolve(row["group_id"])
        await self._vault._execute(
            f"DELETE FROM {self._t('group_members')} WHERE member_npub = $1", [npub],
        )
