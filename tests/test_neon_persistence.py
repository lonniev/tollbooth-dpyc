"""Tests for tollbooth.neon_persistence — shared NeonVault domain helper.

Confirms the shared helper operators (taxsort, optionality, excalibur) are
expected to import instead of reimplementing ``_get_vault`` / ``_qualify`` /
``execute`` / ``fetch`` / ``fetchrow``.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tollbooth.neon_persistence import NeonPersistence


class _FakeVault:
    """Minimal stand-in for NeonVault: schema prefix + ``_execute`` / ``_t``."""

    def __init__(self, schema_prefix: str = "op_") -> None:
        self._schema_prefix = schema_prefix
        self._execute = AsyncMock(return_value={"rows": [{"n": 1}], "rowCount": 1})

    def _t(self, table: str) -> str:
        return f"{self._schema_prefix}{table}"


@pytest.fixture
def vault() -> _FakeVault:
    return _FakeVault()


@pytest.fixture
def obtain(vault: _FakeVault):
    async def _obtain() -> _FakeVault:
        return vault

    return _obtain


class TestMissingModuleIsTheDefect:
    """Confirming artifact: the shared helper must be importable."""

    def test_module_exports_neon_persistence(self) -> None:
        assert NeonPersistence is not None


class TestGetVault:
    @pytest.mark.asyncio
    async def test_lazy_vault_from_factory(self, obtain, vault: _FakeVault) -> None:
        db = NeonPersistence(get_vault=obtain)
        got = await db.get_vault()
        assert got is vault
        # Second call reuses the cached vault.
        assert await db.get_vault() is vault

    @pytest.mark.asyncio
    async def test_ensure_domain_schema_runs_once(
        self, obtain, vault: _FakeVault
    ) -> None:
        calls: list[Any] = []

        async def ensure(v: Any) -> None:
            calls.append(v)

        db = NeonPersistence(get_vault=obtain, ensure_domain_schema=ensure)
        await db.get_vault()
        await db.get_vault()
        assert calls == [vault]

    @pytest.mark.asyncio
    async def test_schema_failure_retries_next_call(
        self, obtain, vault: _FakeVault
    ) -> None:
        attempts = {"n": 0}

        async def ensure(v: Any) -> None:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("DDL boom")

        db = NeonPersistence(get_vault=obtain, ensure_domain_schema=ensure)
        # First call swallows the schema error (operator pattern) and still
        # returns the vault so a subsequent call can retry schema prep.
        got = await db.get_vault()
        assert got is vault
        assert attempts["n"] == 1

        await db.get_vault()
        assert attempts["n"] == 2

    @pytest.mark.asyncio
    async def test_concurrent_first_callers_wait_for_the_schema(
        self, obtain, vault: _FakeVault
    ) -> None:
        started, release = asyncio.Event(), asyncio.Event()
        runs = 0

        async def ensure(v: Any) -> None:
            nonlocal runs
            runs += 1
            started.set()
            await release.wait()

        db = NeonPersistence(get_vault=obtain, ensure_domain_schema=ensure)
        first = asyncio.create_task(db.fetch("SELECT 1"))
        await started.wait()
        second = asyncio.create_task(db.fetch("SELECT 2"))
        for _ in range(5):
            await asyncio.sleep(0)
        # The tables do not exist yet, so no query may have been sent.
        vault._execute.assert_not_awaited()

        release.set()
        await asyncio.gather(first, second)
        assert vault._execute.await_count == 2
        assert runs == 1

    @pytest.mark.asyncio
    async def test_waiters_share_one_failed_attempt(
        self, obtain, vault: _FakeVault
    ) -> None:
        runs = 0

        async def ensure(v: Any) -> None:
            nonlocal runs
            runs += 1
            await asyncio.sleep(0)
            raise RuntimeError("DDL boom")

        db = NeonPersistence(get_vault=obtain, ensure_domain_schema=ensure)
        got = await asyncio.gather(*(db.get_vault() for _ in range(3)))
        assert got == [vault] * 3
        assert runs == 1
        await db.get_vault()
        assert runs == 2

    @pytest.mark.asyncio
    async def test_cancelled_schema_run_is_retried(
        self, obtain, vault: _FakeVault
    ) -> None:
        started = asyncio.Event()
        runs = 0

        async def ensure(v: Any) -> None:
            nonlocal runs
            runs += 1
            if runs == 1:
                started.set()
                await asyncio.Event().wait()

        db = NeonPersistence(get_vault=obtain, ensure_domain_schema=ensure)
        first = asyncio.create_task(db.get_vault())
        await started.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert await db.get_vault() is vault
        assert runs == 2

    @pytest.mark.asyncio
    async def test_schema_may_use_execute(self, obtain, vault: _FakeVault) -> None:
        async def ensure(v: Any) -> None:
            await db.execute("CREATE TABLE IF NOT EXISTS posts (id INT)")

        db = NeonPersistence(
            get_vault=obtain, ensure_domain_schema=ensure, domain_tables=("posts",)
        )
        await asyncio.wait_for(db.get_vault(), timeout=5)
        vault._execute.assert_awaited_once_with(
            "CREATE TABLE IF NOT EXISTS op_posts (id INT)", []
        )

    @pytest.mark.asyncio
    async def test_underscore_get_vault_alias(self, obtain, vault: _FakeVault) -> None:
        db = NeonPersistence(get_vault=obtain)
        assert await db._get_vault() is vault


class TestQualify:
    def test_rewrites_renamed_tables(self, obtain, vault: _FakeVault) -> None:
        db = NeonPersistence(
            get_vault=obtain,
            domain_tables={"sessions": "tax_sessions", "rules": "tax_rules"},
        )
        db._vault = vault  # qualify needs the vault for the schema prefix
        # Matches the operator regex: bare names followed by space/paren/comma
        # are rewritten; ``table.column`` forms are left for the caller to alias.
        q = db.qualify(
            "SELECT * FROM sessions s JOIN rules r ON r.id = s.id WHERE s.id = $1"
        )
        assert q == (
            "SELECT * FROM op_tax_sessions s JOIN op_tax_rules r "
            "ON r.id = s.id WHERE s.id = $1"
        )

    def test_sequence_tables_map_to_themselves(
        self, obtain, vault: _FakeVault
    ) -> None:
        db = NeonPersistence(
            get_vault=obtain,
            domain_tables=("posts", "snippets"),
        )
        db._vault = vault
        q = db.qualify("SELECT id FROM posts WHERE id IN (SELECT post_id FROM snippets)")
        assert q == (
            "SELECT id FROM op_posts WHERE id IN (SELECT post_id FROM op_snippets)"
        )

    def test_leaves_query_alone_before_vault(
        self, obtain
    ) -> None:
        db = NeonPersistence(
            get_vault=obtain,
            domain_tables={"sessions": "tax_sessions"},
        )
        assert db.qualify("SELECT * FROM sessions") == "SELECT * FROM sessions"

    def test_does_not_rewrite_schema_qualified_or_suffix(
        self, obtain, vault: _FakeVault
    ) -> None:
        db = NeonPersistence(
            get_vault=obtain,
            domain_tables={"posts": "posts"},
        )
        db._vault = vault
        # Already qualified — leave alone.
        assert "other.posts" in db.qualify("SELECT * FROM other.posts")
        # Suffix match — leave alone.
        assert "myposts" in db.qualify("SELECT * FROM myposts")

    def test_underscore_qualify_alias(self, obtain, vault: _FakeVault) -> None:
        db = NeonPersistence(get_vault=obtain, domain_tables={"posts": "posts"})
        db._vault = vault
        assert db._qualify("SELECT 1 FROM posts") == "SELECT 1 FROM op_posts"


class TestExecuteFetch:
    @pytest.mark.asyncio
    async def test_execute_qualifies_and_dispatches(
        self, obtain, vault: _FakeVault
    ) -> None:
        db = NeonPersistence(
            get_vault=obtain,
            domain_tables={"posts": "posts"},
        )
        vault._execute = AsyncMock(
            return_value={"rows": [{"id": "a"}], "rowCount": 1}
        )

        result = await db.execute("SELECT id FROM posts WHERE npub = $1", "npub1abc")
        assert result["rows"] == [{"id": "a"}]
        vault._execute.assert_awaited_once_with(
            "SELECT id FROM op_posts WHERE npub = $1",
            ["npub1abc"],
        )

    @pytest.mark.asyncio
    async def test_fetch_returns_rows(self, obtain, vault: _FakeVault) -> None:
        db = NeonPersistence(get_vault=obtain)
        vault._execute = AsyncMock(
            return_value={"rows": [{"a": 1}, {"a": 2}], "rowCount": 2}
        )
        rows = await db.fetch("SELECT 1")
        assert rows == [{"a": 1}, {"a": 2}]

    @pytest.mark.asyncio
    async def test_fetchrow_returns_first_or_none(
        self, obtain, vault: _FakeVault
    ) -> None:
        db = NeonPersistence(get_vault=obtain)
        vault._execute = AsyncMock(return_value={"rows": [{"a": 1}]})
        assert await db.fetchrow("SELECT 1") == {"a": 1}

        vault._execute = AsyncMock(return_value={"rows": []})
        assert await db.fetchrow("SELECT 1") is None

    @pytest.mark.asyncio
    async def test_executemany_runs_each_arg_list(
        self, obtain, vault: _FakeVault
    ) -> None:
        db = NeonPersistence(
            get_vault=obtain,
            domain_tables={"posts": "posts"},
        )
        vault._execute = AsyncMock(return_value={"rows": [], "rowCount": 1})
        await db.executemany(
            "INSERT INTO posts(id) VALUES ($1)",
            [["a"], ["b"]],
        )
        assert vault._execute.await_count == 2
        vault._execute.assert_any_await("INSERT INTO op_posts(id) VALUES ($1)", ["a"])
        vault._execute.assert_any_await("INSERT INTO op_posts(id) VALUES ($1)", ["b"])
