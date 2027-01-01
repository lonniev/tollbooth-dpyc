"""Shared NeonVault domain-persistence helper for DPYC operators.

Operators (``taxsort-mcp``, ``optionality-mcp``, ``excalibur-mcp``, and peers)
previously each carried an identical suite of helpers — ``_get_vault`` /
``_qualify`` / ``execute`` / ``fetch`` / ``fetchrow`` — that lazily obtain the
operator's ``NeonVault`` from ``OperatorRuntime.vault()``, apply domain DDL
once, rewrite bare table names to their schema-qualified form, and dispatch
SQL through ``vault._execute``. That boilerplate belongs here so those
services import it instead of reimplementing it.

This is the domain-table counterpart of :mod:`tollbooth.neon_http` (the
lightweight SQL-over-HTTP client for community utilities that do not hold a
``NeonVault``). Operators already have a vault; they need the lazy get +
qualify + execute layer on top of it.

Usage::

    from tollbooth.neon_persistence import NeonPersistence

    async def _obtain_vault():
        from server import runtime
        return await runtime.vault()

    async def _ensure_domain_schema(vault):
        t = vault._t
        await vault._execute(
            f"CREATE TABLE IF NOT EXISTS {t('posts')} ("
            "  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),"
            "  npub TEXT NOT NULL"
            ")"
        )

    db = NeonPersistence(
        get_vault=_obtain_vault,
        ensure_domain_schema=_ensure_domain_schema,
        # bare name → physical table name (or a sequence of bare names that
        # map to themselves, as eXcalibur does with ``posts`` / ``snippets``)
        domain_tables={"sessions": "tax_sessions"},  # or ("posts", "snippets")
    )

    rows = await db.fetch("SELECT * FROM sessions WHERE owner_npub = $1", npub)

The methods ``_get_vault`` / ``_qualify`` are aliases of the public names so a
consumer can keep its existing private-helper call sites during the cutover.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from typing import Any

logger = logging.getLogger(__name__)

GetVault = Callable[[], Awaitable[Any]]
EnsureDomainSchema = Callable[[Any], Awaitable[None]]


class NeonPersistence:
    """Lazy NeonVault-backed domain persistence for a DPYC operator.

    Configuration
    ~~~~~~~~~~~~~
    - ``get_vault``: Zero-arg async callable that returns the operator's
      ``NeonVault`` (typically ``lambda: runtime.vault()``, with the
      ``runtime`` import deferred inside the callable to avoid circular
      imports at module load).
    - ``ensure_domain_schema``: Optional async callable ``(vault) -> None``
      that runs idempotent domain DDL. Invoked once on first successful
      vault acquisition. A failure is logged and retried on the next call
      (matching the historical operator pattern); the vault is still
      returned so a transient DDL blip does not pin the process broken.
    - ``domain_tables``: Bare table names that ``qualify`` rewrites into
      schema-qualified physical names via ``vault._t``. Accepts either a
      mapping ``{bare: physical}`` (TaxSort / Optionality rename bare names
      into a namespaced physical form) or a sequence of bare names that map
      to themselves (eXcalibur's ``posts`` / ``snippets`` shape).
    """

    def __init__(
        self,
        get_vault: GetVault,
        *,
        ensure_domain_schema: EnsureDomainSchema | None = None,
        domain_tables: Mapping[str, str] | Sequence[str] | None = None,
    ) -> None:
        self._get_vault_factory = get_vault
        self._ensure_domain_schema_fn = ensure_domain_schema
        self._domain_tables = _normalize_domain_tables(domain_tables)

        self._vault: Any | None = None
        self._schema_done = False
        self._schema_attempts = 0
        self._schema_lock = asyncio.Lock()
        # True only inside the domain DDL callable, so a statement it sends
        # through ``execute`` does not wait on the lock its own caller holds.
        self._in_schema: ContextVar[bool] = ContextVar(
            "neon_persistence_in_schema", default=False
        )

    # -- lifecycle -------------------------------------------------------------

    async def get_vault(self) -> Any:
        """Return the operator's NeonVault, applying domain schema once.

        Cached for the process lifetime of this helper. Concurrent first
        callers each call the factory, which is expected to return the same
        runtime-owned vault. They then share one run of the domain DDL: nobody
        gets the vault back while that DDL is still running, so a first query
        cannot reach a table that does not exist yet. If the DDL fails, the
        callers that waited on it get the vault anyway and the next call retries.
        """
        if self._vault is None:
            vault = await self._get_vault_factory()
            self._vault = vault
            logger.info(
                "Vault obtained, schema_prefix=%s",
                getattr(vault, "_schema_prefix", ""),
            )
        else:
            vault = self._vault

        if (
            self._ensure_domain_schema_fn is not None
            and not self._schema_done
            and not self._in_schema.get()
        ):
            await self._ensure_schema_once(vault, self._ensure_domain_schema_fn)

        return vault

    async def _ensure_schema_once(
        self, vault: Any, ensure: EnsureDomainSchema
    ) -> None:
        """Run the domain DDL, or wait for the run already in progress."""
        attempts_seen = self._schema_attempts
        async with self._schema_lock:
            if self._schema_done or self._schema_attempts != attempts_seen:
                return  # another caller's run finished while this one waited
            token = self._in_schema.set(True)
            try:
                await ensure(vault)
                self._schema_done = True
                logger.info("Domain schema ensured")
            except Exception as exc:  # noqa: BLE001
                logger.error("Domain schema init failed: %s", exc)
            finally:
                self._in_schema.reset(token)
            # Not reached when this caller is cancelled: a waiter then runs it.
            self._schema_attempts += 1

    # -- qualify ---------------------------------------------------------------

    def qualify(self, query: str) -> str:
        """Rewrite bare domain table names to their schema-qualified form.

        No-op when the vault has not been obtained yet (there is no schema
        prefix to apply) or when no ``domain_tables`` were configured.
        Already-qualified names (``schema.table``) and suffix matches
        (``myposts`` vs ``posts``) are left alone.
        """
        vault = self._vault
        if vault is None or not self._domain_tables:
            return query

        q = query
        for bare, physical in self._domain_tables.items():
            qualified = vault._t(physical)
            q = re.sub(
                rf"(?<![.\w]){re.escape(bare)}(?=[\s(,;)]|$)",
                qualified,
                q,
            )
        return q

    # -- SQL -------------------------------------------------------------------

    async def execute(self, query: str, *args: Any) -> dict[str, Any]:
        """Qualify *query* and dispatch through ``vault._execute``.

        Returns the Neon result dict (``rows``, ``rowCount``, ``command``, …).
        """
        vault = await self.get_vault()
        q = self.qualify(query)
        logger.debug("execute: %s | args=%s", q[:150], list(args)[:3])
        return await vault._execute(q, list(args))

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        """``execute`` then return the ``rows`` list (empty on miss)."""
        result = await self.execute(query, *args)
        return list(result.get("rows") or [])

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        """``fetch`` then return the first row, or ``None``."""
        rows = await self.fetch(query, *args)
        return rows[0] if rows else None

    async def executemany(
        self, query: str, args_list: Sequence[Sequence[Any]]
    ) -> None:
        """Run *query* once per argument list (qualify once, dispatch each)."""
        vault = await self.get_vault()
        q = self.qualify(query)
        for args in args_list:
            await vault._execute(q, list(args))

    # Underscore aliases — match the historical private helpers that
    # operators already call, so a cutover is a rename of the owner object
    # rather than every call site.
    _get_vault = get_vault
    _qualify = qualify


def _normalize_domain_tables(
    domain_tables: Mapping[str, str] | Sequence[str] | None,
) -> dict[str, str]:
    """Accept ``{bare: physical}`` or a sequence of bare names → identity map."""
    if domain_tables is None:
        return {}
    if isinstance(domain_tables, Mapping):
        return dict(domain_tables)
    # A bare str is a Sequence[str] of characters — refuse it so a typo
    # ("posts") does not silently register p/o/s/t/s as table names.
    if isinstance(domain_tables, str):
        raise TypeError(
            "domain_tables must be a mapping or a sequence of table names, "
            f"not a bare string: {domain_tables!r}"
        )
    return {name: name for name in domain_tables}


__all__ = ["NeonPersistence"]
