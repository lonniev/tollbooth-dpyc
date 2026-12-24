"""Shared Neon SQL-over-HTTP client primitive.

Community utilities (``tollbooth-shortlinks``, ``tollbooth-oauth2-collector``,
and peers) previously each carried an identical trio of helpers —
``_get_client`` / ``_execute`` / ``_ensure_schema`` — that open an httpx
client against Neon's SQL-over-HTTP API, POST parameterized statements, and
idempotently apply a local DDL. That boilerplate belongs here so those
services import it instead of reimplementing it.

Neon HTTP API
~~~~~~~~~~~~~
- Endpoint: ``https://{host}/sql`` (derived from the Postgres connection string)
- Auth: ``Neon-Connection-String`` header with the full connection string
- Request: ``{"query": "SELECT $1::text", "params": ["hello"]}``
- Response: ``{"fields": [...], "rows": [{"text": "hello"}], "rowCount": 1, ...}``

Usage::

    from tollbooth.neon_http import NeonHttp

    neon = NeonHttp(
        env_var="NEON_SHORTLINKS_URL",
        schema_sql='''
            CREATE TABLE IF NOT EXISTS shortlinks (
                slug TEXT PRIMARY KEY,
                url TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        ''',
    )

    result = await neon.execute("SELECT url FROM shortlinks WHERE slug = $1", [slug])

The methods ``_get_client``, ``_execute``, and ``_ensure_schema`` are aliases
of the public names so a consumer can keep its existing private-helper call
sites during the cutover.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)


class NeonHttpError(Exception):
    """Raised when a Neon SQL-over-HTTP call fails.

    ``code`` carries the Postgres SQLSTATE when Neon supplied one (else ``""``).
    ``status`` carries the HTTP status of the Neon REST gateway response when
    the failure was HTTP-level (``0`` for a SQL error returned in a 200 body).
    """

    def __init__(self, message: str, code: str = "", status: int = 0) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class NeonHttp:
    """Lazy Neon SQL-over-HTTP client for lightweight community utilities.

    Configuration
    ~~~~~~~~~~~~~
    - ``database_url``: Postgres connection string. When omitted, read from
      ``os.environ[env_var]`` on first use.
    - ``env_var``: Environment variable name holding the connection string
      (default ``NEON_DATABASE_URL``).
    - ``schema_sql``: One DDL string or a sequence of them, applied once on
      first client use via ``ensure_schema``. ``None`` skips schema prep.
    - ``http_endpoint``: Optional explicit ``https://{host}/sql`` URL. When
      omitted, derived from the connection-string host.
    """

    def __init__(
        self,
        database_url: str | None = None,
        *,
        env_var: str = "NEON_DATABASE_URL",
        schema_sql: str | Sequence[str] | None = None,
        http_endpoint: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._database_url = database_url
        self._env_var = env_var
        if schema_sql is None:
            self._schema_statements: tuple[str, ...] = ()
        elif isinstance(schema_sql, str):
            self._schema_statements = (schema_sql,)
        else:
            self._schema_statements = tuple(schema_sql)
        self._http_endpoint_override = (
            http_endpoint.rstrip("/") if http_endpoint else None
        )
        self._timeout = timeout

        self._client: httpx.AsyncClient | None = None
        self._endpoint: str | None = None
        self._schema_ensured = False

    # -- lifecycle -------------------------------------------------------------

    def _resolve_database_url(self) -> str:
        if self._database_url:
            return self._database_url
        value = os.environ.get(self._env_var, "")
        if not value:
            raise RuntimeError(
                f"{self._env_var} environment variable is required"
            )
        return value

    def _derive_endpoint(self, database_url: str) -> str:
        if self._http_endpoint_override:
            return self._http_endpoint_override
        hostname = urlparse(database_url).hostname or ""
        if not hostname:
            raise RuntimeError(
                f"Cannot derive Neon HTTP endpoint from connection string "
                f"(env={self._env_var!r})"
            )
        return f"https://{hostname}/sql"

    async def get_client(self) -> httpx.AsyncClient:
        """Lazily create a persistent httpx client for the Neon HTTP API.

        Applies ``schema_sql`` once on first use (when configured).
        """
        if self._client is None:
            database_url = self._resolve_database_url()
            self._database_url = database_url
            self._endpoint = self._derive_endpoint(database_url)
            self._client = httpx.AsyncClient(
                headers={
                    "Neon-Connection-String": database_url,
                    "Content-Type": "application/json",
                },
                timeout=self._timeout,
            )

        if not self._schema_ensured:
            # Set before the call so a schema statement that itself goes
            # through execute cannot recurse forever.
            self._schema_ensured = True
            await self.ensure_schema()

        return self._client

    async def close(self) -> None:
        """Close the underlying HTTP client, if one was opened."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # -- SQL -------------------------------------------------------------------

    async def execute(
        self,
        query: str,
        params: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a single SQL statement via Neon's HTTP API.

        Returns the Neon result dict (``rows``, ``rowCount``, ``command``, …).
        Raises ``NeonHttpError`` on SQL or HTTP-level failures that carry a
        Neon message. Raises ``httpx.HTTPStatusError`` only when Neon returns
        a bodyless 4xx/5xx.
        """
        client = await self.get_client()
        if self._endpoint is None:  # pragma: no cover - set by get_client
            raise RuntimeError("Neon HTTP endpoint was not initialized")

        body = {"query": query, "params": params or []}
        from tollbooth.telemetry import timed_db_operation

        with timed_db_operation():
            resp = await client.post(self._endpoint, json=body)

        if resp.status_code >= 400:
            try:
                err_body = resp.json()
            except Exception:  # noqa: BLE001
                err_body = None
            if isinstance(err_body, dict) and err_body.get("message"):
                raise NeonHttpError(
                    f"Neon HTTP {resp.status_code}: {err_body['message']} "
                    f"(query={query[:120]}…)",
                    code=str(err_body.get("code") or ""),
                    status=resp.status_code,
                )
            resp.raise_for_status()

        data = resp.json()
        if isinstance(data, dict) and "message" in data and "rows" not in data:
            raise NeonHttpError(
                f"Neon SQL error: {data['message']}",
                code=str(data.get("code") or ""),
            )
        if not isinstance(data, dict):
            raise NeonHttpError(
                f"Neon returned a non-object body: {type(data).__name__}"
            )
        return data

    async def ensure_schema(self) -> None:
        """Apply configured DDL statements once (no-op when none configured)."""
        for statement in self._schema_statements:
            await self.execute(statement)

    # Underscore aliases — match the historical private helpers that
    # community utilities already call, so a cutover is a rename of the
    # owner object rather than every call site.
    _get_client = get_client
    _execute = execute
    _ensure_schema = ensure_schema


__all__ = ["NeonHttp", "NeonHttpError"]
