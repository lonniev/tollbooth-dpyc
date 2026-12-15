"""Tests for tollbooth.neon_http — shared Neon SQL-over-HTTP primitive.

Confirms the shared helper community utilities (shortlinks, oauth2-collector)
are expected to import instead of reimplementing.
"""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from tollbooth.neon_http import NeonHttp, NeonHttpError

DATABASE_URL = "postgresql://user:password@ep-test.us-east-2.aws.neon.tech/testdb"
HTTP_ENDPOINT = "https://ep-test.us-east-2.aws.neon.tech/sql"
SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS shortlinks (
        slug TEXT PRIMARY KEY,
        url TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
"""


def _response(
    status_code: int = 200,
    json_data: dict | list | None = None,
) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        json=json_data,
        request=httpx.Request("POST", HTTP_ENDPOINT),
    )


def _sql_result(
    rows: list[dict] | None = None,
    row_count: int | None = None,
    command: str = "SELECT",
) -> dict:
    result: dict = {"command": command}
    if rows is not None:
        result["rows"] = rows
        result["rowCount"] = row_count if row_count is not None else len(rows)
    return result


def _client(
    *,
    database_url: str | None = DATABASE_URL,
    env_var: str = "NEON_DATABASE_URL",
    schema_sql: str | list[str] | None = None,
) -> NeonHttp:
    return NeonHttp(
        database_url=database_url,
        env_var=env_var,
        schema_sql=schema_sql,
    )


class TestConstructor:
    def test_derives_endpoint_from_database_url(self) -> None:
        neon = _client()
        assert neon._derive_endpoint(DATABASE_URL) == HTTP_ENDPOINT

    def test_uses_explicit_http_endpoint(self) -> None:
        neon = NeonHttp(
            database_url=DATABASE_URL,
            http_endpoint="https://custom.endpoint.com/sql/",
        )
        assert neon._derive_endpoint(DATABASE_URL) == "https://custom.endpoint.com/sql"

    def test_missing_env_var_raises(self) -> None:
        neon = NeonHttp(env_var="NEON_DOES_NOT_EXIST_XYZ")
        with (
            patch.dict(os.environ, {}, clear=True),
            pytest.raises(RuntimeError, match="NEON_DOES_NOT_EXIST_XYZ"),
        ):
            neon._resolve_database_url()


class TestGetClient:
    @pytest.mark.asyncio
    async def test_lazy_client_sets_connection_string_header(self) -> None:
        neon = _client()
        client = await neon.get_client()
        try:
            assert client.headers["neon-connection-string"] == DATABASE_URL
            assert neon._endpoint == HTTP_ENDPOINT
        finally:
            await neon.close()

    @pytest.mark.asyncio
    async def test_reads_database_url_from_env(self) -> None:
        neon = NeonHttp(env_var="NEON_SHORTLINKS_URL")
        with patch.dict(os.environ, {"NEON_SHORTLINKS_URL": DATABASE_URL}):
            client = await neon.get_client()
            try:
                assert client.headers["neon-connection-string"] == DATABASE_URL
            finally:
                await neon.close()

    @pytest.mark.asyncio
    async def test_get_client_runs_schema_once(self) -> None:
        neon = _client(schema_sql=SCHEMA_SQL)
        posts: list[dict] = []

        async def fake_post(url, json=None):
            posts.append({"url": url, "json": json})
            return _response(200, _sql_result(rows=[], command="CREATE"))

        # Open client first without schema path, then rebind post.
        # ensure_schema is invoked from get_client after the client exists.
        real_async_client = httpx.AsyncClient
        created: list[httpx.AsyncClient] = []

        def factory(*args, **kwargs):
            c = real_async_client(*args, **kwargs)
            c.post = AsyncMock(side_effect=fake_post)  # type: ignore[method-assign]
            created.append(c)
            return c

        with patch("tollbooth.neon_http.httpx.AsyncClient", side_effect=factory):
            await neon.get_client()
            await neon.get_client()  # second call must not re-run schema

        assert len(posts) == 1
        assert "CREATE TABLE IF NOT EXISTS shortlinks" in posts[0]["json"]["query"]
        await neon.close()


class TestExecute:
    @pytest.mark.asyncio
    async def test_returns_result_dict(self) -> None:
        neon = _client()
        await neon.get_client()
        assert neon._client is not None
        neon._client.post = AsyncMock(  # type: ignore[method-assign]
            return_value=_response(200, _sql_result(rows=[{"num": 1}]))
        )

        data = await neon.execute("SELECT 1 AS num")
        assert data["rows"] == [{"num": 1}]
        neon._client.post.assert_called_once()
        await neon.close()

    @pytest.mark.asyncio
    async def test_sends_query_and_params(self) -> None:
        neon = _client()
        await neon.get_client()
        assert neon._client is not None
        neon._client.post = AsyncMock(  # type: ignore[method-assign]
            return_value=_response(200, _sql_result(rows=[{"text": "hello"}]))
        )

        await neon.execute("SELECT $1::text", ["hello"])
        call_args = neon._client.post.call_args
        body = call_args.kwargs["json"]
        assert body["query"] == "SELECT $1::text"
        assert body["params"] == ["hello"]
        assert call_args.args[0] == HTTP_ENDPOINT
        await neon.close()

    @pytest.mark.asyncio
    async def test_sql_error_in_200_body_raises(self) -> None:
        neon = _client()
        await neon.get_client()
        assert neon._client is not None
        neon._client.post = AsyncMock(  # type: ignore[method-assign]
            return_value=_response(
                200, {"message": "relation \"missing\" does not exist", "code": "42P01"}
            )
        )

        with pytest.raises(NeonHttpError, match="does not exist") as exc_info:
            await neon.execute("SELECT 1 FROM missing")
        assert exc_info.value.code == "42P01"
        await neon.close()

    @pytest.mark.asyncio
    async def test_http_400_with_message_raises(self) -> None:
        neon = _client()
        await neon.get_client()
        assert neon._client is not None
        neon._client.post = AsyncMock(  # type: ignore[method-assign]
            return_value=_response(
                400, {"message": "permission denied", "code": "42501"}
            )
        )

        with pytest.raises(NeonHttpError, match="permission denied") as exc_info:
            await neon.execute("SELECT 1")
        assert exc_info.value.status == 400
        assert exc_info.value.code == "42501"
        await neon.close()


class TestEnsureSchema:
    @pytest.mark.asyncio
    async def test_runs_each_configured_statement(self) -> None:
        stmts = [
            "CREATE TABLE IF NOT EXISTS a (id INT)",
            "CREATE TABLE IF NOT EXISTS b (id INT)",
        ]
        neon = _client(schema_sql=stmts)
        # Bypass get_client's auto-ensure so we only exercise ensure_schema.
        neon._schema_ensured = True
        await neon.get_client()
        assert neon._client is not None

        seen: list[str] = []

        async def fake_post(url, json=None):
            seen.append(json["query"])
            return _response(200, _sql_result(rows=[], command="CREATE"))

        neon._client.post = AsyncMock(side_effect=fake_post)  # type: ignore[method-assign]
        await neon.ensure_schema()
        assert seen == stmts
        await neon.close()

    @pytest.mark.asyncio
    async def test_noop_when_no_schema_configured(self) -> None:
        neon = _client(schema_sql=None)
        neon._schema_ensured = True
        await neon.get_client()
        assert neon._client is not None
        neon._client.post = AsyncMock()  # type: ignore[method-assign]
        await neon.ensure_schema()
        neon._client.post.assert_not_called()
        await neon.close()


class TestUnderscoreAliases:
    """The historical private-helper names must remain callable for cutover."""

    def test_aliases_point_at_public_methods(self) -> None:
        neon = _client()
        # Bound-method objects differ per attribute access; compare the
        # underlying function so the alias relationship is what we assert.
        assert neon._get_client.__func__ is neon.get_client.__func__
        assert neon._execute.__func__ is neon.execute.__func__
        assert neon._ensure_schema.__func__ is neon.ensure_schema.__func__

    @pytest.mark.asyncio
    async def test_underscore_execute_works(self) -> None:
        neon = _client()
        await neon._get_client()
        assert neon._client is not None
        neon._client.post = AsyncMock(  # type: ignore[method-assign]
            return_value=_response(200, _sql_result(rows=[{"ok": 1}]))
        )
        data = await neon._execute("SELECT 1 AS ok")
        assert data["rows"] == [{"ok": 1}]
        await neon.close()
