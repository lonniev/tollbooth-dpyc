"""Tests for NeonVault — VaultBackend via Neon serverless Postgres HTTP API."""

from unittest.mock import AsyncMock

import httpx
import pytest

from tollbooth.proven_npub import ProofGrantRevocations, RevocationStoreUnavailable
from tollbooth.vault_backend import LedgerVersionConflict
from tollbooth.vaults.neon import NeonQueryError, NeonVault

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DATABASE_URL = "postgresql://user:password@ep-test.us-east-2.aws.neon.tech/testdb"
HTTP_ENDPOINT = "https://ep-test.us-east-2.aws.neon.tech/sql"


def _vault(http_endpoint: str | None = None) -> NeonVault:
    return NeonVault(
        database_url=DATABASE_URL,
        http_endpoint=http_endpoint,
    )


def _response(
    status_code: int = 200, json_data: dict | list | None = None,
) -> httpx.Response:
    """Build a fake httpx.Response."""
    return httpx.Response(
        status_code=status_code,
        json=json_data,
        request=httpx.Request("POST", HTTP_ENDPOINT),
    )


def _sql_result(
    rows: list[dict] | None = None,
    row_count: int | None = None,
    command: str = "SELECT",
    fields: list[dict] | None = None,
) -> dict:
    """Build a Neon SQL result dict (JSON object mode — rows are dicts)."""
    result: dict = {"command": command}
    if rows is not None:
        result["rows"] = rows
        result["rowCount"] = row_count if row_count is not None else len(rows)
    if fields is not None:
        result["fields"] = fields
    return result


# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------


class TestConstructor:
    def test_derives_endpoint_from_database_url(self) -> None:
        vault = _vault()
        assert vault._endpoint == HTTP_ENDPOINT

    def test_uses_explicit_http_endpoint(self) -> None:
        vault = _vault(http_endpoint="https://custom.endpoint.com/sql/")
        assert vault._endpoint == "https://custom.endpoint.com/sql"

    def test_sets_connection_string_header(self) -> None:
        vault = _vault()
        assert vault._client.headers["neon-connection-string"] == DATABASE_URL


# ---------------------------------------------------------------------------
# _execute
# ---------------------------------------------------------------------------


class TestExecute:
    @pytest.mark.asyncio
    async def test_returns_result_dict(self) -> None:
        vault = _vault()
        result = _sql_result(rows=[{"num": 1}], command="SELECT")
        vault._client.post = AsyncMock(return_value=_response(200, result))

        data = await vault._execute("SELECT 1 AS num")
        assert data["rows"] == [{"num": 1}]
        vault._client.post.assert_called_once()

    @pytest.mark.asyncio
    async def test_sends_query_and_params(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(
            return_value=_response(200, _sql_result(rows=[{"text": "hello"}]))
        )
        await vault._execute("SELECT $1::text", ["hello"])
        call_args = vault._client.post.call_args
        body = call_args.kwargs.get("json", call_args[1] if len(call_args.args) > 1 else None)
        assert body["query"] == "SELECT $1::text"
        assert body["params"] == ["hello"]

    @pytest.mark.asyncio
    async def test_raises_on_http_error(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(return_value=_response(500, {}))
        with pytest.raises(httpx.HTTPStatusError):
            await vault._execute("SELECT 1")

    @pytest.mark.asyncio
    async def test_raises_on_neon_query_error(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(
            return_value=_response(200, {"message": "ERROR: relation does not exist"})
        )
        with pytest.raises(NeonQueryError, match="relation does not exist"):
            await vault._execute("SELECT * FROM nonexistent")

    @pytest.mark.asyncio
    async def test_query_error_carries_sqlstate_from_400_body(self) -> None:
        """Neon 400 bodies include a SQLSTATE ``code`` — it must survive."""
        vault = _vault()
        vault._client.post = AsyncMock(
            return_value=_response(
                400,
                {"message": "permission denied for table operator_pricing_models",
                 "code": "42501"},
            )
        )
        with pytest.raises(NeonQueryError, match="permission denied") as exc_info:
            await vault._execute("SELECT 1")
        assert exc_info.value.code == "42501"

    @pytest.mark.asyncio
    async def test_query_error_carries_sqlstate_from_200_body(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(
            return_value=_response(
                200, {"message": "relation does not exist", "code": "42P01"}
            )
        )
        with pytest.raises(NeonQueryError) as exc_info:
            await vault._execute("SELECT 1")
        assert exc_info.value.code == "42P01"

    @pytest.mark.asyncio
    async def test_query_error_code_defaults_empty(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(
            return_value=_response(200, {"message": "something odd"})
        )
        with pytest.raises(NeonQueryError) as exc_info:
            await vault._execute("SELECT 1")
        assert exc_info.value.code == ""


# ---------------------------------------------------------------------------
# store_ledger
# ---------------------------------------------------------------------------


class TestStoreLedger:
    @pytest.mark.asyncio
    async def test_inserts_a_new_row_when_no_version_was_read(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(
            return_value=_response(200, _sql_result(rows=[{"version": 1}], command="INSERT"))
        )
        result = await vault.store_ledger("npub1abc", '{"v": 4, "tranches": []}', None)
        assert result == 1
        body = vault._client.post.call_args.kwargs["json"]
        assert "INSERT INTO" in body["query"] and "ON CONFLICT (npub) DO NOTHING" in body["query"]

    @pytest.mark.asyncio
    async def test_update_is_guarded_by_the_version_the_writer_passed(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(
            return_value=_response(200, _sql_result(rows=[{"version": 4}], command="UPDATE"))
        )
        result = await vault.store_ledger("npub1abc", '{"v": 4}', 3)
        assert result == 4
        body = vault._client.post.call_args.kwargs["json"]
        assert "WHERE npub = $2 AND version = $3" in body["query"]
        assert body["params"][2] == 3, "the guard is the caller's version, not a remembered one"

    @pytest.mark.asyncio
    async def test_the_vault_remembers_no_versions(self) -> None:
        vault = _vault()
        assert not hasattr(vault, "_version_cache")

    @pytest.mark.asyncio
    async def test_version_conflict_raises_never_clobbers(self) -> None:
        vault = _vault()
        calls = 0

        async def mock_post(url: str, **kwargs: dict) -> httpx.Response:
            nonlocal calls
            calls += 1
            return _response(200, _sql_result(rows=[], command="UPDATE"))

        vault._client.post = AsyncMock(side_effect=mock_post)
        with pytest.raises(LedgerVersionConflict):
            await vault.store_ledger("npub1abc", '{"v": 4}', 5)
        assert calls == 1  # only the guarded UPDATE — no clobbering fallthrough

    @pytest.mark.asyncio
    async def test_first_write_conflict_raises(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(
            return_value=_response(200, _sql_result(rows=[], command="INSERT"))
        )
        with pytest.raises(LedgerVersionConflict):
            await vault.store_ledger("npub1abc", '{"v": 4}', None)


# ---------------------------------------------------------------------------
# fetch_ledger
# ---------------------------------------------------------------------------


class TestFetchLedger:
    @pytest.mark.asyncio
    async def test_returns_the_json_with_its_version(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(
            return_value=_response(200, _sql_result(rows=[{"ledger_json": '{"v": 4}', "version": 3}]))
        )
        assert await vault.fetch_ledger("npub1abc") == ('{"v": 4}', 3)

    @pytest.mark.asyncio
    async def test_returns_none_when_not_found(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(return_value=_response(200, _sql_result(rows=[])))
        assert await vault.fetch_ledger("npub1unknown") is None


# ---------------------------------------------------------------------------
# snapshot_ledger
# ---------------------------------------------------------------------------


class TestSnapshotLedger:
    @pytest.mark.asyncio
    async def test_journals_without_touching_the_live_row(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(
            return_value=_response(200, _sql_result(rows=[{"id": 42}], command="INSERT"))
        )
        result = await vault.snapshot_ledger("npub1abc", '{"v": 4, "tranches": []}', "2026-02-23T12:00:00Z")
        assert result == "42"
        assert vault._client.post.call_count == 1
        body = vault._client.post.call_args.kwargs["json"]
        assert "transactions" in body["query"] and "balances" not in body["query"]

    @pytest.mark.asyncio
    async def test_returns_none_on_journal_failure(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(
            return_value=_response(400, {"message": "relation does not exist"})
        )
        result = await vault.snapshot_ledger("npub1abc", '{"v": 4}', "2026-02-23T12:00:00Z")
        assert result is None

# ---------------------------------------------------------------------------


# Schema preparation is covered in tests/test_schema_prep.py.


# ---------------------------------------------------------------------------
# _extract_balance
# ---------------------------------------------------------------------------


class TestExtractBalance:
    def test_sums_remaining_sats(self) -> None:
        ledger = '{"tranches": [{"remaining_sats": 100}, {"remaining_sats": 50}]}'
        assert NeonVault._extract_balance(ledger) == 150

    def test_returns_zero_on_empty_tranches(self) -> None:
        assert NeonVault._extract_balance('{"tranches": []}') == 0

    def test_returns_zero_on_invalid_json(self) -> None:
        assert NeonVault._extract_balance("not json") == 0

    def test_returns_zero_on_missing_tranches(self) -> None:
        assert NeonVault._extract_balance('{"v": 4}') == 0


# ---------------------------------------------------------------------------
# close
# ---------------------------------------------------------------------------


class TestClose:
    @pytest.mark.asyncio
    async def test_closes_http_client(self) -> None:
        vault = _vault()
        vault._client.aclose = AsyncMock()
        await vault.close()
        vault._client.aclose.assert_called_once()


# ---------------------------------------------------------------------------
# VaultBackend protocol conformance
# ---------------------------------------------------------------------------


class TestProtocolConformance:
    def test_implements_vault_backend(self) -> None:
        from tollbooth.vault_backend import VaultBackend

        vault = _vault()
        assert isinstance(vault, VaultBackend)


class TestGetConfig:
    @pytest.mark.asyncio
    async def test_a_saved_key_reads_its_value(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(
            return_value=_response(json_data={"rows": [{"value": "v"}]}),
        )
        assert await vault.get_config("k") == "v"

    @pytest.mark.asyncio
    async def test_a_missing_key_reads_none(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(return_value=_response(json_data={"rows": []}))
        assert await vault.get_config("k") is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure",
        [
            pytest.param(httpx.ConnectError("down"), id="unreachable"),
            pytest.param(_response(500), id="server-error"),
            pytest.param(
                _response(400, {"message": "permission denied", "code": "42501"}),
                id="sql-error",
            ),
        ],
    )
    async def test_a_failed_read_raises(self, failure: object) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(side_effect=[failure])
        with pytest.raises((httpx.HTTPError, NeonQueryError)):
            await vault.get_config("k")

    @pytest.mark.asyncio
    async def test_a_failed_read_refuses_a_grant_instead_of_passing_it(self) -> None:
        vault = _vault()
        vault._client.post = AsyncMock(side_effect=httpx.ConnectError("down"))
        with pytest.raises(RevocationStoreUnavailable):
            await ProofGrantRevocations(vault=vault).is_revoked("npub1x", 1)


# ---------------------------------------------------------------------------
# Demand windows
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sum_demand_adds_the_counts_in_a_key_range() -> None:
    v = _vault()
    v._execute = AsyncMock(return_value={"rows": [{"calls": "7"}]})
    assert await v.sum_demand("tool", "2026-12-04T09:00", "2026-12-04T09:59") == 7
    sql, params = v._execute.await_args.args
    assert "SUM(count)" in sql and "window_key >= $2 AND window_key <= $3" in sql
    assert params == ["tool", "2026-12-04T09:00", "2026-12-04T09:59"]


@pytest.mark.asyncio
async def test_sum_demand_raises_when_the_store_does() -> None:
    v = _vault()
    v._execute = AsyncMock(side_effect=NeonQueryError("down"))
    with pytest.raises(NeonQueryError):
        await v.sum_demand("tool", "a", "b")


@pytest.mark.asyncio
async def test_prune_demand_drops_rows_before_a_key() -> None:
    v = _vault()
    v._execute = AsyncMock(return_value={"rowCount": 4})
    assert await v.prune_demand("2026-12-03T09:00") == 4
    sql, params = v._execute.await_args.args
    assert sql.startswith("DELETE FROM") and "window_key < $1" in sql
    assert params == ["2026-12-03T09:00"]
