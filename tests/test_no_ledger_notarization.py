"""Ledger notarization is gone, and the default runtime is the old disabled path.

The ``ots_enabled=False`` constructor used to drop the three tools from the
registry, skip the background notarizer, and leave ``notarization`` out of
``service_status``. That is now the only behavior: the constructor arguments
are gone, and a stored pricing model that still names the retired tool ids
loads without offering them a price.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pynostr.key import PrivateKey

from tollbooth.config import TollboothConfig
from tollbooth.operator_protocol import OPERATOR_OBSOLETE_PRACTICES
from tollbooth.pricing_model import PricingModel
from tollbooth.runtime import OperatorRuntime, _build_initial_pricing_model, register_standard_tools
from tollbooth.tool_identity import READS, STANDARD_IDENTITIES, ToolIdentity, capability_uuid
from tollbooth.tools.identities import build_canonical_identities

# The three tool ids that used to be notarize_ledger, get_notarization_proof
# and list_notarizations. They are deleted from the catalog; a database row
# that still names them must keep loading.
RETIRED_TOOL_IDS = (
    "fa72cde0-35a6-5fb3-8a49-85041cf3fb6c",
    "144b6fd8-6409-5642-a72a-d0b14434de73",
    "6600a576-84a1-5952-bbb9-350b2ee73ef9",
)
RETIRED_CAPABILITIES = frozenset({
    "notarize_ledger", "get_notarization_proof", "list_notarizations",
})


def _runtime(**kwargs: object) -> OperatorRuntime:
    return OperatorRuntime(
        tool_registry=dict(STANDARD_IDENTITIES),
        nsec_env_var="__UNUSED__",
        **kwargs,  # type: ignore[arg-type]
    )


def test_the_default_registry_has_no_notarization_tools() -> None:
    rt = _runtime()
    capabilities = {identity.capability for identity in rt._tool_registry.values()}
    ids = set(rt._tool_registry)
    assert capabilities.isdisjoint(RETIRED_CAPABILITIES)
    assert ids.isdisjoint(RETIRED_TOOL_IDS)
    assert not hasattr(rt, "fire_and_forget_notarize_if_stale")
    assert not hasattr(rt, "notarization_status")


def test_removed_constructor_arguments_are_rejected() -> None:
    with pytest.raises(TypeError):
        _runtime(ots_enabled=False)
    with pytest.raises(TypeError):
        _runtime(ots_calendars=["https://a.pool.opentimestamps.org"])
    with pytest.raises(TypeError):
        TollboothConfig(ots_enabled=True)
    with pytest.raises(TypeError):
        TollboothConfig(ots_calendars="https://a.pool.opentimestamps.org")


def test_removed_names_are_not_public_exports() -> None:
    import tollbooth
    from tollbooth import tools

    gone = {
        "InclusionProof", "MerkleTree", "OTSCalendarClient",
        "notarize_ledger_tool", "get_notarization_proof_tool", "list_notarizations_tool",
    }
    assert gone.isdisjoint(set(tollbooth.__all__))
    assert gone.isdisjoint(set(getattr(tools, "__all__", ())))
    assert not hasattr(tollbooth, "MerkleTree")
    assert not hasattr(tools, "notarize_ledger_tool")


def test_agents_are_told_the_three_tools_are_gone() -> None:
    practice = next(
        item for item in OPERATOR_OBSOLETE_PRACTICES
        if "notarize_ledger" in item.pattern
    )
    for name in RETIRED_CAPABILITIES:
        assert name in practice.pattern or name in practice.reason
    assert practice.replaced_by
    assert practice.deprecated_since == "2026-12-10"


def test_a_stored_pricing_model_naming_the_retired_ids_still_loads() -> None:
    raw = json.dumps({
        "name": "stored",
        "tools": [
            {
                "tool_id": tool_id,
                "tool_name": name,
                "price_sats": 7,
                "priced": True,
                "category": "free",
            }
            for tool_id, name in zip(
                RETIRED_TOOL_IDS,
                ("notarize_ledger", "get_notarization_proof", "list_notarizations"),
                strict=True,
            )
        ],
    })
    model = PricingModel.from_json(raw)
    assert [tool.tool_id for tool in model.tools] == list(RETIRED_TOOL_IDS)
    assert [tool.price_sats for tool in model.tools] == [7, 7, 7]

    rt = _runtime()
    seed = json.loads(_build_initial_pricing_model(rt, "x"))
    seeded = {tool["tool_id"] for tool in seed["tools"]}
    assert seeded.isdisjoint(RETIRED_TOOL_IDS)

    listed = build_canonical_identities(rt._tool_registry, rt.mcp_name_for, "npub1op")
    shown = {tool["tool_id"] for tool in listed["tools"]}
    assert shown.isdisjoint(RETIRED_TOOL_IDS)
    assert not any(tool["capability"] in RETIRED_CAPABILITIES for tool in listed["tools"])


def _registered(rt: OperatorRuntime) -> dict:
    tools: dict = {}

    def fake_slug_tool(_mcp, _slug, _identify):
        def deco(fn):
            tools[fn.__name__] = fn
            return fn
        return deco

    with patch("tollbooth.slug_tools.make_slug_tool", side_effect=fake_slug_tool):
        register_standard_tools(MagicMock(), "x", rt, service_name="x", service_version="0")
    return tools


@pytest.mark.asyncio
async def test_service_status_has_no_notarization_key() -> None:
    rt = _runtime()
    rt.vault = AsyncMock(return_value=object())
    rt.courier = AsyncMock(side_effect=RuntimeError("no courier"))
    rt.operator_npub = lambda: "npub1operator"  # type: ignore[method-assign]
    tools = _registered(rt)
    assert RETIRED_CAPABILITIES.isdisjoint(tools)
    status = await tools["service_status"]()
    assert "notarization" not in status
    assert status["success"] is True


class _Ledger:
    """One in-memory ledger, enough for a single debit."""

    def __init__(self) -> None:
        from datetime import UTC, datetime

        from tollbooth.ledger import Tranche, UserLedger

        now = datetime.now(UTC).isoformat()
        self._ledger = UserLedger()
        self._ledger.tranches.append(Tranche(
            granted_at=now, original_sats=100, remaining_sats=100, invoice_id="seed",
        ))

    async def get(self, npub: str):
        return self._ledger

    async def mutate(self, npub: str, fn, *, retries: int = 6):  # type: ignore[no-untyped-def]
        return fn(self._ledger)

    def note_usage(self, npub: str, name: str) -> None:
        return None


class _Resolver:
    def __init__(self, tool_id: str) -> None:
        self._tool_id = tool_id
        self.neon_available = True
        self._cached_model = None

    async def _ensure_fresh(self) -> None:
        return None

    async def has_tool(self, tool_id: str) -> bool:
        return tool_id == self._tool_id

    async def is_priced(self, tool_id: str) -> bool:
        return tool_id == self._tool_id

    async def get_tool_pricing(self, tool_id: str):
        from tollbooth.pricing import ToolPricing
        return ToolPricing(fixed=1)


@pytest.mark.asyncio
async def test_a_paid_call_schedules_no_notarizer() -> None:
    key = PrivateKey()
    npub = key.public_key.bech32()
    tool_id = capability_uuid("my_tool")
    rt = OperatorRuntime(
        tool_registry={
            tool_id: ToolIdentity(
                tool_id=tool_id, capability="my_tool", category="read",
                title="My tool", behavior=READS, intent="A paid read.",
            ),
        },
        nsec_env_var="__UNUSED__",
    )
    rt._ledger_cache = _Ledger()
    rt._pricing_resolver = _Resolver(tool_id)

    scheduled: list[str] = []
    real_create = asyncio.create_task

    def spy(coro, *args, **kwargs):  # type: ignore[no-untyped-def]
        code = getattr(coro, "cr_code", None)
        scheduled.append(code.co_name if code is not None else type(coro).__name__)
        return real_create(coro, *args, **kwargs)

    with patch("tollbooth.holder_auth.signed_npub", return_value=npub), patch("asyncio.create_task", spy):
        @rt.paid_tool(tool_id)
        async def my_tool(npub: str = "") -> dict:
            return {"ok": True}

        result = await my_tool(npub=npub)

    assert result["ok"] is True
    assert scheduled, "the paid path still schedules its other background work"
    assert not any("notar" in name for name in scheduled)


@pytest.mark.asyncio
async def test_check_price_does_not_price_a_retired_tool_id() -> None:
    rt = _runtime()
    # The stored model would price these ids. The live gate must not.
    rt._pricing_resolver = _Resolver(RETIRED_TOOL_IDS[0])
    check_price = _registered(rt)["check_price"]
    for tool_id in RETIRED_TOOL_IDS:
        result = await check_price(tool_id=tool_id)
        assert result["success"] is False
        assert "Unknown tool_id" in result["error"]
        assert "cost" not in result["error"]
        assert "effective_cost_api_sats" not in result
