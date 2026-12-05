"""A global periodic_refresh limit counts every patron's calls in its rolling window."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from tollbooth.constraints.gate import ConstraintGate
from tollbooth.ledger import UserLedger
from tollbooth.pricing_model import PipelineStep
from tollbooth.runtime import OperatorRuntime, _demand_key

NPUB = "npub1patron"
TOOL = "svc_paid"


def _limit(window="PT1H", scope="global"):
    return PipelineStep(
        id="r1", type="periodic_refresh",
        params={"max_per_window": 3, "window_duration": window, "scope": scope},
    )


class _Demand:
    """The demand counters, reduced to what the runtime asks of them."""

    def __init__(self, calls=0, readable=True):
        self.calls = calls
        self.readable = readable
        self.spans: list[tuple[str, str, str]] = []
        self.pruned_before: list[str] = []

    async def sum_demand(self, tool_name, first_key, last_key):
        if not self.readable:
            raise RuntimeError("store down")
        self.spans.append((tool_name, first_key, last_key))
        return self.calls

    async def prune_demand(self, before_key):
        self.pruned_before.append(before_key)
        return 0


def _runtime(chain, demand):
    rt = OperatorRuntime(tool_registry={}, service_name="Test Operator")
    rt._vault = demand
    cache = AsyncMock()
    cache.get = AsyncMock(return_value=UserLedger())
    rt.ledger_cache = AsyncMock(return_value=cache)
    rt._effective_chain = AsyncMock(return_value=(chain, None, ConstraintGate()))
    rt.get_global_demand = AsyncMock(return_value={})
    return rt


async def _evaluate(rt):
    return await rt._evaluate_constraints("tid", TOOL, NPUB, 50)


@pytest.mark.asyncio
async def test_calls_by_all_patrons_within_the_window_fill_it():
    rt = _runtime([_limit()], _Demand(calls=3))
    _, _, denial = await _evaluate(rt)
    assert denial["constraint_reason"] == "rate_limited"


@pytest.mark.asyncio
async def test_room_in_the_window_lets_the_call_through_at_its_price():
    demand = _Demand(calls=2)
    before = datetime.now(UTC)
    cost, _, denial = await _evaluate(_runtime([_limit("PT5H")], demand))
    after = datetime.now(UTC)
    assert (cost, denial) == (50, None)
    [(tool, first, last)] = demand.spans
    assert tool == TOOL
    assert _demand_key(before - timedelta(hours=5)) <= first <= _demand_key(after - timedelta(hours=5))
    assert _demand_key(before) <= last <= _demand_key(after)


@pytest.mark.asyncio
async def test_an_unreadable_count_refuses_without_charging():
    _, consumed, denial = await _evaluate(_runtime([_limit()], _Demand(readable=False)))
    assert denial["error_code"] == "vault_unavailable"
    assert consumed == []


@pytest.mark.asyncio
async def test_a_per_patron_limit_reads_no_global_count():
    demand = _Demand(calls=99)
    rt = _runtime([_limit(scope="per_patron")], demand)
    cache = await rt.ledger_cache()
    cache.get_fresh = AsyncMock(return_value=UserLedger())
    cache.pending_usage_for = lambda _npub, _name: 0
    _, _, denial = await _evaluate(rt)
    assert denial is None
    assert demand.spans == []


# ---------------------------------------------------------------------------
# Pruning old per-minute counts
# ---------------------------------------------------------------------------


class _Resolver:
    def __init__(self, chains):
        self._chains = chains

    async def chains(self):
        return self._chains


async def _prune(chains):
    demand = _Demand()
    rt = OperatorRuntime(tool_registry={}, service_name="Test Operator")
    rt._vault = demand
    rt._pricing_resolver = _Resolver(chains)
    before = datetime.now(UTC)
    rt._fire_and_forget_prune_demand()
    rt._fire_and_forget_prune_demand()  # rate-limited: one prune per interval
    await asyncio.sleep(0.05)
    return demand.pruned_before, before, datetime.now(UTC)


@pytest.mark.asyncio
async def test_counts_are_kept_for_the_longest_active_window():
    pruned, before, after = await _prune([[_limit("P3D")], [_limit("PT1H")]])
    keep = timedelta(days=3)
    assert len(pruned) == 1
    assert _demand_key(before - keep) <= pruned[0] <= _demand_key(after - keep)


@pytest.mark.asyncio
async def test_counts_are_kept_a_day_at_least():
    pruned, before, after = await _prune([[_limit("PT1H")]])
    keep = timedelta(days=1)
    assert len(pruned) == 1
    assert _demand_key(before - keep) <= pruned[0] <= _demand_key(after - keep)


@pytest.mark.asyncio
async def test_nothing_is_pruned_without_an_active_model():
    pruned, _, _ = await _prune(None)
    assert pruned == []



def _surge(window="1h"):
    return PipelineStep(
        id="s1", type="surge_pricing",
        params={
            "max_capacity": 10,
            "window": window,
            "tiers": [{"capacity_pct": 0.5, "multiplier": 2.0}],
        },
    )


@pytest.mark.asyncio
async def test_surge_counts_calls_in_its_rolling_window():
    demand = _Demand(calls=6)
    before = datetime.now(UTC)
    cost, _, denial = await _evaluate(_runtime([_surge("15m")], demand))
    after = datetime.now(UTC)
    assert (cost, denial) == (100, None)  # 50 * 2, 6 of 10 capacity
    [(tool, first, last)] = demand.spans
    assert tool == TOOL
    assert _demand_key(before - timedelta(minutes=15)) <= first <= _demand_key(after - timedelta(minutes=15))
    assert _demand_key(before) <= last <= _demand_key(after)


@pytest.mark.asyncio
async def test_an_unreadable_surge_count_refuses_without_charging():
    _, consumed, denial = await _evaluate(_runtime([_surge()], _Demand(readable=False)))
    assert denial["error_code"] == "vault_unavailable"
    assert consumed == []


@pytest.mark.asyncio
async def test_pruning_keeps_rows_for_the_longest_surge_window():
    pruned, before, after = await _prune([[_limit("PT1H")], [_surge("3d")]])
    keep = timedelta(days=3)
    assert len(pruned) == 1
    assert _demand_key(before - keep) <= pruned[0] <= _demand_key(after - keep)
