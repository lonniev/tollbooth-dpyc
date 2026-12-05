"""Tests for SurgePricingConstraint."""

from datetime import UTC, datetime, timedelta

import pytest

from tollbooth.constraints.base import (
    ConstraintContext,
    EnvironmentSnapshot,
    LedgerSnapshot,
    PatronIdentity,
    PriceModifier,
)
from tollbooth.constraints.config import ConfigError, load_constraint
from tollbooth.constraints.surge import SurgePricingConstraint, parse_short_window


def _ctx(tool: str = "fetch", demand: int = 0, window: int = 3600) -> ConstraintContext:
    return ConstraintContext(
        ledger=LedgerSnapshot(balance_api_sats=100),
        patron=PatronIdentity(npub="npub1test"),
        env=EnvironmentSnapshot(
            utc_now=datetime.now(UTC),
            tool_name=tool,
            window_calls=((window, demand),),
        ),
    )


class TestSurgePricingConstraint:
    def test_no_surge_below_first_tier(self):
        c = SurgePricingConstraint.from_dict({
            "type": "surge_pricing",
            "max_capacity": 100,
            "tiers": [
                {"capacity_pct": 0.5, "multiplier": 1.5},
            ],
        })
        result = c.evaluate(_ctx(demand=10))
        assert result.allowed
        assert result.price_modifier is None

    def test_surge_at_threshold(self):
        c = SurgePricingConstraint.from_dict({
            "type": "surge_pricing",
            "max_capacity": 100,
            "tiers": [
                {"capacity_pct": 0.5, "multiplier": 1.5},
                {"capacity_pct": 0.8, "multiplier": 2.0},
            ],
        })
        result = c.evaluate(_ctx(demand=50))
        assert result.allowed
        assert result.price_modifier is not None
        assert result.price_modifier.surge_multiplier == 1.5

    def test_surge_highest_tier(self):
        c = SurgePricingConstraint.from_dict({
            "type": "surge_pricing",
            "max_capacity": 100,
            "tiers": [
                {"capacity_pct": 0.5, "multiplier": 1.5},
                {"capacity_pct": 0.8, "multiplier": 2.0},
            ],
        })
        result = c.evaluate(_ctx(demand=90))
        assert result.price_modifier.surge_multiplier == 2.0
        assert result.metadata["surge_utilization"] == 0.9

    def test_surge_over_capacity(self):
        c = SurgePricingConstraint.from_dict({
            "type": "surge_pricing",
            "max_capacity": 100,
            "tiers": [
                {"capacity_pct": 0.5, "multiplier": 1.5},
                {"capacity_pct": 0.95, "multiplier": 3.0},
            ],
        })
        result = c.evaluate(_ctx(demand=120))
        assert result.price_modifier.surge_multiplier == 3.0

    def test_no_demand_data_returns_neutral(self):
        c = SurgePricingConstraint.from_dict({
            "type": "surge_pricing",
            "max_capacity": 100,
            "tiers": [{"capacity_pct": 0.5, "multiplier": 2.0}],
        })
        # No global_demand for this tool
        ctx = ConstraintContext(
            ledger=LedgerSnapshot(),
            patron=PatronIdentity(),
            env=EnvironmentSnapshot(
                utc_now=datetime.now(UTC),
                tool_name="fetch",
            ),
        )
        result = c.evaluate(ctx)
        assert result.allowed
        assert result.price_modifier is None

    def test_never_denies(self):
        c = SurgePricingConstraint.from_dict({
            "type": "surge_pricing",
            "max_capacity": 10,
            "tiers": [{"capacity_pct": 0.1, "multiplier": 10.0}],
        })
        result = c.evaluate(_ctx(demand=1000))
        assert result.allowed is True

    def test_describe(self):
        c = SurgePricingConstraint.from_dict({
            "type": "surge_pricing",
            "max_capacity": 100,
            "window": "1h",
            "tiers": [{"capacity_pct": 0.8, "multiplier": 1.5}],
        })
        desc = c.describe()
        assert "100" in desc
        assert "1h" in desc

    def test_round_trip_serialization(self):
        original = {
            "type": "surge_pricing",
            "max_capacity": 200,
            "window": "15m",
            "tiers": [
                {"capacity_pct": 0.5, "multiplier": 1.0},
                {"capacity_pct": 0.8, "multiplier": 1.5},
            ],
        }
        c = SurgePricingConstraint.from_dict(original)
        d = c.to_dict()
        assert d["type"] == "surge_pricing"
        assert d["max_capacity"] == 200
        assert d["window"] == "15m"
        assert len(d["tiers"]) == 2

    def test_invalid_capacity_pct(self):
        with pytest.raises(ValueError, match="capacity_pct"):
            SurgePricingConstraint.from_dict({
                "type": "surge_pricing",
                "max_capacity": 100,
                "tiers": [{"capacity_pct": 1.5, "multiplier": 2.0}],
            })

    def test_invalid_zero_capacity(self):
        with pytest.raises(ValueError, match="max_capacity"):
            SurgePricingConstraint.from_dict({
                "type": "surge_pricing",
                "max_capacity": 0,
                "tiers": [{"capacity_pct": 0.5, "multiplier": 2.0}],
            })



class TestParseShortWindow:
    def test_accepted_units(self):
        assert parse_short_window("15m") == timedelta(minutes=15)
        assert parse_short_window("1h") == timedelta(hours=1)
        assert parse_short_window("24h") == timedelta(hours=24)
        assert parse_short_window("3d") == timedelta(days=3)

    def test_units_are_case_insensitive(self):
        assert parse_short_window("15M") == timedelta(minutes=15)
        assert parse_short_window("1H") == timedelta(hours=1)
        assert parse_short_window("2D") == timedelta(days=2)

    def test_a_bad_format_is_a_config_error(self):
        for bad in ("1", "1s", "PT1H", "1hr", "h", "0h", "1.5h", " 1h", "1 h"):
            with pytest.raises(ConfigError, match="Invalid surge window"):
                parse_short_window(bad)

    def test_load_constraint_rejects_a_bad_window(self):
        with pytest.raises(ConfigError, match="Invalid surge window"):
            load_constraint({
                "type": "surge_pricing",
                "max_capacity": 100,
                "window": "1s",
                "tiers": [{"capacity_pct": 0.5, "multiplier": 1.5}],
            })


class TestSurgeRollingWindow:
    def test_absent_window_defaults_to_one_hour(self):
        c = SurgePricingConstraint.from_dict({
            "type": "surge_pricing",
            "max_capacity": 100,
            "tiers": [{"capacity_pct": 0.5, "multiplier": 1.5}],
        })
        assert c.window == "1h"
        assert c.global_window == timedelta(hours=1)

    def test_reads_its_own_window_and_ignores_another(self):
        c = SurgePricingConstraint.from_dict({
            "type": "surge_pricing",
            "max_capacity": 100,
            "window": "15m",
            "tiers": [{"capacity_pct": 0.5, "multiplier": 1.5}],
        })
        ctx = _ctx(demand=80, window=3600)  # a 1h count high enough to surge
        # overwrite with both windows: 15m is quiet, 1h is busy
        ctx = ConstraintContext(
            ledger=ctx.ledger,
            patron=ctx.patron,
            env=EnvironmentSnapshot(
                utc_now=ctx.env.utc_now,
                tool_name="fetch",
                window_calls=((900, 10), (3600, 80)),
            ),
        )
        result = c.evaluate(ctx)
        assert result.price_modifier is None  # 10 / 100 is below the 50% tier

    def test_a_busy_15m_window_surges(self):
        c = SurgePricingConstraint.from_dict({
            "type": "surge_pricing",
            "max_capacity": 100,
            "window": "15m",
            "tiers": [{"capacity_pct": 0.5, "multiplier": 2.0}],
        })
        result = c.evaluate(_ctx(demand=60, window=900))
        assert result.price_modifier is not None
        assert result.price_modifier.surge_multiplier == 2.0
        assert result.metadata["demand"] == 60


class TestPriceModifierSurge:
    def test_surge_multiplier_increases_price(self):
        mod = PriceModifier(surge_multiplier=2.0)
        assert mod.apply_to(10) == 20

    def test_surge_with_discount_composes(self):
        # 2x surge then 50% discount = base price
        mod = PriceModifier(surge_multiplier=2.0, discount_percent=50.0)
        assert mod.apply_to(10) == 10

    def test_surge_serialization(self):
        mod = PriceModifier(surge_multiplier=1.5)
        d = mod.to_dict()
        assert d["surge_multiplier"] == 1.5
        restored = PriceModifier.from_dict(d)
        assert restored.surge_multiplier == 1.5

    def test_no_surge_not_serialized(self):
        mod = PriceModifier()
        d = mod.to_dict()
        assert "surge_multiplier" not in d

    def test_free_overrides_surge(self):
        mod = PriceModifier(surge_multiplier=10.0, free=True)
        assert mod.apply_to(100) == 0


class TestEnvironmentSnapshotDemand:
    def test_demand_for_known_tool(self):
        env = EnvironmentSnapshot(
            utc_now=datetime.now(UTC),
            tool_name="fetch",
            global_demand=(("fetch", 42), ("post", 10)),
        )
        assert env.demand_for("fetch") == 42
        assert env.demand_for("post") == 10

    def test_demand_for_unknown_tool(self):
        env = EnvironmentSnapshot(
            utc_now=datetime.now(UTC),
            global_demand=(("fetch", 42),),
        )
        assert env.demand_for("other") == 0

    def test_empty_demand(self):
        env = EnvironmentSnapshot(utc_now=datetime.now(UTC))
        assert env.demand_for("anything") == 0
