"""Tests for tollbooth.constraints.periodic — PeriodicRefreshConstraint + ISO parser."""

from datetime import UTC, datetime, timedelta

import pytest

from tollbooth.constraints.base import (
    ConstraintContext,
    EnvironmentSnapshot,
    LedgerSnapshot,
    PatronIdentity,
)
from tollbooth.constraints.periodic import (
    PeriodicRefreshConstraint,
    parse_iso_duration,
)

NOW = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


def _ctx(window_calls=(), daily_calls=()):
    return ConstraintContext(
        ledger=LedgerSnapshot(),
        patron=PatronIdentity(),
        env=EnvironmentSnapshot(
            utc_now=NOW, window_calls=tuple(window_calls), daily_calls=tuple(daily_calls),
        ),
    )


# ---------------------------------------------------------------------------
# parse_iso_duration
# ---------------------------------------------------------------------------


class TestParseIsoDuration:
    def test_hours(self):
        assert parse_iso_duration("PT5H") == timedelta(hours=5)

    def test_minutes(self):
        assert parse_iso_duration("PT30M") == timedelta(minutes=30)

    def test_seconds(self):
        assert parse_iso_duration("PT90S") == timedelta(seconds=90)

    def test_days(self):
        assert parse_iso_duration("P7D") == timedelta(days=7)

    def test_combined(self):
        assert parse_iso_duration("P1DT2H30M") == timedelta(days=1, hours=2, minutes=30)

    def test_years(self):
        assert parse_iso_duration("P1Y") == timedelta(days=365)

    def test_months(self):
        assert parse_iso_duration("P2M") == timedelta(days=60)

    def test_full_format(self):
        result = parse_iso_duration("P1Y2M3DT4H5M6S")
        expected = timedelta(days=365 + 60 + 3, hours=4, minutes=5, seconds=6)
        assert result == expected

    def test_lowercase(self):
        assert parse_iso_duration("pt1h") == timedelta(hours=1)

    def test_fractional_seconds(self):
        assert parse_iso_duration("PT1.5S") == timedelta(seconds=1.5)

    def test_invalid_format(self):
        with pytest.raises(ValueError, match="Invalid ISO 8601 duration"):
            parse_iso_duration("5 hours")

    def test_empty_string(self):
        with pytest.raises(ValueError):
            parse_iso_duration("")

    def test_just_p(self):
        # "P" alone is technically valid (zero duration)
        result = parse_iso_duration("P")
        assert result == timedelta(0)

    def test_just_pt(self):
        result = parse_iso_duration("PT")
        assert result == timedelta(0)


# ---------------------------------------------------------------------------
# PeriodicRefreshConstraint
# ---------------------------------------------------------------------------


class TestPeriodicRefresh:
    def test_global_counts_every_patrons_calls_in_its_window(self):
        c = PeriodicRefreshConstraint(max_per_window=10, window_duration="PT1H")
        result = c.evaluate(_ctx(window_calls=[(3600, 4)]))
        assert result.allowed is True
        assert result.metadata["remaining_in_window"] == 6

    def test_global_window_full_denies_until_its_calls_have_left_it(self):
        c = PeriodicRefreshConstraint(max_per_window=5, window_duration="PT2H")
        result = c.evaluate(_ctx(window_calls=[(7200, 5)]))
        assert result.allowed is False
        assert result.reason == "rate_limited"
        assert result.retry_after == NOW + timedelta(hours=2)

    def test_global_reads_the_count_for_its_own_window_only(self):
        c = PeriodicRefreshConstraint(max_per_window=5, window_duration="PT1H")
        result = c.evaluate(_ctx(window_calls=[(86400, 50), (3600, 1)]))
        assert result.metadata["remaining_in_window"] == 4

    def test_per_patron_ignores_the_global_count(self):
        c = PeriodicRefreshConstraint(max_per_window=5, window_duration="PT1H", scope="per_patron")
        result = c.evaluate(_ctx(window_calls=[(3600, 50)], daily_calls=[("2026-03-01", 2)]))
        assert result.metadata["remaining_in_window"] == 3

    def test_global_window_is_reported_only_for_global_scope(self):
        assert PeriodicRefreshConstraint(1, "PT5H").global_window == timedelta(hours=5)
        assert PeriodicRefreshConstraint(1, "PT5H", scope="per_patron").global_window is None


class TestPeriodicSerialization:
    def test_round_trip(self):
        c = PeriodicRefreshConstraint(max_per_window=20, window_duration="P1D", scope="per_patron")
        assert c.to_dict() == {
            "type": "periodic_refresh",
            "max_per_window": 20,
            "window_duration": "P1D",
            "scope": "per_patron",
        }
        restored = PeriodicRefreshConstraint.from_dict(c.to_dict())
        assert (restored.max_per_window, restored.window_duration, restored.scope) == (
            20, "P1D", "per_patron",
        )

    def test_a_stored_step_with_the_old_window_counter_params_still_loads(self):
        restored = PeriodicRefreshConstraint.from_dict({
            "max_per_window": 3, "window_duration": "PT1H",
            "current_window_count": 3, "window_start": "2026-03-01T10:00:00Z",
        })
        assert restored.evaluate(_ctx()).allowed is True

    def test_describe(self):
        c = PeriodicRefreshConstraint(max_per_window=10, window_duration="PT5H")
        desc = c.describe()
        assert "10" in desc
        assert "PT5H" in desc
