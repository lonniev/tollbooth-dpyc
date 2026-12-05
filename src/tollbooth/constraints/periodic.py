"""Periodic refresh constraint — rate-limit invocations per rolling window."""

from __future__ import annotations

import re
from datetime import UTC, timedelta
from typing import Any

from tollbooth.constraints.base import (
    ConstraintContext,
    ConstraintResult,
    ConstraintSchema,
    ParamSchema,
    ToolConstraint,
)

# ---------------------------------------------------------------------------
# ISO-8601 duration parser (stdlib-only, no pendulum)
# ---------------------------------------------------------------------------

_ISO_DURATION_RE = re.compile(
    r"^P"
    r"(?:(\d+)Y)?"
    r"(?:(\d+)M)?"
    r"(?:(\d+)D)?"
    r"(?:T"
    r"(?:(\d+)H)?"
    r"(?:(\d+)M)?"
    r"(?:(\d+(?:\.\d+)?)S)?"
    r")?$",
    re.IGNORECASE,
)


def parse_iso_duration(s: str) -> timedelta:
    """Parse a subset of ISO-8601 durations to :class:`timedelta`.

    Supports ``P[nY][nM][nD][T[nH][nM][nS]]``.
    Year = 365 days, Month = 30 days (approximations).
    """
    m = _ISO_DURATION_RE.match(s)
    if not m:
        raise ValueError(f"Invalid ISO 8601 duration: {s!r}")

    years = int(m.group(1) or 0)
    months = int(m.group(2) or 0)
    days = int(m.group(3) or 0)
    hours = int(m.group(4) or 0)
    minutes = int(m.group(5) or 0)
    seconds = float(m.group(6) or 0)

    total_days = years * 365 + months * 30 + days
    return timedelta(
        days=total_days,
        hours=hours,
        minutes=minutes,
        seconds=seconds,
    )


# ---------------------------------------------------------------------------
# PeriodicRefreshConstraint
# ---------------------------------------------------------------------------


class PeriodicRefreshConstraint(ToolConstraint):
    """Limit invocations to *max_per_window* within each rolling window.

    Parameters
    ----------
    max_per_window:
        How many invocations are allowed per window.
    window_duration:
        ISO-8601 duration string, e.g. ``"PT5H"`` for 5 hours.
    scope:
        ``"global"`` — every patron's calls of the tool in the last
        *window_duration* count against one shared limit.
        ``"per_patron"`` — each patron's own calls count against their limit.
    """

    def __init__(
        self,
        max_per_window: int,
        window_duration: str,
        scope: str = "global",
    ) -> None:
        self.max_per_window = max_per_window
        self.window_duration = window_duration
        self.scope = scope
        self._delta = parse_iso_duration(window_duration)

    @property
    def global_window(self) -> timedelta | None:
        """The rolling window whose all-patron calls this step counts, if it is global."""
        return None if self.scope == "per_patron" else self._delta

    def evaluate(self, context: ConstraintContext) -> ConstraintResult:
        now = context.env.utc_now
        # Every call counted now has left the window by then: the latest a slot opens.
        window_end = now + self._delta
        count = (
            context.env.calls_since(now - self._delta)
            if self.global_window is None
            else context.env.global_calls_within(self._delta)
        )

        remaining = max(0, self.max_per_window - count)

        if remaining <= 0:
            return ConstraintResult(
                allowed=False,
                reason="rate_limited",
                message=(
                    f"Rate limit reached ({self.max_per_window} per "
                    f"{self.window_duration}). Try again later."
                ),
                retry_after=window_end.astimezone(UTC),
                metadata={"remaining_in_window": 0},
            )

        return ConstraintResult(
            allowed=True,
            metadata={"remaining_in_window": remaining},
        )

    def describe(self) -> str:
        return (
            f"Rate-limited to {self.max_per_window} invocations "
            f"per {self.window_duration} ({self.scope})."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "periodic_refresh",
            "max_per_window": self.max_per_window,
            "window_duration": self.window_duration,
            "scope": self.scope,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PeriodicRefreshConstraint:
        return cls(
            max_per_window=int(data["max_per_window"]),
            window_duration=str(data["window_duration"]),
            scope=str(data.get("scope", "global")),
        )

    @classmethod
    def schema(cls) -> ConstraintSchema:
        return ConstraintSchema(
            type="periodic_refresh",
            category="Access",
            description="Rate-limit invocations to a maximum per rolling time window.",
            params=[
                ParamSchema(name="max_per_window", type="int", description="Max invocations allowed per window."),
                ParamSchema(name="window_duration", type="string", description="ISO-8601 duration (e.g. PT5H for 5 hours)."),
                ParamSchema(name="scope", type="string", required=False, default="global", description="'global' or 'per_patron'."),
            ],
        )
