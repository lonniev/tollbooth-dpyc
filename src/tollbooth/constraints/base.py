"""Base classes for the Tollbooth Constraint Engine.

Defines the ToolConstraint ABC, ConstraintContext (with its three frozen
sub-snapshots), ConstraintResult, and PriceModifier.  Every baked-in
constraint inherits from ToolConstraint.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

# ---------------------------------------------------------------------------
# Context snapshots — frozen, read-only views of patron/env state
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LedgerSnapshot:
    """Read-only snapshot of a patron's ledger state."""

    balance_api_sats: int = 0
    total_deposited_api_sats: int = 0
    total_consumed_api_sats: int = 0
    total_expired_api_sats: int = 0


@dataclass(frozen=True)
class PatronIdentity:
    """Patron identification context."""

    npub: str = ""
    membership_tier: str = "default"
    join_date: str | None = None  # ISO-8601 datetime string


@dataclass(frozen=True)
class EnvironmentSnapshot:
    """Runtime environment context."""

    utc_now: datetime  # Current UTC time
    tool_name: str = ""
    invocation_count: int = 0  # Per-patron total invocations for this tool
    global_demand: tuple[tuple[str, int], ...] = ()  # (tool_name, count) pairs
    daily_calls: tuple[tuple[str, int], ...] = ()  # (ISO day, patron's calls of this tool)
    window_calls: tuple[tuple[int, int], ...] = ()  # (window seconds, every patron's calls of this tool)

    def calls_since(self, since: datetime) -> int:
        """The patron's calls of this tool on every day touching ``since`` or later.

        Usage is kept per day, so a whole day counts when any of it falls inside
        the window: a limit may hold a little long, and never lets extra calls through.
        """
        first_day = since.date().isoformat()
        return sum(calls for day, calls in self.daily_calls if day >= first_day)

    def global_calls_within(self, window: timedelta) -> int:
        """Every patron's calls of this tool within the last ``window``, or 0 if not loaded."""
        seconds = int(window.total_seconds())
        for loaded, calls in self.window_calls:
            if loaded == seconds:
                return calls
        return 0

    def demand_for(self, tool_name: str) -> int:
        """Return the global demand count for *tool_name*, or 0 if unknown."""
        for name, count in self.global_demand:
            if name == tool_name:
                return count
        return 0

    def supply_total_for(self, tool_name: str) -> int:
        """Return the lifetime invocation total for *tool_name*, or 0."""
        key = f"{tool_name}:__total__"
        for name, count in self.global_demand:
            if name == key:
                return count
        return 0


@dataclass(frozen=True)
class ConstraintContext:
    """All context available to constraint evaluation."""

    ledger: LedgerSnapshot
    patron: PatronIdentity
    env: EnvironmentSnapshot

    # Pre-loaded patron-side state the chain may want to read.
    # Populated by the runtime (via ``CouponsVault.fetch_redemptions_for_chain``)
    # before walking the chain so ``CouponConstraint.evaluate`` stays sync.
    # ``None`` means "no redemptions were pre-loaded" — distinct from an
    # empty map (loader ran, patron has zero redemptions).
    coupon_redemptions: Any | None = None  # CouponRedemptionMap | None


# ---------------------------------------------------------------------------
# PriceModifier
# ---------------------------------------------------------------------------


@dataclass
class PriceModifier:
    """Price adjustment produced by a pricing constraint."""

    discount_percent: float = 0.0  # e.g. 50.0 for 50% off
    discount_sats: int = 0  # absolute discount in api-sats
    free: bool = False  # override to zero cost
    bonus_multiplier: float = 1.0  # e.g. 1.25 for 25% more value
    surge_multiplier: float = 1.0  # e.g. 1.5 for 50% surge markup
    max_discount_sats: int = 0  # cap on the percent discount in api-sats (0 = no cap)

    def apply_to(self, base_price: int) -> int:
        """Apply this modifier to *base_price* and return the adjusted price.

        Order: free → surge markup → bonus reduction → percent discount → absolute discount.

        Each step is independent and composable:
        - **surge_multiplier** increases the price (demand-driven markup).
        - **bonus_multiplier** decreases the price (loyalty/bulk reward — you
          get more value per sat, so the effective cost drops).
        - **discount_percent** takes a percentage off the post-adjustment price,
          at most **max_discount_sats** when that is set.
        - **discount_sats** takes a flat amount off last.
        """
        if self.free:
            return 0
        price = base_price
        if self.surge_multiplier != 1.0:
            price = int(price * self.surge_multiplier)
        if self.bonus_multiplier != 1.0:
            price = max(1, int(price / self.bonus_multiplier))
        if self.discount_percent > 0:
            discount = int(price * self.discount_percent / 100)
            if self.max_discount_sats > 0:
                discount = min(discount, self.max_discount_sats)
            price = max(0, price - discount)
        if self.discount_sats > 0:
            price = max(0, price - self.discount_sats)
        return price

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {}
        if self.discount_percent:
            d["discount_percent"] = self.discount_percent
        if self.discount_sats:
            d["discount_sats"] = self.discount_sats
        if self.free:
            d["free"] = True
        if self.bonus_multiplier != 1.0:
            d["bonus_multiplier"] = self.bonus_multiplier
        if self.surge_multiplier != 1.0:
            d["surge_multiplier"] = self.surge_multiplier
        if self.max_discount_sats:
            d["max_discount_sats"] = self.max_discount_sats
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PriceModifier:
        return cls(
            discount_percent=float(data.get("discount_percent", 0.0)),
            discount_sats=int(data.get("discount_sats", 0)),
            free=bool(data.get("free", False)),
            bonus_multiplier=float(data.get("bonus_multiplier", 1.0)),
            surge_multiplier=float(data.get("surge_multiplier", 1.0)),
            max_discount_sats=int(data.get("max_discount_sats", 0)),
        )


# ---------------------------------------------------------------------------
# ConstraintResult
# ---------------------------------------------------------------------------


@dataclass
class ConstraintResult:
    """Result of evaluating a single constraint."""

    allowed: bool = True
    reason: str = ""  # machine-readable denial code
    message: str = ""  # human-readable explanation
    retry_after: datetime | None = None
    price_modifier: PriceModifier | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# ToolConstraint ABC
# ---------------------------------------------------------------------------


@dataclass
class ParamSchema:
    """Schema for a single constraint parameter."""

    name: str
    type: str  # "int", "float", "string", "bool", "schedule", "timezone", "tiers"
    required: bool = True
    default: Any = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "type": self.type,
            "required": self.required,
        }
        if self.default is not None:
            d["default"] = self.default
        if self.description:
            d["description"] = self.description
        return d


@dataclass
class ConstraintSchema:
    """Schema describing a constraint type and its parameters."""

    type: str
    category: str  # "Pricing", "Access", "Dynamic"
    description: str
    params: list[ParamSchema] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "category": self.category,
            "description": self.description,
            "params": [p.to_dict() for p in self.params],
        }


class ToolConstraint(ABC):
    """Abstract base for all constraints."""

    @abstractmethod
    def evaluate(self, context: ConstraintContext) -> ConstraintResult:
        """Evaluate this constraint against *context*."""
        ...

    @abstractmethod
    def describe(self) -> str:
        """Return a human-readable description of this constraint."""
        ...

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict (including ``type`` key)."""
        ...

    @classmethod
    @abstractmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolConstraint:
        """Deserialize from a JSON-compatible dict."""
        ...

    @classmethod
    @abstractmethod
    def schema(cls) -> ConstraintSchema:
        """Return this constraint type's parameter schema (for editors)."""
        ...
