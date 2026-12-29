"""A process clock the membership tests can freeze.

Expiry checks read ``now()`` rather than waiting on the wall clock. Production
leaves the clock on ``time.time``. Tests freeze it, advance it, and reset it.
"""

from __future__ import annotations

import time

_frozen: float | None = None


def now() -> float:
    """Unix seconds. Frozen when a test has called :func:`freeze`."""
    if _frozen is not None:
        return _frozen
    return time.time()


def now_int() -> int:
    return int(now())


def freeze(ts: float) -> None:
    """Hold the clock at *ts* until :func:`advance` or :func:`reset`."""
    global _frozen
    _frozen = float(ts)


def advance(seconds: float) -> None:
    """Move a frozen clock forward. Freezes at the current reading first."""
    freeze(now() + float(seconds))


def reset() -> None:
    """Return to the wall clock."""
    global _frozen
    _frozen = None
