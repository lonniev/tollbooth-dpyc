"""What a relay says about itself (NIP-11), read before a courier trusts it.

A courier rendezvous has to hold a DM until its recipient fetches it, which a
human takes minutes to do. A relay that keeps events only in memory loses them
on its own schedule (a restart, a full buffer, an idle sweep) while still
answering ``OK`` to the write and ``EOSE`` to the read, so neither the publish
ack nor the DM-read probe can tell it from a relay that keeps its word. The one
place such a relay admits what it is, is its NIP-11 information document.

This module reads that document and names the relays that say they will not
keep a DM. It decides only on what the relay itself declares:

- its ``software``, ``name`` or ``description`` matches
  :data:`IN_MEMORY_RELAY_MARKERS`; or
- its ``retention`` policy covers the DM kinds for less time than a courier DM
  lives (or for no events at all).

A relay whose document cannot be fetched, or says none of this, is NOT refused
here: an unreachable or silent relay is judged by the probes that already exist.
The verdict is cached by the caller together with the DM-read verdict.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

#: Lower-case fragments of a relay's NIP-11 ``software``, ``name`` or
#: ``description`` that mark an in-memory relay. The ONE list of them: add a
#: marker here when a new memory-only relay implementation appears.
IN_MEMORY_RELAY_MARKERS: tuple[str, ...] = (
    "memlay",
    "memrelay",
    "in-memory",
    "in memory",
    "memory-only",
    "memory only",
)

#: A NIP-11 fetch is one small HTTP GET on the path of opening a channel.
NIP11_TIMEOUT_SECONDS = 3.0

_TEXT_FIELDS = ("software", "name", "description")


def _http_url(relay_url: str) -> str:
    """The HTTP address of a relay's information document (wss -> https)."""
    if relay_url.startswith("wss://"):
        return "https://" + relay_url[len("wss://"):]
    if relay_url.startswith("ws://"):
        return "http://" + relay_url[len("ws://"):]
    return relay_url


def fetch_relay_info(relay_url: str) -> dict[str, Any] | None:
    """The relay's NIP-11 document, or ``None`` when it cannot be read.

    Never raises: a relay that serves no document is simply unknown.
    """
    try:
        response = httpx.get(
            _http_url(relay_url),
            headers={"Accept": "application/nostr+json"},
            timeout=NIP11_TIMEOUT_SECONDS,
            follow_redirects=True,
        )
        response.raise_for_status()
        info = response.json()
    except Exception as exc:  # noqa: BLE001 — unreadable means unknown, not refused
        logger.debug("No NIP-11 document from %s: %s", relay_url, exc)
        return None
    return info if isinstance(info, dict) else None


def _covers(kinds: Any, kind: int) -> bool:
    """Whether a retention entry's ``kinds`` list includes ``kind`` (none listed = all)."""
    if kinds is None:
        return True
    if not isinstance(kinds, list):
        return False
    for item in kinds:
        if item == kind:
            return True
        is_range = isinstance(item, list) and len(item) == 2 and all(isinstance(n, int) for n in item)
        if is_range and item[0] <= kind <= item[1]:
            return True
    return False


def _retention_refusal(retention: Any, dm_kinds: tuple[int, ...], min_seconds: int) -> str | None:
    if not isinstance(retention, list):
        return None
    for entry in retention:
        if not isinstance(entry, dict):
            continue
        if not any(_covers(entry.get("kinds"), kind) for kind in dm_kinds):
            continue
        time_kept = entry.get("time")
        count_kept = entry.get("count")
        if count_kept == 0:
            return "its retention policy keeps no DMs"
        if isinstance(time_kept, int) and not isinstance(time_kept, bool) and time_kept < min_seconds:
            return f"its retention policy keeps DMs only {time_kept}s, less than the {min_seconds}s a courier DM lives"
    return None


def memory_only_reason(
    info: dict[str, Any], *, dm_kinds: tuple[int, ...], min_retention_seconds: int,
) -> str | None:
    """Why this NIP-11 document marks a relay unfit to hold a DM, or ``None``."""
    for field in _TEXT_FIELDS:
        value = info.get(field)
        if not isinstance(value, str):
            continue
        lowered = value.lower()
        for marker in IN_MEMORY_RELAY_MARKERS:
            if marker in lowered:
                return f"it describes itself as an in-memory relay ({field}: {value[:60]!r})"
    return _retention_refusal(info.get("retention"), dm_kinds, min_retention_seconds)


def relay_refusal(
    relay_url: str, *, dm_kinds: tuple[int, ...], min_retention_seconds: int,
) -> str | None:
    """Why ``relay_url`` must not be a courier rendezvous, or ``None`` to carry on.

    ``None`` covers both "the relay looks fine" and "the relay says nothing".
    """
    info = fetch_relay_info(relay_url)
    if info is None:
        return None
    return memory_only_reason(
        info, dm_kinds=dm_kinds, min_retention_seconds=min_retention_seconds,
    )
