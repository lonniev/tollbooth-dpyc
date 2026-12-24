"""Neon control-plane client — proactive compute-quota watch for the Authority.

Neon is the DPYC economy's accounting books, and the books are the Authority's
responsibility. This module lets an Authority read, PROACTIVELY, how much of
each Neon project's compute allowance has been consumed and when it resets —
so it can raise a warning before a project 402s, instead of learning from a
patron who was told to "retry" through the outage.

It needs a Neon **API key** (org-scoped, personal or org key) — a NEW credential
that the ecosystem did not previously carry. The Authority delivers it via
Secure Courier like any other operator secret; until it arrives, the proactive
watch reports ``configured=false`` and the Authority falls back to reactive
self-detection (a 402 on its own vault) and to operator-reported alerts.

The compute allowance is not reliably exposed by the API for the Free plan, so
it is a parameter (``allowance_seconds``), defaulting to Neon Free's ~191.9
compute-hours. Override it per plan. All network shape is tolerant: missing
fields degrade to ``None`` rather than raising, because a health probe must
never itself become an outage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC
from typing import Any

logger = logging.getLogger(__name__)

NEON_API_BASE = "https://console.neon.tech/api/v2"

# Neon Free plan compute allowance ≈ 191.9 compute-hours per billing period.
FREE_COMPUTE_HOURS = 191.9
DEFAULT_ALLOWANCE_SECONDS = int(FREE_COMPUTE_HOURS * 3600)

# Neon Free plan storage allowance = 0.5 GiB per project. Storage is READABLE on
# Free (it rides on the /projects list), so it — not the Scale-only compute-hour
# metric — is the quota signal the health ladder can actually use on Free.
FREE_STORAGE_BYTES = 512 * 1024 * 1024

# Fraction-of-allowance thresholds for the health status ladder.
WARNING_AT = 0.80
CRITICAL_AT = 0.95

_LADDER_SEVERITY = {"exhausted": 3, "critical": 2, "warning": 1, "ok": 0}


def _ladder(frac: float | None) -> str | None:
    """Map a used-fraction to a rung, or None when the fraction is unknown."""
    if frac is None:
        return None
    if frac >= 1.0:
        return "exhausted"
    if frac >= CRITICAL_AT:
        return "critical"
    if frac >= WARNING_AT:
        return "warning"
    return "ok"


@dataclass
class ProjectUsage:
    """One Neon project's quota posture for the current billing period.

    Two axes: compute-hours (Scale-only to read; ``None`` on Free) and storage
    (Free-readable). ``status`` is the worse of whichever axes are known, so a
    Free project still reports a real, storage-driven health instead of a mute
    ``unknown``.
    """

    project_id: str
    name: str
    compute_seconds_used: int | None
    allowance_seconds: int
    quota_reset_at: str | None
    # Free-plan heartbeat: read straight from the /projects list (no Scale-only
    # consumption endpoint). When compute-hours can't be read (Free 403s the
    # consumption API), these still prove the project is alive and how full it is.
    last_active_at: str | None = None
    storage_bytes: int | None = None
    storage_allowance_bytes: int = FREE_STORAGE_BYTES

    @property
    def used_fraction(self) -> float | None:
        if self.compute_seconds_used is None or self.allowance_seconds <= 0:
            return None
        return self.compute_seconds_used / self.allowance_seconds

    @property
    def used_pct(self) -> float | None:
        frac = self.used_fraction
        return None if frac is None else round(frac * 100.0, 1)

    @property
    def storage_fraction(self) -> float | None:
        if self.storage_bytes is None or self.storage_allowance_bytes <= 0:
            return None
        return self.storage_bytes / self.storage_allowance_bytes

    @property
    def storage_pct(self) -> float | None:
        frac = self.storage_fraction
        return None if frac is None else round(frac * 100.0, 1)

    @property
    def status(self) -> str:
        """ok | warning | critical | exhausted | unknown.

        The worse of the compute and storage ladders, ignoring whichever is
        unknown. ``unknown`` only when NEITHER axis can be read.
        """
        rungs = [
            r for r in (_ladder(self.used_fraction), _ladder(self.storage_fraction))
            if r is not None
        ]
        if not rungs:
            return "unknown"
        return max(rungs, key=lambda r: _LADDER_SEVERITY[r])

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "name": self.name,
            "compute_seconds_used": self.compute_seconds_used,
            "compute_hours_used": (
                None if self.compute_seconds_used is None
                else round(self.compute_seconds_used / 3600.0, 1)
            ),
            "allowance_hours": round(self.allowance_seconds / 3600.0, 1),
            "used_pct": self.used_pct,
            "quota_reset_at": self.quota_reset_at,
            "status": self.status,
            # Free-plan heartbeat fields (present even when compute is 'unknown').
            # storage is the Free-readable quota signal that drives `status` when
            # compute-hours aren't available.
            "last_active_at": self.last_active_at,
            "storage_mb": (
                None if self.storage_bytes is None
                else round(self.storage_bytes / 1_000_000.0, 1)
            ),
            "storage_allowance_mb": round(self.storage_allowance_bytes / 1_000_000.0, 1),
            "storage_pct": self.storage_pct,
        }


class NeonAdminClient:
    """Thin read-only client over the Neon control-plane REST API.

    Only reads project consumption — it never mutates Neon. One short-lived
    ``httpx.AsyncClient`` per call set; the API key is Bearer-auth and is never
    logged.
    """

    def __init__(
        self,
        api_key: str,
        *,
        org_id: str = "",
        allowance_seconds: int = DEFAULT_ALLOWANCE_SECONDS,
        base_url: str = NEON_API_BASE,
    ) -> None:
        self._api_key = api_key
        self._org_id = org_id
        self._allowance_seconds = allowance_seconds
        self._base_url = base_url.rstrip("/")
        # Diagnostic breadcrumb from the last consumption_history probe: "" when
        # compute numbers came back clean, otherwise a short, credential-free
        # reason the caller can surface so "unknown" is never mute.
        self.last_usage_note: str = ""

    async def project_usage(self, own_db_host: str = "") -> list[ProjectUsage]:
        """List projects' quota posture for the current period.

        When ``own_db_host`` (the Authority's own Neon hostname) is given, the
        result is narrowed to the single project that hostname belongs to — so
        the panel shows just this Authority's database, not every project the
        org key can see. If the host can't be matched to a project, every
        project is returned with an explanatory ``last_usage_note`` (never an
        empty panel).

        Raises on transport/auth failure so the caller can distinguish "the
        key is bad" from "everything's healthy"; individual missing fields do
        NOT raise — they degrade to ``None`` (status ``unknown``).
        """
        import httpx

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            projects = await self._list_projects(client, headers)
            # Per-project COMPUTE-HOUR consumption lives in Neon's consumption_history
            # endpoint — a Scale-plan feature. On Free it 403s, and used_pct/status
            # stay "unknown"; last_usage_note explains why. Best-effort either way.
            used_by_id, self.last_usage_note = (
                await self._compute_seconds_by_project(client, headers)
            )
            # Narrow to THIS Authority's own project by matching its DSN host to
            # a project's endpoint host (needs the client still open).
            own_project_id = ""
            if own_db_host:
                own_project_id = await self._match_own_project(
                    client, headers, projects, own_db_host
                )

        out: list[ProjectUsage] = []
        for p in projects:
            if not isinstance(p, dict):
                continue
            pid = str(p.get("id") or "")
            # Heartbeat fields live on the /projects list object itself (Free-OK).
            last_active = p.get("compute_last_active_at") or p.get("updated_at")
            storage = p.get("synthetic_storage_size")
            out.append(
                ProjectUsage(
                    project_id=pid,
                    name=str(p.get("name") or pid or "unnamed"),
                    compute_seconds_used=used_by_id.get(pid),
                    allowance_seconds=self._allowance_seconds,
                    quota_reset_at=(
                        str(p["quota_reset_at"]) if p.get("quota_reset_at") else None
                    ),
                    last_active_at=str(last_active) if last_active else None,
                    storage_bytes=(
                        int(storage) if isinstance(storage, (int, float)) else None
                    ),
                )
            )

        # Narrow to the Authority's own project, if we matched one.
        if own_db_host:
            if own_project_id:
                out = [u for u in out if u.project_id == own_project_id]
            elif out:
                self.last_usage_note = (
                    f"{self.last_usage_note} | could not match this Authority's DB host "
                    f"to one of {len(out)} projects; showing all"
                ).strip(" |")

        # Self-verifying breadcrumb: if compute is unavailable AND we surfaced no
        # storage for any project, our field-name guess missed — name the real
        # keys once so the next read designs against ground truth, not a guess.
        if (
            not used_by_id
            and out
            and all(u.storage_bytes is None for u in out)
            and isinstance(projects[0], dict)
        ):
            keys = ", ".join(sorted(projects[0].keys()))
            self.last_usage_note = (
                f"{self.last_usage_note} | /projects fields available: {keys}"
            ).strip(" |")
        return out

    @staticmethod
    def _endpoint_id(host: str) -> str:
        """The stable endpoint id from a Neon host — the first dot-segment with
        any ``-pooler`` suffix stripped. ``ep-cool-name-a1b2-pooler.us-east-2
        .aws.neon.tech`` → ``ep-cool-name-a1b2``. Pooler and direct hosts share
        this id, so it matches a connection DSN to a control-plane endpoint.
        """
        first = (host or "").lower().split(".", 1)[0]
        return first.removesuffix("-pooler")

    async def _match_own_project(
        self, client: Any, headers: dict[str, str], projects: list[Any], own_host: str
    ) -> str:
        """Return the project_id whose endpoint host matches ``own_host``, or "".

        One ``/projects/{id}/endpoints`` call per project until a match is found
        (typically the org's handful of projects). Best-effort and tolerant: any
        error just means "no match" — the caller then shows all rather than none.
        """
        own_id = self._endpoint_id(own_host)
        if not own_id:
            return ""
        for p in projects:
            if not isinstance(p, dict):
                continue
            pid = str(p.get("id") or "")
            if not pid:
                continue
            try:
                resp = await client.get(
                    f"{self._base_url}/projects/{pid}/endpoints", headers=headers
                )
                if resp.is_error:
                    continue
                endpoints = resp.json().get("endpoints") or []
            except Exception:  # noqa: BLE001, S112 — best-effort match; never raise
                continue
            for ep in endpoints:
                host = ep.get("host") if isinstance(ep, dict) else None
                if host and self._endpoint_id(str(host)) == own_id:
                    return pid
        return ""

    async def _compute_seconds_by_project(
        self, client: Any, headers: dict[str, str]
    ) -> tuple[dict[str, int], str]:
        """Sum each project's ``compute_time_seconds`` for the current billing
        period via Neon's ``consumption_history`` endpoint (the /projects list
        omits it, so used_pct would otherwise always be 'unknown').

        Returns ``(used_by_project_id, note)``. ``note`` is ``""`` on a clean read
        and otherwise a short, credential-free reason usage is unavailable — an
        HTTP status + Neon's own message, a transport error, or "no rows in
        range". Best-effort and tolerant: any failure returns an empty map (usage
        degrades to None) but NEVER a mute one — a health probe that can't read
        usage should say why, not just show "unknown".

        Granularity is **daily**, not monthly: a monthly bucket for an
        *in-progress* month can come back empty (the period hasn't closed), which
        is precisely how usage silently read as "unknown". Daily buckets exist
        from the 1st onward and sum to month-to-date compute.
        """
        from datetime import datetime

        try:
            now = datetime.now(UTC)
            # Current period ≈ the calendar month — Neon Free resets on the 1st,
            # which is what quota_reset_at reflects. Day-granular buckets from the
            # 1st to now sum to month-to-date (≤ 31 buckets/project, under limit).
            start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            rows = await self._consumption_history_pages(client, headers, start, now)
        except _ConsumptionHTTPError as exc:
            logger.info("Neon consumption_history %s: %s", exc.status_code, exc.message)
            hint = ""
            if exc.status_code in (401, 403):
                hint = (
                    " — the Neon key may lack consumption-metrics scope, or the"
                    " plan doesn't expose per-project consumption"
                )
            return {}, f"consumption_history {exc.status_code}{hint}: {exc.message}"
        except Exception as exc:  # noqa: BLE001 — best-effort probe; must never raise
            logger.info("Neon consumption_history read failed: %s", exc)
            return {}, f"consumption_history read error: {str(exc)[:160]}"

        out: dict[str, int] = {}
        for proj in rows:
            if not isinstance(proj, dict):
                continue
            pid = str(proj.get("project_id") or "")
            if not pid:
                continue
            total = 0.0
            seen = False
            for period in proj.get("periods") or []:
                if not isinstance(period, dict):
                    continue
                for c in period.get("consumption") or []:
                    v = c.get("compute_time_seconds") if isinstance(c, dict) else None
                    if isinstance(v, (int, float)):
                        total += v
                        seen = True
            if seen:
                out[pid] = int(total)
        if not out:
            # The call SUCCEEDED but carried no compute rows for the window —
            # distinct from an HTTP failure, and worth saying so.
            return {}, (
                "consumption_history returned no compute rows for the current "
                f"period ({len(rows)} project entries, none with usage)"
            )
        return out, ""

    async def _list_projects(
        self, client: Any, headers: dict[str, str]
    ) -> list[Any]:
        """Walk ``GET /projects`` with Neon cursor pagination (limit 1–400).

        Neon returns ``pagination.cursor`` even on the last page, so paging
        stops when a page is empty or shorter than ``limit``.
        """
        limit = 400
        projects: list[Any] = []
        cursor = ""
        seen: set[str] = set()
        while True:
            params: dict[str, str] = {"limit": str(limit)}
            if self._org_id:
                params["org_id"] = self._org_id
            if cursor:
                params["cursor"] = cursor
            resp = await client.get(
                f"{self._base_url}/projects", params=params, headers=headers
            )
            if resp.is_error:
                hint = (
                    " (an org-scoped Neon key needs neon_org_id — deliver it via Secure "
                    "Courier alongside neon_api_key)"
                    if resp.status_code == 400 and not self._org_id
                    else ""
                )
                raise RuntimeError(
                    f"Neon /projects {resp.status_code}{hint}: {resp.text[:200].strip()}"
                )
            data = resp.json()
            page = data.get("projects") if isinstance(data, dict) else None
            page = page or []
            projects.extend(page)
            next_cursor = ""
            if isinstance(data, dict):
                next_cursor = str((data.get("pagination") or {}).get("cursor") or "")
            if (
                not page
                or len(page) < limit
                or not next_cursor
                or next_cursor == cursor
                or next_cursor in seen
            ):
                break
            seen.add(next_cursor)
            cursor = next_cursor
        return projects

    async def _consumption_history_pages(
        self,
        client: Any,
        headers: dict[str, str],
        start: Any,
        now: Any,
    ) -> list[Any]:
        """Walk consumption_history pages. Raises ``_ConsumptionHTTPError`` on HTTP failure."""
        limit = 100
        rows: list[Any] = []
        cursor = ""
        seen: set[str] = set()
        while True:
            params: dict[str, str] = {
                "from": start.isoformat().replace("+00:00", "Z"),
                "to": now.isoformat().replace("+00:00", "Z"),
                "granularity": "daily",
                "limit": str(limit),
            }
            if self._org_id:
                params["org_id"] = self._org_id
            if cursor:
                params["cursor"] = cursor
            resp = await client.get(
                f"{self._base_url}/consumption_history/projects",
                params=params,
                headers=headers,
            )
            if resp.is_error:
                raise _ConsumptionHTTPError(resp.status_code, resp.text[:180].strip())
            data = resp.json()
            page = (data.get("projects") if isinstance(data, dict) else None) or []
            rows.extend(page)
            next_cursor = ""
            if isinstance(data, dict):
                next_cursor = str((data.get("pagination") or {}).get("cursor") or "")
            if (
                not page
                or len(page) < limit
                or not next_cursor
                or next_cursor == cursor
                or next_cursor in seen
            ):
                break
            seen.add(next_cursor)
            cursor = next_cursor
        return rows


class _ConsumptionHTTPError(Exception):
    """HTTP failure from consumption_history, kept off the public client API."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
