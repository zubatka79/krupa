"""
Thread-safe US Macro News Calendar Guard (`config/macro_events_utc.json`) aligned to Polish time (`Europe/Warsaw`).

Rules:
  - Uses IANA `ZoneInfo("Europe/Warsaw")` (automatic winter CET = UTC+1 / summer CEST = UTC+2 transitions).
  - Blocks ONLY new trade entries in exact half-open window `[T - pre_minutes, T + post_minutes)`
    (default `[T - 60m .. T + 45m)`): pause engages at the exact second `T - 60m` and bot returns
    to work at the exact second `T + 45m` with zero timezone or DST shift.
  - Never touches open positions, BE transitions, or server-side TP/SL.
  - Auto-reloads JSON when file mtime changes (no bot restart needed after weekly update).
  - Emits a horizon warning when the farthest scheduled event is < 3 days ahead (or missing).
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

logger = logging.getLogger("vika.macro_calendar")

WARSAW_TZ = ZoneInfo("Europe/Warsaw")
NY_TZ = ZoneInfo("America/New_York")


def to_warsaw(dt: datetime) -> datetime:
    """Convert any aware datetime (or UTC-assumed naive) to Europe/Warsaw (CET/CEST)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(WARSAW_TZ)


def fmt_warsaw(dt: datetime, fmt: str = "%Y-%m-%d %H:%M %Z") -> str:
    """Format a datetime in Polish time (Europe/Warsaw, showing CET in winter / CEST in summer)."""
    return to_warsaw(dt).strftime(fmt)


def fmt_warsaw_ts_ms(ts_ms: int, fmt: str = "%d.%m %H:%M %Z") -> str:
    """Format epoch milliseconds in Polish time (Europe/Warsaw, CET/CEST)."""
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).astimezone(WARSAW_TZ).strftime(fmt)


@dataclass(frozen=True)
class MacroEvent:
    event_type: str
    title: str
    dt_utc: datetime
    iso_utc: str
    dt_warsaw: datetime
    iso_warsaw: str

    def window_warsaw(self, pre_minutes: int = 60, post_minutes: int = 45) -> Tuple[datetime, datetime]:
        start_u = self.dt_utc - timedelta(minutes=pre_minutes)
        end_u = self.dt_utc + timedelta(minutes=post_minutes)
        return start_u.astimezone(WARSAW_TZ), end_u.astimezone(WARSAW_TZ)


@dataclass(frozen=True)
class MacroCalendarStatus:
    in_blackout: bool
    active_event: Optional[MacroEvent]
    blackout_end_utc: Optional[datetime]
    next_event: Optional[MacroEvent]
    upcoming_events: Tuple[MacroEvent, ...]
    horizon_days: float
    horizon_warning: bool
    pre_minutes: int
    post_minutes: int
    calendar_error: Optional[str] = None
    blackout_start_utc: Optional[datetime] = None
    blackout_start_warsaw: Optional[datetime] = None
    blackout_end_warsaw: Optional[datetime] = None

    @property
    def short_label(self) -> str:
        if self.calendar_error:
            return f"⚠️ Ошибка календаря ({self.calendar_error})"
        if self.in_blackout and self.active_event is not None:
            end_pl = self.blackout_end_warsaw or (to_warsaw(self.blackout_end_utc) if self.blackout_end_utc else None)
            end_s = end_pl.strftime("%H:%M %Z") if end_pl else "?"
            return f"🚫 ПАУЗА [{self.active_event.event_type}] до {end_s}"
        if self.next_event is not None:
            dt_s = self.next_event.dt_warsaw.strftime("%d.%m %H:%M %Z")
            warn = " ⚠️ горизонт &lt;3д!" if self.horizon_warning else ""
            return f"🟢 Открыто | След.: {self.next_event.event_type} {dt_s}{warn}"
        return "⚠️ Нет будущих событий (обнови календарь!)"


def _parse_iso_utc(raw: str) -> datetime:
    s = str(raw or "").strip()
    if not s:
        raise ValueError("Empty UTC timestamp")
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_warsaw_str(raw: str) -> datetime:
    """Parse an ISO-8601 or local Polish timestamp in Europe/Warsaw (automatic CET/CEST)."""
    s = str(raw or "").strip()
    if not s:
        raise ValueError("Empty Warsaw timestamp")
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=WARSAW_TZ)
    return dt.astimezone(WARSAW_TZ)


def _parse_event_timestamps(item: Dict[str, Any]) -> Tuple[datetime, datetime]:
    """
    Resolve `(dt_utc, dt_warsaw)` from an event entry supporting `warsaw` (`Europe/Warsaw`)
    and/or `utc`. If both are provided, strictly verifies they represent the same instant.
    """
    raw_w = str(item.get("warsaw") or "").strip()
    raw_u = str(item.get("utc") or "").strip()
    if not raw_w and not raw_u:
        raise ValueError(f"Event '{item.get('title') or item.get('type')}' missing both 'warsaw' and 'utc'")

    dt_w: Optional[datetime] = _parse_warsaw_str(raw_w) if raw_w else None
    dt_u: Optional[datetime] = _parse_iso_utc(raw_u) if raw_u else None

    if dt_w is not None and dt_u is not None:
        diff_sec = abs((dt_w.astimezone(timezone.utc) - dt_u).total_seconds())
        if diff_sec > 1.0:
            raise ValueError(
                f"Timezone mismatch in calendar event '{item.get('type')}': "
                f"warsaw={raw_w} ({dt_w.astimezone(timezone.utc).isoformat()}) != utc={raw_u} ({dt_u.isoformat()})"
            )
        return dt_u, dt_u.astimezone(WARSAW_TZ)
    if dt_w is not None:
        return dt_w.astimezone(timezone.utc), dt_w
    assert dt_u is not None
    return dt_u, dt_u.astimezone(WARSAW_TZ)


class MacroCalendarGuard:
    def __init__(
        self,
        calendar_path: str | Path,
        *,
        runtime_override_path: Optional[str | Path] = None,
        pre_minutes: int = 60,
        post_minutes: int = 45,
        horizon_warn_days: float = 3.0,
    ) -> None:
        self.path = Path(calendar_path)
        self.runtime_override_path = Path(runtime_override_path) if runtime_override_path else None
        self.default_pre = int(pre_minutes)
        self.default_post = int(post_minutes)
        self.horizon_warn_days = float(horizon_warn_days)

        self._lock = threading.RLock()
        self._mtimes: Tuple[float, float] = (-1.0, -1.0)
        self._events: List[MacroEvent] = []
        self._pre_min: int = self.default_pre
        self._post_min: int = self.default_post
        self._last_error: Optional[str] = None
        self._active_source: str = str(self.path.name)
        self._reload_if_needed(force=True)

    def _parse_file(self, fp: Path) -> Tuple[List[MacroEvent], int, int, str]:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        bw = raw.get("blackout_window") or {}
        # the bot config is the floor: a calendar file with a shorter window can't shrink it
        pre_m = max(int(bw.get("pre_minutes", self.default_pre)), self.default_pre)
        post_m = max(int(bw.get("post_minutes", self.default_post)), self.default_post)
        parsed: List[MacroEvent] = []
        for item in raw.get("events", []):
            ev_type = str(item.get("type", "")).strip().upper()
            title = str(item.get("title", "")).strip() or ev_type
            dt_utc, dt_warsaw = _parse_event_timestamps(item)
            parsed.append(
                MacroEvent(
                    event_type=ev_type,
                    title=title,
                    dt_utc=dt_utc,
                    iso_utc=dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    dt_warsaw=dt_warsaw,
                    iso_warsaw=dt_warsaw.isoformat(timespec="seconds"),
                )
            )
        parsed.sort(key=lambda e: e.dt_utc)
        upd = str(raw.get("updated_at_warsaw") or raw.get("updated_at_utc") or "")
        return parsed, pre_m, post_m, upd

    def _reload_if_needed(self, force: bool = False) -> None:
        with self._lock:
            m1 = self.path.stat().st_mtime if self.path.exists() else -1.0
            m2 = (
                self.runtime_override_path.stat().st_mtime
                if (self.runtime_override_path is not None and self.runtime_override_path.exists())
                else -1.0
            )
            cur_mtimes = (m1, m2)
            if (not force) and cur_mtimes == self._mtimes:
                return

            candidates: List[Tuple[str, Path]] = []
            if self.path.exists():
                candidates.append((self.path.name, self.path))
            if self.runtime_override_path is not None and self.runtime_override_path.exists():
                candidates.append((f"runtime:{self.runtime_override_path.name}", self.runtime_override_path))

            if not candidates:
                self._last_error = f"Файл не найден: {self.path.name}"
                return

            best: Optional[Tuple[datetime, str, List[MacroEvent], int, int]] = None
            last_exc: Optional[Exception] = None
            for lbl, fp in candidates:
                try:
                    evs, pre_m, post_m, upd = self._parse_file(fp)
                    if not evs:
                        continue
                    farthest = evs[-1].dt_utc
                    if best is None or farthest > best[0]:
                        best = (farthest, lbl, evs, pre_m, post_m)
                except Exception as exc:
                    last_exc = exc
                    logger.warning("Failed parsing macro calendar %s: %s", fp, exc)

            if best is not None:
                _, lbl, evs, pre_m, post_m = best
                self._events = evs
                self._pre_min = pre_m
                self._post_min = post_m
                self._mtimes = cur_mtimes
                self._active_source = lbl
                self._last_error = None
                logger.info(
                    "Loaded macro calendar %s (Europe/Warsaw): %d events (window [-%dm..+%dm), latest=%s).",
                    lbl, len(evs), pre_m, post_m, evs[-1].iso_warsaw,
                )
            elif last_exc is not None:
                self._last_error = str(last_exc)
                logger.error("Failed loading macro calendar (keeping previous %d events): %s", len(self._events), last_exc)

    def evaluate(self, now_utc: Optional[datetime] = None) -> MacroCalendarStatus:
        self._reload_if_needed()
        if now_utc is None:
            now = datetime.now(WARSAW_TZ).astimezone(timezone.utc)
        elif now_utc.tzinfo is None:
            now = now_utc.replace(tzinfo=WARSAW_TZ).astimezone(timezone.utc)
        else:
            now = now_utc.astimezone(timezone.utc)

        with self._lock:
            events = list(self._events)
            pre_m = self._pre_min
            post_m = self._post_min
            err = self._last_error

        pre_td = timedelta(minutes=pre_m)
        post_td = timedelta(minutes=post_m)

        active_ev: Optional[MacroEvent] = None
        blackout_start: Optional[datetime] = None
        blackout_end: Optional[datetime] = None
        upcoming: List[MacroEvent] = []

        for ev in events:
            win_start = ev.dt_utc - pre_td
            win_end = ev.dt_utc + post_td
            # Half-open [T - pre_minutes, T + post_minutes):
            # Pause starts at exact T - pre_minutes; bot returns to work at exact T + post_minutes.
            if win_start <= now < win_end:
                if active_ev is None or win_end > (blackout_end or win_end):
                    active_ev = ev
                    blackout_start = win_start
                    blackout_end = win_end
            if ev.dt_utc >= now:
                upcoming.append(ev)

        if upcoming:
            farthest_dt = upcoming[-1].dt_utc
            horizon_days = round((farthest_dt - now).total_seconds() / 86400.0, 2)
        else:
            horizon_days = 0.0

        horizon_warning = (horizon_days < self.horizon_warn_days) or (len(upcoming) == 0)
        return MacroCalendarStatus(
            in_blackout=active_ev is not None,
            active_event=active_ev,
            blackout_end_utc=blackout_end,
            next_event=upcoming[0] if upcoming else None,
            upcoming_events=tuple(upcoming[:6]),
            horizon_days=horizon_days,
            horizon_warning=horizon_warning,
            pre_minutes=pre_m,
            post_minutes=post_m,
            calendar_error=err,
            blackout_start_utc=blackout_start,
            blackout_start_warsaw=blackout_start.astimezone(WARSAW_TZ) if blackout_start else None,
            blackout_end_warsaw=blackout_end.astimezone(WARSAW_TZ) if blackout_end else None,
        )
