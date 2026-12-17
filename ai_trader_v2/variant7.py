"""
Variant 7 ("всё вместе"): four switchable changes on top of the live bot, all on CLOSED 15m bars.

  night  - no new entries when the closed signal bar opens at 21:00-23:45 UTC (entries 21:15..00:00 UTC).
  tp3    - take profit x0.75 (4% -> 3%, storm 4.5% -> 3.375%) for mean-reversion keys and Q4.
  eql    - at BE (+1% close): if an equal-lows shelf (short) / equal-highs shelf (long) lies between price and TP,
           the stop goes to -2% instead of +0.3%; once BTC closes beyond its last-hour high (short) / low (long),
           the stop is pulled to the +0.3% lock.
  steps  - best close +2.2% -> stop +0.7%, +2.6% -> stop +1.2%.

Each part has a Telegram switch (kv_state key "v7_<name>", "1" on / "0" off; default from config).
Backtest 2026 (execution price 0.05% worse, taker 0.1% / maker 0.036%), $500 start:
  7m  $17,822 -> $24,675, stops 38 -> 31, DD -25.3% -> -23.6%
  5m  $8,725  -> $11,603, stops 26 -> 25, DD -23.4% -> -23.1%
  year $137,040 -> $160,771, stops 64 -> 56, DD -25.3% -> -23.6%
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

M15_MS = 15 * 60 * 1000
PARTS: Tuple[str, ...] = ("night", "tp3", "eql", "steps")
PART_LABELS: Dict[str, str] = {
    "night": "🌙 Нет входов 21-24 UTC",
    "tp3": "🎯 Тейк 3% (возвратные+Q4)",
    "eql": "🧲 BE по полке EQL + BTC",
    "steps": "🪜 Ступени 2.2→0.7 / 2.6→1.2",
}
DEFAULT_TP3_KEYS = (
    "N2_BB_SQZ_REJECT_S", "N2_BB_SQZ_REJECT_L", "T3_RSI7_OVERSOLD", "S3_RSI7_OVERBOUGHT",
    "T4_STOCH_CROSS_LOW", "K6_VWAP_RECLAIM", "Q4_QUIET_SWING_TRAP",
)


@dataclass(frozen=True)
class V7Config:
    enabled: bool = False
    defaults: Dict[str, bool] = field(default_factory=lambda: {p: True for p in PARTS})
    night_utc_hours: Tuple[int, ...] = (21, 22, 23)
    tp3_keys: Tuple[str, ...] = DEFAULT_TP3_KEYS
    tp3_mult: float = 0.75
    eql_tol: float = 0.001
    eql_swing: int = 5
    eql_max_age_bars: int = 5 * 96
    eql_stop_pct: float = 0.02
    eql_fetch_bars: int = 1000
    btc_tight_bars: int = 4
    steps: Tuple[Tuple[float, float], ...] = ((0.022, 0.007), (0.026, 0.012))

    @staticmethod
    def from_cfg(cfg: Optional[Dict[str, Any]]) -> "V7Config":
        cfg = cfg or {}
        eq = cfg.get("eql") or {}
        dflt = {p: bool((cfg.get("default_on") or {}).get(p, True)) for p in PARTS}
        return V7Config(
            enabled=bool(cfg.get("enabled", False)),
            defaults=dflt,
            night_utc_hours=tuple(int(h) for h in cfg.get("night_utc_hours", (21, 22, 23))),
            tp3_keys=tuple(str(k) for k in cfg.get("tp3_keys", DEFAULT_TP3_KEYS)),
            tp3_mult=float(cfg.get("tp3_mult", 0.75)),
            eql_tol=float(eq.get("tol_pct", 0.1)) / 100.0,
            eql_swing=int(eq.get("swing_bars", 5)),
            eql_max_age_bars=int(round(float(eq.get("max_age_days", 5)) * 96)),
            eql_stop_pct=float(eq.get("stop_pct", 2.0)) / 100.0,
            eql_fetch_bars=int(eq.get("fetch_bars", 1000)),
            btc_tight_bars=int(cfg.get("btc_tight_bars", 4)),
            steps=tuple((float(a) / 100.0, float(b) / 100.0) for a, b in cfg.get("steps_pct", ((2.2, 0.7), (2.6, 1.2)))),
        )


def part_on(cfg: V7Config, journal: Any, part: str) -> bool:
    """Switch state: config must enable variant 7; Telegram kv overrides the configured default."""
    if not cfg.enabled:
        return False
    try:
        v = journal.get_kv(f"v7_{part}", None) if journal is not None else None
    except Exception:
        v = None
    if v is None or str(v) == "":
        return bool(cfg.defaults.get(part, True))
    return str(v) == "1"


def set_part(journal: Any, part: str, on: bool) -> None:
    journal.set_kv(f"v7_{part}", "1" if on else "0")


def keyboard_rows(cfg: V7Config, journal: Any) -> List[List[Dict[str, str]]]:
    if not cfg.enabled:
        return []
    return [
        [{"text": f"{PART_LABELS[p]}: {'ВКЛ' if part_on(cfg, journal, p) else 'ВЫКЛ'}", "callback_data": f"v7_toggle:{p}"}]
        for p in PARTS
    ]


def night_blocks(cfg: V7Config, journal: Any, bar_ts_ms: int) -> bool:
    """bar_ts_ms = open time of the closed 15m signal bar (UTC)."""
    if not part_on(cfg, journal, "night"):
        return False
    hour = int((int(bar_ts_ms) // 3_600_000) % 24)
    return hour in cfg.night_utc_hours


def tp_mult_for(cfg: V7Config, journal: Any, key: str) -> float:
    if str(key) in cfg.tp3_keys and part_on(cfg, journal, "tp3"):
        return float(cfg.tp3_mult)
    return 1.0


def _closed(df: Optional[pd.DataFrame], upto_bar_ts: Optional[int] = None, now_ms: Optional[int] = None) -> Optional[pd.DataFrame]:
    if df is None or len(df) == 0:
        return None
    d = df.sort_values("timestamp")
    ts = d["timestamp"].astype("int64")
    if upto_bar_ts is not None:
        d = d[ts <= int(upto_bar_ts)]
    elif now_ms is not None:
        d = d[ts + M15_MS <= int(now_ms)]
    return d if len(d) else None


def equal_level(
    df15: Optional[pd.DataFrame], side: str, upto_bar_ts: int, *, tol: float, swing: int, max_age_bars: int
) -> Optional[float]:
    """Nearest live equal-lows level below the last close (SHORT) / equal-highs above it (LONG).

    Swing low/high = extreme of +-`swing` bars (confirmed `swing` bars later); a new swing within `tol` of one of
    the last 10 swings creates a level (born at the confirmation bar). A level dies after `max_age_bars`
    or once a later bar trades through it. Same rules as the backtest (btsim._magnets, eq part)."""
    d = _closed(df15, upto_bar_ts=upto_bar_ts)
    if d is None or len(d) < 2 * swing + 2:
        return None
    h = d["high"].astype(float).to_numpy()
    lo = d["low"].astype(float).to_numpy()
    c = d["close"].astype(float).to_numpy()
    n = len(c)
    swl: List[float] = []
    swh: List[float] = []
    eq_l: List[Tuple[float, int]] = []
    eq_h: List[Tuple[float, int]] = []
    for g in range(n):
        j = g - swing
        if j >= swing:
            if lo[j] == np.min(lo[j - swing:j + swing + 1]):
                mt = [x for x in swl[-10:] if abs(x - lo[j]) / lo[j] <= tol]
                if mt:
                    eq_l.append((min(mt + [lo[j]]), g))
                swl.append(float(lo[j]))
            if h[j] == np.max(h[j - swing:j + swing + 1]):
                mt = [x for x in swh[-10:] if abs(x - h[j]) / h[j] <= tol]
                if mt:
                    eq_h.append((max(mt + [h[j]]), g))
                swh.append(float(h[j]))
        eq_l = [(lv, bg) for lv, bg in eq_l if g - bg <= max_age_bars and not (lo[g] <= lv <= h[g] and bg < g)]
        eq_h = [(lv, bg) for lv, bg in eq_h if g - bg <= max_age_bars and not (lo[g] <= lv <= h[g] and bg < g)]
    ci = c[-1]
    if side == "SHORT":
        dn = [lv for lv, _ in eq_l if lv < ci]
        return float(max(dn)) if dn else None
    up = [lv for lv, _ in eq_h if lv > ci]
    return float(min(up)) if up else None


def eql_between(level: Optional[float], side: str, close: float, tp: float) -> bool:
    if level is None:
        return False
    return (tp < level < close) if side == "SHORT" else (close < level < tp)


def btc_break_flags(df_btc15: Optional[pd.DataFrame], now_ms: int, bars: int = 4) -> Optional[Tuple[int, bool, bool]]:
    """(bar_ts, closed above max high of previous `bars` bars, closed below min low of previous `bars` bars)
    for the last CLOSED BTC 15m bar."""
    d = _closed(df_btc15, now_ms=now_ms)
    if d is None or len(d) < bars + 1:
        return None
    h = d["high"].astype(float).to_numpy()
    lo = d["low"].astype(float).to_numpy()
    c = d["close"].astype(float).to_numpy()
    ts = int(d["timestamp"].astype("int64").to_numpy()[-1])
    return ts, bool(c[-1] > np.max(h[-1 - bars:-1])), bool(c[-1] < np.min(lo[-1 - bars:-1]))


def tightened_stop(
    *, side: str, entry: float, cur_sl: float, close: float, best: float, be_lock: float,
    btc_against: bool, steps: Sequence[Tuple[float, float]],
) -> float:
    """Stop after the BTC-reversal pull to the lock and the step locks. Only ever tightens."""
    is_l = side == "LONG"
    sl = float(cur_sl)
    if btc_against:
        if is_l and be_lock > sl and be_lock < close:
            sl = be_lock
        if (not is_l) and be_lock < sl and be_lock > close:
            sl = be_lock
    if steps:
        nb = max(best, close) if is_l else min(best, close)
        fav = (nb / entry - 1.0) if is_l else (1.0 - nb / entry)
        for trg, lck in steps:
            if fav >= trg:
                cd = entry * (1 + lck) if is_l else entry * (1 - lck)
                if (cd > sl) if is_l else (cd < sl):
                    sl = cd
    return sl


def info_line(cfg: V7Config, journal: Any) -> Optional[str]:
    """One line for the startup message and «Настройки»: what variant 7 does and which parts are on."""
    if not cfg.enabled:
        return None
    mk = lambda p: "✅" if part_on(cfg, journal, p) else "⛔"
    hrs = sorted(cfg.night_utc_hours)
    night = f"{hrs[0]:02d}–{(hrs[-1] + 1) % 24 or 24:02d} UTC" if hrs else "—"
    st = ", ".join(f"+{a * 100:g}%→+{b * 100:g}%" for a, b in cfg.steps)
    return (
        f"🧩 Вариант 7: {mk('night')} нет входов {night} | "
        f"{mk('tp3')} тейк ×{cfg.tp3_mult:g} (4%→3%) для N2/T3/S3/T4/K6/Q4 | "
        f"{mk('eql')} на +1% полка EQL → стоп −{cfg.eql_stop_pct * 100:g}%, BTC против → +0.30% | "
        f"{mk('steps')} ступени {st}"
    )


MARK_TEXT: Dict[str, str] = {
    "tp3": "тейк 3% вместо 4%",
    "eql": "полка EQL: стоп −2% вместо +0.30%",
    "btc": "BTC развернулся: стоп на +0.30%",
    "step": "ступень: стоп подтянут",
}


def add_mark(journal: Any, pos_id: int, mark: str) -> None:
    """Remember which variant-7 part touched a position (kv `v7m_<id>`, comma list)."""
    try:
        k = f"v7m_{int(pos_id)}"
        cur = [m for m in str(journal.get_kv(k, "") or "").split(",") if m]
        if mark not in cur:
            cur.append(mark)
            journal.set_kv(k, ",".join(cur))
    except Exception:
        pass


def get_marks(journal: Any, pos_id: int) -> List[str]:
    try:
        return [m for m in str(journal.get_kv(f"v7m_{int(pos_id)}", "") or "").split(",") if m]
    except Exception:
        return []


def marks_text(marks: Sequence[str]) -> str:
    return "; ".join(MARK_TEXT.get(m, m) for m in marks)
