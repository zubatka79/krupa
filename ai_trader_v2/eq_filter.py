"""EQH/EQL entry filter (TradingView LuxAlgo SMC defaults), closed 15m bars only.

Equal lows: two consecutive swing lows (3 bars each side) closer than 0.1 * ATR200. The level lives until a close
below it or 500 bars. A SHORT is blocked when such a level sits within `dist_pct` below the price; a LONG is blocked
when equal highs sit within `dist_pct` above it. Same algorithm as the research backtest (mirrored for highs)."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

PIVOT, THR, LIFE, ATR_LEN = 3, 0.1, 500, 200
MIN_BARS = 1000  # enough for the level life plus ATR warm-up


def _support(low: np.ndarray, close: np.ndarray, atr: np.ndarray) -> float:
    """Highest alive equal-lows level at or under the last close (nan if none)."""
    p, levels, prev = PIVOT, [], None
    for i in range(2 * p, len(low)):
        j = i - p
        if low[j] == low[j - p:j + p + 1].min():
            if prev is not None and abs(low[j] - prev) < THR * atr[i]:
                levels.append((min(low[j], prev), i))
            prev = low[j]
        levels = [(lv, b) for lv, b in levels if not (close[i] < lv or i - b > LIFE)]
    a = [lv for lv, _ in levels if lv <= close[-1]]
    return max(a) if a else float("nan")


def blocking_level(df15: pd.DataFrame, side: str, bar_ts: int, dist_pct: float) -> Tuple[bool, Optional[float]]:
    """(blocked, level) for an entry at the close of the 15m bar that opened at `bar_ts`.
    Raises ValueError when the candles do not reach that bar or are too short."""
    d = df15[df15["timestamp"].astype("int64") <= int(bar_ts)].sort_values("timestamp")
    if len(d) < MIN_BARS or int(d["timestamp"].iloc[-1]) != int(bar_ts):
        raise ValueError(f"not enough candles for EQ filter ({len(d)} bars)")
    h, l, c = (d[k].to_numpy(float) for k in ("high", "low", "close"))
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = pd.Series(tr).ewm(alpha=1.0 / ATR_LEN, adjust=False).mean().to_numpy()
    px = c[-1]
    if side == "SHORT":
        lv = _support(l, c, atr)
        hit = bool(np.isfinite(lv) and (px - lv) / px <= dist_pct / 100.0)
    else:
        lv = -_support(-h, -c, atr)
        hit = bool(np.isfinite(lv) and (lv - px) / px <= dist_pct / 100.0)
    return hit, (float(lv) if hit else None)
