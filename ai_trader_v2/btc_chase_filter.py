"""
Chase filter: skip an entry when BTC has already run too far in the trade's direction.

On the last CLOSED 15m BTC candle at decision time, move = close[-1] / close[-1 - bars] - 1 (in %).
  LONG  is blocked when move >  +max_move_pct  (BTC already up more than X% over the last hour)
  SHORT is blocked when move <  -max_move_pct  (BTC already down more than X% over the last hour)
Missing / short data never blocks (fail-open, same as R3).

Backtest 2026 (chosen on the 7-month window, confirmed on the 5-month blind window), bars=4, max_move_pct=0.7:
  7m $15,749 -> $19,099 (stops 47 -> 37), blind $8,876 -> $9,819 (stops 29 -> 26), year $126.6k -> $140.7k, DD -24.8 -> -23.3.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

M15_MS = 15 * 60 * 1000


@dataclass(frozen=True)
class ChaseConfig:
    enabled: bool = False
    bars: int = 4
    max_move_pct: float = 0.7

    @staticmethod
    def from_cfg(cfg: Optional[Dict[str, Any]]) -> "ChaseConfig":
        cfg = cfg or {}
        return ChaseConfig(
            enabled=bool(cfg.get("enabled", False)),
            bars=max(1, int(cfg.get("bars", 4))),
            max_move_pct=float(cfg.get("max_move_pct", 0.7)),
        )


def btc_move_last_closed(df15: Optional[pd.DataFrame], now_ms: int, cfg: ChaseConfig) -> Optional[float]:
    """BTC % move over the last `bars` closed 15m candles (forming candle stripped). None if unavailable."""
    if df15 is None or len(df15) == 0:
        return None
    d = df15[df15["timestamp"].astype("int64") + M15_MS <= int(now_ms)].sort_values("timestamp")
    if len(d) < cfg.bars + 1:
        return None
    closes = d["close"].astype(float).to_numpy()
    a, b = closes[-1 - cfg.bars], closes[-1]
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0:
        return None
    return float((b / a - 1.0) * 100.0)


def chase_blocks(side: str, move_pct: Optional[float], cfg: ChaseConfig) -> bool:
    if not cfg.enabled or move_pct is None:
        return False
    if side == "LONG":
        return move_pct > cfg.max_move_pct
    if side == "SHORT":
        return move_pct < -cfg.max_move_pct
    return False
