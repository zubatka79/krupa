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


def hours_block(bar_ts_ms: int, cfg: Optional[Dict[str, Any]]) -> bool:
    """Main bot only: True when the closed 15m signal bar opens in one of the blocked UTC hours."""
    c = cfg or {}
    if not c.get("enabled", False) or not bar_ts_ms:
        return False
    return int((int(bar_ts_ms) // 3_600_000) % 24) in {int(h) for h in c.get("utc_hours", ())}


def chase_blocks(side: str, move_pct: Optional[float], cfg: ChaseConfig) -> bool:
    if not cfg.enabled or move_pct is None:
        return False
    if side == "LONG":
        return move_pct > cfg.max_move_pct
    if side == "SHORT":
        return move_pct < -cfg.max_move_pct
    return False


# ---------------------------------------------------------------- BTC oversold: no main-bot LONG
@dataclass(frozen=True)
class OversoldConfig:
    """Binance version: no main-bot LONG (Q4 exempt) when BTC 15m fast %K(period) on the last closed bar <= k_max.
    Found by the Binance stop audit (chosen on 7m, confirmed on blind 5m)."""
    enabled: bool = False
    period: int = 14
    k_max: float = 26.05

    @staticmethod
    def from_cfg(cfg: Optional[Dict[str, Any]]) -> "OversoldConfig":
        cfg = cfg or {}
        return OversoldConfig(bool(cfg.get("enabled", False)), max(2, int(cfg.get("period", 14))), float(cfg.get("k_max", 26.05)))


def btc_stochk_last_closed(df15: Optional[pd.DataFrame], now_ms: int, cfg: OversoldConfig) -> Optional[float]:
    """Fast stochastic %K (no smoothing) of BTC on the last CLOSED 15m bar. None if unavailable."""
    if df15 is None or len(df15) == 0:
        return None
    d = df15[df15["timestamp"].astype("int64") + M15_MS <= int(now_ms)].sort_values("timestamp")
    if len(d) < cfg.period:
        return None
    w = d.iloc[-cfg.period:]
    hh, ll, c = float(w["high"].astype(float).max()), float(w["low"].astype(float).min()), float(w["close"].astype(float).iloc[-1])
    if not all(np.isfinite([hh, ll, c])):
        return None
    return float((c - ll) / (hh - ll + 1e-12) * 100.0)


def oversold_blocks(side: str, key: str, k: Optional[float], cfg: OversoldConfig) -> bool:
    if not cfg.enabled or k is None or side != "LONG" or str(key or "").startswith("Q4"):
        return False
    return k <= cfg.k_max
