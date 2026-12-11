"""R3: skip entries that go against BTC's short-term momentum.

BTC RSI is Wilder-smoothed over `period` CLOSED 15m BTC candles (default 56 = ~14 h).
  LONG  is skipped when RSI          <= threshold   (BTC is weakening)
  SHORT is skipped when (100 - RSI)  <= threshold   (BTC is rising)
The formula is identical to the backtest (diff with first value prepended, ewm alpha=1/period,
adjust=False, 1e-12 guard), so decisions match the tested results bar for bar.

Fail-open: if BTC candles are missing or too short, nothing is blocked (a warning is logged by the caller),
so a data outage can never silently cut trades.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

M15_MS = 15 * 60 * 1000


@dataclass(frozen=True)
class R3Config:
    enabled: bool = False
    period: int = 56
    threshold: float = 48.98
    bars: int = 1000
    min_bars: int = 600

    @staticmethod
    def from_cfg(cfg: Optional[Dict[str, Any]]) -> "R3Config":
        c = dict(cfg or {})
        return R3Config(
            enabled=bool(c.get("enabled", False)),
            period=int(c.get("period", 56)),
            threshold=float(c.get("threshold", 48.98)),
            bars=int(c.get("bars", 1000)),
            min_bars=int(c.get("min_bars", 600)),
        )


def btc_rsi_series(closes: np.ndarray, period: int = 56) -> np.ndarray:
    """Wilder RSI over the whole close series (same arithmetic as the backtest)."""
    c = np.asarray(closes, dtype=float)
    d = np.diff(c, prepend=c[0])
    up = pd.Series(np.where(d > 0, d, 0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    dn = pd.Series(np.where(d < 0, -d, 0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    return (100.0 - 100.0 / (1.0 + up / (dn + 1e-12))).to_numpy()


def btc_rsi_last_closed(df15: Optional[pd.DataFrame], now_ms: int, cfg: R3Config) -> Optional[float]:
    """RSI at the last CLOSED 15m BTC candle, or None if data is missing/short (fail-open)."""
    if df15 is None or len(df15) == 0:
        return None
    d = df15[df15["timestamp"].astype("int64") + M15_MS <= int(now_ms)]
    d = d.sort_values("timestamp")
    if len(d) < cfg.min_bars:
        return None
    closes = d["close"].astype(float).to_numpy()
    if not np.all(np.isfinite(closes)):
        return None
    return float(btc_rsi_series(closes, cfg.period)[-1])


def r3_blocks(side: str, rsi: Optional[float], cfg: R3Config) -> bool:
    """True if the entry should be skipped. Never blocks when disabled or when RSI is unknown."""
    if not cfg.enabled or rsi is None:
        return False
    s = str(side or "").upper()
    if s == "LONG":
        return rsi <= cfg.threshold
    if s == "SHORT":
        return (100.0 - rsi) <= cfg.threshold
    return False
