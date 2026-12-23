"""BTC volume spike entry filter. Reads public Binance USDT-M BTCUSDT 15m candles (read only, no keys).

A spike: volume of the last hour is above `vol_mult` x its average over the previous day. If in that hour takers
mostly bought, SHORT entries are blocked for `hold_bars` 15m bars; if takers mostly sold, LONG entries are blocked.
Same rule as the research backtest. Open positions are not touched."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
import requests

URL = "https://fapi.binance.com/fapi/v1/klines"
M15_MS = 15 * 60 * 1000
SUM_BARS, AVG_BARS = 4, 96


def fetch_btc_taker(limit: int = 200) -> pd.DataFrame:
    r = requests.get(URL, params={"symbol": "BTCUSDT", "interval": "15m", "limit": limit}, timeout=(4, 6))
    r.raise_for_status()
    rows = r.json()
    return pd.DataFrame({"timestamp": [int(x[0]) for x in rows],
                         "volume": [float(x[5]) for x in rows],
                         "taker_buy": [float(x[9]) for x in rows]})


def blocked(df: pd.DataFrame, side: str, bar_ts: int, vol_mult: float = 3.0, buy_share: float = 0.53,
            sell_share: float = 0.47, hold_bars: int = 16) -> Tuple[bool, Optional[float]]:
    """(blocked, taker buy share of the blocking spike) for an entry at the close of the 15m bar opened at `bar_ts`.
    Raises ValueError when the candles do not reach that bar, have holes or are too short."""
    d = df[df["timestamp"].astype("int64") <= int(bar_ts)].sort_values("timestamp")
    need = SUM_BARS + AVG_BARS + hold_bars - 2
    if len(d) < need or int(d["timestamp"].iloc[-1]) != int(bar_ts):
        raise ValueError(f"not enough Binance candles for spike filter ({len(d)} bars)")
    d = d.iloc[-need:]
    if int(d["timestamp"].iloc[-1]) - int(d["timestamp"].iloc[0]) != (need - 1) * M15_MS:
        raise ValueError("holes in Binance candles")
    vol = d["volume"].rolling(SUM_BARS).sum()
    buy = d["taker_buy"].rolling(SUM_BARS).sum()
    share = (buy / vol).fillna(0.5).to_numpy()[-hold_bars:]
    big = (vol > vol_mult * vol.rolling(AVG_BARS).mean()).to_numpy()[-hold_bars:]
    hit = big & (share > buy_share if side == "SHORT" else share < sell_share)
    if not hit.any():
        return False, None
    return True, float(share[np.flatnonzero(hit)[-1]])
