"""Own-rules strategies found by Antigravity (2026-12-18), rebuilt and checked on Bybit 2022-2026.
They work on 15m bars and build 1h / 4h bars inside (aligned to UTC hour / 4-hour boundaries), so the signal
fires only when a 1h or 4h bar closes. Same formulas as the research script coin_own/antig.py.

  ag:fil_bb_srsi  FIL short 1h: high > BB(20,2) upper, StochRSI(14,14,3,3) %K crosses below %D from > 85, red candle;
                  close < EMA200(1h), BTC < its EMA200(1h), BTC not pumping (4h < +1.5%, 24h < +4%).
  ag:xmr_macd_div XMR long 15m: bullish MACD-histogram divergence at a 5-bar pivot low (lower low, higher hist, hist < 0),
                  RSI14 < 40, green candle; close > EMA200(1h), BTC > its EMA200(1h).
  ag:xlm_ssl4h    XLM short 4h: SSL channel(10) flips down and close < EMA50(4h);
                  close < EMA200(1h), BTC < its EMA200(1h), coin ATR(1h) <= 1.5%.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

M15 = 900_000


def _ema(x, n): return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()
def _sma(x, n): return pd.Series(x).rolling(n).mean().to_numpy()
def _lag(a, k=1): return np.r_[np.full(k, np.nan), a[:-k]]


def _rsi(c, n):
    d = np.diff(c, prepend=c[0])
    up = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    dn = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).to_numpy()


def _atr(h, l, c, n=14):
    tr = np.maximum(h - l, np.maximum(abs(h - _lag(c)), abs(l - _lag(c))))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def _grid(B: Dict[str, np.ndarray], btc_c: np.ndarray, ts: np.ndarray):
    """Put the bars on a gap-free 15m grid starting at a 4h boundary (missing bars = NaN)."""
    ts = np.asarray(ts, dtype="int64")
    start = int(ts[0]) - int(ts[0]) % (16 * M15)
    if start < int(ts[0]):
        start += 16 * M15
    n = int((int(ts[-1]) - start) // M15) + 1
    gi = (ts - start) // M15
    m = gi >= 0
    G = {k: np.full(n, np.nan) for k in ("open", "high", "low", "close", "volume")}
    bc = np.full(n, np.nan)
    for k in G:
        G[k][gi[m]] = np.asarray(B[k], float)[m]
    bc[gi[m]] = np.asarray(btc_c, float)[m]
    return G, bc, gi, m, n


def _agg(G, k, n):
    mm = n // k
    f = {"open": lambda a: a[:, 0], "high": lambda a: np.nanmax(a, 1), "low": lambda a: np.nanmin(a, 1),
         "close": lambda a: a[:, -1], "volume": lambda a: np.nansum(a, 1)}
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return {key: np.ascontiguousarray(fn(G[key][:mm * k].reshape(mm, k))) for key, fn in f.items()}


def _to15(x, k, n):
    a = np.full(n, np.nan)
    idx = np.arange(len(x)) * k + k - 1
    ok = idx < n
    a[idx[ok]] = x[ok]
    return pd.Series(a).ffill().to_numpy()


def _sig15(sig, k, n):
    a = np.zeros(n, bool)
    idx = np.nonzero(np.nan_to_num(np.asarray(sig, float)) > 0)[0] * k + k - 1
    a[idx[idx < n]] = True
    return a


def _stochrsi(c):
    r = pd.Series(_rsi(c, 14))
    k = 100 * (r - r.rolling(14).min()) / (r.rolling(14).max() - r.rolling(14).min())
    K = k.rolling(3).mean().to_numpy()
    return K, pd.Series(K).rolling(3).mean().to_numpy()


def _ssl_flip_down(B4):
    c = B4["close"]
    sh, sl_ = _sma(B4["high"], 10), _sma(B4["low"], 10)
    hlv = np.where(c > sh, 1.0, np.where(c < sl_, -1.0, np.nan))
    hlv = pd.Series(hlv).ffill().to_numpy()
    return (hlv == -1) & (_lag(hlv) == 1)


def signal(name: str, B: Dict[str, np.ndarray], btc_c: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Boolean signal for every input bar (closed 15m bars)."""
    G, bc, gi, m, n = _grid(B, btc_c, ts)
    B1, B4 = _agg(G, 4, n), _agg(G, 16, n)
    BT1 = _agg({"open": bc, "high": bc, "low": bc, "close": bc, "volume": np.zeros(n)}, 4, n)
    btc_e200 = _to15(_ema(BT1["close"], 200), 4, n)
    btc_below, btc_above = bc < btc_e200, bc > btc_e200
    r4, r24 = bc / _lag(bc, 16) - 1, bc / _lag(bc, 96) - 1
    btc_no_up = (np.nan_to_num(r4) < 0.015) & (np.nan_to_num(r24) < 0.04)
    c = G["close"]
    e200_1h = _to15(_ema(B1["close"], 200), 4, n)
    if name == "fil_bb_srsi":
        K, D = _stochrsi(B1["close"])
        m20, s20 = _sma(B1["close"], 20), pd.Series(B1["close"]).rolling(20).std().to_numpy()
        s = (B1["high"] > m20 + 2 * s20) & (_lag(K) > 85) & (_lag(K) >= _lag(D)) & (K < D) & (B1["close"] < B1["open"])
        out = _sig15(s, 4, n) & (c < e200_1h) & btc_below & btc_no_up
    elif name == "xmr_macd_div":
        l = G["low"]
        mh = _ema(c, 12) - _ema(c, 26)
        mh = mh - _ema(mh, 9)
        piv = l <= pd.Series(l).rolling(5).min().to_numpy()
        prev_low = pd.Series(np.where(piv, l, np.nan)).shift(5).rolling(50, min_periods=1).min().to_numpy()
        prev_mh = pd.Series(np.where(piv, mh, np.nan)).shift(5).rolling(50, min_periods=1).min().to_numpy()
        out = piv & (l < prev_low) & (mh > prev_mh) & (mh < 0) & (_rsi(c, 14) < 40) & (c > G["open"]) & (c > e200_1h) & btc_above
    elif name == "xlm_ssl4h":
        atr1h = _to15(_atr(B1["high"], B1["low"], B1["close"]) / B1["close"], 4, n)
        s = _ssl_flip_down(B4) & (B4["close"] < _ema(B4["close"], 50))
        out = _sig15(s, 16, n) & (c < e200_1h) & btc_below & (atr1h <= 0.015)
    else:
        raise ValueError(f"unknown ag strategy {name}")
    res = np.zeros(len(ts), bool)
    res[m] = np.nan_to_num(np.asarray(out, float))[gi[m]] > 0
    return res
