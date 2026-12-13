"""BTC regime per closed 15m bar, computed with the LIVE function evaluate_btc_l2_regime on live-sized windows."""
from __future__ import annotations

import multiprocessing as mp
import pickle
import sys
import time

import numpy as np
import pandas as pd

from btdata import H1, H4, M15, load_15m, resample

from ai_trader_v2.l2_market_data import evaluate_btc_l2_regime  # noqa: E402

START_MS = 1648771200000  # 2025-12-01 00:00 UTC
_G = {}


def _init():
    d15 = load_15m()["BTCUSDT"]
    _G["d15"] = d15
    _G["d1h"] = resample(d15, H1)
    _G["d4h"] = resample(d15, H4)
    _G["t15"] = d15["timestamp"].to_numpy()
    _G["t1h"] = _G["d1h"]["timestamp"].to_numpy()
    _G["t4h"] = _G["d4h"]["timestamp"].to_numpy()


def _one(i: int):
    d15, d1h, d4h = _G["d15"], _G["d1h"], _G["d4h"]
    now_ms = int(_G["t15"][i]) + M15
    n15 = i + 1
    n1h = int(np.searchsorted(_G["t1h"] + H1, now_ms, side="right"))
    n4h = int(np.searchsorted(_G["t4h"] + H4, now_ms, side="right"))
    r = evaluate_btc_l2_regime(
        d4h.iloc[max(0, n4h - 600) : n4h],
        now_ms,
        storm_atr_pct=4.0,
        df_btc_1h_raw=d1h.iloc[max(0, n1h - 120) : n1h],
        df_btc_15m_raw=d15.iloc[max(0, n15 - 100) : n15],
    )
    return (
        int(_G["t15"][i]),
        bool(r.allow_long),
        bool(r.allow_short),
        bool(r.v1_long),
        bool(r.v1_short),
        int(r.d1_dir),
        bool(r.in_storm),
        float(r.atr1d_pct),
        bool(r.btc_1h_up),
        (None if r.btc_15m_up is None else bool(r.btc_15m_up)),
    )


def build(path: str = "/home/claude/w_W0/btc_regime.pkl", limit: int | None = None):
    _init()
    t15 = _G["t15"]
    idx = np.where(t15 >= START_MS - 40 * 86_400_000)[0]  # not needed before start, but harmless; trim to start
    NB = int(__import__('re').search(r'N_BARS = (\d+)', open(__file__.replace('btregime','btsim')).read()).group(1))
    idx = np.where((t15 >= START_MS) & (t15 < START_MS + NB * M15))[0]
    if limit:
        idx = idx[:limit]
    t0 = time.time()
    with mp.Pool(2, initializer=_init) as pool:
        rows = pool.map(_one, idx.tolist(), chunksize=500)
    print(f"regime rows={len(rows)} in {time.time()-t0:.1f}s", flush=True)
    cols = ["ts", "allow_long", "allow_short", "v1_long", "v1_short", "d1_dir", "in_storm", "atr1d", "btc_1h_up", "btc_15m_up"]
    df = pd.DataFrame(rows, columns=cols)
    pickle.dump(df, open(path, "wb"))
    return df


if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    df = build(limit=lim)
    print(df.describe(include="all").T.head(12))
