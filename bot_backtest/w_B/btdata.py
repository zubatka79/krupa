"""Data loading for the H2.3 backtest: 15m candles (npz), 1h/4h resampled from 15m, funding history, macro events."""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO = "/home/claude/krupa_main"
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DL = "/home/claude/full"
M15 = 900_000
H1 = 3_600_000
H4 = 14_400_000
DAY = 86_400_000


def load_15m() -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for f in sorted(glob.glob(f"{DL}/c/data_12m/*_15m.npz")):
        sym = os.path.basename(f).split("_")[0]
        z = np.load(f)
        df = pd.DataFrame(
            {
                "timestamp": z["timestamp"].astype("int64"),
                "open": z["open"].astype(float),
                "high": z["high"].astype(float),
                "low": z["low"].astype(float),
                "close": z["close"].astype(float),
                "volume": z["volume"].astype(float),
                "turnover": z["turnover"].astype(float),
            }
        )
        df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        out[sym] = df
    return out


def resample(df15: pd.DataFrame, tf_ms: int) -> pd.DataFrame:
    """Aggregate 15m bars into tf bars; only COMPLETE buckets are kept (exactly like closed exchange candles)."""
    per = tf_ms // M15
    b = (df15["timestamp"] // tf_ms) * tf_ms
    g = df15.groupby(b, sort=True)
    agg = g.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        turnover=("turnover", "sum"),
        n=("timestamp", "count"),
    )
    agg = agg[agg["n"] == per].drop(columns="n")
    agg.index.name = "timestamp"
    return agg.reset_index()


def load_funding() -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """symbol -> (ts_ms sorted, rate, interval_hours inferred from median spacing)."""
    rows: Dict[str, List[Tuple[int, float]]] = {}
    with open(f"{DL}/e/funding_history.csv") as fh:
        for r in csv.DictReader(fh):
            rows.setdefault(r["symbol"], []).append((int(r["timestamp_ms"]), float(r["funding_rate"])))
    out = {}
    for s, lst in rows.items():
        lst.sort()
        ts = np.array([x[0] for x in lst], dtype=np.int64)
        fr = np.array([x[1] for x in lst], dtype=float)
        gap_h = float(np.median(np.diff(ts))) / 3_600_000.0 if len(ts) > 2 else 8.0
        out[s] = (ts, fr, gap_h)
    return out


def load_macro() -> List[int]:
    d = json.load(open(f"{DL}/e/macro_events_history_2025_2026.json"))
    from datetime import datetime, timezone

    ev = []
    for e in d["events"]:
        dt = datetime.fromisoformat(e["utc"].replace("Z", "+00:00")).astimezone(timezone.utc)
        ev.append(int(dt.timestamp() * 1000))
    return sorted(ev)


if __name__ == "__main__":
    d = load_15m()
    print(len(d), "symbols")
    import datetime as dt

    f = lambda x: dt.datetime.fromtimestamp(x / 1000, dt.UTC).strftime("%Y-%m-%d %H:%M")
    for s, df in d.items():
        t = df["timestamp"].to_numpy()
        gaps = int((np.diff(t) != M15).sum())
        print(f"{s:14s} n={len(df):6d} {f(t[0])} -> {f(t[-1])} gaps={gaps}")
    fund = load_funding()
    print("funding syms", len(fund), {s: v[2] for s, v in fund.items() if v[2] != 8.0})
    ts0 = min(v[0][0] for v in fund.values()); ts1 = max(v[0][-1] for v in fund.values())
    print("funding range", f(ts0), f(ts1))
    print("macro", len(load_macro()))
