"""The rules of /signaly (owner, 2026-12-29: rules with 100 of 100 takes on all years, at least 2-3 trades a day).

A doji or hammer signal with a divergence is sent only if it passes one of the rules of pattern_rules.npz. The rules are
the pure leaves of decision trees FITTED ON ALL of Bybit 2022-2026 (146 coins), so on that history they have no stop.
That is memorized history: the same method fitted on 2022-2024 let through almost every trade of 2025-2026 and gave
the result of no rules at all (77 takes of 100). The owner was told and asked to run it on paper. Paper signals only."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np

from ai_trader_v2 import reversal_scanner as RS

FILE = Path(__file__).with_name("pattern_rules.npz")
NAMES = ("sl", "side", "tf", "ham", "nd", "bm", "ba", "vol", "body", "rngatr", "atr", "rsi", "b15", "b1h", "b4h", "b1d",
         "ema20", "ema50", "bema", "bema200", "d1", "d7", "bd1", "hour", "wd", "turn", "inr")
BTC_FRAMES = (15, 60, 240, 1440)


def features(side: int, tf: int, ham: bool, stop_pct: float, volume: float, turnover: float, slot: int, own: np.ndarray,
             m15: np.ndarray, h1: np.ndarray, btc: Dict[int, np.ndarray], nd: int, bm: int, ba: int,
             ema: Callable[[Any, int], float]) -> Dict[str, float]:
    """The numbers the rules look at. own: candles of the pattern, m15 and h1: of the coin, btc: of BTC by timeframe
    (all closed, up to 200). nd / bm / ba: on how many timeframes the coin diverges, BTC with and against the trade.
    Price and RSI values are read for a long; for a short they are turned around."""
    o, hi, lo, c = (float(x) for x in own[-1, 1:5])
    atr = float(RS._atr(own)[-1])
    turned = lambda k: float(RS._rsi(k[-200:, 4])[-1]) if side > 0 else 100 - float(RS._rsi(k[-200:, 4])[-1])
    far = lambda closes, n: side * (float(closes[-1]) / ema(closes[-n * 4:], n) - 1) * 100
    moved = lambda k, back: side * (float(k[-1, 4]) / float(k[-back - 1 if len(k) > back else 0, 4]) - 1) * 100
    return {"sl": stop_pct, "side": side, "tf": tf, "ham": int(ham), "nd": nd, "bm": bm, "ba": ba, "vol": volume,
            "body": abs(c - o) / (hi - lo), "rngatr": (hi - lo) / atr, "atr": atr / c * 100, "rsi": turned(own),
            "b15": turned(btc[15]), "b1h": turned(btc[60]), "b4h": turned(btc[240]), "b1d": turned(btc[1440]),
            "ema20": far(own[:, 4], 20), "ema50": far(own[:, 4], 50), "bema": far(btc[240][-200:, 4], 20),
            "bema200": far(btc[240][-200:, 4], 200), "d1": moved(m15, 96), "d7": moved(h1, 168), "bd1": moved(btc[15], 96),
            "hour": slot // 3_600_000 % 24, "wd": (slot // 86_400_000 + 3) % 7, "turn": float(np.log10(max(turnover, 1.0))),
            "inr": int(float(own[-2, 3]) <= min(o, c) and max(o, c) <= float(own[-2, 2]))}


class Rules:
    def __init__(self, path: Path = FILE) -> None:
        z = np.load(path)
        self.feature, self.le, self.value, self.start = z["feature"].astype(np.int64), z["le"], z["value"], z["start"].astype(np.int64)

    def __len__(self) -> int:
        return len(self.start)

    def passes(self, f: Dict[str, float]) -> bool:
        x = np.array([f[n] for n in NAMES], dtype=np.float32)[self.feature]
        ok = np.where(self.le, x <= self.value, x > self.value)
        return bool(np.logical_and.reduceat(ok, self.start).any())
