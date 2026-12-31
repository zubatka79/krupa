"""Paper bot "keys" (information only), asked by the owner on 2026-12-27.

Every coin has its own set of keys. A key is a situation on a closed 15m candle: which signals fired in the last 4 candles
(divergences, RSI, stochastic, MACD, EMA, Bollinger, breakouts, candles, volume, CCI, MFI) together with the state of the
market (trend of the coin on 1h / 4h / day, Bitcoin, quiet or wild, RSI / stochastic / MACD zones, support and resistance,
Bitcoin divergence). The signal is sent when the situation of the last candle is one of the keys of the coin.

The keys (key_packs.npz) were picked on the whole history 2022 - 26.12.2026, looking at the outcomes. Only the strong ones
are kept (owner, 2026-12-27): at least 8 cases on 5 different days or more, and all of them reached the take of 1.5%
before the stop of 1.5%. 1142 keys on 128 coins. So the history says nothing about the
future; this paper run is the check. A second bot (/klyuchi3, key_packs_all.npz) runs every key with 3 cases or more.

The four bots have no Bitcoin corridor and no open-loss limit (owner, 2026-12-29 14:56): both sides at any time, except
no shorts within 2 hours of RSI(9) of the closed 15m candle under 20 and no longs within 2 hours of it over 80. A key whose
trade ends in a stop is thrown out of that bot for good and written down (the button "Выкинутые ключи").

Two more bots on 5m candles (owner, 2026-12-28): /klyuchi5 (key_packs_5m.npz, keys from 8 cases on 5 days) and /klyuchi53
(key_packs_5m_all.npz, from 3 cases), take 1% and stop 1% (/klyuchi53: one trade 10 $, leverage 20). Their key has 6 more
bits: funding, share of long accounts, open interest over 4 hours. Picked on the whole history from 2022, looking at the
outcomes. No access to the executor: nothing is ever opened on the exchange.
"""
from __future__ import annotations

import html
import json
import logging
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ai_trader_v2 import paper_book as PB
from ai_trader_v2 import reversal_scanner as RS

logger = logging.getLogger(__name__)

M5_MS, M15_MS, H1_MS, DAY_MS = 300_000, 900_000, 3_600_000, 86_400_000
BASE_BITS = (1 << 56) - 1  # the 5m keys carry 6 more bits above these
BTC = "BTCUSDT"
M30_MS = 1_800_000
NEED = 3000            # 15m candles a coin must have, as in the picking
WINDOW = 3100          # 15m candles kept in memory
HIGH_LIMIT = 300       # 1h / 4h / day candles for the trend
PACKS_FILE = Path(__file__).with_name("key_packs.npz")
NAME = "ключи"
PACKS_ALL_FILE = Path(__file__).with_name("key_packs_all.npz")


# taken out by the owner on 28.12.2026: jumpy coins, NEAR, the thin H and HOME
REMOVED = frozenset(c + "USDT" for c in ("EVAA BTW AKE INIT JCT BLESS FIGHT SKYAI1 IDOL POWER O EDEN RIVER UAI ICNT PIEVERSE MMT "
                                        "ESPORTS Q STRK CAP CASHCAT JELLYJELLY AT NEAR H HOME "
                                        "ARC B3").split())  # ARC: owner, 2026-12-29 22:01; B3: 30.12 01:59


@dataclass(frozen=True)
class Variant:
    """One paper bot: its keys, its names in the journal and its words. Each has its own Telegram group."""
    packs_file: Path
    on: str
    slot: str
    open: str
    done: str
    report: str
    error: str
    about: str
    mark: str
    tf: int = 15
    stale_ms: int = 8 * 60_000  # the bot was down: an older candle is not a fresh signal
    open_limit: float = 0.0     # no new trades while the open ones are down this much in total, % (0 = no limit)
    freeze_ms: int = 0          # a coin that hit its stop is not taken again for this long
    stake: float = 10.0         # $ of one paper trade, before leverage
    rsi_tf: int = 15            # the Bitcoin candle of the corridor, minutes
    rsi_long: float = 0.0       # longs only above it (0 = no corridor, owner, 2026-12-29 14:56)
    rsi_short: float = 100.0    # shorts only below it (100 = no corridor)
    leverage: int = 20          # owner, 2026-12-29: $10 with leverage 20 on all four bots
    confirm: int = 1            # closed candles in a row the RSI has to stay beyond the level before a side is taken
    since: int = 0             # closed trades opened before this are left out of the statistics (the records stay)
    guard: bool = True         # no shorts after a bottom and no longs after a top of Bitcoin (guard_blocks)
    records: str = ""          # a new suffix starts the thrown-out keys and the stops by coin anew
    all_done: Tuple[str, ...] = ()   # every journal list of closed trades since the launch, for the list of stops
    ban_stopped: bool = False        # a key whose trade ended in a stop is never used again, on any coin
    hide_stops: bool = False         # and that stop is taken out of the lists and totals (told apart under them)
    book_filter: bool = False        # a signal is taken only when the order book leans its way (book_lean)
    wall_times: float = 0.0          # its own size of the wall ahead that blocks (0 = WALL_TIMES)


STRONG = Variant(PACKS_FILE, "key_bot_on", "key_bot_slot", "key_bot_open_strong_v2", "key_bot_done_strong_v2",
                 "key_bot_report", "key_bot_error", "Только сильные ключи (от 8 случаев)", "🔑",
                 stake=10.0, ban_stopped=True)
# every key with 3 cases or more (owner, 2026-12-27: "I want to watch that one too"). It takes over the paper trades of the
# first hours of /klyuchi, which were opened on these keys.
# Both paper books were started anew on 2026-12-28 (owner: "clear all the statistics"): the _v2 names; the old records stay in the journal.
ALL = Variant(PACKS_ALL_FILE, "key3_on", "key3_slot", "key_bot_open_v2", "key_bot_done_v2",
              "key3_report", "key3_error", "Все ключи (от 3 случаев)", "🗝",
              stake=10.0,
              since=1_798_506_481_000,  # owner, 2026-12-29 02:08 Warsaw: statistics cleared, counted anew
              ban_stopped=True, hide_stops=True)  # owner, 2026-12-29 06:14: a stop throws the key out and leaves the statistics
# owner, 2026-12-29 15:11: a fifth bot, everything as on /klyuchi3 ("15 weak") with take 0.5% (the take and stop are in the config);
# its own group /klyuchi05, its own trades and thrown-out keys
ALL_HALF = replace(ALL, on="key7_on", slot="key7_slot", open="key7_open", done="key7_done", report="key7_report", error="key7_error",
                   about="Все ключи (от 3 случаев), короткий тейк", mark="🎯", since=0)
RSI_LONG, RSI_SHORT = 55.0, 45.0  # the usual corridor of Bitcoin's RSI; a Variant may have its own
GUARD_PERIOD, GUARD_BARS, GUARD_LOW, GUARD_HIGH = 9, 8, 20.0, 80.0  # RSI(9) of the closed 15m candles, the last 2 hours
# owner, 2026-12-29 14:56: no open-loss limit on any paper bot (before: -1.5% of all open trades added up)
OPEN_LIMIT_5M = 0.0
# the paper deposit (owner, 2026-12-28): 400 $, profit stays in the deposit; one trade is Variant.stake $ with
# Variant.leverage, the same for all four bots since 2026-12-29 (the closed trades are counted with the current money)
DEPOSIT = 400.0
# Trades the owner took out of a bot's statistics: (kv of the closed trades, coin, side, time it closed).
# The record itself stays in the journal. TAO long, stopped 28.12 20:15, opened before the BTC corridor (owner, 2026-12-29).
DROPPED = frozenset({("key_bot_done_strong_v2", "TAOUSDT", 1, 1798485300000),
                     # three night stops of /klyuchi53 (owner, 2026-12-29 05:08 Warsaw)
                     ("key53_done_v4", "ETHFIUSDT", 1, 1_798_495_200_000),
                     ("key53_done_v4", "JUPUSDT", 1, 1_798_506_300_000),
                     ("key53_done_v4", "XMRUSDT", 1, 1_798_511_100_000)})
# his Bybit costs, % of the position: market entry 0.1 and execution 0.05 worse, then a limit take 0.036 or a market exit 0.1
COST_TAKE, COST_OTHER = 0.186, 0.25
FREEZE_5M = 0  # owner, 2026-12-29 15:00: no rest for a coin after a stop on any paper bot (before: 2 hours)
FIVE = Variant(PACKS_FILE.with_name("key_packs_5m.npz"), "key5_on", "key5_slot", "key5_open", "key5_done",
               "key5_report", "key5_error", "Пять минут, сильные ключи (от 8 случаев)", "⚡", 5, 4 * 60_000, OPEN_LIMIT_5M, FREEZE_5M, confirm=2, ban_stopped=True)
FIVE_ALL = Variant(PACKS_FILE.with_name("key_packs_5m_all.npz"), "key53_on", "key53_slot", "key53_open_v4", "key53_done_v4",  # started anew (owner, 2026-12-28 18:39); the old records stay in the journal
                   "key53_report", "key53_error", "Пять минут, все ключи (от 3 случаев)", "💥", 5, 4 * 60_000, OPEN_LIMIT_5M, FREEZE_5M,
                   confirm=2, all_done=("key53_done", "key53_done_v2", "key53_done_v3", "key53_done_v4"), ban_stopped=True)
# owner, 2026-12-29 15:26: a sixth bot, everything as on /klyuchi53 ("5 weak"), stop 1% too, with take 0.5%; own group /klyuchi505
FIVE_HALF = replace(FIVE_ALL, on="key8_on", slot="key8_slot", open="key8_open", done="key8_done", report="key8_report",
                    error="key8_error", about="Пять минут, все ключи (от 3 случаев), короткий тейк", mark="🏹", all_done=("key8_done",))
# The statistics of the order book bots were started anew on 2026-12-29 17:51 (owner: "delete all the records"): the _v3 names,
# the thrown-out keys and the stops by coin too; the old records stay in the journal and are shown nowhere.
# owner, 2026-12-29 17:05: the order book on the "15 weak" keys too, take 0.5% stop 1%, own group /stakan15
STAKAN15 = replace(ALL_HALF, on="key11_on", slot="key11_slot", open="key11_open_v3", records="_v3", done="key11_done_v3", report="key11_report", error="key11_error",
                   about="15 минут, все ключи, вход решает стакан", mark="📗", all_done=("key11_done_v3",), book_filter=True,
                   hide_stops=False)  # owner, 2026-12-29 19:38: the stops count in the statistics, as on the 5m order book bot
# owner, 2026-12-29 19:46: the rule of the order book for the six key bots too (the order book bots are made from them above)
# and they start from nothing (owner, the same hour): the _r2 names; the old records stay in the journal and are shown nowhere
STRONG, ALL, ALL_HALF, FIVE, FIVE_ALL, FIVE_HALF = (
    replace(v, book_filter=True, open=v.on + "_open_r2", done=v.on + "_done_r2", records="_r2", all_done=(v.on + "_done_r2",), since=0)
    for v in (STRONG, ALL, ALL_HALF, FIVE, FIVE_ALL, FIVE_HALF))
# owner, 2026-12-29 19:49: all the bots start from nothing once more, every count, the thrown-out keys too: the _r3 names
(STRONG, ALL, ALL_HALF, FIVE, FIVE_ALL, FIVE_HALF, STAKAN15) = (
    replace(v, open=v.on + "_open_r3", done=v.on + "_done_r3", records="_r3", all_done=(v.on + "_done_r3",), since=0)
    for v in (STRONG, ALL, ALL_HALF, FIVE, FIVE_ALL, FIVE_HALF, STAKAN15))
# owner, 2026-12-29 19:55: the stops count in the statistics of every bot, /klyuchi3 and /klyuchi05 too
ALL, ALL_HALF = replace(ALL, hide_stops=False), replace(ALL_HALF, hide_stops=False)
# owner, 2026-12-29 23:19: after a stop the coin is banned for 4 hours on all the bots and on Микс, each bot by its own stops
STOP_BAN_MS = 4 * 3_600_000
(STRONG, ALL, ALL_HALF, FIVE, FIVE_ALL, FIVE_HALF, STAKAN15) = (
    replace(v, freeze_ms=STOP_BAN_MS)
    for v in (STRONG, ALL, ALL_HALF, FIVE, FIVE_ALL, FIVE_HALF, STAKAN15))


@dataclass(frozen=True)
class KeyConfig:
    enabled: bool = False
    take_pct: float = 1.5
    stop_pct: float = 1.5
    delay_sec: int = 60     # the trading bot and the other scanners go first
    requests_per_sec: float = 25.0
    workers: int = 3

    @staticmethod
    def from_cfg(cfg: Optional[Dict[str, Any]]) -> "KeyConfig":
        c, d = cfg or {}, KeyConfig()
        return KeyConfig(**{k: type(getattr(d, k))(c.get(k, getattr(d, k))) for k in d.__dataclass_fields__})


def load_packs(path: Path = PACKS_FILE) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    with np.load(path) as z:
        coins = sorted({n.split("|")[0] for n in z.files} - REMOVED)
        return {s: (z[s + "|L"], z[s + "|S"]) for s in coins}


# ---------------------------------------------------------------- numbers (pure), the same as in the picking
def _ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(np.nan_to_num(x)).ewm(alpha=2 / (n + 1), adjust=False).mean().to_numpy()


def _sma(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).rolling(n).mean().to_numpy()


def _roll(x: np.ndarray, n: int, how: str) -> np.ndarray:
    return getattr(pd.Series(x).rolling(n), how)().to_numpy()


def _prev(x: np.ndarray, n: int = 1) -> np.ndarray:
    return np.r_[x[:n], x[:-n]]


def _rsi(c: np.ndarray, n: int = 14) -> np.ndarray:
    d = np.diff(c)
    up = pd.Series(np.r_[0.0, np.maximum(d, 0)]).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    down = pd.Series(np.r_[0.0, np.maximum(-d, 0)]).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    r = 100 - 100 / (1 + up / (down + 1e-12))
    r[0] = 50
    return r


def _atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    before = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - before), np.abs(l - before)))
    tr[0] = h[0] - l[0]
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def _indicators(h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray) -> List[np.ndarray]:
    m = _ema(c, 12) - _ema(c, 26)
    hist = m - _ema(m, 9)
    top, bot = _roll(h, 14, "max"), _roll(l, 14, "min")
    stoch = _sma(100 * (c - bot) / (top - bot + 1e-12), 3)
    w = np.full((len(c), 10), np.nan)
    w[9:] = np.lib.stride_tricks.sliding_window_view(c, 10)
    mean = w.mean(1)
    cci = (c - mean) / (0.015 * np.abs(w - mean[:, None]).mean(1) + 1e-12)
    mom = c - np.r_[np.full(10, np.nan), c[:-10]]
    obv = np.cumsum(np.r_[0, np.sign(np.diff(c)) * v[1:]])

    def vw(n: int) -> np.ndarray:
        return _sma(c * v, n) / (_sma(v, n) + 1e-12)

    mfm = ((c - l) - (h - c)) / (h - l + 1e-12)
    cmf = _sma(mfm * v, 21) / (_sma(v, 21) + 1e-12)
    tp = (h + l + c) / 3
    d = np.r_[0, np.diff(tp)]
    mfi = 100 - 100 / (1 + _sma(np.where(d > 0, tp * v, 0), 14) / (_sma(np.where(d < 0, tp * v, 0), 14) + 1e-12))
    return [m, hist, _rsi(c), stoch, cci, mom, obv, vw(12) - vw(26), cmf, mfi]


def _divergences(ind: List[np.ndarray], c: np.ndarray, side: int) -> List[int]:
    """How many indicators diverge on each of the last 4 candles (regular, pivots of 5, at most 10 pivots and 100 candles)."""
    n = len(c)
    first = max(12, n - 4 - 110)
    x = (c * -side).tolist()
    cl = c[:].tolist()
    lines = [s.tolist() for s in ind]
    pivots: List[int] = []
    out: List[int] = []
    for i in range(first, n):
        p = i - 5
        if p >= 5:
            left, right = x[p - 5:p], x[p + 1:p + 6]
            if all(v < x[p] for v in left) and all(v <= x[p] for v in right):
                pivots.append(p)
        if i < n - 4:
            continue
        cnt = 0
        for s in lines:
            if not (side * (s[i] - s[i - 1]) > 0 or side * (cl[i] - cl[i - 1]) > 0):
                continue
            for p in pivots[-1:-11:-1]:
                ln = i - p
                if ln > 100:
                    break
                if ln <= 5:
                    continue
                if side * (s[i - 1] - s[p]) > 0 and side * (cl[i - 1] - cl[p]) < 0:
                    s1 = (s[i - 1] - s[p]) / (ln - 1)
                    v1 = s[i - 1] - s1
                    s2 = (cl[i - 1] - cl[p]) / (ln - 1)
                    v2 = cl[i - 1] - s2
                    good = True
                    for y in range(2, ln):
                        if side * (s[i - y] - v1) < 0 or side * (cl[i - y] - v2) < 0:
                            good = False
                            break
                        v1 -= s1
                        v2 -= s2
                    if good:
                        cnt += 1
                        break
        out.append(cnt)
    return out


def _trend(k: np.ndarray, step_ms: int, at_ms: float) -> int:
    """Side of the last higher candle closed by at_ms against its EMA(50); 0 with less than 50 candles before it."""
    i = int(np.searchsorted(k[:, 0] + step_ms, at_ms, "right")) - 1
    if i < 50:
        return 0
    c = k[:i + 1, 4]
    return int(np.sign(c[-1] - _ema(c, 50)[-1]))


def btc_state(btc15: np.ndarray, btc4: np.ndarray, at_ms: float, step: int = M15_MS) -> Dict[str, Any]:
    """Everything about Bitcoin for the candle (of step) that closed at at_ms."""
    b = btc15[btc15[:, 0] + step <= at_ms]
    c = b[:, 4]
    ind = _indicators(b[:, 2], b[:, 3], c, b[:, 5])
    return {"h4": _trend(btc4, 4 * H1_MS, at_ms), "hour": int(np.sign(c[-1] - c[-1 - H1_MS // step])),
            "div": [any(_divergences(ind, c, side)) for side in (1, -1)], "rsi": float(ind[2][-1]), "t": float(b[-1, 0])}


def situation(k: np.ndarray, h1: np.ndarray, h4: np.ndarray, d1: np.ndarray, btc: Dict[str, Any], step: int = M15_MS) -> Tuple[Tuple[int, int], Tuple[bool, bool]]:
    """(key of the long side, key of the short side) and whether any signal fired, for the last candle of k (t,o,h,l,c,v)."""
    o, h, l, c, v = (k[:, i] for i in range(1, 6))
    n = len(c)
    at_ms = float(k[-1, 0]) + step
    ind = _indicators(h, l, c, v)
    macd, hist, rsi, st, cci, _mom, _obv, _vwm, _cmf, mfi = ind
    sig = macd - hist
    d = _sma(st, 3)
    e9, e21, e50, e200 = (_ema(c, m) for m in (9, 21, 50, 200))
    atr = _atr(h, l, c)
    m20, sd20 = _sma(c, 20), pd.Series(c).rolling(20).std(ddof=0).to_numpy()
    vavg = _sma(v, 96)
    rng, body = h - l + 1e-12, np.abs(c - o)
    div = [_divergences(ind, c, side) for side in (1, -1)]

    def xup(a: Any, b: Any) -> np.ndarray:
        a = np.asarray(a) * np.ones(n)
        b = np.asarray(b) * np.ones(n)
        return (a > b) & (_prev(a) <= _prev(b))

    sigs: List[Tuple[Any, Any]] = []
    for z in (20, 30):
        sigs.append((xup(rsi, z), xup(100 - rsi, z)))
    for z in (20, 30):
        sigs.append((xup(st, d) & (_prev(st) < z), xup(d, st) & (_prev(st) > 100 - z)))
    sigs.append((xup(macd, sig), xup(sig, macd)))
    sigs.append(((hist > _prev(hist)) & (_prev(hist) <= _prev(hist, 2)) & (hist < 0),
                 (hist < _prev(hist)) & (_prev(hist) >= _prev(hist, 2)) & (hist > 0)))
    for a, b in ((e9, e21), (e21, e50), (e50, e200)):
        sigs.append((xup(a, b), xup(b, a)))
    sigs.append((xup(c, m20 - 2 * sd20), xup(m20 + 2 * sd20, c)))
    for e in (e50, e200):
        sigs.append(((l <= e) & (c > e) & (_prev(c) > _prev(e)), (h >= e) & (c < e) & (_prev(c) < _prev(e))))
    for span in (20, 96, 288):
        hi, lo = _prev(_roll(h, span, "max")), _prev(_roll(l, span, "min"))
        sigs.append((xup(c, hi), xup(lo, c)))
        sigs.append(((l < lo) & (c > lo), (h > hi) & (c < hi)))
    low_wick, up_wick = np.minimum(o, c) - l, h - np.maximum(o, c)
    sigs.append(((low_wick > 2 * body) & (up_wick < 0.25 * rng) & (rng > atr), (up_wick > 2 * body) & (low_wick < 0.25 * rng) & (rng > atr)))
    sigs.append(((c > o) & (_prev(c) < _prev(o)) & (c > _prev(o)) & (o <= _prev(c)) & (body > 0.5 * atr),
                 (c < o) & (_prev(c) > _prev(o)) & (c < _prev(o)) & (o >= _prev(c)) & (body > 0.5 * atr)))
    fired: List[List[bool]] = [[bool(np.any(m[side][-4:])) for m in sigs] for side in (0, 1)]
    for side in (0, 1):
        fired[side] += [any(x >= need for x in div[side]) for need in (1, 3, 5)]
    tail: List[Tuple[Any, Any]] = []
    for m in (2, 3):
        move = c - _prev(c, 4)
        tail.append((move < -m * atr, move > m * atr))
    loud = v > 3 * vavg
    tail.append((loud & (c > o), loud & (c < o)))
    tail.append((loud & (c < o), loud & (c > o)))
    tail.append((xup(cci, -100), xup(-cci, -100)))
    tail.append((xup(mfi, 20), xup(100 - mfi, 20)))
    for side in (0, 1):
        fired[side] += [bool(np.any(m[side][-4:])) for m in tail]

    trends = [_trend(h1, H1_MS, at_ms), _trend(h4, 4 * H1_MS, at_ms), _trend(d1, DAY_MS, at_ms), btc["h4"], btc["hour"]]
    ap = atr / c
    usual = float(_sma(np.nan_to_num(ap), 2880)[-1])
    ctx: List[List[bool]] = []
    for side in (1, -1):
        bits: List[bool] = []
        for x in trends:
            bits += [x == side, x == -side]
        bits += [bool(ap[-1] < usual), bool(ap[-1] > usual)]
        ctx.append(bits)
    zones = [bool(rsi[-1] < 30), bool(rsi[-1] > 70), bool(st[-1] < 20), bool(st[-1] > 80), bool(macd[-1] > 0)]
    a = float(atr[-1])
    for span in (288, 1344):
        hi, lo = float(h[-span - 1:-1].max()), float(l[-span - 1:-1].min())
        zones += [bool(c[-1] <= hi and hi - c[-1] <= a), bool(c[-1] >= lo and c[-1] - lo <= a),
                  bool(h[-1] >= hi - 0.3 * a and c[-1] < hi - 0.7 * a), bool(l[-1] <= lo + 0.3 * a and c[-1] > lo + 0.7 * a)]
    zones += [bool(x) for x in btc["div"]]
    codes = tuple(sum(1 << i for i, bit in enumerate(fired[s] + ctx[s] + zones) if bit) for s in (0, 1))
    return codes, (any(fired[0]), any(fired[1]))


# the signals of a key, in the order of its first bits (situation)
SIGNAL_NAMES = ("RSI 20", "RSI 30", "стохастик 20", "стохастик 30", "пересечение MACD", "разворот гистограммы MACD",
                "EMA 9/21", "EMA 21/50", "EMA 50/200", "Боллинджер", "отскок от EMA 50", "отскок от EMA 200",
                "пробой 20 свечей", "ложный пробой 20 свечей", "пробой 96 свечей", "ложный пробой 96 свечей",
                "пробой 288 свечей", "ложный пробой 288 свечей", "молот", "поглощение", "дивергенция",
                "дивергенция по 3 индикаторам", "дивергенция по 5 индикаторам", "резкий ход 2 ATR", "резкий ход 3 ATR",
                "объём по ходу", "объём против хода", "CCI 100", "MFI 20")


def key_words(key: int) -> str:
    """What a key is made of, in words: its signals. The rest of the key is the state of the market."""
    return ", ".join(name for i, name in enumerate(SIGNAL_NAMES) if key >> i & 1) or "без сигналов"


def btc_allows(rsi: float, long: float = RSI_LONG, short: float = RSI_SHORT) -> Tuple[bool, bool]:
    """(longs allowed, shorts allowed) by Bitcoin's RSI."""
    return rsi > long, rsi < short


def guard_blocks(close15: np.ndarray) -> Tuple[bool, bool]:
    """(no longs, no shorts): Bitcoin's short RSI has been at a top / at a bottom within the last closed 15m candles."""
    r = _rsi(close15, GUARD_PERIOD)[-GUARD_BARS:]
    return bool(r.max() > GUARD_HIGH), bool(r.min() < GUARD_LOW)


def bull_divergence(low: np.ndarray, rsi: np.ndarray) -> bool:
    """A bottom of Bitcoin just confirmed (two candles after it) that is lower than the one before, while the RSI is higher."""
    def bottom(i: int) -> bool:
        return low[i] == low[i - 5:i + 3].min()
    i = len(low) - 3
    if i < 70 or not bottom(i) or rsi[i] >= RSI_SHORT:
        return False
    for j in range(i - 5, i - 61, -1):  # the bottom before this one
        if bottom(j):
            return bool(low[i] < low[j] and rsi[i] > rsi[j])
    return False


def bear_divergence(high: np.ndarray, rsi: np.ndarray) -> bool:
    """The mirror of bull_divergence: a top higher than the one before while the RSI is lower."""
    return bull_divergence(-high, 100 - rsi)


def divergences(k: np.ndarray, name: str) -> List[str]:
    """What to say about the last closed candle of Bitcoin, with the direction (owner, 2026-12-28)."""
    rsi, out = _rsi(k[:, 4]), []
    if bull_divergence(k[:, 3], rsi):
        out.append(f"🟢 <b>Дивергенция в ЛОНГ (вверх)</b>, {name}: цена ниже прошлого дна, а RSI выше")
    if bear_divergence(k[:, 2], rsi):
        out.append(f"🔴 <b>Дивергенция в ШОРТ (вниз)</b>, {name}: цена выше прошлой вершины, а RSI ниже")
    return out


def first_candle(rsi: float, prev: Any, variant: Variant) -> bool:
    """The RSI has just gone beyond a level and the bot waits for one more candle."""
    if variant.confirm < 2 or prev is None:
        return False
    now, before = btc_allows(rsi, variant.rsi_long, variant.rsi_short), btc_allows(prev, variant.rsi_long, variant.rsi_short)
    return any(now) and now != before


def btc_words(rsi: float, variant: Variant = STRONG, blocked: Any = (False, False)) -> str:
    longs, shorts = btc_allows(rsi, variant.rsi_long, variant.rsi_short)
    head = f"RSI биткоина за {variant.rsi_tf} минут {rsi:.0f}: "
    top, bottom = longs and blocked[0], shorts and blocked[1]
    on_long, on_short = longs and not blocked[0], shorts and not blocked[1]
    now = "лонги и шорты" if on_long and on_short else "только лонги" if on_long else "только шорты" if on_short else "новых сделок нет"
    why = ["лонги остановлены, биткоин был на потолке (RSI 9 выше 80)"] if top else []
    why += ["шорты остановлены, биткоин был на дне (RSI 9 ниже 20)"] if bottom else []
    return head + "; ".join(why + ([now] if on_long or on_short or not why else []))


def extra_bits(funding: float, long_share: float, oi_change: float) -> int:
    """The 6 bits of the 5m keys above the base ones."""
    bits = (funding > 0.0001, funding < 0, long_share > 0.68, long_share < 0.5, oi_change > 0.02, oi_change < -0.02)
    return sum(1 << (56 + i) for i, b in enumerate(bits) if b)


def load_extras(api: Any, symbol: str, at_ms: int) -> int:
    """Funding, long accounts and open interest as known at at_ms, the same series as in the picking."""
    def rows(path: str, stamp: str, **params: Any) -> List[Dict[str, Any]]:
        got = api.get(path, category="linear", symbol=symbol, endTime=at_ms, **params).get("list") or []
        return sorted((x for x in got if int(x[stamp]) <= at_ms), key=lambda x: int(x[stamp]))

    f = rows("/v5/market/funding/history", "fundingRateTimestamp", limit=1)
    r = rows("/v5/market/account-ratio", "timestamp", period="15min", limit=1)
    oi = rows("/v5/market/open-interest", "timestamp", intervalTime="1h", limit=5)
    change = float(oi[-1]["openInterest"]) / (float(oi[-5]["openInterest"]) + 1e-12) - 1 if len(oi) >= 5 else 0.0
    return extra_bits(float(f[-1]["fundingRate"]) if f else 0.0, float(r[-1]["buyRatio"]) if r else 0.5, change)


BOOK_BAND = 0.005  # the part of the book looked at: this far from the middle price on each side


WALL_TIMES = 3.0  # a wall: one order this many times the usual (average) one of the book; 3 since 30.12 12:54 (it was 2)


SHELF_TIMES = 5.0  # the wall behind the trade, that it pushes off from; owner, 30.12 14:38: "5-3" on the key bots too (was 3)


def book_lean(api: Any, symbol: str, ahead: float = 0.0, side: int = 0, back: float = 0.0) -> Tuple[float, float, Tuple[float, float], Tuple[float, float]]:
    """(lean, middle price, walls, reach), right now. Lean from -1 to 1: the money waiting to buy against the money waiting to sell within
    BOOK_BAND. Walls: the biggest order in the way of a long (above the price) and of a short (below), within BOOK_BAND, counted in
    usual orders. Reach: how far in %, above and below, the first wall beyond BOOK_BAND stands; infinity with no wall seen."""
    got = api.get("/v5/market/orderbook", category="linear", symbol=symbol, limit=1000 if ahead else 200)
    all_bids, all_asks = [(float(p), float(q)) for p, q in got["b"]], [(float(p), float(q)) for p, q in got["a"]]
    bids, asks = all_bids[:200], all_asks[:200]  # the lean, the usual order and the shelf behind: as ever on these
    mid = (max(p for p, _q in bids) + min(p for p, _q in asks)) / 2
    near_bids = [p * q for p, q in bids if p >= mid * (1 - BOOK_BAND)]
    near_asks = [p * q for p, q in asks if p <= mid * (1 + BOOK_BAND)]
    buy, sell = sum(near_bids), sum(near_asks)
    usual = sum(p * q for p, q in bids + asks) / len(bids + asks)
    walls = (max(near_asks, default=0.0) / (usual + 1e-12), max(near_bids, default=0.0) / (usual + 1e-12))
    if ahead:  # the wall in the way is looked for up to `ahead` (a share of the price), as far as the book goes
        way = max(ahead, BOOK_BAND)
        s = side or (1 if buy > sell else -1)
        rows = all_asks if s > 0 else all_bids
        far_wall = max((p * q for p, q in rows if s * (p / mid - 1) <= way + 1e-12), default=0.0) / (usual + 1e-12)
        walls = (far_wall, walls[1]) if s > 0 else (walls[0], far_wall)
    if back:  # the shelf behind is looked for up to `back` (a share of the price) instead of BOOK_BAND
        s = side or (1 if buy > sell else -1)
        rows = all_bids if s > 0 else all_asks
        shelf = max((p * q for p, q in rows if s * (p / mid - 1) >= -back - 1e-12), default=0.0) / (usual + 1e-12)
        walls = (walls[0], shelf) if s > 0 else (shelf, walls[1])
    reach = []
    for rows in (all_asks, all_bids):
        far = [abs(p / mid - 1) * 100 for p, q in rows if abs(p / mid - 1) > BOOK_BAND and p * q >= WALL_TIMES * usual]
        reach.append(min(far, default=float("inf")))
    return (buy - sell) / (buy + sell + 1e-12), mid, walls, (reach[0], reach[1])


# owner, 2026-12-29 17:21: a signal the book turns down waits in a queue instead of being dropped at once
QUEUE_MS = 25 * 60_000  # for this long: five 5m candles (owner, 2026-12-29 18:06)
QUEUE_15M_MS = 45 * 60_000  # the 15m bots wait longer (owner, 2026-12-29 19:50)
QUEUE_LOOK_MS = 10_000  # the book is looked at again this often
# owner, 2026-12-29 17:29: the signal waits while the price is within 1% of its own, down and up; after a move against it of
# QUEUE_BOUNCE or more it is entered only once the price has come back by as much from the worst point
QUEUE_AWAY_PCT = 1.0
QUEUE_BOUNCE_PCT = 0.2


def book_blocks(side: int, lean: float, walls: Tuple[float, float], wall_times: float = 0.0,
                shelf_times: float = 0.0, more: float = 0.0) -> bool:
    """The book says no: it leans against the trade, or a wall stands in its way, or no wall stands behind it to push the price
    off towards the take (owner, 2026-12-29 17:31): below the price for a long, above it for a short."""
    ahead, behind = walls if side > 0 else (walls[1], walls[0])
    short = bool(more) and side * lean < (more - 1) / (more + 1) - 1e-9  # the money of its side is not `more` times the other
    return bool(short or side * lean <= 0 or ahead >= (wall_times or WALL_TIMES) or behind < (shelf_times or SHELF_TIMES))


def side_of(codes: Tuple[int, int], fired: Tuple[bool, bool], pack: Tuple[np.ndarray, np.ndarray]) -> int:
    """1 long, -1 short, 0 none; long first, as in the picking."""
    for s, side in ((0, 1), (1, -1)):
        if fired[s]:
            keys = pack[s]
            i = int(np.searchsorted(keys, codes[s]))
            if i < len(keys) and int(keys[i]) == codes[s]:
                return side
    return 0


# ---------------------------------------------------------------- candles
class Candles:
    """Closed candles kept in memory: the history is loaded once, then only the new ones."""

    def __init__(self) -> None:
        self._data: Dict[Tuple[str, int], np.ndarray] = {}
        self.seen: Dict[Tuple[str, int], Tuple[int, Any]] = {}  # (coin, tf) -> (candle, key): the two bots count it once

    def get(self, api: Any, symbol: str, minutes: int, end_ms: int, keep: int) -> np.ndarray:
        step = minutes * 60_000
        last_close = end_ms // step * step
        have = self._data.get((symbol, minutes))
        if have is not None and len(have) and have[-1, 0] + step >= last_close:
            return have
        if have is not None and len(have) and (last_close - have[-1, 0]) / step < 900:
            new = api.klines(symbol, minutes, end_ms, int((last_close - have[-1, 0]) // step) + 2)
            if new is not None and len(new):
                have = np.vstack([have[have[:, 0] < new[0, 0]], new])[-keep:]
        else:
            parts: List[np.ndarray] = []
            end, got = end_ms, 0
            while got < keep:
                k = api.klines(symbol, minutes, end, 1000)
                if k is None or not len(k):
                    break
                parts.insert(0, k)
                got += len(k)
                if len(k) < 990:
                    break
                end = int(k[0, 0])
            have = np.vstack(parts)[-keep:] if parts else np.empty((0, 6))
        self._data[(symbol, minutes)] = have
        return have


# owner, 30.12 02:04-02:14: no paper bot enters a jumpy coin. Jumpy: in the last 24 hours JUMPY_COUNT 15-minute candles
# had a shadow of JUMPY_SHADOW % of the price or more. AXIS is always kept.
JUMPY_BARS = 96
JUMPY_SHADOW = 0.8         # % of the price (owner, 30.12 02:26)
JUMPY_COUNT = 5
ALWAYS_KEPT = frozenset({"AXISUSDT"})
REST = (5 * 60, 6 * 60 + 30)  # owner, 31.12 10:21: no new AXIS trades from 5:00 to 6:30 in Warsaw (paper of the main bot, Микс, Микс 2)


def resting(symbol: str, now_ms: int) -> bool:
    """Its hours of sudden jumps: no new trades, the open ones go on to their take or stop."""
    if symbol not in ALWAYS_KEPT:
        return False
    t = datetime.fromtimestamp(now_ms / 1000, tz=RS.WARSAW)
    return REST[0] <= t.hour * 60 + t.minute < REST[1]
_JUMPY: Dict[str, Tuple[float, bool]] = {}  # coin -> (when looked, jumpy); shared by the bots, an hour old at most


def jumpy(k: Any) -> bool:
    """True when too many candles [time, open, high, low, close, ...] have a long shadow."""
    long_ = 0
    for row in k:
        o, high, low, c = (float(x) for x in row[1:5])
        if c > 0 and max(high - max(o, c), min(o, c) - low) / c * 100 >= JUMPY_SHADOW:
            long_ += 1
    return long_ >= JUMPY_COUNT


MIN_TURNOVER = 1_000_000.0  # $ in 24 hours; owner, 30.12 02:29: all the paper bots, as Микс had from the start
_TURNOVER: List[Any] = [0.0, {}]  # when looked, coin -> turnover; shared by the bots, an hour old at most


def thin_now(api: Any, symbol: str) -> bool:
    """A coin whose turnover is not known is not held back."""
    now = time.monotonic()
    if not _TURNOVER[1] or now - _TURNOVER[0] >= 3600:
        try:
            _TURNOVER[:] = [now, api.turnovers()]
        except Exception as exc:
            logger.info("Turnovers: %s", exc)
    return _TURNOVER[1].get(symbol, MIN_TURNOVER) < MIN_TURNOVER


def jumpy_now(api: Any, symbol: str) -> bool:
    """True for a coin no paper bot may enter: traded under MIN_TURNOVER or jumpy. Candles that did not load hold nothing back."""
    if symbol in ALWAYS_KEPT:
        return False
    if thin_now(api, symbol):
        return True
    now = time.monotonic()
    had = _JUMPY.get(symbol)
    if had and now - had[0] < 3600:
        return had[1]
    try:
        flag = jumpy(api.klines(symbol, 15, int(time.time() * 1000) // M15_MS * M15_MS, JUMPY_BARS))
    except Exception as exc:
        logger.info("Candles for the shadows %s: %s", symbol, exc)
        return False
    _JUMPY[symbol] = (now, flag)
    return flag


# ---------------------------------------------------------------- background job
class KeyBot:
    def __init__(self, cfg: KeyConfig, journal: Any, send_fn: Callable[[str], None],
                 news_pause: Optional[Callable[[datetime], bool]] = None, api: Any = None,
                 linked: Optional[Callable[[], bool]] = None, packs: Optional[Dict[str, Any]] = None,
                 variant: Variant = STRONG, candles: Optional[Candles] = None) -> None:
        self.cfg, self.journal, self.send_fn, self.news_pause, self.api = cfg, journal, send_fn, news_pause, api
        self.linked = linked  # is there a Telegram group; without one nothing is scanned
        self.variant = variant
        self.book = PB.PaperBook(journal, variant.open, variant.done)
        self._queue_lock = threading.Lock()
        self._watching, self._looked = False, 0
        # the signals the order book turned down, followed the same way, to see whether the filter helps
        self.skipped = PB.PaperBook(journal, variant.open + "_skip", variant.done + "_skip")
        self.candles = candles or Candles()  # shared between the bots: the same coins are loaded once
        self._packs = packs
        self._lock = threading.Lock()
        self._running = False

    def packs(self) -> Dict[str, Any]:
        if self._packs is None:
            self._packs = load_packs(self.variant.packs_file)
        return self._packs

    def is_on(self) -> bool:
        return self.cfg.enabled and str(self.journal.get_kv(self.variant.on, "1") or "1") == "1"

    def set_on(self, on: bool) -> None:
        self.journal.set_kv(self.variant.on, "1" if on else "0")

    def queue_ms(self) -> int:
        """How long a turned-down signal waits."""
        return QUEUE_15M_MS if self.variant.tf == 15 else QUEUE_MS

    def queue(self) -> List[Dict[str, Any]]:
        """The signals waiting for the book to clear the way; kept in the journal, so a restart does not lose them."""
        return json.loads(self.journal.get_kv(self.variant.open + "_wait", "") or "[]")

    def more_of(self, symbol: str) -> float:
        """How many times the money of the trade's side has to be the money of the other (0 = any excess).
        Owner, 30.12 12:55: twice on the key bots."""
        return 2.0

    def book_of(self, api: Any, symbol: str, side: int = 0):
        """The book of a signal; side 0 = the side the book leans to. No wall all the way to the take (owner, 30.12 12:54)."""
        # owner, 30.12 18:38: the shelf behind within half a percent on every bot again (within 1% at a stop of 1.5% from 12:55)
        return book_lean(api, symbol, self.cfg.take_pct / 100, side)

    def wall_of(self, symbol: str) -> float:
        """The size of the wall ahead that blocks on this coin (0 = WALL_TIMES)."""
        return self.variant.wall_times

    def shelf_of(self, symbol: str) -> float:
        """The size of the shelf behind asked for on this coin (0 = SHELF_TIMES)."""
        return 0.0

    def _queue_change(self, add: List[Dict[str, Any]] = [], drop: List[Dict[str, Any]] = []) -> None:
        with self._queue_lock:
            gone = {(t["s"], t["t"]) for t in drop}
            rows = [t for t in self.queue() if (t["s"], t["t"]) not in gone]
            rows += [t for t in add if t["s"] not in {x["s"] for x in rows}]
            self.journal.set_kv(self.variant.open + "_wait", json.dumps(rows))

    rests = False  # the hours of rest of AXIS (REST) hold on this bot

    def look_queue(self, now_ms: int, api: Any) -> List[Dict[str, Any]]:
        """Enter the waiting signals whose way is clear now. One that waited too long, or whose price left by QUEUE_AWAY_PCT, or that
        may no longer be taken, goes to the turned-down ones and is followed from its own price. Returns the entered ones."""
        entered: List[Dict[str, Any]] = []
        for t in self.queue():
            row = {a: b for a, b in t.items() if a not in ("until", "skip", "worst")}
            side, sym = t["side"], t["s"]
            if sym in self.removed:  # taken out while it waited
                self._queue_change(drop=[t])
                continue
            if jumpy_now(api, sym):
                self._queue_change(drop=[t])
                continue
            off = (now_ms >= t["until"] or (self.rests and resting(sym, now_ms)) or not self.is_on() or (side, t["key"]) in self.ban_stopped()
                   or bool(self.news_pause and self.news_pause(datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc))))
            if not off:
                try:
                    lean, price, walls, reach = self.book_of(api, sym, side)
                except Exception as exc:
                    logger.info("Key bot queue %s: %s", sym, exc)
                    continue
                wall = walls[0 if side > 0 else 1]
                off = abs(price / t["entry"] - 1) * 100 > QUEUE_AWAY_PCT  # the price is gone
                if not off:
                    worst = (min if side > 0 else max)(t.get("worst", t["entry"]), price)
                    if worst != t.get("worst", t["entry"]):
                        t = {**t, "worst": worst}
                        self._queue_change(add=[t], drop=[t])
                    falling = (side * (t["entry"] - worst) / t["entry"] * 100 >= QUEUE_BOUNCE_PCT - 1e-9
                               and side * (price - worst) / worst * 100 < QUEUE_BOUNCE_PCT - 1e-9)
                    if falling or book_blocks(side, lean, walls, self.wall_of(sym), self.shelf_of(sym), self.more_of(sym)):
                        continue
            if not off and (sym in {x["s"] for x in self.book.open()} or len(self.paper()[0]) >= self.most_open()):
                off = True
            if off:
                if sym not in {x["s"] for x in self.skipped.open()}:  # one followed trade of a coin at a time
                    self.skipped.add([{**row, "skip": True}])
            else:
                step = t["tf"] * 60_000
                # owner, 2026-12-29 17:46: after waiting the take goes up to the next wall or to the take of the signal,
                # whichever is nearer, never less than the bot's own take
                first = side * (t["take"] / price - 1) * 100
                take = max(self.cfg.take_pct, min(first, reach[0 if side > 0 else 1]))
                got = PB.trade(sym, side, t["tf"], NAME, t["t"], price, price * (1 + side * take / 100),
                               price * (1 - side * self.cfg.stop_pct / 100), key=t["key"], ob=round(lean, 3), wall=round(wall, 1),
                               waited=max((now_ms - (t["until"] - t.get("wait_ms", self.queue_ms()))) // 1000, 0), at=now_ms)
                got["next"] = now_ms // step * step  # the candle of the entry is looked at too
                if "be" in t:  # breakeven of the main bot's paper trades goes with the trade out of the queue
                    got["be"] = t["be"]
                self.book.add([got])
                entered.append(got)
            self._queue_change(drop=[t])
        return entered

    def _watch_queue(self, now_ms: int) -> None:
        try:
            got = self.look_queue(now_ms, self.api or RS.BybitPublic(self.cfg.requests_per_sec))
            for text in messages(got, now_ms, self.variant.mark, self.variant.tf):
                self.send_fn(text + "\n⏱ вошли из очереди")
        except Exception as exc:
            logger.warning("Key bot queue failed (no trading impact): %s", exc)
        finally:
            self._watching = False

    def tick(self, now_ms: int) -> bool:
        """Called by the scanner clock; starts a background thread after a candle close. Never raises."""
        try:
            if not self.cfg.enabled:
                return False
            if self.variant.book_filter and not self._watching and now_ms - self._looked >= QUEUE_LOOK_MS and self.queue():
                self._watching, self._looked = True, now_ms
                threading.Thread(target=self._watch_queue, args=(now_ms,), name="key-queue", daemon=True).start()
            step = self.variant.tf * 60_000
            slot = now_ms // step * step
            if not self.is_on() or (self.linked and not self.linked()):
                for book in (self.book, self.skipped):
                    book.tick(now_ms, lambda: self.api or RS.BybitPublic(self.cfg.requests_per_sec))
                return False
            if now_ms - slot < self.cfg.delay_sec * 1000 or int(self.journal.get_kv(self.variant.slot, "0") or "0") >= slot:
                return False
            with self._lock:
                if self._running:
                    return False
                self._running = True
            try:
                self.journal.set_kv(self.variant.slot, str(slot))
                threading.Thread(target=self._work, args=(slot, now_ms - slot <= self.variant.stale_ms), name="key-bot", daemon=True).start()
            except Exception:
                self._running = False
                raise
            return True
        except Exception as exc:
            logger.warning("Key bot tick failed (no trading impact): %s", exc)
            return False

    def _work(self, slot: int, fresh: bool) -> None:
        try:
            self.run(slot, fresh)
        except Exception as exc:
            logger.warning("Key bot failed (no trading impact): %s", exc)
            when = datetime.now(RS.WARSAW).strftime("%d.%m %H:%M")
            self.journal.set_kv(self.variant.error, f"ошибка проверки {when}: {str(exc)[:150]}")
        finally:
            with self._lock:
                self._running = False

    def _entered_at(self, t: Dict[str, Any]) -> Optional[int]:
        """When an order book bot got into an old trade that does not say it: after the delay, and after the wait in the queue."""
        if "ob" not in t:   # got in without the book: at the close of the signal's candle
            return None
        return int(t["t"] + (self.cfg.delay_sec + t.get("waited", 0)) * 1000)

    def _advance(self, api: Any, slot: int) -> None:
        """The open trades up to now; the old closed ones counted again by the touch, and keys that turn out not to have
        stopped are taken back into work."""
        dropped = lambda t: (self.variant.done, t["s"], t.get("side"), t.get("end")) in DROPPED
        changed = self.book.advance(api, slot, self._entered_at, dropped) or []
        self.skipped.advance(api, slot, self._entered_at)
        for name in self.variant.all_done:
            if name != self.variant.done:
                gone = lambda t, name=name: (name, t["s"], t.get("side"), t.get("end")) in DROPPED
                changed += PB.recount(self.journal, api, name, None, self._entered_at, gone)
        self._take_back([old for old, new in changed if not old["win"] and new.get("win") != 0])

    def _take_back(self, freed: List[Dict[str, Any]]) -> None:
        if not freed or not self.variant.ban_stopped:
            return
        names = {self.variant.done, *self.variant.all_done}
        still = {(t["side"], t["key"]) for name in names for t in PB.PaperBook(self.journal, "", name).done()
                 if not t["win"] and not t.get("manual") and "key" in t}
        keys = {(t["side"], t["key"]) for t in freed if "key" in t} - still
        trades = {(t["s"], t["side"], t["t"]) for t in freed}
        name = self.variant.on + self.variant.records
        for suffix, keep in (("_banned", lambda r: (r[0], r[1]) not in keys), ("_banned_log", lambda r: (r[0], r[1]) not in keys),
                             ("_coin_stops", lambda r: (r[0], r[1], r[2]) not in trades)):
            rows = json.loads(self.journal.get_kv(name + suffix, "") or "[]")
            left = [r for r in rows if keep(r)]
            if left != rows:
                self.journal.set_kv(name + suffix, json.dumps(left))

    def run(self, slot: int, fresh: bool = True) -> List[Dict[str, Any]]:
        """One candle close: finish the paper trades that ended, look for keys, send the new signals in one message."""
        api = self.api or RS.BybitPublic(self.cfg.requests_per_sec)
        started = time.time()
        self._advance(api, slot)
        banned = self.ban_stopped()
        if not fresh or (self.news_pause and self.news_pause(datetime.fromtimestamp(slot / 1000, tz=timezone.utc))):
            self.journal.set_kv(self.variant.report, json.dumps({"slot": slot, "paused": fresh, "checked": 0, "signals": 0, "errors": 0, "sec": 0}))
            return []
        tf = self.variant.tf
        step = tf * 60_000
        base = self.candles.get(api, BTC, tf, slot, WINDOW)
        if not len(base) or base[-1, 0] != slot - step:
            raise RuntimeError("нет закрытой свечи BTC")
        btc = btc_state(base, self.candles.get(api, BTC, 240, slot, HIGH_LIMIT), slot, step)
        if tf != 15:  # the messages about Bitcoin are on the 15m candle
            end15 = slot // M15_MS * M15_MS
            k15 = self.candles.get(api, BTC, 15, end15, WINDOW)
            k15 = k15[k15[:, 0] + M15_MS <= end15]
            if not len(k15) or k15[-1, 0] != end15 - M15_MS:
                raise RuntimeError("нет закрытой свечи BTC 15 минут")
        if tf == 15:
            k15 = base
        v = self.variant
        if v.rsi_tf == 15:
            corridor = k15
        else:
            step_c = v.rsi_tf * 60_000
            end = slot // step_c * step_c
            corridor = self.candles.get(api, BTC, v.rsi_tf, end, WINDOW)
            corridor = corridor[corridor[:, 0] + step_c <= end]
            if not len(corridor) or corridor[-1, 0] != end - step_c:
                raise RuntimeError(f"нет закрытой свечи BTC {v.rsi_tf} минут")
        line = _rsi(corridor[:, 4])
        btc["rsi"], prev = float(line[-1]), float(line[-2])
        stop = guard_blocks(k15[:, 4]) if v.guard else (False, False)
        may_long, may_short = btc_allows(btc["rsi"], v.rsi_long, v.rsi_short)
        if v.confirm > 1:  # owner, 2026-12-29: not on the first candle beyond the level
            before = btc_allows(prev, v.rsi_long, v.rsi_short)
            may_long, may_short = may_long and before[0], may_short and before[1]
        allow = (may_long and not stop[0], may_short and not stop[1])
        self._watch_btc(k15, btc["rsi"], allow, stop, api, slot)
        limit = self.variant.open_limit
        if limit:
            total = self.open_sum(api, slot)
            if self._hold(total):  # stays until the owner lifts it himself
                self.journal.set_kv(self.variant.report, json.dumps({"slot": slot, "paused": False, "checked": 0, "signals": 0, "errors": 0,
                                                                     "sec": int(time.time() - started), "rsi": btc["rsi"], "prev": prev, "stop": stop, "held": total}))
                self.journal.set_kv(self.variant.error, "")
                return []
        busy = {t["s"] for t in self.book.open()} | {t["s"] for t in self.queue()}
        if self.variant.freeze_ms:
            busy |= {t["s"] for t in self.book.done()
                     if not t["win"] and not t.get("manual") and slot - t["end"] < self.variant.freeze_ms}
        errors: List[str] = []
        checked: List[str] = []

        def one(item: Tuple[str, Any]) -> Optional[Dict[str, Any]]:
            sym, pack = item
            try:
                k = self.candles.get(api, sym, tf, slot, WINDOW)
                if len(k) < NEED or k[-1, 0] != slot - step:
                    return None
                cached = self.candles.seen.get((sym, tf))
                if cached and cached[0] == slot:
                    codes, fired = cached[1]
                else:
                    higher = [self.candles.get(api, sym, m, slot, HIGH_LIMIT) for m in (60, 240, 1440)]
                    codes, fired = situation(k, *higher, btc, step)
                    self.candles.seen[(sym, tf)] = (slot, (codes, fired))
                checked.append(sym)
                may = (fired[0] and allow[0], fired[1] and allow[1])
                if tf == 5:
                    # the extra data is asked for only when the rest of the key is already known
                    may = tuple(bool(may[s] and np.any((pack[s] & BASE_BITS) == codes[s])) for s in (0, 1))
                    if not any(may):
                        return None
                    extra = load_extras(api, sym, slot)
                    codes = (codes[0] | extra, codes[1] | extra)
                side = side_of(codes, may, pack)
                if not side:
                    return None
                key = int(codes[0 if side > 0 else 1])
                if (side, key) in banned or jumpy_now(api, sym):
                    return None
                price = float(k[-1, 4])
                extra_fields: Dict[str, Any] = {"key": key}
                if self.variant.book_filter:
                    lean, price, walls, _reach = self.book_of(api, sym, side)  # in at the price of the moment the book was read
                    wall = walls[0 if side > 0 else 1]
                    extra_fields.update(ob=round(lean, 3), wall=round(wall, 1), skip=book_blocks(side, lean, walls, self.wall_of(sym), self.shelf_of(sym), self.more_of(sym)),
                                        at=int(time.time() * 1000))
                return PB.trade(sym, side, tf, NAME, slot, price, price * (1 + side * self.cfg.take_pct / 100),
                                price * (1 - side * self.cfg.stop_pct / 100), **extra_fields)
            except Exception as exc:
                logger.info("Key bot %s: %s", sym, exc)
                errors.append(sym)
                return None

        todo = [(s, p) for s, p in self.packs().items() if s not in busy]
        with ThreadPoolExecutor(max_workers=max(self.cfg.workers, 1), thread_name_prefix="key-load") as pool:
            found = [x for x in pool.map(one, todo) if x]
        until = int(time.time() * 1000) + self.queue_ms()
        self._queue_change(add=[{**x, "until": until} for x in found if x.get("skip")])
        found = [x for x in found if not x.get("skip")]
        found = found[:max(self.most_open() - len(self.paper()[0]), 0)]  # what the deposit holds
        self.book.add(found)
        for text in messages(found, slot, self.variant.mark, tf):
            self.send_fn(text)
        self.journal.set_kv(self.variant.report, json.dumps({"slot": slot, "paused": False, "checked": len(checked), "signals": len(found),
                                                   "errors": len(errors), "sec": int(time.time() - started), "rsi": btc["rsi"], "prev": prev, "stop": stop}))
        self.journal.set_kv(self.variant.error, "")
        logger.info("Key bot: %d coins, %d signals", len(checked), len(found))
        return found

    def ban_stopped(self) -> set:
        """(side, key) of every trade that ended in a stop (owner, 2026-12-29): such a key is not taken again on any coin.
        Kept in the journal apart from the trades, so it outlives a cleared statistics. Closing by hand is not a stop."""
        if not self.variant.ban_stopped:
            return set()
        name = self.variant.on + self.variant.records + "_banned"
        old = {(int(a), int(b)) for a, b in json.loads(self.journal.get_kv(name, "") or "[]")}
        new = old | {(t["side"], t["key"]) for t in self.book.done() if not t["win"] and not t.get("manual") and "key" in t}
        if new != old:
            self.journal.set_kv(name, json.dumps(sorted(new)))
        log = self.banned_log()
        known = {(side, key) for side, key, _s, _end in log}
        add = []
        for t in sorted((t for t in self.book.done() if not t["win"] and not t.get("manual") and "key" in t), key=lambda t: t["end"]):
            if (t["side"], t["key"]) not in known:
                known.add((t["side"], t["key"]))
                add.append([t["side"], t["key"], t["s"], t["end"]])
        if add:
            self.journal.set_kv(name + "_log", json.dumps(log + add))
        # every stop by coin, two stops on one key too (owner, 2026-12-29 15:01: to see which coin does not work at all)
        had = {(sym, side, t) for sym, side, t in json.loads(self.journal.get_kv(self.variant.on + self.variant.records + "_coin_stops", "") or "[]")}
        now = had | {(t["s"], t["side"], t["t"]) for t in self.book.done() if not t["win"] and not t.get("manual") and "key" in t}
        if now != had:
            self.journal.set_kv(self.variant.on + self.variant.records + "_coin_stops", json.dumps(sorted(now)))
        return new

    def banned_log(self) -> List[List[Any]]:
        """Every thrown-out key: side, key, the coin and the time of the stop that threw it out. Never cleared."""
        return json.loads(self.journal.get_kv(self.variant.on + self.variant.records + "_banned_log", "") or "[]")

    def _watch_btc(self, k15: np.ndarray, corridor: Optional[float] = None, allow: Optional[Tuple[bool, bool]] = None,
                   stop: Tuple[bool, bool] = (False, False), api: Any = None, slot: int = 0) -> None:
        """Messages about Bitcoin (owner, 2026-12-28): which side is taken now (the RSI of the corridor), signs on the 15m candle that a
        fall is running out, and divergences on 15m, 1h and 4h. Only words: nothing is stopped or closed by them."""
        try:
            key = self.variant.on + "_btc"
            seen = json.loads(self.journal.get_kv(key, "") or "{}")
            t = float(k15[-1, 0])
            if seen.get("t", 0) >= t:
                return
            rsi = _rsi(k15[:, 4])
            longs, shorts = allow if allow is not None else btc_allows(float(rsi[-1]))
            side = 2 if longs and shorts else 1 if longs else -1 if shorts else 0
            out = []
            # owner, 2026-12-29: the 15m bots tell a new mode at once. The 5m bots (confirm=2) do not tell every crossing of the
            # level: a side already has two candles behind it, "both off" is told when it has lasted two candles.
            told = "side" not in seen or self.variant.confirm < 2 or side != 0 or side == seen.get("cand")
            change = told and side != seen.get("side")
            if change:
                out.append({2: "🟢🔴 <b>Включены лонги и шорты</b>",
                            1: "🟢 <b>Включены лонги</b>, шорты отключены",
                            -1: "🔴 <b>Включены шорты</b>, лонги отключены",
                            0: "⏸ <b>Шорты и лонги отключены</b>, бот ждёт"}[side])
            if change and side == 0 and (stop[0] or stop[1]):
                out[-1] += ". Биткоин был " + ("на дне (RSI 9 ниже 20)" if stop[1] else "на потолке (RSI 9 выше 80)")
            if rsi[-2] < 30 <= rsi[-1]:
                out.append("⚠️ <b>Падение может выдыхаться</b>: RSI вернулся выше 30")
            out += divergences(k15, "15 минут")
            higher = {}  # the last 1h / 4h candle already looked at: each is told once
            for minutes, name in ((60, "1 час"), (240, "4 часа")):
                last = higher[str(minutes)] = seen.get(str(minutes), 0)
                if api is None:
                    continue
                try:
                    k = self.candles.get(api, BTC, minutes, slot, HIGH_LIMIT)
                    k = k[k[:, 0] + minutes * 60_000 <= slot]
                    if len(k) and k[-1, 0] > last:
                        out += divergences(k, name)
                        higher[str(minutes)] = float(k[-1, 0])
                except Exception as exc:
                    logger.info("Key bot, BTC %s divergence: %s", name, exc)
            self.journal.set_kv(key, json.dumps({"t": t, "side": side if told else seen["side"], "cand": side, **higher}))
            if out:
                by = "" if corridor is None or self.variant.rsi_tf == 15 else f". RSI {self.variant.rsi_tf} минут {corridor:.0f}, по нему лонги и шорты"
                self.send_fn("\n".join(out) + f"\nБиткоин 15 минут: {k15[-1, 4]:.0f}, RSI {rsi[-1]:.0f}{by}")
        except Exception as exc:
            logger.warning("Key bot, BTC messages (no trading impact): %s", exc)

    def held(self) -> bool:
        return bool(self.variant.open_limit) and self.journal.get_kv(self.variant.on + "_held", "") == "1"

    def _hold(self, total: float) -> bool:
        """The open-loss limit. Once reached it holds until the owner presses the button (owner, 2026-12-28): stops
        take the losing trades out of the sum, and it must not let go by itself into the same bounce."""
        limit = self.variant.open_limit
        if not self.held() and total <= -limit:
            self.journal.set_kv(self.variant.on + "_held", "1")
            self.send_fn(f"⏸ <b>Новые сделки не берутся</b>, пока вы не нажмёте красную кнопку «Защита включена»\n"
                         f"По открытым сейчас: {total:+.2f}% (порог −{limit:g}%)")
        return self.held()

    def release(self) -> str:
        """The owner's button. While the open trades are still down to the limit it would switch on again at once."""
        if not self.held():
            return "Защита не включена, бот берёт новые сделки как обычно."
        prices = (self.api or RS.BybitPublic(5)).prices()
        total = sum(t["side"] * (prices[t["s"]] / t["entry"] - 1) * 100 for t in self.paper()[0] if prices.get(t["s"]))
        limit = self.variant.open_limit
        if total <= -limit:
            return f"Пока не снимаю: по открытым {total:+.2f}%, это всё ещё за порогом −{limit:g}%."
        self.journal.set_kv(self.variant.on + "_held", "0")
        return (f"▶️ Защита снята. По открытым сейчас: {total:+.2f}%."
                + ("" if self.is_on() else " Бот остановлен, нажмите «Запустить бота»."))

    def open_sum(self, api: Any, slot: int) -> float:
        """Price moves of the open trades since their entries, added up, %. A coin that did not load is left out."""
        step, total = self.variant.tf * 60_000, 0.0
        for t in self.paper()[0]:
            try:
                k = api.klines(t["s"], self.variant.tf, slot, 3)
                k = k[k[:, 0] + step <= slot]
                if len(k):
                    total += t["side"] * (float(k[-1, 4]) / t["entry"] - 1) * 100
            except Exception as exc:
                logger.info("Key bot %s: %s", t["s"], exc)
        return round(total, 2)

    def close_all(self) -> str:
        """The owner's button: every open trade is closed at the current price (paper only)."""
        if not self.book.open():
            return "Открытых сделок нет."
        prices = (self.api or RS.BybitPublic(5)).prices()
        closed, left = self.book.close_all(prices, int(time.time() * 1000))
        return (f"Закрыто вручную: {closed}." + (f" Без цены остались открытыми: {left}." if left else "")
                + ("\nБот включён и может брать новые сделки. Чтобы не брал, нажмите «Остановить бота»." if self.is_on() else ""))

    # ---- texts for the buttons
    def most_open(self) -> int:
        return int(DEPOSIT / self.variant.stake)

    def _money_of(self, rows: List[Dict[str, Any]]) -> float:
        v = self.variant
        return sum(v.stake * v.leverage *
                   (r["tp"] - (COST_OTHER if r.get("manual") else COST_TAKE) if r["win"] else -r["sl"] - COST_OTHER) / 100
                   for r in PB.current(rows))

    def deposit(self) -> float:
        """The paper deposit after the closed trades."""
        return DEPOSIT + self._money_of(self.paper()[1])

    def _hidden(self, t: Dict[str, Any]) -> bool:
        """A stop that threw its key out, on a bot that leaves such stops out of the statistics."""
        return self.variant.hide_stops and not t["win"] and not t.get("manual") and "key" in t

    def hidden(self) -> List[Dict[str, Any]]:
        return [t for t in self.book.done() if self._hidden(t) and t["s"] not in REMOVED
                and t.get("t", self.variant.since) >= self.variant.since]

    def coins_text(self) -> List[str]:
        """Stops of every coin since the record began (never cleared) and its takes in the current statistics, worst first."""
        stops = Counter(sym for sym, _side, _t in json.loads(self.journal.get_kv(self.variant.on + self.variant.records + "_coin_stops", "") or "[]"))
        takes = Counter(t["s"] for t in self.book.done() if t["win"] and not t.get("manual"))
        return [f"{sym.removesuffix('USDT')}: стопов {n}, тейков {takes[sym]}"
                for sym, n in sorted(stops.items(), key=lambda x: (-x[1], takes[x[0]], x[0]))]

    def banned_text(self) -> List[str]:
        """The button: how many keys were thrown out, which ones and by which stop. In parts Telegram takes."""
        banned = self.ban_stopped()
        longs = sum(side > 0 for side, _k in banned)
        parts = [f"🗑 <b>ВЫКИНУТО КЛЮЧЕЙ: {len(banned)}</b>\nЛонг: {longs}, шорт: {len(banned) - longs}"]
        coins = self.coins_text()
        if coins:
            parts[-1] += "\n\n<b>Стопы по монетам</b>, худшие сверху:"
            for line in coins:
                if len(parts[-1]) + len(line) + 1 > PB.PART:
                    parts.append(line)
                else:
                    parts[-1] += "\n" + line
            parts[-1] += "\n\n<b>Выкинутые ключи</b>:"
        for n, (side, key, sym, end) in enumerate(self.banned_log(), 1):
            line = (f"\n{n}) {sym.removesuffix('USDT')} {'лонг' if side > 0 else 'шорт'} · стоп {PB._when(end)}\n"
                    f"{key_words(key)}")
            if len(parts[-1]) + len(line) + 1 > PB.PART:
                parts.append(line.lstrip())
            else:
                parts[-1] += "\n" + line
        return parts

    def money(self, prices: Optional[Dict[str, float]] = None) -> str:
        """The paper deposit under the lists and totals."""
        open_ = self.paper()[0]
        dep = self.deposit()
        out = [f"💰 <b>Депозит: ${dep:.2f}</b> (старт ${DEPOSIT:.0f}, {(dep / DEPOSIT - 1) * 100:+.2f}%)",
               f"Сделка: ${self.variant.stake:.0f}, плечо {self.variant.leverage}",
               f"Открыто: {len(open_)}, максимум {self.most_open()}"]
        if self.variant.ban_stopped:
            out.append(f"Ключей выкинуто после стопа: {len(self.ban_stopped())}")
        gone = self.hidden()
        if gone:
            out.append(f"Стопов убрано из статистики: {len(gone)}, на −${-self._money_of(gone):.2f}. "
                       f"С ними депозит: ${dep + self._money_of(gone):.2f}")
        if open_ and prices:  # in percent, as the owner reads it: the same sum that the limit looks at
            now = sum(t["side"] * (prices[t["s"]] / t["entry"] - 1) * 100 for t in open_ if prices.get(t["s"]))
            limit = self.variant.open_limit
            out.append(f"По открытым сейчас: {now:+.2f}%" + (f" (новые не берутся с −{limit:g}%)" if limit else ""))
        if self.held():
            out.append("⏸ <b>Новые сделки не берутся: включена защита</b>")
        return "\n".join(out)

    removed = REMOVED  # coins this bot takes and shows nothing of

    def paper(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Removed coins are left out of the lists and totals; their open trades are still followed. So are DROPPED trades."""
        keep = lambda rows: [t for t in rows if t["s"] not in self.removed]
        done = [t for t in keep(self.book.done())
                if (self.variant.done, t["s"], t.get("side"), t.get("end")) not in DROPPED and not self._hidden(t)
                and t.get("t", self.variant.since) >= self.variant.since]
        return keep(self.book.open()), done

    def stops_text(self) -> List[str]:
        """Every take and stop since the launch of the bot, the cleared statistics too (owner, 2026-12-29), with the entry time:
        the key of a trade is not recorded and is found again from the candles of that moment. In parts Telegram takes."""
        rows: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
        for name in self.variant.all_done:
            for t in PB.PaperBook(self.journal, "", name).done():
                if not t.get("manual"):
                    rows[(t["s"], t["side"], t["t"])] = t
        wins = sum(t["win"] for t in rows.values())
        parts = [f"🧾 <b>ВСЕ СДЕЛКИ С ЗАПУСКА: {len(rows)}</b>\nПо тейку: {wins}, по стопу: {len(rows) - wins}"]
        for t in sorted(rows.values(), key=lambda t: t["t"]):
            line = (f"{'✅' if t['win'] else '❌'} {t['s'].removesuffix('USDT')} {'лонг' if t['side'] > 0 else 'шорт'} · вход {PB._when(t['t'])}"
                    f" · {'тейк' if t['win'] else 'стоп'} {PB._when(t['end'])}")
            if len(parts[-1]) + len(line) + 1 > PB.PART:
                parts.append(line)
            else:
                parts[-1] += "\n" + line
        return parts

    def state_line(self) -> str:
        """Working or paused and why, in one line: the first thing the owner sees (owner, 2026-12-28)."""
        if not self.is_on():
            return "⚪ <b>БОТ ВЫКЛЮЧЕН</b>"
        if self.held():
            return "⏸ <b>ПАУЗА</b>: включена защита, нажмите красную кнопку, чтобы снять"
        if self.news_pause and self.news_pause(datetime.now(timezone.utc)):
            return "⏸ <b>ПАУЗА</b>: важные новости"
        if self.journal.get_kv(self.variant.error, ""):
            return "⚠️ <b>НЕ РАБОТАЕТ</b>: ошибка на последней проверке"
        try:
            r = json.loads(self.journal.get_kv(self.variant.report, "") or "{}")
        except ValueError:
            r = {}
        if "rsi" not in r:
            return "⏳ <b>ЖДЁТ</b> закрытия следующей свечи"
        v, stop = self.variant, r.get("stop") or (False, False)
        longs, shorts = btc_allows(r["rsi"], v.rsi_long, v.rsi_short)
        now = f"RSI биткоина {r['rsi']:.0f}"
        if first_candle(r["rsi"], r.get("prev"), v):
            return f"⏸ <b>ПАУЗА</b>: {now}, это первая свеча за уровнем, ждёт вторую"
        if not (longs or shorts):
            return f"⏸ <b>ПАУЗА</b>: {now}, ждёт выше {v.rsi_long:g} (лонги) или ниже {v.rsi_short:g} (шорты)"
        on_long, on_short = longs and not stop[0], shorts and not stop[1]
        if not (on_long or on_short):
            return "⏸ <b>ПАУЗА</b>: биткоин был " + ("на потолке, лонги остановлены" if longs and stop[0] else "на дне, шорты остановлены")
        if len(self.paper()[0]) >= self.most_open():
            return "⏸ <b>ПАУЗА</b>: все деньги в открытых сделках"
        side = "лонги и шорты" if on_long and on_short else "только лонги" if on_long else "только шорты"
        return f"▶️ <b>РАБОТАЕТ</b>: берёт {side} ({now})"

    def status(self) -> str:
        out = [self.state_line(), "", "<b>БУМАЖНЫЙ БОТ НА КЛЮЧАХ</b>" + ("" if self.is_on() else ": выключен")]
        err = self.journal.get_kv(self.variant.error, "") or ""
        if err:
            out.append("⚠️ " + html.escape(err))
        try:
            r = json.loads(self.journal.get_kv(self.variant.report, "") or "null")
        except ValueError:
            r = None
        if r:
            t = datetime.fromtimestamp(r["slot"] / 1000, tz=RS.WARSAW).strftime("%d.%m %H:%M")
            out.append(f"свеча {t}: пауза на новости" if r["paused"] else
                       f"свеча {t}: по открытым сделкам {r['held']:+.1f}%, новые не берутся, включена защита (порог −{self.variant.open_limit:g}%)"
                       if "held" in r else
                       f"свеча {t}: монет {r['checked']}, сигналов {r['signals']}, не загрузились {r['errors']}, за {r['sec']} с")
            if "rsi" in r:
                out.append(f"RSI биткоина за {self.variant.rsi_tf} минут {r['rsi']:.0f}: ждём вторую свечу, новых сделок нет"
                           if first_candle(r["rsi"], r.get("prev"), self.variant) else
                           btc_words(r["rsi"], self.variant, r.get("stop", (False, False))))
        elif not err:
            out.append("ещё не проверял")
        return "\n".join(out)

    def book_line(self) -> str:
        """What the order book turned down and how that would have ended."""
        rows, wait = self.skipped.done(), len(self.skipped.open())
        wins = sum(r["win"] for r in rows)
        late = [t for t in self.book.done() if "waited" in t and not t.get("manual")]
        won = sum(t["win"] for t in late)
        out = (f"⏱ <b>Очередь</b>: сейчас ждут {len(self.queue())}. Вошли из очереди и закрылись: тейк {won}, стоп {len(late) - won}\n\n"
               f"📚 <b>Стакан не пустил: {len(rows) + wait}</b>\nИз них было бы: тейк {wins}, стоп {len(rows) - wins}, "
                f"ещё идут {wait}\nСо стенкой на пути: {sum(t.get('wall', 0) >= WALL_TIMES for t in rows + self.skipped.open())}")
        # owner, 2026-12-29 17:16: how the trades ended by the size of the wall, both those taken and those turned down
        seen = [t for t in self.book.done() + rows if "wall" in t and not t.get("manual")]
        out += "\n\n<b>По размеру стенки</b> (все закрытые: и взятые, и не пущенные):"
        for label, low, high in (("меньше 2 раз", 0, 2), ("от 2 до 3 раз", 2, 3), ("от 3 до 5 раз", 3, 5), ("5 раз и больше", 5, float("inf"))):
            part = [t for t in seen if low <= t["wall"] < high]
            took = sum(t["win"] for t in part)
            out += f"\n{label}: тейк {took}, стоп {len(part) - took}"
        return out

    def stats(self) -> str:
        still, done = self.paper()
        out = ["📊 <b>ИТОГИ КЛЮЧЕЙ (на бумаге)</b>", ""]
        if not done:
            book = [self.book_line(), ""] if self.variant.book_filter else []
            return "\n".join(out + [f"Закрытых сделок пока нет, открытых {len(still)}.", ""] + book + [self.money()])
        auto = [r for r in done if not r.get("manual")]
        for label, rows in (("Все", auto), ("Лонг", [r for r in auto if r["side"] > 0]), ("Шорт", [r for r in auto if r["side"] < 0])):
            if rows:
                wins = sum(r["win"] for r in rows)
                out.append(f"{label}: сделок {len(rows)}, по тейку {wins}, по стопу {len(rows) - wins}, "
                           f"тейков из 100: {wins * 100 / len(rows):.0f}, в среднем "
                           f"{sum(r['tp'] - COST_TAKE if r['win'] else -r['sl'] - COST_OTHER for r in rows) / len(rows):+.2f}%")
        out += [f"Открыто: {len(still)}", "", "Средний итог уже с комиссиями. Для нуля нужно "
                f"{(self.cfg.stop_pct + COST_OTHER) / (self.cfg.take_pct - COST_TAKE + self.cfg.stop_pct + COST_OTHER) * 100:.0f} тейков из 100."]
        if len(done) >= PB.KEEP_DONE:
            out.append(f"Показаны последние {PB.KEEP_DONE} сделок.")
        if len(done) > len(auto):
            out.append(f"Закрыто вручную: {len(done) - len(auto)} (в проценты выше не входят, в депозит входят).")
        if self.variant.book_filter:
            out += ["", self.book_line()]
        out += ["", self.money()]
        return "\n".join(out)


def messages(found: List[Dict[str, Any]], slot: int, mark: str = "🔑", tf: int = 15) -> List[str]:
    """One message per candle, split when it is too long."""
    if not found:
        return []
    when = datetime.fromtimestamp(slot / 1000, tz=RS.WARSAW).strftime("%d.%m %H:%M")
    rows = [f"{'🟢 лонг' if x['side'] > 0 else '🔴 шорт'} {RS._link(x['s'])} <code>{RS._px(x['entry'])}</code> · "
            f"тейк {RS._px(x['take'])} · стоп {RS._px(x['stop'])}" for x in found]
    head = f"{mark} <b>{when}</b> · {tf} минут · сигналов {len(found)} · на бумаге"
    return ["\n".join([head] + rows[i:i + 20]) for i in range(0, len(rows), 20)]
