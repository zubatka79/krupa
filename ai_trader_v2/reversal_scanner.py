"""Reversal scanner (information only): a big 1h / 4h / day / week / month candle followed by a doji / hammer, with confirmations.

After every candle close it checks all crypto USDT perpetuals on Bybit (public market data, no API keys) and sends one
Telegram message. It never opens, closes or blocks trades: it has no access to the executor.
"""
from __future__ import annotations

import html
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from ai_trader_v2 import paper_book as PB

logger = logging.getLogger(__name__)

H1_MS = 3_600_000
H4_MS = 4 * H1_MS
D_MIN, W_MIN, MONTH_MIN = 1440, 10080, 43200  # MONTH_MIN only names the calendar month, it is not its length
BYBIT_INTERVAL = {D_MIN: "D", W_MIN: "W", MONTH_MIN: "M"}
MONDAY_MS = 4 * 24 * H1_MS  # the epoch is a Thursday; weekly candles open on Monday 00:00 UTC
TF_TEXT = {  # minutes: (header, signal line, RSI label)
    60: ("⏱ <b>РАЗВОРОТЫ 1 ЧАС", "1 ЧАС", "1ч"),
    240: ("🔎 <b>РАЗВОРОТЫ 4ч", "4 ЧАСА", "4ч"),
    D_MIN: ("📅 <b>РАЗВОРОТЫ ДЕНЬ", "1 ДЕНЬ", "дневной"),
    W_MIN: ("🗓 <b>РАЗВОРОТЫ НЕДЕЛЯ", "1 НЕДЕЛЯ", "недельный"),
    MONTH_MIN: ("🌙 <b>РАЗВОРОТЫ МЕСЯЦ", "1 МЕСЯЦ", "месячный"),
}
DIV_TF_TEXT = {15: "15м", 60: "1ч", 240: "4ч", D_MIN: "день", W_MIN: "неделя"}
SAME_TF_DIV = (60, 240)  # these scans look for divergence on the pattern's own candles too
EXTRA_DIV = {240: 15}     # one more lower timeframe for these scans
BTC_DIV_RETRACE = 0.20  # Bitcoin: the divergence is over once a close won back this part of the move from the newer peak
DIV_NAMES = ("RSI", "MACD", "стох")
ALL_DIV = (15, 60, 240)            # every signal of every scanner is checked for a divergence of the coin and of Bitcoin here
ALL_DIV_FRESH = 16                 # charts a pattern does not check by itself: the newer peak within the last N candles
DIV_LONG = {15: "15 минут", 60: "Час", 240: "4 часа", D_MIN: "День"}
DIV_BACK = 50                      # the older peak at most this many candles before the newer one
DIV_PULLBACK_ATR = 2.0             # pullback between the two peaks
BTC_DIV_CANDLES = {15: 5, 60: 4, 240: 4}  # Bitcoin: the newer peak within the last N closed candles of that chart (else 3), same for every coin
HAMMER_BODY = 0.2     # the body of a hammer is at most this part of the whole candle
ENGULFING = "поглощение"
TREND_TF = {60: 240, 240: D_MIN, D_MIN: W_MIN, W_MIN: MONTH_MIN}  # an engulfing against the trend of this timeframe is not sent
TREND_EMA, TREND_MIN_BARS = 20, 5
ENGULF_EXTREME = 10   # an engulfing counts only at a fresh top / bottom: beyond the N candles before the pair
SHELF_BARS = 100      # equal highs / lows are searched in the last N candles before the big one
SHELF_TOL_ATR = 0.25  # two swing points closer than this count as equal
LEVEL_SIDE = 5        # a single top / bottom is a level when it is the extreme of 5 candles on each side
LEVEL_PULLBACK_ATR = 2.0  # and the price moved away from it by this much
FLUSH_OI_PCT, FLUSH_VOLUME = -3.0, 2.0  # positions were thrown out: open interest fell on a candle with twice the usual volume
CROWD_LONG, CROWD_SHORT = 0.02, -0.01  # funding in % per 8 hours: the usual one is 0.01
CHECKS = 10    # all confirmations
MAX_CARDS = 10  # every signal is its own message; Telegram allows about 20 a minute in a group, the rest goes into one list
BASE_URL = "https://api.bybit.com"
BINANCE_KLINES = "https://fapi.binance.com/fapi/v1/klines"  # public, no keys: Bybit candles have no buyer / seller split
BINANCE_INTERVAL = {60: "1h", 240: "4h", D_MIN: "1d", W_MIN: "1w", MONTH_MIN: "1M"}
KV_ON = "rev_scan_on"
KV_SLOT = "rev_scan_slot"
# owner, 2026-12-29 01:55 Warsaw: the statistics start anew with the 7% stop limit; the old records stay in the journal
STATS_SINCE_MS = 1_798_505_700_000
PAPER_FRESH_MS = 90 * 60_000  # an older candle checked by hand is not a trade that could have been taken
KV_ONLY_DIV = "rev_scan_only_div"  # one switch for all timeframes of this scanner
KV_RULES = "rev_scan_rules"  # rules of the last scan: after a change the last closed candle is scanned again
CRYPTO_TYPES = {"", "innovation", "adventure"}  # symbolType of ordinary crypto perps; stock/commodity/forex/etf are skipped
SKIP_BASES = {
    "BTC", "BTCDOM", "XAUT", "PAXG", "XAU", "XAG", "USDC", "USDE", "DAI", "FDUSD", "TUSD", "USD1", "PYUSD", "RLUSD",
    "USDD", "USDP", "EUR", "EURC", "EURT", "GBP",
}
WARSAW = ZoneInfo("Europe/Warsaw")


@dataclass(frozen=True)
class ScanConfig:
    enabled: bool = False
    min_confirmations: int = 2
    big_body_atr: float = 0.8
    min_body_pct: float = 0.0     # and at least this % of price: 2.5 leaves about 1% net at the middle of the candle
    min_take_pct: float = 0.5
    max_stop_pct: float = 0.0     # no signal when the stop (beyond the shadows) is farther than this, % (0 = no limit)
    take_pct: float = 0.0         # fixed take in % of the entry (owner, 2026-12-27: 1.2); 0 = the middle of the big candle
    tail_rejection: bool = False  # heavy volume is a plus, not a minus, when the tail is at least half of the candle
    delay_sec: int = 240          # after the 4h close, so it never competes with the trading scan
    requests_per_sec: float = 25.0  # one limit for all scanners together (Bybit allows 120 per IP)
    workers: int = 6              # coins loaded in parallel, so a message is out within a minute of the close
    min_turnover_usd: float = 5_000_000.0  # 24h turnover; smaller coins are not scanned
    max_signals: int = 20
    max_weak: int = 0             # how many signals with one confirmation less are listed below, marked as weak (0 = none)
    tf_min: int = 240             # candles of the pattern: 240 (4h) or 60 (1h)
    div_tf_min: int = 60          # RSI divergence timeframe: 60 for the 4h scan, 15 for the 1h scan
    send_empty: bool = True       # False: stay silent when there is nothing to show
    max_figures: int = 3          # up to this many dojis / hammers in a row after the big candle
    max_gap: int = 0              # small candles allowed between the big one and the last doji / hammer (day: 2, asked 2026-12-27)
    only_div: bool = False        # only signals with a divergence tick (coin or BTC); the button in the group overrides it
    engulfing: bool = True        # False: dojis and hammers only
    min_bars: int = 60            # closed candles a coin needs; fewer on week / month, young coins have no 60 of them

    @property
    def tf_ms(self) -> int:
        return self.tf_min * 60_000

    @staticmethod
    def from_cfg(cfg: Optional[Dict[str, Any]]) -> "ScanConfig":
        c = cfg or {}
        d = ScanConfig()
        return ScanConfig(**{k: type(getattr(d, k))(c.get(k, getattr(d, k))) for k in d.__dataclass_fields__})


@dataclass(frozen=True)
class Signal:
    symbol: str
    side: str
    pattern: str
    entry: float
    take: float
    stop: float
    take_pct: float
    stop_pct: float
    vol_pct: float
    rsi4h: float
    btc_pct: float
    ok_vol: bool
    ok_rsi: bool
    ok_btc: bool  # fresh divergence on Bitcoin in the same direction
    ok_div: bool
    turnover: float = 0.0
    rejected: bool = False  # volume confirmation given by a long tail on heavy volume
    div: Tuple = ()  # ((candle minutes, names of the indicators that diverge, candles between the peaks), ...)
    btc_div: Tuple = ()  # the same for Bitcoin
    btc_against: Tuple = ()  # Bitcoin diverges the other way: ((candle minutes, names), ...), a warning only
    shelf: Optional[float] = None      # level pierced by the shadow while the price closed back
    shelf_equal: bool = False          # True: equal highs / lows, False: one earlier top / bottom
    taker_buy: Optional[float] = None  # share of market buys on the dojis / hammers, None = no data
    oi_pct: Optional[float] = None     # open interest change on the dojis / hammers, None = no data
    oi_big_pct: Optional[float] = None  # the same on the big candle before them
    big_volume: float = 0.0            # volume of the big candle against the average of 20 candles before it
    funding: Optional[float] = None    # % per 8 hours, None = no data
    confirmed: bool = False            # the candle after the dojis / hammers closed back inside the big one

    @property
    def ok_flush(self) -> bool:
        """Liquidations are not published by candles; a sharp fall of the open interest on heavy volume shows them."""
        return self.oi_big_pct is not None and self.oi_big_pct <= FLUSH_OI_PCT and self.big_volume >= FLUSH_VOLUME

    @property
    def ok_funding(self) -> bool:
        return self.funding is not None and (self.funding <= CROWD_SHORT if self.side == "LONG" else self.funding >= CROWD_LONG)

    @property
    def ok_shelf(self) -> bool:
        return self.shelf is not None

    @property
    def ok_taker(self) -> bool:
        return self.taker_buy is not None and (self.taker_buy > 0.5 if self.side == "LONG" else self.taker_buy < 0.5)

    @property
    def ok_oi(self) -> bool:
        return self.oi_pct is not None and self.oi_pct <= 0

    @property
    def tired(self) -> int:
        """Signs that the side that pushed the price is exhausted, out of 6."""
        return sum((self.ok_vol, self.ok_shelf, self.ok_taker, self.ok_oi, self.ok_flush, self.ok_funding))

    @property
    def strength(self) -> int:
        """1..10: simply the number of confirmations."""
        return max(self.confirmations, 1)

    @property
    def confirmations(self) -> int:
        return self.tired + int(self.ok_rsi) + int(self.ok_btc) + int(self.ok_div) + int(self.confirmed)


# ---------------------------------------------------------------- rules (pure)
def _rsi(c: np.ndarray, n: int = 14) -> np.ndarray:
    d = pd.Series(c).diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / (dn + 1e-12))).to_numpy()


def _atr(k: np.ndarray, n: int = 14) -> np.ndarray:
    h, l, c = k[:, 2], k[:, 3], k[:, 4]
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def close_time(open_ms: float, minutes: int) -> int:
    if minutes != MONTH_MIN:
        return int(open_ms) + minutes * 60_000
    d = datetime.fromtimestamp(open_ms / 1000, tz=timezone.utc)
    return int(datetime(d.year + d.month // 12, d.month % 12 + 1, 1, tzinfo=timezone.utc).timestamp() * 1000)


def last_close(now_ms: int, minutes: int) -> int:
    """Close time of the last candle that is already closed at now_ms."""
    if minutes == MONTH_MIN:
        d = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc)
        return int(datetime(d.year, d.month, 1, tzinfo=timezone.utc).timestamp() * 1000)
    off = MONDAY_MS if minutes == W_MIN else 0
    step = minutes * 60_000
    return (now_ms - off) // step * step + off


def candle_shape(row: np.ndarray) -> str:
    """'доджи', 'молот' (long lower tail), 'перевёрнутый молот' (long upper tail) or ''."""
    o, h, l, c = row[1:5]
    rng = h - l
    if rng <= 0:
        return ""
    b, up, lo = abs(c - o), h - max(o, c), min(o, c) - l
    if b <= 0.1 * rng:
        return "доджи"
    if b > HAMMER_BODY * rng:
        return ""
    if lo >= 2 * b and up <= 0.15 * rng:
        return "молот"
    if up >= 2 * b and lo <= 0.15 * rng:
        return "перевёрнутый молот"
    return ""


def figures(k4: np.ndarray, cfg: ScanConfig, any_shadow: bool = False) -> Optional[Tuple[int, List[str]]]:
    """A big candle followed by 1..max_figures dojis / hammers in a row, the last one just closed.
    The shadow of the last one must go beyond the big candle: above its high for a short, below its low for a long
    (any_shadow=True skips this check). Returns (side, shapes oldest first) or None."""
    if len(k4) < cfg.min_bars:
        return None
    atr = None
    for n in range(1, cfg.max_figures + 1):
        big, first = k4[-n - 1], k4[-n]
        if close_time(big[0], cfg.tf_min) != first[0]:
            return None
        body = big[4] - big[1]
        if atr is None:
            atr = _atr(k4)
        side = 1 if body < 0 else -1
        shapes = [candle_shape(row) for row in k4[-n:]]
        hammer = "молот" if side > 0 else "перевёрнутый молот"
        if (body != 0 and abs(body) >= cfg.big_body_atr * atr[-n - 1] and abs(body) / big[1] * 100 >= cfg.min_body_pct
                and all(x in ("доджи", hammer) for x in shapes)):
            beyond = k4[-1, 3] < big[3] if side > 0 else k4[-1, 2] > big[2]
            return (side, shapes) if beyond or any_shadow else None
        if not candle_shape(big):  # only dojis / hammers may stand between the big candle and the last one
            break
    back = _gap_back(k4, cfg)
    if not back:
        return None
    side = 1 if k4[-back - 1, 4] < k4[-back - 1, 1] else -1
    left = k4[-back - 1:-1]
    beyond = k4[-1, 3] < left[:, 3].min() if side > 0 else k4[-1, 2] > left[:, 2].max()
    return (side, [candle_shape(k4[-1])]) if beyond or any_shadow else None


def _is_big(k4: np.ndarray, i: int, atr: np.ndarray, cfg: ScanConfig) -> bool:
    body = abs(k4[i, 4] - k4[i, 1])
    return bool(body > 0 and body >= cfg.big_body_atr * atr[i] and body / k4[i, 1] * 100 >= cfg.min_body_pct)


def _gap_back(k4: np.ndarray, cfg: ScanConfig) -> int:
    """How many candles ago the nearest big candle closed when only small ones stand between it and the last doji / hammer
    (cfg.max_gap of them at most); 0: no such candle, or the last one does not fit it."""
    shape = candle_shape(k4[-1])
    if not cfg.max_gap or not shape:
        return 0
    atr = _atr(k4)
    for back in range(1, cfg.max_gap + 2):
        if close_time(k4[-back - 1, 0], cfg.tf_min) != k4[-back, 0]:
            return 0
        if _is_big(k4, -back - 1, atr, cfg):
            down = k4[-back - 1, 4] < k4[-back - 1, 1]
            return back if back > 1 and shape in ("доджи", "молот" if down else "перевёрнутый молот") else 0
    return 0


def big_back(k4: np.ndarray, cfg: ScanConfig) -> int:
    """How many candles ago the big candle of the pattern stands (1: right before the last one)."""
    p = figures(k4, cfg)
    if p is None:
        return 1
    n = len(p[1])
    return n if _is_big(k4, -n - 1, _atr(k4), cfg) else _gap_back(k4, cfg)


def pattern_name(shapes: List[str]) -> str:
    if len(shapes) == 1:
        return shapes[0]
    if len(set(shapes)) > 1:
        return " + ".join(shapes)
    many = {"доджи": "доджи", "молот": "молота", "перевёрнутый молот": "перевёрнутых молота"}[shapes[0]]
    return f"{len(shapes)} {many} подряд"


def engulfing(k4: np.ndarray, cfg: ScanConfig) -> int:
    """1 / -1 when the last candle engulfs the body of the opposite one before it at a fresh bottom / top, else 0."""
    if len(k4) < max(cfg.min_bars, ENGULF_EXTREME + 3):
        return 0
    prev, last = k4[-2], k4[-1]
    if close_time(prev[0], cfg.tf_min) != last[0]:
        return 0
    body, before = last[4] - last[1], prev[4] - prev[1]
    side = 1 if body > 0 else -1
    if (before * side >= 0 or abs(before) <= 0.1 * (prev[2] - prev[3])           # the opposite colour and not a doji
            or (last[4] - prev[1]) * side < 0 or (last[1] - prev[4]) * side > 0.0005 * prev[4]):  # the whole body is covered
        return 0
    if abs(body) / last[1] * 100 < cfg.min_body_pct or abs(body) < cfg.big_body_atr * _atr(k4)[-2]:
        return 0
    older = k4[-2 - ENGULF_EXTREME:-2]
    fresh = k4[-2:, 3].min() <= older[:, 3].min() if side > 0 else k4[-2:, 2].max() >= older[:, 2].max()
    return side if fresh else 0


def trend(k: Optional[np.ndarray]) -> int:
    """1: the price is above a rising average, -1: below a falling one, 0: neither, or too few candles."""
    if k is None or len(k) < TREND_MIN_BARS:
        return 0
    c = k[:, 4]
    e = pd.Series(c).ewm(span=TREND_EMA, adjust=False).mean().to_numpy()
    return 1 if c[-1] > e[-1] > e[-2] else -1 if c[-1] < e[-1] < e[-2] else 0


def find_pattern(k4: np.ndarray, cfg: ScanConfig) -> Optional[Tuple[int, str]]:
    """Pattern on the last (just closed) candle: (side, name) or None. Dojis / hammers first, then an engulfing."""
    p = figures(k4, cfg)
    if p is not None:
        return p[0], pattern_name(p[1])
    side = engulfing(k4, cfg) if cfg.engulfing else 0
    return (side, ENGULFING) if side else None


def _macd(c: np.ndarray) -> np.ndarray:
    x = pd.Series(c)
    return (x.ewm(span=12, adjust=False).mean() - x.ewm(span=26, adjust=False).mean()).to_numpy()


def _stoch(k: np.ndarray) -> np.ndarray:
    hh = pd.Series(k[:, 2]).rolling(14, min_periods=1).max()
    ll = pd.Series(k[:, 3]).rolling(14, min_periods=1).min()
    return (100 * (pd.Series(k[:, 4]) - ll) / (hh - ll + 1e-12)).rolling(3, min_periods=1).mean().to_numpy()


def _line_clean(y: np.ndarray, i: int, j: int, tolerance: float) -> bool:
    """Nothing between i and j sticks out above the straight line from y[i] to y[j]."""
    line = y[i] + (y[j] - y[i]) * (np.arange(i + 1, j) - i) / (j - i)
    return bool((y[i + 1:j] <= line + tolerance + 1e-12).all())


def _played_out(top: np.ndarray, close: np.ndarray, a: int, part: float) -> bool:
    """Peaks only (longs are mirrored). After the peak at `a`: price went above it, or a close won back at least
    `part` of the way from the peak down to the lowest close so far."""
    low = None
    for i in range(a + 1, len(top)):
        if top[i] > top[a]:
            return True
        low = close[i] if low is None else min(low, close[i])
        if close[i] > low and close[i] - low >= part * (top[a] - low):
            return True
    return False


def find_divergence(k: np.ndarray, side: int, since: float, retrace: float = 0.0) -> Tuple[Tuple[str, ...], int]:
    """Two peaks (short) or two bottoms (long) with a pullback between them; price goes further, the indicator does not,
    and neither the candles nor the indicator cross the line between the two points. Only a fresh divergence counts: the
    newer point must be on the candles of the pattern itself (opened at `since` or later), the older one is searched
    for. With `retrace` a newer point that already played out (see _played_out) does not count.
    The pair confirmed by most indicators wins. Returns (indicator names, candles between the points)."""
    n = len(k)
    recent = int((k[:, 0] >= since).sum())  # candles of the pattern on this timeframe
    if n < 60 or not recent:
        return (), 0
    # longs are mirrored, so that everything below is about peaks
    top, pull = (-k[:, 3], -k[:, 2]) if side > 0 else (k[:, 2], k[:, 3])
    atr = _atr(k)
    lines = [(name, v * -side, least) for name, v, least in
             (("RSI", _rsi(k[:, 4]), 3.0), ("MACD", _macd(k[:, 4]), 0.0), ("стох", _stoch(k), 3.0))]
    best: Tuple[Tuple[str, ...], int] = ((), 0)
    tried = set()
    for fresh in range(recent, 0, -1):
        a = n - fresh + int(np.argmax(top[-fresh:]))
        if a in tried:
            continue
        tried.add(a)
        if retrace and _played_out(top, k[:, 4] * -side, a, retrace):
            continue
        for p in range(a - 4, max(3, a - DIV_BACK) - 1, -1):
            if top[p] < top[max(0, p - 3):p + 4].max() or top[a] <= top[p]:
                continue
            if top[p] - pull[p + 1:a].min() < DIV_PULLBACK_ATR * atr[a] or not _line_clean(top, p, a, 0.0):
                continue
            names = []
            for name, y, least in lines:  # the indicator's own peaks next to the price peaks
                i0 = max(0, p - 2)
                i = i0 + int(np.argmax(y[i0:p + 3]))
                j = a - 2 + int(np.argmax(y[a - 2:min(n, a + 3)]))
                drop = y[i] - y[j]
                if (drop > 0 if least == 0 else drop >= least) and _line_clean(y, i, j, 0.0):
                    names.append(name)
            if len(names) > len(best[0]):
                best = (tuple(names), a - p)
                if len(names) == len(DIV_NAMES):
                    return best
    return best


def level_sweep(k: np.ndarray, n: int, side: int, pair: bool = False) -> Tuple[Optional[float], bool]:
    """Level that the shadow of the last n candles pierced while the price closed back: (level, is it equal highs / lows).
    Equal highs (short) / lows (long) come first: two swing points before the big candle. Otherwise one notable earlier
    top / bottom that the price moved away from. The level must not have been traded through before the big candle.
    pair=True (engulfing): the shadow of the engulfed candle counts too."""
    top, close, pull = (-k[:, 3], -k[:, 4], -k[:, 2]) if side > 0 else (k[:, 2], k[:, 4], k[:, 3])
    big = len(k) - n - 1
    first = max(LEVEL_SIDE, big - SHELF_BARS)
    if big - first < 10:
        return None, False
    atr = _atr(k)[big - 1]
    extreme = top[-n - int(pair):].max()

    def pierced(i: int, level: float) -> bool:
        return bool(extreme > level > close[-1] and top[i:big].max() <= level)

    swings = [i for i in range(first, big - 3) if top[i] >= top[i - 3:i + 4].max()]
    equal = [max(top[i], top[j]) for a, i in enumerate(swings) for j in swings[a + 1:]
             if j - i >= 3 and abs(top[i] - top[j]) <= SHELF_TOL_ATR * atr and pierced(i, max(top[i], top[j]))]
    if equal:
        return float(abs(max(equal))), True
    single = [top[i] for i in range(first, big - LEVEL_SIDE) if top[i] >= top[i - LEVEL_SIDE:i + LEVEL_SIDE + 1].max()
              and pierced(i, top[i]) and top[i] - pull[i + 1:big].min() >= LEVEL_PULLBACK_ATR * atr]
    return (float(abs(max(single))), False) if single else (None, False)


def btc_divergence(frames: List[Tuple[int, np.ndarray]]) -> Dict[int, Tuple[Tuple[int, Tuple[str, ...]], ...]]:
    """Fresh divergences of Bitcoin by direction (1 up, -1 down): ((candle minutes, indicators), ...)."""
    out: Dict[int, Tuple[Tuple[int, Tuple[str, ...]], ...]] = {}
    for sd in (1, -1):
        got = [(tf, find_divergence(k, sd, k[-min(BTC_DIV_CANDLES.get(tf, 3), len(k)), 0], BTC_DIV_RETRACE)[0]) for tf, k in frames if len(k)]
        out[sd] = tuple((tf, tuple(names)) for tf, names in got if names)
    return out


def only_div(journal: Any, key: str, default: bool) -> bool:
    """Is the scanner limited to signals with a divergence: the button in Telegram, the config until it is pressed."""
    return str(journal.get_kv(key, "") or ("1" if default else "0")) == "1"


def div_block(title: str, div: Tuple) -> str:
    """'✅ Дивергенция ...' with a line per timeframe, or one line that there is none."""
    if not div:
        return f"➖ Дивергенция {title}: нет"
    names = lambda v: ", ".join("стохастик" if n == "стох" else n for n in v)
    return f"✅ <b>Дивергенция {title}</b>\n" + "\n".join(f"{DIV_LONG[tf]}: {names(v)}" for tf, v in div)


def btc_block(side: int, both: Optional[Dict[int, Tuple]]) -> str:
    """Bitcoin: a tick only when it diverges in the direction of the trade, a warning when it diverges the other way."""
    if both is None:
        return "❔ Дивергенция BTC: не проверена, свечи не загрузились"
    mine, against = both.get(side, ()), both.get(-side, ())
    warn = "⚠️ Дивергенция BTC против сделки: " + ", ".join(DIV_LONG[tf].lower() for tf, _ in against) if against else ""
    if warn and not mine:
        return warn
    return div_block("BTC", mine) + (f"\n{warn}" if warn else "")


def build_signal(symbol: str, k4: np.ndarray, k1: Optional[np.ndarray], btc_pct: float, turnover: float,
                 side: int, pattern: str, cfg: ScanConfig, extra: Optional[np.ndarray] = None,
                 btc: Optional[List[Tuple[int, np.ndarray]]] = None, more: Optional[List[Tuple[int, np.ndarray]]] = None) -> Optional[Signal]:
    n = big_back(k4, cfg)
    big, last = k4[-n - 1], k4[-1]
    eng = pattern == ENGULFING
    entry, take = float(last[4]), float((big[1] + big[4]) / 2)
    if eng:  # the price has already gone past the engulfed candle: half of the engulfing body more
        take = float(entry + (last[4] - last[1]) / 2)
    tails = k4[-n - int(eng):]
    stop = float(tails[:, 3].min() * 0.999 if side > 0 else tails[:, 2].max() * 1.001)  # beyond the tails of all of them
    take_pct, stop_pct = side * (take / entry - 1) * 100, side * (1 - stop / entry) * 100
    if take_pct < cfg.min_take_pct:
        return None
    r = _rsi(k4[:, 4])[-2:]
    o, h, l, c = last[1:5]
    tail = (min(o, c) - l) if side > 0 else (h - max(o, c))
    rejected = bool(not eng and cfg.tail_rejection and last[5] >= big[5] and tail >= 0.5 * (h - l))
    frames = [(cfg.div_tf_min, k1)] + ([(cfg.tf_min, k4)] if cfg.tf_min in SAME_TF_DIV else [])
    if cfg.tf_min in EXTRA_DIV:
        frames = [(EXTRA_DIV[cfg.tf_min], extra)] + frames
    div = tuple((tf,) + find_divergence(k, side, big[0]) for tf, k in frames if k is not None)
    # the other charts; on a longer one the pattern is inside a candle that is still open: its last closed one counts
    div += tuple((tf,) + find_divergence(k, side, min(max(big[0], k[-ALL_DIV_FRESH:][0, 0]), k[-1, 0])) for tf, k in more or [])
    div = tuple(sorted(div, key=lambda d: d[0]))
    btc_both = btc_divergence(btc or [])
    btc_div = tuple((tf, names, 0) for tf, names in btc_both[side])
    level, equal = level_sweep(k4, n, side, pair=eng)
    before = k4[max(0, len(k4) - n - 21):-n - 1, 5]
    usual = float(before.mean()) if len(before) else 0.0
    s = Signal(
        symbol=symbol, side="LONG" if side > 0 else "SHORT", pattern=pattern, entry=entry, take=take, stop=stop,
        take_pct=take_pct, stop_pct=stop_pct, vol_pct=float(last[5] / big[5] * 100) if big[5] > 0 else 999.0,
        rsi4h=float(r.min() if side > 0 else r.max()), btc_pct=btc_pct,
        ok_vol=bool(last[5] > big[5] if eng else last[5] < big[5]) or rejected,  # an engulfing needs force, a doji needs calm
        ok_rsi=bool(r.min() < 30 if side > 0 else r.max() > 70),
        ok_btc=any(names for _, names, _ in btc_div),
        ok_div=any(names for _, names, _ in div), turnover=turnover, rejected=rejected, div=div, btc_div=btc_div, btc_against=btc_both[-side],
        shelf=level, shelf_equal=equal, big_volume=float(big[5] / usual) if usual > 0 else 0.0,
    )
    return s if s.confirmations >= cfg.min_confirmations - (1 if cfg.max_weak else 0) else None


# ---------------------------------------------------------------- Bybit public data
class BybitPublic:
    retry_wait = 5.0  # before asking again for coins whose closed candle was not there yet
    _lock = threading.Lock()  # class-wide: the scanners of all timeframes share one request limit
    _next = 0.0

    def __init__(self, rps: float, session: Any = None) -> None:
        self._session = session
        self._local = threading.local()
        self.gap = 1.0 / max(rps, 0.5)
        self._binance_fails = 0
        self.funding: Dict[str, float] = {}  # % per 8 hours, comes with turnovers()

    @property
    def s(self) -> Any:
        if self._session is not None:
            return self._session
        if not hasattr(self._local, "s"):
            self._local.s = requests.Session()
        return self._local.s

    def _wait_turn(self) -> None:
        with BybitPublic._lock:
            at = max(time.monotonic(), BybitPublic._next)
            BybitPublic._next = at + self.gap
        if at > time.monotonic():
            time.sleep(at - time.monotonic())

    def get(self, path: str, **params: Any) -> Dict[str, Any]:
        err: Any = None
        for attempt in range(3):
            self._wait_turn()
            try:
                r = self.s.get(BASE_URL + path, params=params, timeout=10)
                if r.status_code == 200:
                    d = r.json()
                    if d.get("retCode") == 0:
                        return d["result"]
                    err = f"retCode {d.get('retCode')} {d.get('retMsg')}"
                else:
                    err = f"HTTP {r.status_code}"
            except Exception as exc:
                err = str(exc)[:150]
            time.sleep(self.gap * 8 * (attempt + 1))
        raise RuntimeError(f"{path}: {err}")

    def symbols(self) -> List[str]:
        out, cur = [], ""
        for _ in range(20):
            p = {"category": "linear", "limit": 1000}
            if cur:
                p["cursor"] = cur
            res = self.get("/v5/market/instruments-info", **p)
            out += [str(x["symbol"]) for x in res.get("list") or [] if is_altcoin_perp(x)]
            cur = res.get("nextPageCursor") or ""
            if not cur:
                break
        return sorted(set(out))

    def turnovers(self) -> Dict[str, float]:
        res = self.get("/v5/market/tickers", category="linear")
        for x in res.get("list") or []:
            try:
                self.funding[str(x["symbol"])] = float(x["fundingRate"]) * 100 * 8 / float(x.get("fundingIntervalHour") or 8)
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                continue
        return {str(x["symbol"]): float(x.get("turnover24h") or 0) for x in res.get("list") or []}

    def day_changes(self) -> Dict[str, float]:
        """% the price moved in the last 24 hours, by symbol."""
        res = self.get("/v5/market/tickers", category="linear")
        return {str(x["symbol"]): float(x.get("price24hPcnt") or 0) * 100 for x in res.get("list") or []}

    def prices(self) -> Dict[str, float]:
        res = self.get("/v5/market/tickers", category="linear")
        return {str(x["symbol"]): float(x.get("lastPrice") or 0) for x in res.get("list") or []}

    def klines(self, symbol: str, minutes: int, end_ms: int, limit: int = 200) -> np.ndarray:
        """Closed candles only, oldest first: every candle closes at or before end_ms."""
        res = self.get("/v5/market/kline", category="linear", symbol=symbol, interval=BYBIT_INTERVAL.get(minutes, str(minutes)), end=end_ms - 1, limit=limit)
        rows = sorted(([float(v) for v in x[:6]] for x in res.get("list") or []), key=lambda x: x[0])
        rows = [x for x in rows if close_time(x[0], minutes) <= end_ms]
        return np.array(rows, dtype=float) if rows else np.empty((0, 6))

    def open_interest_at(self, symbol: str, moments: List[int]) -> List[Optional[float]]:
        """Open interest at the given moments (oldest first), None where Bybit has no data."""
        span = moments[-1] - moments[0]
        name, step = next((x for x in (("5min", 300_000), ("15min", 900_000), ("1h", H1_MS)) if span / x[1] <= 190), ("1d", 24 * H1_MS))
        res = self.get("/v5/market/open-interest", category="linear", symbol=symbol, intervalTime=name,
                       startTime=moments[0] - 2 * step, endTime=moments[-1], limit=200)
        rows = sorted((int(x["timestamp"]), float(x["openInterest"])) for x in res.get("list") or [])
        found = [[v for t, v in rows if m - 2 * step <= t <= m] for m in moments]
        return [v[-1] if v else None for v in found]

    def taker_buy_share(self, symbol: str, minutes: int, start_ms: int, n: int, price: float) -> Optional[float]:
        """Share of market buys in n candles from start_ms (Binance futures). None: no such coin there or no data."""
        if self._binance_fails >= 3:  # Binance does not answer: do not wait for it on every coin
            return None
        base = symbol.removesuffix("USDT")
        name = {"PUMPFUN": "PUMP"}.get(base, "1000" + base[:-4] if base.endswith("1000") else base) + "USDT"
        try:
            r = self.s.get(BINANCE_KLINES, params={"symbol": name, "interval": BINANCE_INTERVAL[minutes], "startTime": start_ms, "limit": n}, timeout=(4, 6))
        except Exception as exc:
            self._binance_fails += 1
            logger.info("Reversal scan, Binance %s: %s", name, exc)
            return None
        if r.status_code == 400:  # not traded on Binance
            return None
        if r.status_code != 200:
            self._binance_fails += 1
            logger.info("Reversal scan, Binance %s: HTTP %s", name, r.status_code)
            return None
        rows = r.json()
        # the same candles and the same coin: a different price means another coin under this name
        if len(rows) != n or int(rows[0][0]) != start_ms or abs(float(rows[-1][4]) / price - 1) > 0.05:
            return None
        vol = sum(float(x[5]) for x in rows)
        return sum(float(x[9]) for x in rows) / vol if vol > 0 else None


def is_altcoin_perp(x: Dict[str, Any]) -> bool:
    base = str(x.get("baseCoin") or "").upper()
    return (x.get("quoteCoin") == "USDT" and x.get("contractType") == "LinearPerpetual" and x.get("status") == "Trading"
            and str(x.get("symbolType") or "").lower() in CRYPTO_TYPES and base not in SKIP_BASES)


# ---------------------------------------------------------------- scan + text
def _add_flow(api: Any, x: Signal, k4: np.ndarray, n: int, slot_end_ms: int, cfg: ScanConfig) -> Signal:
    """Market buys / sells, open interest and funding. A failure leaves "no data", the signal is kept."""
    big, start = int(k4[-n - 1, 0]), int(k4[-n, 0])
    taker, oi = None, [None, None, None]
    try:
        taker = api.taker_buy_share(x.symbol, cfg.tf_min, start, n, x.entry)
    except Exception as exc:
        logger.info("Reversal scan %s, market buys: %s", x.symbol, exc)
    try:
        oi = api.open_interest_at(x.symbol, [big, start, slot_end_ms])
    except Exception as exc:
        logger.info("Reversal scan %s, open interest: %s", x.symbol, exc)
    change = lambda a, b: None if not a or b is None else (b / a - 1) * 100
    return replace(x, taker_buy=taker, oi_big_pct=change(oi[0], oi[1]), oi_pct=change(oi[1], oi[2]),
                   funding=(getattr(api, "funding", None) or {}).get(x.symbol))


def confirmed_before(k4: np.ndarray, cfg: ScanConfig) -> Optional[Tuple[int, str, int]]:
    """Dojis / hammers one candle ago and the last candle closed back inside the big one, in our direction:
    (side, name, number of figures) or None. Not when the stop or the target was already touched."""
    p = figures(k4[:-1], cfg)
    if p is None or close_time(k4[-2, 0], cfg.tf_min) != k4[-1, 0]:
        return None
    side, n, last = p[0], big_back(k4[:-1], cfg), k4[-1]
    big, tails = k4[-n - 2], k4[-n - 1:-1]
    middle = (big[1] + big[4]) / 2
    if (last[4] - last[1]) * side <= 0 or (last[4] - big[4]) * side <= 0:
        return None
    stop_hit = last[3] <= tails[:, 3].min() if side > 0 else last[2] >= tails[:, 2].max()
    target_hit = last[2] >= middle if side > 0 else last[3] <= middle
    return None if stop_hit or target_hit else (side, pattern_name(p[1]), n)


def scan(api: Any, slot_end_ms: int, cfg: ScanConfig, test: bool = False) -> Dict[str, Any]:
    """Scan the candle (cfg.tf_min) that closed at slot_end_ms."""
    btc_min = min(cfg.tf_min, 240)  # BTC move is always the last 4 hours
    back = 240 // btc_min
    btc = api.klines("BTCUSDT", btc_min, slot_end_ms, back + 4)
    if len(btc) < back + 1 or close_time(btc[-1, 0], btc_min) != slot_end_ms:
        raise RuntimeError("нет закрытой свечи BTC")
    btc_pct = float((btc[-1, 4] / btc[-1 - back, 4] - 1) * 100)

    def lower(symbol: str, minutes: int) -> Optional[np.ndarray]:
        k = api.klines(symbol, minutes, slot_end_ms)
        if k is None or not len(k) or close_time(k[-1, 0], minutes) != last_close(slot_end_ms, minutes):
            return None
        return k

    def extra_frame(symbol: str, minutes: int) -> Optional[np.ndarray]:
        try:  # a chart that is only one more place to look for a divergence never costs the signal
            return lower(symbol, minutes)
        except Exception as exc:
            logger.info("Reversal scan, %s min of %s for the divergence: %s", minutes, symbol, exc)
            return None

    own = ([EXTRA_DIV[cfg.tf_min]] if cfg.tf_min in EXTRA_DIV else []) + [cfg.div_tf_min] + ([cfg.tf_min] if cfg.tf_min in SAME_TF_DIV else [])
    others = [m for m in ALL_DIV if m not in own]
    btc_frames: List[Tuple[int, np.ndarray]] = []  # Bitcoin on the same timeframes as the coins
    for minutes in sorted(own + others):
        load = lower if minutes in own else extra_frame
        k = load("BTCUSDT", minutes)
        if k is None:  # a few seconds after the close the candle can be late
            time.sleep(getattr(api, "retry_wait", 0.0))
            k = load("BTCUSDT", minutes)
        if k is None and minutes in others:
            continue  # only a remark on the card: the scan goes on without it
        if k is None:
            raise RuntimeError("нет закрытой свечи BTC")
        btc_frames.append((minutes, k))
    turn = api.turnovers()
    syms = [s for s in api.symbols() if turn.get(s, 0.0) >= cfg.min_turnover_usd]
    if not syms:
        raise RuntimeError("пустой список пар")
    sig: List[Signal] = []
    shapes: Dict[str, List[str]] = {"доджи": [], "молот": [], "перевёрнутый молот": [], ENGULFING: []}
    def one(s: str) -> Tuple[str, str, str, Optional[Signal]]:
        """(status, shape, why not sent, signal) of one coin; status: ok / missing / failed."""
        try:
            k4 = api.klines(s, cfg.tf_min, slot_end_ms)
            if not len(k4) or close_time(k4[-1, 0], cfg.tf_min) != slot_end_ms:
                return "missing", "", "", None
            if len(k4) < cfg.min_bars:
                return "ok", "", "", None
            shape = candle_shape(k4[-1])
            p = find_pattern(k4, cfg)
            again = confirmed_before(k4, cfg) if p is None and not test else None
            if again is not None:  # second signal for the pattern of the previous candle
                side, name, n = again
                was, end = k4[:-1], int(k4[-1, 0])
                cut = lambda k, minutes: None if k is None else k[[close_time(t, minutes) <= end for t in k[:, 0]]]
                x = build_signal(s, was, cut(lower(s, cfg.div_tf_min), cfg.div_tf_min), btc_pct, turn.get(s, 0.0), side, name,
                                 replace(cfg, min_confirmations=0, max_weak=0, min_take_pct=-1e9),
                                 cut(lower(s, EXTRA_DIV[cfg.tf_min]), EXTRA_DIV[cfg.tf_min]) if cfg.tf_min in EXTRA_DIV else None,
                                 btc_frames, [(m, k) for m, k in ((m, cut(extra_frame(s, m), m)) for m in others) if k is not None and len(k)])
                entry = float(k4[-1, 4])
                take_pct = side * (x.take / entry - 1) * 100
                if take_pct >= cfg.min_take_pct:
                    x = _add_flow(api, x, was, n, end, cfg)
                    return "ok", shape, "", replace(x, entry=entry, take_pct=take_pct, stop_pct=side * (1 - x.stop / entry) * 100, confirmed=True)
            if p is None:
                return "ok", shape, ("shadow" if figures(k4, cfg, any_shadow=True) else "nobig") if shape else "", None
            if p[1] == ENGULFING:
                shape = ENGULFING
                if not test and cfg.tf_min in TREND_TF and trend(lower(s, TREND_TF[cfg.tf_min])) == -p[0]:
                    return "ok", shape, "trend", None
            k1 = lower(s, cfg.div_tf_min)
            k15 = lower(s, EXTRA_DIV[cfg.tf_min]) if cfg.tf_min in EXTRA_DIV else None
            x = build_signal(s, k4, k1, btc_pct, turn.get(s, 0.0), p[0], p[1], replace(cfg, min_confirmations=0, max_weak=0), k15, btc_frames,
                             [(m, k) for m, k in ((m, extra_frame(s, m)) for m in others) if k is not None])
            if x is None:
                return "ok", shape, "take", None
            x = _add_flow(api, x, k4, 1 if p[1] == ENGULFING else big_back(k4, cfg), slot_end_ms, cfg)
            if x.confirmations >= cfg.min_confirmations - (1 if cfg.max_weak else 0):
                return "ok", shape, "", x
            return "ok", shape, "noconf", None
        except Exception as exc:
            logger.info("Reversal scan %s: %s", s, exc)
            return "failed", "", "", None

    with ThreadPoolExecutor(max_workers=max(cfg.workers, 1), thread_name_prefix="reversal-load") as pool:
        got = dict(zip(syms, pool.map(one, syms)))
        late = [s for s in syms if got[s][0] != "ok"]
        if late:  # right after the close a candle can be a few seconds late
            time.sleep(getattr(api, "retry_wait", 0.0))
            got.update(zip(late, pool.map(one, late)))
    rejected: Dict[str, List[str]] = {"nobig": [], "shadow": [], "trend": [], "take": [], "noconf": [], "wide": []}
    checked = failed = 0
    errors: List[str] = []
    for s in syms:
        status, shape, why, x = got[s]
        if status == "failed":
            failed += 1
            errors.append(s)
            continue
        checked += 1
        if status == "missing":
            errors.append(s)
            continue
        if shape:
            shapes[shape].append(s)
        if why:
            rejected[why].append(s)
        if x is not None:
            if cfg.max_stop_pct and x.stop_pct > cfg.max_stop_pct:  # owner, 2026-12-29: long shadows are not taken
                rejected["wide"].append(s)
            else:
                sig.append(x)
    if failed > len(syms) / 2:
        raise RuntimeError(f"не загрузилось {failed} пар из {len(syms)}")
    if cfg.take_pct > 0:
        sig = [replace(x, take=x.entry * (1 + (1 if x.side == "LONG" else -1) * cfg.take_pct / 100), take_pct=cfg.take_pct) for x in sig]
    sig.sort(key=lambda x: (-x.strength, not x.ok_div, -x.confirmations, -x.turnover))  # the strongest first, then with a divergence
    weak = sorted((x for x in sig if x.confirmations < cfg.min_confirmations), key=lambda x: -x.turnover)
    sig = [x for x in sig if x.confirmations >= cfg.min_confirmations]
    return {"slot": slot_end_ms, "checked": checked, "failed": failed, "signals": sig, "weak": weak, "btc_pct": btc_pct,
            "shapes": shapes, "test": test, "rejected": rejected, "errors": errors,
            "no_taker": [x.symbol for x in sig + weak if x.taker_buy is None], "no_oi": [x.symbol for x in sig + weak if x.oi_pct is None]}


def _px(v: float) -> str:
    return f"{v:.6g}" if v < 100_000 else f"{v:.0f}"


def _link(symbol: str) -> str:
    """Coin name that opens its USDT perpetual on Bybit."""
    return f'<a href="https://www.bybit.com/trade/usdt/{html.escape(symbol)}"><b>{html.escape(symbol.removesuffix("USDT"))}</b></a>'


def _div_text(div: Tuple) -> str:
    return ", ".join(f"{DIV_TF_TEXT[tf]} " + "+".join(names) for tf, names, _ in div if names)


def _side(x: Signal) -> str:
    return "🟢 ЛОНГ" if x.side == "LONG" else "🔴 ШОРТ"


def _checks(x: Signal) -> Tuple[List[str], List[str], List[str]]:
    """Confirmations in short words: (there, not there, no data)."""
    long = x.side == "LONG"
    level = ("равные донья" if long else "равные вершины") if x.shelf_equal else ("прошлое дно" if long else "прошлая вершина")
    share = 0.0 if x.taker_buy is None else (x.taker_buy if long else 1 - x.taker_buy) * 100
    yes, no, unknown = [], [], []
    for ok, known, there, name in (
        (x.ok_vol, True, "объём, длинный хвост" if x.rejected else f"объём {x.vol_pct:.0f}%", "объём"),
        (x.ok_shelf, True, f"прокол: {level}", "прокол уровня"),
        (x.ok_taker, x.taker_buy is not None, f"{'покупок' if long else 'продаж'} {share:.0f}%", "покупки" if long else "продажи"),
        (x.ok_oi, x.oi_pct is not None, f"интерес {x.oi_pct or 0:+.1f}%", "интерес"),
        (x.ok_flush, x.oi_big_pct is not None, f"выбило {'лонги' if long else 'шорты'} {x.oi_big_pct or 0:+.1f}%", f"выбило {'лонги' if long else 'шорты'}"),
        (x.ok_funding, x.funding is not None, f"фандинг {x.funding or 0:+.3f}%", "фандинг"),
        (x.ok_rsi, True, f"RSI {x.rsi4h:.0f}", f"RSI {x.rsi4h:.0f}"),
        (x.ok_div, True, f"дивер на монете: {_div_text(x.div)}", "дивер на монете"),
        (x.ok_btc, True, f"дивер на BTC: {_div_text(x.btc_div)}", "дивер на BTC"),
        (x.confirmed, True, "свеча подтверждения", "" if x.pattern == ENGULFING else "свеча подтверждения"),
    ):
        if ok:
            yes.append(there)
        elif name:
            (no if known else unknown).append(name)
    return yes, no, unknown


def _card(x: Signal, tf: str) -> str:
    """One signal, one short message."""
    yes, no, unknown = _checks(x)
    lines, row = [], ""
    for item in yes:  # short ones side by side, long ones on their own line
        if row and len(row) + len(item) > 30:
            lines.append(row)
            row = ""
        row += ("  " if row else "") + "✅ " + item
    if row:
        lines.append(row)
    return (f"{_side(x)} {_link(x.symbol)} · <b>{tf}</b> · сила <b>{x.strength}/{CHECKS}</b>{' ⭐' if x.ok_div else ''}\n"
            f"{x.pattern}{', второй сигнал' if x.confirmed else ''}\n"
            f"Вход <code>{_px(x.entry)}</code>\n"
            f"Тейк <code>{_px(x.take)}</code> +{x.take_pct:.1f}%  Стоп <code>{_px(x.stop)}</code> −{x.stop_pct:.1f}%\n"
            + "\n".join(lines)
            + (f"\n⚠️ дивер на BTC против: {_div_text(tuple((tf, v, 0) for tf, v in x.btc_against))}" if x.btc_against else "")
            + (f"\n❌ {', '.join(no)}" if no else "") + (f"\n➖ нет данных: {', '.join(unknown)}" if unknown else ""))


def format_messages(res: Dict[str, Any], cfg: ScanConfig) -> List[str]:
    """The first message is the summary, then one message per signal, then the weak ones in one short list."""
    t = datetime.fromtimestamp(res["slot"] / 1000, tz=WARSAW).strftime("%d.%m %H:%M")
    test, sh = bool(res.get("test")), res.get("shapes")
    title_tf, line_tf, _ = TF_TEXT[cfg.tf_min]
    sig: List[Signal] = res["signals"]
    weak: List[Signal] = res.get("weak") or []
    head = ((f"🧪 <b>ТЕСТ СКАНЕРА | свеча закрылась {t}</b>\nУсловия ослаблены: только для проверки, не для входа\n" if test else
             f"{title_tf} | свеча закрылась {t}</b>\n")
            + f"Монет: {res['checked']}" + (f", не загрузилось: {res['failed']}" if res["failed"] else "") + f" | BTC за 4ч: {res['btc_pct']:+.2f}%\n")
    if test and sh:
        for name, title in (("доджи", "Доджи"), ("молот", "Молот"), ("перевёрнутый молот", "Перевёрнутый молот"), (ENGULFING, "Поглощение")):
            if sh.get(name):
                head += f"{title}: " + ", ".join(_link(x) for x in sh[name][:12]) + (f" и ещё {len(sh[name]) - 12}" if len(sh[name]) > 12 else "") + "\n"
    if not sig and not weak:
        return [head + "Сигналов нет."]
    cards, rest = sig[:MAX_CARDS], sig[MAX_CARDS: cfg.max_signals]
    out = [head + f"Сигналов: <b>{len(sig)}</b>" + (f", слабых: {len(weak)}" if weak else "") + "\nЭто подсказка, бот по ним не торгует."]
    out += [_card(x, line_tf) for x in cards]
    short = lambda x: f"{_side(x)} {_link(x.symbol)} <code>{_px(x.entry)}</code>"
    if rest:
        out.append("<b>Ещё сигналы</b>\n" + "\n".join(f"{short(x)} · сила {x.strength}/{CHECKS}" for x in rest))
    if weak and cfg.max_weak:
        out.append("🔸 <b>Слабые, сила 1</b>\n" + "\n".join(f"{short(x)} · {', '.join(_checks(x)[0])}" for x in weak[: cfg.max_weak]))
    return out


def _names(syms: List[str], limit: int = 12) -> str:
    txt = ", ".join(html.escape(s.removesuffix("USDT")) for s in syms[:limit])
    return txt + (f" и ещё {len(syms) - limit}" if len(syms) > limit else "")


def status_report(scanners: List["ReversalScanner"], send_errors: List[str], now_ms: int) -> str:
    """What the last scan of every timeframe did: delay, coins not loaded, patterns that were not sent and why."""
    out = ["🛠 <b>СКАНЕР: проверка</b>"]
    for sc in scanners:
        c = sc.cfg
        if not c.enabled:
            continue
        head = f"\n<b>{TF_TEXT[c.tf_min][1]}</b>"
        if not sc.is_on():
            out.append(head + ": выключен")
            continue
        r = json.loads(sc.journal.get_kv(sc.kv_report, "") or "null")
        slot = last_close(now_ms, c.tf_min)
        fail = sc.journal.get_kv(sc.kv_error, "") or ""
        lines = [head]
        if fail:
            lines.append("⚠️ " + html.escape(fail))
        if not r:
            lines.append("ещё не проверял после обновления")
        else:
            t = datetime.fromtimestamp(r["slot"] / 1000, tz=WARSAW).strftime("%d.%m %H:%M")
            sec = max(0, int((r["done"] - r["slot"]) / 1000))
            lines.append(f"свеча {t}, " + ("проверено вручную" if r["manual"] else f"готово через {sec} с после закрытия")
                         + f": монет {r['checked']}, сигналов {r['signals']}, слабых {r['weak']}")
            if r["slot"] < slot and now_ms - slot > 3 * 60_000 and sc.due_slot(now_ms) is not None:
                lines.append("⚠️ последняя свеча ещё не проверена")
            if r["errors"]:
                lines.append(f"⚠️ не загрузились: {_names(r['errors'])}")
            for key, what in (("no_taker", "покупок и продаж по рынку"), ("no_oi", "открытого интереса")):
                if r.get(key):
                    lines.append(f"• нет данных {what}: {_names(r[key])}")
            rej = r["rejected"]
            for key, why in (("take", f"цель меньше {c.min_take_pct:g}%"), ("noconf", "нет ни одного подтверждения"), ("wide", f"стоп дальше {c.max_stop_pct:g}%"), ("nodiv", "нет дивергенции"),
                             ("cut", "слабые, не поместились в сообщение"), ("trend", "поглощение против старшего тренда"), ("shadow", "тень не вышла за край большой свечи"), ("nobig", "нет большой свечи перед фигурой")):
                if rej.get(key):
                    lines.append(f"• {why}: {_names(rej[key])}")
        out.append("\n".join(lines))
    out.append("\n<b>Не дошли до Telegram:</b> " + ("нет" if not send_errors else "\n" + "\n".join(html.escape(x) for x in send_errors[-5:])))
    return "\n".join(out)[:4000]


def paper_stats(scanners: List["ReversalScanner"]) -> str:
    """How the signals of /skaner ended on paper, together and by timeframe."""
    done, still = [r for x in scanners for r in x.paper()[1]], sum(len(x.paper()[0]) for x in scanners)
    out = ["📊 <b>ИТОГИ СИГНАЛОВ</b>", "Сколько раз тейк сработал раньше стопа. Слабые сигналы не считаются.", ""]
    if not done:
        return "\n".join(out + [f"Закрытых сделок пока нет, открытых {still}."])
    out += [f"Все: <b>{PB.of_ten(done)}</b>", f"В среднем за сделку после комиссий: {PB.net(done):+.2f}%", f"Ещё открыто: {still}", "", PB.money_text(done), ""]
    return "\n".join(out + [f"{PB.TF_NAME[x.cfg.tf_min].capitalize()}: {PB.of_ten(x.paper()[1])}" for x in scanners])


def run_scheduler(scanners: List["ReversalScanner"], stop: threading.Event, every: float = 2.0) -> None:
    """Own clock, so a message never waits for the trading loop."""
    while not stop.is_set():
        for sc in scanners:
            sc.tick(int(time.time() * 1000))
        stop.wait(every)


# ---------------------------------------------------------------- background job
class ReversalScanner:
    shows_money = True  # its trade list ends with the paper deposit

    def __init__(self, cfg: ScanConfig, journal: Any, send_fn: Callable[[str], None], api: Any = None) -> None:
        self.cfg, self.journal, self.send_fn = cfg, journal, send_fn
        self.api = api
        sfx = "" if cfg.tf_min == 240 else f"_{cfg.tf_min}m"
        self.kv_on, self.kv_slot, self.kv_rules = KV_ON + sfx, KV_SLOT + sfx, KV_RULES + sfx
        self.kv_report, self.kv_error = "rev_report" + sfx, "rev_error" + sfx
        self.book = PB.PaperBook(journal, "rev_paper_open" + sfx, "rev_paper_done" + sfx)
        self._lock = threading.Lock()
        self._running = False
        self._fails: Dict[int, int] = {}
        self._next_try_ms = 0

    def is_on(self) -> bool:
        return self.cfg.enabled and str(self.journal.get_kv(self.kv_on, "1") or "1") == "1"

    def paper(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        since = lambda rows: [r for r in PB.current(rows) if r.get("t", 0) >= STATS_SINCE_MS]
        return since(self.book.open()), since(self.book.done())

    def only_div(self) -> bool:
        return only_div(self.journal, KV_ONLY_DIV, self.cfg.only_div)

    def set_only_div(self, on: bool) -> None:
        self.journal.set_kv(KV_ONLY_DIV, "1" if on else "0")

    def _rules(self) -> str:
        c = self.cfg
        return f"{c.big_body_atr:g}|{c.min_confirmations}|{c.min_take_pct:g}|{c.min_turnover_usd:g}|{c.min_body_pct:g}|{int(c.tail_rejection)}|{c.max_weak}|10 checks, cards, trend, hammer, last shadow, btc window by chart, retrace 20" + (f"|gap {c.max_gap}" if c.max_gap else "")

    def _mark_done(self, slot: int) -> None:
        self.journal.set_kv(self.kv_slot, str(slot))
        self.journal.set_kv(self.kv_rules, self._rules())

    def set_on(self, on: bool) -> None:
        self.journal.set_kv(self.kv_on, "1" if on else "0")

    def due_slot(self, now_ms: int) -> Optional[int]:
        """Close time of the candle to scan now, or None."""
        slot = last_close(now_ms, self.cfg.tf_min)
        if now_ms - slot < self.cfg.delay_sec * 1000 or now_ms < self._next_try_ms:
            return None
        if (self.journal.get_kv(self.kv_rules, "") or "") != self._rules():
            return slot
        last = int(self.journal.get_kv(self.kv_slot, "0") or "0")
        if last >= slot:
            return None
        stale_ms = min(90 * 60_000, self.cfg.tf_ms // 2) if self.cfg.tf_min <= 240 else (6 if self.cfg.tf_min == D_MIN else 24) * H1_MS
        if last and now_ms - slot > stale_ms:  # the bot was down: an old candle is not a fresh signal
            self.journal.set_kv(self.kv_slot, str(slot))
            return None
        return slot

    def tick(self, now_ms: int) -> bool:
        """Called from the main loop; starts a background thread when a scan is due. Never raises."""
        try:
            if self.cfg.enabled:
                self.book.tick(now_ms, lambda: self.api or BybitPublic(self.cfg.requests_per_sec))
            if not self.is_on():
                return False
            slot = self.due_slot(now_ms)
            return slot is not None and self._start(slot, manual=False)
        except Exception as exc:
            logger.warning("Reversal scanner tick failed (no trading impact): %s", exc)
            return False

    def run_now(self, test: bool = False) -> bool:
        """Manual run from Telegram for the last closed candle. False when a scan is already running.
        test: weak conditions and the names of all dojis / hammers of that candle, to compare them with a chart."""
        return self._start(last_close(int(time.time() * 1000), self.cfg.tf_min), manual=True, test=test)

    def _start(self, slot: int, manual: bool, test: bool = False) -> bool:
        with self._lock:
            if self._running:
                return False
            self._running = True
        try:
            threading.Thread(target=self._work, args=(slot, manual, test), name="reversal-scan", daemon=True).start()
        except Exception:
            self._running = False
            raise
        return True

    def _work(self, slot: int, manual: bool, test: bool = False) -> None:
        try:
            cfg = replace(self.cfg, big_body_atr=0.5, min_body_pct=0.0, min_confirmations=1, min_take_pct=0.3, max_signals=10, max_weak=0) if test else self.cfg
            res = scan(self.api or BybitPublic(self.cfg.requests_per_sec), slot, cfg, test=test)
            if not test and self.only_div():
                res["rejected"]["nodiv"] = [x.symbol for x in res["signals"] + res["weak"] if not (x.ok_div or x.ok_btc)]
                for key in ("signals", "weak"):
                    res[key] = [x for x in res[key] if x.ok_div or x.ok_btc]
            if not test and time.time() * 1000 - slot <= PAPER_FRESH_MS:
                self.book.add([PB.trade(x.symbol, 1 if x.side == "LONG" else -1, cfg.tf_min, x.pattern, slot, x.entry, x.take, x.stop)
                               for x in res["signals"][:cfg.max_signals]])
            new_rules = (self.journal.get_kv(self.kv_rules, "") or "") != self._rules()  # first run: show that it works
            if res["signals"] or res["weak"] or cfg.send_empty or manual or new_rules:
                for part in format_messages(res, cfg):
                    self.send_fn(part)
            if not test:
                self._mark_done(slot)
                rej = dict(res["rejected"], cut=[x.symbol for x in res["weak"][cfg.max_weak:]])
                self.journal.set_kv(self.kv_report, json.dumps({
                    "slot": slot, "done": int(time.time() * 1000), "manual": manual, "checked": res["checked"],
                    "signals": len(res["signals"]), "weak": len(res["weak"]), "errors": res["errors"], "rejected": rej,
                    "no_taker": res["no_taker"], "no_oi": res["no_oi"]}))
                self.journal.set_kv(self.kv_error, "")
            logger.info("Reversal scan %dm done: %d coins, %d signals", cfg.tf_min, res["checked"], len(res["signals"]))
        except Exception as exc:
            logger.warning("Reversal scan failed (no trading impact): %s", exc)
            n = self._fails[slot] = self._fails.get(slot, 0) + 1
            self._next_try_ms = int(time.time() * 1000) + (30_000 if n < 3 else 5 * 60_000)
            when = datetime.now(WARSAW).strftime("%d.%m %H:%M")
            self.journal.set_kv(self.kv_error, f"ошибка проверки {when}: {str(exc)[:150]}")
            if manual or n >= 3:
                if not manual:
                    self._mark_done(slot)
                self.send_fn(f"🔎 Сканер разворотов: не получилось проверить монеты ({html.escape(str(exc)[:150])}). На торговлю бота это не влияет.")
        finally:
            with self._lock:
                self._running = False
