"""Pattern scanner (information only): doji and hammer on 4h and day candles.
The day candles (2026-12-26, asked by the owner) use the 4h rules, they were not fitted for the day. Since 2026-12-27 a day
candle may also close outside the Bollinger band when one of the 3 candles to the left is big, and its shadow may be up to 20%.
Engulfing on day candles is off since 2026-12-26 (owner: only in the /pravila group), config "engulfing": true brings it back.

After every 4h close it checks all crypto USDT perpetuals on Bybit (public data, no keys) and sends one Telegram message
per signal: entry, take and stop. It never opens, closes or blocks trades: it has no access to the executor.

The rules were fitted on Bybit candles from 2021 to December 2026 (143 coins, each coin from the day it was listed):
    doji      4h  the tip is beyond the 5 candles to the left, Bollinger(20; 1.5) pierced and closed back, volume >= 1.2x,
                  BTC 4h close on the side of the trade against its EMA(20); stop behind the tip, take 0.75 of the stop
    hammer    4h  the tip is beyond the 10 candles to the left, Bollinger(20; 2.0) pierced and closed back, volume >= 1.5x,
                  BTC 4h close on the side of the trade against its EMA(20); take 1.0 ATR, stop 1.25 ATR
    engulfing 1d  the pair is beyond the 5 day candles to the left, body >= 0.6 ATR, BTC day close on the side of the trade
                  against its EMA(20); take 1.2 ATR, stop 1.5 ATR
No signal is sent 5 hours before and 1 hour after CPI / NFP / FOMC (the macro guard of the bot).
Every signal is followed on paper (15m candles, take and stop in one candle = stop), so the real result can be read (stats()).
"""
from __future__ import annotations

import html
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ai_trader_v2 import paper_book as PB
from ai_trader_v2 import pattern_rules as PR
from ai_trader_v2 import reversal_scanner as RS

logger = logging.getLogger(__name__)

H4_MIN, D_MIN = 240, 1440
H4_MS, DAY_MS = 4 * RS.H1_MS, 24 * RS.H1_MS
DOJI, HAMMER, ENGULF = "doji", "hammer", "engulf"
PATTERN_NAME = {DOJI: "Доджи", HAMMER: "Молот", ENGULF: "Поглощение"}
HAMMER_NAME = {1: "Молот", -1: "Перевёрнутый молот"}
TF_NAME = {H4_MIN: "4ч", D_MIN: "1 день"}
# History 2021-2026 on the same rules (news pause on): share of signals where take came before stop, number of signals.
HISTORY = {DOJI: (62.6, 1159), HAMMER: (61.0, 1046), ENGULF: (63.0, 1981)}
HISTORY_AGAINST = {DOJI: (55.6, 2577), HAMMER: (54.7, 2711), ENGULF: (58.1, 2245)}
DIV_FRAMES = RS.ALL_DIV  # doji and hammer: where the coin is checked for a divergence (a remark on the card)
MAX_DAY_SHADOW = 20.0   # % of price, day doji
RULES_SINCE_MS = 1_798_508_400_000  # owner, 2026-12-29: the rules, $400 on paper, counted from here
STALE_MS = 20 * 60_000  # the bot was down: an older candle is not a fresh signal
KV_ONLY_DIV = "pat_scan_only_div"
KV_ON, KV_SLOT, KV_OPEN, KV_DONE, KV_REPORT, KV_ERROR = (
    "pat_scan_on", "pat_scan_slot", "pat_scan_open", "pat_scan_done", "pat_scan_report", "pat_scan_error")


@dataclass(frozen=True)
class PatternConfig:
    enabled: bool = False
    min_turnover_usd: float = 1_000_000.0
    delay_sec: int = 5
    requests_per_sec: float = 25.0  # shared with the other scanners
    workers: int = 6
    take_pct: float = 0.0   # fixed take in % of the entry (owner, 2026-12-27: 1.2); 0 = the take of the rule
    only_div: bool = False  # only signals with a divergence tick (coin or BTC); the button in the group overrides it
    max_cards: int = 12
    engulfing: bool = False
    daily: bool = True      # doji and hammer on day candles too
    rules: bool = False     # only signals that pass pattern_rules.npz (owner, 2026-12-29)

    @staticmethod
    def from_cfg(cfg: Optional[Dict[str, Any]]) -> "PatternConfig":
        c, d = cfg or {}, PatternConfig()
        return PatternConfig(**{k: type(getattr(d, k))(c.get(k, getattr(d, k))) for k in d.__dataclass_fields__})


@dataclass(frozen=True)
class PatSignal:
    symbol: str
    side: int           # 1 long, -1 short
    pattern: str        # DOJI / HAMMER / ENGULF
    tf: int             # 240 / 1440
    entry: float
    take: float
    stop: float
    take_pct: float
    stop_pct: float
    left: int           # candles to the left the tip is beyond
    volume: float = 0.0  # volume against the average of 20 candles (0 = not used by the rule)
    btc_side: int = 0   # 1 BTC above EMA(20), -1 below, 0 unknown
    div: Optional[Tuple[Tuple[int, Tuple[str, ...]], ...]] = ()  # divergence on the coin: (timeframe, indicators); None = no candles
    btc_div: Optional[Dict[int, Tuple]] = field(default_factory=dict)  # the same for Bitcoin by direction (1 up, -1 down)
    own_take: bool = True  # False: the fixed take of the config


# ---------------------------------------------------------------- numbers (pure)
def ema_last(c: np.ndarray, n: int = 20) -> float:
    a, s = 2 / (n + 1), float(c[0])
    for x in c[1:]:
        s += a * (float(x) - s)
    return s


def btc_side(k: Optional[np.ndarray]) -> int:
    """1: the last closed BTC candle closed above its EMA(20), -1: below, 0: neither or too few candles."""
    if k is None or len(k) < 40:
        return 0
    last, e = float(k[-1, 4]), ema_last(k[:, 4], 20)
    return 1 if last > e else -1 if last < e else 0


def _bands(k: np.ndarray, mult: float) -> Tuple[float, float]:
    w = k[-20:, 4]
    m, s = float(w.mean()), float(w.std())  # population deviation, as in the fitting
    return m - mult * s, m + mult * s


def _beyond(k: np.ndarray, side: int, n: int) -> bool:
    """The tip of the last candle is beyond the extremes of the n candles before it."""
    return bool(k[-1, 3] < k[-1 - n:-1, 3].min()) if side > 0 else bool(k[-1, 2] > k[-1 - n:-1, 2].max())


def _big_left(k: np.ndarray, side: int) -> bool:
    """Day candles (owner, 2026-12-27): one of the 3 candles to the left is big (body >= 0.5 ATR and >= 2%) and the nearest
    big one goes against the trade: up before a short, down before a long."""
    atr = RS._atr(k)
    for i in (-2, -3, -4):
        body = float(k[i, 4] - k[i, 1])
        if abs(body) >= 0.5 * atr[i] and abs(body) / k[i, 1] * 100 >= 2.0:
            return body * side < 0
    return False


def _levels(symbol: str, side: int, pattern: str, tf: int, entry: float, take_pct: float, stop_pct: float, left: int,
            volume: float = 0.0, stop: Optional[float] = None, btc_side: int = 0) -> PatSignal:
    take = entry * (1 + side * take_pct / 100)
    stop = entry * (1 - side * stop_pct / 100) if stop is None else stop
    return PatSignal(symbol, side, pattern, tf, entry, take, stop, take_pct, stop_pct, left, volume, btc_side)


def find_doji(symbol: str, k: np.ndarray, btc: int = 0, tf: int = H4_MIN) -> Optional[PatSignal]:
    """Doji on the last closed 4h candle. btc: side of the BTC 4h close against its EMA(20) (label only)."""
    if len(k) < 45:
        return None
    o, h, l, c, v = (float(x) for x in k[-1, 1:6])
    rng, body = h - l, abs(c - o)
    atr = float(RS._atr(k)[-1])
    vsma = float(k[-21:-1, 5].mean())
    if rng <= 0 or atr <= 0 or body > 0.10 * rng or rng < 0.7 * atr or vsma <= 0 or v < 1.2 * vsma:
        return None
    up, lo = h - max(o, c), min(o, c) - l
    side = 0
    low, high = _bands(k, 1.5)
    if lo >= 0.5 * rng and _beyond(k, 1, 5) and l < low and (c > low or tf == D_MIN and _big_left(k, 1)):
        side = 1
    elif up >= 0.5 * rng and _beyond(k, -1, 5) and h > high and (c < high or tf == D_MIN and _big_left(k, -1)):
        side = -1
    if not side:
        return None
    stop = l * 0.9985 if side > 0 else h * 1.0015
    stop_pct = side * (1 - stop / c) * 100
    # day candles: a shadow up to 20% of the price (owner, 2026-12-27), 4h: as in the fitting
    if stop_pct < 0.45 or (max(up, lo) / c * 100 > MAX_DAY_SHADOW if tf == D_MIN else stop_pct > 18.0):
        return None
    return _levels(symbol, side, DOJI, tf, c, 0.75 * stop_pct, stop_pct, 5, v / vsma, stop=stop, btc_side=btc)


def find_hammer(symbol: str, k: np.ndarray, btc: int = 0, tf: int = H4_MIN) -> Optional[PatSignal]:
    """Hammer (long) / inverted hammer (short) on the last closed 4h candle."""
    if len(k) < 45:
        return None
    o, h, l, c, v = (float(x) for x in k[-1, 1:6])
    rng, body = h - l, abs(c - o)
    atr = float(RS._atr(k)[-1])
    vsma = float(k[-21:-1, 5].mean())
    if rng <= 0 or atr <= 0 or not 0.10 * rng < body <= 0.30 * rng or vsma <= 0 or v < 1.5 * vsma:
        return None
    up, lo = h - max(o, c), min(o, c) - l
    side = 0
    low, high = _bands(k, 2.0)
    if lo >= 2 * body and up <= 0.15 * rng and _beyond(k, 1, 10) and l < low and (c > low or tf == D_MIN and _big_left(k, 1)):
        side = 1
    elif up >= 2 * body and lo <= 0.15 * rng and _beyond(k, -1, 10) and h > high and (c < high or tf == D_MIN and _big_left(k, -1)):
        side = -1
    if not side:
        return None
    atr_pct = atr / c * 100
    if not 0.45 <= 1.25 * atr_pct <= 25.0:
        return None
    return _levels(symbol, side, HAMMER, tf, c, 1.0 * atr_pct, 1.25 * atr_pct, 10, v / vsma, btc_side=btc)


def find_engulf(symbol: str, k: np.ndarray, btc: int = 0) -> Optional[PatSignal]:
    """Engulfing on the last two closed day candles. btc: side of the BTC day close against its EMA(20) (label only)."""
    if len(k) < 40 or k[-1, 0] - k[-2, 0] != DAY_MS:
        return None
    po, ph, pl, pc = (float(x) for x in k[-2, 1:5])
    o, h, l, c = (float(x) for x in k[-1, 1:5])
    pbody, body, prng = pc - po, c - o, ph - pl
    atr = float(RS._atr(k)[-1])
    if prng <= 0 or atr <= 0 or abs(pbody) <= 0.10 * prng or abs(body) < 0.6 * atr:
        return None
    side = 1 if body > 0 else -1
    if pbody * side >= 0 or (c - po) * side < 0 or (o - pc) * side > 0.0005 * pc:
        return None
    before = k[-7:-2]  # the 5 candles to the left of the pair (the pair is k[-2] and k[-1])
    if side > 0 and min(pl, l) > before[:, 3].min():
        return None
    if side < 0 and max(ph, h) < before[:, 2].max():
        return None
    atr_pct = atr / c * 100
    if not 0.5 <= 1.5 * atr_pct <= 28.0:
        return None
    return _levels(symbol, side, ENGULF, D_MIN, c, 1.2 * atr_pct, 1.5 * atr_pct, 5, btc_side=btc)


# ---------------------------------------------------------------- one pass over the market
def due_frames(slot: int) -> List[int]:
    return [H4_MIN] + ([D_MIN] if slot % DAY_MS == 0 else [])


def closed(api: Any, symbol: str, tf: int, slot: int, limit: int = 200) -> Optional[np.ndarray]:
    k = api.klines(symbol, tf, slot, limit)
    return k if k is not None and len(k) and RS.close_time(k[-1, 0], tf) == RS.last_close(slot, tf) else None


def divergence(api: Any, x: PatSignal, slot: int, own: np.ndarray) -> Optional[Tuple[Tuple[int, Tuple[str, ...]], ...]]:
    """Fresh divergences of the coin on 15m, 1h and 4h, for a day pattern on the day too. own: candles of the pattern.
    Only a remark: a failure here never costs the signal. None: nothing found and some candles did not load."""
    out, lost = [], False
    for tf in DIV_FRAMES + ((D_MIN,) if x.tf == D_MIN else ()):
        try:
            k = own if tf == x.tf else closed(api, x.symbol, tf, slot)
            if k is None:  # right after the close the candle can be late
                time.sleep(getattr(api, "retry_wait", 0.0))
                k = closed(api, x.symbol, tf, slot)
            if k is None:
                lost = True
                continue
            # the newer point is inside the candle of the pattern, for a day candle within its last 16 candles of this chart
            since = max(float(own[-1, 0]), float(k[-RS.ALL_DIV_FRESH:][0, 0]))
            names = RS.find_divergence(k[-200:], x.side, since)[0]
            if names:
                out.append((tf, tuple(names)))
        except Exception as exc:
            logger.info("Pattern scan, divergence %s %s: %s", x.symbol, tf, exc)
            lost = True
    return None if lost and not out else tuple(out)


def scan(api: Any, slot: int, cfg: PatternConfig) -> Dict[str, Any]:
    """All signals of the candles that closed at `slot`."""
    due = [tf for tf in due_frames(slot) if tf != D_MIN or cfg.engulfing or cfg.daily]

    def need(symbol: str, tf: int) -> np.ndarray:
        k = closed(api, symbol, tf, slot)
        if k is None:  # a few seconds after the close the candle can be late
            time.sleep(getattr(api, "retry_wait", 0.0))
            k = closed(api, symbol, tf, slot)
        if k is None:
            raise RuntimeError("нет закрытой свечи BTC")
        return k

    btc_k = {tf: need("BTCUSDT", tf) for tf in due}
    btc = {tf: btc_side(k) for tf, k in btc_k.items()}
    try:
        btc_div: Optional[Dict[int, Tuple]] = RS.btc_divergence([(tf, (btc_k[tf] if tf in btc_k else need("BTCUSDT", tf))[-200:]) for tf in DIV_FRAMES])
    except Exception as exc:  # only a remark on the card
        logger.info("Pattern scan, BTC divergence: %s", exc)
        btc_div = None
    turn = api.turnovers()
    syms = [s for s in api.symbols() if turn.get(s, 0.0) >= cfg.min_turnover_usd]
    if not syms:
        raise RuntimeError("пустой список пар")
    missing: List[str] = []

    def one(s: str) -> List[PatSignal]:
        try:
            out: List[PatSignal] = []
            k4 = closed(api, s, H4_MIN, slot)
            if k4 is None:
                missing.append(s)
                return out
            for found in (find_doji(s, k4, btc[H4_MIN]), find_hammer(s, k4, btc[H4_MIN])):
                if found is not None:
                    out.append(replace(found, div=divergence(api, found, slot, k4), btc_div=btc_div))
            if D_MIN in due:
                kd = closed(api, s, D_MIN, slot)
                if kd is None:
                    time.sleep(getattr(api, "retry_wait", 0.0))
                    kd = closed(api, s, D_MIN, slot)
                for find in (find_doji, find_hammer) if cfg.daily and kd is not None else ():
                    found = find(s, kd, btc[D_MIN], D_MIN)
                    if found is not None:
                        out.append(replace(found, div=divergence(api, found, slot, kd), btc_div=btc_div))
                found = find_engulf(s, kd, btc[D_MIN]) if cfg.engulfing and kd is not None else None
                if found is not None:
                    out.append(found)
            return out
        except Exception as exc:
            logger.info("Pattern scan %s: %s", s, exc)
            missing.append(s)
            return []

    with ThreadPoolExecutor(max_workers=max(cfg.workers, 1), thread_name_prefix="pat-load") as pool:
        found = [x for r in pool.map(one, syms) for x in r]
        late = list(missing)
        if late:  # right after the close a candle can be a few seconds late
            missing.clear()
            time.sleep(getattr(api, "retry_wait", 0.0))
            found += [x for r in pool.map(one, late) for x in r]
    if len(missing) > len(syms) / 2:
        raise RuntimeError(f"не загрузилось {len(missing)} пар из {len(syms)}")
    if cfg.take_pct > 0:
        found = [replace(x, take=x.entry * (1 + x.side * cfg.take_pct / 100), take_pct=cfg.take_pct, own_take=False) for x in found]
    found.sort(key=lambda x: (0 if x.btc_side == x.side else 1, -turn.get(x.symbol, 0.0)))
    return {"slot": slot, "signals": found, "checked": len(syms) - len(missing), "errors": sorted(missing), "btc": btc}


# ---------------------------------------------------------------- text
def card(x: PatSignal) -> str:
    long = x.side > 0
    name = HAMMER_NAME[x.side] if x.pattern == HAMMER else PATTERN_NAME[x.pattern]
    tf = "4ч" if x.tf == H4_MIN else "1Д"
    lines = [f"{'🟢 ЛОНГ' if long else '🔴 ШОРТ'} {RS._link(x.symbol)} · <b>{TF_NAME[x.tf]}</b> · {name}",
             f"Вход <code>{RS._px(x.entry)}</code>",
             f"Тейк <code>{RS._px(x.take)}</code> +{x.take_pct:.1f}%  Стоп <code>{RS._px(x.stop)}</code> −{x.stop_pct:.1f}%"]
    if x.pattern == ENGULF:
        lines.append(f"✅ Пара {'ниже' if long else 'выше'} всех {x.left} дневных свечей слева")
    else:
        lines.append(f"✅ Тень {'ниже' if long else 'выше'} всех {x.left} {'свечей' if x.tf == H4_MIN else 'дневных свечей'} слева")
        lines.append(f"✅ Прокол Боллинджера и возврат внутрь (20; {1.5 if x.pattern == DOJI else 2.0:g})")
        lines.append(f"✅ Объём {x.volume:.1f}× от среднего")
    against = x.btc_side != 0 and x.btc_side != x.side
    if x.btc_side != 0:
        btc_pos = "выше" if x.btc_side > 0 else "ниже"
        if against:
            lines.append(f"⚠️ Против тренда BTC ({tf} {btc_pos} EMA 20 — разворот на {'лое' if long else 'хае'})")
        else:
            lines.append(f"✅ По тренду BTC ({tf} {btc_pos} EMA 20)")
    if x.pattern != ENGULF:
        lines.append("❔ Дивергенция монеты: не проверена, свечи не загрузились" if x.div is None else RS.div_block("монеты", x.div))
        lines.append(RS.btc_block(x.side, x.btc_div))
    if x.pattern != ENGULF:
        lines.append("✅ Новостей CPI/NFP/FOMC рядом нет")
    if x.pattern != ENGULF and x.tf == D_MIN:
        return "\n".join(lines)  # the history below is of the 4h candles
    wr, n = (HISTORY_AGAINST if against else HISTORY)[x.pattern]
    if x.own_take:  # the history was counted with the take of the rule
        lines.append(f"📊 История 2021–2026: {wr:g}% плюсов ({wr / 10:.1f} из 10), {n} сделок")
    return "\n".join(lines)


def messages(signals: List[PatSignal], cfg: PatternConfig) -> List[str]:
    out = [card(x) for x in signals[:cfg.max_cards]]
    rest = signals[cfg.max_cards:]
    if rest:
        out.append("<b>Ещё сигналы в эту же минуту</b>\n" + "\n".join(
            f"{'🟢 лонг' if x.side > 0 else '🔴 шорт'} {RS._link(x.symbol)} {PATTERN_NAME[x.pattern].lower()} "
            f"<code>{RS._px(x.entry)}</code> · тейк {RS._px(x.take)} · стоп {RS._px(x.stop)}" for x in rest))
    return out


# ---------------------------------------------------------------- background job
class PatternScanner:
    shows_money = True  # its trade list ends with the paper deposit

    def __init__(self, cfg: PatternConfig, journal: Any, send_fn: Callable[[str], None],
                 news_pause: Optional[Callable[[datetime], bool]] = None, api: Any = None,
                 linked: Optional[Callable[[], bool]] = None) -> None:
        self.cfg, self.journal, self.send_fn, self.news_pause, self.api = cfg, journal, send_fn, news_pause, api
        self.linked = linked  # is there a Telegram group for the signals; without one nothing is scanned
        self.book = PB.PaperBook(journal, KV_OPEN, KV_DONE)
        self.rules = PR.Rules() if cfg.rules else None
        self._lock = threading.Lock()
        self._running = False
        self._fails: Dict[int, int] = {}
        self._next_try_ms = 0

    def is_on(self) -> bool:
        return self.cfg.enabled and str(self.journal.get_kv(KV_ON, "1") or "1") == "1"

    def set_on(self, on: bool) -> None:
        self.journal.set_kv(KV_ON, "1" if on else "0")

    def only_div(self) -> bool:
        return RS.only_div(self.journal, KV_ONLY_DIV, self.cfg.only_div)

    def set_only_div(self, on: bool) -> None:
        self.journal.set_kv(KV_ONLY_DIV, "1" if on else "0")

    def _json(self, key: str, empty: Any) -> Any:
        try:
            return json.loads(self.journal.get_kv(key, "") or "null") or empty
        except ValueError:
            return empty

    def tick(self, now_ms: int) -> bool:
        """Called by the scanner clock; starts a background thread when a 4h candle has closed. Never raises."""
        try:
            if self.cfg.enabled:
                self.book.tick(now_ms, lambda: self.api or RS.BybitPublic(self.cfg.requests_per_sec))
            slot = now_ms // H4_MS * H4_MS
            if not self.is_on() or (self.linked and not self.linked()) or now_ms - slot < self.cfg.delay_sec * 1000 or now_ms < self._next_try_ms:
                return False
            if int(self.journal.get_kv(KV_SLOT, "0") or "0") >= slot:
                return False
            if now_ms - slot > STALE_MS:  # the bot was down: an old candle is not a fresh signal
                self.journal.set_kv(KV_SLOT, str(slot))
                return False
            with self._lock:
                if self._running:
                    return False
                self._running = True
            try:
                threading.Thread(target=self._work, args=(slot,), name="pattern-scan", daemon=True).start()
            except Exception:
                self._running = False
                raise
            return True
        except Exception as exc:
            logger.warning("Pattern scanner tick failed (no trading impact): %s", exc)
            return False

    def _work(self, slot: int) -> None:
        try:
            self.run(slot)
        except Exception as exc:
            logger.warning("Pattern scan failed (no trading impact): %s", exc)
            n = self._fails[slot] = self._fails.get(slot, 0) + 1
            self._next_try_ms = int(time.time() * 1000) + 30_000
            when = datetime.now(RS.WARSAW).strftime("%d.%m %H:%M")
            self.journal.set_kv(KV_ERROR, f"ошибка проверки {when}: {str(exc)[:150]}")
            if n >= 3:
                self.journal.set_kv(KV_SLOT, str(slot))
                self._fails.clear()
        finally:
            with self._lock:
                self._running = False

    def run(self, slot: int) -> List[PatSignal]:
        """One 4h close: update the paper trades, find signals, send them."""
        api = self.api or RS.BybitPublic(self.cfg.requests_per_sec)
        res = scan(api, slot, self.cfg)
        nodiv = self._drop_without_div(res)
        self._keep_rules(res, api, slot)
        paused = bool(self.news_pause and self.news_pause(datetime.fromtimestamp(slot / 1000, tz=timezone.utc)))
        fresh: List[PatSignal] = [] if paused else res["signals"]
        # state first: a restart in the middle must not send the same signals twice
        self.book.add([PB.trade(x.symbol, x.side, x.tf, PATTERN_NAME[x.pattern].lower(), slot, x.entry, x.take, x.stop, pat=x.pattern) for x in fresh])
        self.journal.set_kv(KV_SLOT, str(slot))
        for text in messages(fresh, self.cfg):
            self.send_fn(text)
        self.journal.set_kv(KV_REPORT, json.dumps({"slot": slot, "done": int(time.time() * 1000), "checked": res["checked"], "errors": res["errors"],
                                                   "signals": len(fresh), "nodiv": nodiv, "norules": len(res["norules"]), "paused": len(res["signals"]) if paused else 0}))
        self.journal.set_kv(KV_ERROR, "")
        logger.info("Pattern scan done: %d coins, %d signals", res["checked"], len(fresh))
        return fresh

    def run_now(self, now_ms: Optional[int] = None) -> bool:
        """Manual scan of the last closed 4h candle on demand (from the Telegram button)."""
        slot = (int(time.time() * 1000) if now_ms is None else now_ms) // H4_MS * H4_MS
        with self._lock:
            if self._running:
                return False
            self._running = True
        try:
            threading.Thread(target=self._work_manual, args=(slot,), name="pattern-scan-now", daemon=True).start()
        except Exception:
            self._running = False
            raise
        return True

    def _work_manual(self, slot: int) -> None:
        try:
            self.run_manual(slot)
        except Exception as exc:
            logger.warning("Manual pattern scan failed (no trading impact): %s", exc)
            when = datetime.now(RS.WARSAW).strftime("%d.%m %H:%M")
            err = f"ошибка проверки {when}: {str(exc)[:150]}"
            self.journal.set_kv(KV_ERROR, err)
            self.send_fn("⚠️ " + html.escape(err))
        finally:
            with self._lock:
                self._running = False

    def run_manual(self, slot: int) -> List[PatSignal]:
        """Scan `slot` on demand and always reply to the group (cards, news-pause note, or 0-signals summary)."""
        api = self.api or RS.BybitPublic(self.cfg.requests_per_sec)
        res = scan(api, slot, self.cfg)
        nodiv = self._drop_without_div(res)
        self._keep_rules(res, api, slot)
        paused = bool(self.news_pause and self.news_pause(datetime.fromtimestamp(slot / 1000, tz=timezone.utc)))
        fresh: List[PatSignal] = [] if paused else res["signals"]
        t = datetime.fromtimestamp(slot / 1000, tz=RS.WARSAW).strftime("%d.%m %H:%M")
        btc_dir = {1: "выше EMA 20", -1: "ниже EMA 20"}.get(res["btc"].get(H4_MIN, 0), "нет данных")
        if fresh:
            for text in messages(fresh, self.cfg):
                self.send_fn(text)
        elif paused:
            self.send_fn(f"🔎 <b>Проверка свечи {t}</b>\nМонет: {res['checked']} · BTC 4ч {btc_dir}\n"
                         f"⏸ Пауза на новости CPI/NFP/FOMC (пропущено сигналов: {len(res['signals'])}).")
        else:
            self.send_fn(f"🔎 <b>Проверка свечи {t}</b>\nМонет: {res['checked']} · BTC 4ч {btc_dir}\n"
                         "Сигналов по правилам на этой свече нет." + (f"\nБез дивергенции, не показаны: {RS._names(nodiv)}" if nodiv else ""))
        self.journal.set_kv(KV_REPORT, json.dumps({"slot": slot, "done": int(time.time() * 1000), "checked": res["checked"], "errors": res["errors"],
                                                   "signals": len(fresh), "nodiv": nodiv, "norules": len(res["norules"]), "paused": len(res["signals"]) if paused else 0}))
        self.journal.set_kv(KV_ERROR, "")
        logger.info("Manual pattern scan done: %d coins, %d signals", res["checked"], len(fresh))
        return fresh

    def _drop_without_div(self, res: Dict[str, Any]) -> List[str]:
        """Leaves only the signals with a divergence tick when the switch is on; returns the dropped coins."""
        if not self.only_div():
            return []
        keep = [x for x in res["signals"] if x.div or (x.btc_div or {}).get(x.side)]
        dropped = [x.symbol for x in res["signals"] if x not in keep]
        res["signals"] = keep
        return dropped

    def _keep_rules(self, res: Dict[str, Any], api: Any, slot: int) -> None:
        """Leaves only the signals that pass the rules. They were fitted on signals with a divergence, so without one
        a signal never passes, whatever the button says."""
        res["norules"] = []
        if self.rules is None or not res["signals"]:
            return
        need = lambda symbol, tf: closed(api, symbol, tf, slot)
        btc = {tf: need("BTCUSDT", tf) for tf in PR.BTC_FRAMES}
        if any(k is None for k in btc.values()):
            raise RuntimeError("нет закрытой свечи BTC")
        turn = api.turnovers()
        keep = []
        for x in res["signals"]:
            nd, bm, ba = len(x.div or ()), len((x.btc_div or {}).get(x.side, ())), len((x.btc_div or {}).get(-x.side, ()))
            try:
                own, m15, h1 = need(x.symbol, x.tf), need(x.symbol, 15), need(x.symbol, 60)
                ok = (nd or bm) and x.pattern in (DOJI, HAMMER) and self.rules.passes(PR.features(
                    x.side, x.tf, x.pattern == HAMMER, x.stop_pct, x.volume, turn.get(x.symbol, 0.0), slot, own, m15, h1, btc,
                    nd, bm, ba, ema_last))
            except Exception as exc:  # a coin whose candles did not load is not sent
                logger.info("Pattern scan, rules %s: %s", x.symbol, exc)
                ok = False
            if ok:
                keep.append(x)
            else:
                res["norules"].append(x.symbol)
        res["signals"] = keep

    # ---- texts for the buttons
    def status(self) -> str:
        r, err = self._json(KV_REPORT, {}), self.journal.get_kv(KV_ERROR, "") or ""
        out = ["<b>СИГНАЛЫ: ДОДЖИ, МОЛОТ</b>" + ("" if self.is_on() else ": выключен")]
        if self.rules is not None:
            out.append(f"Присылает только то, что прошло одно из {len(self.rules)} правил.")
        if err:
            out.append("⚠️ " + html.escape(err))
        if r:
            t = datetime.fromtimestamp(r["slot"] / 1000, tz=RS.WARSAW).strftime("%d.%m %H:%M")
            out.append(f"свеча {t}, готово через {max(0, (r['done'] - r['slot']) // 1000)} с: монет {r['checked']}, сигналов {r['signals']}")
            if r["paused"]:
                out.append(f"• пауза на новости, не отправлено: {r['paused']}")
            if r.get("norules"):
                out.append(f"• не прошли правила: {r['norules']}")
            if r.get("nodiv"):
                out.append(f"• нет дивергенции, не отправлены: {RS._names(r['nodiv'])}")
            if r["errors"]:
                out.append(f"⚠️ не загрузились: {RS._names(r['errors'])}")
        elif not err:
            out.append("ещё не проверял после обновления")
        return "\n".join(out)

    def paper(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        since = RULES_SINCE_MS if self.rules is not None else 0
        keep = lambda rows: [r for r in PB.current(rows) if r.get("t", since) >= since]
        return keep(self.book.open()), keep(self.book.done())

    def stats(self) -> str:
        """How the signals really ended: take before stop."""
        done, still = self.paper()[1], self.paper()[0]
        out = ["📊 <b>ИТОГИ СИГНАЛОВ</b>", "Сколько раз тейк сработал раньше стопа. Считается каждый присланный сигнал.", ""]
        new = [r for r in done if not self.cfg.take_pct or abs(r["tp"] - self.cfg.take_pct) < 0.01]
        old = [r for r in done if r not in new]
        if new:
            out += [f"Все: <b>{PB.of_ten(new)}</b>", f"В среднем за сделку после комиссий: {PB.net(new):+.2f}%", f"Ещё открыто: {len(still)}", ""]
            for pat in (DOJI, HAMMER, ENGULF):
                for tf in (H4_MIN, D_MIN):
                    rows = [r for r in new if r["pat"] == pat and r["tf"] == tf]
                    if rows or (pat != ENGULF and (tf == H4_MIN or self.cfg.daily)):
                        out.append(f"{PATTERN_NAME[pat]}, {PB.TF_NAME[tf]}: {PB.of_ten(rows)}")
        else:
            out.append(f"Закрытых сигналов пока нет, открытых {len(still)}.")
        money = ["", PB.money_text(done)]
        return "\n".join(out + (["", f"Раньше, с другим тейком: {PB.of_ten(old)}"] if old else []) + money)
