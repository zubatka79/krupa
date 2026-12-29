"""Rule scanner (information only): 11 fixed rules for doji, hammer and engulfing on 15m / 1h / 4h / day candles.

After every 15m close it checks all crypto USDT perpetuals on Bybit (public data, no keys) and sends one Telegram message
per signal: entry, take and stop from the config. It never opens, closes or blocks trades: it has no access to the executor.
The rules were fitted on Bybit candles from 2021 to December 2026 (take 2% before stop 5% in about 81% of the signals there);
since 2026-12-27 the owner uses take 1.2%, the rules were not fitted again.
Every signal is followed on paper, so the real result of the rules can be read later (stats()).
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

import numpy as np

from ai_trader_v2 import paper_book as PB
from ai_trader_v2 import reversal_scanner as RS
from ai_trader_v2.btc_rsi_filter import R3Config, btc_rsi_series

logger = logging.getLogger(__name__)

M15_MS = 900_000
D_MIN = 1440
TFS = (15, 60, 240, D_MIN)
TF_NAME = {15: "15 МИНУТ", 60: "1 ЧАС", 240: "4 ЧАСА", D_MIN: "ДЕНЬ"}
DIV_FRAMES = {15: (15, 60, 240), 60: (15, 60, 240), 240: (15, 60, 240), D_MIN: (15, 60, 240, D_MIN)}  # where the coin is checked for a divergence
DIV_NAME = {15: "15м", 60: "1ч", 240: "4ч", D_MIN: "день"}
RULE_NAME = {"Д1": "доджи", "Д2": "доджи", "Д3": "доджи", "Д4": "доджи", "М1": "перевёрнутый молот", "М2": "перевёрнутый молот",
             "М3": "молот", "П1": "поглощение", "П2": "поглощение", "П3": "поглощение", "П4": "поглощение"}
ORDER = ("Д1", "П1", "Д2", "П2", "П3", "М1", "Д3", "М2", "П4", "Д4", "М3")  # one coin, several rules at once: the first wins
BTC_CRASH_RSI = 30  # daily RSI of BTC below this is a crash: rule Д4 (15m longs) is silent then
LOW_FUNDING = 0.005  # % per 8 hours; the usual one is 0.01
GREEN, WHITE, RED = "green", "white", "red"
COLOR_TEXT = {GREEN: "🟢 <b>ЛУЧШЕ ОБЫЧНОГО</b>", WHITE: "⚪ <b>ОБЫЧНЫЙ</b>", RED: "🔴 <b>ЛУЧШЕ ПРОПУСТИТЬ</b>"}
FEE_PCT = 0.2      # both sides together
OLD_TAKE = 2.0     # trades saved before the take was written into them
WORSE = 0.0005     # the paper entry is 0.05% worse than the close
KV_ONLY_DIV = "rule_scan_only_div"
KV_ON, KV_SLOT, KV_OPEN, KV_DONE, KV_DAY, KV_REPORT, KV_ERROR = (
    "rule_scan_on", "rule_scan_slot", "rule_scan_open", "rule_scan_done", "rule_scan_day", "rule_scan_report", "rule_scan_error")


@dataclass(frozen=True)
class RuleConfig:
    enabled: bool = False
    take_pct: float = 2.0
    stop_pct: float = 5.0
    min_turnover_usd: float = 1_000_000.0
    delay_sec: int = 5
    requests_per_sec: float = 25.0  # shared with the other scanners
    workers: int = 6
    btc_hour: bool = True           # only signals in the direction BTC moved during the last hour
    day_limit: int = 5              # only a remark in the message, every signal is sent
    only_div: bool = False  # only signals with a divergence tick (coin or BTC); the button in the group overrides it
    max_cards: int = 10
    skip_coins: Tuple[str, ...] = ("ZROUSDT", "CATIUSDT", "JELLYJELLYUSDT", "KASUSDT")
    skip_rules: Tuple[str, ...] = ()  # rules switched off by name, for example "П1"

    @staticmethod
    def from_cfg(cfg: Optional[Dict[str, Any]]) -> "RuleConfig":
        c, d = cfg or {}, RuleConfig()
        return RuleConfig(**{k: type(getattr(d, k))(c.get(k, getattr(d, k))) for k in d.__dataclass_fields__})


@dataclass(frozen=True)
class RuleSignal:
    symbol: str
    side: int          # 1 long, -1 short
    rule: str
    tf: int
    price: float
    since: int         # open time of the first candle of the pattern
    div: Tuple[Tuple[int, Tuple[str, ...]], ...] = ()  # divergence on the coin: (timeframe, indicators)
    coins: int = 1     # how many coins gave a signal in the same direction at the same moment
    color: str = WHITE


# ---------------------------------------------------------------- numbers (pure)
def ema(c: np.ndarray, n: int) -> float:
    a, s = 2 / (n + 1), c[0]
    for x in c[1:]:
        s += a * (x - s)
    return float(s)


def last_rsi(k: Optional[np.ndarray]) -> float:
    return float(RS._rsi(k[:, 4])[-1]) if k is not None and len(k) >= 20 else float("nan")


def change(k15: np.ndarray, hours: int) -> float:
    """% move of the last closed 15m candle against the close `hours` ago."""
    n = hours * 4
    return float((k15[-1, 4] / k15[-1 - n, 4] - 1) * 100) if len(k15) > n and k15[-1, 0] - k15[-1 - n, 0] == n * M15_MS else float("nan")


def hourly_from_15m(k: np.ndarray) -> np.ndarray:
    """Full 1h candles built from 15m ones."""
    h = k[:, 0] // RS.H1_MS
    first = int(np.argmax(k[:, 0] % RS.H1_MS == 0))
    k, h = k[first:], h[first:]
    n = len(k) // 4 * 4
    if not n or not (h[:n:4] == h[3:n:4]).all():
        return np.empty((0, 6))
    b = k[:n].reshape(-1, 4, 6)
    return np.c_[b[:, 0, 0], b[:, 0, 1], b[:, :, 2].max(1), b[:, :, 3].min(1), b[:, 3, 4], b[:, :, 5].sum(1)]


def shape(k: np.ndarray, i: int, tf: int) -> Tuple[str, int]:
    """(kind, side) of candle i: 'doji' / 'hammer' beyond all candles to the left, 'engulf' at a fresh top / bottom."""
    o, h, l, c = k[i, 1:5]
    rng, body = h - l, abs(c - o)
    if rng <= 0:
        return "", 0
    left = 20 if tf < D_MIN else 5
    if i >= left:
        top, low = h > k[i - left:i, 2].max(), l < k[i - left:i, 3].min()
        if body <= 0.1 * rng:
            if top != low:
                return "doji", -1 if top else 1
            if top:
                return "doji", 0  # sticks out on both sides: both directions are checked
        elif body <= 0.2 * rng:
            up, lo = h - max(o, c), min(o, c) - l
            if top and up >= 2 * body and lo <= 0.15 * rng:
                return "hammer", -1
            if low and lo >= 2 * body and up <= 0.15 * rng:
                return "hammer", 1
    if i < 12:
        return "", 0
    po, ph, pl, pc = k[i - 1, 1:5]
    side = 1 if c > o else -1
    if ((pc - po) * side < 0 and abs(pc - po) > 0.1 * (ph - pl) and (c - po) * side >= 0 and (o - pc) * side <= 0.0005 * c
            and body >= 0.5 * RS._atr(k[:i + 1])[-2]):
        older = k[i - 11:i - 1]
        if (min(l, pl) <= older[:, 3].min()) if side > 0 else (max(h, ph) >= older[:, 2].max()):
            return "engulf", side
    return "", 0


def confirmed(k: np.ndarray) -> bool:
    """Shorts: the last candle is red, closed below the body of the one before it and did not go above the top."""
    a, b = k[-2], k[-1]
    return bool(b[4] < b[1] and b[4] < min(a[1], a[4]) and b[2] < max(a[2], k[-3, 2]))


def stoch_k(k: np.ndarray, i: int) -> float:
    w = k[max(0, i - 13):i + 1]
    lo, hi = w[:, 3].min(), w[:, 2].max()
    return float(100 * (k[i, 4] - lo) / (hi - lo + 1e-12))


def volume_ratio(k: np.ndarray, i: int) -> float:
    b = k[max(0, i - 20):i, 5]
    return float(k[i, 5] / b.mean()) if len(b) and b.mean() > 0 else float("nan")


@dataclass(frozen=True)
class Market:
    btc: Dict[int, float]      # hours -> % move of BTC
    rsi: Dict[int, float]      # timeframe -> RSI of BTC
    btc_above_ema200d: bool
    med4: float                # median % move of all coins in 4 / 24 hours
    med24: float


class Coin:
    """Candles of one coin; the less usual ones are loaded only when a rule asks for them."""

    def __init__(self, symbol: str, frames: Dict[int, np.ndarray], load: Callable[[str, int], Optional[np.ndarray]],
                 oi: Callable[[str, int], float]) -> None:
        self.symbol, self.frames, self._load, self._oi = symbol, frames, load, oi

    def k(self, tf: int) -> Optional[np.ndarray]:
        if tf not in self.frames:
            x = self._load(self.symbol, tf)
            self.frames[tf] = x if x is not None else np.empty((0, 6))
        return self.frames[tf] if len(self.frames[tf]) else None

    def move(self, hours: int) -> float:
        return change(self.frames[15], hours)

    def rsi(self, tf: int) -> float:
        return last_rsi(self.k(tf))

    def oi(self, hours: int) -> float:
        return self._oi(self.symbol, hours)

    def below_ema50d(self) -> bool:
        d = self.k(D_MIN)
        return d is not None and len(d) >= 20 and bool(d[-1, 4] <= ema(d[:, 4], 50))


# ---------------------------------------------------------------- the rules
def match(c: Coin, tf: int, m: Market) -> List[Tuple[str, int, int]]:
    """Rules met by the candle that has just closed: (rule, side, candles in the pattern)."""
    k = c.k(tf)
    if k is None or len(k) < 33:
        return []
    out: List[Tuple[str, int, int]] = []
    n = len(k) - 1
    kind, side = shape(k, n, tf)
    o, h, l, x = k[n, 1:5]
    short, long = side <= 0, side >= 0
    if kind == "doji" and short:
        if (tf == 240 and m.rsi[240] > 62 and m.rsi[D_MIN] <= 62 and not m.med4 > 1.0 and c.move(1) <= -0.2 and c.below_ema50d()):
            out.append(("Д1", -1, 1))
        if (tf == D_MIN and m.rsi[240] <= 69 and 2.2 < (h / x - 1) * 100 <= 6 and stoch_k(k, n) > 83 and not c.move(72) <= 2):
            out.append(("Д2", -1, 1))
    if kind == "doji" and long:
        if tf < D_MIN and m.btc[1] < -0.4 and m.med24 < -6 and c.oi(72) <= -4:
            out.append(("Д3", 1, 1))
        if (tf == 15 and not m.rsi[D_MIN] < BTC_CRASH_RSI and m.btc[4] < -0.8 and m.btc[168] < -5 and not m.med24 >= -0.8 and x <= k[max(0, n - 52):n - 2, 3].min() and c.rsi(240) < 45):
            out.append(("Д4", 1, 1))
    if kind == "hammer" and side < 0 and tf == 15:
        if (m.btc[24] > 2.5 and m.rsi[240] <= 60 and stoch_k(k, n) <= 82 and not volume_ratio(k, n - 1) > 2.8 and c.rsi(D_MIN) > 38):
            out.append(("М2", -1, 1))
    if kind == "hammer" and side > 0 and tf == D_MIN:
        if c.move(1) >= 0.2 and c.move(24) < 1 and volume_ratio(k, n) <= 1.2 and not m.med4 < -0.2:
            out.append(("М3", 1, 1))
    if kind == "engulf" and side < 0 and tf == 60:
        w = k[n - 19:n + 1, 4]
        if m.btc[24] > 0.8 and m.btc[720] > 3.5 and c.rsi(60) > 46 and w.std() > 0 and (x - w.mean()) / w.std() <= 0.2:
            out.append(("П2", -1, 1))
    if kind == "engulf" and side > 0:
        if tf == D_MIN and c.move(1) >= 0 and (min(o, x) - l) / (h - l) <= 0.1 and (x - min(l, k[n - 1, 3])) / x * 100 > 5 and c.oi(24) <= 5:
            out.append(("П3", 1, 1))
        if tf == 240 and m.rsi[60] >= 44 and not m.btc_above_ema200d and not m.btc[72] >= 3 and volume_ratio(k, n - 1) > 1.4:
            red = 0
            while red < 6 and k[n - 1 - red, 4] < k[n - 1 - red, 1]:
                red += 1
            if red <= 4:
                out.append(("П4", 1, 1))
    if confirmed(k):  # the pattern is one candle older, the last one confirms it
        kind, side = shape(k, n - 1, tf)
        if (kind == "hammer" and side < 0 and tf == 15 and c.move(24) <= -4 and c.move(72) > -8 and m.btc[168] <= 8 and not m.btc[4] <= -0.4):
            out.append(("М1", -1, 2))
        if (kind == "engulf" and side < 0 and tf in (60, 240) and c.move(24) <= -0.6 and m.btc[720] <= -3 and m.rsi[D_MIN] > 43 and not m.med24 > 0.6):
            out.append(("П1", -1, 2))
    return out


def color(coins: int, funding: Optional[float], r3: bool, div: bool, pullback: bool) -> str:
    """Green: five coins at once, or two with low funding. Red: not a single plus. History 2021-2026, take before stop:
    green 87%, white 81%, red 71% (break-even 74%). Unknown funding never makes a signal red."""
    low = funding is not None and funding < LOW_FUNDING
    if coins >= 5 or (coins >= 2 and low):
        return GREEN
    return RED if not (coins >= 2 or low or funding is None or r3 or div or pullback) else WHITE


def last_funding(api: Any, symbol: str, slot: int) -> Optional[float]:
    """The last settled funding, % per 8 hours. None: no data."""
    try:
        rows = api.get("/v5/market/funding/history", category="linear", symbol=symbol, endTime=slot, limit=2)["list"]
        rows = sorted((int(x["fundingRateTimestamp"]), float(x["fundingRate"])) for x in rows)
        hours = (rows[-1][0] - rows[-2][0]) / RS.H1_MS if len(rows) > 1 else 8.0
        return rows[-1][1] * 100 * 8 / min(max(hours, 1.0), 8.0)
    except Exception as exc:
        logger.info("Rule scan %s, funding: %s", symbol, exc)
        return None


# ---------------------------------------------------------------- one pass over the market
def due_frames(slot: int) -> List[int]:
    return [tf for tf in TFS if slot % (tf * 60_000) == 0]


def closed(api: Any, symbol: str, tf: int, slot: int, limit: int = 200) -> Optional[np.ndarray]:
    k = api.klines(symbol, tf, slot, limit)
    return k if k is not None and len(k) and RS.close_time(k[-1, 0], tf) == RS.last_close(slot, tf) else None


def scan(api: Any, slot: int, cfg: RuleConfig) -> Dict[str, Any]:
    """All signals of the candles that closed at `slot`."""
    due = due_frames(slot)

    def need(symbol: str, tf: int, limit: int) -> np.ndarray:
        k = closed(api, symbol, tf, slot, limit)
        if k is None:
            time.sleep(getattr(api, "retry_wait", 0.0))
            k = closed(api, symbol, tf, slot, limit)
        if k is None:
            raise RuntimeError("нет закрытой свечи BTC")
        return k

    btc = {tf: need("BTCUSDT", tf, 1000) for tf in TFS}
    b1 = btc[60]
    # the 30-day move is used by hourly and longer rules only
    month = float((btc[15][-1, 4] / b1[-721, 4] - 1) * 100) if len(b1) > 720 else float("nan")
    turn = api.turnovers()
    syms = [s for s in api.symbols() if turn.get(s, 0.0) >= cfg.min_turnover_usd]
    if not syms:
        raise RuntimeError("пустой список пар")
    hour = 60 in due

    def first(s: str) -> Optional[np.ndarray]:
        try:
            return closed(api, s, 15, slot, 1000 if hour else 300)
        except Exception as exc:
            logger.info("Rule scan %s: %s", s, exc)
            return None

    with ThreadPoolExecutor(max_workers=max(cfg.workers, 1), thread_name_prefix="rule-load") as pool:
        k15 = dict(zip(syms, pool.map(first, syms)))
        late = [s for s in syms if k15[s] is None]
        if late:
            time.sleep(getattr(api, "retry_wait", 0.0))
            k15.update(zip(late, pool.map(first, late)))
        missing = [s for s in syms if k15[s] is None]
        if len(missing) > len(syms) / 2:
            raise RuntimeError(f"не загрузилось {len(missing)} пар из {len(syms)}")
        med = {h: np.array([change(k, h) for k in k15.values() if k is not None]) for h in (4, 24)}
        median = {h: float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan") for h, v in med.items()}
        market = Market(
            btc={**{h: change(btc[15], h) for h in (1, 4, 24, 72, 168)}, 720: month}, rsi={tf: last_rsi(btc[tf]) for tf in (60, 240, D_MIN)},
            btc_above_ema200d=bool(btc[D_MIN][-1, 4] >= ema(btc[D_MIN][:, 4], 200)), med4=median[4], med24=median[24])

        def oi_move(s: str, hours: int) -> float:
            # five minutes back: this is how the rules were fitted, the newest value may not be published yet
            a, b = api.open_interest_at(s, [slot - hours * RS.H1_MS - 300_000, slot - 300_000])
            return (b / a - 1) * 100 if a and b is not None else float("nan")

        failed: List[str] = []

        def one(s: str) -> List[RuleSignal]:
            if k15[s] is None or s in cfg.skip_coins:
                return []
            try:
                frames = {15: k15[s]}
                if hour:
                    frames[60] = hourly_from_15m(k15[s])
                coin = Coin(s, frames, lambda sym, tf: closed(api, sym, tf, slot), oi_move)
                hits = [(r, sd, n, tf) for tf in due for r, sd, n in match(coin, tf, market) if r not in cfg.skip_rules]
                out = []
                for sd in (1, -1):
                    if cfg.btc_hour and not sd * market.btc[1] > 0:
                        continue
                    mine = sorted((x for x in hits if x[1] == sd), key=lambda x: ORDER.index(x[0]))
                    if not mine:
                        continue
                    r, _, n, tf = mine[0]
                    k = coin.k(tf)
                    since = float(k[-n - 1, 0])
                    div = []
                    for f in DIV_FRAMES[tf]:
                        z = coin.k(f)
                        if z is None:
                            continue
                        # on a longer timeframe the pattern is inside a candle that is still open: its last closed one counts
                        names = RS.find_divergence(z[-200:], sd, min(since, float(z[-1, 0])))[0]
                        if names:
                            div.append((f, tuple(names)))
                    out.append(RuleSignal(s, sd, r, tf, float(k15[s][-1, 4]), int(since), tuple(div)))
                return out
            except Exception as exc:
                logger.info("Rule scan %s: %s", s, exc)
                failed.append(s)
                return []

        found = [x for r in pool.map(one, syms) for x in r]
        count = {sd: len({x.symbol for x in found if x.side == sd}) for sd in (1, -1)}
        funding = dict(zip([x.symbol for x in found], pool.map(lambda x: last_funding(api, x.symbol, slot), found)))
    closes, limit = btc[15][:, 4], R3Config().threshold
    strong = float(btc_rsi_series(closes, R3Config().period)[-1])  # R3 of the trading bot: 14 hours of BTC momentum
    found = [replace(x, coins=count[x.side], color=color(count[x.side], funding[x.symbol], (strong if x.side > 0 else 100 - strong) > limit,
                                                         bool(x.div), x.side * (closes[-1] - closes[-2]) <= 0)) for x in found]
    found.sort(key=lambda x: ((GREEN, WHITE, RED).index(x.color), -turn.get(x.symbol, 0.0)))
    btc_div = RS.btc_divergence([(tf, btc[tf][-200:]) for tf in RS.ALL_DIV]) if found else {1: (), -1: ()}
    return {"slot": slot, "signals": found, "checked": len(syms) - len(missing), "errors": missing + failed, "k15": k15,
            "btc_div": btc_div, "market": market}


# ---------------------------------------------------------------- paper result
def follow(t: Dict[str, Any], k15: np.ndarray, cfg: RuleConfig, minutes: Any = None) -> Optional[Dict[str, Any]]:
    """Closed 15m candles after the entry: the finished trade, or None while it is open. What was touched first counts."""
    e, sd = t["entry"], t["side"]
    tp, sl = t.get("tp", OLD_TAKE), t.get("sl", cfg.stop_pct)  # as it was in the message
    take, stop = e * (1 + sd * tp / 100), e * (1 - sd * sl / 100)
    for x in k15[k15[:, 0] >= t["next"]]:
        hit = PB.first_touch(x, M15_MS, sd, take, stop, t.get("at"), minutes)
        t["next"] = int(x[0]) + M15_MS
        if hit:
            return {**{a: t[a] for a in ("s", "side", "rule", "tf", "t", "coins", "n")}, "color": t.get("color"), "entry": e, "tp": tp, "sl": sl, "win": int(hit == "take"), "end": t["next"]}
    return None


# ---------------------------------------------------------------- text
def _coins(n: int) -> str:
    return f"{n} {'монете' if n % 10 == 1 and n % 100 != 11 else 'монетах'}"


def card(x: RuleSignal, number: int, cfg: RuleConfig, btc_div: Dict[int, Tuple]) -> str:
    take, stop = x.price * (1 + x.side * cfg.take_pct / 100), x.price * (1 - x.side * cfg.stop_pct / 100)
    lines = [COLOR_TEXT[x.color],
             f"{'ЛОНГ ⬆️' if x.side > 0 else 'ШОРТ ⬇️'} {RS._link(x.symbol)} · <b>{TF_NAME[x.tf]}</b> · {RULE_NAME[x.rule]} ({x.rule})",
             f"Вход <code>{RS._px(x.price)}</code>",
             f"Тейк <code>{RS._px(take)}</code> ({cfg.take_pct:g}%)",
             f"Стоп <code>{RS._px(stop)}</code> ({cfg.stop_pct:g}%)",
             f"Сигнал на {_coins(x.coins)}, за день: {number}" + (f" (больше {cfg.day_limit} в день лучше не брать)" if number > cfg.day_limit else "")]
    return "\n".join(lines) + f"\n\n{RS.div_block('монеты', x.div)}\n\n{RS.btc_block(x.side, btc_div)}"


def messages(signals: List[Tuple[RuleSignal, int]], cfg: RuleConfig, btc_div: Dict[int, Tuple]) -> List[str]:
    out = [card(x, n, cfg, btc_div) for x, n in signals[:cfg.max_cards]]
    rest = signals[cfg.max_cards:]
    if rest:
        out.append("<b>Ещё сигналы в эту же минуту</b>\n" + "\n".join(
            f"{COLOR_TEXT[x.color][0]} {'лонг' if x.side > 0 else 'шорт'} {RS._link(x.symbol)} {TF_NAME[x.tf].lower()} <code>{RS._px(x.price)}</code>" for x, _ in rest))
    return out


def _of_ten(rows: List[Dict[str, Any]]) -> str:
    return f"{int(sum(r['win'] for r in rows) / len(rows) * 100) / 10:.1f} из 10, сделок {len(rows)}" if rows else "пока нет"


# ---------------------------------------------------------------- background job
class RuleScanner:
    shows_money = True      # its trade list ends with the paper deposit
    entry_worse = WORSE * 100  # the paper entry is already this much worse, %

    def __init__(self, cfg: RuleConfig, journal: Any, send_fn: Callable[[str], None], news_pause: Optional[Callable[[datetime], bool]] = None,
                 api: Any = None, linked: Optional[Callable[[], bool]] = None) -> None:
        self.cfg, self.journal, self.send_fn, self.news_pause, self.api = cfg, journal, send_fn, news_pause, api
        self.linked = linked  # is there a Telegram group for the signals; without one nothing is scanned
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
        """Called by the scanner clock; starts a background thread when a 15m candle has closed. Never raises."""
        try:
            slot = now_ms // M15_MS * M15_MS
            if not self.is_on() or (self.linked and not self.linked()) or now_ms - slot < self.cfg.delay_sec * 1000 or now_ms < self._next_try_ms:
                return False
            if int(self.journal.get_kv(KV_SLOT, "0") or "0") >= slot:
                return False
            if now_ms - slot > 8 * 60_000:  # the bot was down: an old candle is not a fresh signal
                self.journal.set_kv(KV_SLOT, str(slot))
                return False
            with self._lock:
                if self._running:
                    return False
                self._running = True
            try:
                threading.Thread(target=self._work, args=(slot,), name="rule-scan", daemon=True).start()
            except Exception:
                self._running = False
                raise
            return True
        except Exception as exc:
            logger.warning("Rule scanner tick failed (no trading impact): %s", exc)
            return False

    def _work(self, slot: int) -> None:
        try:
            self.run(slot)
        except Exception as exc:
            logger.warning("Rule scan failed (no trading impact): %s", exc)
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

    def run(self, slot: int) -> List[RuleSignal]:
        """One 15m close: update the paper trades, find signals, send them."""
        api = self.api or RS.BybitPublic(self.cfg.requests_per_sec)
        res = scan(api, slot, self.cfg)
        still = self._update_open(api, slot, res["k15"])
        nodiv = self._drop_without_div(res)
        paused = bool(self.news_pause and self.news_pause(datetime.fromtimestamp(slot / 1000, tz=timezone.utc)))
        busy = {t["s"] for t in still}
        fresh: List[RuleSignal] = []
        for x in [] if paused else sorted(res["signals"], key=lambda x: ORDER.index(x.rule)):
            if x.symbol not in busy:  # one open trade per coin
                busy.add(x.symbol)
                fresh.append(x)
        fresh.sort(key=lambda x: [y.symbol for y in res["signals"]].index(x.symbol))
        day = datetime.fromtimestamp(slot / 1000, tz=RS.WARSAW).strftime("%Y-%m-%d")
        seen = self._json(KV_DAY, {})
        number = seen.get("n", 0) if seen.get("day") == day else 0
        numbered = [(x, number + i + 1) for i, x in enumerate(fresh)]
        for x, i in numbered:
            still.append({"s": x.symbol, "side": x.side, "rule": x.rule, "tf": x.tf, "t": slot, "next": slot, "coins": x.coins, "color": x.color, "n": i,
                          "entry": x.price * (1 + x.side * WORSE), "tp": self.cfg.take_pct, "sl": self.cfg.stop_pct})
        # state first: a restart in the middle must not send the same signals twice
        self.journal.set_kv(KV_OPEN, json.dumps(still))
        self.journal.set_kv(KV_DAY, json.dumps({"day": day, "n": number + len(fresh)}))
        self.journal.set_kv(KV_SLOT, str(slot))
        for text in messages(numbered, self.cfg, res["btc_div"]):
            self.send_fn(text)
        self.journal.set_kv(KV_REPORT, json.dumps({"slot": slot, "done": int(time.time() * 1000), "checked": res["checked"], "errors": res["errors"],
                                                   "signals": len(fresh), "nodiv": nodiv, "paused": len(res["signals"]) if paused else 0}))
        self.journal.set_kv(KV_ERROR, "")
        logger.info("Rule scan done: %d coins, %d signals", res["checked"], len(fresh))
        return fresh

    def _drop_without_div(self, res: Dict[str, Any]) -> List[str]:
        """Leaves only the signals with a divergence tick when the switch is on; returns the dropped coins."""
        if not self.only_div():
            return []
        keep = [x for x in res["signals"] if x.div or (res["btc_div"] or {}).get(x.side)]
        dropped = [x.symbol for x in res["signals"] if x not in keep]
        res["signals"] = keep
        return dropped

    def _update_open(self, api: Any, slot: int, k15: Dict[str, Optional[np.ndarray]]) -> List[Dict[str, Any]]:
        PB.recount(self.journal, api, KV_DONE, KV_OPEN)  # the old trades, by the touch too
        still, done = [], self._json(KV_DONE, [])
        before = len(done)
        for t in self._json(KV_OPEN, []):
            try:
                k = k15.get(t["s"])
                if k is None or k[0, 0] > t["next"]:
                    k = api.klines(t["s"], 15, slot, 1000)
                r = follow(t, k, self.cfg, PB.minute_loader(api, t["s"])) if k is not None and len(k) else None
            except Exception as exc:
                logger.info("Rule scan, paper trade %s: %s", t["s"], exc)
                r = None
            if r is None:
                still.append(t)
            else:
                done.append(r)
        if len(done) != before:
            self.journal.set_kv(KV_DONE, json.dumps(done[-3000:]))
        return still

    # ---- texts for the buttons
    def status(self) -> str:
        r, err = self._json(KV_REPORT, {}), self.journal.get_kv(KV_ERROR, "") or ""
        out = ["<b>СИГНАЛЫ ПО ПРАВИЛАМ</b>" + ("" if self.is_on() else ": выключен")]
        if err:
            out.append("⚠️ " + html.escape(err))
        if r:
            t = datetime.fromtimestamp(r["slot"] / 1000, tz=RS.WARSAW).strftime("%d.%m %H:%M")
            out.append(f"свеча {t}, готово через {max(0, (r['done'] - r['slot']) // 1000)} с: монет {r['checked']}, сигналов {r['signals']}")
            if r["paused"]:
                out.append(f"• пауза на новости, не отправлено: {r['paused']}")
            if r.get("nodiv"):
                out.append(f"• нет дивергенции, не отправлены: {RS._names(r['nodiv'])}")
            if r["errors"]:
                out.append(f"⚠️ не загрузились: {RS._names(r['errors'])}")
        elif not err:
            out.append("ещё не проверял после обновления")
        return "\n".join(out)

    def paper(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Open and closed paper trades for the list."""
        full = lambda rows: [{"entry": 0.0, "tp": OLD_TAKE, "sl": self.cfg.stop_pct, **t} for t in rows]
        return full(PB.current(self._json(KV_OPEN, []))), full(PB.current(self._json(KV_DONE, [])))

    def stats(self) -> str:
        """How the signals really ended: take before stop."""
        every, still = PB.current(self._json(KV_DONE, [])), PB.current(self._json(KV_OPEN, []))
        done = [r for r in every if abs(r.get("tp", OLD_TAKE) - self.cfg.take_pct) < 0.01]
        old = [r for r in every if r not in done]
        before = ["", f"Раньше, с тейком {OLD_TAKE:g}%: {_of_ten(old)}"] if old else []
        out = ["📊 <b>ИТОГИ СИГНАЛОВ ПО ПРАВИЛАМ</b>", "Сколько раз тейк сработал раньше стопа. Считается каждый присланный сигнал.", ""]
        if not done:
            return "\n".join(out + [f"Закрытых сигналов пока нет, открытых {len(still)}."] + before)
        pick = lambda f: [r for r in done if f(r)]
        net = sum(self.cfg.take_pct - FEE_PCT if r["win"] else -self.cfg.stop_pct - FEE_PCT for r in done) / len(done)
        out += [f"Все: <b>{_of_ten(done)}</b>", f"В среднем за сделку после комиссий: {net:+.2f}%", f"Ещё открыто: {len(still)}", f"В ноль выходит при {(self.cfg.stop_pct + FEE_PCT) / (self.cfg.take_pct + self.cfg.stop_pct) * 10:.1f} из 10.", "",
                f"Первые {self.cfg.day_limit} за день: {_of_ten(pick(lambda r: r['n'] <= self.cfg.day_limit))}", "",
                f"🟢 Лучше обычного: {_of_ten(pick(lambda r: r.get('color') == GREEN))}", f"⚪ Обычные: {_of_ten(pick(lambda r: r.get('color') == WHITE))}",
                f"🔴 Лучше пропустить: {_of_ten(pick(lambda r: r.get('color') == RED))}", ""]
        for rule in sorted({r["rule"] for r in done}):
            out.append(f"{rule} {RULE_NAME[rule]}: {_of_ten(pick(lambda r: r['rule'] == rule))}")
        return "\n".join(out + before + ["", PB.money_text(self.paper()[1], self.entry_worse)])
