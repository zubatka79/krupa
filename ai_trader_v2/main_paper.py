"""The main bot on paper (owner, 30.12.2026 01:28): the entries the main bot and its own-coin rules find are also taken on
paper, with their own numbers: take 1.5%, stop 1.5%, the order book of the key bots with a 3x wall ahead and behind, the
Bitcoin RSI(9) 20-80 guard, $400, 10% of the deposit a trade, leverage 15, no limit on the number of trades, a pause of a
coin after its stop as on the main bot (72 hours, own rules without it). No access to the executor: nothing is opened on the exchange and the real trading is not changed."""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Tuple

from ai_trader_v2 import key_bot as KB
from ai_trader_v2 import binance_public as BP
from ai_trader_v2 import book_bot as BOOKS
from ai_trader_v2 import own_rules as OWN
from ai_trader_v2 import paper_book as PB
from ai_trader_v2 import reversal_scanner as RS

logger = logging.getLogger(__name__)

HOUR_WAIT_MS = 60 * 60_000  # in the queue an hourly signal waits one candle of its own, a 15m one three (45 minutes)
BOOK_COINS = ("AXISUSDT",)  # owner, 30.12 01:47: taken on the order book alone, no keys, both sides
# owner, 31.12 19:51: beside AXIS by the rules of the Binance bot (twice the money, shelf 5 within half a percent, wall 3, spare 1%).
# Its book, candles and price are those of Binance futures: on Bybit it trades a tenth of that and the book is nearly empty.
BINANCE_COINS = ("VELVETUSDT", "IOUSDT", "GMXUSDT")
BINANCE_LEFT = ("USELESSUSDT",)  # owner, 01.01.2027 01:48: taken out, no entries; a trade still open is followed to its end on Binance
NO_KEYS = BOOK_COINS + BINANCE_COINS + BINANCE_LEFT  # entered on the book alone: no breakeven, checked every WATCH_MS
BOOK_LOOK_MS = 60_000
WATCH_MS = 300_000           # owner, 30.12 02:58: the open trades of BOOK_COINS are checked this often, by the minute candles
RUSH_PCT, RUSH_MIN = 1.0, 15  # owner, 01.01.2027: BOOK_COINS do not chase a jump of more than 1% made in 15 minutes (2% at 07:33, 1% at 07:44)
BOOK_KEY = "OWN_BOOK"       # counted with the own coins: no 72h pause, closed by time after 72h
SHARE = 0.10   # of the deposit in one trade
BE = [1.0, 0.3]  # breakeven as on the main bot: at +1% the stop goes to +0.3%
SL_PAUSE_MS = 72 * 3_600_000  # as on the main bot: after a stop no new entry by the main keys on the coin (own rules: no pause)
OWN_MAX_MS = 72 * 3_600_000   # as on the main bot: an own-coin trade is closed by time
TIMES = 4.0    # BOOK_COINS: the shelf, owner 01.01.2027 02:20 (was 3)
BOOK_WALL = 3.0  # BOOK_COINS: the wall ahead blocks from 3 again, owner 01.01.2027 22:20, paper and live (3, 6 from 31.12 16:38, 5 from 01.01 09:17) ...
BOOK_BACK = 0.01  # ... and is looked for within 1% of the price (was half a percent)
SHELF = 5.0      # owner, 30.12 12:15: "5-5" for every coin but BOOK_COINS (they stay 3-3); the shelf behind was 7 from 11:43
WALL = 3.0       # and the wall ahead that blocks; 3 since 30.12 14:31 ("5-3"), the shelf stays 5
MORE = 2.0       # owner, 30.12 13:02: twice the money on the trade's side again; not on BOOK_COINS (AXIS)
BACK = KB.BOOK_BAND  # the shelf behind is looked for within half a percent again; owner, 30.12 18:38 (1% from 12:34)
VARIANT = KB.Variant(KB.PACKS_FILE, "mp_on", "mp_slot", "mp_open", "mp_done", "mp_report", "mp_error",
                     "Основной бот на бумаге", "📄", leverage=15, book_filter=True, wall_times=3.0)

Signal = Tuple[str, int, int, str]  # coin, side 1 / -1, candle minutes, key


def raw_signals(evals: List[Any]) -> List[Signal]:
    """Owner, 30.12 03:15: what the main bot's keys gave, with none of the trading bot's filters (BTC regime, R3, hours,
    funding and the rest) and switched-off keys too. The paper book's own rules still apply."""
    return [(str(ev.symbol), 1 if ev.raw_signal == "LONG" else -1, 15, str(ev.key)) for ev in evals if getattr(ev, "raw_signal", None)]


# owner, 30.12 11:44: "delete this DOT from the statistics and from the trades" (the short of 30.12, stopped):
# (coin, from ms, to ms) of the signal, 30.12 00:00 - 11:45 Warsaw
REMOVED = (("DOTUSDT", 1_798_585_200_000, 1_798_627_500_000),)

# owner, 30.12 11:55: (coin, from ms, to ms) of the exit counted again without breakeven: 30.12 05:20 - 05:35 Warsaw
RECOUNT = ("AXISUSDT", 1_798_604_400_000, 1_798_605_300_000)
# owner, 01.01.2027 02:21: the last two stops of AXIS entered before this minute leave the statistics, once; kept in the journal under KV_STOPS
STOPS_OUT = ("AXISUSDT", 1_798_766_460_000, 2)
KV_STOPS = "mp_stops_out_0101"


class TwoMarkets:
    """Bybit for everything, Binance futures for BINANCE_COINS."""

    def __init__(self, bybit: Any, binance: Any) -> None:
        self.bybit, self.binance = bybit, binance

    def _of(self, symbol: Any) -> Any:
        return self.binance if symbol in BINANCE_COINS + BINANCE_LEFT else self.bybit

    def get(self, path: str, **params: Any) -> Any:
        return self._of(params.get("symbol")).get(path, **params)

    def klines(self, symbol: str, *args: Any, **kw: Any) -> Any:
        return self._of(symbol).klines(symbol, *args, **kw)

    def prices(self) -> Dict[str, float]:
        out = {s: p for s, p in self.bybit.prices().items() if s not in BINANCE_COINS + BINANCE_LEFT}
        try:
            theirs = self.binance.prices()
            out.update({s: theirs[s] for s in BINANCE_COINS + BINANCE_LEFT if theirs.get(s)})
        except Exception as exc:
            logger.info("Main paper prices of Binance: %s", exc)
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self.bybit, name)


class MainPaper(KB.KeyBot):
    live: Any = None  # axis_live.AxisLive, set by the runner on a real Bybit account
    removed = frozenset(BINANCE_LEFT)  # out of the lists, the statistics and the deposit too (owner, 01:49). It has the coins of the main bot, NEAR too: the list of the key bots is not for it

    def __init__(self, cfg: KB.KeyConfig, journal: Any, send_fn: Any, news_pause: Any = None, api: Any = None,
                 candles: Any = None) -> None:
        api = api or TwoMarkets(RS.BybitPublic(cfg.requests_per_sec), BP.BinancePublic())
        super().__init__(cfg, journal, send_fn, news_pause=news_pause, api=api, variant=VARIANT, candles=candles)
        self._feeding = threading.Lock()
        self._book_at = 0
        self._book_busy = False
        self._watched = 0
        self._looks: Dict[str, Tuple[int, int, int]] = {}  # coin: (side, looks in a row with the spare way clear, the last look)
        try:
            self.drop_removed()
            self.drop_breakeven()
        except Exception as exc:
            logger.warning("Main paper: the removed trades stayed (no trading impact): %s", exc)

    def tick(self, now_ms: int) -> bool:
        """The queue and the open trades as on the key bots; once a minute also the books of BOOK_COINS. Never raises."""
        done = super().tick(now_ms)
        try:
            if self.cfg.enabled and not self._book_busy and now_ms - self._book_at >= BOOK_LOOK_MS:
                self._book_busy, self._book_at = True, now_ms
                threading.Thread(target=self._book_safe, args=(now_ms,), name="main-paper-book", daemon=True).start()
        except Exception as exc:
            logger.warning("Main paper book look failed (no trading impact): %s", exc)
        return done

    def _book_safe(self, now_ms: int) -> None:
        try:
            if now_ms // WATCH_MS > self._watched:
                self.watch_open(now_ms)
                self._watched = now_ms // WATCH_MS
            self.recount_without_breakeven(now_ms)
            self.drop_last_stops()
            if self.live is not None:
                self.live.check_limit()
            if self.is_on():
                self.look_books(now_ms)
                self.look_binance(now_ms)
        except Exception as exc:
            logger.warning("Main paper book look failed (no trading impact): %s", exc)
        finally:
            self._book_busy = False

    def watch_open(self, now_ms: int) -> None:
        """Owner, 30.12 02:57: the open trades of BOOK_COINS are checked every 5 minutes (WATCH_MS), by the touch on the closed 1m candles. A trade
        that touched nothing stays as it is, the 15m pass goes on with it."""
        if not any(t["s"] in NO_KEYS for t in self.book.open()):
            return
        api = self.api or RS.BybitPublic(self.cfg.requests_per_sec)
        end = now_ms // 60_000 * 60_000
        with self.book._busy:
            closed = []
            for t in self.book.open():
                if t["s"] not in NO_KEYS or end <= t["next"]:
                    continue
                k = api.klines(t["s"], 1, end, int(min((end - t["next"]) // 60_000 + 1, 1000)))
                if k is None or not len(k) or k[0, 0] > max(t["next"], t.get("at", 0)) + 60_000:
                    continue  # the minutes do not reach back that far: the 15m pass decides
                row = PB.follow(dict(t), k, 60_000, PB.minute_loader(api, t["s"]))
                if row is not None:
                    closed.append((self.book._key(t), row))
            if not closed:
                return
            keys = [key for key, _row in closed]
            with self.book._lock:
                done = self.book.done() + [row for _key, row in closed]
                self.journal.set_kv(self.book.kv_done, json.dumps(done[-self.book.keep:]))
                self.journal.set_kv(self.book.kv_open, json.dumps([t for t in self.book.open() if self.book._key(t) not in keys]))

    def drop_breakeven(self) -> None:
        """Owner, 30.12 11:54: no breakeven on BOOK_COINS (AXIS), for the trades already open too."""
        with self.book._lock:
            rows = self.book.open()
            left = [{a: b for a, b in t.items() if a not in ("be", "armed")} if t["s"] in BOOK_COINS else t for t in rows]
            if left != rows:
                self.journal.set_kv(self.book.kv_open, json.dumps(left))

    def recount_without_breakeven(self, now_ms: int) -> None:
        """Owner, 30.12 11:55: the AXIS long that left at breakeven at 05:26 is counted again as if it had none. The result is
        what the candles show (take or stop, whichever was touched first), and the row says it was counted again."""
        due = lambda t: t["s"] == RECOUNT[0] and bool(t.get("be_out")) and RECOUNT[1] <= t.get("end", 0) < RECOUNT[2]
        old = [t for t in self.book.done() if due(t)]
        if not old:
            return
        api = self.api or RS.BybitPublic(self.cfg.requests_per_sec)
        slot = now_ms // KB.M15_MS * KB.M15_MS
        fresh = {}
        for t in old:
            row = {a: b for a, b in t.items() if a not in ("be", "armed", "be_out", "win", "end")}
            row.update(next=t["t"], tp=round(t["side"] * (t["take"] / t["entry"] - 1) * 100, 3),
                       sl=round(t["side"] * (1 - t["stop"] / t["entry"]) * 100, 3))
            k = api.klines(t["s"], 15, slot, int((slot - t["t"]) // KB.M15_MS + 2))
            got = PB.follow(row, k, KB.M15_MS, PB.minute_loader(api, t["s"])) if k is not None and len(k) else None
            if got:
                fresh[self.book._key(t)] = {**got, "recounted": True}
        with self.book._lock:
            rows = [fresh.get(self.book._key(t), t) if due(t) else t for t in self.book.done()]
            self.journal.set_kv(self.book.kv_done, json.dumps(rows))

    def drop_last_stops(self) -> None:
        """STOPS_OUT, done once. While a trade entered before that minute is still open it waits: that one may be the last stop."""
        if self.journal.get_kv(KV_STOPS, ""):
            return
        sym, until, count = STOPS_OUT
        due = lambda t: t["s"] == sym and (t.get("at") or t["t"]) < until
        with self.book._busy, self.book._lock:
            if any(due(t) for t in self.book.open()):
                return
            rows = self.book.done()
            out = sorted((t for t in rows if due(t) and not t["win"]), key=lambda t: t["end"])[-count:]
            self.journal.set_kv(KV_STOPS, json.dumps(out))
            if out:
                self.journal.set_kv(self.book.kv_done, json.dumps([t for t in rows if t not in out]))

    def drop_removed(self) -> None:
        """Takes the trades the owner had removed (REMOVED) out of the lists, and so out of the statistics and the money."""
        with self.book._lock:
            for name, rows in ((self.book.kv_done, self.book.done()), (self.book.kv_open, self.book.open())):
                left = [t for t in rows if not any(t["s"] == s and a <= t["t"] < b for s, a, b in REMOVED)]
                if len(left) != len(rows):
                    self.journal.set_kv(name, json.dumps(left))

    def book_of(self, api: Any, symbol: str, side: int = 0):
        """Owner, 30.12 12:16: no wall all the way to the take, not only within half a percent."""
        return KB.book_lean(api, symbol, self.cfg.take_pct / 100, side, self.back_of(symbol))

    rests = True

    def back_of(self, symbol: str) -> float:
        return BOOK_BACK if symbol in BOOK_COINS else 0.0  # 0 = BOOK_BAND

    def more_of(self, symbol: str) -> float:
        return 0.0 if symbol in BOOK_COINS else MORE

    def shelf_of(self, symbol: str) -> float:
        return TIMES if symbol in BOOK_COINS else SHELF

    def wall_of(self, symbol: str) -> float:
        return BOOK_WALL if symbol in BOOK_COINS else WALL

    # owner, 31.12 14:05: the spare entry of AXIS. The take of 1.5% comes first; only when SPARE_LOOKS looks in a row (one a minute)
    # find the way to it walled and the way to SPARE_TAKE clear, on one side, the trade is taken with SPARE_TAKE. The stop is the same.
    SPARE_TAKE, SPARE_LOOKS, SPARE_GAP_MS = 1.0, 3, 150_000

    def _spare(self, api: Any, sym: str, side: int, now_ms: int) -> bool:
        """One more look at which 1.5% is closed: is it time for the spare entry?"""
        lean, _price, walls, _reach = KB.book_lean(api, sym, self.SPARE_TAKE / 100, side, self.back_of(sym))
        if KB.book_blocks(side, lean, walls, self.wall_of(sym), self.shelf_of(sym), self.more_of(sym)):
            self._looks.pop(sym, None)
            return False
        was_side, count, last = self._looks.get(sym, (0, 0, 0))
        count = count + 1 if was_side == side and now_ms - last <= self.SPARE_GAP_MS else 1
        self._looks[sym] = (side, count, now_ms)
        return count >= self.SPARE_LOOKS

    @staticmethod
    def _rushed(api: Any, sym: str, side: int, price: float, now_ms: int) -> bool:
        """The price has already run more than RUSH_PCT to the side of the trade in the last RUSH_MIN minutes."""
        k = api.klines(sym, 1, now_ms // 60_000 * 60_000 - RUSH_MIN * 60_000, 1)
        return k is None or not len(k) or side * (price / float(k[-1, 4]) - 1) * 100 > RUSH_PCT

    def look_books(self, now_ms: int) -> None:
        """A coin without keys: entered to the side its book leans to, once the shelf stands and the way is clear."""
        api = self.api or RS.BybitPublic(self.cfg.requests_per_sec)
        slot = now_ms // KB.M15_MS * KB.M15_MS
        for sym in BOOK_COINS:
            if KB.resting(sym, now_ms):
                self._looks.pop(sym, None)
                continue
            with self._feeding:
                mine = [t for t in self.book.open() + self.book.done() if t["s"] == sym]
                if any(t["s"] == sym for t in self.book.open()) or any(t["t"] == slot for t in mine):
                    self._looks.pop(sym, None)
                    continue
                # no ban after a stop: owner, 31.12 10:22 (it was 4 hours)
                lean, price, walls, _reach = self.book_of(api, sym)
                side = 1 if lean > 0 else -1
                if self._rushed(api, sym, side, price, now_ms):
                    self._looks.pop(sym, None)
                    continue
                if not KB.book_blocks(side, lean, walls, self.wall_of(sym), self.shelf_of(sym), self.more_of(sym)):
                    self._looks.pop(sym, None)
                    self.take([(sym, side, 15, BOOK_KEY)], slot)
                elif self._spare(api, sym, side, now_ms):
                    self.take([(sym, side, 15, BOOK_KEY)], slot, self.SPARE_TAKE)

    def _binance_book(self, api: Any, sym: str, take_pct: float) -> Optional[Tuple[int, float, float]]:
        """(side, price, lean) when the book allows this take by the rules of the Binance bot, else None."""
        book, rules = BOOKS.BookBot._one(api, sym), BOOKS.BinanceBot
        return BOOKS.judge(book, take_pct, rules.shelf, rules.wall, rules.more, rules.back) if book else None

    def look_binance(self, now_ms: int) -> None:
        api = self.api or RS.BybitPublic(self.cfg.requests_per_sec)
        slot = now_ms // KB.M15_MS * KB.M15_MS
        for sym in BINANCE_COINS:
            with self._feeding:
                open_ = self.book.open()
                if any(t["s"] == sym for t in open_) or any(t["s"] == sym and t["t"] == slot for t in self.book.done()):
                    self._looks.pop(sym, None)
                    continue
                got = self._binance_book(api, sym, self.cfg.take_pct)
                if got:
                    self._looks.pop(sym, None)
                    self.take([(sym, got[0], 15, BOOK_KEY)], slot)
                    continue
                got = self._binance_book(api, sym, self.SPARE_TAKE)
                if not got:
                    self._looks.pop(sym, None)
                    continue
                side, count, last = self._looks.get(sym, (0, 0, 0))
                count = count + 1 if side == got[0] and now_ms - last <= self.SPARE_GAP_MS else 1
                self._looks[sym] = (got[0], count, now_ms)
                if count >= self.SPARE_LOOKS:
                    self.take([(sym, got[0], 15, BOOK_KEY)], slot, self.SPARE_TAKE)

    def feed(self, signals: List[Signal], slot: int) -> None:
        """The signals of one candle close, looked at in a thread of its own. Never raises: the real trading goes on."""
        try:
            if signals and self.cfg.enabled and self.is_on():
                threading.Thread(target=self._feed_safe, args=(list(signals), slot), name="main-paper", daemon=True).start()
        except Exception as exc:
            logger.warning("Main paper feed failed (no trading impact): %s", exc)

    def feed_off(self, strategies: List[Any], bar_close_ms: int, history: Callable[[str, str], Any]) -> None:
        """The own-coin rules that are switched off for real trading still give their entries to the paper book. Never raises."""
        try:
            due = [st for st in strategies if bar_close_ms % (st.tf_min * 60_000) == 0]
            if due and self.cfg.enabled and self.is_on():
                threading.Thread(target=self._off_safe, args=(due, bar_close_ms, history), name="main-paper-off", daemon=True).start()
        except Exception as exc:
            logger.warning("Main paper feed failed (no trading impact): %s", exc)

    def _off_safe(self, strategies: List[Any], bar_close_ms: int, history: Callable[[str, str], Any]) -> None:
        signals: List[Signal] = []
        btc: Dict[str, Any] = {}
        for st in strategies:
            try:
                iv = "60" if st.tf_min == 60 else "15"
                if iv not in btc:
                    btc[iv] = history(KB.BTC, iv)
                hit = OWN.last_closed_signal(st, history(st.symbol, iv), btc[iv], bar_close_ms + 1000)
                if hit and int(hit[0]) + st.tf_min * 60_000 == bar_close_ms:
                    signals.append((st.symbol, 1 if st.side == "LONG" else -1, st.tf_min, str(st.key)))
            except Exception as exc:
                logger.info("Main paper %s: %s", st.symbol, exc)
        if signals:
            self._feed_safe(signals, bar_close_ms)

    def _feed_safe(self, signals: List[Signal], slot: int) -> None:
        try:
            with self._feeding:
                self.take(signals, slot)
        except Exception as exc:
            logger.warning("Main paper failed (no trading impact): %s", exc)

    def take(self, signals: List[Signal], slot: int, spare: float = 0.0) -> List[Dict[str, Any]]:
        """spare: the smaller take of the spare entry, in %; such a trade is taken now or not at all, it never waits in the queue."""
        take_pct = spare or self.cfg.take_pct
        if self.news_pause and self.news_pause(datetime.fromtimestamp(slot / 1000, tz=timezone.utc)):
            return []
        api = self.api or RS.BybitPublic(self.cfg.requests_per_sec)
        k = self.candles.get(api, KB.BTC, 15, slot, KB.WINDOW)
        k = k[k[:, 0] + KB.M15_MS <= slot]
        if not len(k) or k[-1, 0] != slot - KB.M15_MS:
            raise RuntimeError("нет закрытой свечи BTC 15 минут")
        no_long, no_short = KB.guard_blocks(k[:, 4])
        busy = {t["s"] for t in self.book.open()} | {t["s"] for t in self.queue()}
        paused = {t["s"] for t in self.book.done() if not t["win"] and not t.get("manual") and slot - t["end"] < SL_PAUSE_MS}
        found: List[Dict[str, Any]] = []
        for sym, side, tf, key in signals:
            if sym in busy or (sym in paused and not OWN.is_own_key(key)) or (no_long if side > 0 else no_short):
                continue
            if sym in BINANCE_COINS + BINANCE_LEFT:
                got = self._binance_book(api, sym, take_pct)  # read again at the entry; it never waits in the queue
                if key == BOOK_KEY and got and got[0] == side:
                    busy.add(sym)
                    found.append(PB.trade(sym, side, tf, KB.NAME, slot, got[1], got[1] * (1 + side * take_pct / 100),
                                          got[1] * (1 - side * self.cfg.stop_pct / 100), key=key, be=None, ob=round(got[2], 3), at=int(time.time() * 1000)))
                continue
            if KB.jumpy_now(api, sym):
                continue
            try:
                lean, price, walls, _reach = KB.book_lean(api, sym, spare / 100, side, self.back_of(sym)) if spare else self.book_of(api, sym, side)
            except Exception as exc:
                logger.info("Main paper %s: %s", sym, exc)
                continue
            busy.add(sym)
            row = PB.trade(sym, side, tf, KB.NAME, slot, price, price * (1 + side * take_pct / 100),
                           price * (1 - side * self.cfg.stop_pct / 100), key=key, be=None if sym in BOOK_COINS else BE, ob=round(lean, 3),
                           wall=round(walls[0 if side > 0 else 1], 1), at=int(time.time() * 1000),
                           skip=KB.book_blocks(side, lean, walls, self.wall_of(sym), self.shelf_of(sym), self.more_of(sym)))
            if row["skip"] and spare:
                continue
            if row["skip"]:
                wait = HOUR_WAIT_MS if tf == 60 else self.queue_ms()
                self._queue_change(add=[{**row, "wait_ms": wait, "until": int(time.time() * 1000) + wait}])
            else:
                found.append(row)
        self.book.add(found)
        if self.live is not None:
            for t in found:
                if t["s"] in BOOK_COINS:
                    self.live.enter(t)  # the real order of AXIS, if the owner has switched it on
        for text in KB.messages(found, slot, self.variant.mark, 15):
            self.send_fn("<b>Основной бот на бумаге</b>" + (f" · запасной вход, тейк {spare:g}%" if spare else "") + "\n" + self._links(text))
        return found

    @staticmethod
    def _links(text: str) -> str:
        for sym in BINANCE_COINS + BINANCE_LEFT:
            text = text.replace(f"https://www.bybit.com/trade/usdt/{sym}", f"https://www.binance.com/en/futures/{sym}")
        return text

    def run(self, slot: int, fresh: bool = True) -> List[Dict[str, Any]]:
        """It looks for nothing itself: at a candle close only the open paper trades are followed."""
        api = self.api or RS.BybitPublic(self.cfg.requests_per_sec)
        self._advance(api, slot)
        self._time_exit(api, slot)
        return []

    def _time_exit(self, api: Any, now_ms: int) -> None:
        late = lambda t: OWN.is_own_key(t.get("key", "")) and now_ms - t["t"] >= OWN_MAX_MS
        if not OWN.time_exit_on(self.journal) or not any(late(t) for t in self.book.open()):
            return
        prices = api.prices()
        with self.book._lock:
            still, done = [], self.book.done()
            for t in self.book.open():
                p = prices.get(t["s"])
                if not (p and late(t)):
                    still.append(t)
                    continue
                move = round(t["side"] * (p / t["entry"] - 1) * 100, 3)
                done.append({**{a: b for a, b in t.items() if a != "next"}, "win": int(move > 0), "tp": max(move, 0.0),
                             "sl": max(-move, 0.0), "end": now_ms, "be_out": True, "by_time": True})
            self.journal.set_kv(self.book.kv_done, json.dumps(done[-self.book.keep:]))
            self.journal.set_kv(self.book.kv_open, json.dumps(still))

    # ---- money: a tenth of the deposit a trade, so it grows and shrinks with it
    def _money_of(self, rows: List[Dict[str, Any]]) -> float:
        v, dep = self.variant, KB.DEPOSIT
        for r in sorted(PB.current(rows), key=lambda r: r["end"]):
            move = r["tp"] - (KB.COST_OTHER if r.get("manual") or r.get("be_out") else KB.COST_TAKE) if r["win"] else -r["sl"] - KB.COST_OTHER
            dep += dep * SHARE * v.leverage * move / 100
        return dep - KB.DEPOSIT

    def most_open(self) -> int:
        return 1_000_000  # owner: no limit on the number of trades

    def money(self, prices: Any = None) -> str:
        dep = self.deposit()
        return (f"💰 <b>Депозит: ${dep:.2f}</b> (старт ${KB.DEPOSIT:.0f}, {(dep / KB.DEPOSIT - 1) * 100:+.2f}%)\n"
                f"Сделка: {SHARE * 100:.0f}% депозита, плечо {self.variant.leverage}\n"
                f"Открыто: {len(self.paper()[0])}, без ограничения")

    def totals(self) -> str:
        out = self.stats().replace("ИТОГИ КЛЮЧЕЙ", "ОСНОВНОЙ БОТ НА БУМАГЕ")
        saved = sum(1 for r in self.paper()[1] if r.get("be_out") and not r.get("by_time"))
        return out + (f"\nИз тейков вышли в безубыток (+{BE[1]:g}%): {saved}" if saved else "")

    def panel(self) -> str:
        return ("📄 <b>ОСНОВНОЙ БОТ НА БУМАГЕ</b>: " + ("включён" if self.is_on() else "выключен") + "\n"
                f"Тейк {self.cfg.take_pct:g}%, стоп {self.cfg.stop_pct:g}%, безубыток: с +{BE[0]:g}% стоп на +{BE[1]:g}%, стакан: денег на стороне сделки от {MORE:g} раз больше (у AXIS просто больше), полка позади {SHELF:g} в пределах {BACK * 100:g}%, стенка впереди {WALL:g} на всём пути до тейка (у AXIS полка {TIMES:g} в пределах {BOOK_BACK * 100:g}%, стенка {BOOK_WALL:g}, без безубытка), RSI 9 биткоина 20-80. "
                f"Депозит ${KB.DEPOSIT:.0f}, сделка {SHARE * 100:.0f}%, плечо {self.variant.leverage}. Выключенные монеты тоже. Фильтры основного бота на его ключи не накладываются, сигнал берётся прямо с ключа. "
                "После стопа по монете 72 часа без входов основных ключей (свои монеты без паузы), свои монеты закрываются через 72 часа, "
                f"как в основном боте. AXIS без ключей, только по стакану (если {self.SPARE_LOOKS} проверки подряд до {self.cfg.take_pct:g}% мешает стенка, а до {self.SPARE_TAKE:g}% чисто, входит с тейком {self.SPARE_TAKE:g}%; после стопа паузы нет, с 5:00 до 6:30 по Варшаве новых сделок нет; после рывка больше {RUSH_PCT:g}% за {RUSH_MIN} минут в сторону сделки не входит), её открытые сделки проверяются каждые 5 минут. "
                "VELVET, IO и GMX тоже без ключей, по стакану и свечам Binance: перевес от 2 раз, полка от 5 в пределах 0,5%, стенка от 3 не пускает, тейк 1,5%, запасной 1%, стоп 1,5%, без безубытка, оборот не важен. На бирже ничего не открывается, кроме AXIS, если он включён кнопкой на живых деньгах.")

    def report(self) -> List[str]:
        """The open and the closed trades, then the deposit and what has been earned."""
        try:
            prices = (self.api or RS.BybitPublic(5)).prices()
        except Exception as exc:
            logger.info("Main paper prices: %s", exc)
            prices = {}
        open_, done = self.paper()
        parts = PB.trades_text(open_, done, prices)
        parts = [x.replace("Проверка каждые 15 минут.", "Проверка каждые 15 минут, AXIS, VELVET, IO и GMX каждые 5 минут.") for x in parts]
        dep = self.deposit()
        parts[-1] += (f"\n\n💰 <b>Депозит: ${dep:.2f}</b>\n"
                      f"Заработано: {'+' if dep >= KB.DEPOSIT else '-'}${abs(dep - KB.DEPOSIT):.2f} (старт ${KB.DEPOSIT:.0f})")
        return parts
