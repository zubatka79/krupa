"""A paper bot on the order book alone, "Микс" (owner, 2026-12-29 20:26-20:28): no keys and no candle signals. Once a minute
the book of every altcoin perpetual with enough turnover is read; a coin is entered to the side the book allows. Three takes, 0.5%, 1%
and 1.5% (stop 1.5% for all), each on its own deposit. Since 20:59 the same day one coin gets one trade only, with the
largest take whose way is clear. Its group: /miks. Paper only, public Bybit data, never touches trades.

The rule (the one of the order book bots):
  * the money waiting within 0.5% of the price leans to the side of the trade;
  * no order WALL_TIMES the usual one stands ahead as far as the take of the trade, and the book reaches that far;
  * an order SHELF_TIMES (3) the usual one stands within 0.5% behind.
The strongest lean goes first. A coin is busy until its trade ended, no limit on the coins; the news pause and
the RSI(9) guard of Bitcoin as on all paper bots.
"""
from __future__ import annotations

import html
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from ai_trader_v2 import binance_public as BP
from ai_trader_v2 import key_bot as KB
from ai_trader_v2 import paper_book as PB
from ai_trader_v2 import reversal_scanner as RS

logger = logging.getLogger(__name__)

LOOK_MS = 60_000           # the books are read this often
BOOK_LIMIT = 1000          # levels of one side, the most Bybit gives (owner, 2026-12-29 21:12)
MIN_TURNOVER = 1_000_000.0  # $ a day
SYMBOLS_SEC = 3600.0
MAX_DAY_MOVE = 10.0         # owner, 2026-12-29 21:37: no entry on a coin that rose or fell by more than this % in 24 hours
M5_MS = 300_000


DAY_PURGE = "miks_day_purge_1"
TAKES = (1.5,)             # % of the price; owner, 30.12 13:18: the accounts of 0.5% and 1% are removed
ONE_TAKE = "miks_one_take_1"
# owner, 2026-12-29 21:14: no entries on these and nothing of them in the lists and totals of Микс ("банана"; two tickers carry it)
BANNED = frozenset({"BANANAUSDT", "BANANAS31USDT", "HAEDALUSDT", "METISUSDT", "YBUSDT", "UBUSDT", "ELSAUSDT", "FHEUSDT", "ARCUSDT", "MORPHOUSDT", "B3USDT"})  # MORPHO: owner, 30.12 01:10; ARC: 21:59; FHE: 21:47; HAEDAL: owner, 21:34; METIS: 21:37; YB: 21:40; UB: 21:41; ELSA: 21:46
# owner, 20:59: with one trade a coin the statistics and the trades start from nothing (the _r3 lists; the old ones stay in the journal)
MIKS = KB.Variant(KB.PACKS_FILE, "miks_on", "miks_slot", "miks_open_r3", "miks_done_r3", "miks_report", "miks_error",
                  "Только стакан, тейк 1,5%", "📕", tf=5, leverage=15)
# owner, 30.12 04:14: "Микс 2" - the same rules, the take 1.5% only, the shelf behind and the wall ahead 5 and 5. Its group: /miks2.
MIKS2 = KB.Variant(KB.PACKS_FILE, "miks2_on", "miks2_slot", "miks2_open", "miks2_done", "miks2_report", "miks2_error",
                   "Только стакан, тейк 1%, полка 5, стенка 3", "📗", tf=5, leverage=15)
# owner, 30.12 21:39: the rules of Микс on the coins of Binance futures. Its group: /binance. Paper only.
BINANCE = KB.Variant(KB.PACKS_FILE, "bin_on", "bin_slot", "bin_open", "bin_done", "bin_report", "bin_error",
                     "Binance, только стакан, тейк 1,5%", "📙", tf=5, leverage=15, stake=2.0)  # $2 a trade: owner, 30.12 21:47
# owner, 31.12 19:28: a bot of its own for the coins that bounced off their shelf. Its group: /otskok. Paper only.
# owner, 01.01.2027 16:50 and again 17:21: everything started anew (new lists of trades), $400, 10% a trade, leverage 10
BOUNCE = KB.Variant(KB.PACKS_FILE, "otsk_on", "otsk_slot", "otsk_open_3", "otsk_done_3", "otsk_report", "otsk_error",
                    "Binance, отскок от полки, тейк 1,5%", "🏓", tf=5, leverage=10)
# owner, 01.01.2027 17:19: the whole list replaced by 50 coins of the night scan (31.12 19:32 - 01.01 11:55) with shelf 4
# and wall 5: 2 takes or more and not one stop
BOUNCE_COINS = tuple(x + "USDT" for x in (
    "4 ARX AXS BANANAS31 BIRB BMT BREV CHR COLLECT DEXE DIA DOS EIGEN ESP ETHFI EVAA FET FOGO GWEI HANA HEMI HUMA JASMY JUP MORPHO "
    "NEIRO OP PENGU PYTH Q RSR SANTOS SEI SIGN SOPH SUPER SYN SYRUP TA THE TLM TOWNS TST UAI USELESS VANA VELVET XAN XVG YGG").split())

# owner, 01.01.2027 20:04: "bring back our 60 coins with the rules they worked by" before the changes of that day, as a bot
# of its own. Its group: /otskok85. The state of /otskok from 31.12 19:55 to 01.01 15:26.
BOUNCE85 = KB.Variant(KB.PACKS_FILE, "ots85_on", "ots85_slot", "ots85_open", "ots85_done", "ots85_report", "ots85_error",
                      "Binance, отскок от полки, 85 монет", "🎾", tf=5, leverage=10)  # 10: owner, 01.01.2027 20:08
# the 60 of the night and the 9 and 16 added on 01.01 at 16:11 and 16:50 (owner, 01.01.2027 20:05: all in one bot)
BOUNCE85_COINS = tuple(x + "USDT" for x in (
    "WLD TRUMP HANA FARTCOIN PONS VIRTUAL ZEN PIPPIN RESOLV FIGHT HAEDAL BLUR OPN AIO ACH AGT AKT APR ARIA ARKM BIO BLUAI BMT BREV CC "
    "CETUS CHILLGUY COW CYS DEXE DODOX EDGE ENJ F FHE G GMX H HEMI ICNT KMNO LIGHT MAGIC MMT MON NAORIS ONE OPG PHA PLAY PRL RAVE REZ "
    "SHELL SYN TOSHI US VET WET ZKP "
    # owner, 01.01.2027 16:10: from the night scan, 3 takes or more and not one stop
    "BICO JELLYJELLY DOS TOWNS 1000CAT IRYS SUPER TAC ARX "
    # owner, 01.01.2027 16:49: the rest from the scan with shelf 4 and wall 3, 2 takes or more and not one stop
    "ESP SOPH MAV Q RONIN BIRB SPACE TLM VANA SIGN XAN ATH NEIRO COLLECT TA GWEI").split())

# owner, 31.12 23:31: a robot as in the video he found, on Binance and on paper. Its group: /obem.
SURGE = KB.Variant(KB.PACKS_FILE, "obem_on", "obem_slot", "obem_open", "obem_done", "obem_report", "obem_error",
                   "Binance, всплеск объёма, стоп идёт за ценой", "🚀", tf=5, leverage=15)
Book = Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]  # (bids, asks) as (price, quantity)


class Books:
    """One reading of all the order books, shared by the bots."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._symbols: List[str] = []
        self._symbols_at = 0.0
        self._at = 0.0
        self._data: Dict[str, Book] = {}

    def get(self, api: Any) -> Dict[str, Book]:
        with self._lock:
            now = time.monotonic()
            if self._data and now - self._at < CACHE_SEC:
                return self._data
            if not self._symbols or now - self._symbols_at > SYMBOLS_SEC:
                turn = api.turnovers()
                self._symbols = [s for s in api.symbols() if s not in KB.REMOVED and turn.get(s, 0.0) >= MIN_TURNOVER]
                self._symbols_at = now
            data: Dict[str, Book] = {}
            for s in self._symbols:
                try:
                    got = api.get("/v5/market/orderbook", category="linear", symbol=s, limit=BOOK_LIMIT)
                    data[s] = ([(float(p), float(q)) for p, q in got["b"]], [(float(p), float(q)) for p, q in got["a"]])
                except Exception as exc:
                    logger.info("Book bot %s: %s", s, exc)
            if not data:
                raise RuntimeError("стаканы не загрузились")
            self._data, self._at = data, time.monotonic()
            return data


def pct(x: float) -> str:
    return f"{x:g}".replace(".", ",") + "%"


def judge(book: Book, take_pct: float, shelf: float = 0.0, wall: float = 0.0, more: float = 0.0, back: float = 0.0) -> Optional[Tuple[int, float, float]]:
    """(side, middle price, lean) when the book allows a trade with this take, else None."""
    bids, asks = book
    if not bids or not asks:
        return None
    mid = (max(p for p, _q in bids) + min(p for p, _q in asks)) / 2
    near_bids = [p * q for p, q in bids if p >= mid * (1 - KB.BOOK_BAND)]
    near_asks = [p * q for p, q in asks if p <= mid * (1 + KB.BOOK_BAND)]
    buy, sell = sum(near_bids), sum(near_asks)
    if buy == sell or max(buy, sell) < more * min(buy, sell):
        return None
    side = 1 if buy > sell else -1
    reach = take_pct / 100
    ahead_rows = asks if side > 0 else bids
    if not any(side * (p / mid - 1) >= reach for p, _q in ahead_rows):
        return None  # the book ends before the take: the way is not seen
    ahead = [p * q for p, q in ahead_rows if side * (p / mid - 1) <= reach + 1e-12]
    behind = near_bids if side > 0 else near_asks
    if back:  # the shelf behind is looked for up to `back` (a share of the price) instead of BOOK_BAND
        behind = [p * q for p, q in (bids if side > 0 else asks) if side * (p / mid - 1) >= -back - 1e-12]
    usual = sum(p * q for p, q in bids + asks) / len(bids + asks)
    if max(ahead, default=0.0) >= (wall or KB.WALL_TIMES) * usual or max(behind, default=0.0) < (shelf or KB.SHELF_TIMES) * usual:
        return None
    return side, mid, (buy - sell) / (buy + sell + 1e-12)


RECOUNT_DONE = "miks2_recount_1pct"


class BookBot(KB.KeyBot):
    takes: Tuple[float, ...] = TAKES
    guard = True  # Bitcoin's RSI(9) 20-80 stops one side on Микс, Микс 2 and Binance; owner, 31.12 10:04 (off from 02:16)
    share = 0.1  # owner, 30.12 13:57: here too a tenth of the deposit a trade, leverage 15, no limit (was $10, x20, 40 coins)
    shelf = 5.0  # its own sizes of the shelf behind and the wall ahead; owner, 30.12 13:19: 5 and 5 here too (were 3 and 3)
    more = 2.0  # how many times the money of one side has to be the money of the other; owner, 30.12 12:41: 2 here too
    back = 0.0  # owner, 30.12 18:38: the shelf behind within half a percent again (BOOK_BAND; it was 1% from 12:42)
    wall = 3.0  # owner, 30.12 14:27: "5-3", the shelf 5 and the wall 3
    name = "МИКС"
    banned: frozenset = BANNED
    removed: frozenset = KB.REMOVED
    free: frozenset = KB.ALWAYS_KEPT  # coins taken whatever their turnover; AXIS here too since 30.12 14:03
    jumpy_too = True  # takes the jumpy coins too; owner, 30.12 13:56: here as in Микс 2
    take_price = False  # the price of the take is written in the message of the entry
    max_move = 0.0  # a coin that moved more than this % in 24 hours is left out (0 = no limit); owner, 30.12 13:18: off (was 10)
    one_take = True  # the trades of the removed accounts (0.5% and 1%) leave the records, once

    # owner, 31.12 14:21, as AXIS has in the paper of the main bot: the take of 1.5% comes first; only when SPARE_LOOKS looks in
    # a row find the way to it closed and the way to SPARE_TAKE clear, on one side, the coin is taken with SPARE_TAKE. The stop is the same.
    SPARE_TAKE, SPARE_LOOKS, SPARE_GAP_MS = 1.0, 3, 15 * 60_000

    def _liquid(self, api: Any, sym: str) -> bool:
        """Asked at the entry itself. Only ОТСКОК looks at the day's turnover there."""
        return True

    def _paused(self, sym: str, at: int) -> bool:
        """Only ОТСКОК keeps a coin out for a while after its stop."""
        return False

    # the volume of the last 5 minutes against the usual one that an entry needs, the spare one too; 0 = not looked at.
    # owner, 31.12 23:20: "and on Микс"; AXIS keeps its own rules
    volume_from = 1.0

    @staticmethod
    def _volume(api: Any, sym: str, at: int) -> Optional[float]:
        """The money traded in the last 5 closed minutes, in average 5 minutes of the last day. None: the candles did not load."""
        try:
            last, day = api.klines(sym, 1, at // 60_000 * 60_000, 5), api.klines(sym, 5, at // M5_MS * M5_MS, 288)
            usual = float((day[:, 5] * day[:, 4]).mean()) if len(day) else 0.0
            return float((last[:, 5] * last[:, 4]).sum()) / usual if len(last) == 5 and usual > 0 else None
        except Exception as exc:
            logger.info("Volume of %s: %s", sym, exc)
            return None

    def _spare(self, sym: str, book: Book, now_ms: int) -> Optional[Tuple[int, float, float]]:
        got = self._judge(sym, book, self.SPARE_TAKE) if self.SPARE_TAKE else None
        if not got:
            self._looks.pop(sym, None)
            return None
        side, count, last = self._looks.get(sym, (0, 0, 0))
        count = count + 1 if side == got[0] and now_ms - last <= self.SPARE_GAP_MS else 1
        self._looks[sym] = (got[0], count, now_ms)
        return got if count >= self.SPARE_LOOKS else None

    def _judge(self, sym: str, book: Book, take_pct: float) -> Optional[Tuple[int, float, float]]:
        more = 0.0 if sym in KB.ALWAYS_KEPT else self.more  # owner, 30.12 14:01: AXIS without the "twice the money" rule
        return judge(book, take_pct, self.shelf, self.wall, more, self.back)

    def __init__(self, cfg: KB.KeyConfig, journal: Any, send_fn: Callable[[str], None],
                 news_pause: Optional[Callable[[datetime], bool]] = None, api: Any = None,
                 linked: Optional[Callable[[], bool]] = None, variant: KB.Variant = MIKS) -> None:
        super().__init__(cfg, journal, send_fn, news_pause=news_pause, api=api, linked=linked, variant=variant)
        self.book.keep = PB.KEEP_DONE * len(self.takes)  # one list for all takes
        self._symbols: List[str] = []
        self._symbols_at = 0.0
        self._last = 0
        self._jumpy: List[str] = []
        self._looks: Dict[str, Tuple[int, int, int]] = {}  # coin: (side, looks in a row with the spare way clear, the last look)
        if self.one_take:
            self.drop_legs()
        self.drop_old_open()

    def drop_old_open(self) -> None:
        """Owner, 31.12 14:30, once: the trades still open from before the new start are taken out; the list as it was stays in the journal."""
        mark = f"{self.variant.on}_new_start_{self.count_no}"
        if self.journal.get_kv(mark, ""):
            return
        with self.book._busy, self.book._lock:
            rows = self.book.open()
            kept = [t for t in rows if self._new(t)]
            if len(kept) != len(rows):
                self.journal.set_kv(self.book.kv_open + "_before_new_start", json.dumps(rows))
                self.journal.set_kv(self.book.kv_open, json.dumps(kept))
            self.journal.set_kv(mark, "1")

    def drop_legs(self) -> None:
        """Once: open and closed trades of the takes that are no more; the lists as they were stay in the journal."""
        if self.journal.get_kv(ONE_TAKE, ""):
            return
        with self.book._busy, self.book._lock:
            for name, rows in ((self.book.kv_open, self.book.open()), (self.book.kv_done, self.book.done())):
                kept = [t for t in rows if t.get("leg") in self.takes]
                if len(kept) != len(rows):
                    self.journal.set_kv(name + "_before_one_take", json.dumps(rows))
                    self.journal.set_kv(name, json.dumps(kept))
            self.journal.set_kv(ONE_TAKE, "1")

    @staticmethod
    def _jumps(api: Any, symbol: str) -> bool:
        if symbol in KB.ALWAYS_KEPT:
            return False
        try:
            return KB.jumpy(api.klines(symbol, 15, int(time.time() * 1000) // KB.M15_MS * KB.M15_MS, KB.JUMPY_BARS))
        except Exception as exc:
            logger.info("Book bot candles %s: %s", symbol, exc)
            return False

    @staticmethod
    def _one(api: Any, symbol: str) -> Optional[Book]:
        try:
            got = api.get("/v5/market/orderbook", category="linear", symbol=symbol, limit=BOOK_LIMIT)
            return [(float(p), float(q)) for p, q in got["b"]], [(float(p), float(q)) for p, q in got["a"]]
        except Exception as exc:
            logger.info("Book bot %s: %s", symbol, exc)
            return None

    def books(self, api: Any, skip: Any = ()) -> Dict[str, Book]:
        now = time.monotonic()
        if not self._symbols or now - self._symbols_at > SYMBOLS_SEC:
            turn = api.turnovers()
            found = [s for s in api.symbols() if s not in self.removed and s not in self.banned and (s in self.free or turn.get(s, 0.0) >= MIN_TURNOVER)]
            with ThreadPoolExecutor(max_workers=max(self.cfg.workers, 1), thread_name_prefix="book-candles") as pool:
                flags = list(pool.map(lambda s: not self.jumpy_too and self._jumps(api, s), found))
            self._jumpy = [s for s, bad in zip(found, flags) if bad]
            self._symbols = [s for s, bad in zip(found, flags) if not bad]
            self._symbols_at = now
        symbols = [s for s in self._symbols if s not in skip]
        with ThreadPoolExecutor(max_workers=max(self.cfg.workers, 1), thread_name_prefix="book-load") as pool:
            data = {s: book for s, book in zip(symbols, pool.map(lambda s: self._one(api, s), symbols)) if book}
        if not data:
            raise RuntimeError("стаканы не загрузились")
        return data

    def tick(self, now_ms: int) -> bool:
        """Called by the scanner clock; once a minute in its own thread. Never raises."""
        try:
            if not self.cfg.enabled or now_ms - self._last < LOOK_MS:
                return False
            if not self.is_on() or (self.linked and not self.linked()):
                self.book.tick(now_ms, lambda: self.api or RS.BybitPublic(self.cfg.requests_per_sec))
                return False
            with self._lock:
                if self._running:
                    return False
                self._running, self._last = True, now_ms
            threading.Thread(target=self._work, args=(now_ms, True), name="book-bot", daemon=True).start()
            return True
        except Exception as exc:
            logger.warning("Book bot tick failed (no trading impact): %s", exc)
            return False

    def recount_take(self, api: Any, now_ms: int) -> None:
        pass

    def paper(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        open_, done = super().paper()
        return [t for t in open_ if t["s"] not in self.banned], [t for t in done if t["s"] not in self.banned and self._new(t)]

    def purge(self, extra: Any = ()) -> None:
        """owner, 21:15: the trades of the banned coins are taken out of the records altogether, open and closed."""
        with self.book._busy, self.book._lock:
            for name, rows in ((self.book.kv_open, self.book.open()), (self.book.kv_done, self.book.done())):
                kept = [t for t in rows if t["s"] not in self.banned and t["s"] not in extra]
                if len(kept) != len(rows):
                    self.journal.set_kv(name, json.dumps(kept))

    def coins_open(self) -> int:
        return len({t["s"] for t in self.paper()[0]})

    # owner, 31.12 10:23: no ban after a stop any more, a bad coin is thrown out for good. Since 12:35 bad is: more than 40% stops
    # among ALL its trades (a bad day does not throw out a good coin). Fewer than 10 trades count as 10: one stop at the
    # start says nothing, five are enough at once. Its trades stay in the statistics. AXIS is never thrown out.
    # The share goes by the take and the stop: zero is at 43% stops with 1.5/1.5, at 32% with 1/1.5 (Микс 2: 30%).
    OUT_SHARE, OUT_MIN = 0.4, 10
    BTC_DROP = 0.0
    SPARE_SHARE = 0.3
    # The statistics, the deposit and the thrown out coins start anew on all three bots with the trades taken after 31.12 14:25,
    # when the spare entry came (owner, 14:22-14:23). The old trades stay in the journal.
    out_since = 1_798_723_500_000
    since_text = "С 31.12, 14:25"
    coins_kv = "miks_coins_2"
    count_no = 2  # the mark of a trade that is in the record; the next record gets the next number
    out_kv = "_out40_2"

    def _new(self, t: Dict[str, Any]) -> bool:
        return t.get("at", t["t"]) >= self.out_since

    def thrown(self) -> Dict[str, List[int]]:
        """coin: [the time, stops, trades]"""
        return json.loads(self.journal.get_kv(self.variant.on + self.out_kv, "") or "{}")

    def throw_out(self, now_ms: int) -> Dict[str, List[int]]:
        out, fresh = self.thrown(), []
        for sym, c in sorted(self.coins().items()):
            stops = c["ls"] + c["ss"]
            trades = stops + c["lt"] + c["st"]
            # by the takes of the coin's own trades: a spare trade (1% against 1.5%) bears 30% stops, not 40%
            small = c.get("spare", 0) / max(trades, 1)
            share = self.OUT_SHARE * (1 - small) + self.SPARE_SHARE * small
            if sym in out or sym in KB.ALWAYS_KEPT or stops <= share * max(trades, self.OUT_MIN) + 1e-9:
                continue
            out[sym] = [now_ms, stops, trades]
            fresh.append(f"{RS._link(sym)}: стопов {stops}, сделок {trades}")
        if fresh:
            self.journal.set_kv(self.variant.on + self.out_kv, json.dumps(out))
            for i in range(0, len(fresh), 30):
                self.send_fn("\n".join([f"🚫 <b>Выкинуты, не слушаются стакана</b> (стопов больше {self.OUT_SHARE * 100:.0f}%)"] + fresh[i:i + 30]))
        return out

    def btc_fell(self, api: Any, now_ms: int) -> bool:
        """Bitcoin has lost more than BTC_DROP % in the last 15 minutes: no new longs."""
        if not self.BTC_DROP:
            return False
        k = api.klines(KB.BTC, 1, now_ms // 60_000 * 60_000, 16)  # 15 minutes between the first close and the last
        return k is not None and len(k) >= 16 and (float(k[-1, 4]) / float(k[-16, 4]) - 1) * 100 < -self.BTC_DROP

    def run(self, now_ms: int, fresh: bool = True) -> List[str]:
        self.settle()
        try:
            return self._look(now_ms, fresh)
        finally:
            self.settle()

    def _look(self, now_ms: int, fresh: bool = True) -> List[str]:
        """Finish the paper trades that ended, read the books, enter. Returns the coins entered."""
        api = self.api or RS.BybitPublic(self.cfg.requests_per_sec)
        started = time.time()
        self.purge()
        if self.max_move and not self.journal.get_kv(DAY_PURGE, ""):
            # owner, 21:47, once: the trades already taken on coins that moved more than the limit leave the records too
            self.purge({s for s, pc in api.day_changes().items() if abs(pc) > MAX_DAY_MOVE})
            self.journal.set_kv(DAY_PURGE, "1")
        self.recount_take(api, now_ms)
        self.book.advance(api, now_ms // M5_MS * M5_MS)
        report = {"slot": now_ms, "paused": False, "checked": 0, "allowed": 0, "signals": 0, "stop": [False, False], "sec": 0}
        if self.news_pause and self.news_pause(datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc)):
            self.journal.set_kv(self.variant.report, json.dumps({**report, "paused": True}))
            return []
        k15 = api.klines(KB.BTC, 15, now_ms // KB.M15_MS * KB.M15_MS, 200)
        if k15 is None or len(k15) < 50:
            raise RuntimeError("нет свечей BTC")
        stop = KB.guard_blocks(k15[:, 4]) if self.guard else (False, False)
        moved = {s for s, pc in api.day_changes().items() if self.max_move and abs(pc) > self.max_move}
        data = self.books(api, skip=moved | set(self.throw_out(now_ms)))
        if self.btc_fell(api, now_ms):
            stop, report["btc_down"] = (True, stop[1]), True
        allowed, spare = [], []
        busy = {t["s"] for t in self.book.open()}
        for sym, book in data.items():
            got = self._judge(sym, book, self.takes[0])  # the nearest take has the easiest way: without it there is no other
            near = None if got or sym in busy else self._spare(sym, book, now_ms)
            if near and not stop[0 if near[0] > 0 else 1]:
                spare.append((abs(near[2]), sym, near))
            if got or sym in busy:
                self._looks.pop(sym, None)
            if got and not stop[0 if got[0] > 0 else 1]:
                allowed.append((abs(got[2]), sym, got))
        passed = [sum(self._judge(sym, data[sym], take) is not None for _s, sym, _g in allowed) for take in self.takes]
        room = self.most_open() - self.coins_open()
        entered, trades, lines = [], [], []
        quiet = 0  # the book allowed it, the volume did not
        for _strength, sym, (side, _price, _lean) in sorted(allowed, reverse=True) + sorted(spare, reverse=True):
            if len(entered) >= room:
                break
            if sym in busy:
                continue
            book = self._one(api, sym)  # the whole reading takes a while: the price and the book of the entry are read again
            now = self._judge(sym, book, self.takes[0]) if book else None
            small = 0.0
            if book and not now and any(x[1] == sym for x in spare):  # the long way is still closed: the spare take
                now, small = self._judge(sym, book, self.SPARE_TAKE), self.SPARE_TAKE
            if not now or now[0] != side:
                continue
            _side, price, lean = now
            at = now_ms + int((time.time() - started) * 1000)
            if KB.resting(sym, at) or self._paused(sym, at):
                continue
            if not self._liquid(api, sym):
                continue
            by_volume = self.volume_from and sym not in KB.ALWAYS_KEPT
            volume = self._volume(api, sym, at) if by_volume else None
            if by_volume and (volume is None or volume < self.volume_from):
                quiet += 1
                continue
            sl = price * (1 - side * self.cfg.stop_pct / 100)
            take = small or max(x for x in self.takes if self._judge(sym, book, x))  # one trade a coin: the farthest clear take
            t = PB.trade(sym, side, 5, "тейк " + pct(take), at, price, price * (1 + side * take / 100), sl,
                         leg=take, ob=round(lean, 3), at=at, **({"spare": 1} if small else {}), **({"vol": round(volume, 2)} if volume is not None else {}))
            self._looks.pop(sym, None)
            t["next"] = at // M5_MS * M5_MS  # the candle of the entry is looked at too
            trades.append(t)
            entered.append(sym)
            lines.append(f"{'🟢 лонг' if side > 0 else '🔴 шорт'} {RS._link(sym)} <code>{RS._px(price)}</code> · {'запасной ' if small else ''}тейк {pct(take)}" + (f" {RS._px(t['take'])}" if self.take_price else "") + f" · стоп {RS._px(sl)}")
        self.book.add(trades)
        when = datetime.fromtimestamp(now_ms / 1000, tz=RS.WARSAW).strftime("%d.%m %H:%M")
        head = f"{self.variant.mark} <b>{when}</b> · стакан · входов {len(lines)} · на бумаге"
        for i in range(0, len(lines), 20):
            self.send_fn("\n".join([head] + lines[i:i + 20]))
        self.journal.set_kv(self.variant.report, json.dumps({**report, "moved": len(moved.intersection(self._symbols)), "jumpy": self._jumpy, "checked": len(data), "allowed": len(allowed), "passed": passed, "spare": sum(bool(t.get("spare")) for t in trades), "signals": len(entered), "quiet": quiet,
                                                             "stop": list(stop), "sec": int(time.time() - started)}))
        self.journal.set_kv(self.variant.error, "")
        return entered

    # ---- texts for the buttons
    def panel_head(self) -> str:
        return (f"{self.variant.mark} <b>МИКС: бумажный бот только на стакане</b>\nБез ключей. Вход только при перевесе денег в стакане от 2 раз (для AXIS любой перевес), полка позади (в пределах 0,5%) от 5 обычных заявок, стенка впереди блокирует от 3. Одна сделка на монету, тейк 1,5%: входит, только когда в стакане чисто до него. Если 3 проверки подряд до 1,5% закрыто, а до 1% чисто, входит с тейком 1%. "
                f"Стоп {pct(self.cfg.stop_pct)}. Раз в минуту смотрит стаканы всех монет.\nВходит, только если объём за последние 5 минут не меньше обычного (среднего за сутки), кроме AXIS. Лимита на движение монеты за сутки нет. Дёрганые берёт. После стопа бана нет. Монета, у которой стопов больше {self.OUT_SHARE * 100:.0f}% от всех сделок, выкидывается (кроме AXIS). AXIS с 5:00 до 6:30 по Варшаве не входит. Перед CPI/NFP/FOMC входов нет. "
                + ("RSI 9 биткоина: выше 80 не берёт лонги, ниже 20 шорты. " if self.guard else "Датчика RSI биткоина нет. ") + "Сделки на бирже не открываются.")

    def _report(self) -> Dict[str, Any]:
        try:
            return json.loads(self.journal.get_kv(self.variant.report, "") or "{}")
        except ValueError:
            return {}

    def state_line(self) -> str:
        if not self.is_on():
            return "⚪ <b>БОТ ВЫКЛЮЧЕН</b>"
        if self.news_pause and self.news_pause(datetime.now(timezone.utc)):
            return "⏸ <b>ПАУЗА</b>: важные новости"
        if self.journal.get_kv(self.variant.error, ""):
            return "⚠️ <b>НЕ РАБОТАЕТ</b>: ошибка на последней проверке"
        if not self._report():
            return "⏳ <b>ЖДЁТ</b> первой проверки"
        if self.coins_open() >= self.most_open():
            return "⏸ <b>ПАУЗА</b>: все деньги в открытых сделках"
        return "▶️ <b>РАБОТАЕТ</b>"

    def status(self) -> str:
        out = [self.state_line()]
        err = self.journal.get_kv(self.variant.error, "") or ""
        if err:
            out.append("⚠️ " + html.escape(err))
        r = self._report()
        if r and not r.get("paused"):
            when = datetime.fromtimestamp(r["slot"] / 1000, tz=RS.WARSAW).strftime("%d.%m %H:%M")
            out.append(f"Проверка {when}: стаканов {r['checked']}, подошли {r['allowed']}, вошли {r['signals']}, за {r['sec']} с")
            if "moved" in r and self.max_move:
                out.append(f"Не смотрели (за сутки больше {pct(MAX_DAY_MOVE)}): {r['moved']}")
            if "jumpy" in r and not self.jumpy_too:
                names = ", ".join(x.removesuffix("USDT") for x in r["jumpy"][:60])
                out.append(f"Дёрганые не берём: {len(r['jumpy'])}" + (f" ({html.escape(names)})" if names else ""))
            if r.get("passed"):
                out.append("Чисто до тейка: " + ", ".join(f"{pct(t)} у {n}" for t, n in zip(self.takes, r["passed"])))
            out_names = sorted(x.removesuffix("USDT") for x in self.thrown())
            if out_names:
                out.append(f"Выкинуты (стопов больше {self.OUT_SHARE * 100:.0f}%): {len(out_names)} ({html.escape(', '.join(out_names[:60]))})")
            if r.get("btc_down"):
                out.append(f"Биткоин за 15 минут упал больше чем на {pct(self.BTC_DROP)}: лонги не открываем")
            elif any(r["stop"]):
                out.append("RSI биткоина на краю: " + ("лонги остановлены" if r["stop"][0] else "шорты остановлены"))
        return "\n".join(out)

    def _legs(self) -> List[Tuple[float, List[Dict[str, Any]], int, float]]:
        """(take, closed trades, open ones, deposit) of each take."""
        open_, done = self.paper()
        out = []
        for take in self.takes:
            rows = [t for t in done if t.get("leg") == take]
            out.append((take, rows, sum(t.get("leg") == take for t in open_), KB.DEPOSIT + self._money_of(rows)))
        return out

    def _money_of(self, rows: List[Dict[str, Any]]) -> float:
        dep = KB.DEPOSIT
        for r in sorted(PB.current(rows), key=lambda r: r["end"]):
            move = r["tp"] - (KB.COST_OTHER if r.get("manual") else KB.COST_TAKE) if r["win"] else -r["sl"] - KB.COST_OTHER
            dep += dep * self.share * self.variant.leverage * move / 100
        return dep - KB.DEPOSIT

    def most_open(self) -> int:
        return 1_000_000

    def money(self, prices: Optional[Dict[str, float]] = None) -> str:
        dep = self.deposit()
        return (f"💰 <b>Депозит: ${dep:.2f}</b> (старт ${KB.DEPOSIT:.0f}, {(dep / KB.DEPOSIT - 1) * 100:+.2f}%)\n"
                f"Сделка: {self.share * 100:.0f}% депозита, плечо {self.variant.leverage}\n"
                f"Открыто: {self.coins_open()}, без ограничения")

    # ---- the record of every coin (owner, 30.12 21:55): never cut, while the list of closed trades keeps the newest ones only

    def _result(self, t: Dict[str, Any]) -> float:
        """$ of one closed trade; the stake is the same for all, so the coins can be compared."""
        return KB.KeyBot._money_of(self, [t])

    def _count(self, coins: Dict[str, Dict[str, Any]], t: Dict[str, Any]) -> None:
        c = coins.setdefault(t["s"], {"usd": 0.0, "lt": 0, "ls": 0, "st": 0, "ss": 0, "hand": 0, "min": 0, "first": t["end"], "last": 0})
        c["usd"] = round(c["usd"] + self._result(t), 4)
        c["min"] += max(t["end"] - t.get("at", t["t"]), 0) // 60_000
        c["first"], c["last"] = min(c["first"], t["end"]), max(c["last"], t["end"])
        if t.get("spare") and not t.get("manual"):
            c["spare"] = c.get("spare", 0) + 1
        c["hand" if t.get("manual") else ("l" if t["side"] > 0 else "s") + ("t" if t["win"] else "s")] += 1

    def _saved(self) -> Dict[str, Dict[str, Any]]:
        return json.loads(self.journal.get_kv(self.coins_kv, "") or "{}")

    def coins(self) -> Dict[str, Dict[str, Any]]:
        """The record with the trades closed since it was last written."""
        with self.book._lock:
            coins, rows = self._saved(), self.book.done()
        for t in rows:
            if self._new(t) and t.get("counted") != self.count_no:
                self._count(coins, t)
        return coins

    def settle(self) -> None:
        """Every closed trade goes into the record of its coin once."""
        with self.book._lock:
            rows = self.book.done()
            fresh = [t for t in rows if self._new(t) and t.get("counted") != self.count_no]
            if not fresh:
                return
            coins = self._saved()
            for t in fresh:
                self._count(coins, t)
                t["counted"] = self.count_no
            self.journal.set_kv(self.coins_kv, json.dumps(coins))
            self.journal.set_kv(self.book.kv_done, json.dumps(rows))

    def stats(self) -> str:
        coins = self.coins()
        total = lambda *keys: sum(c[k] for c in coins.values() for k in keys)
        wins, stops, hand, take = total("lt", "st"), total("ls", "ss"), total("hand"), self.takes[0]
        need = (self.cfg.stop_pct + KB.COST_OTHER) / (take - KB.COST_TAKE + self.cfg.stop_pct + KB.COST_OTHER) * 100
        dep = self.deposit()
        out = [f"📊 <b>ИТОГИ {self.name} (на бумаге)</b>", f"Тейк {pct(take)}, стоп {pct(self.cfg.stop_pct)}, комиссии уже вычтены.", "",
               f"Закрыто {wins + stops}: тейк {wins}, стоп {stops}. Ещё открыто {self.coins_open()}",
               f"Лонги: тейк {total('lt')}, стоп {total('ls')}", f"Шорты: тейк {total('st')}, стоп {total('ss')}",
               (f"Тейков из 100: {wins * 100 / (wins + stops):.0f}, для нуля нужно {need:.0f}" if wins + stops else f"Для нуля нужно {need:.0f} тейков из 100"),
               f"Депозит: ${dep:.2f} ({(dep / KB.DEPOSIT - 1) * 100:+.2f}%)", f"Монет со сделками: {len(coins)}"]
        small = sum(c.get("spare", 0) for c in coins.values())
        if small:
            out.append(f"Из них запасных сделок с тейком {pct(self.SPARE_TAKE)}: {small}")
        return "\n".join(out + ([f"Закрыто вручную: {hand}"] if hand else []))

    TOP, TOP_TRADES = 10, 5  # so many coins in the top, each with at least so many trades: one lucky take is no top

    def top_text(self, coins: Dict[str, Dict[str, Any]]) -> str:
        """The best coins (owner, 30.12 21:58): the most $ at the same stake, the fewer stops first when equal."""
        wins, stops = lambda c: c["lt"] + c["st"], lambda c: c["ls"] + c["ss"]
        good = sorted(((s, c) for s, c in coins.items() if wins(c) + stops(c) >= self.TOP_TRADES and c["usd"] > 0),
                      key=lambda x: (-x[1]["usd"], stops(x[1]), x[0]))[:self.TOP]
        if not good:
            return f"🏆 <b>САМЫЕ КРУТЫЕ МОНЕТЫ</b>\nПока рано: нет монеты в плюсе, у которой хотя бы {self.TOP_TRADES} закрытых сделок."
        rows = [f"{n}) <b>{html.escape(s.removesuffix('USDT'))}</b>: +${c['usd']:.2f}, в плюсе {wins(c)} из {wins(c) + stops(c)}" for n, (s, c) in enumerate(good, 1)]
        return "\n".join([f"🏆 <b>САМЫЕ КРУТЫЕ МОНЕТЫ</b>\nУ каждой не меньше {self.TOP_TRADES} сделок, первая заработала больше всех."] + rows)

    def stake_note(self) -> str:
        return f"Каждая сделка посчитана как ${self.variant.stake:.0f}, плечо {self.variant.leverage}, комиссии уже вычтены."

    def coins_list(self, record: Optional[Dict[str, Dict[str, Any]]] = None, since: str = "") -> List[str]:
        """The button: every coin, the best first, in parts Telegram takes."""
        coins = sorted((self.coins() if record is None else record).items(), key=lambda x: (-x[1]["usd"], x[0]))
        if not coins:
            return ["🪙 Закрытых сделок пока нет."]
        parts = [self.top_text(dict(coins)), f"🪙 <b>ВСЕ МОНЕТЫ {since or self.since_text}: {len(coins)}</b>\nЛучшие сверху. {self.stake_note()}"]
        for n, (sym, c) in enumerate(coins, 1):
            wins, stops = c["lt"] + c["st"], c["ls"] + c["ss"]
            trades = wins + stops + c["hand"]
            hours = c["min"] / trades / 60
            line = (f"\n{n}) {'🟢' if c['usd'] > 0 else '🔴'} <b>{html.escape(sym.removesuffix('USDT'))}</b>: {'+' if c['usd'] >= 0 else '−'}${abs(c['usd']):.2f}\n"
                    f"сделок {trades}: тейк {wins}, стоп {stops}" + (f", вручную {c['hand']}" if c["hand"] else "")
                    + f"\nлонги: тейк {c['lt']}, стоп {c['ls']}\nшорты: тейк {c['st']}, стоп {c['ss']}\nсделка длится в среднем {hours:.1f} ч")
            if len(parts[-1]) + len(line) + 1 > PB.PART:
                parts.append(line.lstrip())
            else:
                parts[-1] += "\n" + line
        return parts


class BookBot2(BookBot):
    """"Микс 2" (owner, 30.12 04:14): one take, the shelf and the wall 5 times the usual order. The take was 1.5%,
    1% since 30.12 12:04; the trades of both count in one statistics and keep their own take."""
    takes = (1.0,)
    shelf = 5.0
    wall = 3.0  # owner, 30.12 14:27: "5-3", the shelf 5 and the wall 3
    back = 0.0  # owner, 30.12 18:38: the shelf behind within half a percent again (BOOK_BAND; it was 1% from 12:42)
    more = 2.0  # owner, 30.12 12:27: enter only with twice the money on one side within half a percent
    name = "МИКС 2"
    coins_kv = "miks2_coins_2"
    SPARE_TAKE = 0.0  # its take is 1% anyway
    OUT_SHARE = 0.3  # owner, 31.12 12:38: by its own take and stop, 1% against 1.5%
    one_take = False  # its trades of the old 1.5% take were counted again and stay
    take_price = True
    max_move = 0.0  # owner, 30.12 04:21: no limit on the move of the day here

    volume_from = 0.0  # on this bot it changed nothing in the check of 31.12

    def recount_take(self, api: Any, now_ms: int) -> None:
        """Owner, 30.12 12:04, once: every trade taken with the 1.5% take, closed or open, is counted again with 1% from its
        own entry by the candles: what was touched first. The lists as they were are kept in the journal. A coin whose
        candles did not load is tried again the next time."""
        if self.journal.get_kv(RECOUNT_DONE, ""):
            return
        with self.book._busy:
            old = {self.book.kv_done: self.book.done(), self.book.kv_open: self.book.open()}
            for name, rows in old.items():
                if not self.journal.get_kv(name + "_before_1pct", ""):
                    self.journal.set_kv(name + "_before_1pct", json.dumps(rows))
            done, still, failed = [], [], False
            for name, rows in old.items():
                for t in rows:
                    closed = name == self.book.kv_done
                    if t.get("leg") == self.takes[0]:
                        (done if closed else still).append(t)
                        continue
                    row = {a: b for a, b in t.items() if a not in ("win", "end", "manual")}
                    row.update(next=t["t"] // M5_MS * M5_MS, take=t["entry"] * (1 + t["side"] * self.takes[0] / 100),
                               tp=self.takes[0], sl=round(t["side"] * (1 - t["stop"] / t["entry"]) * 100, 3),
                               leg=self.takes[0], name="тейк " + pct(self.takes[0]), recounted="на новый тейк")
                    slot = now_ms // M5_MS * M5_MS
                    try:
                        k = api.klines(t["s"], 5, slot, int(min((slot - row["next"]) // M5_MS + 2, 1000)))
                        got = PB.follow(row, k, M5_MS, PB.minute_loader(api, t["s"])) if k is not None and len(k) else None
                    except Exception as exc:
                        logger.info("Book bot recount %s: %s", t["s"], exc)
                        failed = True
                        (done if closed else still).append(t)
                        continue
                    if got and not (t.get("manual") and got["end"] > t["end"]):
                        done.append(got)
                    elif closed:
                        done.append(t)  # closed by hand before either level
                    else:
                        still.append(row)
            with self.book._lock:
                self.journal.set_kv(self.book.kv_done, json.dumps(done))
                self.journal.set_kv(self.book.kv_open, json.dumps(still))
            if not failed:
                self.journal.set_kv(RECOUNT_DONE, "1")

    def _legs(self) -> List[Tuple[float, List[Dict[str, Any]], int, float]]:
        open_, done = self.paper()
        return [(self.takes[0], done, len(open_), KB.DEPOSIT + self._money_of(done))]

    def __init__(self, cfg: KB.KeyConfig, journal: Any, send_fn: Callable[[str], None],
                 news_pause: Optional[Callable[[datetime], bool]] = None, api: Any = None,
                 linked: Optional[Callable[[], bool]] = None) -> None:
        super().__init__(cfg, journal, send_fn, news_pause=news_pause, api=api, linked=linked, variant=MIKS2)

    def panel_head(self) -> str:
        return (f"{self.variant.mark} <b>МИКС 2: бумажный бот только на стакане</b>\nПравила те же, что у МИКСа, но тейк только 1%, перевес денег в стакане от 2 раз (для AXIS любой), "
                f"стоп {pct(self.cfg.stop_pct)}, полка позади (в пределах 0,5%) от 5 обычных заявок, стенка впереди блокирует от 3. Лимита на движение монеты за сутки нет, дёрганые берёт. После стопа бана нет, монета, у которой стопов больше {self.OUT_SHARE * 100:.0f}% от всех сделок, выкидывается (кроме AXIS). AXIS с 5:00 до 6:30 по Варшаве не входит. RSI 9 биткоина: выше 80 не берёт лонги, ниже 20 шорты. Сделки на бирже не открываются.")


BIG_TIMES, BIG_NEAR = 400.0, 0.002  # owner, 01.01.2027 15:41: an order 400 times the usual one within 0.2% of the price (100 before)


def big_order(book: Optional[Book]) -> Optional[Tuple[int, float, float]]:
    """(side, how many times the usual order, its price): +1 is a buy order below the price, -1 a sell order above it. The bigger one when there are both."""
    if not book or not book[0] or not book[1]:
        return None
    bids, asks = book
    mid = (max(p for p, _q in bids) + min(p for p, _q in asks)) / 2
    usual = sum(p * q for p, q in bids + asks) / len(bids + asks)
    near = [(p * q, side, p) for side, rows in ((1, bids), (-1, asks)) for p, q in rows if abs(p / mid - 1) <= BIG_NEAR + 1e-12]
    money, side, price = max(near, default=(0.0, 0, 0.0))
    return (side, money / usual, price) if usual > 0 and money >= BIG_TIMES * usual else None


class BinanceBot(BookBot):
    """The rules of "Микс" on Binance USDT futures: the books, the candles and Bitcoin's RSI are Binance's own."""
    name = "BINANCE"
    one_take = False  # it starts with one take, nothing to drop
    take_price = True
    own: KB.Variant = BINANCE
    banned = removed = frozenset()  # owner, 31.12 20:25: the coins switched off on Bybit are free here, the books of Binance are others
    big: Dict[str, float] = {}  # shared: coins in whose book a big order has just been seen (coin: when); SurgeBot enters by them

    @staticmethod
    def _one(api: Any, symbol: str) -> Optional[Book]:
        book = BookBot._one(api, symbol)
        if big_order(book):
            BinanceBot.big[symbol] = time.time()
        return book

    def __init__(self, cfg: KB.KeyConfig, journal: Any, send_fn: Callable[[str], None],
                 news_pause: Optional[Callable[[datetime], bool]] = None, api: Any = None,
                 linked: Optional[Callable[[], bool]] = None) -> None:
        def send(text: str) -> None:
            send_fn(text.replace("https://www.bybit.com/trade/usdt/", "https://www.binance.com/en/futures/"))
        super().__init__(cfg, journal, send, news_pause=news_pause, api=api or BP.BinancePublic(), linked=linked, variant=self.own)

    def panel_head(self) -> str:
        return super().panel_head().replace("МИКС: бумажный бот только на стакане", "BINANCE: бумажный бот только на стакане").replace(
            "Раз в минуту смотрит стаканы всех монет.", "Монеты, стаканы и свечи фьючерсов Binance, все стаканы обходит за 3-5 минут.")

    coins_kv = "bin_coins_2"

    # ---- everything since the bot was first switched on (owner, 31.12 19:05): beside the record that began anew at 14:25,
    # which alone decides on the deposit and on the thrown out coins
    ALL_KV, ALL_SENT = "bin_coins_all", "bin_coins_all_sent"

    def all_coins(self) -> Dict[str, Dict[str, Any]]:
        with self.book._lock:
            coins, rows = json.loads(self.journal.get_kv(self.ALL_KV, "") or "{}"), self.book.done()
        for t in rows:
            if not t.get("in_all") and t["s"] not in self.banned:
                self._count(coins, t)
        return coins

    def settle(self) -> None:
        super().settle()
        with self.book._lock:
            rows = self.book.done()
            fresh = [t for t in rows if not t.get("in_all") and t["s"] not in self.banned]
            if not fresh:
                return
            coins = json.loads(self.journal.get_kv(self.ALL_KV, "") or "{}")
            for t in fresh:
                self._count(coins, t)
                t["in_all"] = 1
            self.journal.set_kv(self.ALL_KV, json.dumps(coins))
            self.journal.set_kv(self.book.kv_done, json.dumps(rows))

    def all_list(self) -> List[str]:
        """The button "Вся статистика": the totals, the top and every coin."""
        coins = self.all_coins()
        if not coins:
            return ["🗂 Закрытых сделок пока нет."]
        total = lambda *keys: sum(c[k] for c in coins.values() for k in keys)
        wins, stops, usd = total("lt", "st"), total("ls", "ss"), total("usd")
        first = datetime.fromtimestamp(min(c["first"] for c in coins.values()) / 1000, tz=RS.WARSAW).strftime("%d.%m, %H:%M")
        head = "\n".join([f"🗂 <b>ВСЯ СТАТИСТИКА {self.name}</b>", f"С самого включения, первая сделка закрылась {first}. Старые правила и новые вместе.", "",
                          f"Монет со сделками: {len(coins)}", f"Закрыто по тейку: {wins}", f"Закрыто по стопу: {stops}"]
                         + ([f"Закрыто вручную: {total('hand')}"] if total("hand") else [])
                         + ([f"Тейков из 100: {wins * 100 / (wins + stops):.0f}"] if wins + stops else [])
                         + [f"Лонги: тейк {total('lt')}, стоп {total('ls')}", f"Шорты: тейк {total('st')}, стоп {total('ss')}",
                            f"Итог: {'+' if usd >= 0 else '−'}${abs(usd):.2f}"])
        return [head] + self.coins_list(coins, "С САМОГО ВКЛЮЧЕНИЯ")

    def run(self, now_ms: int, fresh: bool = True) -> List[str]:
        if not self.journal.get_kv(self.ALL_SENT, ""):  # "let it give it now": once by itself, later by the button
            self.settle()
            self.journal.set_kv(self.ALL_SENT, "1")
            if self.all_coins():
                for part in self.all_list():
                    self.send_fn(part)
        return super().run(now_ms, fresh)

    def most_open(self) -> int:
        return KB.KeyBot.most_open(self)  # as many as the $400 pay for: 200

    def deposit(self) -> float:
        return KB.DEPOSIT + sum(c["usd"] for c in self.coins().values())

    def money(self, prices: Optional[Dict[str, float]] = None) -> str:
        dep = self.deposit()
        return (f"💰 <b>Депозит: ${dep:.2f}</b> (старт ${KB.DEPOSIT:.0f}, {(dep / KB.DEPOSIT - 1) * 100:+.2f}%)\n"
                f"Сделка: ${self.variant.stake:.0f}, плечо {self.variant.leverage}\n"
                f"Открыто: {self.coins_open()}, максимум {self.most_open()}")


class BounceBot(BinanceBot):
    """Owner, 31.12 19:28: the rule by which BOUNCE_COINS worked. The shelf is the biggest order within half a percent on the side
    with more money. It is remembered; once the price has come to it and it still stands, the trade goes away from it: up from
    a shelf below, down from one above. Shelf 4, wall 5 up to CLEAR (01.01 17:20), take and stop 1.5%."""
    name = "ОТСКОК"
    own = BOUNCE
    coin_list, depth = BOUNCE_COINS, 1000
    shelf, wall, more = 4.0, 5.0, 0.0  # owner, 01.01.2027: the shelf from 4 since 16:49 (3, 5, 10 before), the wall from 5 since 17:20 (3)
    volume_from = 0.0
    SPARE_TAKE = 0.0
    CLEAR = 2.0              # owner, 01.01.2027 17:19: no wall ahead up to 2% (it was up to the take)
    BTC_DROP = 1.0           # owner, 01.01.2027 16:05: bitcoin down more than 1% in 15 minutes: no new longs
    NEAR = 0.0015            # the price has come to the shelf; one seen first this near is not waited for
    WAIT_MS = 30 * 60_000    # as in the check: a shelf the price has not reached by then is forgotten
    banned = removed = frozenset()  # "all these coins", the ones he had switched off on the other bots too
    out_since, since_text = 0, "С ЗАПУСКА"
    coins_kv, ALL_KV, ALL_SENT = "otsk_coins_4", "otsk_coins_all_3", "otsk_all_sent"
    count_no = 3  # the coins counted again at the stake of Микс
    # owner, 31.12 19:55: 10% of the deposit a trade, leverage 15, no limit on the open ones, as on Микс
    deposit, money, most_open = BookBot.deposit, BookBot.money, BookBot.most_open
    all_list = None  # its "По монетам" is everything there is

    def _liquid(self, api: Any, sym: str) -> bool:
        """Owner, 01.01.2027 17:51: a coin is taken from $1M a day, looked at every time before the entry.
        A turnover that did not load: no entry."""
        try:
            return api.turnover(sym) >= MIN_TURNOVER
        except Exception:  # noqa: BLE001
            logger.warning("%s: turnover of %s did not load", self.name, sym, exc_info=True)
            return False

    STOP_PAUSE_MS = 2 * 3_600_000  # owner, 01.01.2027 18:48: a coin that hit a stop is out for 2 hours

    def _paused(self, sym: str, at: int) -> bool:
        return any(r["s"] == sym and not r["win"] and not r.get("manual") and at - r["end"] < self.STOP_PAUSE_MS for r in self.book.done())

    def coins(self) -> Dict[str, Dict[str, Any]]:
        """The $ of a coin is what its trades gave the deposit: together they make its profit."""
        coins = super().coins()
        got: Dict[str, float] = {}
        dep = KB.DEPOSIT
        for r in sorted(PB.current(self.paper()[1]), key=lambda r: r["end"]):
            move = r["tp"] - (KB.COST_OTHER if r.get("manual") else KB.COST_TAKE) if r["win"] else -r["sl"] - KB.COST_OTHER
            gain = dep * self.share * self.variant.leverage * move / 100
            got[r["s"]] = got.get(r["s"], 0.0) + gain
            dep += gain
        for sym, c in coins.items():
            c["usd"] = round(got.get(sym, 0.0), 4)
        return coins

    def stake_note(self) -> str:
        return (f"Каждая сделка: {self.share * 100:.0f}% депозита, плечо {self.variant.leverage}, комиссии уже вычтены. "
                "Суммы по монетам вместе дают прибыль депозита.")

    def __init__(self, *args: Any, **kw: Any) -> None:
        self._wait: Dict[str, Tuple[int, float, int]] = {}  # coin: (side of the trade, price of the shelf, when it was seen)
        # owner, 01.01.2027 17:37: 500 levels end before CLEAR on many coins, so this bot reads 1000
        kw["api"] = kw.get("api") or BP.BinancePublic(depth=self.depth)
        super().__init__(*args, **kw)

    def books(self, api: Any, skip: Any = ()) -> Dict[str, Book]:
        if not self._symbols or time.monotonic() - self._symbols_at > SYMBOLS_SEC:
            live = set(api.symbols())
            self._symbols, self._symbols_at = [s for s in self.coin_list if s in live], time.monotonic()
            if not self._symbols:
                raise RuntimeError("монеты не загрузились")
        return super().books(api, skip)  # owner, 01.01.2027 18:23: a stop does not take a coin out

    def _judge(self, sym: str, book: Book, take_pct: float) -> Optional[Tuple[int, float, float]]:
        bids, asks = book
        if not bids or not asks:
            return None
        now = int(time.time() * 1000)
        mid = (max(p for p, _q in bids) + min(p for p, _q in asks)) / 2
        usual = sum(p * q for p, q in bids + asks) / len(bids + asks)
        near_bids = [(p * q, p) for p, q in bids if p >= mid * (1 - KB.BOOK_BAND)]
        near_asks = [(p * q, p) for p, q in asks if p <= mid * (1 + KB.BOOK_BAND)]
        buy, sell = sum(v for v, _p in near_bids), sum(v for v, _p in near_asks)
        if sym in self._wait:
            side, level, seen = self._wait[sym]
            stands = max((p * q for p, q in (bids if side > 0 else asks) if p == level), default=0.0) >= self.shelf * usual
            away = side * (mid / level - 1)
            if stands and away > 0 and now - seen <= self.WAIT_MS:
                if away > self.NEAR:
                    return None
                rows, reach = asks if side > 0 else bids, max(take_pct, self.CLEAR) / 100
                if not any(side * (p / mid - 1) >= reach for p, _q in rows):
                    return None  # the book ends before the take: the way is not seen
                if max((p * q for p, q in rows if side * (p / mid - 1) <= reach + 1e-12), default=0.0) >= self.wall * usual:
                    return None
                return side, mid, (buy - sell) / (buy + sell + 1e-12)
            del self._wait[sym]
        if buy != sell:
            side = 1 if buy > sell else -1
            value, level = max(near_bids if side > 0 else near_asks)
            if value >= self.shelf * usual and side * (mid / level - 1) > self.NEAR:
                self._wait[sym] = (side, level, now)
        return None

    def run(self, now_ms: int, fresh: bool = True) -> List[str]:
        entered = super().run(now_ms, fresh)
        for sym in entered:
            self._wait.pop(sym, None)  # one trade a shelf
        return entered

    def panel_head(self) -> str:
        return (f"{self.variant.mark} <b>ОТСКОК: бумажный бот на Binance</b>\n{len(BOUNCE_COINS)} монет из ночного скана: два тейка и больше, ни одного стопа. "
                "Полка: самая крупная заявка не дальше 0,5% от цены, от 4 обычных, на той стороне, где денег больше. Бот её запоминает, и когда цена подошла "
                "к ней (0,15%), а полка ещё стоит, входит от неё: от нижней в лонг, от верхней в шорт. Полку сняли или цена не дошла за 30 минут: входа нет. "
                f"Стенка впереди блокирует от 5 в пределах {self.CLEAR:g}%. Тейк {pct(self.takes[0])}, стоп {pct(self.cfg.stop_pct)}. Перевес в 2 раза не нужен. "
                "Перед каждым входом смотрит оборот монеты за сутки: меньше $1 млн, входа нет.\n"
                f"Одна сделка на монету. Монета, поймавшая стоп, 2 часа не берётся, потом снова в работе. Если биткоин за 15 минут упал больше чем на 1%, новые лонги не открывает. "
                + f"Перед CPI/NFP/FOMC входов нет. "
                "RSI 9 биткоина: выше 80 не берёт лонги, ниже 20 шорты. Сделки на бирже не открываются.")


class Bounce85Bot(BounceBot):
    """The bounce as it was on 31.12 and the morning of 01.01, on 85 coins, shelf 3, wall 3, take and stop 1.5%,
    10% of the deposit a trade at leverage 10 (his word at 20:08), the way ahead looked at up to 2% (added by him at 20:07), books of 1000 levels; no pause after a stop, no look at the turnover or at a fall of Bitcoin."""
    name = "ОТСКОК 85"
    own = BOUNCE85
    coin_list = BOUNCE85_COINS
    shelf, wall = 3.0, 3.0
    CLEAR = 2.0  # owner, 01.01.2027 20:07: the look 2% ahead here too; hence books of 1000 levels
    BTC_DROP = 0.0
    coins_kv, ALL_KV, ALL_SENT = "ots85_coins", "ots85_coins_all", "ots85_all_sent"

    def _liquid(self, api: Any, sym: str) -> bool:
        return True

    def _paused(self, sym: str, at: int) -> bool:
        return False

    def _judge(self, sym: str, book: Book, take_pct: float) -> Optional[Tuple[int, float, float]]:
        """Owner, 01.01.2027 20:07: the entry is what the exchange would give, not the middle of the book: a buy at the best
        price of the sellers, a sale at the best price of the buyers. Take and stop are counted from it."""
        got = super()._judge(sym, book, take_pct)
        if not got:
            return None
        side, _mid, lean = got
        return side, min(p for p, _q in book[1]) if side > 0 else max(p for p, _q in book[0]), lean

    def panel_head(self) -> str:
        return (f"{self.variant.mark} <b>ОТСКОК 85: бумажный бот на Binance</b>\n{len(self.coin_list)} монет: 60 ночных и ещё 9 и 16, добавленных 01.01. "
                "Полка: самая крупная заявка не дальше 0,5% от цены, от 3 обычных, на той стороне, где денег больше. Бот её запоминает, и когда цена подошла "
                "к ней (0,15%), а полка ещё стоит, входит от неё: от нижней в лонг, от верхней в шорт. Полку сняли или цена не дошла за 30 минут: входа нет. "
                f"Стенка впереди блокирует от 3 в пределах 2%. Тейк {pct(self.takes[0])}, стоп {pct(self.cfg.stop_pct)}. Перевес в 2 раза не нужен.\n"
                "Вход по цене, по которой купила бы биржа по рынку, от неё тейк и стоп. Одна сделка на монету. После стопа монета остаётся в работе. Перед CPI/NFP/FOMC входов нет. "
                "RSI 9 биткоина: выше 80 не берёт лонги, ниже 20 шорты. Сделки на бирже не открываются.")


class SurgeBot(BinanceBot):
    """Owner, 31.12 23:14-23:38: "the same robot, only on Binance", by the volume alone, no shelves and walls. After every 5m candle all
    the coins are looked at. In: the money of the candle is at least SURGE_X times that of an average 5 minutes of the last day and
    the price rose by RISE percent, no more: what has flown away is not chased. Longs only. No take: the stop
    stays at 2% until +5%, goes to zero there and then follows 5% below the best price (owner, 01.01.2027 01:25: "let it breathe";
    the year at a surge of 100: 50 trades, 14 in plus, $400 -> $727 counted carefully, $325 by the narrow steps he had before).
    A second way in (owner, 01.01.2027 01:31): an order BIG_TIMES the usual one within BIG_NEAR of the price, the trade goes the way
    of the order, long from a buy order, short from a sell order, at once and with the same way out. The books are those that the
    bot of /binance reads anyway: a round of its own would take the limit of Binance from the others. Not checked on the past.
    The numbers are from the check on 145 coins of Bybit, a year to 27.12.2026 (0.05% worse price and the fees of Binance taken):
    990 variants, 40 with a plus both in the first 7 months and in the last 5; the best, with a stop 4% behind from +8% (not his steps), +0.33% and +0.52% a trade, 478 trades,
    one in five in plus, the five best trades made almost all of it. A surge of 3-10 times lost everywhere, so did shorts."""
    name = "ОБЪЁМ"
    own = SURGE
    # 400 times since 01.01.2027 09:29 (owner); 100 from 01:19, 40 before
    SURGE_X, RISE, STEPS = 400.0, (1.0, 3.0), (5.0, 5.0)
    MAX_SPREAD = 0.3       # % between the best bid and ask: the entry would lose it at once
    LATE_MS = 200_000      # a candle closed longer ago is not entered any more
    BIG_SEC = 60.0         # a big order seen longer ago is not looked at any more
    volume_from = SPARE_TAKE = 0.0
    out_since, since_text = 0, "С ЗАПУСКА"
    coins_kv, ALL_KV, ALL_SENT = "obem_coins", "obem_coins_all", "obem_all_sent"
    count_no = 1
    deposit, money, most_open = BookBot.deposit, BookBot.money, BookBot.most_open
    all_list = None

    def __init__(self, *args: Any, **kw: Any) -> None:
        self._seen = 0
        super().__init__(*args, **kw)
        with self.book._lock:  # the open trades go by the present trail too; a stop that has moved up stays where it is
            rows = self.book.open()
            if any(t.get("steps") != list(self.STEPS) for t in rows):
                self.journal.set_kv(self.book.kv_open, json.dumps([{**{a: b for a, b in t.items() if a not in ("trail", "peak")}, "steps": list(self.STEPS)} for t in rows]))

    def throw_out(self, now_ms: int) -> Dict[str, List[int]]:
        return {}  # four stops of five are usual here, nothing to throw a coin out for

    thrown = lambda self: {}

    def _surge(self, api: Any, sym: str, slot: int, day: float) -> Optional[Tuple[str, float, float]]:
        """(coin, how many times the usual volume, close) of the candle that has just closed, when it is an entry."""
        try:
            k = api.klines(sym, 5, slot, 2)
            if not len(k) or int(k[-1, 0]) != slot - M5_MS:
                return None
            _t, o, h, l, c, v = k[-1, :6]
            money = v * (o + h + l + c) / 4
            usual = (day - money) / 288
            rise = (c / o - 1) * 100
            return (sym, money / usual, c) if usual > 0 and money >= self.SURGE_X * usual and self.RISE[0] <= rise < self.RISE[1] else None
        except Exception as exc:
            logger.info("Surge bot %s: %s", sym, exc)
            return None

    def tick(self, now_ms: int) -> bool:
        if self.big:  # a big order has just been seen: not waiting for the next minute
            self._last = 0
        return super().tick(now_ms)

    def _trade(self, sym: str, side: int, book: Book, name: str, at: int, **more: Any) -> Optional[Dict[str, Any]]:
        bid, ask = max(p for p, _q in book[0]), min(p for p, _q in book[1])
        if (ask / bid - 1) * 100 > self.MAX_SPREAD:
            return None  # a wide gap: the entry would lose it at once
        price = ask if side > 0 else bid
        t = PB.trade(sym, side, 5, name, at, price, price * (11 if side > 0 else 0.01), price * (1 - side * self.cfg.stop_pct / 100),
                     leg=0, at=at, steps=list(self.STEPS), **more)
        t["next"] = at // M5_MS * M5_MS
        return t

    def _tell(self, trades: List[Dict[str, Any]], now_ms: int) -> None:
        self.book.add(trades)
        when = datetime.fromtimestamp(now_ms / 1000, tz=RS.WARSAW).strftime("%d.%m %H:%M")
        lines = [f"{'🟢 лонг' if t['side'] > 0 else '🔴 шорт'} {RS._link(t['s'])} <code>{RS._px(t['entry'])}</code> · {t['name']} · стоп {RS._px(t['stop'])}, трейл с +5%" for t in trades]
        for i in range(0, len(lines), 20):
            self.send_fn("\n".join([f"{self.variant.mark} <b>{when}</b> · объём · входов {len(lines)} · на бумаге"] + lines[i:i + 20]))

    def _orders(self, api: Any, now_ms: int, started: float) -> List[str]:
        """In by the big orders seen since the last time. The book is read again first: the order has to stand there still."""
        seen = [(s, BinanceBot.big.pop(s, 0.0)) for s in list(BinanceBot.big)]
        busy, trades = {t["s"] for t in self.book.open()}, []
        for sym, when in seen:
            if sym in busy or time.time() - when > self.BIG_SEC:
                continue
            book = BookBot._one(api, sym)
            got = big_order(book)
            if got:
                t = self._trade(sym, got[0], book, f"заявка ×{got[1]:.0f}", now_ms + int((time.time() - started) * 1000), big=round(got[1], 1))
                trades += [t] if t else []
        if trades:
            self._tell(trades, now_ms)
        return [t["s"] for t in trades]

    def _look(self, now_ms: int, fresh: bool = True) -> List[str]:
        api = self.api
        started, slot = time.time(), now_ms // M5_MS * M5_MS
        self.book.advance(api, slot)
        quiet = bool(self.news_pause and self.news_pause(datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc)))
        if quiet:
            BinanceBot.big.clear()
        entered = self._orders(api, now_ms, started)
        if slot <= self._seen or now_ms - slot > self.LATE_MS:
            return entered
        report = {"slot": now_ms, "paused": False, "checked": 0, "allowed": 0, "signals": 0, "stop": [False, False], "sec": 0}
        if quiet:
            self.journal.set_kv(self.variant.report, json.dumps({**report, "paused": True}))
            return entered
        if not self._symbols or time.monotonic() - self._symbols_at > SYMBOLS_SEC:
            self._symbols, self._symbols_at = list(api.symbols()), time.monotonic()
        turn, busy = api.turnovers(), {t["s"] for t in self.book.open()}
        coins = [s for s in self._symbols if turn.get(s, 0.0) >= MIN_TURNOVER and s not in busy]
        if not coins:
            raise RuntimeError("монеты не загрузились")
        self._seen = slot
        with ThreadPoolExecutor(max(self.cfg.workers, 1)) as pool:
            found = sorted((x for x in pool.map(lambda s: self._surge(api, s, slot, turn[s]), coins) if x), key=lambda x: -x[1])
        trades = []
        for sym, times, close in found:
            book = BookBot._one(api, sym)
            if not book or not book[0] or not book[1] or abs(min(p for p, _q in book[1]) / close - 1) * 100 > self.cfg.stop_pct / 2:
                continue  # no book, or the price has already left the close it was judged by
            t = self._trade(sym, 1, book, f"объём ×{times:.0f}", now_ms + int((time.time() - started) * 1000), vol=round(times, 1))
            trades += [t] if t else []
        self._tell(trades, now_ms)
        self.journal.set_kv(self.variant.report, json.dumps({**report, "checked": len(coins), "allowed": len(found), "signals": len(trades), "sec": int(time.time() - started)}))
        self.journal.set_kv(self.variant.error, "")
        return entered + [t["s"] for t in trades]

    def status(self) -> str:
        return super().status().replace("стаканов", "монет").replace("подошли", "всплесков")

    def stats(self) -> str:
        coins, dep = self.coins(), self.deposit()
        wins, stops, hand = (sum(c[k] for c in coins.values() for k in ks) for ks in (("lt", "st"), ("ls", "ss"), ("hand",)))
        done = [r for r in self.paper()[1] if not r.get("manual")]
        mean = lambda rows, k: sum(r[k] for r in rows) / len(rows) if rows else 0.0
        up, down = [r for r in done if r["win"]], [r for r in done if not r["win"]]
        way = lambda rows: f"в плюс {sum(r['win'] for r in rows)}, в минус {sum(not r['win'] for r in rows)}"
        return "\n".join([f"📊 <b>ИТОГИ {self.name} (на бумаге)</b>", f"Стоп {pct(self.cfg.stop_pct)}, на +5% встаёт в ноль, дальше идёт на 5% ниже вершины. Комиссии уже вычтены из депозита.", "",
                          f"Закрыто {wins + stops}: в плюс {wins}, в минус {stops}. Ещё открыто {self.coins_open()}",
                          f"По объёму: {way([r for r in done if 'big' not in r])}", f"По большой заявке: {way([r for r in done if 'big' in r])}",
                          f"Средний плюс: +{mean(up, 'tp'):.1f}%", f"Средний минус: −{mean(down, 'sl'):.1f}%",
                          f"Лучшая сделка: +{max((r['tp'] for r in up), default=0.0):.1f}%",
                          f"Депозит: ${dep:.2f} ({(dep / KB.DEPOSIT - 1) * 100:+.2f}%)", f"Монет со сделками: {len(coins)}"] + ([f"Закрыто вручную: {hand}"] if hand else []))

    def panel_head(self) -> str:
        return (f"{self.variant.mark} <b>ОБЪЁМ: бумажный бот на Binance</b>\n\n"
                "<b>Вход</b>\n"
                "Смотрит все монеты Binance с оборотом от миллиона. Входит в двух случаях:\n"
                f"• <b>Объём.</b> За 5 минут прошло в {self.SURGE_X:g} раз больше денег, чем обычно, и цена выросла на {self.RISE[0]:g}-{self.RISE[1]:g}%. Это лонг. Проверяет каждые 5 минут.\n"
                f"• <b>Большая заявка.</b> В стакане стоит заявка в {BIG_TIMES:g} раз больше обычной, не дальше {pct(BIG_NEAR * 100)} от цены. Большая покупка снизу: лонг. Большая продажа сверху: шорт. "
                "Входит сразу, как увидел, но сначала проверяет, что заявку не сняли. Стаканы берёт у бота /binance, он обходит все монеты за 3-5 минут; если тот бот выключен, заявок не видно.\n\n"
                "<b>Выход</b>\n"
                f"1) Вошли: стоп −{pct(self.cfg.stop_pct)}\n"
                "2) Пока цена не дошла до +5%, ничего не трогаем\n"
                "3) Дошла до +5%: включился трейл, стоп встал в ноль\n"
                "4) Дальше трейл идёт за ценой, на 5% ниже самой высокой (в шорте зеркально). Цена +10%: трейл на +4,5%, цена +20%: на +14%, цена +50%: на +42,5%\n"
                "Назад не отходит. Тейка нет: выходим по трейлу, когда цена пошла обратно.\n\n"
                "<b>Остальное</b>\n"
                f"Не берёт, если между покупкой и продажей больше {pct(self.MAX_SPREAD)}. Одна сделка на монету. Перед CPI/NFP/FOMC входов нет. Сделки на бирже не открываются.")
