"""Paper trades of the signal groups (information only): every signal sent is followed until its take or stop is touched.

A trade is a dict: s coin, side 1/-1, tf candle minutes, name pattern, t time of the signal, next first candle not looked at yet,
entry, take, stop, tp / sl in %. A finished one also has win 1/0 and end. No access to the executor: nothing is opened on the exchange.
"""
from __future__ import annotations

import json
import math
import logging
import threading
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np

logger = logging.getLogger(__name__)

WARSAW = ZoneInfo("Europe/Warsaw")
M15_MS, H1_MS, DAY_MS = 900_000, 3_600_000, 86_400_000
COST_PCT = 0.25    # both fees 0.2% and the entry 0.05% worse than in the message
KEEP_DAYS = 90     # a trade that touched nothing for this long (or a delisted coin) is dropped
KEEP_DONE = 2000
SINCE_MS = 1_798_376_992_000  # 27.12.2026 14:09 Warsaw (PR #129): older signals came under other rules, not counted or listed
SHOW = 40          # rows of open and of closed trades in one list
PART = 3500        # characters of one message of the full list; Telegram takes 4096, the deposit goes under the last
PAPER_DELAY_MS = 90_000  # after a 15m close the scans go first
TF_NAME = {5: "5 минут", 15: "15 минут", 60: "1 час", 240: "4 часа", 1440: "день", 10080: "неделя", 43200: "месяц"}


def trade(symbol: str, side: int, tf: int, name: str, slot: int, entry: float, take: float, stop: float, **more: Any) -> Dict[str, Any]:
    return {"s": symbol, "side": side, "tf": tf, "name": name, "t": slot, "next": slot, "entry": entry, "take": take, "stop": stop,
            "tp": round(side * (take / entry - 1) * 100, 3), "sl": round(side * (1 - stop / entry) * 100, 3), **more}


def first_touch(x: np.ndarray, step_ms: int, side: int, take: float, stop: float, at: Optional[int] = None,
                minutes: Optional[Callable[[int, int], Optional[np.ndarray]]] = None) -> Optional[str]:
    """What the price touched first in this candle: "take", "stop" or None (owner, 2026-12-29 19:26: by the touch).
    A candle that shows both, or one that began before the entry (at), is looked at minute by minute; the minutes that
    began before the entry are not counted. Both in one minute, or no minutes to be had = stop."""
    both = lambda c: (c[3] <= stop if side > 0 else c[2] >= stop, c[2] >= take if side > 0 else c[3] <= take)
    start = int(x[0])
    partial = at is not None and start < at
    if partial and at >= start + step_ms:
        return None
    hit_stop, hit_take = both(x)
    if not (hit_stop or hit_take):
        return None
    if minutes and (partial or (hit_stop and hit_take)):
        m = minutes(start, start + step_ms)
        if m is not None and len(m):
            for c in m[(m[:, 0] >= max(start, at or 0)) & (m[:, 0] < start + step_ms)]:
                s, k = both(c)
                if s or k:
                    return "stop" if s else "take"
            if partial:
                return None
    return "stop" if hit_stop else "take"


def minute_loader(api: Any, symbol: str) -> Callable[[int, int], Optional[np.ndarray]]:
    return lambda start, end: api.klines(symbol, 1, end, (end - start) // 60_000)


def step_level(best: float, steps: Any) -> Optional[float]:
    """Where the way out stands, % from the entry, once the price has been best % in plus. steps = [first at, first to, trail
    from, up]: at +1 it goes to +0.5; the trail is on from +1.5, and every whole percent above it adds 0.5: +2.5 -> +2,
    +3.5 -> +2.5, +4.5 -> +3."""
    if len(steps) == 2:  # a plain trail [from, behind]: on from +5% at zero, then 5% below the best price
        return max(((1 + best / 100) * (1 - steps[1] / 100) - 1) * 100, 0.0) if best >= steps[0] - 1e-9 else None
    first_at, first_to, trail_from, up = steps
    n = math.floor(best - trail_from + 1e-9)
    return trail_from + up * n if n >= 1 else first_to if best >= first_at - 1e-9 else None


def _follow_steps(t: Dict[str, Any], k: np.ndarray, step_ms: int,
                  minutes: Optional[Callable[[int, int], Optional[np.ndarray]]] = None) -> Optional[Dict[str, Any]]:
    """A trade without a take whose way out goes up by steps. A candle in which it moves is gone through minute by minute,
    so the new place holds at once. In one minute the old place is looked at first."""
    sd, entry = t["side"], t["entry"]
    gain = lambda p: round(sd * (p / entry - 1) * 100, 6)
    for x in k[k[:, 0] >= t["next"]]:
        start = int(x[0])
        t["next"] = start + step_ms
        if start + step_ms <= t.get("at", 0):
            continue
        partial, at_level = start < t.get("at", 0), gain(t["stop"])
        new = step_level(gain(x[2] if sd > 0 else x[3]), t["steps"])
        bars = x[None, :]
        if partial or (new is not None and new > at_level):
            m = minutes(start, start + step_ms) if minutes else None
            m = m[(m[:, 0] >= max(start, t.get("at", 0))) & (m[:, 0] < start + step_ms)] if m is not None and len(m) else None
            bars = m if m is not None and (len(m) or partial) else bars[:0] if partial else bars
        for c in bars:
            low, best = gain(c[3] if sd > 0 else c[2]), gain(c[2] if sd > 0 else c[3])
            out = low <= at_level
            if not out:
                new = step_level(best, t["steps"])
                if new is not None and new > at_level:
                    at_level, t["trailed"] = new, True
                    t["stop"] = entry * (1 + sd * new / 100)
                    out = gain(c[4]) <= at_level  # it went up to the step and back below the new place in this same minute
            if out:
                return {**{a: b for a, b in t.items() if a != "next"}, "win": int(at_level > 0), "end": t["next"],
                        "tp": round(max(at_level, 0.0), 3), "sl": round(max(-at_level, 0.0), 3)}
    return None


def follow(t: Dict[str, Any], k: np.ndarray, step_ms: int,
           minutes: Optional[Callable[[int, int], Optional[np.ndarray]]] = None) -> Optional[Dict[str, Any]]:
    """Closed candles after the entry: the finished trade, or None while it is open. What was touched first counts."""
    sd = t["side"]
    if t.get("steps"):
        return _follow_steps(t, k, step_ms, minutes)
    for x in k[k[:, 0] >= t["next"]]:
        # breakeven (only trades that carry "be" = [trigger %, lock %]): once armed, the stop stands in profit
        stop = t["entry"] * (1 + sd * t["be"][1] / 100) if t.get("armed") else t["stop"]
        hit = first_touch(x, step_ms, sd, t["take"], stop, t.get("at"), minutes)
        t["next"] = int(x[0]) + step_ms
        if hit:
            done = {**{a: b for a, b in t.items() if a != "next"}, "win": int(hit == "take"), "end": t["next"]}
            if hit == "stop" and t.get("armed"):
                done.update(win=1, tp=float(t["be"][1]), sl=0.0, be_out=True)
            return done
        # armed for the candles after this one; a candle that began before the entry does not count
        if t.get("be") and int(x[0]) >= t.get("at", 0):
            best = x[2] if sd > 0 else x[3]
            if sd * (best / t["entry"] - 1) * 100 >= t["be"][0]:
                t["armed"] = True
    return None


# owner, 2026-12-29 19:28: the trades closed before take and stop went "by the touch" are counted again, a part at a time;
# cancelled by him at 19:48 (0 = nothing is counted again)
RECOUNT_BEFORE_MS = 0
RECOUNT_PART = 400


def recount_row(api: Any, t: Dict[str, Any], at: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """A closed trade judged again from its entry to its old end: the same row with what was touched first, or without
    "win" and "end" when neither level was touched by then. None: the candles did not load, try another time."""
    sd, entry = t["side"], t["entry"]
    take = t["take"] if "take" in t else entry * (1 + sd * t["tp"] / 100)
    stop = t["stop"] if "stop" in t else entry * (1 - sd * t["sl"] / 100)
    base = 5 if t.get("tf") == 5 else 15
    need = (t["end"] - t["t"]) // (base * 60_000) + 2
    tf = base if need <= 1000 else 60
    step = tf * 60_000
    try:
        k = api.klines(t["s"], tf, t["end"], int(min((t["end"] - t["t"]) // step + 2, 1000)))
        if k is None or not len(k) or k[0, 0] > t["t"] + step:
            return {**t, "rc": 1}  # no history that far: the old result stays
        for x in k[(k[:, 0] >= t["t"]) & (k[:, 0] < t["end"])]:
            hit = first_touch(x, step, sd, take, stop, t.get("at") or at, minute_loader(api, t["s"]))
            if hit:
                return {**t, "win": int(hit == "take"), "end": int(x[0]) + step, "rc": 1}
    except Exception as exc:
        logger.info("Recount %s: %s", t["s"], exc)
        return None
    return {**{a: b for a, b in t.items() if a not in ("win", "end")}, "rc": 1}


def recount(journal: Any, api: Any, kv_done: str, kv_open: Optional[str] = None,
            at_of: Optional[Callable[[Dict[str, Any]], Optional[int]]] = None,
            skip: Optional[Callable[[Dict[str, Any]], bool]] = None, lock: Any = None) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Count the old trades of one list again. A trade that turns out to be still running goes back to kv_open (without one
    it keeps its old result). The list as it was is saved once under kv_done + "_before_touch". Returns (old, new) of the
    trades whose result changed."""
    def load(name: str) -> List[Dict[str, Any]]:
        try:
            return json.loads(journal.get_kv(name, "") or "null") or []
        except ValueError:
            return []

    key = lambda t: (t["s"], t["side"], t.get("tf"), t["t"], t.get("name") or t.get("pat") or t.get("rule"))
    due = [t for t in load(kv_done) if "rc" not in t and not t.get("manual") and t.get("end", RECOUNT_BEFORE_MS) < RECOUNT_BEFORE_MS
           and not (skip and skip(t))][:RECOUNT_PART]
    fresh = {}
    for t in due:
        row = recount_row(api, t, at_of(t) if at_of else None)
        if row is not None:
            fresh[key(t)] = (t, row)
    if not fresh:
        return []
    changed: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    with lock or threading.Lock():
        rows = load(kv_done)
        if not journal.get_kv(kv_done + "_before_touch", ""):
            journal.set_kv(kv_done + "_before_touch", json.dumps(rows))
        done, back = [], []
        for t in rows:
            old, row = fresh.get(key(t), (None, None))
            if row is None:
                done.append(t)
            elif "win" in row:
                done.append(row)
                if row["win"] != old["win"]:
                    changed.append((old, row))
            elif kv_open:
                back.append({**row, "next": old["end"]})
                changed.append((old, row))
            else:
                done.append({**old, "rc": 1})
        journal.set_kv(kv_done, json.dumps(done))
        if back:
            journal.set_kv(kv_open, json.dumps(load(kv_open) + back))
    return changed


class PaperBook:
    def __init__(self, journal: Any, kv_open: str, kv_done: str) -> None:
        self.journal, self.kv_open, self.kv_done = journal, kv_open, kv_done
        self._lock = threading.Lock()   # the lists in the journal
        self._busy = threading.Lock()   # one update at a time
        self._slot = 0
        self.keep = KEEP_DONE  # closed trades kept

    def _load(self, key: str) -> List[Dict[str, Any]]:
        try:
            return json.loads(self.journal.get_kv(key, "") or "null") or []
        except ValueError:
            return []

    def open(self) -> List[Dict[str, Any]]:
        return self._load(self.kv_open)

    def done(self) -> List[Dict[str, Any]]:
        return self._load(self.kv_done)

    @staticmethod
    def _key(t: Dict[str, Any]) -> Tuple:
        return t["s"], t["side"], t["tf"], t["t"], t.get("name") or t.get("pat")

    def add(self, trades: List[Dict[str, Any]]) -> None:
        """The same signal twice (a manual check of the same candle) is one trade."""
        with self._lock:
            have = self.open()
            known = {self._key(t) for t in have + self.done()}
            for t in trades:
                if self._key(t) not in known:
                    known.add(self._key(t))
                    have.append(t)
            self.journal.set_kv(self.kv_open, json.dumps(have))

    def close_all(self, prices: Dict[str, float], now_ms: int) -> Tuple[int, int]:
        """Closed by hand at the current price: (closed, left open because there is no price)."""
        with self._lock:
            still, done, closed = [], self.done(), 0
            for t in self.open():
                p = prices.get(t["s"])
                if not p:
                    still.append(t)
                    continue
                move = round(t["side"] * (p / t["entry"] - 1) * 100, 3)
                done.append({**{a: b for a, b in t.items() if a != "next"}, "win": int(move > 0), "tp": max(move, 0.0),
                             "sl": max(-move, 0.0), "end": now_ms, "manual": True})
                closed += 1
            self.journal.set_kv(self.kv_done, json.dumps(done[-self.keep:]))
            self.journal.set_kv(self.kv_open, json.dumps(still))
        return closed, len(still)

    @staticmethod
    def _moved(t: Dict[str, Any]) -> Dict[str, Any]:
        """What following a trade changed in it: the breakeven and the stop that goes after the price."""
        return {**({"armed": True} if t.get("armed") else {}), **{a: t[a] for a in ("stop", "trailed") if t.get("steps") and a in t}}

    def advance(self, api: Any, slot: int, at_of: Optional[Callable[[Dict[str, Any]], Optional[int]]] = None,
                skip: Optional[Callable[[Dict[str, Any]], bool]] = None) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """Look at the candles closed since the last time. A coin that did not load waits for the next time.
        Returns the old trades whose result the recount changed."""
        with self._busy:
            changed = recount(self.journal, api, self.kv_done, self.kv_open, at_of, skip, self._lock)
            seen: Dict[Tuple, Tuple[int, Optional[Dict[str, Any]], Dict[str, Any]]] = {}
            for t in self.open():
                if slot <= t["next"]:
                    continue
                base = 5 if t["tf"] == 5 else 15  # a 5m trade starts between 15m candles
                need = (slot - t["next"]) // (base * 60_000) + 2
                tf, limit = (base, need) if need <= 1000 else (60, 1000)
                try:
                    k = api.klines(t["s"], tf, slot, int(limit))
                    row = follow(t, k, tf * 60_000, minute_loader(api, t["s"])) if k is not None and len(k) else None
                except Exception as exc:
                    logger.info("Paper trade %s: %s", t["s"], exc)
                    continue
                seen[self._key(t)] = (t["next"], row, self._moved(t))
            with self._lock:
                still, done = [], self.done()
                for t in self.open():
                    nxt, row, moved = seen.get(self._key(t), (t["next"], None, {}))
                    if row is not None:
                        done.append(row)
                    elif slot - t["t"] <= KEEP_DAYS * DAY_MS:
                        still.append({**t, "next": nxt, **moved})
                self.journal.set_kv(self.kv_done, json.dumps(done[-self.keep:]))
                self.journal.set_kv(self.kv_open, json.dumps(still))
        return changed

    def tick(self, now_ms: int, make_api: Any) -> None:
        """Every 15 minutes, in its own thread, also while the signals are switched off: open trades have to end somewhere."""
        slot = now_ms // M15_MS * M15_MS
        if slot <= self._slot or now_ms - slot < PAPER_DELAY_MS:
            return
        self._slot = slot
        if self.open():
            threading.Thread(target=self._advance_safe, args=(make_api, slot), name="paper-trades", daemon=True).start()

    def _advance_safe(self, make_api: Any, slot: int) -> None:
        try:
            self.advance(make_api(), slot)
        except Exception as exc:
            logger.warning("Paper trades update failed (no trading impact): %s", exc)


# ---------------------------------------------------------------- texts
def current(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Only for the lists and totals: the old trades stay in the journal and are still followed."""
    return [r for r in rows if r.get("t", 0) >= SINCE_MS]


def of_ten(rows: List[Dict[str, Any]]) -> str:
    return f"{int(sum(r['win'] for r in rows) / len(rows) * 100) / 10:.1f} из 10, сделок {len(rows)}" if rows else "пока нет"


# the money of /skaner on paper (owner, 2026-12-29: the same as on the key bots): deposit 400 $, one trade 10 $ with leverage 20,
# his Bybit costs in % of the position: market entry 0.1 and execution 0.05 worse, then a limit take 0.036 or a market exit 0.1
DEPOSIT, STAKE, LEVERAGE = 400.0, 10.0, 20
COST_TAKE, COST_OTHER = 0.186, 0.25


def money_text(done: List[Dict[str, Any]], in_entry: float = 0.0) -> str:
    """The paper deposit after the closed trades. in_entry: the part of the costs already taken into the entry price, %."""
    dep = DEPOSIT + sum(STAKE * LEVERAGE * (r["tp"] - COST_TAKE + in_entry if r["win"] else -r["sl"] - COST_OTHER + in_entry) / 100 for r in done)
    return (f"💰 <b>Депозит: ${dep:.2f}</b> (старт ${DEPOSIT:.0f}, {(dep / DEPOSIT - 1) * 100:+.2f}%)\n"
            f"Сделка: ${STAKE:.0f}, плечо {LEVERAGE}")


def net(rows: List[Dict[str, Any]], cost: float = COST_PCT) -> float:
    return sum((r["tp"] if r["win"] else -r["sl"]) - cost for r in rows) / len(rows)


def _when(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=WARSAW).strftime("%d.%m %H:%M")


def _row(t: Dict[str, Any]) -> str:
    what = t["name"] if "leg" in t else TF_NAME.get(t['tf'], t['tf'])  # "Микс": the take tells its three trades apart
    why = t.get("recounted")
    note = f" · пересчитана {'без безубытка' if why is True else why}" if why else ""
    return f"{'лонг' if t['side'] > 0 else 'шорт'} <b>{t['s'].removesuffix('USDT')}</b> · {what}{note}"


def trades_text(open_: List[Dict[str, Any]], done: List[Dict[str, Any]], prices: Dict[str, float], every: int = 15,
                full: bool = False) -> List[str]:
    """The open trades and the closed ones, the newest first. With full=True every closed trade is listed,
    in as many messages as Telegram needs; otherwise the newest SHOW."""
    rest = lambda rows: [f"и ещё {len(rows) - SHOW}"] if len(rows) > SHOW else []
    a = [f"⏳ <b>ЕЩЁ ОТКРЫТЫ: {len(open_)}</b>"]
    for t in sorted(open_, key=lambda t: -t["t"])[:SHOW]:
        p = prices.get(t["s"])
        now = "" if not p else f" · сейчас {t['side'] * (p / t['entry'] - 1) * 100:+.1f}%"
        a.append(f"⏳ {_row(t)} · с {_when(t['t'])}{now}")
    hand = sum(1 for r in done if r.get("manual"))
    wins = sum(r["win"] for r in done if not r.get("manual"))
    b = [f"🏁 <b>ЗАКРЫЛИСЬ: {len(done)}</b>" + (f"\nПо тейку: {wins}, по стопу: {len(done) - hand - wins}" if done else "")
         + (f", вручную: {hand}" if hand else "")]
    for r in sorted(done, key=lambda r: -r["end"])[:None if full else SHOW]:
        b.append(f"{'✅' if r['win'] else '❌'} {_row(r)} · {_when(r['end'])} · " + (f"+{r['tp']:.1f}%" if r["win"] else f"−{r['sl']:.1f}%")
                 + (" · вручную" if r.get("manual") else ""))
    a += rest(open_) + ["", f"Сделки на бумаге, на бирже ничего не открыто. Проверка каждые {every} минут."]
    if not full:
        return ["\n".join(a), "\n".join(b + rest(done))]
    parts = [b[0]]
    for line in b[1:]:
        if len(parts[-1]) + len(line) + 1 > PART:
            parts.append(line)
        else:
            parts[-1] += "\n" + line
    return ["\n".join(a)] + parts
