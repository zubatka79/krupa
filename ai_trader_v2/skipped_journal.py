"""
Journal of SKIPPED signals (display / analytics only - never touches trading).

Every closed-15m scan the runner already knows which raw signals were NOT opened and why
(filters inside the engine, or executor skips: chase filter, slots, cooldown, storm coin block, ...).
This module stores each of them in its own small SQLite file (skipped_signals.db next to the trades DB)
and later "plays the trade forward" on closed 15m candles, so the owner can always see:
    when / which coin / side / key / price / reason / how the trade WOULD have ended.

Exit model (same numbers as the live DCA config, approximate):
  * entry at the close of the signal bar, 1 leg when slot-entry mode is "100", else leg1/leg2 split with DCA step
  * SL / TP from dca.* (storm.* if the signal came in storm), BE trigger -> lock, trailing from trigger with distance
  * inside one 15m bar the stop is checked before TP (pessimistic); fees and slippage are ignored
Nothing here can open, close or modify a position. All public methods swallow their own errors.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

M15_MS = 15 * 60 * 1000
FINAL_OUTCOMES = ("TP", "SL", "BE", "Trail", "TIMEOUT")


@dataclass(frozen=True)
class ExitParams:
    sl_pct: float
    tp_pct: float
    be_trigger_pct: float
    be_lock_pct: float
    trail_trigger_pct: float
    trail_distance_pct: float
    leg1_frac: float   # 1.0 = whole position at entry (slot mode "100")
    step_pct: float    # DCA leg-2 distance (price %), ignored when leg1_frac >= 1


def exit_params_from_cfg(cfg: Dict[str, Any], *, in_storm: bool, entry_mode: str) -> ExitParams:
    d = (cfg or {}).get("dca") or {}

    def g(name: str, storm_name: str, default: float) -> float:
        if in_storm:
            return float(d.get(storm_name, d.get(name, default)))
        return float(d.get(name, default))

    if str(entry_mode) == "100" or not bool(d.get("enabled", True)):
        leg1 = 1.0
    else:
        leg1 = g("leg1_pct", "storm_leg1_pct", 50.0) / 100.0
    return ExitParams(
        sl_pct=g("sl_pct", "storm_sl_pct", 4.0) / 100.0,
        tp_pct=g("tp_pct", "storm_tp_pct", 4.0) / 100.0,
        be_trigger_pct=float(d.get("be_trigger_pct", 1.0)) / 100.0,
        be_lock_pct=float(d.get("be_lock_pct", 0.3)) / 100.0,
        trail_trigger_pct=g("trail_trigger_pct", "storm_trail_trigger_pct", 0.0) / 100.0,
        trail_distance_pct=g("trail_distance_pct", "storm_trail_distance_pct", 0.0) / 100.0,
        leg1_frac=min(1.0, max(0.0, leg1)),
        step_pct=g("step_pct", "storm_step_pct", 1.5) / 100.0,
    )


def simulate_exit(
    side: str,
    entry: float,
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    p: ExitParams,
    steps: Sequence[Tuple[float, float]] = (),
) -> Tuple[str, float, int]:
    """Play a trade forward on the candles AFTER the signal bar.

    Returns (outcome, pnl_price_pct_on_filled_notional, bars_used).
    outcome: TP | SL | BE | Trail | open  ("open" = still running at the last candle).
    """
    d = 1.0 if str(side).upper() == "LONG" else -1.0
    A = float(entry)
    leg2_done = False
    be_on = False
    trail_on = False
    best = A
    stop = A * (1.0 - d * p.sl_pct)
    tp = A * (1.0 + d * p.tp_pct)
    n = len(closes)
    for j in range(n):
        hi, lo = float(highs[j]), float(lows[j])
        # 1) stop first (pessimistic order inside one bar)
        if (d > 0 and lo <= stop) or (d < 0 and hi >= stop):
            kind = "Trail" if trail_on else ("BE" if be_on else "SL")
            return kind, d * (stop - A) / A * 100.0, j + 1
        # 2) DCA leg 2
        if (not leg2_done) and p.leg1_frac < 1.0:
            px2 = entry * (1.0 - d * p.step_pct)
            if (d > 0 and lo <= px2) or (d < 0 and hi >= px2):
                A = p.leg1_frac * entry + (1.0 - p.leg1_frac) * px2
                leg2_done = True
                be_on = False
                trail_on = False
                best = A  # progress toward TP/BE/trail is measured from the new average entry
                stop = A * (1.0 - d * p.sl_pct)
                tp = A * (1.0 + d * p.tp_pct)
        # 3) take profit
        if (d > 0 and hi >= tp) or (d < 0 and lo <= tp):
            return "TP", d * (tp - A) / A * 100.0, j + 1
        # 4) BE / steps / trailing use this bar's CLOSE (like the bot), for the NEXT bars
        cj = float(closes[j])
        best = max(best, cj) if d > 0 else min(best, cj)
        fav = d * (best - A) / A
        if (not be_on) and fav >= p.be_trigger_pct:
            be_on = True
            new = A * (1.0 + d * p.be_lock_pct)
            stop = max(stop, new) if d > 0 else min(stop, new)
        if be_on:
            for trg, lck in steps:
                if fav >= trg:
                    new = A * (1.0 + d * lck)
                    stop = max(stop, new) if d > 0 else min(stop, new)
        if (not trail_on) and p.trail_trigger_pct > 0 and fav >= p.trail_trigger_pct:
            trail_on = True
        if trail_on and p.trail_distance_pct > 0:
            new = best * (1.0 - d * p.trail_distance_pct)
            stop = max(stop, new) if d > 0 else min(stop, new)
    last = float(closes[-1]) if n else A
    return "open", d * (last - A) / A * 100.0, n


_SCHEMA = """
CREATE TABLE IF NOT EXISTS skipped_signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    bar_ts INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    key TEXT,
    price REAL,
    category TEXT,
    reason TEXT,
    code TEXT,
    adx15 REAL,
    rvol REAL,
    btc_move_pct REAL,
    in_storm INTEGER DEFAULT 0,
    entry_mode TEXT,
    outcome TEXT,
    pnl_pct REAL,
    bars INTEGER,
    resolved INTEGER DEFAULT 0,
    updated_ms INTEGER,
    UNIQUE(symbol, side, bar_ts)
);
CREATE INDEX IF NOT EXISTS idx_skipped_bar ON skipped_signals(bar_ts);
CREATE INDEX IF NOT EXISTS idx_skipped_open ON skipped_signals(resolved, symbol);
CREATE TABLE IF NOT EXISTS v7_trades (
    pos_id INTEGER PRIMARY KEY,
    entry_bar_ts INTEGER NOT NULL,
    closed_ms INTEGER,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    key TEXT,
    entry REAL,
    in_storm INTEGER DEFAULT 0,
    marks TEXT,
    reason TEXT,
    real_pct REAL,
    alt_outcome TEXT,
    alt_pct REAL,
    resolved INTEGER DEFAULT 0
);
"""

_OUTCOME_ICON = {"TP": "✅", "Trail": "✅", "BE": "➖", "SL": "❌", "TIMEOUT": "⌛", "open": "⏳"}


def _esc(s: Any) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class SkippedJournal:
    def __init__(
        self,
        db_path: Optional[Path | str],
        cfg: Dict[str, Any],
        *,
        entry_mode_fn: Optional[Callable[[], str]] = None,
    ) -> None:
        sj = (cfg or {}).get("skipped_journal") or {}
        self.enabled = bool(sj.get("enabled", True)) and db_path is not None
        self.max_age_hours = float(sj.get("max_age_hours", 72.0))
        self.keep_days = float(sj.get("keep_days", 90.0))
        self.cfg = cfg or {}
        self.entry_mode_fn = entry_mode_fn
        # variant 7 parts that change the "what if entered" replay: () -> (tp multiplier fn(key), step locks)
        self.v7_exit_fn: Optional[Callable[[str], Tuple[float, Sequence[Tuple[float, float]]]]] = None
        self._lock = threading.Lock()
        self._busy = threading.Event()
        self._last_prune_ms = 0
        self.db_path = str(db_path) if db_path is not None else ""
        if self.enabled:
            try:
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
                with self._connect() as con:
                    con.executescript(_SCHEMA)
            except Exception as exc:  # never break the bot
                logger.warning("SkippedJournal disabled (db init failed): %s", exc)
                self.enabled = False

    # ------------------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=10, check_same_thread=False)
        con.row_factory = sqlite3.Row
        return con

    # ------------------------------------------------------------------
    def record_scan(
        self,
        *,
        long_evals: Dict[str, Any],
        short_evals: Dict[str, Any],
        q4_evals: Optional[Iterable[Any]] = None,
        executor_skips: Optional[Dict[Tuple[str, str], str]] = None,
        opened_pairs: Optional[Iterable[Tuple[str, str]]] = None,
        cfg_filters: Optional[Dict[str, Any]] = None,
        in_storm: bool = False,
        btc_move_pct: Optional[float] = None,
        storm_hidden: Optional[Iterable[str]] = None,
        disabled_keys: Optional[Iterable[str]] = None,
        allow_long: Optional[bool] = None,
        allow_short: Optional[bool] = None,
    ) -> int:
        """Store raw signals of this scan that were not opened, only for what can trade in the current mode.

        Not recorded: coins blocked during a storm, disabled keys, and the side the BTC regime forbids.
        """
        if not self.enabled:
            return 0
        try:
            hidden = {str(x).upper() for x in (storm_hidden or [])} if in_storm else set()
            dis = {str(x) for x in (disabled_keys or [])}
            self._purge_irrelevant(hidden, dis)
            from ai_trader_v2.diagnostics import _split_reasons, classify_and_humanize_reason

            skips = executor_skips or {}
            opened = {(str(s), str(d)) for s, d in (opened_pairs or [])}
            items: List[Tuple[str, Any]] = []
            for ev in (long_evals or {}).values():
                items.append(("LONG", ev))
            for ev in (short_evals or {}).values():
                items.append(("SHORT", ev))
            for ev in (q4_evals or []):
                hint = str(getattr(ev, "raw_signal", "") or "")
                if hint in ("LONG", "SHORT"):
                    items.append((hint, ev))

            try:
                mode = str(self.entry_mode_fn()) if self.entry_mode_fn else "100"
            except Exception:
                mode = "100"
            now_ms = int(time.time() * 1000)
            rows: List[Tuple[Any, ...]] = []
            for side, ev in items:
                raw = getattr(ev, "raw_signal", None)
                if raw not in ("LONG", "SHORT"):
                    continue
                if raw != side:
                    continue  # signal of the other direction (e.g. LONG seen by a short-list coin): not a tradable setup, not a real skip
                sym = str(getattr(ev, "symbol", ""))
                if (sym, side) in opened:
                    continue
                if sym.upper() in hidden or str(getattr(ev, "key", "")) in dis:
                    continue
                if (side == "LONG" and allow_long is False) or (side == "SHORT" and allow_short is False):
                    continue
                final = getattr(ev, "final_signal", None)
                if final in ("LONG", "SHORT"):
                    code = skips.get((sym, side))
                    if not code or code == "DUP_BAR":
                        continue  # passed everything and no recorded skip (or duplicate bar)
                    cat, det = classify_and_humanize_reason(code, ev=ev, side=side, cfg_filters=cfg_filters or {})
                    raw_reason = code
                else:
                    raw_reason = str(getattr(ev, "block_reason", "") or "") or "FILTER_BLOCK"
                    toks = _split_reasons(raw_reason) or ["FILTER_BLOCK"]
                    cat, det = classify_and_humanize_reason(toks[0], ev=ev, side=side, cfg_filters=cfg_filters or {})
                rows.append((
                    int(getattr(ev, "bar_ts", 0)), sym, side, str(getattr(ev, "key", "")),
                    float(getattr(ev, "close_price", 0.0) or 0.0), cat, det, raw_reason[:200],
                    float(getattr(ev, "adx15", 0.0) or 0.0), float(getattr(ev, "rvol", 0.0) or 0.0),
                    None if btc_move_pct is None else float(btc_move_pct),
                    1 if in_storm else 0, mode, now_ms,
                ))
            if not rows:
                return 0
            with self._lock, self._connect() as con:
                before = con.total_changes
                con.executemany(
                    "INSERT OR IGNORE INTO skipped_signals "
                    "(bar_ts,symbol,side,key,price,category,reason,code,adx15,rvol,btc_move_pct,in_storm,entry_mode,updated_ms) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    rows,
                )
                return con.total_changes - before
        except Exception as exc:
            logger.warning("SkippedJournal.record_scan failed: %s", exc)
            return 0

    # ------------------------------------------------------------------
    def _purge_irrelevant(self, hidden: set, dis: set) -> None:
        """Remove old rows that no longer apply to the current mode (storm-blocked coins, disabled keys, BTC-regime rows)."""
        with self._lock, self._connect() as con:
            con.execute("DELETE FROM skipped_signals WHERE category = ?", ("Режим BTC",))
            if hidden:
                con.execute(
                    "DELETE FROM skipped_signals WHERE UPPER(symbol) IN (%s)" % ",".join("?" * len(hidden)),
                    tuple(hidden),
                )
            if dis:
                con.execute(
                    "DELETE FROM skipped_signals WHERE key IN (%s)" % ",".join("?" * len(dis)),
                    tuple(dis),
                )

    # ------------------------------------------------------------------
    def _pending(self, now_ms: int) -> Dict[str, List[sqlite3.Row]]:
        with self._lock, self._connect() as con:
            rows = con.execute(
                "SELECT * FROM skipped_signals WHERE resolved=0 AND bar_ts + ? <= ? ORDER BY bar_ts",
                (M15_MS * 2, now_ms),
            ).fetchall()
        out: Dict[str, List[sqlite3.Row]] = {}
        for r in rows:
            out.setdefault(str(r["symbol"]), []).append(r)
        return out

    def resolve_pending(self, fetch_15m: Callable[[str, int], pd.DataFrame], now_ms: Optional[int] = None) -> int:
        """Play unresolved rows forward on closed 15m candles. fetch_15m(symbol, limit) -> DataFrame."""
        if not self.enabled:
            return 0
        done = 0
        try:
            now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
            for sym, rows in self._pending(now_ms).items():
                oldest = min(int(r["bar_ts"]) for r in rows)
                limit = int(min(1000, max(30, (now_ms - oldest) // M15_MS + 10)))
                df = fetch_15m(sym, limit)
                if df is None or len(df) == 0:
                    continue
                df = df.drop_duplicates("timestamp").sort_values("timestamp")
                df = df[df["timestamp"].astype("int64") + M15_MS <= now_ms]
                ts = df["timestamp"].astype("int64").to_numpy()
                hi = df["high"].astype(float).to_numpy()
                lo = df["low"].astype(float).to_numpy()
                cl = df["close"].astype(float).to_numpy()
                for r in rows:
                    after = ts > int(r["bar_ts"])
                    if not after.any():
                        continue
                    params = exit_params_from_cfg(
                        self.cfg, in_storm=bool(r["in_storm"]), entry_mode=str(r["entry_mode"] or "100")
                    )
                    steps: Sequence[Tuple[float, float]] = ()
                    if self.v7_exit_fn is not None:
                        try:
                            tpm, steps = self.v7_exit_fn(str(r["key"] or ""))
                            if tpm != 1.0:
                                from dataclasses import replace
                                params = replace(params, tp_pct=params.tp_pct * float(tpm))
                        except Exception:
                            steps = ()
                    outcome, pnl, bars = simulate_exit(
                        str(r["side"]), float(r["price"]), hi[after], lo[after], cl[after], params, steps
                    )
                    age_h = (now_ms - int(r["bar_ts"])) / 3_600_000.0
                    resolved = 1 if outcome in FINAL_OUTCOMES else 0
                    if outcome == "open" and age_h >= self.max_age_hours:
                        outcome, resolved = "TIMEOUT", 1
                    with self._lock, self._connect() as con:
                        con.execute(
                            "UPDATE skipped_signals SET outcome=?, pnl_pct=?, bars=?, resolved=?, updated_ms=? WHERE id=?",
                            (outcome, round(float(pnl), 3), int(bars), resolved, now_ms, int(r["id"])),
                        )
                    done += 1
            done += self._resolve_v7(fetch_15m, now_ms)
            self._prune(now_ms)
        except Exception as exc:
            logger.warning("SkippedJournal.resolve_pending failed: %s", exc)
        return done

    # ------------------------------------------------------------------
    # Variant 7: trades it touched -> how the same entry would have ended under the old rules
    # ------------------------------------------------------------------
    def record_v7_trade(self, pos: Dict[str, Any], reason: str, exit_px: float, marks: Sequence[str],
                        now_ms: Optional[int] = None) -> None:
        if not self.enabled:
            return
        try:
            d = 1.0 if str(pos["side"]) == "LONG" else -1.0
            ep = float(pos["entry_price"])
            real = d * (float(exit_px) - ep) / ep * 100.0 if ep > 0 else 0.0
            with self._lock, self._connect() as con:
                con.execute(
                    "INSERT OR REPLACE INTO v7_trades (pos_id,entry_bar_ts,closed_ms,symbol,side,key,entry,in_storm,marks,reason,real_pct,resolved) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,0)",
                    (int(pos["id"]), int(pos.get("entry_bar_ts") or 0), int(now_ms or time.time() * 1000),
                     str(pos["symbol"]), str(pos["side"]), str(pos.get("key_name") or ""), ep,
                     1 if pos.get("in_storm") else 0, ",".join(marks), str(reason), round(real, 3)),
                )
        except Exception as exc:
            logger.warning("SkippedJournal.record_v7_trade failed: %s", exc)

    def _resolve_v7(self, fetch_15m: Callable[[str, int], pd.DataFrame], now_ms: int) -> int:
        with self._lock, self._connect() as con:
            rows = con.execute("SELECT * FROM v7_trades WHERE resolved=0").fetchall()
        done = 0
        for r in rows:
            try:
                start = int(r["entry_bar_ts"])
                limit = int(min(1000, max(30, (now_ms - start) // M15_MS + 10)))
                df = fetch_15m(str(r["symbol"]), limit)
                if df is None or len(df) == 0:
                    continue
                df = df.drop_duplicates("timestamp").sort_values("timestamp")
                df = df[(df["timestamp"].astype("int64") + M15_MS <= now_ms) & (df["timestamp"].astype("int64") > start)]
                if len(df) == 0:
                    continue
                params = exit_params_from_cfg(self.cfg, in_storm=bool(r["in_storm"]), entry_mode="100")
                outcome, pnl, _bars = simulate_exit(
                    str(r["side"]), float(r["entry"]), df["high"].to_numpy(float), df["low"].to_numpy(float),
                    df["close"].to_numpy(float), params,
                )
                resolved = 1 if outcome in FINAL_OUTCOMES else 0
                if outcome == "open" and (now_ms - start) / 3_600_000.0 >= self.max_age_hours:
                    outcome, resolved = "TIMEOUT", 1
                with self._lock, self._connect() as con:
                    con.execute("UPDATE v7_trades SET alt_outcome=?, alt_pct=?, resolved=? WHERE pos_id=?",
                                (outcome, round(float(pnl), 3), resolved, int(r["pos_id"])))
                done += 1
            except Exception as exc:
                logger.warning("V7 what-if replay failed for %s: %s", r["symbol"], exc)
        return done

    def v7_rows(self, hours: float = 24.0, now_ms: Optional[int] = None) -> List[sqlite3.Row]:
        if not self.enabled:
            return []
        now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        with self._lock, self._connect() as con:
            return con.execute("SELECT * FROM v7_trades WHERE closed_ms >= ? ORDER BY closed_ms DESC",
                               (now_ms - int(hours * 3_600_000),)).fetchall()

    def resolve_async(self, fetch_15m: Callable[[str, int], pd.DataFrame]) -> None:
        """Run resolve_pending in a daemon thread (at most one at a time) so the scan loop never waits."""
        if not self.enabled or self._busy.is_set():
            return
        self._busy.set()

        def _run() -> None:
            try:
                self.resolve_pending(fetch_15m)
            finally:
                self._busy.clear()

        threading.Thread(target=_run, name="skipped-resolve", daemon=True).start()

    def _prune(self, now_ms: int) -> None:
        if now_ms - self._last_prune_ms < 6 * 3_600_000:
            return
        self._last_prune_ms = now_ms
        cutoff = now_ms - int(self.keep_days * 86_400_000)
        with self._lock, self._connect() as con:
            con.execute("DELETE FROM skipped_signals WHERE bar_ts < ?", (cutoff,))
            con.execute("DELETE FROM v7_trades WHERE closed_ms < ?", (cutoff,))

    # ------------------------------------------------------------------
    def fetch_rows(self, hours: float = 24.0, now_ms: Optional[int] = None) -> List[sqlite3.Row]:
        if not self.enabled:
            return []
        now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        with self._lock, self._connect() as con:
            return con.execute(
                "SELECT * FROM skipped_signals WHERE bar_ts >= ? ORDER BY bar_ts DESC, symbol",
                (now_ms - int(hours * 3_600_000),),
            ).fetchall()

    def format_report(self, hours: float = 24.0, limit: int = 12, now_ms: Optional[int] = None) -> str:
        """Telegram HTML text: summary by reason + latest rows."""
        if not self.enabled:
            return "Журнал отсечённых сигналов выключен."
        from datetime import datetime, timezone
        try:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo("Europe/Warsaw")
        except Exception:
            tz = timezone.utc
        rows = self.fetch_rows(hours, now_ms)
        v7_txt = self._format_v7(hours, now_ms, tz)
        if not rows:
            return (f"🗂 <b>Отсечённые сигналы за {hours:g}ч</b>\nПока записей нет." + v7_txt)[:4000]
        by_cat: Dict[str, List[sqlite3.Row]] = {}
        for r in rows:
            by_cat.setdefault(str(r["category"] or "Прочее"), []).append(r)
        lines = [f"🗂 <b>Отсечённые сигналы за {hours:g}ч:</b> {len(rows)}"]
        for cat, rs in sorted(by_cat.items(), key=lambda kv: -len(kv[1])):
            fin = [x for x in rs if x["pnl_pct"] is not None]
            if fin:
                avg = sum(float(x["pnl_pct"]) for x in fin) / len(fin)
                win = sum(1 for x in fin if float(x["pnl_pct"]) > 0)
                lines.append(f"• {_esc(cat)}: {len(rs)} (в плюс {win}/{len(fin)}, ср. {avg:+.2f}%)")
            else:
                lines.append(f"• {_esc(cat)}: {len(rs)} (ещё считается)")
        lines.append("")
        lines.append(f"<b>Последние {min(limit, len(rows))}:</b>")
        for r in rows[:limit]:
            t = datetime.fromtimestamp((int(r["bar_ts"]) + M15_MS) / 1000.0, tz=timezone.utc).astimezone(tz)
            oc = str(r["outcome"] or "")
            icon = _OUTCOME_ICON.get(oc, "…")
            res = f"{icon} {oc} {float(r['pnl_pct']):+.2f}%" if r["pnl_pct"] is not None else "… считается"
            sd = "L" if r["side"] == "LONG" else "S"
            lines.append(
                f"<code>{t:%d.%m %H:%M} {str(r['symbol']).replace('USDT', '')} {sd}</code> "
                f"{_esc(r['category'])} → {res}"
            )
        lines.append("")
        lines.append("<i>Результат = как закончился бы вход по цене, без комиссий, приблизительно (выходы по правилам бота сейчас, вкл. тейк 3% и ступени варианта 7).</i>")
        return ("\n".join(lines) + v7_txt)[:4000]

    def _format_v7(self, hours: float, now_ms: Optional[int], tz: Any) -> str:
        from datetime import datetime, timezone
        try:
            rows = self.v7_rows(hours, now_ms)
        except Exception:
            return ""
        if not rows:
            return ""
        out = ["", f"🧩 <b>Вариант 7 сработал за {hours:g}ч:</b> {len(rows)} сделок"]
        fin = [r for r in rows if r["alt_pct"] is not None]
        if fin:
            real = sum(float(r["real_pct"]) for r in fin)
            alt = sum(float(r["alt_pct"]) for r in fin)
            out.append(f"Сумма хода цены: с вариантом 7 <b>{real:+.2f}%</b>, без него было бы <b>{alt:+.2f}%</b> ({len(fin)} посчитано)")
        names = {"tp3": "тейк 3%", "eql": "полка EQL", "btc": "BTC разворот", "step": "ступень"}
        for r in rows[:8]:
            t = datetime.fromtimestamp(int(r["closed_ms"]) / 1000.0, tz=timezone.utc).astimezone(tz)
            sd = "L" if r["side"] == "LONG" else "S"
            mk = ", ".join(names.get(m, m) for m in str(r["marks"] or "").split(",") if m)
            oc = str(r["alt_outcome"] or "")
            alt = f"{_OUTCOME_ICON.get(oc, '…')} {oc} {float(r['alt_pct']):+.2f}%" if r["alt_pct"] is not None else "… считается"
            out.append(
                f"<code>{t:%d.%m %H:%M} {str(r['symbol']).replace('USDT', '')} {sd}</code> [{_esc(mk)}] "
                f"вышли {_esc(r['reason'])} {float(r['real_pct']):+.2f}% | без В7: {alt}"
            )
        out.append("<i>«Без В7» = та же сделка по старым правилам (тейк 4%, BE +0.30%, без полки и ступеней), без комиссий.</i>")
        return "\n".join(out)
