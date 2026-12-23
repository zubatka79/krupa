"""Thread-safe SQLite trade & state journal for L2_news (`data/ai_trader_v2/vika_trades.db`)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


def resolve_mode_db_path(db_path: str | Path, mode: str) -> Path:
    """Isolate mainnet/live SQLite state from demo/testnet automatically if default path is used."""
    p = Path(db_path)
    m = str(mode or "demo").strip().lower()
    stem_l = p.stem.lower()
    if m == "mainnet" and "mainnet" not in stem_l and "live" not in stem_l:
        return p.with_name(f"{p.stem}_mainnet{p.suffix}")
    if m == "live" and "live" not in stem_l and "mainnet" not in stem_l:
        return p.with_name(f"{p.stem}_live{p.suffix}")
    if m == "testnet" and "testnet" not in stem_l and "demo" in stem_l:
        return p.with_name(f"{p.stem}_testnet{p.suffix}")
    return p


class VikaJournal:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=30000")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    key_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    order_id TEXT,
                    entry_price REAL NOT NULL,
                    qty REAL NOT NULL,
                    margin_usd REAL NOT NULL,
                    reserved_margin_usd REAL NOT NULL DEFAULT 0.0,
                    leverage INTEGER NOT NULL,
                    tp_price REAL NOT NULL,
                    sl_price REAL NOT NULL,
                    be_trigger_price REAL NOT NULL,
                    be_lock_price REAL NOT NULL,
                    be_active INTEGER NOT NULL DEFAULT 0,
                    entry_bar_ts INTEGER NOT NULL,
                    expire_ts INTEGER NOT NULL DEFAULT 0,
                    opened_at INTEGER NOT NULL,
                    closed_at INTEGER,
                    exit_price REAL,
                    exit_reason TEXT,
                    pnl_usd REAL,
                    pnl_pct REAL,
                    filters_json TEXT,
                    dca_order_id TEXT DEFAULT '',
                    dca_price REAL NOT NULL DEFAULT 0.0,
                    dca_qty REAL NOT NULL DEFAULT 0.0,
                    dca_filled_qty REAL NOT NULL DEFAULT 0.0,
                    dca_margin_usd REAL NOT NULL DEFAULT 0.0,
                    dca_status TEXT NOT NULL DEFAULT 'NONE',
                    in_storm INTEGER NOT NULL DEFAULT 0,
                    tp_pct REAL NOT NULL DEFAULT 1.5,
                    trail_active INTEGER NOT NULL DEFAULT 0,
                    best_price REAL NOT NULL DEFAULT 0.0
                );
                CREATE TABLE IF NOT EXISTS daily_state (
                    day_utc TEXT PRIMARY KEY,
                    start_equity REAL NOT NULL,
                    halted INTEGER NOT NULL DEFAULT 0,
                    halt_notified INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS kv_state (
                    k TEXT PRIMARY KEY,
                    v TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pending_cancels (
                    order_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL
                );
                """
            )
            # Safe forward-compatible migration for existing pre-L2_news SQLite databases
            existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(positions)").fetchall()}
            migrations: List[Tuple[str, str]] = [
                ("reserved_margin_usd", "REAL NOT NULL DEFAULT 0.0"),
                ("dca_order_id", "TEXT DEFAULT ''"),
                ("dca_price", "REAL NOT NULL DEFAULT 0.0"),
                ("dca_qty", "REAL NOT NULL DEFAULT 0.0"),
                ("dca_filled_qty", "REAL NOT NULL DEFAULT 0.0"),
                ("dca_margin_usd", "REAL NOT NULL DEFAULT 0.0"),
                ("dca_status", "TEXT NOT NULL DEFAULT 'NONE'"),
                ("in_storm", "INTEGER NOT NULL DEFAULT 0"),
                ("tp_pct", "REAL NOT NULL DEFAULT 1.5"),
                ("trail_active", "INTEGER NOT NULL DEFAULT 0"),
                ("best_price", "REAL NOT NULL DEFAULT 0.0"),
            ]
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE positions ADD COLUMN {col_name} {col_def}")
            # Backfill reserved_margin_usd for legacy active rows
            conn.execute(
                "UPDATE positions SET reserved_margin_usd = margin_usd WHERE reserved_margin_usd <= 0 AND margin_usd > 0"
            )

    # --- KV state (pause, mode guard, cooldowns, AC 6h, Coin Probation, last processed bar) ---
    def get_kv(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT v FROM kv_state WHERE k = ?", (key,)).fetchone()
            return row["v"] if row else default

    def set_kv(self, key: str, val: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO kv_state (k, v) VALUES (?, ?)", (key, str(val)))

    def ensure_db_mode(self, mode: str) -> None:
        """Prevent accidental reuse of a Demo/Testnet SQLite DB in Mainnet (or vice versa)."""
        m = str(mode or "demo").strip().lower()
        if m not in ("demo", "testnet", "mainnet"):
            return
        existing = self.get_kv("db_mode", None)
        if existing is None or existing == "":
            self.set_kv("db_mode", m)
            return
        if existing.strip().lower() != m:
            raise RuntimeError(
                f"SQLite DB mode mismatch on {self.db_path}: DB belongs to mode='{existing}', "
                f"refusing to open in mode='{m}'! Use a separate db_path."
            )

    def add_pending_cancel(self, order_id: str, symbol: str, reason: str = "") -> None:
        oid = str(order_id or "").strip()
        if not oid:
            return
        now_ms = int(time.time() * 1000)
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO pending_cancels (order_id, symbol, reason, created_at) VALUES (?, ?, ?, ?)",
                (oid, str(symbol), str(reason), now_ms),
            )

    def get_pending_cancels(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM pending_cancels ORDER BY created_at ASC").fetchall()
            return [dict(r) for r in rows]

    def remove_pending_cancel(self, order_id: str) -> None:
        oid = str(order_id or "").strip()
        if not oid:
            return
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM pending_cancels WHERE order_id = ?", (oid,))

    def is_paused(self) -> bool:
        return self.get_kv("paused", "0") == "1"

    def set_paused(self, paused: bool) -> None:
        self.set_kv("paused", "1" if paused else "0")

    def get_deposit_pct_mode(self) -> int:
        v = self.get_kv("deposit_pct_mode", "100")
        return 50 if str(v) == "50" else 100

    def set_deposit_pct_mode(self, mode: int) -> int:
        val = 50 if int(mode) == 50 else 100
        self.set_kv("deposit_pct_mode", str(val))
        return val

    def get_dca_auto_mode(self) -> str:
        v = str(self.get_kv("dca_auto_mode", "AUTO") or "AUTO").upper()
        return "MANUAL" if v == "MANUAL" else "AUTO"

    def set_dca_auto_mode(self, mode: str) -> str:
        val = "MANUAL" if str(mode).upper() in ("MANUAL", "OFF", "0") else "AUTO"
        self.set_kv("dca_auto_mode", val)
        return val

    def get_slot_entry_mode(self) -> str:
        v = str(self.get_kv("slot_entry_mode", "100") or "100").upper()
        return "SPLIT" if v == "SPLIT" else "100"

    def set_slot_entry_mode(self, mode: str) -> str:
        val = "SPLIT" if str(mode).upper() == "SPLIT" else "100"
        self.set_kv("slot_entry_mode", val)
        return val

    def get_storm_slot_pct_mode(self) -> int:
        v = self.get_kv("storm_slot_pct_mode", "50")
        return 100 if str(v) == "100" else 50

    def set_storm_slot_pct_mode(self, mode: int) -> int:
        val = 100 if int(mode) == 100 else 50
        self.set_kv("storm_slot_pct_mode", str(val))
        return val

    def get_cooldown_until_ms(self, symbol: str, side: Optional[str] = None) -> int:
        if side:
            v = self.get_kv(f"cd_{symbol}_{side.upper()}", "")
            if v:
                return int(v)
        v = self.get_kv(f"cd_{symbol}", "0")
        return int(v or "0")

    def set_cooldown_until_ms(self, symbol: str, ts_ms: int, side: Optional[str] = None) -> None:
        if side:
            self.set_kv(f"cd_{symbol}_{side.upper()}", str(int(ts_ms)))
        else:
            self.set_kv(f"cd_{symbol}", str(int(ts_ms)))

    def get_last_signal_bar_ts(self, symbol: str, side: Optional[str] = None) -> int:
        if side:
            v = self.get_kv(f"sigbar_{symbol}_{side.upper()}", "0")
            return int(v or "0")
        v = self.get_kv(f"sigbar_{symbol}", "0")
        return int(v or "0")

    def set_last_signal_bar_ts(self, symbol: str, bar_ts: int, side: Optional[str] = None) -> None:
        if side:
            self.set_kv(f"sigbar_{symbol}_{side.upper()}", str(int(bar_ts)))
        else:
            self.set_kv(f"sigbar_{symbol}", str(int(bar_ts)))

    # --- Anti-Cascade 6h Pause (Hard SL ONLY, separated by LONG / SHORT) ---
    def get_ac_pause_until_ms(self, side: str) -> int:
        v = self.get_kv(f"ac_pause_{side.upper()}", "0")
        return int(v or "0")

    def clear_ac_pause(self, side: str) -> bool:
        """Lift ONLY the AC pause of one side. Coin cooldowns / Probation are not touched."""
        was = self.get_ac_pause_until_ms(side) > int(time.time() * 1000)
        self.set_kv(f"ac_pause_{side.upper()}", "0")
        return was

    def set_ac_pause_until_ms(self, side: str, ts_ms: int) -> None:
        cur = self.get_ac_pause_until_ms(side)
        self.set_kv(f"ac_pause_{side.upper()}", str(max(cur, int(ts_ms))))

    def clear_ac_pauses(self) -> None:
        self.set_kv("ac_pause_LONG", "0")
        self.set_kv("ac_pause_SHORT", "0")

    def run_one_time_ac_reset(self, flag_key: str = "ac_reset_20261202_done") -> bool:
        if self.get_kv(flag_key, "0") == "1":
            return False
        self.clear_ac_pauses()
        self.set_kv(flag_key, "1")
        return True

    def run_one_time_m2_slot12_migration(self, flag_key: str = "m2_slot12_migration_20261202_done") -> bool:
        """One-time migration to M2_slot12_base runtime defaults (SPLIT + AUTO-DCA + 100% deposit)."""
        if self.get_kv(flag_key, "0") == "1":
            return False
        self.set_slot_entry_mode("SPLIT")
        self.set_dca_auto_mode("AUTO")
        self.set_deposit_pct_mode(100)
        self.set_kv(flag_key, "1")
        return True

    def run_one_time_v2_var5_slot100_migration(self, flag_key: str = "v2_var5_slot100_migration_20261207_done") -> bool:
        """One-time migration to Variant 5 runtime defaults (100% single-order slot entry + 100% deposit)."""
        if self.get_kv(flag_key, "0") == "1":
            return False
        self.set_slot_entry_mode("100")
        self.set_deposit_pct_mode(100)
        self.set_kv(flag_key, "1")
        return True

    # --- Coin Probation (2 Hard SLs within 21d -> 14d quarantine; Hard SL ONLY) ---
    def get_coin_probation_until_ms(self, symbol: str) -> int:
        v = self.get_kv(f"prob_until_{symbol}", "0")
        return int(v or "0")

    def record_coin_hard_sl(
        self,
        symbol: str,
        now_ms: int,
        *,
        window_days: int = 21,
        threshold: int = 2,
        pause_days: int = 14,
    ) -> Tuple[bool, int, int]:
        """
        Record a Hard SL for `symbol`. Returns (triggered_probation, sl_count_in_window, pause_until_ms).
        NEVER called on BE exits!
        """
        window_ms = int(window_days * 86_400_000)
        raw = self.get_kv(f"sl_hist_{symbol}", "[]") or "[]"
        try:
            hist = [int(x) for x in json.loads(raw) if (now_ms - int(x)) <= window_ms]
        except Exception:
            hist = []
        hist.append(int(now_ms))
        if len(hist) >= threshold:
            until_ms = max(self.get_coin_probation_until_ms(symbol), int(now_ms + pause_days * 86_400_000))
            self.set_kv(f"prob_until_{symbol}", str(until_ms))
            self.set_kv(f"sl_hist_{symbol}", "[]")
            return True, len(hist), until_ms
        self.set_kv(f"sl_hist_{symbol}", json.dumps(hist))
        return False, len(hist), 0

    def get_all_active_probations(self, now_ms: Optional[int] = None) -> List[Tuple[str, int]]:
        cur = int(now_ms if now_ms is not None else time.time() * 1000)
        out: List[Tuple[str, int]] = []
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT k, v FROM kv_state WHERE k LIKE 'prob_until_%'").fetchall()
            for r in rows:
                try:
                    until_ms = int(r["v"])
                    if until_ms > cur:
                        out.append((r["k"].replace("prob_until_", "", 1), until_ms))
                except Exception:
                    continue
        out.sort(key=lambda x: x[1])
        return out

    # --- Daily UTC Risk State (-6.0%) ---
    @staticmethod
    def today_utc() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def ensure_daily_state(self, current_equity: float) -> Dict[str, Any]:
        day = self.today_utc()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM daily_state WHERE day_utc = ?", (day,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO daily_state (day_utc, start_equity, halted, halt_notified) VALUES (?, ?, 0, 0)",
                    (day, float(current_equity)),
                )
                return {"day_utc": day, "start_equity": float(current_equity), "halted": False, "halt_notified": False}
            return {
                "day_utc": row["day_utc"],
                "start_equity": float(row["start_equity"]),
                "halted": bool(row["halted"]),
                "halt_notified": bool(row["halt_notified"]),
            }

    def mark_daily_halted(self, notified: bool = True) -> None:
        day = self.today_utc()
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE daily_state SET halted = 1, halt_notified = ? WHERE day_utc = ?",
                (1 if notified else 0, day),
            )

    def clear_daily_halted(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE daily_state SET halted = 0, halt_notified = 0 WHERE halted != 0 OR halt_notified != 0")

    def is_daily_halted(self) -> bool:
        """True if today's (UTC) daily stop is active."""
        day = self.today_utc()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT halted FROM daily_state WHERE day_utc = ?", (day,)).fetchone()
            return bool(row is not None and int(row["halted"]) != 0)

    def reset_daily_stop_only(self, current_equity: float) -> bool:
        """Lift ONLY today's daily stop and restart the day's count from `current_equity`.
        AC pauses, Probation, cooldowns and SL history are NOT touched. Returns True if a stop was active."""
        day = self.today_utc()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT halted, halt_notified FROM daily_state WHERE day_utc = ?", (day,)).fetchone()
            was_active = bool(row is not None and (int(row["halted"]) != 0 or int(row["halt_notified"]) != 0))
            if row is None:
                return False
            if was_active and float(current_equity) > 0:
                conn.execute(
                    "UPDATE daily_state SET start_equity = ?, halted = 0, halt_notified = 0 WHERE day_utc = ?",
                    (float(current_equity), day),
                )
            elif was_active:
                conn.execute("UPDATE daily_state SET halted = 0, halt_notified = 0 WHERE day_utc = ?", (day,))
            return was_active

    def reset_all_entry_locks(
        self,
        *,
        current_equity: Optional[float] = None,
        now_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Atomically clear all local entry locks (daily stop, AC 6h, Probation, cooldowns, SL history)
        without touching any open positions or exchange orders.
        Returns a summary of which locks were active and cleared.
        """
        cur = int(now_ms if now_ms is not None else time.time() * 1000)
        day = self.today_utc()
        daily_stop_cleared = False
        ac_cleared: List[str] = []
        prob_cleared: List[str] = []
        cd_cleared: List[str] = []
        sl_hist_cleared = 0

        with self._lock, self._connect() as conn:
            # 1. Daily stop (daily_loss_limit_pct, UTC day)
            row = conn.execute("SELECT halted, halt_notified FROM daily_state WHERE day_utc = ?", (day,)).fetchone()
            if row is not None and (int(row["halted"]) != 0 or int(row["halt_notified"]) != 0):
                daily_stop_cleared = True
            if current_equity is not None and float(current_equity) > 0 and daily_stop_cleared:
                conn.execute(
                    "UPDATE daily_state SET start_equity = ?, halted = 0, halt_notified = 0 WHERE day_utc = ?",
                    (float(current_equity), day),
                )
            conn.execute("UPDATE daily_state SET halted = 0, halt_notified = 0 WHERE halted != 0 OR halt_notified != 0")

            # 2. AC 6h pauses (LONG / SHORT)
            for side_u in ("LONG", "SHORT"):
                r = conn.execute("SELECT v FROM kv_state WHERE k = ?", (f"ac_pause_{side_u}",)).fetchone()
                try:
                    if r is not None and int(r["v"] or "0") > cur:
                        ac_cleared.append(side_u)
                except Exception:
                    pass
                conn.execute("INSERT OR REPLACE INTO kv_state (k, v) VALUES (?, '0')", (f"ac_pause_{side_u}",))

            # 3. Coin Probation (prob_until_* and sl_hist_*)
            for r in conn.execute("SELECT k, v FROM kv_state WHERE k LIKE 'prob_until_%'").fetchall():
                sym = str(r["k"]).replace("prob_until_", "", 1)
                try:
                    if int(r["v"] or "0") > cur:
                        prob_cleared.append(sym)
                except Exception:
                    pass
                conn.execute("DELETE FROM kv_state WHERE k = ?", (r["k"],))
            for r in conn.execute("SELECT k, v FROM kv_state WHERE k LIKE 'sl_hist_%'").fetchall():
                if str(r["v"] or "[]").strip() not in ("", "[]"):
                    sl_hist_cleared += 1
                conn.execute("DELETE FROM kv_state WHERE k = ?", (r["k"],))

            # 4. Post-close cooldowns (cd_*) and per-coin post-SL cooldowns (coin_sl_cd_*)
            for r in conn.execute("SELECT k, v FROM kv_state WHERE k LIKE 'cd_%' OR k LIKE 'coin_sl_cd_%'").fetchall():
                k_name = str(r["k"])
                try:
                    if int(r["v"] or "0") > cur:
                        cd_cleared.append(k_name.replace("coin_sl_cd_", "SL:", 1).replace("cd_", "", 1))
                except Exception:
                    pass
                conn.execute("DELETE FROM kv_state WHERE k = ?", (k_name,))

        prob_cleared.sort()
        cd_cleared.sort()
        return {
            "daily_stop": daily_stop_cleared,
            "ac_pauses": ac_cleared,
            "probations": prob_cleared,
            "cooldowns": cd_cleared,
            "sl_histories_cleared": sl_hist_cleared,
        }

    # --- Positions lifecycle ---
    def add_position(
        self,
        *,
        symbol: str,
        side: str,
        key_name: str,
        status: str,
        order_id: str,
        entry_price: float,
        qty: float,
        margin_usd: float,
        leverage: int,
        tp_price: float,
        sl_price: float,
        be_trigger_price: float,
        be_lock_price: float,
        entry_bar_ts: int,
        expire_ts: int,
        filters: Dict[str, Any],
        reserved_margin_usd: Optional[float] = None,
        dca_order_id: str = "",
        dca_price: float = 0.0,
        dca_qty: float = 0.0,
        dca_filled_qty: float = 0.0,
        dca_margin_usd: float = 0.0,
        dca_status: str = "NONE",
        in_storm: bool = False,
        tp_pct: float = 1.5,
    ) -> int:
        now_ms = int(time.time() * 1000)
        res_m = float(reserved_margin_usd if reserved_margin_usd is not None else margin_usd)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO positions (
                    symbol, side, key_name, status, order_id,
                    entry_price, qty, margin_usd, reserved_margin_usd, leverage,
                    tp_price, sl_price, be_trigger_price, be_lock_price, be_active,
                    entry_bar_ts, expire_ts, opened_at, filters_json,
                    dca_order_id, dca_price, dca_qty, dca_filled_qty, dca_margin_usd, dca_status, in_storm, tp_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol, side, key_name, status, order_id,
                    float(entry_price), float(qty), float(margin_usd), res_m, int(leverage),
                    float(tp_price), float(sl_price), float(be_trigger_price), float(be_lock_price),
                    int(entry_bar_ts), int(expire_ts), now_ms, json.dumps(filters, ensure_ascii=False),
                    str(dca_order_id), float(dca_price), float(dca_qty), float(dca_filled_qty), float(dca_margin_usd),
                    str(dca_status), 1 if in_storm else 0, float(tp_pct),
                ),
            )
            return int(cur.lastrowid)

    def get_active_positions(self) -> List[Dict[str, Any]]:
        """Return all PENDING_OPEN, PENDING, or OPEN positions."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM positions WHERE status IN ('PENDING_OPEN', 'PENDING', 'OPEN') ORDER BY id ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_position_by_id(self, pos_id: int) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM positions WHERE id = ?", (int(pos_id),)).fetchone()
            return dict(row) if row else None

    def get_pending_open_positions(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM positions WHERE status = 'PENDING_OPEN' ORDER BY id ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def set_order_id(self, pos_id: int, order_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE positions SET order_id = ? WHERE id = ?",
                (str(order_id), int(pos_id)),
            )

    def finalize_pending_open(
        self,
        pos_id: int,
        *,
        order_id: str,
        entry_price: float,
        qty: float,
        margin_usd: float,
        reserved_margin_usd: float,
        tp_price: float,
        sl_price: float,
        be_trigger_price: float,
        be_lock_price: float,
        dca_order_id: str,
        dca_price: float,
        dca_qty: float,
        dca_margin_usd: float,
        dca_status: str,
        dca_filled_qty: float = 0.0,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE positions
                SET status = 'OPEN', order_id = ?, entry_price = ?, qty = ?, margin_usd = ?, reserved_margin_usd = ?,
                    tp_price = ?, sl_price = ?, be_trigger_price = ?, be_lock_price = ?,
                    dca_order_id = ?, dca_price = ?, dca_qty = ?, dca_margin_usd = ?, dca_status = ?, dca_filled_qty = ?
                WHERE id = ?
                """,
                (
                    str(order_id), float(entry_price), float(qty), float(margin_usd), float(reserved_margin_usd),
                    float(tp_price), float(sl_price), float(be_trigger_price), float(be_lock_price),
                    str(dca_order_id), float(dca_price), float(dca_qty), float(dca_margin_usd), str(dca_status),
                    float(dca_filled_qty), int(pos_id),
                ),
            )

    def get_open_positions(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM positions WHERE status = 'OPEN' ORDER BY id ASC").fetchall()
            return [dict(r) for r in rows]

    def mark_open(self, pos_id: int, fill_price: float, fill_qty: float, margin_usd: float) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE positions SET status = 'OPEN', entry_price = ?, qty = ?, margin_usd = ? WHERE id = ?",
                (float(fill_price), float(fill_qty), float(margin_usd), int(pos_id)),
            )

    def update_open_fill(
        self,
        pos_id: int,
        fill_price: float,
        fill_qty: float,
        margin_usd: float,
        clear_order_id: bool = False,
    ) -> None:
        with self._lock, self._connect() as conn:
            if clear_order_id:
                conn.execute(
                    "UPDATE positions SET status = 'OPEN', entry_price = ?, qty = ?, margin_usd = ?, order_id = '' WHERE id = ?",
                    (float(fill_price), float(fill_qty), float(margin_usd), int(pos_id)),
                )
            else:
                conn.execute(
                    "UPDATE positions SET status = 'OPEN', entry_price = ?, qty = ?, margin_usd = ? WHERE id = ?",
                    (float(fill_price), float(fill_qty), float(margin_usd), int(pos_id)),
                )

    def update_dca_partial(
        self,
        pos_id: int,
        *,
        new_entry_price: float,
        new_qty: float,
        new_margin_usd: float,
        new_reserved_margin_usd: float,
        new_tp_price: float,
        new_be_trigger_price: float,
        new_be_lock_price: float,
        dca_filled_qty: float,
    ) -> None:
        """Record a partial Leg-2 DCA fill while the remaining DCA limit is still resting in the book."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE positions
                SET entry_price = ?, qty = ?, margin_usd = ?, reserved_margin_usd = ?,
                    tp_price = ?, be_trigger_price = ?, be_lock_price = ?,
                    dca_filled_qty = ?
                WHERE id = ?
                """,
                (
                    float(new_entry_price), float(new_qty), float(new_margin_usd), float(new_reserved_margin_usd),
                    float(new_tp_price), float(new_be_trigger_price), float(new_be_lock_price),
                    float(dca_filled_qty), int(pos_id),
                ),
            )

    def update_dca_filled(
        self,
        pos_id: int,
        *,
        new_entry_price: float,
        new_qty: float,
        new_margin_usd: float,
        new_tp_price: float,
        new_be_trigger_price: float,
        new_be_lock_price: float,
        dca_status: str = "FILLED",
        dca_filled_qty: Optional[float] = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            if dca_filled_qty is not None:
                conn.execute(
                    """
                    UPDATE positions
                    SET entry_price = ?, qty = ?, margin_usd = ?, reserved_margin_usd = ?,
                        tp_price = ?, be_trigger_price = ?, be_lock_price = ?,
                        dca_order_id = '', dca_status = ?, dca_filled_qty = ?
                    WHERE id = ?
                    """,
                    (
                        float(new_entry_price), float(new_qty), float(new_margin_usd), float(new_margin_usd),
                        float(new_tp_price), float(new_be_trigger_price), float(new_be_lock_price),
                        str(dca_status), float(dca_filled_qty), int(pos_id),
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE positions
                    SET entry_price = ?, qty = ?, margin_usd = ?, reserved_margin_usd = ?,
                        tp_price = ?, be_trigger_price = ?, be_lock_price = ?,
                        dca_order_id = '', dca_status = ?
                    WHERE id = ?
                    """,
                    (
                        float(new_entry_price), float(new_qty), float(new_margin_usd), float(new_margin_usd),
                        float(new_tp_price), float(new_be_trigger_price), float(new_be_lock_price),
                        str(dca_status), int(pos_id),
                    ),
                )

    def update_partial_tp_reduce(
        self,
        pos_id: int,
        *,
        new_qty: float,
        new_margin_usd: float,
        cancel_dca: bool = True,
    ) -> None:
        """Update remaining size/margin after a partial Limit TP fill and optionally retire pending DCA."""
        with self._lock, self._connect() as conn:
            if cancel_dca:
                conn.execute(
                    """
                    UPDATE positions
                    SET qty = ?, margin_usd = ?, reserved_margin_usd = ?,
                        dca_order_id = '',
                        dca_status = CASE WHEN dca_status = 'PENDING' THEN 'CANCELLED_TP_PARTIAL' ELSE dca_status END
                    WHERE id = ?
                    """,
                    (float(new_qty), float(new_margin_usd), float(new_margin_usd), int(pos_id)),
                )
            else:
                conn.execute(
                    "UPDATE positions SET qty = ?, margin_usd = ?, reserved_margin_usd = ? WHERE id = ?",
                    (float(new_qty), float(new_margin_usd), float(new_margin_usd), int(pos_id)),
                )

    def get_last_closed_by_key(self, key_name: str) -> Optional[Dict[str, Any]]:
        """Last closed position with this key (own-rules cooldown after a stop)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM positions WHERE key_name = ? AND status = 'CLOSED' AND closed_at IS NOT NULL ORDER BY closed_at DESC LIMIT 1",
                (str(key_name),),
            ).fetchone()
        return dict(row) if row else None

    def get_last_closed_at_ms(self, symbol: str, exclude_pos_id: Optional[int] = None) -> int:
        with self._lock, self._connect() as conn:
            if exclude_pos_id is not None:
                row = conn.execute(
                    "SELECT MAX(closed_at) AS max_ts FROM positions WHERE symbol = ? AND status = 'CLOSED' AND id != ?",
                    (symbol, int(exclude_pos_id)),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT MAX(closed_at) AS max_ts FROM positions WHERE symbol = ? AND status = 'CLOSED'",
                    (symbol,),
                ).fetchone()
            return int(row["max_ts"]) if (row and row["max_ts"] is not None) else 0

    def mark_dca_cancelled(self, pos_id: int, status: str, new_reserved_margin_usd: float) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE positions SET dca_order_id = '', dca_status = ?, reserved_margin_usd = ? WHERE id = ?",
                (str(status), float(new_reserved_margin_usd), int(pos_id)),
            )

    def mark_be_active(
        self,
        pos_id: int,
        new_sl: float,
        *,
        cancel_dca: bool = False,
        new_reserved_margin_usd: Optional[float] = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            if cancel_dca:
                if new_reserved_margin_usd is not None:
                    conn.execute(
                        """
                        UPDATE positions
                        SET be_active = 1, sl_price = ?, dca_order_id = '', dca_status = 'CANCELLED_BE', reserved_margin_usd = ?
                        WHERE id = ?
                        """,
                        (float(new_sl), float(new_reserved_margin_usd), int(pos_id)),
                    )
                else:
                    conn.execute(
                        "UPDATE positions SET be_active = 1, sl_price = ?, dca_order_id = '', dca_status = 'CANCELLED_BE' WHERE id = ?",
                        (float(new_sl), int(pos_id)),
                    )
            else:
                conn.execute(
                    "UPDATE positions SET be_active = 1, sl_price = ? WHERE id = ?",
                    (float(new_sl), int(pos_id)),
                )

    def get_coin_sl_cooldown_until_ms(self, symbol: str) -> int:
        v = self.get_kv(f"coin_sl_cd_{symbol}", "0")
        return int(v or "0")

    def set_coin_sl_cooldown_until_ms(self, symbol: str, until_ms: int) -> None:
        cur = self.get_coin_sl_cooldown_until_ms(symbol)
        self.set_kv(f"coin_sl_cd_{symbol}", str(max(cur, int(until_ms))))

    def update_position_trailing(
        self,
        pos_id: int,
        *,
        best_price: float,
        new_sl: Optional[float] = None,
        trail_active: Optional[bool] = None,
    ) -> None:
        """Persist Variant A closed-15m trailing stop best_price, trail_active, and updated server SL."""
        with self._lock, self._connect() as conn:
            if new_sl is not None and trail_active is not None:
                conn.execute(
                    "UPDATE positions SET best_price = ?, sl_price = ?, trail_active = ?, be_active = CASE WHEN ? = 1 THEN 1 ELSE be_active END WHERE id = ?",
                    (float(best_price), float(new_sl), 1 if trail_active else 0, 1 if trail_active else 0, int(pos_id)),
                )
            elif new_sl is not None:
                conn.execute(
                    "UPDATE positions SET best_price = ?, sl_price = ? WHERE id = ?",
                    (float(best_price), float(new_sl), int(pos_id)),
                )
            else:
                conn.execute(
                    "UPDATE positions SET best_price = ? WHERE id = ?",
                    (float(best_price), int(pos_id)),
                )

    def mark_cancelled(self, pos_id: int, reason: str = "TTL_EXPIRED") -> None:
        now_ms = int(time.time() * 1000)
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE positions SET status = 'CANCELLED', closed_at = ?, exit_reason = ?, dca_order_id = '' WHERE id = ?",
                (now_ms, reason, int(pos_id)),
            )

    def mark_closed(
        self, pos_id: int, exit_price: float, exit_reason: str, pnl_usd: float, pnl_pct: float
    ) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE positions
                SET status = 'CLOSED', closed_at = ?, exit_price = ?, exit_reason = ?, pnl_usd = ?, pnl_pct = ?, dca_order_id = ''
                WHERE id = ?
                """,
                (now_ms, float(exit_price), exit_reason, float(pnl_usd), float(pnl_pct), int(pos_id)),
            )

    def record_position_exit_atomic(
        self,
        *,
        pos_id: int,
        symbol: str,
        side: str,
        now_ms: int,
        exit_price: float,
        exit_reason: str,
        pnl_usd: float,
        pnl_pct: float,
        cooldown_until_ms: int,
        is_hard_sl: bool = False,
        ac_pause_until_ms: int = 0,
        probation_window_days: int = 21,
        probation_threshold: int = 2,
        probation_pause_days: int = 14,
        write_cooldown: bool = True,
    ) -> Tuple[bool, int, int]:
        """Atomically persist position close + cooldown + AC 6h + Coin Probation in ONE SQLite transaction."""
        side_u = side.upper()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE positions
                SET status = 'CLOSED', closed_at = ?, exit_price = ?, exit_reason = ?, pnl_usd = ?, pnl_pct = ?, dca_order_id = ''
                WHERE id = ?
                """,
                (int(now_ms), float(exit_price), str(exit_reason), float(pnl_usd), float(pnl_pct), int(pos_id)),
            )
            if write_cooldown:
                conn.execute(
                    "INSERT OR REPLACE INTO kv_state (k, v) VALUES (?, ?)",
                    (f"cd_{symbol}_{side_u}", str(int(cooldown_until_ms))),
                )
            if not is_hard_sl:
                return False, 0, 0
            return self._register_hard_sl(
                conn,
                symbol=symbol,
                side_u=side_u,
                event_ms=int(now_ms),
                ac_pause_until_ms=ac_pause_until_ms,
                probation_window_days=probation_window_days,
                probation_threshold=probation_threshold,
                probation_pause_days=probation_pause_days,
            )

    @staticmethod
    def _register_hard_sl(
        conn: sqlite3.Connection,
        *,
        symbol: str,
        side_u: str,
        event_ms: int,
        ac_pause_until_ms: int,
        probation_window_days: int,
        probation_threshold: int,
        probation_pause_days: int,
    ) -> Tuple[bool, int, int]:
        ac_key = f"ac_pause_{side_u}"
        ac_row = conn.execute("SELECT v FROM kv_state WHERE k = ?", (ac_key,)).fetchone()
        cur_ac = int(ac_row["v"] or "0") if ac_row else 0
        conn.execute(
            "INSERT OR REPLACE INTO kv_state (k, v) VALUES (?, ?)",
            (ac_key, str(max(cur_ac, int(ac_pause_until_ms)))),
        )

        window_ms = int(probation_window_days * 86_400_000)
        sl_key = f"sl_hist_{symbol}"
        prob_key = f"prob_until_{symbol}"
        sl_row = conn.execute("SELECT v FROM kv_state WHERE k = ?", (sl_key,)).fetchone()
        raw_hist = sl_row["v"] if sl_row else "[]"
        try:
            hist = [int(x) for x in json.loads(raw_hist or "[]") if (event_ms - int(x)) <= window_ms]
        except Exception:
            hist = []
        hist.append(int(event_ms))

        if len(hist) >= probation_threshold:
            prob_row = conn.execute("SELECT v FROM kv_state WHERE k = ?", (prob_key,)).fetchone()
            cur_prob = int(prob_row["v"] or "0") if prob_row else 0
            until_ms = max(cur_prob, int(event_ms + probation_pause_days * 86_400_000))
            conn.execute("INSERT OR REPLACE INTO kv_state (k, v) VALUES (?, ?)", (prob_key, str(until_ms)))
            conn.execute("INSERT OR REPLACE INTO kv_state (k, v) VALUES (?, ?)", (sl_key, "[]"))
            return True, len(hist), until_ms

        conn.execute("INSERT OR REPLACE INTO kv_state (k, v) VALUES (?, ?)", (sl_key, json.dumps(hist)))
        return False, len(hist), 0

    def get_sync_missing_closed(self, since_ms: int) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM positions WHERE status = 'CLOSED' AND exit_reason = 'SYNC_MISSING' AND closed_at >= ? ORDER BY id",
                (int(since_ms),),
            ).fetchall()
            return [dict(r) for r in rows]

    def apply_backfilled_exit(
        self,
        *,
        pos_id: int,
        symbol: str,
        side: str,
        closed_at_ms: int,
        exit_price: float,
        exit_reason: str,
        pnl_usd: float,
        pnl_pct: float,
        is_hard_sl: bool = False,
        ac_pause_until_ms: int = 0,
        probation_window_days: int = 21,
        probation_threshold: int = 2,
        probation_pause_days: int = 14,
    ) -> Optional[Tuple[bool, int, int]]:
        """Replace a SYNC_MISSING exit with the real closedPnl result; None if the row is no longer SYNC_MISSING."""
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE positions
                SET exit_price = ?, exit_reason = ?, pnl_usd = ?, pnl_pct = ?
                WHERE id = ? AND status = 'CLOSED' AND exit_reason = 'SYNC_MISSING'
                """,
                (float(exit_price), str(exit_reason), float(pnl_usd), float(pnl_pct), int(pos_id)),
            )
            if cur.rowcount == 0:
                return None
            if not is_hard_sl:
                return False, 0, 0
            return self._register_hard_sl(
                conn,
                symbol=symbol,
                side_u=side.upper(),
                event_ms=int(closed_at_ms),
                ac_pause_until_ms=ac_pause_until_ms,
                probation_window_days=probation_window_days,
                probation_threshold=probation_threshold,
                probation_pause_days=probation_pause_days,
            )

    def get_recent_sync_missing(self, now_ms: Optional[int] = None, max_age_ms: int = 3_600_000) -> List[Dict[str, Any]]:
        cur = int(now_ms if now_ms is not None else time.time() * 1000)
        cutoff = cur - int(max_age_ms)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM positions
                WHERE status = 'CLOSED' AND exit_reason = 'SYNC_MISSING' AND COALESCE(closed_at, 0) >= ?
                ORDER BY closed_at ASC
                """,
                (cutoff,),
            ).fetchall()
            return [dict(r) for r in rows]

    def upgrade_sync_missing_exit_atomic(
        self,
        *,
        pos_id: int,
        symbol: str,
        side: str,
        now_ms: int,
        exit_price: float,
        exit_reason: str,
        pnl_usd: float,
        pnl_pct: float,
        is_hard_sl: bool = False,
        ac_pause_until_ms: int = 0,
        probation_window_days: int = 21,
        probation_threshold: int = 2,
        probation_pause_days: int = 14,
    ) -> Tuple[bool, bool, int, int]:
        """
        Atomically upgrade a SYNC_MISSING row once delayed Bybit closedPnl settles.
        Returns (upgraded, triggered_probation, sl_count_in_window, prob_until_ms).
        """
        side_u = side.upper()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE positions
                SET exit_price = ?, exit_reason = ?, pnl_usd = ?, pnl_pct = ?
                WHERE id = ? AND status = 'CLOSED' AND exit_reason = 'SYNC_MISSING'
                """,
                (float(exit_price), str(exit_reason), float(pnl_usd), float(pnl_pct), int(pos_id)),
            )
            if cur.rowcount == 0:
                return False, False, 0, 0
            if not is_hard_sl:
                return True, False, 0, 0

            ac_key = f"ac_pause_{side_u}"
            ac_row = conn.execute("SELECT v FROM kv_state WHERE k = ?", (ac_key,)).fetchone()
            cur_ac = int(ac_row["v"] or "0") if ac_row else 0
            conn.execute(
                "INSERT OR REPLACE INTO kv_state (k, v) VALUES (?, ?)",
                (ac_key, str(max(cur_ac, int(ac_pause_until_ms)))),
            )

            window_ms = int(probation_window_days * 86_400_000)
            sl_key = f"sl_hist_{symbol}"
            prob_key = f"prob_until_{symbol}"
            sl_row = conn.execute("SELECT v FROM kv_state WHERE k = ?", (sl_key,)).fetchone()
            raw_hist = sl_row["v"] if sl_row else "[]"
            try:
                hist = [int(x) for x in json.loads(raw_hist or "[]") if (now_ms - int(x)) <= window_ms]
            except Exception:
                hist = []
            hist.append(int(now_ms))

            if len(hist) >= probation_threshold:
                prob_row = conn.execute("SELECT v FROM kv_state WHERE k = ?", (prob_key,)).fetchone()
                cur_prob = int(prob_row["v"] or "0") if prob_row else 0
                until_ms = max(cur_prob, int(now_ms + probation_pause_days * 86_400_000))
                conn.execute("INSERT OR REPLACE INTO kv_state (k, v) VALUES (?, ?)", (prob_key, str(until_ms)))
                conn.execute("INSERT OR REPLACE INTO kv_state (k, v) VALUES (?, ?)", (sl_key, "[]"))
                return True, True, len(hist), until_ms

            conn.execute("INSERT OR REPLACE INTO kv_state (k, v) VALUES (?, ?)", (sl_key, json.dumps(hist)))
            return True, False, len(hist), 0

    def get_recent_closed(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM positions WHERE status = 'CLOSED' ORDER BY closed_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_closed_since(self, since_ms: int) -> List[Dict[str, Any]]:
        """All trades closed at or after `since_ms`, oldest first (read only)."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM positions WHERE status = 'CLOSED' AND closed_at >= ? ORDER BY closed_at, id",
                (int(since_ms),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_rolling_quality(self, window: int = 50) -> Dict[str, Any]:
        """Last `window` closed trades since the stats reset (same base as "Итого", SYNC_MISSING excluded):
        win rate and hard-stop rate in %."""
        base = self.get_stats_baseline_ms()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT pnl_usd, exit_reason FROM positions WHERE status = 'CLOSED' "
                "AND COALESCE(exit_reason, '') != 'SYNC_MISSING' AND COALESCE(closed_at, 0) > ? "
                "ORDER BY closed_at DESC, id DESC LIMIT ?",
                (int(base), int(window)),
            ).fetchall()
        n = len(rows)
        wins = sum(1 for r in rows if float(r["pnl_usd"] or 0.0) > 0)
        sl_n = sum(1 for r in rows if r["exit_reason"] in ("SL", "HARD_SL", "EQL_SL", "OWN_SL"))
        return {
            "trades": n,
            "wr": round(wins / n * 100.0, 1) if n else 0.0,
            "sl_rate": round(sl_n / n * 100.0, 1) if n else 0.0,
        }

    STATS_BASELINE_KEY = "stats_baseline_ms"

    def reset_stats_baseline(self, now_ms: Optional[int] = None) -> int:
        """Zero the *displayed* statistics: only trades closed after this moment are counted.
        Does NOT delete any rows and does NOT touch pauses, cooldowns, probation or open positions."""
        cur = int(now_ms if now_ms is not None else time.time() * 1000)
        self.set_kv(self.STATS_BASELINE_KEY, str(cur))
        return cur

    def get_stats_baseline_ms(self) -> int:
        try:
            return int(self.get_kv(self.STATS_BASELINE_KEY, "0") or "0")
        except Exception:
            return 0

    def get_total_realized_stats(self, since_baseline: bool = True) -> Dict[str, Any]:
        base = self.get_stats_baseline_ms() if since_baseline else 0
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT pnl_usd, exit_reason FROM positions WHERE status = 'CLOSED' "
                "AND COALESCE(exit_reason, '') != 'SYNC_MISSING' AND COALESCE(closed_at, 0) > ?",
                (int(base),),
            ).fetchall()
            n = len(rows)
            pnl = sum(float(r["pnl_usd"] or 0.0) for r in rows)
            wins = sum(1 for r in rows if float(r["pnl_usd"] or 0.0) > 0)
            sl_n = sum(1 for r in rows if r["exit_reason"] in ("SL", "HARD_SL", "EQL_SL", "OWN_SL"))
            be_n = sum(1 for r in rows if r["exit_reason"] == "BE")
            return {
                "trades": n,
                "total": n,
                "pnl_usd": round(pnl, 2),
                "wr": round(wins / n * 100.0, 1) if n else 0.0,
                "sl": sl_n,
                "be": be_n,
            }
