"""
Production Runner for L2_news Hybrid (All-Thick-18: 18 LONG + 18 SHORT on one Bybit Demo account).

Certified Step 17 Configuration:
  - 5x12% margin, 15x Isolated, cap $5,000 ($2,500 in VolStorm 1D ATR > 4%), Bybit reserve <= 85%
  - BTC 4H V1 + strictly closed previous-UTC-day 1D EMA20 & 1D ATR(14)
  - Live Retail L/S Ratio filter (|z| < 1.0) via Bybit V5 /v5/market/account-ratio?period=1h
  - AntiSalvo (<=2 LONG/bar, <=2 SHORT/bar, <=5 same direction, <=2 same key)
  - 2-Step Limit DCA (35/65 normal, 30/70 storm) + BE +0.30% (cancels pending DCA limit, never triggers AC/Probation)
  - US Macro Calendar blackout [T-60m .. T+45m] UTC from config/macro_events_utc.json

Modes:
  --demo          Bybit Demo Trading (api-demo.bybit.com) — default from config_ai_trader.json
  --testnet       Bybit Testnet (api-testnet.bybit.com)
  --paper         Paper simulation (no orders sent; live public mainnet data)
  --live          Bybit Mainnet, real money (BYBIT_API_KEY / BYBIT_API_SECRET, journal *_live.db)
  no flag         mode from BYBIT_MODE (demo | testnet | paper | live), else from the config
  --dry-run-check Verify live Bybit data, BTC 4H+1D regime, Retail L/S, macro calendar & 15x sizing, then exit.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace
import concurrent.futures
import json
import logging
import html
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_trader_v2 import spike_filter as SPK
from ai_trader_v2.btc_rsi_filter import R3Config, btc_rsi_last_closed, r3_blocks
from ai_trader_v2.btc_chase_filter import ChaseConfig, OversoldConfig, btc_move_last_closed, btc_stochk_last_closed, chase_blocks, hours_block, oversold_blocks
from ai_trader_v2.diagnostics import BotDiagnostics
from ai_trader_v2 import quality_monitor as QM
from ai_trader_v2 import news_watch as NW
from ai_trader_v2 import pattern_scanner as PATS
from ai_trader_v2 import book_bot as BOOKS
from ai_trader_v2 import key_bot as KEYS
from ai_trader_v2 import main_paper as MPAPER
from ai_trader_v2 import reversal_scanner as RS
from ai_trader_v2 import rule_scanner as RULES
from ai_trader_v2 import variant7 as V7
from ai_trader_v2 import mode_alerts as MA
from ai_trader_v2 import own_rules as OWN
from ai_trader_v2.executor import VikaExecutor
from ai_trader_v2.journal import VikaJournal, resolve_mode_db_path
from ai_trader_v2.skipped_journal import SkippedJournal
from ai_trader_v2.l2_market_data import BtcL2Regime, evaluate_btc_l2_regime, fetch_retail_ls_snapshot
from ai_trader_v2.liveness import RunState, StallGuard, git_version, send_telegram_plain
from ai_trader_v2.macro_calendar import MacroCalendarGuard, MacroCalendarStatus, fmt_warsaw_ts_ms
from ai_trader_v2.telegram_ui import VikaTelegramUI
from ai_trader_v2.vika_engine import CoinEvaluation, M15_MS, evaluate_coin
from ai_trader_v2_long.long_engine import BtcRegimeState, LongCoinEvaluation, evaluate_long_coin
from bot.bybit_client import BybitClient, KLINE_COLUMNS, round_step_down, round_tick
from bot.binance_client import make_client
import update_macro_calendar

logger = logging.getLogger("vika.runner")


def build_ordered_entry_candidates(
    long_evals: Dict[str, Any],
    short_evals: Dict[str, Any],
    q4_evals: List[Any],
    q4_enabled: bool,
) -> List[Any]:
    """
    Order entry signals strictly by priority:
      1) ALL passing Tier-1 core signals sorted by RVOL descending.
      2) If q4_enabled, passing Tier-2 Q4 signals sorted by RVOL descending
         (only for (symbol, side) without a Tier-1 trigger).
    """
    tier1: List[Any] = []
    for ev in long_evals.values():
        if ev.final_signal == "LONG":
            tier1.append(ev)
    for ev in short_evals.values():
        if ev.final_signal == "SHORT":
            tier1.append(ev)
    tier1.sort(key=lambda e: float(e.rvol), reverse=True)

    if not q4_enabled:
        return tier1

    tier1_pairs = {(str(e.symbol), str(e.final_signal)) for e in tier1}
    tier2: List[Any] = []
    for ev in q4_evals:
        sig = str(ev.final_signal or "")
        if sig in ("LONG", "SHORT") and (str(ev.symbol), sig) not in tier1_pairs:
            tier2.append(ev)
    tier2.sort(key=lambda e: float(e.rvol), reverse=True)
    return tier1 + tier2


VALID_MODES = ("demo", "testnet", "paper", "live")
MODE_ALIASES = {"mainnet": "live", "real": "live"}
DEFAULT_DB_PATH = "data/ai_trader_v2/vika_trades.db"
ACCESS_RETRY_SEC = 300
ACCESS_REALERT_SEC = 6 * 3600


def live_db_path(db_path: str) -> str:
    p = Path(db_path)
    return str(p.with_name(f"{p.stem}_live{p.suffix}"))


def apply_mode(cfg: Dict[str, Any], args: argparse.Namespace, env_mode: str = "") -> Dict[str, Any]:
    """CLI flag wins, then BYBIT_MODE, then config. Live trading keeps its own journal."""
    if args.demo:
        mode = "demo"
    elif args.testnet:
        mode = "testnet"
    elif args.paper:
        mode = "paper"
    elif getattr(args, "live", False) or getattr(args, "mainnet", False):
        mode = "live"
    else:
        mode = (env_mode or "").strip().strip("\"'").lower() or str(cfg.get("mode", "demo")).lower()
        mode = MODE_ALIASES.get(mode, mode)
    if mode not in VALID_MODES:
        raise ValueError(f"unknown mode {mode!r}, expected one of: {', '.join(VALID_MODES)}")

    cfg["mode"] = mode
    if mode == "paper":
        cfg["dry_run"] = True
    elif args.demo or args.testnet or getattr(args, "live", False) or getattr(args, "mainnet", False):
        cfg["dry_run"] = False
    if mode == "live":
        cur_db = str(cfg.get("db_path", DEFAULT_DB_PATH))
        cfg["db_path"] = cfg.get("db_path_live") or (cur_db if Path(cur_db).stem.lower().endswith("_live") else live_db_path(cur_db))
    return cfg


def _clean_api_error(exc: Exception) -> str:
    text = re.sub(r"origin_string\[[^\]]*\]", "origin_string[...]", str(exc))
    text = text.split("\nRequest")[0]
    return text[:300]


def setup_logging(log_path: str) -> None:
    p = ROOT / log_path
    p.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    root_log = logging.getLogger()
    root_log.setLevel(logging.INFO)
    root_log.handlers.clear()

    fh = logging.FileHandler(p, encoding="utf-8")
    fh.setFormatter(fmt)
    root_log.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root_log.addHandler(sh)


_thread_local = threading.local()


def _get_thread_session() -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "bybit-l2-news-engine/1.0"})
        _thread_local.session = sess
    return sess


# --- Closed-bar kline cache for slow timeframes (1h / 4h) -------------------------------------------------
# A scan runs every 15m, but a NEW closed 1h bar appears only once per hour and a new 4h bar once per 4h.
# Re-requesting them on every scan multiplies API load (Bybit retCode=10006) without changing any signal input,
# because the forming bar is stripped downstream and the set of closed bars is identical inside one bucket.
# Safety rules: (1) cache only within the same interval bucket; (2) cache only a fetch made >= SETTLE ms after
# the bucket opened, so a just-closed bar that Bybit has not finalised yet is never frozen; (3) 15m is never cached.
_KLINE_BUCKET_MS = {"60": 3_600_000, "240": 14_400_000}
KLINE_CACHE_SETTLE_MS = 20_000
_kline_cache: Dict[Tuple[int, str, str, int], Tuple[int, pd.DataFrame]] = {}
_kline_cache_lock = threading.Lock()


KLINE_SECOND_ROUND_PAUSE_SEC = 3.0


def _fetch_with_second_round(client: BybitClient, symbol: str, interval: str, limit: int) -> pd.DataFrame:
    """One full retry round; if all attempts fail (typically a rate-limit burst at the hour boundary),
    pause every thread for a few seconds and try one more round before giving up on the symbol."""
    try:
        return _fetch_recent_klines_uncached(client, symbol, interval, limit)
    except Exception as exc:
        logger.warning("Kline fetch %s %s failed after first round (%s); second round after pause", symbol, interval, exc)
        _pace_backoff(KLINE_SECOND_ROUND_PAUSE_SEC)
        return _fetch_recent_klines_uncached(client, symbol, interval, limit)


def fetch_recent_klines(client: BybitClient, symbol: str, interval: str, limit: int = 600) -> pd.DataFrame:
    """Latest `limit` klines; 1h/4h are reused inside the same bucket (see cache notes above)."""
    bucket_ms = _KLINE_BUCKET_MS.get(str(interval))
    if bucket_ms is None or os.getenv("KLINE_CACHE_DISABLE", "").strip() in ("1", "true", "yes"):
        return _fetch_with_second_round(client, symbol, interval, limit)
    key = (id(client), str(symbol), str(interval), int(limit))
    t_req = int(time.time() * 1000)
    bucket = t_req // bucket_ms
    with _kline_cache_lock:
        hit = _kline_cache.get(key)
    if hit is not None and hit[0] == bucket:
        return hit[1].copy()
    df = _fetch_with_second_round(client, symbol, interval, limit)
    t_done = int(time.time() * 1000)
    if (not df.empty) and (t_done // bucket_ms == bucket) and (t_req % bucket_ms >= KLINE_CACHE_SETTLE_MS):
        with _kline_cache_lock:
            _kline_cache[key] = (bucket, df.copy())
    return df


# --- global request pacing (shared by all scan threads) -------------------------------------
KLINE_MIN_INTERVAL_SEC = float(os.getenv("KLINE_MIN_INTERVAL_SEC", "0.05") or 0.05)
_pace_lock = threading.Lock()
_pace_next_ts = 0.0


def _pace_wait() -> None:
    """Spread kline requests across threads (>= KLINE_MIN_INTERVAL_SEC apart) and honour shared back-off."""
    global _pace_next_ts
    with _pace_lock:
        now = time.monotonic()
        start = max(now, _pace_next_ts)
        _pace_next_ts = start + KLINE_MIN_INTERVAL_SEC
    wait = start - now
    if wait > 0:
        time.sleep(wait)


def _pace_backoff(delay: float) -> None:
    """After a rate-limit hit make ALL threads pause, not just the one that was rejected."""
    global _pace_next_ts
    with _pace_lock:
        _pace_next_ts = max(_pace_next_ts, time.monotonic() + max(0.0, float(delay)))


def _fetch_recent_klines_uncached(client: BybitClient, symbol: str, interval: str, limit: int = 600) -> pd.DataFrame:
    """Thread-safe single-request fetch of the latest `limit` klines (forming bar stripped downstream)."""
    if getattr(client, "exchange", "bybit") == "binance":
        _pace_wait()
        return client.fetch_recent_klines_df(symbol, interval, limit)
    url = f"{client.public_base_url}/v5/market/kline"
    params = {"category": "linear", "symbol": symbol, "interval": str(interval), "limit": int(limit)}
    sess = _get_thread_session()
    last_err: Optional[Exception] = None
    max_attempts = 5  # 1 initial + up to 4 retries on retCode=10006 / transient errors
    for attempt in range(max_attempts):
        try:
            _pace_wait()
            resp = sess.get(url, params=params, timeout=(6, 12))
            if resp.status_code == 429:
                delay = min(0.6 * (2 ** attempt), 4.0) + random.uniform(0.0, 0.4)
                last_err = RuntimeError("Bybit HTTP 429 Too Many Requests")
                _pace_backoff(delay)
                logger.warning("Bybit HTTP 429 on kline %s %sm (attempt %d/%d); retrying in %.1fs", symbol, interval, attempt + 1, max_attempts, delay)
                if attempt < max_attempts - 1:
                    time.sleep(delay)
                continue
            resp.raise_for_status()
            payload = resp.json()
            ret_code = payload.get("retCode")
            if ret_code == 0:
                rows = payload.get("result", {}).get("list", [])
                if not rows:
                    return pd.DataFrame(columns=KLINE_COLUMNS)
                df = pd.DataFrame(rows, columns=KLINE_COLUMNS)
                df["timestamp"] = df["timestamp"].astype("int64")
                for col in ("open", "high", "low", "close", "volume", "turnover"):
                    df[col] = df[col].astype("float64")
                return df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            if ret_code in (10006, 10018):
                delay = min(0.6 * (2 ** attempt), 4.0) + random.uniform(0.0, 0.4)
                last_err = RuntimeError(f"Bybit kline retCode={ret_code}: {payload.get('retMsg')}")
                _pace_backoff(delay)
                logger.warning("Bybit retCode=%s on kline %s %sm (attempt %d/%d); retrying in %.1fs", ret_code, symbol, interval, attempt + 1, max_attempts, delay)
                if attempt < max_attempts - 1:
                    time.sleep(delay)
                continue
            last_err = RuntimeError(f"Bybit kline retCode={ret_code}: {payload.get('retMsg')}")
        except Exception as exc:
            last_err = exc
        if attempt < max_attempts - 1:
            time.sleep(min(0.5 * (attempt + 1), 1.5) + random.uniform(0.0, 0.3))
    raise RuntimeError(f"Failed fetching klines {symbol} {interval}m: {last_err}")


_hist_cache: Dict[Tuple[str, str], pd.DataFrame] = {}


def fetch_history(client: BybitClient, symbol: str, interval: str, total: int = OWN.HIST_BARS) -> pd.DataFrame:
    """Last `total` klines (forming bar included, callers drop it), paged with `end`; later calls only fetch the newest 200."""
    key = (symbol, str(interval))
    url = f"{client.public_base_url}/v5/market/kline"
    sess = _get_thread_session()

    def _page(end_ms: Optional[int], limit: int) -> pd.DataFrame:
        if getattr(client, "exchange", "bybit") == "binance":
            for attempt in range(5):
                try:
                    _pace_wait()
                    return client._to_df(client._klines_raw(symbol, interval, end_ms=end_ms, limit=limit))
                except Exception:
                    time.sleep(0.5 * (attempt + 1))
            raise RuntimeError(f"history fetch failed {symbol} {interval}")
        params = {"category": "linear", "symbol": symbol, "interval": str(interval), "limit": int(limit)}
        if end_ms is not None:
            params["end"] = int(end_ms)
        for attempt in range(5):
            try:
                _pace_wait()
                r = sess.get(url, params=params, timeout=(6, 12)); r.raise_for_status(); js = r.json()
                if js.get("retCode") == 0:
                    rows = js.get("result", {}).get("list", [])
                    df = pd.DataFrame(rows, columns=KLINE_COLUMNS)
                    if len(df):
                        df["timestamp"] = df["timestamp"].astype("int64")
                        for col in ("open", "high", "low", "close", "volume", "turnover"):
                            df[col] = df[col].astype("float64")
                    return df
            except Exception:
                pass
            time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"history fetch failed {symbol} {interval}")

    old = _hist_cache.get(key)
    new = _page(None, 200) if old is not None and len(old) >= total else None
    # newest page must overlap the cache, otherwise (not asked for > 200 bars) there would be a hole: page again
    if new is not None and len(new) and int(new["timestamp"].min()) <= int(old["timestamp"].max()):
        df = pd.concat([old, new])
    else:
        parts, end = [], None
        while sum(len(x) for x in parts) < total:
            pg = _page(end, 1000)
            if pg.empty:
                break
            parts.append(pg)
            end = int(pg["timestamp"].min()) - 1
            if len(pg) < 1000:
                break
        df = pd.concat(parts) if parts else pd.DataFrame(columns=KLINE_COLUMNS)
    df = df.drop_duplicates("timestamp", keep="last").sort_values("timestamp").tail(total).reset_index(drop=True)
    _hist_cache[key] = df
    return df.copy()


class VikaRunner:
    def __init__(self, cfg: Dict[str, Any], dry_run_override: bool = False) -> None:
        self.cfg = cfg
        if dry_run_override:
            self.cfg["dry_run"] = True

        self.mode = str(cfg.get("mode", "demo")).lower()
        self.sync_interval = max(10, int(cfg.get("sync_interval_sec", 20)))
        self.filters_cfg = dict(cfg.get("filters", {}))
        self.filters_cfg.setdefault("allowed_directions", str(cfg.get("allowed_directions", "long_short")).strip().lower())
        self.storm_atr_thresh = float(cfg.get("storm_atr1d_threshold_pct", 4.0))

        self.long_coins: List[Dict[str, Any]] = list(cfg.get("long_coins", []))
        self.short_coins: List[Dict[str, Any]] = list(cfg.get("short_coins", cfg.get("coins", [])))
        self.q4_cfg: Dict[str, Any] = dict(cfg.get("q4_idle_fill") or {})
        self.q4_enabled: bool = bool(self.q4_cfg.get("enabled", False))
        self.q4_long_enabled: bool = bool(self.q4_cfg.get("long_enabled", True))
        self.q4_short_enabled: bool = bool(self.q4_cfg.get("short_enabled", True))
        # R3: skip entries against BTC short-term momentum (RSI over closed 15m BTC candles)
        self.r3_cfg: R3Config = R3Config.from_cfg(cfg.get("r3_btc_rsi_filter"))
        self.last_r3_rsi: Optional[float] = None
        # Chase filter: skip entries when BTC already moved > X% in the trade direction over the last hour
        self.chase_cfg: ChaseConfig = ChaseConfig.from_cfg(cfg.get("btc_chase_filter"))
        self.oversold_cfg: OversoldConfig = OversoldConfig.from_cfg(cfg.get("btc_oversold_long"))
        self.last_btc_stochk: Optional[float] = None
        self.last_btc_move_pct: Optional[float] = None
        self.quality_cfg: QM.QualityConfig = QM.QualityConfig.from_cfg(cfg.get("quality_monitor"))

        cal_rel = str(cfg.get("macro_calendar_path", "config/macro_events_utc.json"))
        self.macro_cal_path = Path(cal_rel) if Path(cal_rel).is_absolute() else (ROOT / cal_rel)
        raw_db_cfg = Path(cfg.get("db_path", "data/ai_trader_v2/vika_trades.db"))
        base_db_path = raw_db_cfg if raw_db_cfg.is_absolute() else (ROOT / raw_db_cfg)
        live_db_path = resolve_mode_db_path(base_db_path, self.mode)
        db_dir = live_db_path.parent
        self.macro_runtime_path = db_dir / "macro_events_utc.json"
        self.macro_refresh_days = float(cfg.get("macro_refresh_interval_days", 7.0))
        self.macro_auto_refresh_enabled = bool(cfg.get("macro_auto_refresh_enabled", False))
        self.macro_guard = MacroCalendarGuard(
            self.macro_cal_path,
            runtime_override_path=self.macro_runtime_path,
            pre_minutes=int(cfg.get("macro_pre_minutes", 60)),
            post_minutes=int(cfg.get("macro_post_minutes", 45)),
            horizon_warn_days=float(cfg.get("macro_horizon_warn_days", 3.0)),
        )
        self._macro_refresh_lock = threading.Lock()
        self._macro_refresh_running = False
        self._last_macro_attempt_mono = 0.0

        self.exchange = str(cfg.get("exchange", "bybit") or "bybit").strip().lower()
        self.exchange_name = "Binance" if self.exchange == "binance" else "Bybit"
        self.client = make_client(
            self.exchange,
            mode=self.mode,
            cache_dir=ROOT / cfg.get("cache_dir", "data/ai_trader_v2/cache"),
            public_mainnet=True,
        )
        self._dry_tmp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
        if dry_run_override:
            self._dry_tmp_dir = tempfile.TemporaryDirectory(prefix="vika_drycheck_")
            db_for_run = Path(self._dry_tmp_dir.name) / "vika_drycheck.db"
            if live_db_path.exists():
                shutil.copy2(live_db_path, db_for_run)
            self.journal = VikaJournal(db_for_run)
        else:
            self.journal = VikaJournal(live_db_path)
            self.journal.ensure_db_mode(self.mode)

        self._evals_lock = threading.Lock()
        self._latest_long_evals: Dict[str, LongCoinEvaluation] = {}
        self._latest_short_evals: Dict[str, CoinEvaluation] = {}
        self._latest_q4_candidates: List[Any] = []
        self._latest_btc_regime: Optional[BtcL2Regime] = None
        self.last_btc_1h_fetch_ms: float = 0.0
        self.last_scan_elapsed_sec: float = 0.0
        self._scan_retry_counts: Dict[int, int] = {}
        self._stop_evt = threading.Event()
        self.version = "unknown"
        self.run_state: Optional[RunState] = None
        diag_state_path = None if dry_run_override else (db_dir / "diagnostics_state.json")
        self.diagnostics = BotDiagnostics(state_path=diag_state_path)
        self.diagnostics.attach_to_logger()
        # Separate journal of skipped signals (analytics only; never affects trading). Off in dry-run checks.
        self.skipped = SkippedJournal(
            None if dry_run_override else (db_dir / "skipped_signals.db"),
            cfg,
            entry_mode_fn=self.journal.get_slot_entry_mode,
        )

        self.tg: Optional[VikaTelegramUI] = None
        self.executor = VikaExecutor(
            cfg=cfg,
            client=self.client,
            journal=self.journal,
            notifier=self._notify,
            macro_guard=self.macro_guard,
        )
        self.executor.kline_fetcher = lambda sym, lim: fetch_recent_klines(self.client, sym, "15", limit=lim)
        self.executor.eq_fetcher = lambda sym: fetch_history(self.client, sym, "15")
        self.executor.spike_fetcher = SPK.fetch_btc_taker
        self.executor.on_v7_close = lambda pos, reason, exit_px, marks: self.skipped.record_v7_trade(pos, reason, exit_px, marks)
        self.skipped.v7_exit_fn = lambda key: (
            V7.tp_mult_for(self.executor.v7, self.journal, key),
            self.executor.v7.steps if V7.part_on(self.executor.v7, self.journal, "steps") else (),
        )
        self.tg = VikaTelegramUI(
            cfg=cfg,
            executor=self.executor,
            journal=self.journal,
            get_latest_evals=self.get_latest_evals,
            get_latest_long_evals=self.get_latest_long_evals,
            get_btc_regime=self.get_btc_regime,
            get_macro_status=self.get_macro_status,
            diagnostics=self.diagnostics,
            get_r3_status=lambda: (self.r3_cfg.enabled, self.last_r3_rsi, self.r3_cfg.threshold),
        )
        # News watch: owner-approved temporary entry freezes after strong coin news (never opens/closes trades)
        self.news_cfg: NW.NewsConfig = NW.NewsConfig.from_cfg(cfg.get("news_watch"))
        self.news = NW.NewsWatch(
            self.news_cfg,
            self.journal,
            send_fn=self._send_news_proposal,
            long_syms=[c["symbol"] for c in self.long_coins],
            short_syms=[c["symbol"] for c in self.short_coins],
        )
        self.tg.news = self.news
        self.tg.skipped = self.skipped
        # 4h reversal scanner: Telegram information only, never touches trades
        self.rev_scanner = RS.ReversalScanner(RS.ScanConfig.from_cfg(cfg.get("reversal_scanner")), self.journal, send_fn=self._notify_scanner)
        self.tg.rev_scanner = self.rev_scanner
        self.rev_scanner_1h = RS.ReversalScanner(RS.ScanConfig.from_cfg(cfg.get("reversal_scanner_1h")), self.journal, send_fn=self._notify_scanner)
        self.tg.rev_scanner_1h = self.rev_scanner_1h
        self.rev_big = {k: RS.ReversalScanner(RS.ScanConfig.from_cfg(cfg.get(f"reversal_scanner_{k}")), self.journal, send_fn=self._notify_scanner)
                        for k in ("1d", "1w", "1mo")}  # day, week, month
        self.tg.rev_big = self.rev_big
        # 11 fixed rules on 15m / 1h / 4h / day candles: Telegram information only, never touches trades
        self.rule_scanner = RULES.RuleScanner(RULES.RuleConfig.from_cfg(cfg.get("rule_scanner")), self.journal, send_fn=self.tg.enqueue_rules,
                                              news_pause=lambda t: self.macro_guard.evaluate(t).in_blackout,
                                              linked=lambda: bool(self.tg.rules_chat()))
        self.tg.rule_scanner = self.rule_scanner
        # 4h doji/hammer + 1d engulfing scanner: Telegram information only, never touches trades
        self.pattern_scanner = PATS.PatternScanner(PATS.PatternConfig.from_cfg(cfg.get("pattern_scanner")), self.journal,
                                                   send_fn=self.tg.enqueue_patterns,
                                                   news_pause=lambda t: self.macro_guard.evaluate(t).in_blackout,
                                                   linked=lambda: bool(self.tg.patterns_chat()))
        self.tg.pattern_scanner = self.pattern_scanner
        # paper bot on per-coin keys: Telegram information only, never touches trades
        self.key_bot = KEYS.KeyBot(KEYS.KeyConfig.from_cfg(cfg.get("key_bot")), self.journal, send_fn=self.tg.enqueue_keys,
                                   news_pause=lambda t: self.macro_guard.evaluate(t).in_blackout,
                                   linked=lambda: bool(self.tg.keys_chat()))
        self.tg.key_bot = self.key_bot
        # the second one, on every key from 3 cases; it goes later and reuses the loaded candles
        self.key_bot_all = KEYS.KeyBot(KEYS.KeyConfig.from_cfg(cfg.get("key_bot_all")), self.journal, send_fn=self.tg.enqueue_keys_all,
                                       news_pause=lambda t: self.macro_guard.evaluate(t).in_blackout,
                                       linked=lambda: bool(self.tg.keys_chat("keys3_chat_id")),
                                       variant=KEYS.ALL, candles=self.key_bot.candles)
        self.tg.key_bot_all = self.key_bot_all
        # two more on 5m candles, also information only
        self.key_bot_5 = KEYS.KeyBot(KEYS.KeyConfig.from_cfg(cfg.get("key_bot_5")), self.journal, send_fn=self.tg.enqueue_keys_5,
                                     news_pause=lambda t: self.macro_guard.evaluate(t).in_blackout,
                                     linked=lambda: bool(self.tg.keys_chat("keys5_chat_id")),
                                     variant=KEYS.FIVE, candles=self.key_bot.candles)
        self.tg.key_bot_5 = self.key_bot_5
        self.key_bot_5_all = KEYS.KeyBot(KEYS.KeyConfig.from_cfg(cfg.get("key_bot_5_all")), self.journal, send_fn=self.tg.enqueue_keys_5_all,
                                         news_pause=lambda t: self.macro_guard.evaluate(t).in_blackout,
                                         linked=lambda: bool(self.tg.keys_chat("keys53_chat_id")),
                                         variant=KEYS.FIVE_ALL, candles=self.key_bot.candles)
        self.tg.key_bot_5_all = self.key_bot_5_all
        # "15 weak" once more with a short take, information only
        self.key_bot_half = KEYS.KeyBot(KEYS.KeyConfig.from_cfg(cfg.get("key_bot_half")), self.journal, send_fn=self.tg.enqueue_keys_half,
                                        news_pause=lambda t: self.macro_guard.evaluate(t).in_blackout,
                                        linked=lambda: bool(self.tg.keys_chat("keys05_chat_id")),
                                        variant=KEYS.ALL_HALF, candles=self.key_bot.candles)
        self.tg.key_bot_half = self.key_bot_half
        # "5 weak" once more with a short take, information only
        self.key_bot_5_half = KEYS.KeyBot(KEYS.KeyConfig.from_cfg(cfg.get("key_bot_5_half")), self.journal, send_fn=self.tg.enqueue_keys_5_half,
                                          news_pause=lambda t: self.macro_guard.evaluate(t).in_blackout,
                                          linked=lambda: bool(self.tg.keys_chat("keys505_chat_id")),
                                          variant=KEYS.FIVE_HALF, candles=self.key_bot.candles)
        self.tg.key_bot_5_half = self.key_bot_5_half
        # all the 5m keys, an entry only when the order book leans its way; paper
        self.key_bot_stakan15 = KEYS.KeyBot(KEYS.KeyConfig.from_cfg(cfg.get("key_bot_stakan15")), self.journal, send_fn=self.tg.enqueue_stakan15,
                                            news_pause=lambda t: self.macro_guard.evaluate(t).in_blackout,
                                            linked=lambda: bool(self.tg.keys_chat("stakan15_chat_id")),
                                            variant=KEYS.STAKAN15, candles=self.key_bot.candles)
        self.tg.key_bot_stakan15 = self.key_bot_stakan15
        # "Микс": a paper bot on the order book alone, one trade a coin with the largest clear take
        self.key_bot_miks = BOOKS.BookBot(KEYS.KeyConfig.from_cfg(cfg.get("key_bot_miks")), self.journal, send_fn=self.tg.enqueue_miks,
                                          news_pause=lambda t: self.macro_guard.evaluate(t).in_blackout,
                                          linked=lambda: bool(self.tg.keys_chat("miks_chat_id")))
        self.tg.key_bot_miks = self.key_bot_miks
        self.key_bot_miks2 = BOOKS.BookBot2(KEYS.KeyConfig.from_cfg(cfg.get("key_bot_miks2")), self.journal, send_fn=self.tg.enqueue_miks2,
                                            news_pause=lambda t: self.macro_guard.evaluate(t).in_blackout,
                                            linked=lambda: bool(self.tg.keys_chat("miks2_chat_id")))
        self.tg.key_bot_miks2 = self.key_bot_miks2
        # the same rules on the coins of Binance futures; paper, asks nothing until its group is linked
        self.key_bot_binance = BOOKS.BinanceBot(KEYS.KeyConfig.from_cfg(cfg.get("key_bot_binance")), self.journal, send_fn=self.tg.enqueue_binance,
                                                news_pause=lambda t: self.macro_guard.evaluate(t).in_blackout,
                                                linked=lambda: bool(self.tg.keys_chat("binance_chat_id")))
        self.tg.key_bot_binance = self.key_bot_binance
        self.key_bot_bounce = BOOKS.BounceBot(KEYS.KeyConfig.from_cfg(cfg.get("key_bot_bounce")), self.journal, send_fn=self.tg.enqueue_bounce,
                                              news_pause=lambda t: self.macro_guard.evaluate(t).in_blackout,
                                              linked=lambda: bool(self.tg.keys_chat("otskok_chat_id")))
        self.tg.key_bot_bounce = self.key_bot_bounce
        # owner, 30.12 01:28: the main bot's entries are also taken on paper, told in the main chat; the real trading is not changed
        self.main_paper = MPAPER.MainPaper(KEYS.KeyConfig.from_cfg(cfg.get("main_paper")), self.journal, send_fn=lambda text: self.tg.send_paper(text),
                                           news_pause=lambda t: self.macro_guard.evaluate(t).in_blackout,
                                           candles=self.key_bot.candles)
        self.tg.main_paper = self.main_paper
        try:  # told once that it is in
            if not self.journal.get_kv("mp_notice", "") and self.main_paper.cfg.enabled:
                self.journal.set_kv("mp_notice", "1")
                self.tg.enqueue_message("🔄 Бот обновлён: включён бумажный режим основного бота\n\n" + self.main_paper.panel())
        except Exception as exc:
            logger.warning("Main paper notice failed (no trading impact): %s", exc)
        self._news_lock = threading.Lock()
        self._news_running = False
        self._news_last_mono: Optional[float] = None

    def _send_news_proposal(self, text: str, kb: Optional[Dict[str, Any]]) -> None:
        if self.tg is not None:
            self.tg.send_message(text, reply_markup=kb)

    def _news_worker(self) -> None:
        try:
            self.news.poll_once()
            logger.info("News watch: %s", self.news.last_status)
        except Exception as exc:
            logger.warning("News watch failed (no trading impact): %s", exc)
        finally:
            with self._news_lock:
                self._news_running = False

    def _maybe_poll_news(self) -> None:
        """Run one news cycle in a background thread (never delays entries)."""
        if not self.news_cfg.enabled:
            return
        now_mono = time.monotonic()
        with self._news_lock:
            if self._news_running:
                return
            if self._news_last_mono is not None and now_mono - self._news_last_mono < self.news_cfg.poll_minutes * 60.0:
                return
            self._news_running = True
            self._news_last_mono = now_mono
        threading.Thread(target=self._news_worker, name="news-watch", daemon=True).start()

    def _notify(self, text: str) -> None:
        if self.tg is not None:
            self.tg.enqueue_message(text)

    def _notify_scanner(self, text: str) -> None:
        if self.tg is not None:
            self.tg.enqueue_scanner(text)

    def get_latest_evals(self) -> Dict[str, CoinEvaluation]:
        with self._evals_lock:
            return dict(self._latest_short_evals)

    def get_latest_long_evals(self) -> Dict[str, LongCoinEvaluation]:
        with self._evals_lock:
            return dict(self._latest_long_evals)

    def get_btc_regime(self) -> Optional[BtcL2Regime]:
        with self._evals_lock:
            return self._latest_btc_regime

    def get_latest_q4_candidates(self) -> List[Any]:
        with self._evals_lock:
            return list(self._latest_q4_candidates)

    def get_macro_status(self) -> MacroCalendarStatus:
        return self.macro_guard.evaluate()

    def _run_macro_refresh_worker(self) -> None:
        """Background weekly refresh of macro_events_utc.json via Claude API (zero disruption on failure)."""
        try:
            api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
            if not api_key or "your_anthropic" in api_key.lower():
                logger.info("Macro calendar auto-refresh skipped: ANTHROPIC_API_KEY not configured in .env.")
                return
            model = (os.getenv("ANTHROPIC_MODEL", "") or "claude-sonnet-4-5").strip()
            now_utc = datetime.now(timezone.utc)
            existing: Optional[Dict[str, Any]] = None
            for fp in (self.macro_runtime_path, self.macro_cal_path):
                if fp.exists():
                    try:
                        existing = json.loads(fp.read_text(encoding="utf-8"))
                        break
                    except Exception:
                        continue
            raw_fresh = update_macro_calendar.fetch_events_from_claude(
                api_key=api_key, model=model, now_utc=now_utc, horizon_days=60,
            )
            fresh_valid = update_macro_calendar.validate_calendar_payload(raw_fresh, now_utc=now_utc, min_future_events=1)
            final_payload = update_macro_calendar.merge_and_prune_events(existing, fresh_valid, now_utc)

            # Persist in volume-backed runtime path (survives Docker redeploys) + update config/ if writable
            update_macro_calendar.atomic_write_json(self.macro_runtime_path, final_payload)
            try:
                update_macro_calendar.atomic_write_json(self.macro_cal_path, final_payload)
            except OSError as exc:
                logger.debug("Config macro path not writable (%s); runtime volume updated cleanly.", exc)

            self.journal.set_kv("macro_cal_last_refresh_ms", str(int(now_utc.timestamp() * 1000)))
            self.macro_guard.evaluate(now_utc)
            logger.info(
                "In-bot weekly macro calendar refresh succeeded: %d events (latest=%s).",
                len(final_payload["events"]), final_payload["events"][-1]["utc"],
            )
        except Exception as exc:
            logger.warning("In-bot macro calendar refresh failed (%s) — keeping existing calendar untouched.", exc)
        finally:
            with self._macro_refresh_lock:
                self._macro_refresh_running = False

    def maybe_refresh_macro_calendar(self, now_ms: Optional[int] = None) -> bool:
        """Trigger non-blocking weekly (7d) or low-horizon (<14d) macro calendar refresh if explicitly enabled."""
        if not self.macro_auto_refresh_enabled:
            return False
        cur_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        now_mono = time.monotonic()
        # Rate-limit failed/retry attempts to at most once every 12h
        if self._last_macro_attempt_mono > 0 and (now_mono - self._last_macro_attempt_mono) < 12 * 3600:
            return False

        last_ok_ms = int(self.journal.get_kv("macro_cal_last_refresh_ms", "0") or "0")
        due_weekly = (cur_ms - last_ok_ms) >= int(self.macro_refresh_days * 86_400_000)
        st = self.macro_guard.evaluate()
        due_horizon = st.horizon_days < 14.0
        if not (due_weekly or due_horizon):
            return False

        with self._macro_refresh_lock:
            if self._macro_refresh_running:
                return False
            self._macro_refresh_running = True
            self._last_macro_attempt_mono = now_mono

        t = threading.Thread(target=self._run_macro_refresh_worker, name="macro-cal-refresh", daemon=True)
        t.start()
        return True

    def scan_all_coins(self) -> Tuple[BtcL2Regime, Dict[str, LongCoinEvaluation], Dict[str, CoinEvaluation]]:
        """
        Parallel fetch of BTC 4H+1D regime, closed 15m/1H/4H candles, Funding Rates & Retail L/S Ratio
        across the entire All-Thick-18 pool (18 LONG + 18 SHORT, deduplicating OHLCV fetches per symbol).
        """
        t0 = time.monotonic()
        now_ms = int(time.time() * 1000)

        # 1. BTC 4H V1 + strictly closed previous-UTC-day 1D EMA20 & 1D ATR(14) + BTC 1H (Q4 LONG) + BTC 15m EMA20 (H2.3)
        df_btc_4h = fetch_recent_klines(self.client, "BTCUSDT", "240", limit=600)
        df_btc_1h: Optional[pd.DataFrame] = None
        df_btc_15m: Optional[pd.DataFrame] = None
        btc_1h_ok = False
        t_b1h = time.monotonic()
        try:
            df_btc_1h = fetch_recent_klines(self.client, "BTCUSDT", "60", limit=120)
            self.last_btc_1h_fetch_ms = round((time.monotonic() - t_b1h) * 1000.0, 1)
            btc_1h_ok = not df_btc_1h.empty
        except Exception as exc:
            self.last_btc_1h_fetch_ms = round((time.monotonic() - t_b1h) * 1000.0, 1)
            logger.warning("BTCUSDT 1H kline fetch failed (%s) — skipping Q4 LONG in this scan cycle.", exc)
        try:
            df_btc_15m = fetch_recent_klines(self.client, "BTCUSDT", "15", limit=100)
        except Exception as exc:
            logger.warning("BTCUSDT 15m kline fetch failed (%s) — falling back to strict V5 thresholds.", exc)
        try:
            self.executor.v7_btc_flags = V7.btc_break_flags(df_btc_15m, now_ms, self.executor.v7.btc_tight_bars)
        except Exception as exc:
            self.executor.v7_btc_flags = None
            logger.warning("V7 BTC last-hour break check failed (no stop pull this bar): %s", exc)

        self.last_r3_rsi = None
        if self.r3_cfg.enabled:
            try:
                df_btc_r3 = fetch_recent_klines(self.client, "BTCUSDT", "15", limit=self.r3_cfg.bars)
                self.last_r3_rsi = btc_rsi_last_closed(df_btc_r3, now_ms, self.r3_cfg)
            except Exception as exc:
                logger.warning("R3: BTCUSDT 15m fetch failed (%s) — R3 does NOT block entries this cycle.", exc)
            if self.last_r3_rsi is None:
                logger.warning("R3: BTC RSI unavailable (missing/short data) — R3 does NOT block entries this cycle.")
            else:
                logger.info("R3: BTC RSI%d(15m) = %.2f (LONG blocked <= %.2f, SHORT blocked >= %.2f)",
                            self.r3_cfg.period, self.last_r3_rsi, self.r3_cfg.threshold, 100.0 - self.r3_cfg.threshold)

        self.last_btc_move_pct = None
        if self.chase_cfg.enabled:
            try:
                df_btc_ch = fetch_recent_klines(self.client, "BTCUSDT", "15", limit=max(20, self.chase_cfg.bars + 5))
                self.last_btc_move_pct = btc_move_last_closed(df_btc_ch, now_ms, self.chase_cfg)
            except Exception as exc:
                logger.warning("Chase filter: BTCUSDT 15m fetch failed (%s) — filter does NOT block entries this cycle.", exc)
            if self.last_btc_move_pct is not None:
                logger.info("Chase filter: BTC move over last %d closed 15m bars = %+.2f%% (limit %.2f%%)",
                            self.chase_cfg.bars, self.last_btc_move_pct, self.chase_cfg.max_move_pct)

        self.last_btc_stochk = None
        if self.oversold_cfg.enabled:
            try:
                df_btc_os = fetch_recent_klines(self.client, "BTCUSDT", "15", limit=max(30, self.oversold_cfg.period + 5))
                self.last_btc_stochk = btc_stochk_last_closed(df_btc_os, now_ms, self.oversold_cfg)
            except Exception as exc:
                logger.warning("Oversold filter: BTCUSDT 15m fetch failed (%s) — filter does NOT block entries this cycle.", exc)
            if self.last_btc_stochk is not None:
                logger.info("Oversold filter: BTC %%K%d(15m) = %.1f (LONG blocked <= %.2f)",
                            self.oversold_cfg.period, self.last_btc_stochk, self.oversold_cfg.k_max)

        btc_regime = evaluate_btc_l2_regime(
            df_btc_4h,
            now_ms,
            storm_atr_pct=self.storm_atr_thresh,
            df_btc_1h_raw=df_btc_1h,
            df_btc_15m_raw=df_btc_15m,
        )
        with self.executor._lock:
            self.executor.last_btc_regime = btc_regime
        btc_4h_compat = BtcRegimeState(
            bar_ts_4h=btc_regime.bar_ts_4h,
            close_4h=btc_regime.close_4h,
            ema20_4h=btc_regime.ema20_4h,
            ema50_4h=btc_regime.ema50_4h,
            is_4h_up=btc_regime.v1_long,
            dist_ema50_pct=btc_regime.dist_ema50_4h_pct,
        )

        tickers = self.client.get_tickers()
        ls_enabled = bool(self.filters_cfg.get("retail_ls_enabled", True))
        long_map = {c["symbol"]: c["key"] for c in self.long_coins}
        short_map = {c["symbol"]: c["key"] for c in self.short_coins}
        unique_syms = sorted(set(long_map.keys()) | set(short_map.keys()))

        long_filters = {
            "btc_4h_up_switch": bool(self.filters_cfg.get("btc_4h_v1_switch", True)),
            "btc_1d_ema20_lock": bool(self.filters_cfg.get("btc_1d_ema20_lock", True)),
            "retail_ls_enabled": ls_enabled,
            "retail_ls_max_abs_z": float(self.filters_cfg.get("retail_ls_max_abs_z", 1.0)),
            "skip_utc_hours": self.filters_cfg.get("skip_utc_hours_long", [8, 9, 10, 11]),
            "max_coin_dist4h_ema50_pct": float(self.filters_cfg.get("max_coin_dist4h_ema50_pct", 10.0)),
            "min_atr15_pct": float(self.filters_cfg.get("min_atr15_pct_long", 0.10)),
            "max_atr15_pct": float(self.filters_cfg.get("max_atr15_pct_long", 0.85)),
            "min_adx15": float(self.filters_cfg.get("min_adx15", 0.0)),
            "min_rvol_long": float(self.filters_cfg.get("min_rvol_long", 0.0)),
            "n7_enabled_long": bool(self.filters_cfg.get("n7_enabled_long", True)),
            "n7_max_pay_funding_bps": float(self.filters_cfg.get("n7_max_pay_funding_bps", 1.5)),
            "funding_interval_hours_map": self.filters_cfg.get("funding_interval_hours_map"),
            "disabled_keys": list(self.filters_cfg.get("disabled_keys") or []),
            "btc15_aligned_relax": self.filters_cfg.get("btc15_aligned_relax") or {},
            "q4_idle_fill": self.q4_cfg,
        }
        short_filters = dict(self.filters_cfg)
        short_filters["allowed_directions"] = "only_short"
        short_filters["q4_idle_fill"] = self.q4_cfg
        vika_long_filters = dict(self.filters_cfg)
        vika_long_filters["allowed_directions"] = "only_long"
        vika_long_filters["q4_idle_fill"] = self.q4_cfg

        def _eval_symbol(sym: str) -> Tuple[str, Optional[Any], Optional[CoinEvaluation], List[Any]]:
            q4_list: List[Any] = []
            try:
                df15 = fetch_recent_klines(self.client, sym, "15", limit=600)
                df1h = fetch_recent_klines(self.client, sym, "60", limit=240)
                df4h = fetch_recent_klines(self.client, sym, "240", limit=600)
                t_info = tickers.get(sym, {})
                raw_fr = t_info.get("funding_rate")
                fr: Optional[float] = float(raw_fr) if raw_fr is not None else None
                if fr is None:
                    logger.warning("Funding rate unavailable for %s in Bybit tickers — entry will be skipped this cycle.", sym)
                fi_h_raw = float(t_info.get("funding_interval_hours") or 0.0)
                if fi_h_raw <= 0 and sym in self.executor.specs:
                    fi_h_raw = float(getattr(self.executor.specs[sym], "funding_interval_hours", 0.0) or 0.0)
                fi_hours: Optional[float] = fi_h_raw if fi_h_raw > 0 else None
                ls_snap = fetch_retail_ls_snapshot(self.client, sym, now_ms) if ls_enabled else None
                ls_z = ls_snap.z_score if (ls_snap is not None and ls_snap.available) else None

                ev_l: Optional[Any] = None
                ev_s: Optional[CoinEvaluation] = None
                if sym in long_map:
                    l_key = long_map[sym]
                    if l_key.startswith("K") and l_key.endswith("_L"):
                        ev_l = evaluate_coin(
                            symbol=sym,
                            key=l_key,
                            df15_raw=df15,
                            df1h_raw=df1h,
                            df4h_raw=df4h,
                            funding_rate=fr,
                            now_ms=now_ms,
                            filters_cfg=vika_long_filters,
                            retail_ls_z=ls_z,
                            btc_allow_long=btc_regime.allow_long,
                            btc_allow_short=False,
                            funding_interval_hours=fi_hours,
                            tier=1,
                            btc_15m_up=btc_regime.btc_15m_up,
                        )
                    else:
                        ev_l = evaluate_long_coin(
                            symbol=sym,
                            key=l_key,
                            df15_raw=df15,
                            df1h_raw=df1h,
                            df4h_raw=df4h,
                            btc_regime=btc_4h_compat,
                            funding_rate=fr,
                            now_ms=now_ms,
                            filters_cfg=long_filters,
                            retail_ls_z=ls_z,
                            btc_1d_up=(btc_regime.d1_dir == 1),
                            btc_1h_up=btc_regime.btc_1h_up,
                            funding_interval_hours=fi_hours,
                            tier=1,
                            btc_15m_up=btc_regime.btc_15m_up,
                        )
                if sym in short_map:
                    ev_s = evaluate_coin(
                        symbol=sym,
                        key=short_map[sym],
                        df15_raw=df15,
                        df1h_raw=df1h,
                        df4h_raw=df4h,
                        funding_rate=fr,
                        now_ms=now_ms,
                        filters_cfg=short_filters,
                        retail_ls_z=ls_z,
                        btc_allow_short=btc_regime.allow_short,
                        btc_allow_long=False,
                        funding_interval_hours=fi_hours,
                        tier=1,
                        btc_15m_up=btc_regime.btc_15m_up,
                    )
                if self.q4_enabled:
                    if self.q4_long_enabled and sym in long_map and btc_1h_ok and (ev_l is None or ev_l.final_signal != "LONG"):
                        ev_q4_l = evaluate_long_coin(
                            symbol=sym,
                            key="Q4_QUIET_SWING_TRAP",
                            df15_raw=df15,
                            df1h_raw=df1h,
                            df4h_raw=df4h,
                            btc_regime=btc_4h_compat,
                            funding_rate=fr,
                            now_ms=now_ms,
                            filters_cfg=long_filters,
                            retail_ls_z=ls_z,
                            btc_1d_up=(btc_regime.d1_dir == 1),
                            btc_1h_up=btc_regime.btc_1h_up,
                            funding_interval_hours=fi_hours,
                            q4_cfg=self.q4_cfg,
                            tier=2,
                            btc_15m_up=btc_regime.btc_15m_up,
                        )
                        q4_list.append(ev_q4_l)
                    if self.q4_short_enabled and sym in short_map and (ev_s is None or ev_s.final_signal != "SHORT"):
                        ev_q4_s = evaluate_coin(
                            symbol=sym,
                            key="Q4_QUIET_SWING_TRAP",
                            df15_raw=df15,
                            df1h_raw=df1h,
                            df4h_raw=df4h,
                            funding_rate=fr,
                            now_ms=now_ms,
                            filters_cfg=short_filters,
                            retail_ls_z=ls_z,
                            btc_allow_short=btc_regime.allow_short,
                            btc_allow_long=False,
                            funding_interval_hours=fi_hours,
                            q4_cfg=self.q4_cfg,
                            tier=2,
                            btc_15m_up=btc_regime.btc_15m_up,
                        )
                        q4_list.append(ev_q4_s)
                return sym, ev_l, ev_s, q4_list
            except Exception as exc:
                logger.error("Failed evaluating %s: %s", sym, exc)
                return sym, None, None, q4_list

        long_evals: Dict[str, LongCoinEvaluation] = {}
        short_evals: Dict[str, CoinEvaluation] = {}
        q4_evals: List[Any] = []
        scan_delay_sec = float(self.cfg.get("scan_coin_delay_sec", 0.1))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = []
            for idx_s, sym in enumerate(unique_syms):
                if idx_s > 0 and scan_delay_sec > 0:
                    time.sleep(scan_delay_sec)
                futures.append(pool.submit(_eval_symbol, sym))
            for fut in futures:
                sym, ev_l, ev_s, q4_items = fut.result()
                if ev_l is not None:
                    long_evals[sym] = ev_l
                if ev_s is not None:
                    short_evals[sym] = ev_s
                if q4_items:
                    q4_evals.extend(q4_items)

        if unique_syms and not long_evals and not short_evals:
            raise RuntimeError("All symbol evaluations failed in scan_all_coins (0 symbols evaluated)")

        elapsed = time.monotonic() - t0
        self.last_scan_elapsed_sec = round(elapsed, 2)
        q4_pass = sum(1 for e in q4_evals if e.final_signal in ("LONG", "SHORT"))
        logger.info(
            "Scanned Vika Hybrid pool (%dL / %dS, %d unique, Q4=%s:%d/%d pass) in %.2fs (BTC 1H %.1fms) | %s",
            len(long_evals), len(short_evals), len(unique_syms),
            "ON" if self.q4_enabled else "OFF", q4_pass, len(q4_evals),
            elapsed, self.last_btc_1h_fetch_ms, btc_regime.mode_label,
        )
        with self._evals_lock:
            self._latest_btc_regime = btc_regime
            self._latest_long_evals = long_evals
            self._latest_short_evals = short_evals
            self._latest_q4_candidates = q4_evals
        return btc_regime, long_evals, short_evals

    def _check_quality_monitor(self, now_ms: int) -> None:
        """Rolling WR / hard-stop rate vs backtest: alert on drop/recovery and weekly report. Never affects trading."""
        qc = self.quality_cfg
        if not qc.enabled:
            return
        try:
            q = self.journal.get_rolling_quality(qc.window)
            active = self.journal.get_kv("quality_alert_active", "0") == "1"
            new_active, msg = QM.evaluate_alert(q, qc, active)
            if new_active != active:
                self.journal.set_kv("quality_alert_active", "1" if new_active else "0")
            if msg:
                self.executor.notify(msg)
            due, key = QM.weekly_due(now_ms, str(self.journal.get_kv("quality_weekly_last", "") or ""), qc)
            if due:
                self.journal.set_kv("quality_weekly_last", key)
                self.executor.notify(QM.format_weekly(q, qc))
        except Exception as exc:
            logger.warning("Quality monitor failed (no trading impact): %s", exc)

    def _check_own_coins(self, bar_close_ms: int) -> None:
        oc = self.executor.own
        if not oc.enabled or not oc.strategies:
            return
        now_ms = int(bar_close_ms) + 1000
        btc = {}
        on_paper = []
        for st in oc.strategies:
            # Each strategy is isolated: an API error on one coin must not skip the others.
            try:
                if (int(bar_close_ms) % (st.tf_min * 60_000)) != 0:
                    continue
                if not OWN.enabled(oc, self.journal, st):
                    continue
                if st.cool_h > 0:
                    last = self.journal.get_last_closed_by_key(st.key)
                    if last and float(last.get("pnl_usd") or 0.0) < 0 and str(last.get("exit_reason") or "") != "OWN_TIME" \
                            and int(last.get("closed_at") or 0) + int(st.cool_h * 3_600_000) > int(bar_close_ms):
                        continue
                iv = "60" if st.tf_min == 60 else "15"
                if iv not in btc:
                    btc[iv] = fetch_history(self.client, "BTCUSDT", iv)
                df = fetch_history(self.client, st.symbol, iv)
                hit = OWN.last_closed_signal(st, df, btc[iv], now_ms)
                if hit is None:
                    continue
                _bar_ts, px = hit
                if int(_bar_ts) + st.tf_min * 60_000 != int(bar_close_ms):
                    logger.info("OWN %s: last closed %sm bar is not the one that just closed (exchange delay) - skip", st.symbol, st.tf_min)
                    continue
                ev = SimpleNamespace(symbol=st.symbol, key=st.key, bar_ts=int(bar_close_ms) - M15_MS, close_price=px,
                                     final_signal=st.side, raw_signal=st.side, tier=1, rvol=0.0, retail_ls_z=0.0, funding_bps=0.0)
                on_paper.append((st.symbol, 1 if str(st.side).upper() == "LONG" else -1, st.tf_min, str(st.key)))
                pid = self.executor.open_signal(ev, own=st)
                logger.info("OWN signal %s %s (%s) -> %s", st.symbol, st.side, st.key,
                            f"opened id={pid}" if pid is not None else f"skipped ({self.executor.last_skip_reason})")
            except Exception as exc:
                logger.warning("Own-rules check failed for %s %s (other coins continue): %s", st.symbol, st.side, exc)
        paper = getattr(self, "main_paper", None)
        if paper is not None:
            paper.feed(on_paper, int(bar_close_ms))
            # the switched-off coins are taken on paper only, in their own thread: the real entries do not wait for them
            off = [st for st in oc.strategies if not OWN.enabled(oc, self.journal, st)]
            paper.feed_off(off, int(bar_close_ms), lambda sym, iv: fetch_history(self.client, sym, iv))

    def _fill_missing_open_position_bars(
        self, price_by_sym: Dict[str, Tuple[int, float]], now_ms: int
    ) -> None:
        """Ensure open positions still run closed-bar BE check even if their scan worker errored."""
        for open_pos in self.journal.get_open_positions():
            sym = str(open_pos["symbol"])
            if sym in price_by_sym:
                continue
            try:
                df_fb = fetch_recent_klines(self.client, sym, "15", limit=5)
                if not df_fb.empty:
                    closed_fb = df_fb[df_fb["timestamp"].astype("int64") + M15_MS <= now_ms]
                    if not closed_fb.empty:
                        last_r = closed_fb.iloc[-1]
                        price_by_sym[sym] = (int(last_r["timestamp"]), float(last_r["close"]))
            except Exception as exc:
                logger.warning("Fallback 15m bar fetch for open position %s failed: %s", sym, exc)

    # ------------------------------------------------------------------
    # --dry-run-check Mode
    # ------------------------------------------------------------------
    def run_dry_run_check(self) -> int:
        try:
            logger.info("=== VIKA HYBRID DRY-RUN CHECK (mode=%s, dry_run=%s) ===", self.mode, self.executor.dry_run)
            n_total = len(self.executor.coin_cfg_map)
            specs = self.executor.load_instruments()
            lev_status = self.executor.ensure_margin_and_leverage()
            eq, avail = self.executor.refresh_balance()
            macro_st = self.executor.check_macro_calendar(notify_events=False)
            btc_regime, long_evals, short_evals = self.scan_all_coins()

            slot_pct_i = int(round(self.executor.margin_pct * 100))
            print("\n" + "=" * 124)
            print(
                f"VIKA HYBRID | {btc_regime.mode_label} | Wallet=${eq:,.2f} (avail=${avail:,.2f}) | "
                f"{self.executor.leverage}x Isolated {self.executor.max_same_dir}x{slot_pct_i}% Cap=${self.executor.max_margin_usd:,.0f}/${self.executor.storm_max_margin_usd:,.0f}"
            )
            print(f"Macro Calendar: {macro_st.short_label if macro_st else 'disabled'} (horizon={macro_st.horizon_days if macro_st else 0:.1f}d)")
            print("-" * 124)
            print(f"{'SIDE':<6} {'SYMBOL':<13} {'KEY':<20} {'CLOSE':>10} {'LEG1_QTY':>12} {'LS_Z':>7} {'RAW':<6} {'FINAL':<6} {'BLOCK'}")
            print("-" * 124)

            all_ok = (len(long_evals) == len(self.long_coins)) and (len(short_evals) == len(self.short_coins))
            slot_entry_mode = self.journal.get_slot_entry_mode()
            dep_mult = self.journal.get_deposit_pct_mode() / 100.0
            eff_cap = self.executor.storm_max_margin_usd if btc_regime.in_storm else self.executor.max_margin_usd
            s_mult = self.executor.storm_size_mult if btc_regime.in_storm else 1.0
            leg1_frac = 1.0 if slot_entry_mode == "100" else (self.executor.storm_leg1_pct if btc_regime.in_storm else self.executor.dca_leg1_pct)
            wb_size = self.executor.last_wallet_balance
            m1 = min(wb_size * self.executor.margin_pct * s_mult * dep_mult, eff_cap) * leg1_frac

            for side_lbl, clist, evmap in (("LONG", self.long_coins, long_evals), ("SHORT", self.short_coins, short_evals)):
                for c in clist:
                    sym = c["symbol"]
                    ev = evmap.get(sym)
                    if ev is None:
                        print(f"{side_lbl:<6} {sym:<13} ERROR")
                        all_ok = False
                        continue
                    spec = specs[sym]
                    eff_lev = self.executor._effective_leverage(sym)
                    px = round_tick(float(ev.close_price), spec.tick_size)
                    qty1 = round_step_down((m1 * eff_lev) / px, spec.qty_step)
                    ls_s = f"{ev.retail_ls_z:+.2f}" if ev.retail_ls_available else "n/a"
                    print(
                        f"{side_lbl:<6} {sym:<13} {ev.key:<20} {px:>10.5g} {qty1:>12.6g} {ls_s:>7} "
                        f"{(ev.raw_signal or '-'):<6} {(ev.final_signal or '-'):<6} {ev.block_reason or '-'}"
                    )
            print("=" * 124)
            ok_lev = sum(1 for v in lev_status.values() if v.startswith("OK") or v.startswith("DRY_RUN"))
            q4_pass_cands = [e for e in self.get_latest_q4_candidates() if e.final_signal in ("LONG", "SHORT")]
            print(
                f"Summary: instruments={len(specs)}/{n_total} | lev_{self.executor.leverage}x={ok_lev}/{n_total} | "
                f"LONG={len(long_evals)}/{len(self.long_coins)} | SHORT={len(short_evals)}/{len(self.short_coins)} | "
                f"BTC_1H_UP={btc_regime.btc_1h_up} (fetch={self.last_btc_1h_fetch_ms:.1f}ms) | "
                f"Q4_IDLE={'ON' if self.q4_enabled else 'OFF'}(<={self.executor.q4_max_open_for_entry}, pass={len(q4_pass_cands)}) | "
                f"scan={self.last_scan_elapsed_sec:.2f}s"
            )
            return 0 if (all_ok and ok_lev == n_total) else 1
        finally:
            if self._dry_tmp_dir is not None:
                self._dry_tmp_dir.cleanup()
                self._dry_tmp_dir = None

    def check_account_access(self) -> Optional[str]:
        """Why the bot can't trade with the configured keys, or None when it can."""
        if self.executor.dry_run:
            return None
        if not self.client.has_credentials:
            if self.mode == "live":
                pref = "BINANCE" if getattr(self, "exchange", "bybit") == "binance" else "BYBIT"
                return f"нет ключей {pref}_API_KEY / {pref}_API_SECRET для реального счёта"
            return None
        try:
            self.client.get_wallet_balance("USDT")
        except Exception as exc:
            return f"{getattr(self, 'exchange_name', 'Bybit')} не принял ключ ({self.mode}): {_clean_api_error(exc)}"
        if self.mode != "live":
            return None
        try:
            info = self.client.get_api_key_info()
        except Exception as exc:
            return f"не удалось прочитать права ключа: {_clean_api_error(exc)}"
        if int(info.get("readOnly") or 0) == 1:
            return "ключ только для чтения (Read-Only), ордера им не поставить"
        contract = set((info.get("permissions") or {}).get("ContractTrade") or [])
        if not {"Order", "Position"} <= contract:
            return f"у ключа нет прав Contract: Orders и Positions (сейчас: {sorted(contract)})"
        if info.get("withdrawEnabled"):
            return "у ключа включён вывод средств (Withdrawals) — выключи его, боту он не нужен"
        return None

    def wait_for_account_access(self) -> bool:
        """Blocks startup until the keys work. Retries instead of crash-looping the container."""
        last_alert: Tuple[str, float] = ("", 0.0)
        while not self._stop_evt.is_set():
            problem = self.check_account_access()
            if problem is None:
                return True
            logger.error("Trading blocked: %s (retry in %ds)", problem, ACCESS_RETRY_SEC)
            now = time.monotonic()
            if problem != last_alert[0] or now - last_alert[1] >= ACCESS_REALERT_SEC:
                last_alert = (problem, now)
                self._notify(
                    f"⛔ <b>Vika Hybrid не торгует</b> ({getattr(self, 'exchange_name', 'Bybit')} {self.mode.upper()})\n"
                    f"{html.escape(problem)}\n"
                    f"Проверяю снова каждые {ACCESS_RETRY_SEC // 60} мин."
                )
            self._stop_evt.wait(timeout=ACCESS_RETRY_SEC)
        return False

    # ------------------------------------------------------------------
    # Main Production Loop
    # ------------------------------------------------------------------
    def run_forever(self) -> None:
        logger.info("Starting Vika Hybrid runner (mode=%s, dry_run=%s, version=%s)", self.mode, self.executor.dry_run, self.version)
        if not self.wait_for_account_access():
            return
        self.executor.load_instruments()
        lev_status = self.executor.ensure_margin_and_leverage()
        self.executor.cleanup_stale_entry_orders()
        self.executor.check_preexisting_positions()
        self.executor.sync_with_exchange()

        btc_regime, l_evals, s_evals = self.scan_all_coins()
        self.executor.check_macro_calendar(notify_events=False)
        self.diagnostics.record_scan(
            bar_ts_ms=(int(time.time() * 1000) // M15_MS) * M15_MS,
            long_evals=l_evals,
            short_evals=s_evals,
            q4_evals=self.get_latest_q4_candidates(),
            cfg_filters=self.filters_cfg,
            btc_allow_long=btc_regime.allow_long,
            btc_allow_short=btc_regime.allow_short,
            in_storm=bool(btc_regime.in_storm),
            storm_hidden=self.executor.storm_blocked_symbols,
        )
        logger.info("Initial Vika Hybrid scan complete: %dL/%dS | %s", len(l_evals), len(s_evals), btc_regime.mode_label)

        if self.tg is not None:
            self.tg.register_commands()
            self.tg.register_scanner_commands()
            self.tg.register_rules_commands()
            self.tg.register_patterns_commands()
            self.tg.register_keys_commands()
            welcome = self.tg.format_startup_welcome(lev_status) + f"\nВерсия: <code>{self.version}</code>"
            note = self.run_state.startup_note() if self.run_state else ""
            if note:
                welcome += f"\n{note}"
            self.tg.send_message(welcome)
            self.tg.start_polling()

        last_scanned_bucket = int(time.time() * 1000) // M15_MS
        last_sync_ts = time.monotonic()

        stall_guard = StallGuard(
            float(self.cfg.get("stall_restart_sec", 600)),
            on_stall=lambda age: send_telegram_plain(
                f"🚨 Vika Hybrid завис: цикл стоит {age / 60:.0f} мин. Перезапускаю (версия {self.version})."
            ),
        )
        stall_guard.start()

        # owner, 2026-12-29 19:46: tell every key bot's group once that it was updated
        for bot in (self.key_bot, self.key_bot_all, self.key_bot_5, self.key_bot_5_all, self.key_bot_half, self.key_bot_5_half,
                    self.key_bot_stakan15):
            try:
                flag = bot.variant.on + "_notice_r3"
                if bot.linked and bot.linked() and not self.journal.get_kv(flag, ""):
                    bot.send_fn("🔄 Бот обновлён")
                    self.journal.set_kv(flag, "1")
            except Exception as exc:
                logger.warning("Key bot notice failed (no trading impact): %s", exc)

        threading.Thread(target=RS.run_scheduler, name="reversal-clock", daemon=True,
                         args=([self.rev_scanner, self.rev_scanner_1h, *self.rev_big.values(), self.rule_scanner, self.pattern_scanner, self.key_bot, self.key_bot_all, self.key_bot_5, self.key_bot_5_all, self.key_bot_half, self.key_bot_5_half, self.key_bot_stakan15, self.key_bot_miks, self.key_bot_miks2, self.key_bot_binance, self.key_bot_bounce, self.main_paper], self._stop_evt)).start()

        while not self._stop_evt.is_set():
            stall_guard.beat()
            now_mono = time.monotonic()
            now_ms = int(time.time() * 1000)

            if (now_mono - last_sync_ts) >= self.sync_interval:
                try:
                    self.executor.sync_with_exchange()
                    self.executor.check_macro_calendar(notify_events=True)
                    self.maybe_refresh_macro_calendar(now_ms)
                except Exception as exc:
                    logger.error("Sync loop exception: %s", exc)
                last_sync_ts = time.monotonic()
                self._maybe_poll_news()

            cur_bucket = now_ms // M15_MS
            ms_into_bar = now_ms % M15_MS
            if cur_bucket > last_scanned_bucket and ms_into_bar >= 2500:
                bar_close_ms = cur_bucket * M15_MS
                bar_dt = fmt_warsaw_ts_ms(bar_close_ms, "%Y-%m-%d %H:%M %Z")
                attempt_no = self._scan_retry_counts.get(cur_bucket, 0) + 1
                logger.info("--- Closed 15m Vika Hybrid scan @ %s (attempt %d) ---", bar_dt, attempt_no)
                try:
                    self.executor.sync_with_exchange()
                    bar_close_utc = datetime.fromtimestamp(bar_close_ms / 1000.0, tz=timezone.utc)
                    self.executor.check_macro_calendar(
                        notify_events=True,
                        now_utc=max(datetime.now(timezone.utc), bar_close_utc),
                    )
                    btc_regime, long_evals, short_evals = self.scan_all_coins()
                    last_scanned_bucket = cur_bucket
                    try:
                        self.executor.check_dd_halt(self.executor.refresh_balance()[0])
                    except Exception as exc:
                        logger.warning("DD halt check failed (ignored): %s", exc)
                    if bool((self.cfg.get("mode_alerts") or {}).get("enabled", True)):
                        MA.check_and_notify(
                            self.journal, self._notify, btc_regime, self.last_r3_rsi, self.r3_cfg,
                            include_r3=bool((self.cfg.get("mode_alerts") or {}).get("r3", True)),
                        )
                    for k_b in list(self._scan_retry_counts.keys()):
                        if k_b <= cur_bucket:
                            self._scan_retry_counts.pop(k_b, None)

                    # 1. Check BE (+1.00% -> +0.30% + synchronous Leg-2 DCA cancel) on ALL open positions
                    price_by_sym: Dict[str, Tuple[int, float]] = {}
                    for sym, ev in short_evals.items():
                        price_by_sym[sym] = (ev.bar_ts, float(ev.close_price))
                    for sym, ev in long_evals.items():
                        price_by_sym.setdefault(sym, (ev.bar_ts, float(ev.close_price)))
                    self._fill_missing_open_position_bars(price_by_sym, now_ms)
                    for sym, (bts, cpx) in price_by_sym.items():
                        self.executor.check_breakeven_on_closed_bar(sym, bts, cpx)

                    # 1b. Own-rules coins (own entry/exit rules; bot filters do not apply)
                    self._check_own_coins(bar_close_ms)

                    # 2. Rank passing Tier-1 core signals FIRST, then Tier-2 Q4 signals (each sorted by RVOL descending)
                    q4_cands = self.get_latest_q4_candidates()
                    candidates = build_ordered_entry_candidates(
                        long_evals,
                        short_evals,
                        q4_cands,
                        self.q4_enabled,
                    )

                    executor_skips: Dict[Tuple[str, str], str] = {}
                    opened_pairs: List[Tuple[str, str]] = []
                    for ev in candidates:
                        ev_side = str(ev.final_signal or "")
                        if V7.night_blocks(self.executor.v7, self.journal, int(getattr(ev, "bar_ts", 0) or 0)):
                            executor_skips[(str(ev.symbol), ev_side)] = "V7_NIGHT_21_24"
                            logger.info("Skip %s %s (%s): no new entries 21:00-24:00 UTC (variant 7)", ev.symbol, ev_side, ev.key)
                            continue
                        if hours_block(int(getattr(ev, "bar_ts", 0) or 0), self.cfg.get("main_hours_block")):
                            executor_skips[(str(ev.symbol), ev_side)] = "MAIN_HOURS_8_12"
                            logger.info("Skip %s %s (%s): main bot takes no entries 08:00-12:00 UTC", ev.symbol, ev_side, ev.key)
                            continue
                        if NW.is_frozen(self.journal, str(ev.symbol), ev_side):
                            executor_skips[(str(ev.symbol), ev_side)] = "NEWS_FREEZE"
                            logger.info("Skip %s %s (%s): news freeze approved by owner", ev.symbol, ev_side, ev.key)
                            continue
                        if r3_blocks(str(ev.final_signal or ""), self.last_r3_rsi, self.r3_cfg):
                            executor_skips[(str(ev.symbol), str(ev.final_signal or ""))] = "R3_BTC_RSI"
                            logger.info("Skip %s %s (%s): R3 BTC RSI%d=%.2f against the trade",
                                        ev.symbol, ev.final_signal, ev.key, self.r3_cfg.period, self.last_r3_rsi)
                            continue
                        if chase_blocks(str(ev.final_signal or ""), self.last_btc_move_pct, self.chase_cfg):
                            executor_skips[(str(ev.symbol), str(ev.final_signal or ""))] = "BTC_CHASE"
                            logger.info("Skip %s %s (%s): BTC already moved %+.2f%% in the trade direction (chase filter)",
                                        ev.symbol, ev.final_signal, ev.key, self.last_btc_move_pct)
                            continue
                        if oversold_blocks(str(ev.final_signal or ""), str(ev.key or ""), self.last_btc_stochk, self.oversold_cfg):
                            executor_skips[(str(ev.symbol), str(ev.final_signal or ""))] = "BTC_OVERSOLD_LONG"
                            logger.info("Skip %s LONG (%s): BTC 15m %%K=%.1f — BTC oversold, no long", ev.symbol, ev.key, self.last_btc_stochk)
                            continue
                        try:
                            pid = self.executor.open_signal(ev, btc_regime=btc_regime)
                            sig_side = str(ev.final_signal or "")
                            if pid is not None:
                                opened_pairs.append((str(ev.symbol), sig_side))
                            elif self.executor.last_skip_reason:
                                executor_skips[(str(ev.symbol), sig_side)] = self.executor.last_skip_reason
                        except Exception as exc:
                            logger.error("Failed opening %s %s: %s", ev.symbol, ev.final_signal, exc)
                            safe_err = str(exc).replace("<", "&lt;").replace(">", "&gt;")[:300]
                            self.executor.notify_throttled(
                                "_last_exec_err_warn_ts",
                                300.0,
                                f"🚨 <b>ОШИБКА ОТКРЫТИЯ СДЕЛКИ | {ev.symbol} {ev.final_signal}</b>\n"
                                f"Ключ: <code>{ev.key}</code>\n"
                                f"Причина: <code>{safe_err}</code>",
                            )

                    # the paper book takes what the keys gave, before every filter of the trading bot
                    self.main_paper.feed(MPAPER.raw_signals([*long_evals.values(), *short_evals.values(), *q4_cands]), bar_close_ms)

                    self.diagnostics.record_scan(
                        bar_ts_ms=bar_close_ms,
                        long_evals=long_evals,
                        short_evals=short_evals,
                        q4_evals=q4_cands,
                        executor_skips=executor_skips,
                        opened_pairs=opened_pairs,
                        cfg_filters=self.filters_cfg,
                        btc_allow_long=btc_regime.allow_long,
                        btc_allow_short=btc_regime.allow_short,
                        now_ms=int(time.time() * 1000),
                        in_storm=bool(btc_regime.in_storm),
                        storm_hidden=self.executor.storm_blocked_symbols,
                    )
                    try:
                        self.skipped.record_scan(
                            long_evals=long_evals,
                            short_evals=short_evals,
                            q4_evals=q4_cands,
                            executor_skips=executor_skips,
                            opened_pairs=opened_pairs,
                            cfg_filters=self.filters_cfg,
                            in_storm=bool(btc_regime.in_storm),
                            btc_move_pct=self.last_btc_move_pct,
                            storm_hidden=self.executor.storm_blocked_symbols,
                            disabled_keys=self.filters_cfg.get("disabled_keys") or [],
                            allow_long=bool(btc_regime.allow_long),
                            allow_short=bool(btc_regime.allow_short),
                        )
                        self.skipped.resolve_async(
                            lambda sym, lim: fetch_recent_klines(self.client, sym, "15", limit=lim)
                        )
                    except Exception as exc:
                        logger.warning("Skipped-signals journal error (ignored): %s", exc)
                    self._check_quality_monitor(int(time.time() * 1000))
                except Exception as exc:
                    self._scan_retry_counts[cur_bucket] = attempt_no
                    logger.error("15m Vika Hybrid scan error (attempt %d/3): %s", attempt_no, exc)
                    self.client.reset_sessions()
                    if attempt_no >= 3:
                        last_scanned_bucket = cur_bucket
                        safe_scan_err = str(exc).replace("<", "&lt;").replace(">", "&gt;")[:300]
                        self.executor.notify_throttled(
                            "_last_exec_err_warn_ts",
                            600.0,
                            f"⚠️ <b>ОШИБКА СКАНА 15M СВЕЧИ ({bar_dt})</b>\n"
                            f"Не удалось просканировать рынок после 3 попыток: <code>{safe_scan_err}</code>",
                        )
                    else:
                        self._stop_evt.wait(timeout=4.0)
                        continue

            self._stop_evt.wait(timeout=1.0)

        stall_guard.stop()
        if self.tg is not None:
            self.tg.stop()
        logger.info("Vika Hybrid runner stopped cleanly.")

    def stop(self) -> None:
        self._stop_evt.set()

    def close(self) -> None:
        if getattr(self, "_dry_tmp_dir", None) is not None:
            self._dry_tmp_dir.cleanup()
            self._dry_tmp_dir = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Vika Hybrid Bybit Autonomous Trader (10x, 5x15%, All-Thick-18)")
    p.add_argument("--config", default="ai_trader_v2/config_ai_trader.json", help="Path to JSON config")
    mode_grp = p.add_mutually_exclusive_group()
    mode_grp.add_argument("--demo", action="store_true", help="Run on Bybit Demo Trading")
    mode_grp.add_argument("--testnet", action="store_true", help="Run on Bybit Testnet")
    mode_grp.add_argument("--mainnet", action="store_true", help="Run on Bybit Mainnet (explicit flag required)")
    mode_grp.add_argument("--paper", action="store_true", help="Run in offline/paper execution mode")
    mode_grp.add_argument("--live", action="store_true", help="Run on Bybit Mainnet with real money")
    p.add_argument("--dry-run-check", action="store_true", help="Run live verification check and exit")
    return p.parse_args()


def main() -> int:
    load_dotenv(ROOT / ".env")
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    try:
        if os.getenv("EXCHANGE", "").strip():
            cfg["exchange"] = os.getenv("EXCHANGE", "").strip().lower()
        mode_env = os.getenv("BINANCE_MODE", "") if str(cfg.get("exchange", "bybit")).lower() == "binance" else ""
        apply_mode(cfg, args, mode_env or os.getenv("BYBIT_MODE", ""))
    except ValueError as exc:
        print(f"[x] {exc}", file=sys.stderr)
        return 2

    setup_logging(cfg.get("log_path", "logs/ai_trader_v2.log"))
    if args.dry_run_check:
        return VikaRunner(cfg, dry_run_override=True).run_dry_run_check()

    version = git_version(ROOT)
    raw_db_cfg = Path(cfg.get("db_path", "data/ai_trader_v2/vika_trades.db"))
    base_db = raw_db_cfg if raw_db_cfg.is_absolute() else (ROOT / raw_db_cfg)
    db_dir = resolve_mode_db_path(base_db, str(cfg.get("mode", "demo"))).parent
    run_state = RunState(db_dir / "run_state.json")
    run_state.start(version)

    runner = VikaRunner(cfg)
    runner.version = version
    runner.run_state = run_state

    def _sig_handler(signum: int, frame: Any) -> None:
        logger.info("Received signal %s, stopping Vika Hybrid...", signum)
        runner.stop()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    runner.run_forever()
    run_state.mark_clean_exit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
