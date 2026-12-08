"""
Standalone LONG Runner for L2_NEWS_LONG (All-Thick-18 LONG, 15x Isolated, 5x12%, DCA + BE +0.30%,
BTC 4H + closed 1D EMA20/ATR, Retail L/S Ratio, US Macro Blackout).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_trader_v2.journal import VikaJournal, resolve_mode_db_path
from ai_trader_v2.l2_market_data import BtcL2Regime, evaluate_btc_l2_regime, fetch_retail_ls_snapshot
from ai_trader_v2.liveness import RunState, StallGuard, git_version
from ai_trader_v2.macro_calendar import MacroCalendarGuard, MacroCalendarStatus
from ai_trader_v2.run_ai_trader import fetch_recent_klines, setup_logging
from ai_trader_v2.vika_engine import evaluate_coin
from ai_trader_v2_long.long_engine import BtcRegimeState, LongCoinEvaluation, M15_MS, evaluate_long_coin
from ai_trader_v2_long.long_executor import VikaLongExecutor
from ai_trader_v2_long.long_telegram_ui import VikaLongTelegramUI
from bot.bybit_client import BybitClient, round_step_down, round_tick

logger = logging.getLogger("vika_long.runner")


def _resolve_long_api_keys(mode: str, dry_run: bool, allow_shared: bool) -> Tuple[str, str]:
    if dry_run or mode == "paper":
        return "", ""
    if mode == "demo":
        k = os.getenv("LONG_BYBIT_DEMO_API_KEY", "").strip() or os.getenv("LONG_BYBIT_API_KEY", "").strip()
        s = os.getenv("LONG_BYBIT_DEMO_API_SECRET", "").strip() or os.getenv("LONG_BYBIT_API_SECRET", "").strip()
        if k and s:
            return k, s
        if allow_shared:
            return (
                os.getenv("BYBIT_DEMO_API_KEY", "").strip() or os.getenv("BYBIT_API_KEY", "").strip(),
                os.getenv("BYBIT_DEMO_API_SECRET", "").strip() or os.getenv("BYBIT_API_SECRET", "").strip(),
            )
        return "", ""
    k = os.getenv("LONG_BYBIT_API_KEY", "").strip()
    s = os.getenv("LONG_BYBIT_API_SECRET", "").strip()
    if k and s:
        return k, s
    if allow_shared:
        return os.getenv("BYBIT_API_KEY", "").strip(), os.getenv("BYBIT_API_SECRET", "").strip()
    return "", ""


class VikaLongRunner:
    def __init__(self, cfg: Dict[str, Any], dry_run_override: bool = False, allow_shared_account: bool = False) -> None:
        self.cfg = cfg
        if dry_run_override:
            self.cfg["dry_run"] = True

        self.mode = str(cfg.get("mode", "demo")).lower()
        self.sync_interval = max(10, int(cfg.get("sync_interval_sec", 20)))
        self.filters_cfg = dict(cfg.get("filters", {}))
        self.storm_atr_thresh = float(cfg.get("storm_atr1d_threshold_pct", 4.0))
        self.dry_run = bool(cfg.get("dry_run", False)) or (self.mode == "paper")

        api_key, api_secret = _resolve_long_api_keys(self.mode, self.dry_run, allow_shared_account)
        if (not self.dry_run) and (not api_key or not api_secret):
            logger.warning("Dedicated LONG_BYBIT_DEMO_API_KEY/SECRET missing — failing closed to DRY-RUN.")
            self.cfg["dry_run"] = True
            self.dry_run = True

        raw_db_cfg = Path(cfg.get("db_path", "data/ai_trader_v2_long/vika_long_trades.db"))
        base_db_path = raw_db_cfg if raw_db_cfg.is_absolute() else (ROOT / raw_db_cfg)
        live_db_path = resolve_mode_db_path(base_db_path, self.mode)

        cal_rel = str(cfg.get("macro_calendar_path", "config/macro_events_utc.json"))
        cal_path = Path(cal_rel) if Path(cal_rel).is_absolute() else (ROOT / cal_rel)
        self.macro_guard = MacroCalendarGuard(
            cal_path,
            runtime_override_path=live_db_path.parent / "macro_events_utc.json",
            pre_minutes=int(cfg.get("macro_pre_minutes", 60)),
            post_minutes=int(cfg.get("macro_post_minutes", 45)),
            horizon_warn_days=float(cfg.get("macro_horizon_warn_days", 3.0)),
        )

        self.client = BybitClient(
            mode=self.mode,
            cache_dir=ROOT / cfg.get("cache_dir", "data/ai_trader_v2_long/cache"),
            public_mainnet=True,
            api_key=api_key,
            api_secret=api_secret,
        )
        self.journal = VikaJournal(live_db_path)
        if not dry_run_override:
            self.journal.ensure_db_mode(self.mode)

        self._lock = threading.Lock()
        self._latest_evals: Dict[str, Any] = {}
        self._latest_btc: Optional[BtcL2Regime] = None
        self._scan_retry_counts: Dict[int, int] = {}
        self._stop_evt = threading.Event()
        self.version = "unknown"
        self.run_state: Optional[RunState] = None

        self.tg: Optional[VikaLongTelegramUI] = None
        self.executor = VikaLongExecutor(
            cfg=self.cfg,
            client=self.client,
            journal=self.journal,
            notifier=self._notify,
            macro_guard=self.macro_guard,
        )
        self.tg = VikaLongTelegramUI(
            cfg=self.cfg,
            executor=self.executor,
            journal=self.journal,
            get_latest_evals=self.get_latest_evals,
            get_btc_regime=self.get_btc_regime,
            get_macro_status=self.get_macro_status,
        )

    def _notify(self, text: str) -> None:
        if self.tg is not None:
            self.tg.send_message(text)

    def get_latest_evals(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._latest_evals)

    def get_btc_regime(self) -> Optional[BtcL2Regime]:
        with self._lock:
            return self._latest_btc

    def get_macro_status(self) -> MacroCalendarStatus:
        return self.macro_guard.evaluate()

    def scan_all_coins(self) -> Tuple[BtcL2Regime, Dict[str, Any]]:
        t0 = time.monotonic()
        now_ms = int(time.time() * 1000)

        df_btc_4h = fetch_recent_klines(self.client, "BTCUSDT", "240", limit=600)
        df_btc_1h = None
        try:
            df_btc_1h = fetch_recent_klines(self.client, "BTCUSDT", "60", limit=120)
        except Exception as exc:
            logger.warning("LONG BTCUSDT 1H kline fetch warning: %s", exc)
        btc_regime = evaluate_btc_l2_regime(
            df_btc_4h, now_ms, storm_atr_pct=self.storm_atr_thresh, df_btc_1h_raw=df_btc_1h
        )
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
        vika_long_filters = dict(self.filters_cfg)
        vika_long_filters["allowed_directions"] = "only_long"
        vika_long_filters.setdefault("max_atr15_pct_long", float(self.filters_cfg.get("max_atr15_pct", 0.85)))
        evals: Dict[str, Any] = {}

        def _eval_one(coin: Dict[str, Any]) -> Tuple[str, Optional[Any]]:
            sym = coin["symbol"]
            key = coin["key"]
            try:
                df15 = fetch_recent_klines(self.client, sym, "15", limit=600)
                df1h = fetch_recent_klines(self.client, sym, "60", limit=240)
                df4h = fetch_recent_klines(self.client, sym, "240", limit=600)
                t_info = tickers.get(sym, {})
                raw_fr = t_info.get("funding_rate")
                fr: Optional[float] = float(raw_fr) if raw_fr is not None else None
                if fr is None:
                    logger.warning("Funding rate unavailable for %s in Bybit tickers — LONG entry will be skipped this cycle.", sym)
                fi_h_raw = float(t_info.get("funding_interval_hours") or 0.0)
                if fi_h_raw <= 0 and sym in self.executor.specs:
                    fi_h_raw = float(getattr(self.executor.specs[sym], "funding_interval_hours", 0.0) or 0.0)
                fi_hours: Optional[float] = fi_h_raw if fi_h_raw > 0 else None
                ls_snap = fetch_retail_ls_snapshot(self.client, sym, now_ms) if ls_enabled else None
                ls_z = ls_snap.z_score if (ls_snap is not None and ls_snap.available) else None
                if key.startswith("K") and key.endswith("_L"):
                    ev = evaluate_coin(
                        symbol=sym,
                        key=key,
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
                    )
                else:
                    ev = evaluate_long_coin(
                        symbol=sym,
                        key=key,
                        df15_raw=df15,
                        df1h_raw=df1h,
                        df4h_raw=df4h,
                        btc_regime=btc_4h_compat,
                        funding_rate=fr,
                        now_ms=now_ms,
                        filters_cfg=self.filters_cfg,
                        retail_ls_z=ls_z,
                        btc_1d_up=(btc_regime.d1_dir == 1),
                        btc_1h_up=btc_regime.btc_1h_up,
                        funding_interval_hours=fi_hours,
                        tier=1,
                    )
                return sym, ev
            except Exception as exc:
                logger.error("Failed to evaluate LONG %s: %s", sym, exc)
                return sym, None

        scan_delay_sec = float(self.cfg.get("scan_coin_delay_sec", 0.1))
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max(1, len(self.cfg["coins"])))) as pool:
            futures = []
            for idx_c, c_item in enumerate(self.cfg["coins"]):
                if idx_c > 0 and scan_delay_sec > 0:
                    time.sleep(scan_delay_sec)
                futures.append(pool.submit(_eval_one, c_item))
            for fut in futures:
                sym, ev = fut.result()
                if ev is not None:
                    evals[sym] = ev

        if self.cfg["coins"] and not evals:
            raise RuntimeError("All LONG symbol evaluations failed in scan_all_coins")

        logger.info("Scanned %d/%d Vika Hybrid LONG coins in %.2fs | %s", len(evals), len(self.cfg["coins"]), time.monotonic() - t0, btc_regime.mode_label)
        with self._lock:
            self._latest_btc = btc_regime
            self._latest_evals = evals
        return btc_regime, evals

    def run_dry_run_check(self) -> int:
        n_coins = len(self.cfg["coins"])
        specs = self.executor.load_instruments()
        lev_status = self.executor.ensure_margin_and_leverage()
        eq, avail = self.executor.refresh_balance()
        btc_regime, evals = self.scan_all_coins()
        all_ok = len(evals) == n_coins
        ok_lev = sum(1 for v in lev_status.values() if v.startswith("OK") or v.startswith("DRY_RUN"))
        print(
            f"Vika Hybrid LONG | {btc_regime.mode_label} | Wallet=${eq:,.2f} (avail=${avail:,.2f}) | "
            f"specs={len(specs)}/{n_coins} lev{self.executor.leverage}x={ok_lev}/{n_coins}"
        )
        return 0 if (all_ok and ok_lev == n_coins) else 1

    def run_forever(self) -> None:
        logger.info("Starting Vika Hybrid LONG runner (mode=%s, dry_run=%s, version=%s)", self.mode, self.executor.dry_run, self.version)
        self.executor.load_instruments()
        lev_status = self.executor.ensure_margin_and_leverage()
        self.executor.cleanup_stale_entry_orders()
        self.executor.check_preexisting_positions()
        self.executor.sync_with_exchange()

        btc_regime, _ = self.scan_all_coins()
        self.executor.check_macro_calendar(notify_events=False)

        if self.tg is not None and self.tg.enabled:
            self.tg.register_commands()
            welcome = self.tg.format_startup_welcome(lev_status) + f"\nВерсия: <code>{self.version}</code>"
            self.tg.send_message(welcome)
            self.tg.start_polling()

        last_scanned_bucket = int(time.time() * 1000) // M15_MS
        last_sync_ts = time.monotonic()
        stall_guard = StallGuard(float(self.cfg.get("stall_restart_sec", 600)))
        stall_guard.start()

        while not self._stop_evt.is_set():
            stall_guard.beat()
            now_mono = time.monotonic()
            now_ms = int(time.time() * 1000)

            if (now_mono - last_sync_ts) >= self.sync_interval:
                try:
                    self.executor.sync_with_exchange()
                    self.executor.check_macro_calendar(notify_events=True)
                except Exception as exc:
                    logger.error("LONG sync exception: %s", exc)
                last_sync_ts = time.monotonic()

            cur_bucket = now_ms // M15_MS
            ms_into_bar = now_ms % M15_MS
            if cur_bucket > last_scanned_bucket and ms_into_bar >= 2500:
                bar_close_ms = cur_bucket * M15_MS
                attempt_no = self._scan_retry_counts.get(cur_bucket, 0) + 1
                try:
                    self.executor.sync_with_exchange()
                    bar_close_utc = datetime.fromtimestamp(bar_close_ms / 1000.0, tz=timezone.utc)
                    self.executor.check_macro_calendar(
                        notify_events=True,
                        now_utc=max(datetime.now(timezone.utc), bar_close_utc),
                    )
                    btc_regime, evals = self.scan_all_coins()
                    last_scanned_bucket = cur_bucket
                    for k_b in list(self._scan_retry_counts.keys()):
                        if k_b <= cur_bucket:
                            self._scan_retry_counts.pop(k_b, None)

                    price_by_sym: Dict[str, Tuple[int, float]] = {
                        sym: (ev.bar_ts, float(ev.close_price)) for sym, ev in evals.items()
                    }
                    for open_pos in self.journal.get_open_positions():
                        osym = str(open_pos["symbol"])
                        if osym not in price_by_sym:
                            try:
                                df_fb = fetch_recent_klines(self.client, osym, "15", limit=5)
                                closed_fb = df_fb[df_fb["timestamp"].astype("int64") + M15_MS <= now_ms]
                                if not closed_fb.empty:
                                    lr = closed_fb.iloc[-1]
                                    price_by_sym[osym] = (int(lr["timestamp"]), float(lr["close"]))
                            except Exception:
                                pass
                    for sym, (bts, cpx) in price_by_sym.items():
                        self.executor.check_breakeven_on_closed_bar(sym, bts, cpx)

                    candidates = [ev for ev in evals.values() if ev.final_signal == "LONG"]
                    candidates.sort(key=lambda e: float(e.rvol), reverse=True)
                    for ev in candidates:
                        try:
                            self.executor.open_signal(ev, btc_regime=btc_regime)
                        except Exception as exc:
                            logger.error("Failed opening LONG %s: %s", ev.symbol, exc)
                            safe_err = str(exc).replace("<", "&lt;").replace(">", "&gt;")[:300]
                            self.executor.notify_throttled(
                                "_last_exec_err_warn_ts",
                                300.0,
                                f"🚨 <b>ОШИБКА ОТКРЫТИЯ LONG | {ev.symbol}</b>\nПричина: <code>{safe_err}</code>",
                            )
                except Exception as exc:
                    self._scan_retry_counts[cur_bucket] = attempt_no
                    logger.error("LONG 15m scan error (attempt %d/3): %s", attempt_no, exc)
                    self.client.reset_sessions()
                    if attempt_no >= 3:
                        last_scanned_bucket = cur_bucket
                    else:
                        self._stop_evt.wait(timeout=4.0)
                        continue

            self._stop_evt.wait(timeout=1.0)

        stall_guard.stop()
        if self.tg is not None:
            self.tg.stop()

    def stop(self) -> None:
        self._stop_evt.set()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Vika Hybrid LONG Autonomous Trader")
    p.add_argument("--config", default="ai_trader_v2_long/config_long_trader.json", help="Path to LONG JSON config")
    mode_grp = p.add_mutually_exclusive_group()
    mode_grp.add_argument("--demo", action="store_true")
    mode_grp.add_argument("--testnet", action="store_true")
    mode_grp.add_argument("--mainnet", action="store_true")
    mode_grp.add_argument("--paper", action="store_true")
    p.add_argument("--dry-run-check", action="store_true")
    p.add_argument("--allow-shared-account", action="store_true")
    return p.parse_args()


def main() -> int:
    load_dotenv(ROOT / ".env")
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if args.demo:
        cfg["mode"] = "demo"
        cfg["dry_run"] = False
    elif args.testnet:
        cfg["mode"] = "testnet"
        cfg["dry_run"] = False
    elif args.mainnet:
        cfg["mode"] = "mainnet"
        cfg["dry_run"] = False
    elif args.paper:
        cfg["mode"] = "paper"
        cfg["dry_run"] = True

    setup_logging(cfg.get("log_path", "logs/ai_trader_v2_long.log"))
    if args.dry_run_check:
        return VikaLongRunner(cfg, dry_run_override=True, allow_shared_account=args.allow_shared_account).run_dry_run_check()

    version = git_version(ROOT)
    raw_db_cfg = Path(cfg.get("db_path", "data/ai_trader_v2_long/vika_long_trades.db"))
    base_db = raw_db_cfg if raw_db_cfg.is_absolute() else (ROOT / raw_db_cfg)
    db_dir = resolve_mode_db_path(base_db, str(cfg.get("mode", "demo"))).parent
    run_state = RunState(db_dir / "run_state.json")
    run_state.start(version)

    runner = VikaLongRunner(cfg, allow_shared_account=args.allow_shared_account)
    runner.version = version
    runner.run_state = run_state

    def _sig_handler(signum: int, frame: Any) -> None:
        runner.stop()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    runner.run_forever()
    run_state.mark_clean_exit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
