"""
Bybit v5 Execution & 20-second Exchange Sync Engine for L2_news (Certified Step 17).

Features:
  - Isolated Margin + 15x leverage across All-Thick-18 (18 LONG + 18 SHORT)
  - 5x12% slots (max_open=7, max_same_direction=5, max_same_key=2, AntiSalvo <=2 LONG / <=2 SHORT per bar)
  - Margin cap $5,000 ($2,500 in VolStorm 1D ATR > 4%), strict 100% Bybit margin reserve <= 85%
  - 2-Step Limit DCA (35/65 normal: -1.5% DCA / -4.0% SL / +1.5% TP; 30/70 storm: -2.0% / -5.0% / +1.6%)
  - Atomic server-side SL attached directly in Leg 1 Market IOC entry + resting Leg 2 Limit GTC DCA + Limit Maker TP
  - Closed-candle BE +0.30% (trigger +1.00%): moves SL to +0.30%, synchronously cancels pending Leg 2 DCA limit,
    and frees its reserved margin.
  - Strict Hard SL vs BE separation: AC 6h pause (per side) & Coin Probation (2 Hard SL / 21d -> 14d) trigger
    ONLY on real Hard SL (be_active=0), NEVER on BE exits!
  - US Macro Calendar Guard [T-60m .. T+45m] blocking ONLY new entries.
"""

from __future__ import annotations

import html
import json
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from ai_trader_v2.journal import VikaJournal
from ai_trader_v2.l2_market_data import BtcL2Regime
from ai_trader_v2.macro_calendar import (
    WARSAW_TZ,
    MacroCalendarGuard,
    MacroCalendarStatus,
    MacroEvent,
    fmt_warsaw,
    fmt_warsaw_ts_ms,
)
from ai_trader_v2.vika_engine import CoinEvaluation, KEY_SHORT_NAMES, M15_MS
from ai_trader_v2 import variant7 as V7
from ai_trader_v2 import own_rules as OWN
from ai_trader_v2 import eq_filter as EQF
from ai_trader_v2 import spike_filter as SPK
from ai_trader_v2_long.long_engine import LONG_KEY_SHORT_NAMES
from bot.bybit_client import BybitClient, InstrumentSpec, fmt_num, round_step_down, round_tick

logger = logging.getLogger("vika.executor")

SYNC_MISSING_BACKFILL_MS = 24 * 3_600_000
SETUP_RETRY_SEC = 900
SL_ALERT_EVERY_SEC = 600


def format_key_badge(key_name: str, max_open_idle: int = 2) -> str:
    """Format readable key name + key code for Telegram alerts without raw HTML brackets."""
    short = KEY_SHORT_NAMES.get(key_name, LONG_KEY_SHORT_NAMES.get(key_name, key_name))
    if key_name == "Q4_QUIET_SWING_TRAP":
        return f"<b>{short}</b> [Добор ≤{max_open_idle}] (<code>{key_name}</code>)"
    if short != key_name:
        return f"<b>{short}</b> (<code>{key_name}</code>)"
    return f"<code>{key_name}</code>"


def _is_entry_limit_order(order: Dict[str, Any]) -> bool:
    """Return True strictly for opening/DCA Limit orders (never TP/SL or reduceOnly)."""
    if str(order.get("orderType", "")).lower() != "limit":
        return False
    reduce_only = order.get("reduceOnly")
    if reduce_only is True or str(reduce_only).lower() == "true":
        return False
    stop_type = str(order.get("stopOrderType", "") or "").strip()
    if stop_type and stop_type.upper() != "UNKNOWN":
        return False
    order_filter = str(order.get("orderFilter", "Order") or "Order").strip()
    if order_filter not in ("Order", ""):
        return False
    return True


def _is_reduce_only_limit_tp(order: Dict[str, Any], symbol: str, close_side: str) -> bool:
    """Return True if order is an active reduceOnly Limit TP order for `symbol`."""
    if str(order.get("symbol", "")) != symbol:
        return False
    if str(order.get("side", "")) != close_side:
        return False
    if str(order.get("orderType", "")).lower() != "limit":
        return False
    reduce_only = order.get("reduceOnly")
    if not (reduce_only is True or str(reduce_only).lower() == "true"):
        return False
    stop_type = str(order.get("stopOrderType", "") or "").strip()
    if stop_type and stop_type.upper() != "UNKNOWN":
        return False
    return True


def _collect_all_symbols(cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Collect unique symbols from long_coins, short_coins, and legacy coins list."""
    out: Dict[str, Dict[str, Any]] = {}
    for bucket in ("coins", "short_coins", "long_coins"):
        for c in cfg.get(bucket, []):
            sym = str(c["symbol"])
            if sym not in out:
                out[sym] = dict(c)
    oc = cfg.get("own_coins") or {}
    if oc.get("enabled"):
        for c in oc.get("strategies") or []:
            sym = str(c["symbol"])
            if sym not in out:
                out[sym] = {"symbol": sym, "own": True}
    return out


class VikaExecutor:
    def __init__(
        self,
        cfg: Dict[str, Any],
        client: BybitClient,
        journal: VikaJournal,
        notifier: Optional[Callable[[str], None]] = None,
        macro_guard: Optional[MacroCalendarGuard] = None,
    ) -> None:
        self.cfg = cfg
        self.client = client
        self.journal = journal
        self.notify = notifier or (lambda msg: None)
        self.macro_guard = macro_guard

        self.strategy_name = str(cfg.get("strategy_name", "Vika Hybrid"))
        self.mode = str(cfg.get("mode", "demo")).lower()
        self.dry_run = bool(cfg.get("dry_run", False)) or (self.mode == "paper")
        self.allowed_directions = str(cfg.get("allowed_directions", "long_short")).strip().lower()
        self.margin_mode = str(cfg.get("margin_mode", "ISOLATED")).strip().upper()
        self.leverage = int(cfg.get("leverage", 15))
        self.entry_order_type = str(cfg.get("entry_order_type", "Market")).strip().capitalize()
        self.tp_order_type = str(cfg.get("tp_order_type", "Limit")).strip().capitalize()

        self.margin_pct = float(cfg.get("margin_pct_per_trade", 12.0)) / 100.0
        self.max_margin_usd = float(cfg.get("max_margin_usd", 5000.0))
        self.storm_max_margin_usd = float(cfg.get("storm_max_margin_usd", 2500.0))
        self.max_open = int(cfg.get("max_open_positions", 7))
        self.max_same_dir = int(cfg.get("max_same_direction", 5))
        self.max_same_key = int(cfg.get("max_same_key", 2))
        # Variant 7 (night block / TP 3% / EQL BE + BTC pull / step locks), each with a Telegram switch.
        self.v7 = V7.V7Config.from_cfg(cfg.get("variant7"))
        # "Own-rules" coins (own entry / TP / SL / BE / 72h time exit; bot filters do not apply)
        self.own = OWN.OwnConfig.from_cfg(cfg.get("own_coins"))
        # Main-bot halt: equity fell dd_halt.pct % from its peak -> no new MAIN-bot entries until reset in Telegram.
        # By design it never stops the own-rules coins (they keep trading if the main bot breaks).
        _dh = cfg.get("dd_halt") or {}
        self.dd_halt_enabled = bool(_dh.get("enabled", False))
        self.dd_halt_pct = float(_dh.get("pct", 35.0))
        self.v7_btc_flags: Optional[Tuple[int, bool, bool]] = None
        self.kline_fetcher: Optional[Callable[[str, int], Any]] = None
        # EQH/EQL entry filter (eq_filter.py), main and own-coin entries; needs eq_fetcher(symbol) -> long 15m history
        _eq = cfg.get("eq_filter") or {}
        self.eq_enabled = bool(_eq.get("enabled", False))
        self.eq_dist_pct = float(_eq.get("dist_pct", 1.0))
        self.eq_fetcher: Optional[Callable[[str], Any]] = None
        # BTC volume spike filter (spike_filter.py): public Binance candles; needs spike_fetcher() -> DataFrame
        self.spike_cfg = dict(cfg.get("spike_filter") or {})
        self.spike_enabled = bool(self.spike_cfg.pop("enabled", False))
        self.spike_fetcher: Optional[Callable[[], Any]] = None
        self._spike_cache: Tuple[int, Any] = (0, None)  # (bar_ts, candles or the fetch error), one request per bar
        # called after a position closes when variant 7 touched it (skipped journal: 'what if without variant 7')
        self.on_v7_close: Optional[Callable[[Dict[str, Any], str, float, List[str]], None]] = None
        # Coins that do not open new positions while BTC is in storm (1D ATR > threshold).
        self.storm_blocked_symbols = {str(x).upper() for x in (cfg.get("storm_blocked_symbols") or [])}
        self.max_entries_per_bar_l = int(cfg.get("max_entries_per_bar_long", cfg.get("max_entries_per_bar", 2)))
        self.max_entries_per_bar_s = int(cfg.get("max_entries_per_bar_short", 2))
        self.max_total_margin_pct = float(cfg.get("max_total_margin_pct", 85.0)) / 100.0
        self.margin_fee_reserve_mult = float(cfg.get("margin_fee_reserve_mult", 1.01))
        self.daily_loss_limit_pct = float(cfg.get("daily_loss_limit_pct", 0.0))
        self.entry_confirm_grace_ms = int(cfg.get("entry_confirm_grace_ms", 30000))
        self.closed_pnl_retry_attempts = max(1, int(cfg.get("closed_pnl_retry_attempts", 6)))
        self.closed_pnl_retry_sleep_sec = max(0.0, float(cfg.get("closed_pnl_retry_sleep_sec", 0.5)))
        self.sync_missing_retry_base_ms = max(0, int(cfg.get("sync_missing_retry_base_ms", 30_000)))
        q4_cfg = cfg.get("q4_idle_fill") or {}
        self.q4_idle_enabled = bool(q4_cfg.get("enabled", False))
        self.q4_long_enabled = bool(q4_cfg.get("long_enabled", True))
        # Q4 only when BTC 15m points the same way as the trade (no Q4 against the local BTC impulse)
        self.q4_btc15_aligned_only = bool(q4_cfg.get("btc15_aligned_only", False))
        self.q4_short_enabled = bool(q4_cfg.get("short_enabled", True))
        self.q4_max_open_for_entry = int(q4_cfg.get("max_open_for_entry", 2))

        self.cooldown_bars_long = int(cfg.get("cooldown_bars_long", 3))
        self.cooldown_bars_short = int(cfg.get("cooldown_bars_short", cfg.get("cooldown_bars_after_close", 4)))
        self.cooldown_bars = self.cooldown_bars_short
        self.ac_pause_hours = int(cfg.get("ac_pause_hours", 6))
        self.coin_sl_cooldown_hours = int(cfg.get("coin_sl_cooldown_hours", 0))
        self.probation_sl_count = int(cfg.get("probation_sl_count", 2))
        self.probation_window_days = int(cfg.get("probation_window_days", 21))
        self.probation_pause_days = int(cfg.get("probation_pause_days", 14))
        self.ttl_bars = int(cfg.get("limit_entry_ttl_bars", 3))
        self.ttl_sec = int(cfg.get("limit_entry_ttl_sec", 2700))

        b15_cfg = cfg.get("btc15_adaptive_sizing") or {}
        self.btc15_adaptive_enabled = bool(b15_cfg.get("enabled", False))
        self.btc15_contra_mult = float(b15_cfg.get("contra_mult", 1.0)) if self.btc15_adaptive_enabled else 1.0
        raw_taper = cfg.get("same_dir_taper")
        if isinstance(raw_taper, list) and len(raw_taper) > 0:
            self.same_dir_taper: List[float] = [max(0.05, float(x)) for x in raw_taper]
        else:
            self.same_dir_taper = [1.0]

        dca_cfg = cfg.get("dca", {}) or {}
        self.dca_enabled = bool(dca_cfg.get("enabled", True))
        self.dca_leg1_pct = float(dca_cfg.get("leg1_pct", 50.0)) / 100.0
        self.dca_step_pct = float(dca_cfg.get("step_pct", 1.5)) / 100.0
        self.dca_sl_pct = float(dca_cfg.get("sl_pct", 4.0)) / 100.0
        self.dca_tp_pct = float(dca_cfg.get("tp_pct", 1.5)) / 100.0
        self.be_trigger_pct = float(dca_cfg.get("be_trigger_pct", 1.0)) / 100.0
        self.be_lock_pct = float(dca_cfg.get("be_lock_pct", 0.30)) / 100.0
        self.trail_trigger_pct = float(dca_cfg.get("trail_trigger_pct", 0.0)) / 100.0
        self.trail_distance_pct = float(dca_cfg.get("trail_distance_pct", 0.0)) / 100.0
        # Storm positions (opened while BTC 1D ATR > storm threshold) keep their own, earlier trail.
        self.storm_trail_trigger_pct = float(dca_cfg.get("storm_trail_trigger_pct", dca_cfg.get("trail_trigger_pct", 0.0))) / 100.0
        self.storm_trail_distance_pct = float(dca_cfg.get("storm_trail_distance_pct", dca_cfg.get("trail_distance_pct", 0.0))) / 100.0

        self.storm_size_mult = float(dca_cfg.get("storm_size_mult", 0.50))
        self.storm_leg1_pct = float(dca_cfg.get("storm_leg1_pct", 40.0)) / 100.0
        self.storm_step_pct = float(dca_cfg.get("storm_step_pct", 2.0)) / 100.0
        self.storm_sl_pct = float(dca_cfg.get("storm_sl_pct", 5.0)) / 100.0
        self.storm_tp_pct = float(dca_cfg.get("storm_tp_pct", 1.6)) / 100.0

        self.coin_cfg_map: Dict[str, Dict[str, Any]] = _collect_all_symbols(cfg)
        self.specs: Dict[str, InstrumentSpec] = {}
        self.symbol_leverage: Dict[str, int] = {}
        self.margin_mode_verified: bool = True
        self.margin_mode_error: str = ""
        self._lock = threading.RLock()
        self.last_wallet_balance: float = 2000.0
        self.last_equity: float = 2000.0
        self.last_available: float = 2000.0
        self.last_exchange_positions: Dict[str, Dict[str, Any]] = {}
        self.last_btc_regime: Optional[BtcL2Regime] = None
        self.stale_warnings: List[str] = []
        self.startup_cancelled_orders: List[str] = []

        self._bar_entry_counts: Dict[Tuple[int, str], int] = {}
        self._last_margin_warn_ts: float = 0.0
        self._last_low_margin_warn_ts: float = 0.0
        self._last_exec_err_warn_ts: float = 0.0
        self._last_dca_cancel_warn_ts: float = 0.0
        self._last_news_notified_iso: str = ""
        self._active_macro_event: Optional[MacroEvent] = None
        self._last_horizon_warn_ts: float = 0.0
        self._last_closed_pnl_debug: Dict[int, Any] = {}
        self._sync_missing_retry: Dict[int, Tuple[int, int]] = {}
        # Symbols whose leverage / isolated margin Bybit did not confirm: no entries there
        self.setup_failed: Dict[str, str] = {}
        self._setup_retry_ts: Dict[str, float] = {}
        # Symbols that had an open position at setup: leverage / margin left exactly as the owner set it
        self.leverage_kept: set[str] = set()
        self._sl_alert_ts: Dict[str, float] = {}
        self.last_skip_reason: Optional[str] = None
        if self.daily_loss_limit_pct <= 0:
            self.journal.clear_daily_halted()
        if self.journal.run_one_time_ac_reset("ac_reset_20261202_done"):
            logger.info("One-time AC 6h pause reset executed (ac_reset_20261202_done).")
        if self.journal.run_one_time_m2_slot12_migration("m2_slot12_migration_20261202_done"):
            logger.info(
                "One-time M2_slot12_base migration executed (m2_slot12_migration_20261202_done): "
                "slot_entry_mode=SPLIT, dca_auto_mode=AUTO, deposit_pct_mode=100."
            )
        default_slot_mode = str(dca_cfg.get("default_slot_entry_mode", "100") or "100").strip().upper()
        if default_slot_mode == "100":
            if self.journal.run_one_time_v2_var5_slot100_migration("v2_var5_slot100_migration_20261207_done"):
                logger.info(
                    "One-time Variant 5 migration executed (v2_var5_slot100_migration_20261207_done): "
                    "slot_entry_mode=100, deposit_pct_mode=100."
                )

    def notify_throttled(self, attr_name: str, cooldown_sec: float, msg: str) -> None:
        now_mono = time.monotonic()
        last_ts = float(getattr(self, attr_name, 0.0) or 0.0)
        if last_ts <= 0.0 or (now_mono - last_ts) >= cooldown_sec:
            setattr(self, attr_name, now_mono)
            self.notify(msg)

    def _effective_leverage(self, sym: str) -> int:
        if sym in self.symbol_leverage:
            return int(self.symbol_leverage[sym])
        spec = self.specs.get(sym)
        if spec is not None and getattr(spec, "max_leverage", 0) and float(spec.max_leverage) >= 1.0:
            return max(1, min(int(self.leverage), int(float(spec.max_leverage))))
        return max(1, int(self.leverage))

    def get_effective_storm_size_mult(self) -> float:
        """Return 1.0 when storm_slot_pct_mode == 100, else configured storm_size_mult (default 0.50)."""
        return 1.0 if self.journal.get_storm_slot_pct_mode() == 100 else self.storm_size_mult

    def reset_all_entry_locks(self) -> Dict[str, Any]:
        """Reset all local entry locks (daily stop, AC 6h, Probation, cooldowns, AntiSalvo bar counter)."""
        with self._lock:
            res = self.journal.reset_all_entry_locks(current_equity=self.last_equity)
            salvo_cnt = len(self._bar_entry_counts)
            self._bar_entry_counts.clear()
            res["antisalvo_cleared"] = salvo_cnt
            logger.info("Manual entry locks reset executed: %s", res)
            return res

    def reset_daily_stop_only(self) -> bool:
        """Lift only today's daily stop (count restarts from current equity); all other pauses stay."""
        with self._lock:
            eq, _ = self.refresh_balance()
            was = self.journal.reset_daily_stop_only(eq)
            logger.info("Manual daily-stop-only reset: was_active=%s, new start equity=%.2f", was, eq)
            return was

    def _safe_sl_pct(self, sym: str, raw_sl_pct: float) -> float:
        """Clamp SL distance inside Isolated Margin liquidation threshold with maintenance margin buffer."""
        if self.margin_mode != "ISOLATED":
            return raw_sl_pct
        eff_lev = self._effective_leverage(sym)
        if eff_lev <= 1:
            return raw_sl_pct
        max_safe = max(0.005, (1.0 / float(eff_lev)) - 0.015)
        if raw_sl_pct > max_safe:
            logger.warning(
                "Clamping SL%% for %s at %dx Isolated from %.2f%% to %.2f%% to stay inside liquidation price.",
                sym, eff_lev, raw_sl_pct * 100.0, max_safe * 100.0,
            )
            return max_safe
        return raw_sl_pct

    # ------------------------------------------------------------------
    # Startup Setup: Instruments, Isolated 10x Leverage, Stale Check
    # ------------------------------------------------------------------
    def load_instruments(self) -> Dict[str, InstrumentSpec]:
        with self._lock:
            all_specs = self.client.get_linear_instruments()
            self.specs = {}
            missing = []
            for sym in self.coin_cfg_map:
                if sym in all_specs:
                    self.specs[sym] = all_specs[sym]
                    self.symbol_leverage[sym] = self._effective_leverage(sym)
                else:
                    missing.append(sym)
            if missing:
                raise RuntimeError(f"Missing symbols on Bybit Linear USDT: {missing}")
            return self.specs

    def ensure_margin_and_leverage(self, symbols: Optional[List[str]] = None) -> Dict[str, str]:
        """
        Enforce One-Way position mode (mode=0), verified Isolated Margin (tradeMode=1 / ISOLATED_MARGIN),
        autoAddMargin=0, and per-symbol maxLeverage-capped leverage across pool symbols (all by default).
        Fail-closed (self.margin_mode_verified = False) if account stays in Cross/Portfolio/Hedge mode,
        and block individual symbols in `self.setup_failed` if per-symbol leverage/margin setup errors.
        """
        with self._lock:
            target_syms = list(symbols) if symbols is not None else list(self.coin_cfg_map)
            results = self._setup_margin_and_leverage(target_syms, alert=symbols is None)
            for sym, res in results.items():
                if res.startswith("ERR"):
                    self.setup_failed[sym] = res
                else:
                    self.setup_failed.pop(sym, None)
            if symbols is None and self.setup_failed:
                blocked = ", ".join(sorted(self.setup_failed))
                logger.error("Entries blocked until leverage/margin is confirmed: %s", blocked)
                self.notify(
                    f"⛔ <b>Входы заблокированы для {len(self.setup_failed)} монет</b>: Bybit не подтвердил "
                    f"{self.leverage}x / {self.margin_mode}\n<code>{blocked}</code>\n"
                    f"Повторю настройку при следующем сигнале, не чаще раза в {SETUP_RETRY_SEC // 60} мин."
                )
            return results

    def _retry_symbol_setup(self, sym: str) -> bool:
        now = time.monotonic()
        last_try = self._setup_retry_ts.get(sym)
        if last_try is not None and now - last_try < SETUP_RETRY_SEC:  # None = never tried (monotonic clock may be < SETUP_RETRY_SEC after a reboot)
            return False
        self._setup_retry_ts[sym] = now
        self.ensure_margin_and_leverage([sym])
        if sym in self.setup_failed:
            return False
        logger.info("Leverage/margin for %s confirmed on retry, entries unblocked", sym)
        return True

    def _setup_margin_and_leverage(self, symbols: List[str], *, alert: bool) -> Dict[str, str]:
        with self._lock:
            results: Dict[str, str] = {}
            mode_lbl = "Isolated" if self.margin_mode == "ISOLATED" else "Cross"
            trade_mode = 1 if self.margin_mode == "ISOLATED" else 0
            if self.dry_run or not self.client.has_credentials:
                if len(symbols) == len(self.coin_cfg_map):
                    self.margin_mode_verified = True
                    self.margin_mode_error = ""
                for sym in symbols:
                    eff_lev = self._effective_leverage(sym)
                    self.symbol_leverage[sym] = eff_lev
                    results[sym] = f"DRY_RUN ({eff_lev}x {mode_lbl})"
                return results

            priv = self.client._require_private()
            uta_iso_ok = False
            uta_err = ""
            pos_mode_err = ""

            # 1. Enforce One-Way Position Mode (positionIdx=0) if endpoint available
            sw_pos_fn = getattr(priv, "switch_position_mode", None)
            if callable(sw_pos_fn):
                try:
                    pm_resp = sw_pos_fn(category="linear", coin="USDT", mode=0)
                    pm_rc = pm_resp.get("retCode", 0) if isinstance(pm_resp, dict) else 0
                    if pm_rc not in (0, 110025):
                        try:
                            cur_pos = self.client.get_positions()
                            if any(int(p.get("positionIdx") or 0) in (1, 2) for p in cur_pos):
                                pos_mode_err = f"HEDGE_MODE_ACTIVE (retCode={pm_rc}: {pm_resp.get('retMsg', pm_resp)})"
                            elif pm_rc not in (100028, 110024):
                                pos_mode_err = f"switch_position_mode retCode={pm_rc}: {pm_resp.get('retMsg', pm_resp)}"
                        except Exception:
                            pos_mode_err = f"switch_position_mode retCode={pm_rc}: {pm_resp.get('retMsg', pm_resp)}"
                except Exception as exc:
                    err_s = str(exc)
                    if "110025" not in err_s:
                        try:
                            cur_pos = self.client.get_positions()
                            if any(int(p.get("positionIdx") or 0) in (1, 2) for p in cur_pos):
                                pos_mode_err = f"HEDGE_MODE_ACTIVE ({err_s})"
                            elif "100028" not in err_s and "110024" not in err_s:
                                pos_mode_err = f"switch_position_mode error: {err_s}"
                        except Exception:
                            pos_mode_err = f"switch_position_mode error: {err_s}"

            # 2. Enforce & verify Account-Level UTA Margin Mode
            if self.margin_mode == "ISOLATED":
                set_mm_fn = getattr(priv, "set_margin_mode", None)
                if callable(set_mm_fn):
                    try:
                        resp = set_mm_fn(setMarginMode="ISOLATED_MARGIN")
                        rc = resp.get("retCode") if isinstance(resp, dict) else -1
                        if rc in (0, 110026, 3400045):
                            uta_iso_ok = True
                        else:
                            uta_err = f"set_margin_mode retCode={rc}: {resp.get('retMsg', resp) if isinstance(resp, dict) else resp}"
                    except Exception as exc:
                        if "110026" in str(exc) or "3400045" in str(exc):
                            uta_iso_ok = True
                        else:
                            uta_err = str(exc)

                get_acct_fn = getattr(priv, "get_account_info", None)
                if callable(get_acct_fn):
                    try:
                        acct_resp = get_acct_fn()
                        if isinstance(acct_resp, dict) and acct_resp.get("retCode") == 0:
                            actual_mm = str((acct_resp.get("result") or {}).get("marginMode", "")).upper()
                            if actual_mm == "ISOLATED_MARGIN":
                                uta_iso_ok = True
                            elif actual_mm in ("REGULAR_MARGIN", "PORTFOLIO_MARGIN"):
                                uta_iso_ok = False
                                uta_err = f"account marginMode={actual_mm}" + (f" ({uta_err})" if uta_err else "")
                    except Exception as exc:
                        logger.debug("get_account_info check note: %s", exc)
            else:
                set_mm_fn = getattr(priv, "set_margin_mode", None)
                if callable(set_mm_fn):
                    try:
                        resp = set_mm_fn(setMarginMode="REGULAR_MARGIN")
                        if isinstance(resp, dict) and resp.get("retCode") in (0, 110026, 3400045):
                            uta_iso_ok = True
                    except Exception as exc:
                        uta_err = str(exc)
                        logger.warning("UTA set_margin_mode(REGULAR_MARGIN) error: %s", exc)

            auto_margin_fn = getattr(priv, "set_auto_add_margin", None)
            iso_fail_cnt = 0

            # A restart must not change an open position (the owner may have lowered its leverage by hand).
            held: set[str] = set()
            held_err = ""
            try:
                held = {str(p.get("symbol")) for p in self.client.get_positions()}
            except Exception as exc:
                held_err = str(exc)

            for sym in symbols:
                eff_lev = self._effective_leverage(sym)
                self.symbol_leverage[sym] = eff_lev
                lev_str = str(eff_lev)
                try:
                    if pos_mode_err:
                        raise RuntimeError(f"ONE_WAY_MODE_REQUIRED: {pos_mode_err}")
                    if held_err:
                        raise RuntimeError(f"POSITIONS_UNKNOWN: {held_err}")
                    if sym in held:
                        self.leverage_kept.add(sym)
                        results[sym] = "OK (open position, leverage left as is)"
                        continue

                    classic_iso_ok = False
                    sw_err = ""
                    try:
                        sw_resp = priv.switch_margin_mode(
                            category="linear",
                            symbol=sym,
                            tradeMode=trade_mode,
                            buyLeverage=lev_str,
                            sellLeverage=lev_str,
                        )
                        sw_rc = sw_resp.get("retCode") if isinstance(sw_resp, dict) else -1
                        if sw_rc in (0, 110026):
                            classic_iso_ok = True
                        else:
                            sw_err = f"retCode={sw_rc}: {sw_resp.get('retMsg', sw_resp) if isinstance(sw_resp, dict) else sw_resp}"
                    except Exception as sw_exc:
                        if "110026" in str(sw_exc):
                            classic_iso_ok = True
                        else:
                            sw_err = str(sw_exc)

                    if self.margin_mode == "ISOLATED" and (not uta_iso_ok) and (not classic_iso_ok):
                        iso_fail_cnt += 1
                        raise RuntimeError(
                            f"ISOLATED_MARGIN_NOT_ACTIVE (uta={uta_err or 'failed'}; symbol={sw_err or 'failed'})"
                        )

                    if self.margin_mode == "ISOLATED" and callable(auto_margin_fn):
                        try:
                            auto_margin_fn(category="linear", symbol=sym, autoAddMargin=0, positionIdx=0)
                        except Exception:
                            pass

                    self.client.set_leverage(sym, eff_lev)
                    self.leverage_kept.discard(sym)
                    results[sym] = f"OK ({eff_lev}x {mode_lbl})"
                except Exception as exc:
                    results[sym] = f"ERR ({exc})"
                    logger.error("Failed %dx %s setup for %s: %s", eff_lev, mode_lbl, sym, exc)

            if self.margin_mode == "ISOLATED" and (pos_mode_err or iso_fail_cnt > 0):
                self.margin_mode_verified = False
                first_err = next((v for v in results.values() if v.startswith("ERR")), "ISOLATED_MARGIN_NOT_ACTIVE")
                self.margin_mode_error = first_err
                logger.critical(
                    "CRITICAL: Isolated Margin / One-Way verification FAILED (%s) — new trade entries are BLOCKED!",
                    first_err,
                )
            elif len(symbols) == len(self.coin_cfg_map):
                self.margin_mode_verified = True
                self.margin_mode_error = ""
            return results

    # Backward-compatible alias
    ensure_cross_margin_and_leverage = ensure_margin_and_leverage

    def check_preexisting_positions(self) -> List[str]:
        with self._lock:
            warnings: List[str] = []
            if self.dry_run or not self.client.has_credentials:
                self.stale_warnings = []
                return warnings

            tracked_syms = {p["symbol"] for p in self.journal.get_active_positions()}
            try:
                ex_pos = self.client.get_positions()
                ex_ord = self.client.get_open_orders()
            except Exception as exc:
                msg = f"Не удалось сверить открытые позиции на Bybit: {exc}"
                logger.warning(msg)
                return [msg]

            for p in ex_pos:
                sym = p.get("symbol", "")
                if sym not in tracked_syms:
                    warnings.append(
                        f"Позиция {sym} {p.get('side')} qty={p.get('size')} entry={p.get('avgPrice')} uPnL={p.get('unrealisedPnl')}"
                    )
            for o in ex_ord:
                sym = o.get("symbol", "")
                if sym not in tracked_syms:
                    warnings.append(
                        f"Ордер {sym} {o.get('side')} {o.get('orderType')} qty={o.get('qty')} price={o.get('price')}"
                    )

            self.stale_warnings = warnings
            if warnings:
                logger.warning("Pre-existing untracked exchange items found: %s", warnings)
            return warnings

    def _calc_levels_for(
        self, sym: str, side: str, base_px: float, *, in_storm: bool, tp_pct: Optional[float] = None,
        sl_pct_override: Optional[float] = None, own: Optional[Any] = None,
    ) -> Tuple[float, float, float, float, float]:
        if own is not None:
            spec_o = self.specs.get(sym)
            tk = spec_o.tick_size if spec_o else 0.0001
            sgn = 1.0 if side == "LONG" else -1.0
            if own.be_trig > 0:
                bt, bl = base_px * (1.0 + sgn * own.be_trig), base_px * (1.0 + sgn * own.be_lock)
            else:  # no break-even for this strategy: trigger far beyond TP (never reached)
                bt, bl = base_px * (1.0 + sgn * 0.9), base_px * (1.0 + sgn * own.be_lock)
            return (round_tick(base_px * (1.0 + sgn * own.tp), tk), round_tick(base_px * (1.0 - sgn * self._safe_sl_pct(sym, own.sl)), tk),
                    round_tick(bt, tk), round_tick(bl, tk), 0.0)
        spec = self.specs.get(sym)
        tick = spec.tick_size if spec else 0.0001
        if self.dca_enabled:
            dca_step = self.storm_step_pct if in_storm else self.dca_step_pct
            raw_sl = self.storm_sl_pct if in_storm else self.dca_sl_pct
            eff_tp = tp_pct if tp_pct is not None else (self.storm_tp_pct if in_storm else self.dca_tp_pct)
        else:
            dca_step = 0.0
            raw_sl = self.dca_sl_pct
            eff_tp = tp_pct if tp_pct is not None else self.dca_tp_pct
        sl_pct = self._safe_sl_pct(sym, raw_sl)
        if side == "LONG":
            return (
                round_tick(base_px * (1.0 + eff_tp), tick),
                round_tick(base_px * (1.0 - sl_pct), tick),
                round_tick(base_px * (1.0 + self.be_trigger_pct), tick),
                round_tick(base_px * (1.0 + self.be_lock_pct), tick),
                round_tick(base_px * (1.0 - dca_step), tick) if dca_step > 0 else 0.0,
            )
        return (
            round_tick(base_px * (1.0 - eff_tp), tick),
            round_tick(base_px * (1.0 + sl_pct), tick),
            round_tick(base_px * (1.0 - self.be_trigger_pct), tick),
            round_tick(base_px * (1.0 - self.be_lock_pct), tick),
            round_tick(base_px * (1.0 + dca_step), tick) if dca_step > 0 else 0.0,
        )

    def recover_pending_open_positions(
        self,
        ex_pos_list: Optional[List[Dict[str, Any]]] = None,
        ex_ord_list: Optional[List[Dict[str, Any]]] = None,
    ) -> set[str]:
        """Recover any PENDING_OPEN drafts left by a crash/restart mid-entry before stale cleanup runs."""
        with self._lock:
            recovered_syms: set[str] = set()
            pending_opens = self.journal.get_pending_open_positions()
            if not pending_opens or self.dry_run or not self.client.has_credentials:
                return recovered_syms
            try:
                if ex_pos_list is None:
                    ex_pos_list = self.client.get_positions()
                if ex_ord_list is None:
                    ex_ord_list = self.client.get_open_orders()
            except Exception as exc:
                logger.warning("Failed recovering PENDING_OPEN positions: %s", exc)
                return recovered_syms

            ex_pos_map = {p["symbol"]: p for p in ex_pos_list}
            now_ms = int(time.time() * 1000)

            for pos in pending_opens:
                sym = pos["symbol"]
                side = pos["side"]
                bybit_side = "Buy" if side == "LONG" else "Sell"
                if sym in ex_pos_map:
                    ep_ex = ex_pos_map[sym]
                    entry_price = float(ep_ex.get("avgPrice") or pos["entry_price"])
                    fill_qty = float(ep_ex.get("size") or pos["qty"])
                    in_storm = bool(pos.get("in_storm"))
                    tp_pct = float(pos.get("tp_pct") or 1.5) / 100.0
                    tp_price, sl_price, be_trig_px, be_lock_px, dca_px = self._calc_levels_for(
                        sym, side, entry_price, in_storm=in_storm, tp_pct=tp_pct,
                        own=self.own.by_key(str(pos.get("key_name") or "")),
                    )
                    if float(ep_ex.get("stopLoss") or 0.0) <= 0:
                        try:
                            self.client.set_trading_stop(sym, sl_price)
                        except Exception as exc:
                            logger.warning("Recovery SL restore failed for %s: %s", sym, exc)
                    else:
                        sl_price = float(ep_ex.get("stopLoss") or sl_price)

                    self._ensure_server_tpsl(
                        sym,
                        {**pos, "tp_price": tp_price, "sl_price": sl_price, "qty": fill_qty},
                        ep_ex,
                        ex_ord_list,
                    )

                    matching_dca = [
                        o for o in ex_ord_list
                        if str(o.get("symbol", "")) == sym
                        and str(o.get("side", "")) == bybit_side
                        and _is_entry_limit_order(o)
                    ]
                    orig_leg1_qty = float(pos["qty"])
                    planned_dca_qty = float(pos.get("dca_qty") or 0.0)
                    dca_oid = ""
                    dca_qty = planned_dca_qty
                    dca_status = "NONE"
                    dca_filled_qty = 0.0

                    if matching_dca:
                        ord_d = matching_dca[0]
                        dca_oid = str(ord_d.get("orderId") or "")
                        dca_px = float(ord_d.get("price") or dca_px)
                        dca_qty = float(ord_d.get("qty") or planned_dca_qty)
                        dca_status = "PENDING"
                        dca_filled_qty = max(0.0, fill_qty - orig_leg1_qty)
                    elif fill_qty > orig_leg1_qty * 1.15:
                        dca_status = "FILLED"
                        dca_filled_qty = max(0.0, fill_qty - orig_leg1_qty)
                        dca_qty = planned_dca_qty if planned_dca_qty > 0 else dca_filled_qty
                    elif self.dca_enabled and planned_dca_qty > 0 and dca_px > 0:
                        try:
                            dca_oid = self._place_dca_limit_order(sym, side, planned_dca_qty, dca_px, pos_id=int(pos["id"]))
                            dca_status = "PENDING"
                        except Exception as exc:
                            logger.error("Recovery failed placing Leg-2 DCA for %s: %s", sym, exc)

                    eff_lev = int(pos.get("leverage") or self._effective_leverage(sym))
                    actual_m = round(fill_qty * entry_price / eff_lev, 2)
                    rem_dca = max(0.0, dca_qty - dca_filled_qty) if dca_status == "PENDING" else 0.0
                    dca_m = round(dca_qty * dca_px / eff_lev, 2) if dca_qty > 0 and dca_px > 0 else 0.0
                    res_total = round(actual_m + (rem_dca * dca_px / eff_lev if rem_dca > 0 and dca_px > 0 else 0.0), 2)

                    self.journal.finalize_pending_open(
                        pos["id"],
                        order_id=str(pos.get("order_id") or ""),
                        entry_price=entry_price,
                        qty=fill_qty,
                        margin_usd=actual_m,
                        reserved_margin_usd=res_total,
                        tp_price=tp_price,
                        sl_price=sl_price,
                        be_trigger_price=be_trig_px,
                        be_lock_price=be_lock_px,
                        dca_order_id=dca_oid,
                        dca_price=dca_px if dca_qty > 0 else 0.0,
                        dca_qty=dca_qty,
                        dca_margin_usd=dca_m,
                        dca_status=dca_status,
                        dca_filled_qty=dca_filled_qty,
                    )
                    recovered_syms.add(sym)
                    logger.info(
                        "Recovered PENDING_OPEN %s %s id=%s -> OPEN (qty=%s dca=%s/%s)",
                        sym, side, pos["id"], fill_qty, dca_status, dca_oid,
                    )
                else:
                    age_ms = now_ms - int(pos.get("opened_at") or 0)
                    if age_ms < self.entry_confirm_grace_ms:
                        logger.info(
                            "PENDING_OPEN %s %s id=%s within entry_confirm_grace_ms (%d < %d ms); waiting.",
                            sym, side, pos["id"], age_ms, self.entry_confirm_grace_ms,
                        )
                        continue
                    for o in ex_ord_list:
                        if str(o.get("symbol", "")) == sym and o.get("orderId"):
                            try:
                                self.client.cancel_order(sym, str(o["orderId"]))
                            except Exception as exc:
                                logger.warning("Recovery cancel order failed for %s: %s", sym, exc)
                    self._reconcile_missing_position(pos, now_ms, trigger_source="recover_pending_open")
            return recovered_syms

    def cleanup_stale_entry_orders(self) -> List[str]:
        """On startup, cancel ONLY untracked stale Limit orders (>45m); preserve active L2_news DCA limits!"""
        with self._lock:
            cancelled: List[str] = []
            self.startup_cancelled_orders = []
            if self.dry_run or not self.client.has_credentials:
                return cancelled

            now_ms = int(time.time() * 1000)
            ttl_ms = self.ttl_sec * 1000
            try:
                ex_ord_list = self.client.get_open_orders()
            except Exception as exc:
                logger.warning("Startup stale-order check failed: %s", exc)
                return cancelled

            self.recover_pending_open_positions(ex_ord_list=ex_ord_list)

            active_journal = self.journal.get_active_positions()
            active_dca_oids = {str(p.get("dca_order_id") or "") for p in active_journal if p.get("dca_order_id")}
            pending_open_syms = {str(p["symbol"]) for p in active_journal if p.get("status") == "PENDING_OPEN"}

            for o in ex_ord_list:
                if not _is_entry_limit_order(o):
                    continue
                sym = str(o.get("symbol", ""))
                oid = str(o.get("orderId", ""))
                if not sym or not oid or oid in active_dca_oids or sym in pending_open_syms:
                    continue  # Never cancel an active L2_news Leg-2 DCA limit or PENDING_OPEN entry!
                created_ms = int(o.get("createdTime") or 0)
                age_ms = (now_ms - created_ms) if created_ms > 0 else (ttl_ms + 1)
                if age_ms >= ttl_ms:
                    try:
                        res_cancel = self.client.cancel_order(sym, oid)
                    except Exception as exc:
                        logger.warning("Startup cancel stale order failed for %s (%s): %s", sym, oid, exc)
                        continue
                    if res_cancel is False:
                        continue
                    age_min = max(1, int(age_ms // 60_000))
                    note = f"{sym} ({o.get('side')} Limit @ {o.get('price')}, возраст {age_min}m)"
                    cancelled.append(note)
                    logger.warning("Startup cancelled stale entry limit order: %s [orderId=%s]", note, oid)

            self.startup_cancelled_orders = cancelled
            return cancelled

    # ------------------------------------------------------------------
    # Live Balance, Margin Reserve (<= 85%), Macro Guard & Daily Stop
    # ------------------------------------------------------------------
    def refresh_balance(self) -> Tuple[float, float]:
        with self._lock:
            res_m = sum(float(p.get("reserved_margin_usd") or p["margin_usd"]) for p in self.journal.get_active_positions())
            if self.dry_run or not self.client.has_credentials:
                stats = self.journal.get_total_realized_stats(since_baseline=False)
                wb = max(50.0, 2000.0 + float(stats["pnl_usd"]))
                unr = sum(float(p.get("unrealisedPnl") or 0.0) for p in self.last_exchange_positions.values())
                self.last_wallet_balance = wb
                self.last_equity = max(0.0, wb + unr)
                self.last_available = max(0.0, wb + min(0.0, unr) - res_m)
                return self.last_equity, self.last_available

            bal = self.client.get_wallet_balance("USDT")
            wb = float(bal.get("wallet_balance", bal["equity"]))
            tot_eq = float(bal.get("total_equity", bal["equity"]))
            self.last_wallet_balance = wb
            self.last_equity = tot_eq
            raw_avail = float(bal["available"])
            free_base_est = min(wb, tot_eq)
            self.last_available = min(raw_avail, max(0.0, free_base_est - res_m))
            return self.last_equity, self.last_available

    def get_margin_reserve_snapshot(self) -> Dict[str, Any]:
        """Compute honest Bybit 100% initial margin reserve ratio (live positions + resting Leg-2 DCA limits)."""
        with self._lock:
            active = self.journal.get_active_positions()
            wb = max(float(self.last_wallet_balance), 0.0)
            tot_eq = max(float(self.last_equity), 0.0)
            unr_pos = sum(float(p.get("unrealisedPnl") or 0.0) for p in self.last_exchange_positions.values())
            unr_bal = tot_eq - wb
            unr_open = unr_pos if abs(unr_pos) > 1e-9 else unr_bal
            free_base = max(0.0, wb + min(0.0, unr_open))
            reserved_usd = sum(float(p.get("reserved_margin_usd") or p["margin_usd"]) for p in active)
            live_margin_usd = sum(float(p["margin_usd"]) for p in active)
            reserve_pct = (reserved_usd / free_base * 100.0) if free_base > 0 else 100.0
            in_storm = bool(self.last_btc_regime.in_storm) if self.last_btc_regime else False
            eff_cap = self.storm_max_margin_usd if in_storm else self.max_margin_usd
            n_long = sum(1 for p in active if p["side"] == "LONG")
            n_short = sum(1 for p in active if p["side"] == "SHORT")
            dca_pending = sum(1 for p in active if p.get("dca_status") == "PENDING")
            dca_filled = sum(1 for p in active if p.get("dca_status") == "FILLED")
            return {
                "wallet_balance": round(wb, 2),
                "total_equity": round(tot_eq, 2),
                "equity": round(tot_eq, 2),
                "unr_open": round(unr_open, 2),
                "free_base": round(free_base, 2),
                "reserved_usd": round(reserved_usd, 2),
                "live_margin_usd": round(live_margin_usd, 2),
                "reserve_pct": round(reserve_pct, 1),
                "limit_pct": round(self.max_total_margin_pct * 100.0, 1),
                "effective_cap_usd": eff_cap,
                "in_storm": in_storm,
                "open_total": len(active),
                "open_long": n_long,
                "open_short": n_short,
                "dca_pending": dca_pending,
                "dca_filled": dca_filled,
            }

    def check_macro_calendar(
        self,
        *,
        notify_events: bool = True,
        now_utc: Optional[datetime] = None,
    ) -> Optional[MacroCalendarStatus]:
        with self._lock:
            if self.macro_guard is None:
                return None
            eval_now = now_utc or datetime.now(WARSAW_TZ).astimezone(timezone.utc)
            st = self.macro_guard.evaluate(eval_now)
            now_mono = time.monotonic()
            if st.horizon_warning and (now_mono - self._last_horizon_warn_ts) >= 12 * 3600:
                self._last_horizon_warn_ts = now_mono
                logger.warning(
                    "Macro calendar horizon warning: %.2f days remaining (threshold %.1fd)!",
                    st.horizon_days, self.macro_guard.horizon_warn_days,
                )
                if notify_events:
                    self.notify(
                        f"⚠️ <b>КАЛЕНДАРЬ НОВОСТЕЙ: МАЛЫЙ ГОРИЗОНТ ({st.horizon_days:.1f} дн.)</b>\n"
                        f"До конца <code>config/macro_events_utc.json</code> осталось меньше 3 дней.\n"
                        f"Запусти <code>python update_macro_calendar.py</code> или проверь cron."
                    )
            if st.in_blackout and st.active_event is not None:
                self._active_macro_event = st.active_event
                if notify_events and self._last_news_notified_iso != st.active_event.iso_utc:
                    self._last_news_notified_iso = st.active_event.iso_utc
                    rel_pl = fmt_warsaw(st.active_event.dt_utc, "%Y-%m-%d %H:%M %Z")
                    start_pl = fmt_warsaw(st.blackout_start_utc, "%H:%M") if st.blackout_start_utc else "?"
                    end_pl = fmt_warsaw(st.blackout_end_utc, "%H:%M %Z") if st.blackout_end_utc else "?"
                    self.notify(
                        f"📅 <b>МАКРО-ПАУЗА [{st.active_event.event_type}] | Входы заблокированы</b>\n"
                        f"Событие: <b>{st.active_event.title}</b>\n"
                        f"Релиз (Польша): <code>{rel_pl}</code> | Окно: <code>{start_pl}–{end_pl}</code> (<code>[-{st.pre_minutes}m..+{st.post_minutes}m)</code>)\n"
                        f"Возврат в работу: <b>{end_pl}</b> (открытые позиции, SL/TP и BE работают штатно)."
                    )
            elif (not st.in_blackout) and self._active_macro_event is not None:
                prev_ev = self._active_macro_event
                self._active_macro_event = None
                now_pl = fmt_warsaw(eval_now, "%H:%M %Z")
                logger.info("Macro blackout ended for %s (%s) — bot resumed normal entry scanning.", prev_ev.event_type, now_pl)
                if notify_events:
                    self.notify(
                        f"🟢 <b>МАКРО-ПАУЗА ЗАВЕРШЕНА [{prev_ev.event_type}] | Бот снова в работе</b>\n"
                        f"Событие: <b>{prev_ev.title}</b>\n"
                        f"Время (Польша): <code>{now_pl}</code> — новые входы разблокированы."
                    )
            return st

    def check_dd_halt(self, equity: Optional[float] = None) -> bool:
        """Track the equity peak; at -dd_halt.pct % from it, stop NEW main-bot entries (own-rules coins keep trading).
        Stays on until reset with the Telegram button. Returns True while halted."""
        if not self.dd_halt_enabled:
            return False
        try:
            eq = float(equity if equity is not None else self.last_equity)
            if eq <= 0:
                return self.journal.get_kv("dd_halt", "0") == "1"
            peak = float(self.journal.get_kv("dd_peak", "0") or 0.0)
            if eq > peak:
                peak = eq
                self.journal.set_kv("dd_peak", f"{peak:.2f}")
            halted = self.journal.get_kv("dd_halt", "0") == "1"
            if (not halted) and peak > 0 and (eq - peak) / peak * 100.0 <= -self.dd_halt_pct:
                self.journal.set_kv("dd_halt", "1")
                halted = True
                logger.warning("DD halt: equity %.2f is %.1f%% below peak %.2f -> main bot stops new entries", eq, (eq - peak) / peak * 100.0, peak)
                self.notify(
                    f"🛑 <b>ОСНОВНОЙ БОТ ОСТАНОВЛЕН: ПРОСАДКА −{self.dd_halt_pct:.0f}%</b>\n"
                    f"Максимум счёта: <code>${peak:,.2f}</code> → сейчас: <code>${eq:,.2f}</code>\n"
                    "Новые входы основного бота заблокированы. Открытые сделки и их стопы/тейки работают как обычно.\n"
                    "🧩 Свои монеты торгуют дальше.\n"
                    "Включить обратно — кнопкой «▶️ Снять стоп просадки» в «Статусе»."
                )
            return halted
        except Exception as exc:
            logger.warning("DD halt check failed (ignored): %s", exc)
            return False

    def reset_dd_halt(self) -> None:
        """Clear the halt and start counting the drawdown from the current equity."""
        try:
            eq = float(self.refresh_balance()[0])
        except Exception:
            eq = float(self.last_equity)
        self.journal.set_kv("dd_halt", "0")
        self.journal.set_kv("dd_peak", f"{max(0.0, eq):.2f}")

    def check_daily_stop(self) -> Dict[str, Any]:
        with self._lock:
            eq, _ = self.refresh_balance()
            ds = self.journal.ensure_daily_state(eq)
            start_eq = ds["start_equity"]
            daily_pnl_usd = eq - start_eq
            daily_pnl_pct = (daily_pnl_usd / start_eq * 100.0) if start_eq > 0 else 0.0

            if self.daily_loss_limit_pct <= 0:
                if ds["halted"]:
                    self.journal.clear_daily_halted()
                ds["halted"] = False
                ds["halt_notified"] = False
            elif (not ds["halted"]) and daily_pnl_pct <= -self.daily_loss_limit_pct:
                self.journal.mark_daily_halted(notified=True)
                ds["halted"] = True
                msg = (
                    f"🚨 <b>ДНЕВНОЙ СТОП -{self.daily_loss_limit_pct:.1f}% UTC АКТИВИРОВАН</b>\n"
                    f"Стратегия: <b>{self.strategy_name}</b>\n"
                    f"Баланс на 00:00 UTC: <code>${start_eq:,.2f}</code> → Текущий: <code>${eq:,.2f}</code>\n"
                    f"Дневной PnL: <b>{daily_pnl_usd:+,.2f} USDT ({daily_pnl_pct:+.2f}%)</b>\n"
                    f"Новые входы заблокированы до 00:00 UTC. Защитные SL/TP сохранены."
                )
                logger.warning("Daily loss limit hit: %.2f%%", daily_pnl_pct)
                self.notify(msg)

            ds["current_equity"] = eq
            ds["daily_pnl_usd"] = round(daily_pnl_usd, 2)
            ds["daily_pnl_pct"] = round(daily_pnl_pct, 2)
            return ds

    # ------------------------------------------------------------------
    # Order Placement: Leg 1 Market IOC + Atomic SL + Leg 2 Limit DCA + Limit Maker TP
    # ------------------------------------------------------------------
    def _place_market_entry_with_sl(
        self, symbol: str, side: str, qty: float, sl_price: float
    ) -> str:
        """Open Leg 1 immediately via Market IOC with atomic server-side Market Stop-Loss."""
        if self.dry_run:
            return f"PAPER-MKT-{symbol}-{int(time.time() * 1000)}"
        priv = self.client._require_private()
        bybit_side = "Buy" if side == "LONG" else "Sell"
        resp = priv.place_order(
            category="linear",
            symbol=symbol,
            side=bybit_side,
            orderType="Market",
            qty=fmt_num(qty),
            stopLoss=fmt_num(sl_price),
            slTriggerBy="MarkPrice",
            tpslMode="Full",
            timeInForce="IOC",
            positionIdx=0,
        )
        if resp.get("retCode") != 0:
            raise RuntimeError(f"Bybit Market place_order failed for {symbol}: {resp}")
        return str(resp["result"].get("orderId", ""))

    def _place_dca_limit_order(
        self, symbol: str, side: str, qty: float, price: float, pos_id: Optional[int] = None
    ) -> str:
        """Place resting Leg 2 Limit GTC DCA order (Maker 0.02%, reduceOnly=False, tagged with orderLinkId)."""
        if self.dry_run or not self.client.has_credentials:
            return f"PAPER-DCA-{symbol}-{int(time.time() * 1000)}"
        priv = self.client._require_private()
        bybit_side = "Buy" if side == "LONG" else "Sell"
        link_id = f"vika-dca-{int(pos_id or 0)}-{int(time.time() * 1000)}"
        resp = priv.place_order(
            category="linear",
            symbol=symbol,
            side=bybit_side,
            orderType="Limit",
            qty=fmt_num(qty),
            price=fmt_num(price),
            timeInForce="GTC",
            reduceOnly=False,
            positionIdx=0,
            orderLinkId=link_id,
        )
        if resp.get("retCode") != 0:
            raise RuntimeError(f"Bybit Leg-2 DCA Limit failed for {symbol}: {resp}")
        oid = str(resp["result"].get("orderId", ""))
        logger.info("Placed Leg-2 DCA Limit %s %s qty=%s @ %s id=%s link=%s", symbol, bybit_side, qty, price, oid, link_id)
        return oid

    def _cancel_dca_order_safely(self, symbol: str, dca_oid: str, reason: str = "") -> bool:
        """
        Cancel a resting Leg-2 DCA limit order with 3 retries; if transient errors persist,
        enqueue into SQLite `pending_cancels` so `sync_with_exchange` retries until confirmed!
        """
        oid = str(dca_oid or "").strip()
        if not oid or self.dry_run or not self.client.has_credentials:
            return True
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            if attempt > 0:
                time.sleep(0.25)
            try:
                self.client.cancel_order(symbol, oid)
                self.journal.remove_pending_cancel(oid)
                return True
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "DCA cancel retry %d/3 failed for %s (%s) [%s]: %s",
                    attempt + 1, symbol, oid, reason, exc,
                )
        self.journal.add_pending_cancel(oid, symbol, reason=reason)
        logger.error(
            "Enqueued uncancelled DCA order %s (%s) into SQLite pending_cancels [%s]: %s",
            oid, symbol, reason, last_exc,
        )
        self.notify_throttled(
            "_last_dca_cancel_warn_ts",
            300.0,
            f"⚠️ <b>ОШИБКА ОТМЕНЫ ЛИМИТКИ DCA | {symbol}</b>\n"
            f"Ордер <code>{oid}</code> поставлен в очередь повторной отмены SQLite (<code>{reason}</code>): <code>{last_exc}</code>",
        )
        return False

    def _place_limit_tp(self, symbol: str, side: str, qty: float, tp_price: float) -> Optional[str]:
        """Place resting reduceOnly Limit GTC Take-Profit order in the book (Maker 0.02%)."""
        if self.dry_run or not self.client.has_credentials:
            return f"PAPER-TP-{symbol}"
        close_side = "Sell" if side == "LONG" else "Buy"
        try:
            res = self.client.place_limit_tp_order(symbol, close_side, qty, tp_price)
            oid = str(res.get("orderId", ""))
            logger.info("Placed Limit Maker TP for %s (%s qty=%s @ %s) id=%s", symbol, close_side, qty, tp_price, oid)
            return oid
        except Exception as exc:
            logger.error("Failed placing Limit Maker TP for %s @ %s: %s (falling back to server TP)", symbol, tp_price, exc)
            try:
                priv = self.client._require_private()
                priv.set_trading_stop(
                    category="linear",
                    symbol=symbol,
                    takeProfit=fmt_num(tp_price),
                    tpTriggerBy="MarkPrice",
                    tpslMode="Full",
                    positionIdx=0,
                )
            except Exception as exc2:
                logger.error("Fallback set_trading_stop TP also failed for %s: %s", symbol, exc2)
            return None

    def _cancel_existing_limit_tps(self, symbol: str, side: str, ex_ord_list: Optional[List[Dict[str, Any]]] = None) -> None:
        if self.dry_run or not self.client.has_credentials:
            return
        close_side = "Sell" if side == "LONG" else "Buy"
        orders = ex_ord_list if ex_ord_list is not None else self.client.get_open_orders(symbol)
        for o in orders:
            if _is_reduce_only_limit_tp(o, symbol, close_side) and o.get("orderId"):
                try:
                    self.client.cancel_order(symbol, str(o["orderId"]))
                except Exception as exc:
                    logger.warning("Failed cancelling old Limit TP %s for %s: %s", o.get("orderId"), symbol, exc)

    # ------------------------------------------------------------------
    # Open Signal (V2 Clean: 5x15%, 10x Isolated, Cap $5k/$2.5k, AntiSalvo, Macro, 2-Step DCA)
    # ------------------------------------------------------------------
    def _eq_level(self, ev: Any) -> Optional[float]:
        """Blocking EQH/EQL price for this signal, None when the entry is free (or the filter has no data)."""
        side = str(ev.final_signal or "")
        if not self.eq_enabled or self.eq_fetcher is None or side not in ("LONG", "SHORT"):
            return None
        try:
            hit, lvl = EQF.blocking_level(self.eq_fetcher(str(ev.symbol)), side, int(ev.bar_ts), self.eq_dist_pct)
        except Exception as exc:  # no data -> the entry is not filtered, visible in the log
            logger.warning("EQ filter unavailable for %s %s: %s", ev.symbol, side, exc)
            return None
        return lvl if hit else None

    def _spike_share(self, ev: Any) -> Optional[float]:
        """Taker buy share of the BTC spike that blocks this signal, None when free (or Binance has no data)."""
        side = str(ev.final_signal or "")
        if not self.spike_enabled or self.spike_fetcher is None or side not in ("LONG", "SHORT"):
            return None
        try:
            bar_ts = int(ev.bar_ts)
            if self._spike_cache[0] != bar_ts:
                try:
                    self._spike_cache = (bar_ts, self.spike_fetcher())
                except Exception as exc:
                    self._spike_cache = (bar_ts, exc)
            data = self._spike_cache[1]
            if isinstance(data, Exception):
                raise data
            hit, share = SPK.blocked(data, side, bar_ts, **self.spike_cfg)
        except Exception as exc:  # no data -> the entry is not filtered, the owner is told
            logger.warning("Spike filter unavailable for %s %s: %s", ev.symbol, side, exc)
            self.notify_throttled(
                "_last_spike_warn_ts", 6 * 3600.0,
                "⚠️ <b>Фильтр всплеска не работает</b>: нет данных Binance. Бот торгует без него.",
            )
            return None
        return share if hit else None

    def open_signal(
        self,
        ev: Any,
        *,
        btc_regime: Optional[BtcL2Regime] = None,
        own: Optional[Any] = None,
    ) -> Optional[int]:
        is_own = own is not None
        eq_hit = self._eq_level(ev)  # candle download stays outside the lock
        spike_hit = self._spike_share(ev)
        with self._lock:
            self.last_skip_reason = None
            sym = str(ev.symbol)
            side = str(ev.final_signal or "")
            if side not in ("LONG", "SHORT"):
                return None

            if self.margin_mode == "ISOLATED" and (not self.dry_run) and self.client.has_credentials and (not self.margin_mode_verified):
                self.last_skip_reason = "MARGIN_MODE_ERR"
                logger.error(
                    "BLOCKED %s %s: Isolated Margin / One-Way mode not verified (%s)!",
                    sym, side, self.margin_mode_error,
                )
                self.notify_throttled(
                    "_last_exec_err_warn_ts",
                    900.0,
                    f"🚨 <b>ВХОД ЗАБЛОКИРОВАН (НЕ АКТИВНА ИЗОЛИРОВАННАЯ МАРЖА)</b>\n"
                    f"Сигнал <code>{sym} {side}</code> отклонён: аккаунт не переведён в Isolated One-Way!\n"
                    f"Причина: <code>{self.margin_mode_error}</code>",
                )
                return None

            is_q4_tier2 = (int(getattr(ev, "tier", 1)) >= 2) or (str(ev.key) == "Q4_QUIET_SWING_TRAP")
            if is_q4_tier2:
                if not self.q4_idle_enabled:
                    self.last_skip_reason = "Q4_DISABLED"
                    logger.info("Skip %s %s: Q4 idle-fill disabled (q4_idle_fill.enabled=false)", sym, side)
                    return None
                if side == "LONG" and not self.q4_long_enabled:
                    self.last_skip_reason = "Q4_DISABLED"
                    logger.info("Skip %s LONG: Q4 LONG disabled (q4_idle_fill.long_enabled=false)", sym)
                    return None
                if side == "SHORT" and not self.q4_short_enabled:
                    self.last_skip_reason = "Q4_DISABLED"
                    logger.info("Skip %s SHORT: Q4 SHORT disabled (q4_idle_fill.short_enabled=false)", sym)
                    return None

            if side == "LONG" and self.allowed_directions not in ("long_short", "only_long"):
                self.last_skip_reason = "BTC_REGIME_BLOCK"
                return None
            if side == "SHORT" and self.allowed_directions not in ("long_short", "only_short"):
                self.last_skip_reason = "BTC_REGIME_BLOCK"
                return None

            if sym in self.setup_failed and not self._retry_symbol_setup(sym):
                self.last_skip_reason = "SETUP_FAILED"
                logger.info("Skip %s %s: leverage/margin not confirmed by Bybit (%s)", sym, side, self.setup_failed.get(sym))
                return None

            regime = btc_regime or self.last_btc_regime
            if regime is not None and not is_own:
                if side == "LONG" and not regime.allow_long:
                    self.last_skip_reason = "BTC_REGIME_BLOCK"
                    logger.info("Skip %s LONG: BTC 4H+1D regime blocks LONG (%s)", sym, regime.mode_label)
                    return None
                if side == "SHORT" and not regime.allow_short:
                    self.last_skip_reason = "BTC_REGIME_BLOCK"
                    logger.info("Skip %s SHORT: BTC 4H+1D regime blocks SHORT (%s)", sym, regime.mode_label)
                    return None

            # Macro calendar blackout [T-5h .. T+1h), own coins too, anchored to closed 15m candle close + wall clock
            bar_close_utc = datetime.fromtimestamp((int(ev.bar_ts) + M15_MS) / 1000.0, tz=timezone.utc)
            eval_macro_utc = max(datetime.now(WARSAW_TZ).astimezone(timezone.utc), bar_close_utc)
            macro_st = self.check_macro_calendar(notify_events=True, now_utc=eval_macro_utc)
            if macro_st is not None and macro_st.in_blackout:
                self.last_skip_reason = "MACRO_BLACKOUT"
                ev_t = macro_st.active_event.event_type if macro_st.active_event else "MACRO"
                logger.info("Skip %s %s: US macro blackout active [%s]", sym, side, ev_t)
                return None

            # EQH/EQL: no SHORT right above equal lows, no LONG right under equal highs
            if eq_hit is not None:
                self.last_skip_reason = "EQ_LEVEL"
                logger.info("Skip %s %s: %s %.8g within %g%%", sym, side, "EQL" if side == "SHORT" else "EQH", eq_hit, self.eq_dist_pct)
                return None

            # BTC volume spike: no SHORT after heavy buying, no LONG after heavy selling
            if spike_hit is not None:
                self.last_skip_reason = "BTC_SPIKE"
                logger.info("Skip %s %s: BTC volume spike, taker buy share %.2f", sym, side, spike_hit)
                return None

            if self.journal.get_last_signal_bar_ts(sym, side) >= int(ev.bar_ts):
                self.last_skip_reason = "DUP_BAR"
                return None
            if self.journal.is_paused():
                self.last_skip_reason = "BOT_PAUSED"
                logger.info("Skip %s %s: bot is PAUSED", sym, side)
                return None

            ds = self.check_daily_stop()
            if (not is_own) and self.check_dd_halt(ds.get("current_equity")):
                self.last_skip_reason = "DD_HALT"
                logger.info("Skip %s %s: main bot halted after -%.0f%% drawdown", sym, side, self.dd_halt_pct)
                return None
            if self.daily_loss_limit_pct > 0 and ds["halted"]:
                self.last_skip_reason = "DAILY_STOP"
                logger.info("Skip %s %s: daily -%.1f%% stop active", sym, side, self.daily_loss_limit_pct)
                return None

            now_ms = int(time.time() * 1000)
            if is_own:
                pass
            elif now_ms < self.journal.get_ac_pause_until_ms(side):
                self.last_skip_reason = "AC_PAUSE"
                logger.info("Skip %s %s: AC %dh pause active for %s", sym, side, self.ac_pause_hours, side)
                return None
            if (not is_own) and now_ms < self.journal.get_coin_probation_until_ms(sym):
                self.last_skip_reason = "PROBATION"
                logger.info("Skip %s %s: symbol in Coin Probation (%dd quarantine)", sym, side, self.probation_pause_days)
                return None
            if (not is_own) and self.coin_sl_cooldown_hours > 0 and now_ms < self.journal.get_coin_sl_cooldown_until_ms(sym):
                self.last_skip_reason = "COIN_SL_COOLDOWN"
                logger.info("Skip %s %s: symbol in %dh post-Hard-SL cooldown", sym, side, self.coin_sl_cooldown_hours)
                return None
            if (not is_own) and now_ms < self.journal.get_cooldown_until_ms(sym, side):
                self.last_skip_reason = "COOLDOWN"
                logger.info("Skip %s %s: symbol in post-close cooldown", sym, side)
                return None

            # AntiSalvo: max 2 LONG / max 2 SHORT per closed 15m bar
            bar_key = (int(ev.bar_ts), side)
            bar_lim = self.max_entries_per_bar_l if side == "LONG" else self.max_entries_per_bar_s
            used_bar = self._bar_entry_counts.get(bar_key, 0)
            if (not is_own) and bar_lim > 0 and used_bar >= bar_lim:
                self.last_skip_reason = "ANTISALVO"
                logger.info("Skip %s %s: AntiSalvo max %d/%d entries per bar reached", sym, side, used_bar, bar_lim)
                return None

            active = self.journal.get_active_positions()
            if is_q4_tier2 and len(active) > self.q4_max_open_for_entry:
                self.last_skip_reason = "Q4_SLOTS"
                logger.info(
                    "Skip %s %s [Q4 Tier-2]: active positions %d > max_open_for_entry %d",
                    sym, side, len(active), self.q4_max_open_for_entry,
                )
                return None
            if any(p["symbol"] == sym for p in active):
                self.last_skip_reason = "SYMBOL_ACTIVE"
                logger.info("Skip %s %s: symbol already active", sym, side)
                return None
            if sym in self.leverage_kept:
                # Put the configured leverage back before a new entry; impossible while a position is still open
                self.ensure_margin_and_leverage([sym])
                if sym in self.setup_failed:
                    self.last_skip_reason = "SETUP_FAILED"
                    return None
                if sym in self.leverage_kept:
                    self.last_skip_reason = "SYMBOL_ACTIVE"
                    logger.info("Skip %s %s: a position outside the bot is open on the exchange", sym, side)
                    return None
            if len(active) >= self.max_open:
                self.last_skip_reason = "MAX_SLOTS"
                logger.info("Skip %s %s: max total slots %d/%d reached", sym, side, len(active), self.max_open)
                return None
            # own-rules positions use their own slots budget: they count for total slots / margin, not for the bot's direction limits
            same_dir_cnt = sum(1 for p in active if p["side"] == side and not OWN.is_own_key(p.get("key_name")))
            if (not is_own) and same_dir_cnt >= self.max_same_dir:
                self.last_skip_reason = "MAX_SAME_DIR"
                logger.info("Skip %s %s: AntiSalvo max_same_direction %d/%d reached", sym, side, same_dir_cnt, self.max_same_dir)
                return None
            same_key_cnt = sum(1 for p in active if p["side"] == side and p["key_name"] == ev.key)
            if (not is_own) and same_key_cnt >= self.max_same_key:
                self.last_skip_reason = "MAX_SAME_KEY"
                logger.info("Skip %s %s: max_same_key %d/%d reached for %s", sym, side, same_key_cnt, self.max_same_key, ev.key)
                return None

            wb = self.last_wallet_balance
            if wb < 50.0 or self.last_equity < 50.0:
                self.last_skip_reason = "LOW_BALANCE"
                logger.warning("Skip %s %s: balance too low (wb=$%.2f eq=$%.2f)", sym, side, wb, self.last_equity)
                self.notify_throttled(
                    "_last_low_margin_warn_ts",
                    1800.0,
                    f"⚠️ <b>ВХОД ПРОПУЩЕН: НИЗКИЙ БАЛАНС ($50 МИН.)</b>\n"
                    f"Сигнал <code>{sym} {side}</code> отклонён: баланс <code>${wb:,.2f}</code> / эквити <code>${self.last_equity:,.2f}</code>.",
                )
                return None

            in_storm = (bool(regime.in_storm) if regime is not None else False) and not is_own
            if in_storm and sym in self.storm_blocked_symbols:
                self.last_skip_reason = "STORM_COIN_BLOCK"
                logger.info("Skip %s %s: coin is blocked during storm", sym, side)
                return None
            s_mult = self.get_effective_storm_size_mult() if in_storm else 1.0
            ev_b15 = getattr(ev, "btc_15m_aligned", None)
            if ev_b15 is None and regime is not None and getattr(regime, "btc_15m_up", None) is not None:
                ev_b15 = bool(regime.btc_15m_up) if side == "LONG" else (not bool(regime.btc_15m_up))
            if is_q4_tier2 and self.q4_btc15_aligned_only and ev_b15 is False:
                self.last_skip_reason = "Q4_B15_CONTRA"
                logger.info("Skip %s %s [Q4]: BTC 15m points against the trade", sym, side)
                return None
            c_mult = self.btc15_contra_mult if (self.btc15_adaptive_enabled and ev_b15 is False) else 1.0
            taper_m = float(self.same_dir_taper[min(same_dir_cnt, len(self.same_dir_taper) - 1)])
            eff_cap = self.storm_max_margin_usd if in_storm else self.max_margin_usd
            dep_mode = self.journal.get_deposit_pct_mode()
            dep_mult = dep_mode / 100.0
            if is_own:
                full_margin = min(wb * self.own.margin_pct * dep_mult, self.max_margin_usd)
            else:
                full_margin = min(wb * self.margin_pct * s_mult * c_mult * taper_m * dep_mult, eff_cap)
            if full_margin < 10.0:
                self.last_skip_reason = "MARGIN_LT_10"
                logger.warning(
                    "Skip %s %s: slot margin $%.2f < $10.0 minimum (wb=$%.2f, margin_pct=%.1f%%, storm=%s, s_mult=%.2f, dep=%d%%)",
                    sym, side, full_margin, wb, self.margin_pct * 100.0, in_storm, s_mult, dep_mode,
                )
                self.notify_throttled(
                    "_last_low_margin_warn_ts",
                    1800.0,
                    f"⚠️ <b>ВХОД ПРОПУЩЕН: МАРЖА СЛОТА МЕНЬШЕ $10</b>\n"
                    f"Сигнал <code>{sym} {side}</code> отклонён: расчётная маржа слота <code>${full_margin:.2f} &lt; $10.00</code>\n"
                    f"Баланс: <code>${wb:,.2f}</code> | Слот: <code>{self.margin_pct*100:.0f}%</code> | Депозит: <code>{dep_mode}%</code>"
                    + (f" | ⚡Шторм x{s_mult:g}" if in_storm else ""),
                )
                return None

            # STRICT 100% Bybit Initial Margin Reserve Check (live positions + resting Leg-2 DCA limits <= 85% free_base)
            snap = self.get_margin_reserve_snapshot()
            free_base = snap["free_base"]
            reserved_now = snap["reserved_usd"]
            projected_pct = ((reserved_now + full_margin) * self.margin_fee_reserve_mult / max(free_base, 1.0)) * 100.0
            if (reserved_now + full_margin) * self.margin_fee_reserve_mult > free_base * self.max_total_margin_pct:
                self.last_skip_reason = "RESERVE_LIMIT"
                logger.warning(
                    "Skip %s %s: Bybit margin reserve %.1f%% > %.1f%% (reserved=$%.1f + new=$%.1f, free=$%.1f)",
                    sym, side, projected_pct, self.max_total_margin_pct * 100.0, reserved_now, full_margin, free_base,
                )
                now_mono = time.monotonic()
                if (now_mono - self._last_margin_warn_ts) >= 1800:
                    self._last_margin_warn_ts = now_mono
                    self.notify(
                        f"⚠️ <b>ЛИМИТ РЕЗЕРВА МАРЖИ BYBIT ({self.max_total_margin_pct*100:.0f}%)</b>\n"
                        f"Вход <code>{sym} {side}</code> отклонён: резерв достиг бы <b>{projected_pct:.1f}%</b>\n"
                        f"Зарезервировано: <code>${reserved_now:,.1f}</code> | Свободная база: <code>${free_base:,.1f}</code>"
                    )
                return None

            spec = self.specs[sym]
            eff_lev = self._effective_leverage(sym)
            ref_price = round_tick(float(ev.close_price), spec.tick_size)

            slot_entry_mode = self.journal.get_slot_entry_mode()
            dca_auto_mode = self.journal.get_dca_auto_mode()
            auto_dca = self.dca_enabled and (slot_entry_mode == "SPLIT") and (dca_auto_mode == "AUTO")
            if self.dca_enabled:
                leg1_frac = 1.0 if slot_entry_mode == "100" else (self.storm_leg1_pct if in_storm else self.dca_leg1_pct)
                dca_step = 0.0 if slot_entry_mode == "100" else (self.storm_step_pct if in_storm else self.dca_step_pct)
                sl_pct = self._safe_sl_pct(sym, self.storm_sl_pct if in_storm else self.dca_sl_pct)
                tp_pct = self.storm_tp_pct if in_storm else self.dca_tp_pct
            else:
                leg1_frac = 1.0
                dca_step = 0.0
                sl_pct = self._safe_sl_pct(sym, self.dca_sl_pct)
                tp_pct = self.dca_tp_pct
            tp_pct = tp_pct * V7.tp_mult_for(self.v7, self.journal, str(ev.key))
            if is_own:
                leg1_frac, dca_step, auto_dca = 1.0, 0.0, False
                sl_pct, tp_pct = self._safe_sl_pct(sym, own.sl), own.tp

            m1 = full_margin * leg1_frac
            m2 = full_margin * (1.0 - leg1_frac)
            qty1 = round_step_down((m1 * eff_lev) / ref_price, spec.qty_step)
            if qty1 < spec.min_order_qty or (qty1 * ref_price) < max(spec.min_notional, 5.0):
                logger.warning("Skip %s %s: Leg-1 qty %.6f below min lot/notional", sym, side, qty1)
                return None

            tp_price, sl_price, be_trig_px, be_lock_px, dca_px = self._calc_levels_for(
                sym, side, ref_price, in_storm=in_storm, tp_pct=tp_pct, own=own
            )
            entry_price = ref_price
            fill_qty = qty1

            # 0. Persist PENDING_OPEN draft to SQLite BEFORE sending market entry order (crash/restart atomic guard)
            dca_qty_plan = 0.0
            if auto_dca and m2 >= 5.0 and dca_px > 0:
                cand_dq = round_step_down((m2 * eff_lev) / dca_px, spec.qty_step)
                if cand_dq >= spec.min_order_qty and (cand_dq * dca_px) >= max(spec.min_notional, 5.0):
                    dca_qty_plan = cand_dq
            m1_plan = round(qty1 * ref_price / eff_lev, 2)
            dca_m_plan = round(dca_qty_plan * dca_px / eff_lev, 2) if dca_qty_plan > 0 else 0.0
            res_plan = round(m1_plan + dca_m_plan, 2)
            filters_snap = {
                "rvol": float(getattr(ev, "rvol", 0.0)),
                "retail_ls_z": float(getattr(ev, "retail_ls_z", 0.0)),
                "funding_bps": float(getattr(ev, "funding_bps", 0.0)),
                "in_storm": in_storm,
                "dca_step_pct": round(dca_step * 100.0, 2),
                "deposit_pct_mode": dep_mode,
                "dca_auto_mode": dca_auto_mode,
                "slot_entry_mode": slot_entry_mode,
            }
            pos_id = self.journal.add_position(
                symbol=sym,
                side=side,
                key_name=str(ev.key),
                status="PENDING_OPEN",
                order_id="",
                entry_price=ref_price,
                qty=qty1,
                margin_usd=m1_plan,
                reserved_margin_usd=res_plan,
                leverage=eff_lev,
                tp_price=tp_price,
                sl_price=sl_price,
                be_trigger_price=be_trig_px,
                be_lock_price=be_lock_px,
                entry_bar_ts=int(ev.bar_ts),
                expire_ts=0,
                filters=filters_snap,
                dca_order_id="",
                dca_price=dca_px if dca_qty_plan > 0 else 0.0,
                dca_qty=dca_qty_plan,
                dca_filled_qty=0.0,
                dca_margin_usd=dca_m_plan,
                dca_status="PENDING" if dca_qty_plan > 0 else "NONE",
                in_storm=in_storm,
                tp_pct=round(tp_pct * 100.0, 3),
            )
            if V7.tp_mult_for(self.v7, self.journal, str(ev.key)) < 1.0:
                V7.add_mark(self.journal, pos_id, "tp3")

            # 1. Leg 1 Market IOC with atomic server-side Market SL
            mkt_oid = ""
            try:
                mkt_oid = self._place_market_entry_with_sl(sym, side, qty1, sl_price)
            except Exception as exc:
                if self.dry_run or "Bybit Market place_order failed" in str(exc):
                    self.journal.mark_cancelled(pos_id, "ORDER_REJECTED")
                    logger.error("ORDER_REJECTED for %s %s: %s", sym, side, exc)
                    self.notify(
                        f"🚫 <b>ОТКАЗ BYBIT (ORDER_REJECTED) | {sym} {side}</b>\n"
                        f"<code>{str(exc)[:300]}</code>"
                    )
                    raise
                try:
                    ex_chk = self.client.get_positions(sym)
                except Exception:
                    self.journal.set_last_signal_bar_ts(sym, int(ev.bar_ts), side)
                    raise exc
                if not ex_chk:
                    self.journal.mark_cancelled(pos_id, "ORDER_FAILED")
                    logger.error("ORDER_FAILED for %s %s: %s", sym, side, exc)
                    self.notify(
                        f"🚫 <b>ОШИБКА ВХОДА (ORDER_FAILED) | {sym} {side}</b>\n"
                        f"<code>{str(exc)[:300]}</code>"
                    )
                    raise

            if mkt_oid:
                self.journal.set_order_id(pos_id, mkt_oid)
            self.journal.set_last_signal_bar_ts(sym, int(ev.bar_ts), side)

            # 2. Confirm actual Leg-1 fill price & qty from exchange (6 x 0.5s = 3.0s)
            confirmed = self.dry_run or (not self.client.has_credentials)
            live_liq_px = 0.0
            if not confirmed:
                for _ in range(6):
                    time.sleep(0.5)
                    try:
                        ex_p = self.client.get_positions(sym)
                        if ex_p and float(ex_p[0].get("size") or 0.0) > 0:
                            avg_p = float(ex_p[0].get("avgPrice") or 0.0)
                            ex_sz = float(ex_p[0].get("size") or 0.0)
                            live_liq_px = float(ex_p[0].get("liqPrice") or 0.0)
                            if avg_p > 0:
                                entry_price = avg_p
                            if ex_sz > 0:
                                fill_qty = ex_sz
                            confirmed = True
                            break
                    except Exception as exc:
                        logger.warning("Post-market fill lookup retry for %s: %s", sym, exc)

            if not confirmed:
                if not is_own:
                    self._bar_entry_counts[bar_key] = used_bar + 1
                if len(self._bar_entry_counts) > 32:
                    for old_k in sorted(self._bar_entry_counts.keys())[:-16]:
                        self._bar_entry_counts.pop(old_k, None)
                logger.warning(
                    "Leg-1 position %s %s (id=%s, orderId=%s) not confirmed on Bybit after 3.0s; keeping in PENDING_OPEN for recover_pending_open_positions.",
                    sym, side, pos_id, mkt_oid,
                )
                return pos_id

            tp_price, actual_sl, be_trig_px, be_lock_px, dca_px = self._calc_levels_for(
                sym, side, entry_price, in_storm=in_storm, tp_pct=tp_pct, own=own
            )
            # Live Bybit liqPrice guard: ensure server SL is strictly inside liquidation price
            if live_liq_px > 0:
                if side == "LONG" and actual_sl <= live_liq_px * 1.003:
                    safe_sl = round_tick(min(entry_price * 0.995, live_liq_px * 1.005), spec.tick_size)
                    logger.warning("Clamping %s LONG SL %s -> %s inside live liqPrice %s", sym, actual_sl, safe_sl, live_liq_px)
                    actual_sl = safe_sl
                elif side == "SHORT" and actual_sl >= live_liq_px * 0.997:
                    safe_sl = round_tick(max(entry_price * 1.005, live_liq_px * 0.995), spec.tick_size)
                    logger.warning("Clamping %s SHORT SL %s -> %s inside live liqPrice %s", sym, actual_sl, safe_sl, live_liq_px)
                    actual_sl = safe_sl

            if (not self.dry_run) and self.client.has_credentials and abs(actual_sl - sl_price) >= spec.tick_size * 0.5:
                try:
                    self.client.set_trading_stop(sym, actual_sl)
                    sl_price = actual_sl
                except Exception as exc:
                    logger.warning("Keeping initial atomic SL %s for %s (%s)", sl_price, sym, exc)

            # 3. Place resting Limit Maker TP for Leg-1 qty
            if self.tp_order_type == "Limit":
                self._place_limit_tp(sym, side, fill_qty, tp_price)

            # 4. Place resting Leg-2 Limit GTC DCA order (only when dca_auto_mode == AUTO)
            dca_oid = ""
            dca_qty = 0.0
            dca_status = "NONE"
            actual_m1 = round(fill_qty * entry_price / eff_lev, 2)
            reserved_total = actual_m1
            if auto_dca and m2 >= 5.0 and dca_px > 0:
                dca_qty = round_step_down((m2 * eff_lev) / dca_px, spec.qty_step)
                if dca_qty >= spec.min_order_qty and (dca_qty * dca_px) >= max(spec.min_notional, 5.0):
                    try:
                        dca_oid = self._place_dca_limit_order(sym, side, dca_qty, dca_px, pos_id=pos_id)
                        dca_status = "PENDING"
                        reserved_total = round(actual_m1 + (dca_qty * dca_px / eff_lev), 2)
                    except Exception as exc:
                        logger.error("Failed placing Leg-2 DCA limit for %s: %s (Leg 1 stays protected by SL/TP)", sym, exc)
                        dca_qty = 0.0

            self.journal.finalize_pending_open(
                pos_id,
                order_id=mkt_oid,
                entry_price=entry_price,
                qty=fill_qty,
                margin_usd=actual_m1,
                reserved_margin_usd=reserved_total,
                tp_price=tp_price,
                sl_price=sl_price,
                be_trigger_price=be_trig_px,
                be_lock_price=be_lock_px,
                dca_order_id=dca_oid,
                dca_price=dca_px if dca_qty > 0 else 0.0,
                dca_qty=dca_qty,
                dca_margin_usd=round(dca_qty * dca_px / eff_lev, 2) if dca_qty > 0 else 0.0,
                dca_status=dca_status,
                dca_filled_qty=0.0,
            )

            if not is_own:
                self._bar_entry_counts[bar_key] = used_bar + 1
            if len(self._bar_entry_counts) > 32:
                for old_k in sorted(self._bar_entry_counts.keys())[:-16]:
                    self._bar_entry_counts.pop(old_k, None)

            snap_after = self.get_margin_reserve_snapshot()
            badge = "🟢 LONG" if side == "LONG" else "🔴 SHORT"
            mode_tag = " [PAPER]" if self.dry_run else (" [DEMO]" if self.mode == "demo" else "")
            storm_tag = " ⚡" if in_storm else ""
            wb_now = float(self.last_wallet_balance or 0.0)
            m_pct = (reserved_total / wb_now * 100.0) if wb_now > 0 else 0.0
            msg = (
                f"🚀 <b>ВХОД | {sym.replace('USDT', '')} {badge}</b>{storm_tag}{mode_tag}\n"
                f"Вход: <code>{entry_price}</code>\n"
                f"TP <code>{tp_price}</code> — SL <code>{sl_price}</code>\n"
                f"Маржа: <code>${reserved_total:,.1f}</code> ({m_pct:.1f}% баланса) | резерв счёта {snap_after['reserve_pct']:.1f}%"
            )
            logger.info(
                "Opened Vika Hybrid %s %s (%s) id=%s leg1=%s@%s dca=%s@%s sl=%s tp=%s res=$%.1f (%.1f%%)",
                sym, side, ev.key, pos_id, fill_qty, entry_price, dca_qty, dca_px, sl_price, tp_price,
                reserved_total, snap_after["reserve_pct"],
            )
            self.notify(msg)
            return pos_id

    # ------------------------------------------------------------------
    # Exchange Sync (every 20s): DCA Fill Detection, TP/SL Guard & Exit Reconciliation
    # ------------------------------------------------------------------
    def _ensure_server_tpsl(
        self,
        sym: str,
        pos: Dict[str, Any],
        ep_ex: Dict[str, Any],
        ex_ord_list: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        ex_sl = float(ep_ex.get("stopLoss") or 0.0)
        ex_tp = float(ep_ex.get("takeProfit") or 0.0)
        if ex_sl <= 0:
            try:
                self.client.set_trading_stop(sym, float(pos["sl_price"]))
                logger.info("Restored missing server-side SL for %s @ %s", sym, pos["sl_price"])
            except Exception as exc:
                logger.warning("Failed to restore SL for %s: %s", sym, exc)
                if self._handle_sl_restore_failure(sym, pos, ep_ex, exc):
                    return

        if ex_tp > 0:
            return
        if self.tp_order_type == "Limit":
            close_side = "Sell" if pos["side"] == "LONG" else "Buy"
            orders = ex_ord_list if ex_ord_list is not None else []
            has_limit_tp = any(_is_reduce_only_limit_tp(o, sym, close_side) for o in orders)
            if not has_limit_tp:
                ex_sz = float(ep_ex.get("size") or pos["qty"])
                if ex_sz > 0:
                    self._place_limit_tp(sym, pos["side"], ex_sz, float(pos["tp_price"]))

    def _handle_sl_restore_failure(
        self, sym: str, pos: Dict[str, Any], ep_ex: Dict[str, Any], exc: Exception
    ) -> bool:
        """Position has no server SL and Bybit refused a new one. Returns True when it was closed."""
        side = str(pos["side"])
        sl_px = float(pos["sl_price"])
        mark = float(ep_ex.get("markPrice") or 0.0)
        size = float(ep_ex.get("size") or 0.0)
        crossed = mark > 0 and ((side == "LONG" and mark <= sl_px) or (side == "SHORT" and mark >= sl_px))
        err = exc
        if crossed and size > 0:
            close_side = "Sell" if side == "LONG" else "Buy"
            try:
                self.client.close_position_market(sym, close_side, size)
                logger.warning(
                    "Closed %s %s at market: mark %s already beyond SL %s and server SL could not be restored",
                    sym, side, mark, sl_px,
                )
                self.notify(
                    f"⚠️ <b>{sym} {side}: стоп не встал, закрыл по рынку</b>\n"
                    f"Цена <code>{mark}</code> уже за уровнем SL <code>{sl_px}</code>"
                )
                return True
            except Exception as close_exc:
                logger.error("Market close of %s %s without SL failed: %s", sym, side, close_exc)
                err = close_exc

        now = time.monotonic()
        last_alert = self._sl_alert_ts.get(sym)  # None = never alerted (monotonic clock is small right after a reboot)
        if last_alert is None or now - last_alert >= SL_ALERT_EVERY_SEC:
            self._sl_alert_ts[sym] = now
            self.notify(
                f"🚨 <b>{sym} {side} без стопа на Bybit</b>\n"
                f"Не удалось поставить SL <code>{sl_px}</code>: <code>{html.escape(str(err).splitlines()[0][:200])}</code>"
            )
        return False

    def _compute_dca_targets(
        self, pos: Dict[str, Any], ep_ex: Dict[str, Any]
    ) -> Tuple[float, float, float, float, float, float]:
        """Recompute TP and BE levels from updated exchange avgPrice & size."""
        sym = pos["symbol"]
        side = pos["side"]
        spec = self.specs.get(sym)
        tick = spec.tick_size if spec else 0.0001
        eff_lev = int(pos.get("leverage") or self._effective_leverage(sym))
        new_ep = float(ep_ex.get("avgPrice") or pos["entry_price"])
        new_qty = float(ep_ex.get("size") or pos["qty"])
        new_margin = round(new_qty * new_ep / eff_lev, 2)
        tp_pct = float(pos.get("tp_pct") or 1.5) / 100.0
        if side == "LONG":
            new_tp = round_tick(new_ep * (1.0 + tp_pct), tick)
            new_be_trig = round_tick(new_ep * (1.0 + self.be_trigger_pct), tick)
            new_be_lock = round_tick(new_ep * (1.0 + self.be_lock_pct), tick)
        else:
            new_tp = round_tick(new_ep * (1.0 - tp_pct), tick)
            new_be_trig = round_tick(new_ep * (1.0 - self.be_trigger_pct), tick)
            new_be_lock = round_tick(new_ep * (1.0 - self.be_lock_pct), tick)
        return new_ep, new_qty, new_margin, new_tp, new_be_trig, new_be_lock

    def _replace_limit_tp_for_qty(
        self,
        sym: str,
        side: str,
        qty: float,
        tp_price: float,
        ex_ord_list: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self._cancel_existing_limit_tps(sym, side, ex_ord_list)
        if self.tp_order_type == "Limit":
            self._place_limit_tp(sym, side, qty, tp_price)

    def _handle_dca_fill_on_exchange(
        self,
        pos: Dict[str, Any],
        ep_ex: Dict[str, Any],
        ex_ord_list: List[Dict[str, Any]],
        *,
        dca_filled_qty: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Recompute TP (+1.5%/+1.6%) and BE (+1.0%/+0.30%) from new avgPrice after Leg-2 DCA fills."""
        sym = pos["symbol"]
        side = pos["side"]
        new_ep, new_qty, new_margin, new_tp, new_be_trig, new_be_lock = self._compute_dca_targets(pos, ep_ex)
        tp_pct = float(pos.get("tp_pct") or 1.5) / 100.0
        tot_dca_filled = (
            float(dca_filled_qty)
            if dca_filled_qty is not None
            else float(pos.get("dca_filled_qty") or 0.0) + max(0.0, new_qty - float(pos["qty"]))
        )

        # Replace Leg-1 Limit Maker TP with full-size Limit Maker TP at recalculated avgPrice
        self._replace_limit_tp_for_qty(sym, side, new_qty, new_tp, ex_ord_list)

        # Preserve server-side SL at original Leg-1 level (recalculate only TP and BE)
        orig_sl = float(pos.get("sl_price") or 0.0)
        if orig_sl > 0 and (not self.dry_run) and self.client.has_credentials:
            spec = self.specs.get(sym)
            tick = spec.tick_size if spec else 1e-6
            ex_sl = float(ep_ex.get("stopLoss") or 0.0)
            if ex_sl <= 0 or abs(ex_sl - orig_sl) >= tick * 0.5:
                try:
                    self.client.set_trading_stop(sym, orig_sl)
                    logger.info("Preserved original Leg-1 server SL for %s @ %s after DCA fill", sym, orig_sl)
                except Exception as exc:
                    logger.warning("Failed preserving original Leg-1 SL %s for %s: %s", orig_sl, sym, exc)

        self.journal.update_dca_filled(
            pos["id"],
            new_entry_price=new_ep,
            new_qty=new_qty,
            new_margin_usd=new_margin,
            new_tp_price=new_tp,
            new_be_trigger_price=new_be_trig,
            new_be_lock_price=new_be_lock,
            dca_status="FILLED",
            dca_filled_qty=tot_dca_filled,
        )
        pos = dict(pos)
        pos.update(
            entry_price=new_ep, qty=new_qty, margin_usd=new_margin, reserved_margin_usd=new_margin,
            tp_price=new_tp, be_trigger_price=new_be_trig, be_lock_price=new_be_lock,
            dca_order_id="", dca_status="FILLED", dca_filled_qty=tot_dca_filled,
        )

        badge = "🟢 LONG" if side == "LONG" else "🔴 SHORT"
        msg = (
            f"➕ <b>ЗАЛИТА 2-Я НОГА DCA | {sym} {badge}</b>\n"
            f"Новая средняя цена: <code>{new_ep}</code> | Полный объём: <code>{new_qty}</code>\n"
            f"Пересчитан TP (Maker): <code>{new_tp}</code> (+{tp_pct*100:.1f}%) | SL сохранён: <code>{pos['sl_price']}</code>\n"
            f"Новый BE: <code>{new_be_trig} → {new_be_lock} (+0.30%)</code> | Маржа: <code>${new_margin:,.1f}</code>"
        )
        logger.info("Leg-2 DCA filled for %s %s: avg=%s qty=%s new_tp=%s", sym, side, new_ep, new_qty, new_tp)
        self.notify(msg)
        return pos

    def _apply_partial_dca_fill(
        self,
        pos: Dict[str, Any],
        ep_ex: Dict[str, Any],
        dca_ord: Dict[str, Any],
        ex_ord_list: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Track partial Leg-2 DCA execution while DCA remainder is still resting in the book."""
        sym = pos["symbol"]
        side = pos["side"]
        eff_lev = int(pos.get("leverage") or self._effective_leverage(sym))
        prev_qty = float(pos["qty"])
        new_ep, new_qty, new_margin, new_tp, new_be_trig, new_be_lock = self._compute_dca_targets(pos, ep_ex)
        delta_qty = max(0.0, new_qty - prev_qty)
        new_dca_filled = float(pos.get("dca_filled_qty") or 0.0) + delta_qty

        leaves_raw = dca_ord.get("leavesQty")
        if leaves_raw is not None and str(leaves_raw) != "":
            rem_dca_qty = max(0.0, float(leaves_raw))
        elif dca_ord.get("cumExecQty") is not None and str(dca_ord.get("cumExecQty")) != "":
            rem_dca_qty = max(0.0, float(dca_ord.get("qty") or pos.get("dca_qty") or 0.0) - float(dca_ord["cumExecQty"]))
        else:
            rem_dca_qty = max(0.0, float(pos.get("dca_qty") or 0.0) - new_dca_filled)

        dca_px = float(pos.get("dca_price") or dca_ord.get("price") or 0.0)
        new_reserved = round(new_margin + (rem_dca_qty * dca_px / eff_lev if dca_px > 0 else 0.0), 2)

        self._replace_limit_tp_for_qty(sym, side, new_qty, new_tp, ex_ord_list)
        self.journal.update_dca_partial(
            pos["id"],
            new_entry_price=new_ep,
            new_qty=new_qty,
            new_margin_usd=new_margin,
            new_reserved_margin_usd=new_reserved,
            new_tp_price=new_tp,
            new_be_trigger_price=new_be_trig,
            new_be_lock_price=new_be_lock,
            dca_filled_qty=new_dca_filled,
        )
        pos = dict(pos)
        pos.update(
            entry_price=new_ep,
            qty=new_qty,
            margin_usd=new_margin,
            reserved_margin_usd=new_reserved,
            tp_price=new_tp,
            be_trigger_price=new_be_trig,
            be_lock_price=new_be_lock,
            dca_filled_qty=new_dca_filled,
        )
        logger.info(
            "Partial Leg-2 DCA fill for %s %s: qty=%s->%s avg=%s new_tp=%s rem_dca=%s",
            sym, side, prev_qty, new_qty, new_ep, new_tp, rem_dca_qty,
        )
        return pos

    def sync_with_exchange(self) -> None:
        with self._lock:
            if self.dry_run or not self.client.has_credentials:
                self.check_daily_stop()
                return

            # 0. Drain persistent SQLite pending_cancels queue first (prevents orphan DCA orders after API hiccups)
            for pc in self.journal.get_pending_cancels():
                p_oid = str(pc.get("order_id") or "")
                p_sym = str(pc.get("symbol") or "")
                if not p_oid or not p_sym:
                    continue
                try:
                    self.client.cancel_order(p_sym, p_oid)
                    self.journal.remove_pending_cancel(p_oid)
                    logger.info("Drained pending DCA cancel %s (%s) [reason=%s]", p_oid, p_sym, pc.get("reason"))
                except Exception as exc:
                    logger.warning("Retry pending DCA cancel %s (%s) still failing: %s", p_oid, p_sym, exc)

            try:
                ex_pos_list = self.client.get_positions()
                ex_ord_list = self.client.get_open_orders()
            except Exception as exc:
                logger.warning("Exchange sync error: %s", exc)
                return

            recovered_syms = self.recover_pending_open_positions(ex_pos_list=ex_pos_list, ex_ord_list=ex_ord_list)
            if recovered_syms:
                try:
                    ex_ord_list = self.client.get_open_orders()
                except Exception as exc:
                    logger.warning("Post-recovery open orders refresh failed: %s", exc)

            ex_pos_map = {p["symbol"]: p for p in ex_pos_list}
            ex_ord_map = {str(o.get("orderId", "")): o for o in ex_ord_list if o.get("orderId")}
            self.last_exchange_positions = ex_pos_map
            now_ms = int(time.time() * 1000)

            active_positions = self.journal.get_active_positions()
            active_syms = {str(p["symbol"]) for p in active_positions}
            active_dca_oids = {str(p.get("dca_order_id") or "") for p in active_positions if p.get("dca_order_id")}

            # Sweep any orphan bot-placed DCA limit order ("vika-dca-*") whose symbol has NO active DB position
            for o in list(ex_ord_list):
                oid = str(o.get("orderId") or "")
                osym = str(o.get("symbol") or "")
                link_id = str(o.get("orderLinkId") or "")
                if (
                    oid
                    and osym
                    and _is_entry_limit_order(o)
                    and link_id.startswith("vika-dca-")
                    and osym not in active_syms
                    and oid not in active_dca_oids
                ):
                    logger.warning("Sweeping orphan bot DCA limit order %s (%s, link=%s)", oid, osym, link_id)
                    if self._cancel_dca_order_safely(osym, oid, reason="orphan_vika_dca_sweep"):
                        ex_ord_map.pop(oid, None)

            for pos in active_positions:
                sym = pos["symbol"]
                if sym in recovered_syms:
                    continue
                has_pos = sym in ex_pos_map
                dca_oid = str(pos.get("dca_order_id") or "")
                dca_pending = (pos.get("dca_status") == "PENDING") and bool(dca_oid)
                has_dca_ord = bool(dca_oid and dca_oid in ex_ord_map)

                if not has_pos:
                    # 2 retry checks of get_positions(sym) to guard against Bybit API eventual consistency
                    for _ in range(2):
                        time.sleep(0.3)
                        try:
                            retry_pos = self.client.get_positions(sym)
                            if retry_pos and float(retry_pos[0].get("size") or 0.0) > 0:
                                ex_pos_map[sym] = retry_pos[0]
                                self.last_exchange_positions[sym] = retry_pos[0]
                                has_pos = True
                                break
                        except Exception as exc:
                            logger.warning("sync_with_exchange retry get_positions(%s) failed: %s", sym, exc)

                if not has_pos:
                    age_ms = now_ms - int(pos.get("opened_at") or 0)
                    # CRITICAL: apply entry_confirm_grace_ms ONLY to PENDING / PENDING_OPEN, NEVER to confirmed OPEN!
                    if pos.get("status") in ("PENDING", "PENDING_OPEN") and age_ms < self.entry_confirm_grace_ms:
                        logger.info(
                            "Pending position %s %s id=%s missing from get_positions within grace window (%d < %d ms); skipping cancel/reconcile.",
                            sym, pos["side"], pos["id"], age_ms, self.entry_confirm_grace_ms,
                        )
                        continue
                    if dca_oid and (has_dca_ord or pos.get("dca_status") == "PENDING"):
                        self._cancel_dca_order_safely(sym, dca_oid, reason="position_closed")
                    self._cancel_existing_limit_tps(sym, pos["side"], ex_ord_list)
                    self._reconcile_missing_position(pos, now_ms, trigger_source="sync_with_exchange")
                    continue

                if pos.get("status") == "PENDING_OPEN":
                    self.recover_pending_open_positions(ex_pos_list=[ex_pos_map[sym]], ex_ord_list=ex_ord_list)
                    continue

                ep_ex = ex_pos_map[sym]
                ex_sz = float(ep_ex.get("size") or 0.0)
                ex_avg = float(ep_ex.get("avgPrice") or pos["entry_price"])
                prev_qty = float(pos["qty"])
                eff_lev = int(pos.get("leverage") or self._effective_leverage(sym))
                spec = self.specs.get(sym)
                step = spec.qty_step if spec and spec.qty_step > 0 else 1e-6
                eps_qty = max(step * 0.5, prev_qty * 1e-6, 1e-9)
                sym_ords_for_check = ex_ord_list
                tp_replaced = False

                if ex_sz > prev_qty + eps_qty:
                    if dca_pending and has_dca_ord:
                        pos = self._apply_partial_dca_fill(pos, ep_ex, ex_ord_map[dca_oid], ex_ord_list)
                        tp_replaced = True
                    elif dca_pending and not has_dca_ord:
                        pos = self._handle_dca_fill_on_exchange(pos, ep_ex, ex_ord_list)
                        tp_replaced = True
                    else:
                        # Size grew without active DCA tracking: keep TP qty synchronized
                        new_ep, new_qty, new_margin, new_tp, new_be_trig, new_be_lock = self._compute_dca_targets(pos, ep_ex)
                        self._replace_limit_tp_for_qty(sym, pos["side"], new_qty, new_tp, ex_ord_list)
                        tp_replaced = True
                        self.journal.update_dca_filled(
                            pos["id"],
                            new_entry_price=new_ep,
                            new_qty=new_qty,
                            new_margin_usd=new_margin,
                            new_tp_price=new_tp,
                            new_be_trigger_price=new_be_trig,
                            new_be_lock_price=new_be_lock,
                            dca_status=str(pos.get("dca_status") or "FILLED"),
                        )
                        pos = dict(pos)
                        pos.update(
                            entry_price=new_ep, qty=new_qty, margin_usd=new_margin, reserved_margin_usd=new_margin,
                            tp_price=new_tp, be_trigger_price=new_be_trig, be_lock_price=new_be_lock,
                        )
                elif dca_pending and (not has_dca_ord):
                    prev_dca_filled = float(pos.get("dca_filled_qty") or 0.0)
                    if prev_dca_filled > eps_qty:
                        self.journal.mark_dca_cancelled(pos["id"], "PARTIAL_FILLED", float(pos["margin_usd"]))
                        pos = dict(pos)
                        pos.update(dca_order_id="", dca_status="PARTIAL_FILLED", reserved_margin_usd=float(pos["margin_usd"]))
                        logger.info("Leg-2 DCA remainder for %s gone; preserved partial fill (qty=%s).", sym, pos["qty"])
                    else:
                        self.journal.mark_dca_cancelled(pos["id"], "CANCELLED_EXT", float(pos["margin_usd"]))
                        pos = dict(pos)
                        pos.update(dca_order_id="", dca_status="CANCELLED_EXT", reserved_margin_usd=float(pos["margin_usd"]))
                        logger.warning("Pending Leg-2 DCA limit for %s disappeared unfilled; freed reserved margin.", sym)
                elif 0 < ex_sz < prev_qty - eps_qty:
                    # Partial Limit TP reduction: cancel resting DCA order immediately so it doesn't re-add
                    dca_cancelled_ok = True
                    if dca_oid or pos.get("dca_status") == "PENDING":
                        if dca_oid:
                            self._cancel_dca_order_safely(sym, dca_oid, reason="partial_tp_reduce")
                    new_margin = round(ex_sz * ex_avg / eff_lev, 2)
                    self.journal.update_partial_tp_reduce(pos["id"], new_qty=ex_sz, new_margin_usd=new_margin, cancel_dca=True)
                    pos = dict(pos)
                    if dca_cancelled_ok:
                        pos.update(
                            qty=ex_sz,
                            margin_usd=new_margin,
                            reserved_margin_usd=new_margin,
                            dca_order_id="",
                            dca_status="CANCELLED_TP_PARTIAL" if pos.get("dca_status") == "PENDING" else pos.get("dca_status"),
                        )
                    else:
                        pos.update(qty=ex_sz, margin_usd=new_margin)
                    logger.info(
                        "Partial TP reduction for %s %s: remaining qty=%s (dca_cancelled_ok=%s).",
                        sym, pos["side"], ex_sz, dca_cancelled_ok,
                    )

                if tp_replaced:
                    try:
                        sym_ords_for_check = self.client.get_open_orders(sym)
                    except Exception:
                        sym_ords_for_check = ex_ord_list
                self._ensure_server_tpsl(sym, pos, ep_ex, sym_ords_for_check)

            try:
                self._backfill_sync_missing_exits(now_ms)
            except Exception as exc:
                logger.warning("SYNC_MISSING backfill failed: %s", exc)
            self.check_daily_stop()

    def _fetch_position_closed_pnl(
        self,
        pos: Dict[str, Any],
        *,
        until_ms: int = 0,
        attempts: int = 0,
        max_attempts_override: Optional[int] = None,
        upper_bound_ms: Optional[int] = None,
    ) -> Tuple[bool, float, float]:
        """Sum ALL partial closedPnl records belonging to this position (weighted avg exit price)."""
        sym = pos["symbol"]
        pos_id = int(pos["id"])
        opened_at = int(pos["opened_at"])
        fallback_px = float(pos["entry_price"])
        if self.dry_run or not self.client.has_credentials:
            self._last_closed_pnl_debug[pos_id] = {"dry_run": True, "records": []}
            return False, 0.0, fallback_px
        last_closed_ms = self.journal.get_last_closed_at_ms(sym, exclude_pos_id=pos_id)
        if last_closed_ms > 0 and last_closed_ms < opened_at:
            cutoff_ms = max(opened_at - 30_000, last_closed_ms + 1)
        elif last_closed_ms > 0:
            cutoff_ms = opened_at
        else:
            cutoff_ms = opened_at - 30_000

        eff_upper_ms: Optional[int] = upper_bound_ms if upper_bound_ms is not None else (int(until_ms) if until_ms > 0 else None)
        if max_attempts_override is not None:
            max_attempts = max(1, int(max_attempts_override))
        elif attempts > 0:
            max_attempts = int(attempts)
        else:
            max_attempts = self.closed_pnl_retry_attempts if pos.get("status") == "OPEN" else 1
        closed_list: List[Dict[str, Any]] = []
        matched: List[Dict[str, Any]] = []
        for attempt in range(max_attempts):
            if attempt > 0 and self.closed_pnl_retry_sleep_sec > 0:
                time.sleep(self.closed_pnl_retry_sleep_sec)
            try:
                closed_list = self.client.get_closed_pnl(sym, start_ms=max(0, opened_at - 60_000), limit=50)
            except Exception as exc:
                logger.warning("get_closed_pnl failed for %s (attempt %d/%d): %s", sym, attempt + 1, max_attempts, exc)
                self._last_closed_pnl_debug[pos_id] = {"error": str(exc), "attempt": attempt + 1}
                if attempt + 1 >= max_attempts:
                    return False, 0.0, fallback_px
                continue
            matched = [
                item for item in closed_list
                if int(item.get("updatedTime") or item.get("createdTime") or 0) >= cutoff_ms
                and (
                    eff_upper_ms is None
                    or int(item.get("updatedTime") or item.get("createdTime") or 0) <= eff_upper_ms
                )
            ]
            if matched:
                break

        self._last_closed_pnl_debug[pos_id] = {
            "cutoff_ms": cutoff_ms,
            "upper_bound_ms": eff_upper_ms,
            "raw_count": len(closed_list),
            "matched_count": len(matched),
            "matched": matched[:5],
        }

        if not matched:
            return False, 0.0, fallback_px

        total_pnl = sum(float(it.get("closedPnl") or 0.0) for it in matched)
        w_sum = 0.0
        px_w_sum = 0.0
        px_fallback: List[float] = []
        for it in matched:
            px = float(it.get("avgExitPrice") or 0.0)
            sz = float(it.get("closedSize") or it.get("qty") or 0.0)
            if px > 0:
                px_fallback.append(px)
                if sz > 0:
                    w_sum += sz
                    px_w_sum += sz * px
        if w_sum > 0:
            exit_px = px_w_sum / w_sum
        elif px_fallback:
            exit_px = sum(px_fallback) / len(px_fallback)
        else:
            exit_px = fallback_px
        return True, total_pnl, exit_px

    @staticmethod
    def _exit_reason_for(pos: Dict[str, Any], pnl_usd: float, exit_px: float) -> Tuple[str, bool]:
        margin_usd = float(pos.get("margin_usd") or 0.0)
        deep_loss = margin_usd > 0.0 and pnl_usd < -0.5 * margin_usd
        if bool(pos.get("trail_active")):
            if deep_loss:
                return "HARD_SL", True
            dist_sl = abs(exit_px - float(pos["sl_price"]))
            dist_tp = abs(exit_px - float(pos["tp_price"]))
            return ("TP" if (pnl_usd > 0 and dist_tp < dist_sl) else "TRAIL"), False
        if bool(pos.get("be_active")):
            dist_be = abs(exit_px - float(pos["be_lock_price"]))
            dist_tp = abs(exit_px - float(pos["tp_price"]))
            return ("TP" if (pnl_usd > 0 and dist_tp < dist_be) else "BE"), False
        if pnl_usd > 0:
            return "TP", False
        return "HARD_SL", True

    def _backfill_sync_missing_exits(self, now_ms: int) -> int:
        """Bybit publishes closedPnl a few seconds after the fill, so an exit can be journaled as SYNC_MISSING
        with pnl=0. Re-query those rows with a growing delay and store the real result (plus AC / Probation / SL-CD)."""
        fixed = 0
        pending = self.journal.get_sync_missing_closed(now_ms - SYNC_MISSING_BACKFILL_MS)
        pending_ids = {int(p["id"]) for p in pending}
        for stale_id in [k for k in self._sync_missing_retry if k not in pending_ids]:
            self._sync_missing_retry.pop(stale_id, None)

        for pos in pending:
            pos_id = int(pos["id"])
            tries, next_ms = self._sync_missing_retry.get(pos_id, (0, 0))
            if now_ms < next_ms:
                continue
            closed_at = int(pos.get("closed_at") or now_ms)
            found_closed, pnl_usd, exit_px = self._fetch_position_closed_pnl(
                pos, until_ms=closed_at + 60_000, attempts=1
            )
            closed_pnl_debug = self._last_closed_pnl_debug.pop(pos_id, None)
            if not found_closed:
                delay_ms = (
                    min(self.sync_missing_retry_base_ms * (2 ** tries), 900_000)
                    if self.sync_missing_retry_base_ms > 0
                    else 0
                )
                self._sync_missing_retry[pos_id] = (tries + 1, now_ms + delay_ms)
                continue

            sym = str(pos["symbol"])
            side = str(pos["side"])
            reason, is_hard_sl = self._exit_reason_for(pos, pnl_usd, exit_px)
            if reason == "BE" and pnl_usd < 0 and "eql" in V7.get_marks(self.journal, pos["id"]):
                ep_ = float(pos["entry_price"])
                if (((exit_px - ep_) / ep_) if side == "LONG" else ((ep_ - exit_px) / ep_)) < -0.01:
                    reason = "EQL_SL"
            if OWN.is_own_key(pos.get("key_name")):
                if self.journal.get_kv(f"own_timeexit_{int(pos['id'])}", "") == "1":
                    reason = "OWN_TIME"
                elif is_hard_sl:
                    reason = "OWN_SL"
                is_hard_sl = False
            pnl_pct = pnl_usd / max(float(pos["margin_usd"]), 1.0) * 100.0
            ac_until = closed_at + self.ac_pause_hours * 3_600_000
            res = self.journal.apply_backfilled_exit(
                pos_id=pos_id,
                symbol=sym,
                side=side,
                closed_at_ms=closed_at,
                exit_price=exit_px,
                exit_reason=reason,
                pnl_usd=round(pnl_usd, 2),
                pnl_pct=round(pnl_pct, 2),
                is_hard_sl=is_hard_sl,
                ac_pause_until_ms=ac_until,
                probation_window_days=self.probation_window_days,
                probation_threshold=self.probation_sl_count,
                probation_pause_days=self.probation_pause_days,
            )
            if is_hard_sl and self.coin_sl_cooldown_hours > 0:
                self.journal.set_coin_sl_cooldown_until_ms(sym, closed_at + self.coin_sl_cooldown_hours * 3_600_000)
            self._sync_missing_retry.pop(pos_id, None)
            if res is None:
                continue
            fixed += 1
            logger.info(
                "CLOSE_EVENT source=backfill id=%s symbol=%s side=%s reason=%s entry=%s exit=%s pnl=%.4f hard_sl=%s closed_pnl_resp=%s",
                pos_id, sym, side, reason, pos["entry_price"], exit_px, pnl_usd, is_hard_sl, closed_pnl_debug,
            )

            pause_note = ""
            if is_hard_sl:
                prob_hit, sl_cnt, prob_until = res
                ac_dt = fmt_warsaw_ts_ms(ac_until, "%H:%M %Z")
                pause_note = f"\n🧊 <b>AC {self.ac_pause_hours}ч ({side}):</b> пауза до <code>{ac_dt}</code>"
                if self.coin_sl_cooldown_hours > 0:
                    pause_note += f" | SL-CD {sym}: <code>{self.coin_sl_cooldown_hours}ч</code>"
                if prob_hit:
                    pr_dt = fmt_warsaw_ts_ms(prob_until, "%d.%m %H:%M %Z")
                    pause_note += (
                        f"\n⛔ <b>Probation ({sym}):</b> {sl_cnt}/{self.probation_sl_count} Hard SL "
                        f"→ карантин {self.probation_pause_days}д до <code>{pr_dt}</code>"
                    )
                else:
                    pause_note += f" | Probation {sym}: <code>{sl_cnt}/{self.probation_sl_count}</code> Hard SL за {self.probation_window_days}д"
            icon = "❌" if is_hard_sl else ("🛡" if reason in ("BE", "TRAIL") else "✅")
            badge = "🟢 LONG" if side == "LONG" else "🔴 SHORT"
            self.notify(
                f"{icon} <b>ДОСВЕРКА BYBIT (SYNC_MISSING → {reason}) | {sym} {badge}</b>\n"
                f"Биржа прислала запись о закрытии с задержкой, сделка была записана как SYNC_MISSING.\n"
                f"Вход: <code>{pos['entry_price']}</code> → Выход: <code>{exit_px}</code>\n"
                f"Результат: <b>{pnl_usd:+,.2f} USDT ({pnl_pct:+.2f}% к марже)</b>"
                f"{pause_note}"
            )
            logger.info("Backfilled %s %s id=%s (%s): pnl=%.2f USDT hard_sl=%s", sym, side, pos_id, reason, pnl_usd, is_hard_sl)
        return fixed

    def _reconcile_missing_position(
        self, pos: Dict[str, Any], now_ms: int, *, trigger_source: str = "sync_with_exchange"
    ) -> None:
        sym = pos["symbol"]
        pos_id = pos["id"]
        side = pos["side"]
        found_closed, pnl_usd, exit_px = self._fetch_position_closed_pnl(pos)
        closed_pnl_debug = self._last_closed_pnl_debug.pop(int(pos_id), None)

        if pos["status"] in ("PENDING", "PENDING_OPEN") and not found_closed:
            logger.info(
                "CLOSE_EVENT source=%s id=%s symbol=%s side=%s reason=CANCELLED_EXTERNAL entry=%s exit=%s pnl=%.4f found_closed=%s hard_sl=False closed_pnl_resp=%s",
                trigger_source, pos_id, sym, side, pos["entry_price"], exit_px, pnl_usd, found_closed, closed_pnl_debug,
            )
            self.journal.mark_cancelled(pos_id, "CANCELLED_EXTERNAL")
            return

        # STRICT SEPARATION: BE & TRAIL exits NEVER trigger AC pause, SL-CD, or Coin Probation!
        is_hard_sl = False
        if (not found_closed) and abs(float(pnl_usd)) < 1e-12:
            reason = "SYNC_MISSING"
            is_hard_sl = False
        else:
            reason, is_hard_sl = self._exit_reason_for(pos, pnl_usd, exit_px)
        if reason == "BE" and pnl_usd < 0 and "eql" in V7.get_marks(self.journal, pos_id):
            ep_ = float(pos["entry_price"])
            mv_ = ((exit_px - ep_) / ep_) if side == "LONG" else ((ep_ - exit_px) / ep_)
            if mv_ < -0.01:
                reason = "EQL_SL"  # stop at -2% (equal-lows shelf); like the backtest it does not pause the bot
        own_pos = OWN.is_own_key(pos.get("key_name"))
        if own_pos and reason != "SYNC_MISSING":
            # own-rules coins: their stops never pause the bot (no AC pause, SL-cooldown or probation)
            if self.journal.get_kv(f"own_timeexit_{int(pos_id)}", "") == "1":
                reason = "OWN_TIME"
            elif is_hard_sl:
                reason = "OWN_SL"
            is_hard_sl = False

        logger.info(
            "CLOSE_EVENT source=%s id=%s symbol=%s side=%s reason=%s entry=%s exit=%s pnl=%.4f found_closed=%s hard_sl=%s closed_pnl_resp=%s",
            trigger_source, pos_id, sym, side, reason, pos["entry_price"], exit_px, pnl_usd, found_closed, is_hard_sl, closed_pnl_debug,
        )

        margin = max(float(pos["margin_usd"]), 1.0)
        pnl_pct = pnl_usd / margin * 100.0
        cd_bars = self.cooldown_bars_long if side == "LONG" else self.cooldown_bars_short
        ac_until = now_ms + self.ac_pause_hours * 3_600_000
        prob_hit, sl_cnt, prob_until = self.journal.record_position_exit_atomic(
            pos_id=pos_id,
            symbol=sym,
            side=side,
            now_ms=now_ms,
            exit_price=exit_px,
            exit_reason=reason,
            pnl_usd=round(pnl_usd, 2),
            pnl_pct=round(pnl_pct, 2),
            cooldown_until_ms=now_ms + cd_bars * M15_MS,
            is_hard_sl=is_hard_sl,
            ac_pause_until_ms=ac_until,
            probation_window_days=self.probation_window_days,
            probation_threshold=self.probation_sl_count,
            probation_pause_days=self.probation_pause_days,
            write_cooldown=not own_pos,  # own-rules coin closes must not block the main bot on that coin/side
        )
        if is_hard_sl and self.coin_sl_cooldown_hours > 0:
            self.journal.set_coin_sl_cooldown_until_ms(sym, now_ms + self.coin_sl_cooldown_hours * 3_600_000)

        pause_note = ""
        if is_hard_sl:
            side_ru = "лонгов" if side == "LONG" else "шортов"
            pause_note = f"\n🧊 пауза {side_ru} до <code>{fmt_warsaw_ts_ms(ac_until, '%H:%M')}</code>"
            if prob_hit:
                pause_note += f" | ⛔ {sym.replace('USDT', '')} карантин до <code>{fmt_warsaw_ts_ms(prob_until, '%d.%m %H:%M')}</code>"
        elif reason == "SYNC_MISSING":
            pause_note = "\n⚠️ <i>позиция не найдена на бирже — результат по последним данным</i>"

        reason_ru = {"TP": "тейк", "HARD_SL": "стоп", "SL": "стоп", "BE": "безубыток", "TRAIL": "трейл",
                     "SYNC_MISSING": "не найдена на бирже", "OWN_SL": "стоп, свои правила",
                     "OWN_TIME": "по времени, свои правила", "EQL_SL": "стоп по полке −2%"}.get(str(reason), str(reason))
        if own_pos and reason in ("TP", "BE"):
            reason_ru += ", свои правила"
        icon = "❌" if (is_hard_sl or reason in ("OWN_SL", "EQL_SL")) else ("⚠️" if reason == "SYNC_MISSING" else ("🛡" if reason in ("BE", "TRAIL") else "✅"))
        badge = "🟢 LONG" if side == "LONG" else "🔴 SHORT"
        msg = (
            f"{icon} <b>ВЫХОД | {sym.replace('USDT', '')} {badge}</b> ({reason_ru})\n"
            f"Вход: <code>{pos['entry_price']}</code> → выход: <code>{exit_px}</code>\n"
            f"Итог: <b>{pnl_usd:+,.2f}$</b> ({pnl_pct:+.2f}% к марже)"
            f"{pause_note}"
        )
        v7_marks = V7.get_marks(self.journal, pos_id)
        if v7_marks and reason != "SYNC_MISSING":
            msg += f"\n🧩 Вариант 7: {V7.marks_text(v7_marks)}\n<i>Что было бы без него — в «Отсечённых сигналах» (появится после расчёта).</i>"
            if self.on_v7_close is not None:
                try:
                    self.on_v7_close(dict(pos), str(reason), float(exit_px), list(v7_marks))
                except Exception as exc:
                    logger.warning("V7 close hook failed (ignored): %s", exc)
        logger.info("Closed %s %s (%s): pnl=%.2f USDT hard_sl=%s", sym, side, reason, pnl_usd, is_hard_sl)
        self.notify(msg)

    # ------------------------------------------------------------------
    # Closed-15m-Bar Breakeven (+1.00% -> +0.30%) + Trailing Stop (normal +3.0% / 0.8%, storm +1.5% / 0.55%)
    # ------------------------------------------------------------------
    def _trail_params(self, pos: Dict[str, Any]) -> tuple:
        """(trigger, distance) as fractions: storm trail for positions opened in storm, normal trail otherwise."""
        if bool(pos.get("in_storm")):
            return self.storm_trail_trigger_pct, self.storm_trail_distance_pct
        return self.trail_trigger_pct, self.trail_distance_pct

    def _apply_closed_bar_trailing(
        self, pos: Dict[str, Any], sym: str, is_l: bool, tick: float, closed_price: float
    ) -> bool:
        """Closed-15m trailing stop: persists best_price in SQLite and moves native Bybit SL.
        Normal positions use trail_trigger/distance; positions opened in storm use storm_trail_trigger/distance."""
        trail_trig, trail_dist = self._trail_params(pos)
        if trail_trig <= 0.0 or trail_dist <= 0.0:
            return False
        ep = float(pos["entry_price"])
        if ep <= 0.0:
            return False
        cur_best = float(pos.get("best_price") or 0.0)
        if cur_best <= 0.0:
            cur_best = ep
        new_best = max(cur_best, closed_price) if is_l else min(cur_best, closed_price)
        fav_pct = (new_best / ep - 1.0) if is_l else (1.0 - new_best / ep)
        if fav_pct >= trail_trig:
            raw_sl = new_best * (1.0 - trail_dist) if is_l else new_best * (1.0 + trail_dist)
            cand_sl = round_tick(raw_sl, tick)
            cur_sl = float(pos["sl_price"])
            improves = (cand_sl > cur_sl + tick * 0.5) if is_l else (cand_sl < cur_sl - tick * 0.5)
            if improves:
                if not self.dry_run and self.client.has_credentials:
                    try:
                        self.client.set_trading_stop(sym, cand_sl)
                    except Exception as exc:
                        err_s = str(exc).lower()
                        price_breached = any(
                            k in err_s for k in ("base_price", "should be less than", "should be greater than")
                        )
                        live_qty = float(pos.get("qty") or 0.0)
                        live_exists = True
                        try:
                            ex_positions = self.client.get_positions(sym)
                            if ex_positions:
                                ex_p = ex_positions[0]
                                live_qty = float(ex_p.get("size") or 0.0)
                                mark_px = float(ex_p.get("markPrice") or 0.0)
                                if live_qty <= 0.0:
                                    live_exists = False
                                elif mark_px > 0.0:
                                    if (is_l and mark_px <= cand_sl) or ((not is_l) and mark_px >= cand_sl):
                                        price_breached = True
                            else:
                                live_exists = False
                        except Exception as pos_exc:
                            logger.warning(
                                "Failed rechecking live position for %s after trailing SL reject: %s", sym, pos_exc
                            )

                        if live_exists and price_breached and live_qty > 0.0:
                            close_side = "Sell" if is_l else "Buy"
                            try:
                                self.client.close_position_market(sym, close_side, live_qty)
                                self.journal.update_position_trailing(
                                    pos["id"], best_price=cur_best, new_sl=cur_sl, trail_active=True
                                )
                                badge = "🟢 LONG" if is_l else "🔴 SHORT"
                                logger.warning(
                                    "Trailing SL %s already breached for %s %s -> force-closed at market (qty=%s): %s",
                                    cand_sl, sym, pos["side"], live_qty, exc,
                                )
                                self.notify(
                                    f"📈 <b>ТРЕЙЛИНГ-СТОП ПРОБИТ (РЫНОЧНОЕ ЗАКРЫТИЕ) | {sym} {badge}</b>\n"
                                    f"Цена уже ушла за расчётный SL <code>{cand_sl}</code> — позиция закрыта по рынку."
                                )
                                return True
                            except Exception as close_exc:
                                logger.error(
                                    "Failed market-closing %s after trailing SL %s rejection: %s",
                                    sym, cand_sl, close_exc,
                                )
                        else:
                            logger.error("Failed moving trailing SL to %s for %s: %s", cand_sl, sym, exc)
                        return False
                self.journal.update_position_trailing(
                    pos["id"], best_price=new_best, new_sl=cand_sl, trail_active=True
                )
                badge = "🟢 LONG" if is_l else "🔴 SHORT"
                lock_pct = ((cand_sl / ep - 1.0) if is_l else (1.0 - cand_sl / ep)) * 100.0
                logger.info(
                    "Trailing SL moved for %s %s: best=%s -> new_sl=%s (%+.2f%%)",
                    sym, pos["side"], new_best, cand_sl, lock_pct,
                )
                self.notify(
                    f"📈 <b>ТРЕЙЛ | {sym.replace('USDT', '')} {badge}</b>\n"
                    f"Стоп подтянут: <code>{cand_sl}</code> ({lock_pct:+.2f}% от входа)"
                )
                return True
        if abs(new_best - cur_best) >= tick * 0.5:
            self.journal.update_position_trailing(pos["id"], best_price=new_best)
        return False

    # ------------------------------------------------------------------
    # Variant 7: EQL stop at BE, BTC-reversal pull to the lock, step locks (closed 15m bars)
    # ------------------------------------------------------------------
    def _v7_eql_stop(
        self, pos: Dict[str, Any], sym: str, is_l: bool, tick: float, closed_bar_ts: int, closed_price: float
    ) -> Optional[float]:
        """Stop price for BE when an equal-lows/highs shelf lies between price and TP; None -> normal +0.30% lock."""
        if not V7.part_on(self.v7, self.journal, "eql") or self.kline_fetcher is None:
            return None
        fl = self.v7_btc_flags
        if fl is not None and int(fl[0]) == int(closed_bar_ts) and (bool(fl[2]) if is_l else bool(fl[1])):
            return None  # BTC already turned against the trade on this bar -> plain +0.30% lock (same final stop as the backtest)
        try:
            df15 = self.kline_fetcher(sym, self.v7.eql_fetch_bars)
            side = "LONG" if is_l else "SHORT"
            lvl = V7.equal_level(
                df15, side, int(closed_bar_ts),
                tol=self.v7.eql_tol, swing=self.v7.eql_swing, max_age_bars=self.v7.eql_max_age_bars,
            )
            if not V7.eql_between(lvl, side, float(closed_price), float(pos["tp_price"])):
                return None
            ep = float(pos["entry_price"])
            px = round_tick(ep * (1.0 - self.v7.eql_stop_pct) if is_l else ep * (1.0 + self.v7.eql_stop_pct), tick)
            cur_sl = float(pos["sl_price"])
            # never loosen the current stop
            if (is_l and px <= cur_sl) or ((not is_l) and px >= cur_sl):
                return None
            logger.info("V7 EQL: %s %s shelf %s between close %s and TP %s -> stop %s", sym, side, lvl, closed_price, pos["tp_price"], px)
            V7.add_mark(self.journal, pos["id"], "eql")
            return px
        except Exception as exc:
            logger.warning("V7 EQL check failed for %s (normal BE used): %s", sym, exc)
            return None

    def _v7_tighten(
        self, pos: Dict[str, Any], sym: str, is_l: bool, tick: float, closed_bar_ts: int, closed_price: float
    ) -> Tuple[Dict[str, Any], bool]:
        """BTC closed beyond its last-hour high/low against the trade -> stop to the +0.30% lock; step locks.
        Only tightens; returns (position with updated sl_price, moved)."""
        use_btc = V7.part_on(self.v7, self.journal, "eql")
        use_steps = V7.part_on(self.v7, self.journal, "steps")
        if not (use_btc or use_steps) or int(pos.get("trail_active") or 0):
            return pos, False
        btc_against = False
        fl = self.v7_btc_flags
        if use_btc and fl is not None and int(fl[0]) == int(closed_bar_ts):
            btc_against = bool(fl[2]) if is_l else bool(fl[1])
        ep = float(pos["entry_price"])
        cur_sl = float(pos["sl_price"])
        best = float(pos.get("best_price") or 0.0) or ep
        new_sl = V7.tightened_stop(
            side="LONG" if is_l else "SHORT", entry=ep, cur_sl=cur_sl, close=float(closed_price), best=best,
            be_lock=float(pos["be_lock_price"]), btc_against=btc_against,
            steps=self.v7.steps if use_steps else (),
        )
        new_sl = round_tick(new_sl, tick)
        improves = (new_sl > cur_sl + tick * 0.5) if is_l else (new_sl < cur_sl - tick * 0.5)
        if not improves:
            return pos, False
        if not self.dry_run and self.client.has_credentials:
            res = self._stop_move_or_market_close(pos, sym, is_l, new_sl)
            if res == "closed":
                return pos, True
            if res != "moved":
                return pos, False
        nb = max(best, float(closed_price)) if is_l else min(best, float(closed_price))
        self.journal.update_position_trailing(pos["id"], best_price=nb, new_sl=new_sl)
        pos = dict(pos)
        pos["sl_price"] = new_sl
        pos["best_price"] = nb
        lock_pct = ((new_sl / ep - 1.0) if is_l else (1.0 - new_sl / ep)) * 100.0
        is_btc = btc_against and abs(new_sl - float(pos["be_lock_price"])) < tick * 0.5
        why = "BTC развернулся против сделки" if is_btc else "ступень"
        V7.add_mark(self.journal, pos["id"], "btc" if is_btc else "step")
        badge = "🟢 LONG" if is_l else "🔴 SHORT"
        logger.info("V7 stop moved for %s %s -> %s (%+.2f%%, %s)", sym, pos["side"], new_sl, lock_pct, why)
        self.notify(
            f"🪜 <b>СТОП ПОДТЯНУТ | {sym.replace('USDT', '')} {badge}</b>\n"
            f"<code>{new_sl}</code> ({lock_pct:+.2f}% от входа), причина: {why}"
        )
        return pos, True

    def _stop_move_or_market_close(self, pos: Dict[str, Any], sym: str, is_l: bool, new_sl: float) -> str:
        """Move the exchange stop. Returns "moved", "closed" (exchange rejected the move because price is already past the
        new stop -> position closed at market, like the main trailing) or "failed" (nothing changed)."""
        try:
            self.client.set_trading_stop(sym, new_sl)
            return "moved"
        except Exception as exc:
            err_s = str(exc).lower()
            breached = any(k in err_s for k in ("base_price", "should be less than", "should be greater than",
                                                "immediately trigger", "-2021"))
            live_qty = 0.0
            try:
                ex_positions = self.client.get_positions(sym)
                if ex_positions:
                    live_qty = float(ex_positions[0].get("size") or 0.0)
                    mark_px = float(ex_positions[0].get("markPrice") or 0.0)
                    if live_qty > 0.0 and mark_px > 0.0 and ((is_l and mark_px <= new_sl) or ((not is_l) and mark_px >= new_sl)):
                        breached = True
            except Exception as pos_exc:
                logger.warning("Failed rechecking live position for %s after stop-move reject: %s", sym, pos_exc)
                return "failed"
            if breached and live_qty > 0.0:
                try:
                    self.client.close_position_market(sym, "Sell" if is_l else "Buy", live_qty)
                except Exception as close_exc:
                    logger.error("Failed market-closing %s after stop move to %s rejected: %s", sym, new_sl, close_exc)
                    return "failed"
                badge = "🟢 LONG" if is_l else "🔴 SHORT"
                logger.warning("Stop move to %s rejected for %s %s (price already past it) -> closed at market: %s",
                               new_sl, sym, pos["side"], exc)
                self.notify(
                    f"🛡 <b>СТОП НЕ ПЕРЕНЕСЁН, ЗАКРЫТО ПО РЫНКУ | {sym.replace('USDT', '')} {badge}</b>\n"
                    f"Цена уже за уровнем <code>{new_sl}</code> — позиция закрыта по рынку."
                )
                return "closed"
            logger.error("Failed moving SL to %s for %s: %s", new_sl, sym, exc)
            return "failed"

    # ------------------------------------------------------------------
    # Own-rules coins: break-even on the strategy's own timeframe close, 72h time exit (no trailing, no variant 7)
    # ------------------------------------------------------------------
    def _own_manage(self, pos: Dict[str, Any], sym: str, is_l: bool, tick: float, closed_bar_ts: int, closed_price: float) -> bool:
        st = self.own.by_key(str(pos.get("key_name")))
        if st is None:
            return False
        bar_close = int(closed_bar_ts) + M15_MS
        entry_close = int(pos["entry_bar_ts"]) + M15_MS
        badge = "🟢 LONG" if is_l else "🔴 SHORT"
        # time exit: 72h after entry, at a closed bar -> market close (sync records the result)
        hold_h = float(st.max_hold_h or self.own.max_hold_hours)
        if bar_close - entry_close >= int(hold_h * 3_600_000) and OWN.time_exit_on(self.journal):
            if self.journal.get_kv(f"own_timeexit_{int(pos['id'])}", "") == "1":
                return False
            if not self.dry_run and self.client.has_credentials:
                try:
                    ex = self.client.get_positions(sym)
                    qty = float(ex[0].get("size") or 0.0) if ex else 0.0
                    if qty <= 0:
                        # already closed on the exchange (TP/SL hit just before): sync records the real reason,
                        # no false "time exit" flag or alert
                        logger.info("OWN %s %s: time exit skipped, position already closed on exchange", sym, pos["side"])
                        return False
                    self.client.close_position_market(sym, "Sell" if is_l else "Buy", qty)
                except Exception as exc:
                    logger.error("OWN time exit failed for %s: %s", sym, exc)
                    return False
            self.journal.set_kv(f"own_timeexit_{int(pos['id'])}", "1")
            logger.info("OWN %s %s: time exit at %s", sym, pos["side"], closed_price)
            self.notify(f"⏱ <b>ВЫХОД ПО ВРЕМЕНИ | {sym.replace('USDT', '')} {badge}</b> (свои правила)\nСделка открыта {hold_h:g}ч — закрыта по рынку.")
            return True
        if (bar_close % (st.tf_min * 60_000)) != 0:  # BE / trail are checked on the strategy timeframe close only
            return False
        if st.trail_trig > 0 and self._own_trail(pos, st, sym, is_l, tick, closed_price, badge):
            return True
        if pos["be_active"] or st.be_trig <= 0:
            return False
        ep = float(pos["entry_price"])
        if ((closed_price - ep) / ep if is_l else (ep - closed_price) / ep) < st.be_trig:
            return False
        lock_px = round_tick(ep * (1.0 + st.be_lock) if is_l else ep * (1.0 - st.be_lock), tick)
        cur_sl = float(pos["sl_price"])
        if (is_l and lock_px <= cur_sl) or ((not is_l) and lock_px >= cur_sl):
            return False
        if not self.dry_run and self.client.has_credentials:
            res = self._stop_move_or_market_close(pos, sym, is_l, lock_px)
            if res == "closed":
                return True
            if res != "moved":
                return False
        self.journal.mark_be_active(pos["id"], lock_px)
        self.notify(f"🛡 <b>БЕЗУБЫТОК | {sym.replace('USDT', '')} {badge}</b> (свои правила)\nСтоп перенесён: <code>{lock_px}</code> (+{st.be_lock * 100:.2f}% от входа)")
        return True

    def _own_trail(self, pos: Dict[str, Any], st: Any, sym: str, is_l: bool, tick: float, closed_price: float, badge: str) -> bool:
        """Own-rules trail (research exits): best close is tracked; once it is trail_trig in profit, the stop follows
        best close at trail_dist, only tightening."""
        ep = float(pos["entry_price"])
        prev = float(pos.get("best_price") or 0.0)
        best = closed_price if prev <= 0 else (max(prev, closed_price) if is_l else min(prev, closed_price))
        fav = (best - ep) / ep if is_l else (ep - best) / ep
        new_px = None
        if fav >= st.trail_trig:
            px = round_tick(best * (1.0 - st.trail_dist) if is_l else best * (1.0 + st.trail_dist), tick)
            cur_sl = float(pos["sl_price"])
            if (is_l and px > cur_sl) or ((not is_l) and px < cur_sl):
                new_px = px
        if new_px is None:
            if best != prev:
                self.journal.update_position_trailing(int(pos["id"]), best_price=best)
            return False
        if not self.dry_run and self.client.has_credentials:
            res = self._stop_move_or_market_close(pos, sym, is_l, new_px)
            if res == "closed":
                return True
            if res != "moved":
                return False
        self.journal.update_position_trailing(int(pos["id"]), best_price=best, new_sl=new_px, trail_active=True)
        self.notify(f"📈 <b>ТРЕЙЛ | {sym.replace('USDT', '')} {badge}</b> (свои правила)\nСтоп подтянут: <code>{new_px}</code>")
        return True

    def check_breakeven_on_closed_bar(self, sym: str, closed_bar_ts: int, closed_price: float) -> bool:
        """
        On closed 15m candle:
          - If not yet at BE and close passes be_trigger_price (+1.00%):
            1) Synchronously cancel any pending Leg-2 DCA limit order on Bybit FIRST.
            2) Move server-side SL on Bybit to be_lock_price (+0.30%) & update SQLite state.
          - Variant A Trailing Stop (+1.50% / 0.55%):
            Updates best_price on every closed 15m candle and moves native Bybit SL upward/downward
            whenever best_price passes +1.50% and new trailing SL strictly improves current SL.
        """
        with self._lock:
            moved_any = False
            for pos in self.journal.get_open_positions():
                if pos["symbol"] != sym:
                    continue
                if closed_bar_ts <= int(pos["entry_bar_ts"]):
                    continue

                is_l = pos["side"] == "LONG"
                spec = self.specs.get(sym)
                tick = spec.tick_size if spec else 0.0001
                step = spec.qty_step if spec and spec.qty_step > 0 else 1e-6
                eps_qty = max(step * 0.5, float(pos["qty"]) * 1e-6, 1e-9)

                if OWN.is_own_key(pos.get("key_name")):
                    if self._own_manage(pos, sym, is_l, tick, closed_bar_ts, closed_price):
                        moved_any = True
                    continue

                if pos["be_active"]:
                    pos, v7_moved = self._v7_tighten(pos, sym, is_l, tick, closed_bar_ts, closed_price)
                    if v7_moved:
                        moved_any = True
                    if self._apply_closed_bar_trailing(pos, sym, is_l, tick, closed_price):
                        moved_any = True
                    continue

                # Pre-sync if Leg-2 DCA already filled/partially filled before BE check
                if not self.dry_run and self.client.has_credentials:
                    try:
                        ex_pos_pre = self.client.get_positions(sym)
                    except Exception as exc:
                        logger.warning("Pre-BE position lookup failed for %s: %s", sym, exc)
                        continue
                    if not ex_pos_pre:
                        continue
                    ep_pre = ex_pos_pre[0]
                    sz_pre = float(ep_pre.get("size") or 0.0)
                    if pos.get("dca_status") == "PENDING" and sz_pre > float(pos["qty"]) + eps_qty:
                        try:
                            sym_ords = self.client.get_open_orders(sym)
                        except Exception as exc:
                            logger.warning("Pre-BE open orders lookup failed for %s: %s", sym, exc)
                            continue
                        dca_oid_pre = str(pos.get("dca_order_id") or "")
                        dca_ord_pre = next((o for o in sym_ords if str(o.get("orderId", "")) == dca_oid_pre), None)
                        if dca_ord_pre is not None:
                            pos = self._apply_partial_dca_fill(pos, ep_pre, dca_ord_pre, sym_ords)
                        else:
                            pos = self._handle_dca_fill_on_exchange(pos, ep_pre, sym_ords)
                        eps_qty = max(step * 0.5, float(pos["qty"]) * 1e-6, 1e-9)

                trig = float(pos["be_trigger_price"])
                hit = (closed_price >= trig) if is_l else (closed_price <= trig)
                if not hit:
                    if self._apply_closed_bar_trailing(pos, sym, is_l, tick, closed_price):
                        moved_any = True
                    continue

                dca_cancelled = False
                freed_margin = 0.0
                dca_oid = str(pos.get("dca_order_id") or "")
                if pos.get("dca_status") == "PENDING" and dca_oid:
                    old_reserved = float(pos.get("reserved_margin_usd") or pos["margin_usd"])
                    if not self.dry_run and self.client.has_credentials:
                        try:
                            cancel_res = self.client.cancel_order(sym, dca_oid)
                        except Exception as exc:
                            logger.error("Failed cancelling Leg-2 DCA before BE for %s (%s): %s", sym, dca_oid, exc)
                            continue
                        try:
                            ex_pos_after = self.client.get_positions(sym)
                        except Exception as exc:
                            logger.error("Failed re-checking exchange position after DCA cancel for %s: %s", sym, exc)
                            continue
                        if not ex_pos_after:
                            continue
                        ep_after = ex_pos_after[0]
                        sz_after = float(ep_after.get("size") or 0.0)
                        avg_after = float(ep_after.get("avgPrice") or pos["entry_price"])
                        if sz_after > float(pos["qty"]) + eps_qty or (
                            cancel_res is False and abs(avg_after - float(pos["entry_price"])) >= tick * 0.5
                        ):
                            delta_qty = max(0.0, sz_after - float(pos["qty"]))
                            tot_dca_filled = float(pos.get("dca_filled_qty") or 0.0) + delta_qty
                            new_ep, new_qty, new_margin, new_tp, new_be_trig, new_be_lock = self._compute_dca_targets(pos, ep_after)
                            try:
                                sym_ords_after = self.client.get_open_orders(sym)
                            except Exception:
                                sym_ords_after = []
                            self._replace_limit_tp_for_qty(sym, pos["side"], new_qty, new_tp, sym_ords_after)
                            orig_dca_qty = float(pos.get("dca_qty") or 0.0)
                            is_full_dca = (
                                (cancel_res is False and sz_after > float(pos["qty"]) + eps_qty and (orig_dca_qty <= 0 or tot_dca_filled >= orig_dca_qty * 0.99))
                                or (orig_dca_qty > 0 and tot_dca_filled >= orig_dca_qty * 0.99)
                            )
                            if is_full_dca:
                                self.journal.update_dca_filled(
                                    pos["id"],
                                    new_entry_price=new_ep,
                                    new_qty=new_qty,
                                    new_margin_usd=new_margin,
                                    new_tp_price=new_tp,
                                    new_be_trigger_price=new_be_trig,
                                    new_be_lock_price=new_be_lock,
                                    dca_status="FILLED",
                                    dca_filled_qty=tot_dca_filled,
                                )
                                pos = dict(pos)
                                pos.update(
                                    entry_price=new_ep, qty=new_qty, margin_usd=new_margin, reserved_margin_usd=new_margin,
                                    tp_price=new_tp, be_trigger_price=new_be_trig, be_lock_price=new_be_lock,
                                    dca_order_id="", dca_status="FILLED", dca_filled_qty=tot_dca_filled,
                                )
                                dca_cancelled = False
                            else:
                                self.journal.update_dca_partial(
                                    pos["id"],
                                    new_entry_price=new_ep,
                                    new_qty=new_qty,
                                    new_margin_usd=new_margin,
                                    new_reserved_margin_usd=new_margin,
                                    new_tp_price=new_tp,
                                    new_be_trigger_price=new_be_trig,
                                    new_be_lock_price=new_be_lock,
                                    dca_filled_qty=tot_dca_filled,
                                )
                                pos = dict(pos)
                                pos.update(
                                    entry_price=new_ep, qty=new_qty, margin_usd=new_margin, reserved_margin_usd=new_margin,
                                    tp_price=new_tp, be_trigger_price=new_be_trig, be_lock_price=new_be_lock,
                                    dca_filled_qty=tot_dca_filled,
                                )
                                dca_cancelled = True
                                freed_margin = max(0.0, old_reserved - new_margin)

                            trig = new_be_trig
                            still_hit = (closed_price >= trig) if is_l else (closed_price <= trig)
                            if not still_hit:
                                if dca_cancelled:
                                    self.journal.mark_dca_cancelled(pos["id"], "PARTIAL_FILLED", new_margin)
                                logger.info(
                                    "BE skipped after concurrent DCA fill for %s: closed=%s vs new_trig=%s",
                                    sym, closed_price, trig,
                                )
                                continue
                        else:
                            dca_cancelled = True
                            freed_margin = max(0.0, old_reserved - float(pos["margin_usd"]))
                    else:
                        dca_cancelled = True
                        freed_margin = max(0.0, old_reserved - float(pos["margin_usd"]))

                lock_px = float(pos["be_lock_price"])
                eql_px = self._v7_eql_stop(pos, sym, is_l, tick, closed_bar_ts, closed_price)
                if eql_px is not None:
                    lock_px = eql_px
                if not self.dry_run and self.client.has_credentials:
                    try:
                        self.client.set_trading_stop(sym, lock_px)
                    except Exception as exc:
                        logger.error("Failed moving SL to BE +0.30%% for %s: %s", sym, exc)
                        if dca_cancelled and pos.get("dca_status") == "PENDING":
                            rem_status = "PARTIAL_FILLED" if float(pos.get("dca_filled_qty") or 0.0) > eps_qty else "CANCELLED_EXT"
                            self.journal.mark_dca_cancelled(pos["id"], rem_status, float(pos["margin_usd"]))
                        continue

                self.journal.mark_be_active(
                    pos["id"],
                    lock_px,
                    cancel_dca=dca_cancelled,
                    new_reserved_margin_usd=float(pos["margin_usd"]) if dca_cancelled else None,
                )
                moved_any = True
                badge = "🟢 LONG" if is_l else "🔴 SHORT"
                dca_note = (
                    f"\n🧹 <b>Лимитка 2-й ноги DCA снята</b> (освобождено <code>${freed_margin:,.1f}</code> маржи)"
                    if dca_cancelled
                    else ""
                )
                if eql_px is not None:
                    msg = (
                        f"🧲 <b>+1% | {sym.replace('USDT', '')} {badge}</b>\n"
                        f"Впереди полка равных {'минимумов' if not is_l else 'максимумов'}: стоп <code>{lock_px}</code> "
                        f"(−{self.v7.eql_stop_pct * 100:.1f}% от входа). При развороте BTC стоп сразу на +{self.be_lock_pct * 100:.2f}%."
                    )
                else:
                    msg = (
                        f"🛡 <b>БЕЗУБЫТОК | {sym.replace('USDT', '')} {badge}</b>\n"
                        f"Стоп перенесён: <code>{lock_px}</code> (+{self.be_lock_pct * 100:.2f}% от входа)"
                    )
                logger.info("Moved %s %s SL to BE +0.30%% (%s), dca_cancelled=%s", sym, pos["side"], lock_px, dca_cancelled)
                self.notify(msg)

                # If the same closed 15m bar also jumped past +1.50%, immediately engage Variant A trailing stop!
                pos_after_be = dict(pos)
                pos_after_be["be_active"] = 1
                pos_after_be["sl_price"] = lock_px
                pos_after_be, _ = self._v7_tighten(pos_after_be, sym, is_l, tick, closed_bar_ts, closed_price)
                self._apply_closed_bar_trailing(pos_after_be, sym, is_l, tick, closed_price)
            return moved_any

    # ------------------------------------------------------------------
    # Manual Leg-2 DCA Market Trigger (preserves original Leg-1 SL)
    # ------------------------------------------------------------------
    def trigger_manual_dca(self, pos_id: int) -> Tuple[bool, str]:
        with self._lock:
            pos = self.journal.get_position_by_id(pos_id)
            if not pos or pos["status"] != "OPEN":
                return False, "❌ Позиция не найдена или уже закрыта."
            sym = pos["symbol"]
            side = pos["side"]
            if pos.get("dca_status") == "FILLED":
                return False, f"ℹ️ Позиция {sym} уже имеет залитое 2-е колено."
            if pos.get("be_active"):
                return False, f"⚠️ Позиция {sym} уже в BE (+0.30%), добор отклонён."

            spec = self.specs.get(sym)
            qty_step = spec.qty_step if spec and spec.qty_step > 0 else 0.001
            tick = spec.tick_size if spec and spec.tick_size > 0 else 1e-6
            prev_qty = float(pos["qty"])
            prev_ep = float(pos["entry_price"])
            eps_qty = max(qty_step * 0.5, prev_qty * 1e-6, 1e-9)

            opened_slot_mode = "SPLIT"
            raw_filters = pos.get("filters_json")
            if raw_filters:
                try:
                    fmeta = json.loads(raw_filters) if isinstance(raw_filters, str) else dict(raw_filters)
                    if isinstance(fmeta, dict) and fmeta.get("slot_entry_mode"):
                        opened_slot_mode = str(fmeta["slot_entry_mode"]).upper()
                except Exception:
                    pass

            if opened_slot_mode == "100":
                return False, f"⚠️ Позиция {sym} открыта в режиме 100% слота (без DCA) — ручной добор заблокирован."

            eff_lev = int(pos.get("leverage") or self._effective_leverage(sym))
            in_storm = bool(pos.get("in_storm")) or (
                bool(self.last_btc_regime.in_storm) if self.last_btc_regime is not None else False
            )
            eff_cap = self.storm_max_margin_usd if in_storm else self.max_margin_usd
            min_qty = spec.min_order_qty if spec else 0.0
            min_notional = max(spec.min_notional, 5.0) if spec else 5.0

            planned_dca_qty = float(pos.get("dca_qty") or 0.0)
            filled_dca_qty = float(pos.get("dca_filled_qty") or 0.0)
            cur_px = float(self.last_exchange_positions.get(sym, {}).get("markPrice") or 0.0)
            est_px = cur_px if cur_px > 0 else prev_ep

            def _compute_capped_add_qty(
                base_qty: float, base_ep: float, px_ref: float, dca_filled_now: float
            ) -> Tuple[float, float, float]:
                cur_m = (base_qty * base_ep) / eff_lev
                rem_cap_m = max(0.0, eff_cap - cur_m)
                raw_add = max(0.0, planned_dca_qty - dca_filled_now)
                if raw_add <= 0:
                    leg1_frac = self.storm_leg1_pct if in_storm else self.dca_leg1_pct
                    leg1_m = float(pos.get("margin_usd") or cur_m)
                    m2_target = leg1_m * ((1.0 - leg1_frac) / max(leg1_frac, 0.05))
                    m2_eff = min(m2_target, rem_cap_m)
                    q_cand = round_step_down((m2_eff * eff_lev) / max(px_ref, 1e-9), qty_step)
                else:
                    max_q_by_cap = (rem_cap_m * eff_lev) / max(px_ref, 1e-9)
                    q_cand = round_step_down(min(raw_add, max_q_by_cap), qty_step)
                return q_cand, cur_m, rem_cap_m

            # Pre-validate slot margin cap & 85% Bybit account reserve BEFORE cancelling any resting DCA limit
            pre_add_qty, pre_cur_m, pre_rem_cap = _compute_capped_add_qty(prev_qty, prev_ep, est_px, filled_dca_qty)
            if pre_rem_cap < 5.0 or (pre_add_qty * est_px) < min_notional or (min_qty > 0 and pre_add_qty < min_qty):
                if pre_rem_cap < 5.0:
                    return (
                        False,
                        f"⚠️ Позиция {sym} уже у потолка маржи слота (${pre_cur_m:,.1f} / ${eff_cap:,.0f}"
                        + (" ⚡Шторм" if in_storm else "")
                        + ").",
                    )
            self.refresh_balance()
            snap_pre = self.get_margin_reserve_snapshot()
            free_base = snap_pre["free_base"]
            other_reserved = sum(
                float(p.get("reserved_margin_usd") or p["margin_usd"])
                for p in self.journal.get_active_positions()
                if int(p["id"]) != int(pos_id)
            )
            pre_proj_res = (other_reserved + pre_cur_m + (pre_add_qty * est_px) / eff_lev) * self.margin_fee_reserve_mult
            if pre_add_qty > 0 and pre_proj_res > free_base * self.max_total_margin_pct:
                proj_pct = (pre_proj_res / max(free_base, 1.0)) * 100.0
                return (
                    False,
                    f"⚠️ Ручной добор {sym} отклонён: резерв маржи достиг бы {proj_pct:.1f}% &gt; {self.max_total_margin_pct*100:.0f}%.",
                )

            # Cancel pending resting DCA limit order (if any) and verify live exchange position first
            dca_oid = str(pos.get("dca_order_id") or "")
            cancel_res: Optional[bool] = None
            dca_was_cancelled = False
            if (not self.dry_run) and self.client.has_credentials:
                if pos.get("dca_status") == "PENDING" and dca_oid:
                    try:
                        cancel_res = self.client.cancel_order(sym, dca_oid)
                        dca_was_cancelled = True
                    except Exception as exc:
                        logger.error("Failed cancelling pending DCA order %s before manual DCA for %s: %s", dca_oid, sym, exc)
                        return False, f"❌ Не удалось отменить лимитку 2-го колена {sym}: {exc}"
                try:
                    ex_p_pre = self.client.get_positions(sym)
                except Exception as exc:
                    ex_p_pre = None
                    logger.warning("Pre-manual-DCA position check warning for %s: %s", sym, exc)
                if ex_p_pre is not None:
                    if not ex_p_pre or float(ex_p_pre[0].get("size") or 0.0) <= 0:
                        return False, f"❌ Позиция {sym} уже закрыта на бирже."
                    ep_pre = ex_p_pre[0]
                    sz_pre = float(ep_pre.get("size") or 0.0)
                    mp_pre = float(ep_pre.get("markPrice") or 0.0)
                    if mp_pre > 0:
                        cur_px = mp_pre
                    if sz_pre > prev_qty + eps_qty:
                        delta_pre = max(0.0, sz_pre - prev_qty)
                        filled_dca_qty += delta_pre
                        already_full = (
                            (planned_dca_qty > 0 and filled_dca_qty >= planned_dca_qty * 0.99)
                            or (cancel_res is False and planned_dca_qty <= 0)
                        )
                        if already_full:
                            try:
                                pre_ords = self.client.get_open_orders(sym)
                            except Exception:
                                pre_ords = []
                            self._handle_dca_fill_on_exchange(pos, ep_pre, pre_ords, dca_filled_qty=filled_dca_qty)
                            return False, f"ℹ️ 2-е колено {sym} уже исполнилось лимиткой и синхронизировано."
                        prev_qty = sz_pre
                        prev_ep = float(ep_pre.get("avgPrice") or prev_ep)

            if cur_px <= 0:
                cur_px = prev_ep

            # Determine final capped quantity for Leg-2 market add
            add_qty, cur_m_now, rem_cap_now = _compute_capped_add_qty(prev_qty, prev_ep, cur_px, filled_dca_qty)
            if add_qty <= 0 or (min_qty > 0 and add_qty < min_qty) or (add_qty * cur_px) < min_notional:
                if dca_was_cancelled:
                    rem_st = "PARTIAL_FILLED" if filled_dca_qty > eps_qty else "CANCELLED_EXT"
                    self.journal.mark_dca_cancelled(pos_id, rem_st, round(cur_m_now, 2))
                if rem_cap_now < 5.0:
                    return False, f"⚠️ Позиция {sym} уже у потолка маржи слота (${cur_m_now:,.1f} / ${eff_cap:,.0f})."
                return False, f"⚠️ Расчётный объём 2-го колена для {sym} ({add_qty}) меньше минимального лота/номинала."

            post_proj_res = (other_reserved + cur_m_now + (add_qty * cur_px) / eff_lev) * self.margin_fee_reserve_mult
            if post_proj_res > free_base * self.max_total_margin_pct:
                if dca_was_cancelled:
                    rem_st = "PARTIAL_FILLED" if filled_dca_qty > eps_qty else "CANCELLED_EXT"
                    self.journal.mark_dca_cancelled(pos_id, rem_st, round(cur_m_now, 2))
                proj_pct = (post_proj_res / max(free_base, 1.0)) * 100.0
                return (
                    False,
                    f"⚠️ Ручной добор {sym} отклонён: резерв маржи достиг бы {proj_pct:.1f}% &gt; {self.max_total_margin_pct*100:.0f}%.",
                )

            orig_sl = float(pos.get("sl_price") or 0.0)
            if self.dry_run or not self.client.has_credentials:
                new_qty_est = prev_qty + add_qty
                new_ep_est = round_tick(((prev_qty * prev_ep) + (add_qty * cur_px)) / max(new_qty_est, 1e-9), tick)
                ep_ex = {"avgPrice": new_ep_est, "size": new_qty_est, "stopLoss": orig_sl}
                ex_ords: List[Dict[str, Any]] = []
            else:
                priv = self.client._require_private()
                bybit_side = "Buy" if side == "LONG" else "Sell"
                try:
                    resp = priv.place_order(
                        category="linear",
                        symbol=sym,
                        side=bybit_side,
                        orderType="Market",
                        qty=fmt_num(add_qty),
                        timeInForce="IOC",
                        reduceOnly=False,
                        positionIdx=0,
                    )
                except Exception as exc:
                    logger.error("Manual DCA Market order failed for %s: %s", sym, exc)
                    return False, f"❌ Ошибка ордера 2-го колена {sym}: {exc}"
                if resp.get("retCode") != 0:
                    return False, f"❌ Ошибка Bybit при доборе {sym}: {resp.get('retMsg', resp)}"

                ep_ex = {}
                ex_ords = []
                confirmed_dca = False
                for _ in range(6):
                    time.sleep(0.5)
                    try:
                        ex_p = self.client.get_positions(sym)
                        if ex_p:
                            cand_ep = ex_p[0]
                            ep_ex = cand_ep
                            if float(cand_ep.get("size") or 0.0) > prev_qty + eps_qty:
                                confirmed_dca = True
                                break
                    except Exception as exc:
                        logger.warning("Post-manual-DCA position lookup retry for %s: %s", sym, exc)
                try:
                    ex_ords = self.client.get_open_orders(sym)
                except Exception as exc:
                    logger.warning("Post-manual-DCA open orders lookup warning for %s: %s", sym, exc)

                if not confirmed_dca:
                    est_qty = prev_qty + add_qty
                    est_ep = round_tick(((prev_qty * prev_ep) + (add_qty * cur_px)) / max(est_qty, 1e-9), tick)
                    logger.warning(
                        "Post-manual-DCA size update lagged for %s; using weighted estimate qty=%s avg=%s",
                        sym, est_qty, est_ep,
                    )
                    ep_ex = {
                        "avgPrice": est_ep,
                        "size": est_qty,
                        "stopLoss": ep_ex.get("stopLoss", orig_sl) if ep_ex else orig_sl,
                    }

            new_ep, new_qty, new_margin, new_tp, new_be_trig, new_be_lock = self._compute_dca_targets(pos, ep_ex)
            self._replace_limit_tp_for_qty(sym, side, new_qty, new_tp, ex_ords)

            # Preserve original server-side SL from Leg 1
            if orig_sl > 0 and (not self.dry_run) and self.client.has_credentials:
                ex_sl = float(ep_ex.get("stopLoss") or 0.0)
                if ex_sl <= 0 or abs(ex_sl - orig_sl) >= tick * 0.5:
                    try:
                        self.client.set_trading_stop(sym, orig_sl)
                    except Exception as exc:
                        logger.warning("Failed preserving original Leg-1 SL %s after manual DCA for %s: %s", orig_sl, sym, exc)

            tot_dca_filled = filled_dca_qty + add_qty
            self.journal.update_dca_filled(
                pos_id,
                new_entry_price=new_ep,
                new_qty=new_qty,
                new_margin_usd=new_margin,
                new_tp_price=new_tp,
                new_be_trigger_price=new_be_trig,
                new_be_lock_price=new_be_lock,
                dca_status="FILLED",
                dca_filled_qty=tot_dca_filled,
            )

            badge = "🟢 LONG" if side == "LONG" else "🔴 SHORT"
            tp_pct = float(pos.get("tp_pct") or 1.5)
            msg = (
                f"🪜 <b>РУЧНОЙ ДОБОР 2-ГО КОЛЕНА | {sym} {badge}</b>\n"
                f"Докуплено: <code>+{add_qty}</code> | Полный объём: <code>{new_qty}</code>\n"
                f"Новая средняя: <code>{new_ep}</code> | TP (Maker): <code>{new_tp}</code> (+{tp_pct:.1f}%)\n"
                f"SL сохранён (1-я нога): <code>{orig_sl}</code> | Новый BE: <code>{new_be_trig} → {new_be_lock}</code>"
            )
            logger.info(
                "Manual Leg-2 DCA executed for %s %s id=%s: add=%s avg=%s qty=%s tp=%s sl_kept=%s",
                sym, side, pos_id, add_qty, new_ep, new_qty, new_tp, orig_sl,
            )
            self.notify(msg)
            return True, f"✅ Добор 2-го колена {sym}: avg={new_ep}, TP={new_tp}, SL={orig_sl}"

    # ------------------------------------------------------------------
    # Panic Close All
    # ------------------------------------------------------------------
    def panic_close_all(self) -> str:
        self.journal.set_paused(True)
        with self._lock:
            closed_count = 0
            errors: List[str] = []
            active_rows = self.journal.get_active_positions()
            ex_pos_before_map: Dict[str, Dict[str, Any]] = {}
            failed_syms: set[str] = set()

            if not self.dry_run and self.client.has_credentials:
                try:
                    for p in self.client.get_positions():
                        ex_pos_before_map[p["symbol"]] = p
                except Exception as exc:
                    errors.append(f"get_positions: {exc}")

                syms_to_cancel = set(self.coin_cfg_map) | {p["symbol"] for p in active_rows} | set(ex_pos_before_map)
                for sym in syms_to_cancel:
                    try:
                        self.client.cancel_all_orders(sym)
                    except Exception:
                        pass

                for sym, p in ex_pos_before_map.items():
                    sz = float(p.get("size") or 0.0)
                    if sz <= 0:
                        continue
                    close_side = "Sell" if p.get("side") == "Buy" else "Buy"
                    try:
                        self.client.close_position_market(sym, close_side, sz)
                        closed_count += 1
                    except Exception as exc:
                        failed_syms.add(sym)
                        errors.append(f"{sym}: {exc}")

            if not self.dry_run and self.client.has_credentials and closed_count > 0:
                time.sleep(0.5)

            for pos in self.journal.get_active_positions():
                sym = pos["symbol"]
                if sym in failed_syms:
                    continue
                if pos["status"] == "PENDING":
                    self.journal.mark_cancelled(pos["id"], "PANIC_CLOSE")
                    continue
                if pos["status"] == "PENDING_OPEN" and (not self.dry_run) and self.client.has_credentials and sym not in ex_pos_before_map:
                    self.journal.mark_cancelled(pos["id"], "PANIC_CLOSE")
                    continue

                found_closed, pnl_usd, exit_px = self._fetch_position_closed_pnl(pos)
                if (not found_closed) and sym in ex_pos_before_map:
                    ex_p = ex_pos_before_map[sym]
                    pnl_usd = float(ex_p.get("unrealisedPnl") or 0.0)
                    mp = float(ex_p.get("markPrice") or 0.0)
                    if mp > 0:
                        exit_px = mp
                margin = max(float(pos["margin_usd"]), 1.0)
                pnl_pct = pnl_usd / margin * 100.0
                self.journal.mark_closed(pos["id"], exit_px, "PANIC_CLOSE", round(pnl_usd, 2), round(pnl_pct, 2))

            if self.dry_run or not self.client.has_credentials:
                time.sleep(0.0)
            eq, _ = self.refresh_balance()
            summary = (
                f"🛑 <b>PANIC CLOSE ВЫПОЛНЕН | {self.strategy_name}</b>\n"
                f"Закрыто позиций: <b>{closed_count}</b> | Все DCA/TP ордера отменены\n"
                f"Режим: <b>⏸ ПАУЗА</b> | Баланс: <code>${eq:,.2f}</code>"
            )
            if errors:
                summary += "\n⚠️ Ошибки: " + "; ".join(errors)
            logger.warning("PANIC CLOSE executed: closed=%d errors=%s", closed_count, errors)
            return summary
