"""
Regression & Parity Suite for B0_N7 + Q4_QUIET_SWING_TRAP (18L+18S, Idle <= 2).

Verifies:
  1. Symmetric 8h-normalized N7 filter in long_engine.py (8h & 4h coins at 1.49 / 1.50 bps boundaries).
  2. Closed-candle BTC 1H trend (btc_1h_up) Zero-Lookahead & safe fallback when missing/insufficient/erroring.
  3. Exact 1-to-1 Q4_QUIET_SWING_TRAP (LONG & SHORT) formula parity against research_long_v3/step30
     on synthetic candles (including High == Low division guard) AND real historical data from data_top50_12m.
  4. Tier-1 > Tier-2 priority ordering & dynamic len(active) <= 2 gate in VikaExecutor
     (2 active + 2 Q4 signals in one bar -> 1st opens slot #3, 2nd blocked; Tier-1 freely uses slots #4/#5).
  5. Kill-switch q4_idle_fill.enabled = false (no new Q4 entries, full B0_N7 behavior, while already-open Q4
     positions continue normal DCA/BE/TP/SL lifecycle) + Telegram UI Q4 (Swing Trap) formatting.
"""
from __future__ import annotations

import copy
import json
from tests._mech import mech as _mech
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_trader_v2.executor import VikaExecutor
from ai_trader_v2.journal import VikaJournal
from ai_trader_v2.l2_market_data import BtcL2Regime, evaluate_btc_1h_up, evaluate_btc_l2_regime
from ai_trader_v2.macro_calendar import MacroCalendarGuard
from ai_trader_v2.run_ai_trader import VikaRunner, build_ordered_entry_candidates
from ai_trader_v2.telegram_ui import VikaTelegramUI
from ai_trader_v2.vika_engine import (
    CoinEvaluation, DAY_MS, H1_MS, H4_MS, M15_MS, atr_arr, ema_arr, evaluate_coin,
)
from ai_trader_v2_long.long_engine import BtcRegimeState, LongCoinEvaluation, evaluate_long_coin
from bot.bybit_client import InstrumentSpec
from tests.test_audit_fixes import _AuditMockClient, _attach_specs


COLS = ["timestamp", "open", "high", "low", "close", "volume", "turnover"]


def _load_cfg() -> Dict[str, Any]:
    cfg = _mech(json.loads((ROOT / "ai_trader_v2" / "config_ai_trader.json").read_text(encoding="utf-8")))
    cfg["mode"] = "demo"
    cfg["dry_run"] = False
    cfg["entry_confirm_grace_ms"] = 0
    cfg["dca"] = dict(cfg["dca"], default_slot_entry_mode="SPLIT")
    return cfg


def _make_btc_4h_df(now_ms: int, n: int = 260, uptrend: bool = True) -> pd.DataFrame:
    t0 = ((now_ms // DAY_MS) - 45) * DAY_MS
    rows = []
    for k in range(n):
        ts = t0 + k * H4_MS
        if ts + H4_MS > now_ms:
            break
        px = (90000.0 + k * 40.0) if uptrend else (110000.0 - k * 40.0)
        rows.append([ts, px, px * 1.004, px * 0.996, px, 1000.0, px * 1000.0])
    return pd.DataFrame(rows, columns=COLS)


def _make_btc_1h_df(now_ms: int, n: int = 100, uptrend: bool = True, include_forming: bool = False) -> pd.DataFrame:
    last_closed_open = ((now_ms // H1_MS) - 1) * H1_MS
    start_ts = last_closed_open - (n - 1) * H1_MS
    rows = []
    for k in range(n):
        ts = start_ts + k * H1_MS
        px = (90000.0 + k * 25.0) if uptrend else (95000.0 - k * 25.0)
        rows.append([ts, px, px * 1.002, px * 0.998, px, 1000.0, px * 1000.0])
    if include_forming:
        form_ts = last_closed_open + H1_MS
        crash_px = 40000.0 if uptrend else 160000.0
        rows.append([form_ts, rows[-1][4], crash_px, crash_px, crash_px, 5000.0, crash_px * 5000.0])
    return pd.DataFrame(rows, columns=COLS)


def _make_quiet_uptrend_with_t1_or_q4(now_ms: int, *, trigger_q4: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build causal 15m/1H/4H DataFrames ending at UTC 14:00 with calm uptrend + Q4 LONG or T14 LONG bar."""
    aligned_now = (now_ms // M15_MS) * M15_MS + 1000
    last_closed_15 = ((aligned_now // M15_MS) - 1) * M15_MS
    # Shift so last closed bar is at 14:00 UTC (outside 08..11 UTC chop)
    day_base = (last_closed_15 // DAY_MS) * DAY_MS
    last_closed_15 = day_base + 14 * H1_MS
    aligned_now = last_closed_15 + M15_MS + 1000

    n15, n1h, n4h = 220, 90, 90
    last_1h = (last_closed_15 // H1_MS) * H1_MS - H1_MS
    last_4h = (last_closed_15 // H4_MS) * H4_MS - H4_MS
    rows1 = [[last_1h - (n1h - 1 - k) * H1_MS, 100.0 + k * 0.2, 100.3 + k * 0.2, 99.8 + k * 0.2, 100.1 + k * 0.2, 1000.0, 1e5] for k in range(n1h)]
    rows4 = [[last_4h - (n4h - 1 - k) * H4_MS, 100.0 + k * 0.15, 100.3 + k * 0.15, 99.8 + k * 0.15, 100.1 + k * 0.15, 1000.0, 1e5] for k in range(n4h)]

    rows15 = []
    p = 100.0
    for k in range(n15 - 1):
        ts = last_closed_15 - (n15 - 1 - k) * M15_MS
        if trigger_q4:
            if k % 3 == 0:
                op_k, cl_k = p + 0.04, p - 0.05
            else:
                op_k, cl_k = p, p + 0.06
            p = cl_k
            hi_k = max(op_k, cl_k) + 0.06
            lo_k = min(op_k, cl_k) - 0.06
        else:
            # Oscillate gently with RSI < 65 and ATR ~ 0.25% inside [0.10%, 1.80%]
            if k % 2 == 0:
                op_k, cl_k = p, p + 0.16
            else:
                op_k, cl_k = p, p - 0.14
            p = cl_k
            hi_k = max(op_k, cl_k) + 0.08
            lo_k = min(op_k, cl_k) - 0.08
        rows15.append([ts, op_k, hi_k, lo_k, cl_k, 1000.0, 1e5])

    lo12 = min(r[3] for r in rows15[-12:])
    prev_cl = rows15[-1][4]
    if trigger_q4:
        # Low pierces below lo12, closes green ABOVE lo12 with lower wick >= 0.35 (keep ATR15% in [0.10, 0.36])
        op_last = lo12 + 0.05
        cl_last = lo12 + 0.10
        hi_last = lo12 + 0.12
        lo_last = lo12 - 0.16
        rows15.append([last_closed_15, op_last, hi_last, lo_last, cl_last, 1500.0, 1.5e5])
    else:
        # Donchian breakout (T14) with elevated volume and close above past 20 highs
        hi20 = max(r[2] for r in rows15[-20:])
        rows15.append([last_closed_15, prev_cl, hi20 + 0.20, prev_cl - 0.04, hi20 + 0.16, 2000.0, 2e5])

    return pd.DataFrame(rows15, columns=COLS), pd.DataFrame(rows1, columns=COLS), pd.DataFrame(rows4, columns=COLS)


def _make_quiet_downtrend_with_q4_short(now_ms: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Build causal 15m/1H/4H DataFrames with steady downtrend (ADX15 < 40, ATR15% in [0.20, 0.48]) + Q4 SHORT bar."""
    aligned_now = (now_ms // M15_MS) * M15_MS + 1000
    last_closed_15 = ((aligned_now // M15_MS) - 1) * M15_MS
    n15, n1h, n4h = 220, 90, 90
    last_1h = (last_closed_15 // H1_MS) * H1_MS - H1_MS
    last_4h = (last_closed_15 // H4_MS) * H4_MS - H4_MS
    rows1 = [[last_1h - (n1h - 1 - k) * H1_MS, 200.0 - k * 0.4, 200.4 - k * 0.4, 199.6 - k * 0.4, 199.8 - k * 0.4, 1000.0, 1e5] for k in range(n1h)]
    rows4 = [[last_4h - (n4h - 1 - k) * H4_MS, 220.0 - k * 0.6, 220.4 - k * 0.6, 219.6 - k * 0.6, 219.8 - k * 0.6, 1000.0, 1e5] for k in range(n4h)]

    rows15 = []
    p = 150.0
    for k in range(n15 - 1):
        ts = last_closed_15 - (n15 - 1 - k) * M15_MS
        if k % 2 == 0:
            op_k, cl_k = p - 0.05, p + 0.14
        else:
            op_k, cl_k = p + 0.05, p - 0.17
        p = cl_k
        hi_k = max(op_k, cl_k) + 0.16
        lo_k = min(op_k, cl_k) - 0.16
        rows15.append([ts, op_k, hi_k, lo_k, cl_k, 1000.0, 1e5])

    hi12 = max(r[2] for r in rows15[-12:])
    op_last = hi12 - 0.06
    cl_last = hi12 - 0.14
    hi_last = hi12 + 0.22
    lo_last = hi12 - 0.16
    rows15.append([last_closed_15, op_last, hi_last, lo_last, cl_last, 1400.0, 1.4e5])
    return pd.DataFrame(rows15, columns=COLS), pd.DataFrame(rows1, columns=COLS), pd.DataFrame(rows4, columns=COLS), last_closed_15 + M15_MS


class TestB0N7AndQ4(unittest.TestCase):
    def test_01_8h_n7_filter_in_long_engine_8h_and_4h_coins(self) -> None:
        cfg = _load_cfg()
        now_ms = int(pd.Timestamp("2026-09-10 14:00:00", tz="UTC").timestamp() * 1000)
        df15, df1h, df4h = _make_quiet_uptrend_with_t1_or_q4(now_ms, trigger_q4=False)
        eval_now = int(df15["timestamp"].iloc[-1]) + M15_MS + 1000
        btc_reg = BtcRegimeState(
            bar_ts_4h=int(df4h["timestamp"].iloc[-1]), close_4h=100000.0,
            ema20_4h=98000.0, ema50_4h=95000.0, is_4h_up=True, dist_ema50_pct=5.26,
        )
        fcfg = {
            "btc_4h_up_switch": True,
            "btc_1d_ema20_lock": True,
            "retail_ls_enabled": False,
            "skip_utc_hours": [8, 9, 10, 11],
            "max_coin_dist4h_ema50_pct": 10.0,
            "min_atr15_pct": 0.10,
            "max_atr15_pct": 1.80,
            "n7_enabled_long": True,
            "n7_max_pay_funding_bps": 1.5,
        }

        # 8h coin: +1.49 bps passes, +1.50 bps blocked
        ev_8h_ok = evaluate_long_coin(
            "ETHUSDT", "T14_DONCHIAN_BO", df15, df1h, df4h, btc_reg, 0.000149, eval_now, fcfg,
            btc_1d_up=True, funding_interval_hours=8.0,
        )
        ev_8h_blk = evaluate_long_coin(
            "ETHUSDT", "T14_DONCHIAN_BO", df15, df1h, df4h, btc_reg, 0.000150, eval_now, fcfg,
            btc_1d_up=True, funding_interval_hours=8.0,
        )
        self.assertEqual(ev_8h_ok.final_signal, "LONG")
        self.assertFalse(ev_8h_ok.n7_blocked_long)
        self.assertIsNone(ev_8h_blk.final_signal)
        self.assertTrue(ev_8h_blk.n7_blocked_long)
        self.assertAlmostEqual(ev_8h_blk.funding_bps_8h, 1.50, places=2)

        # 4h coin (PENGUUSDT via DEFAULT_FUNDING_INTERVAL_HOURS without explicit override, plus explicit ENAUSDT)
        ev_4h_ok = evaluate_long_coin(
            "PENGUUSDT", "T14_DONCHIAN_BO", df15, df1h, df4h, btc_reg, 0.0000745, eval_now, fcfg,
            btc_1d_up=True, funding_interval_hours=None,
        )
        ev_4h_blk = evaluate_long_coin(
            "PENGUUSDT", "T14_DONCHIAN_BO", df15, df1h, df4h, btc_reg, 0.0000750, eval_now, fcfg,
            btc_1d_up=True, funding_interval_hours=None,
        )
        self.assertEqual(ev_4h_ok.final_signal, "LONG")
        self.assertAlmostEqual(ev_4h_ok.funding_bps_8h, 1.49, places=2)
        self.assertFalse(ev_4h_ok.n7_blocked_long)
        self.assertIsNone(ev_4h_blk.final_signal)
        self.assertTrue(ev_4h_blk.n7_blocked_long)
        self.assertAlmostEqual(ev_4h_blk.funding_bps_8h, 1.50, places=2)

    def test_02_btc_1h_up_closed_bars_fallback_and_fetch_error_resilience(self) -> None:
        now_ms = int(pd.Timestamp("2026-09-10 14:10:00", tz="UTC").timestamp() * 1000)
        df4 = _make_btc_4h_df(now_ms, uptrend=True)
        # Forming 1H bar crashes to $40k, while closed 1H bars are in uptrend -> forming bar MUST be ignored!
        df1h_with_forming = _make_btc_1h_df(now_ms, n=80, uptrend=True, include_forming=True)
        reg = evaluate_btc_l2_regime(df4, now_ms, df_btc_1h_raw=df1h_with_forming)
        self.assertTrue(reg.btc_1h_up)
        self.assertEqual(reg.bar_ts_1h, ((now_ms // H1_MS) - 1) * H1_MS)

        # Downtrend 1H bars -> btc_1h_up = False
        df1h_dn = _make_btc_1h_df(now_ms, n=80, uptrend=False, include_forming=False)
        self.assertFalse(evaluate_btc_l2_regime(df4, now_ms, df_btc_1h_raw=df1h_dn).btc_1h_up)

        # None / empty / short (<51 closed bars) -> safe False without crashing
        self.assertEqual(evaluate_btc_1h_up(None, now_ms), (False, 0))
        self.assertFalse(evaluate_btc_l2_regime(df4, now_ms, df_btc_1h_raw=pd.DataFrame(columns=COLS)).btc_1h_up)
        self.assertFalse(evaluate_btc_l2_regime(df4, now_ms, df_btc_1h_raw=_make_btc_1h_df(now_ms, n=30)).btc_1h_up)

        # Simulate BTCUSDT 60m API error inside VikaRunner.scan_all_coins() -> Tier-1 still scans, Q4 LONG skipped
        cfg = _load_cfg()
        df15_s, df1h_s, df4h_s = _make_quiet_uptrend_with_t1_or_q4(now_ms, trigger_q4=False)
        coin_now = int(df15_s["timestamp"].iloc[-1]) + M15_MS + 1000
        df4_c = _make_btc_4h_df(coin_now, uptrend=True)

        def _fake_fetch(client, sym, interval, limit=600):
            if sym == "BTCUSDT" and str(interval) == "60":
                raise RuntimeError("simulated timeout on BTCUSDT 1H")
            if sym == "BTCUSDT" and str(interval) == "240":
                return df4_c
            if str(interval) == "15":
                return df15_s
            if str(interval) == "60":
                return df1h_s
            return df4h_s

        with tempfile.TemporaryDirectory() as tmp:
            cfg_t = copy.deepcopy(cfg)
            cfg_t["db_path"] = str(Path(tmp) / "t.db")
            cfg_t["cache_dir"] = str(Path(tmp) / "c")
            cfg_t["filters"]["retail_ls_enabled"] = False
            with (
                patch("ai_trader_v2.run_ai_trader.fetch_recent_klines", side_effect=_fake_fetch),
                patch("ai_trader_v2.run_ai_trader.time.time", return_value=coin_now / 1000.0),
            ):
                runner = VikaRunner(cfg_t, dry_run_override=True)
                try:
                    runner.client.get_tickers = MagicMock(return_value={})  # type: ignore[method-assign]
                    reg_out, l_ev, s_ev = runner.scan_all_coins()
                    q4_cands = runner.get_latest_q4_candidates()
                finally:
                    runner.close()
        self.assertFalse(reg_out.btc_1h_up)
        self.assertEqual(len(l_ev), 17)
        self.assertEqual(len(s_ev), 18)
        self.assertTrue(all(e.final_signal != "LONG" for e in q4_cands))

    def test_03_q4_synthetic_zero_range_and_zero_lookahead(self) -> None:
        now_ms = int(pd.Timestamp("2026-09-10 14:00:00", tz="UTC").timestamp() * 1000)
        df15_l, df1h_l, df4h_l = _make_quiet_uptrend_with_t1_or_q4(now_ms, trigger_q4=True)
        eval_now = int(df15_l["timestamp"].iloc[-1]) + M15_MS + 1000
        btc_reg = BtcRegimeState(
            bar_ts_4h=int(df4h_l["timestamp"].iloc[-1]), close_4h=100000.0,
            ema20_4h=98000.0, ema50_4h=95000.0, is_4h_up=True, dist_ema50_pct=5.26,
        )
        fcfg_l = {
            "btc_4h_up_switch": True, "btc_1d_ema20_lock": True, "retail_ls_enabled": False,
            "skip_utc_hours": [8, 9, 10, 11], "max_coin_dist4h_ema50_pct": 10.0,
            "n7_enabled_long": True, "n7_max_pay_funding_bps": 1.5,
        }

        ev_q4_l = evaluate_long_coin(
            "BNBUSDT", "Q4_QUIET_SWING_TRAP", df15_l, df1h_l, df4h_l, btc_reg, 0.00005, eval_now, fcfg_l,
            btc_1d_up=True, btc_1h_up=True, tier=2,
        )
        self.assertEqual(ev_q4_l.final_signal, "LONG")
        self.assertEqual(ev_q4_l.tier, 2)

        # Requires btc_1h_up == True
        ev_no_b1h = evaluate_long_coin(
            "BNBUSDT", "Q4_QUIET_SWING_TRAP", df15_l, df1h_l, df4h_l, btc_reg, 0.00005, eval_now, fcfg_l,
            btc_1d_up=True, btc_1h_up=False, tier=2,
        )
        self.assertIsNone(ev_no_b1h.final_signal)

        # Zero-range candle (High == Low) MUST NOT raise ZeroDivisionError and must not trigger
        df15_flat = df15_l.copy()
        flat_px = float(df15_flat["close"].iloc[-1])
        df15_flat.iloc[-1, df15_flat.columns.get_loc("open")] = flat_px
        df15_flat.iloc[-1, df15_flat.columns.get_loc("high")] = flat_px
        df15_flat.iloc[-1, df15_flat.columns.get_loc("low")] = flat_px
        ev_flat = evaluate_long_coin(
            "BNBUSDT", "Q4_QUIET_SWING_TRAP", df15_flat, df1h_l, df4h_l, btc_reg, 0.00005, eval_now, fcfg_l,
            btc_1d_up=True, btc_1h_up=True, tier=2,
        )
        self.assertIsNone(ev_flat.final_signal)

        # Synthetic Q4 SHORT + High == Low guard + V2 Clean -8.0% 4H oversold stretch block
        df15_s, df1h_s, df4h_s, close_s = _make_quiet_downtrend_with_q4_short(now_ms)
        cfg = _load_cfg()
        sf = dict(
            cfg["filters"],
            retail_ls_enabled=False,
            allowed_directions="only_short",
            div_4h_strong=False,
            max_coin_dist4h_ema50_pct_short=0.0,
        )
        ev_q4_s = evaluate_coin(
            "XRPUSDT", "Q4_QUIET_SWING_TRAP", df15_s, df1h_s, df4h_s, -0.00005, close_s + 1000,
            sf, btc_allow_short=True, btc_allow_long=False, tier=2,
        )
        self.assertEqual(ev_q4_s.final_signal, "SHORT")
        self.assertEqual(ev_q4_s.tier, 2)

        # Default V2 Clean max_coin_dist4h_ema50_pct_short=8.0 allows -7.9% stretch, blocks <= -8.0% stretch
        sf_v2 = dict(cfg["filters"], retail_ls_enabled=False, allowed_directions="only_short", div_4h_strong=False)
        ev_q4_s_ok = evaluate_coin(
            "XRPUSDT", "Q4_QUIET_SWING_TRAP", df15_s, df1h_s, df4h_s, -0.00005, close_s + 1000,
            sf_v2, btc_allow_short=True, btc_allow_long=False, tier=2,
        )
        self.assertEqual(ev_q4_s_ok.final_signal, "SHORT")

        df4h_steep = df4h_s.copy()
        steep_cl = [240.0 - k * 1.1 for k in range(len(df4h_steep))]
        df4h_steep["open"] = [x + 0.3 for x in steep_cl]
        df4h_steep["high"] = [x + 0.5 for x in steep_cl]
        df4h_steep["low"] = [x - 0.3 for x in steep_cl]
        df4h_steep["close"] = steep_cl
        ev_q4_s_stretched = evaluate_coin(
            "XRPUSDT", "Q4_QUIET_SWING_TRAP", df15_s, df1h_s, df4h_steep, -0.00005, close_s + 1000,
            sf_v2, btc_allow_short=True, btc_allow_long=False, tier=2,
        )
        self.assertEqual(ev_q4_s_stretched.raw_signal, "SHORT")
        self.assertIsNone(ev_q4_s_stretched.final_signal)
        self.assertIn("4H Oversold Stretch", ev_q4_s_stretched.block_reason or "")

        df15_s_flat = df15_s.copy()
        fp_s = float(df15_s_flat["close"].iloc[-1])
        df15_s_flat.iloc[-1, df15_s_flat.columns.get_loc("open")] = fp_s
        df15_s_flat.iloc[-1, df15_s_flat.columns.get_loc("high")] = fp_s
        df15_s_flat.iloc[-1, df15_s_flat.columns.get_loc("low")] = fp_s
        ev_s_flat = evaluate_coin(
            "XRPUSDT", "Q4_QUIET_SWING_TRAP", df15_s_flat, df1h_s, df4h_s, -0.00005, close_s + 1000,
            sf, btc_allow_short=True, btc_allow_long=False, tier=2,
        )
        self.assertIsNone(ev_s_flat.final_signal)

        # Forming-bar Zero Lookahead check: append corrupted forming 15m bar -> previous closed result identical
        df15_plus = pd.concat([df15_l, pd.DataFrame([[eval_now - 1000, 1.0, 500.0, 0.1, 200.0, 9e6, 9e8]], columns=COLS)], ignore_index=True)
        ev_forming = evaluate_long_coin(
            "BNBUSDT", "Q4_QUIET_SWING_TRAP", df15_plus, df1h_l, df4h_l, btc_reg, 0.00005, eval_now, fcfg_l,
            btc_1d_up=True, btc_1h_up=True, tier=2,
        )
        self.assertEqual(ev_forming.final_signal, "LONG")
        self.assertEqual(ev_forming.bar_ts, ev_q4_l.bar_ts)

    def test_04_q4_real_history_parity_with_step30(self) -> None:
        data_dir = ROOT / "research_long_v3" / "data_top50_12m"
        if not (data_dir / "BNBUSDT_15m.csv.gz").exists():
            self.skipTest("research_long_v3/data_top50_12m not present")

        res_dir = str(ROOT / "research_long_v3")
        if res_dir not in sys.path:
            sys.path.insert(0, res_dir)
        from step28_stage2_honest_wf_s1_s2 import compute_coin_extras, idx_of
        from step30_high_wr_key_discovery import build_q_signal, prepare_q_features

        cfg_l = json.loads((ROOT / "ai_trader_v2_long" / "config_long_trader.json").read_text(encoding="utf-8"))
        cfg_s = _load_cfg()
        lf, sf = cfg_l["filters"], cfg_s["filters"]

        df_btc15 = pd.read_csv(data_dir / "BTCUSDT_15m.csv.gz", compression="gzip").drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        tl = df_btc15["timestamp"].to_numpy(np.int64)
        close_ts = tl + M15_MS

        df_btc1h = pd.read_csv(data_dir / "BTCUSDT_1h.csv.gz", compression="gzip").drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        ts1_b = df_btc1h["timestamp"].to_numpy(np.int64); c1_b = df_btc1h["close"].to_numpy(float)
        i1_raw = np.searchsorted(ts1_b + H1_MS, close_ts, side="right") - 1
        btc_1h_up = np.where(i1_raw >= 50, ((c1_b > ema_arr(c1_b, 20)) & (ema_arr(c1_b, 20) > ema_arr(c1_b, 50)))[np.clip(i1_raw, 0, len(c1_b) - 1)], False)

        df_btc4 = pd.read_csv(data_dir / "BTCUSDT_4h.csv.gz", compression="gzip").drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        c4 = df_btc4["close"].to_numpy(float)
        i4_b = np.clip(np.searchsorted(df_btc4["timestamp"].to_numpy(np.int64) + H4_MS, close_ts, side="right") - 1, 0, len(c4) - 1)
        v1_l = ((c4 > ema_arr(c4, 50)) & (ema_arr(c4, 20) > ema_arr(c4, 50)))[i4_b]
        v1_s = ((c4 < ema_arr(c4, 50)) & (ema_arr(c4, 20) < ema_arr(c4, 50)))[i4_b]

        df4_tmp = df_btc4.copy()
        df4_tmp["day_ts"] = (df4_tmp["timestamp"] // DAY_MS) * DAY_MS
        df1d = df4_tmp.groupby("day_ts", as_index=False).agg(high=("high", "max"), low=("low", "min"), close=("close", "last")).sort_values("day_ts").reset_index(drop=True)
        cd = df1d["close"].to_numpy(float)
        i1d = np.clip(np.searchsorted(df1d["day_ts"].to_numpy(np.int64) + DAY_MS, close_ts, side="right") - 1, 0, len(cd) - 1)
        d1_e20 = np.where(cd > ema_arr(cd, 20), 1, -1)[i1d]
        gate_l = v1_l & (d1_e20 == 1)
        gate_s = v1_s & (d1_e20 == -1)

        # Slice around Sep 18-20, 2026 (known real Q4 LONG fires on BNBUSDT and SHORT fire on XRPUSDT!)
        s_test = idx_of(tl, "2026-09-17 12:00:00")
        e_test = idx_of(tl, "2026-09-20 06:00:00")

        l_cfg = {
            "btc_4h_up_switch": True, "btc_1d_ema20_lock": True, "retail_ls_enabled": False,
            "skip_utc_hours": lf.get("skip_utc_hours", [8, 9, 10, 11]),
            "max_coin_dist4h_ema50_pct": float(lf.get("max_coin_dist4h_ema50_pct", 10.0)),
            "n7_enabled_long": True, "n7_max_pay_funding_bps": 1.5,
        }
        s_cfg = dict(sf, retail_ls_enabled=False, allowed_directions="only_short")

        # 1) Real BNBUSDT LONG bar-by-bar parity
        _, b_bnb = compute_coin_extras("BNBUSDT", tl, lf, sf)
        qf_bnb = prepare_q_features("BNBUSDT", b_bnb, tl, close_ts, btc_1h_up, gate_l, gate_s, lf, sf)
        ml_bnb, _ = build_q_signal(qf_bnb, "Q4_QUIET_SWING_TRAP", jitter_mult=1.0)
        df15_bnb = pd.read_csv(data_dir / "BNBUSDT_15m.csv.gz", compression="gzip").drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

        bnb_fires = 0
        for idx_bar in range(s_test, e_test, 2):
            now_b = int(close_ts[idx_bar])
            reg_b = evaluate_btc_l2_regime(df_btc4[df_btc4["timestamp"] <= now_b], now_b, df_btc_1h_raw=df_btc1h[df_btc1h["timestamp"] <= now_b])
            b_compat = BtcRegimeState(reg_b.bar_ts_4h, reg_b.close_4h, reg_b.ema20_4h, reg_b.ema50_4h, reg_b.v1_long, reg_b.dist_ema50_4h_pct)
            d15_sl = df15_bnb[df15_bnb["timestamp"] < now_b].iloc[-600:]
            d1h_sl = b_bnb["df1h"][b_bnb["df1h"]["timestamp"] <= now_b].iloc[-240:]
            d4h_sl = b_bnb["df4h"][b_bnb["df4h"]["timestamp"] <= now_b].iloc[-600:]
            ev_l = evaluate_long_coin(
                "BNBUSDT", "Q4_QUIET_SWING_TRAP", d15_sl, d1h_sl, d4h_sl, b_compat,
                float(b_bnb["fr_bps"][idx_bar]) / 10000.0, now_b, l_cfg,
                btc_1d_up=(reg_b.d1_dir == 1), btc_1h_up=reg_b.btc_1h_up, funding_interval_hours=8.0, tier=2,
            )
            self.assertEqual(ev_l.final_signal == "LONG", bool(ml_bnb[idx_bar]), f"BNB LONG mismatch at {idx_bar}")
            if ml_bnb[idx_bar]:
                bnb_fires += 1
        # Also verify explicit firing bars at odd/even indices
        for idx_bar in np.flatnonzero(ml_bnb[s_test:e_test]) + s_test:
            now_b = int(close_ts[int(idx_bar)])
            reg_b = evaluate_btc_l2_regime(df_btc4[df_btc4["timestamp"] <= now_b], now_b, df_btc_1h_raw=df_btc1h[df_btc1h["timestamp"] <= now_b])
            b_compat = BtcRegimeState(reg_b.bar_ts_4h, reg_b.close_4h, reg_b.ema20_4h, reg_b.ema50_4h, reg_b.v1_long, reg_b.dist_ema50_4h_pct)
            ev_l = evaluate_long_coin(
                "BNBUSDT", "Q4_QUIET_SWING_TRAP",
                df15_bnb[df15_bnb["timestamp"] < now_b].iloc[-600:],
                b_bnb["df1h"][b_bnb["df1h"]["timestamp"] <= now_b].iloc[-240:],
                b_bnb["df4h"][b_bnb["df4h"]["timestamp"] <= now_b].iloc[-600:],
                b_compat, float(b_bnb["fr_bps"][int(idx_bar)]) / 10000.0, now_b, l_cfg,
                btc_1d_up=(reg_b.d1_dir == 1), btc_1h_up=reg_b.btc_1h_up, funding_interval_hours=8.0, tier=2,
            )
            self.assertEqual(ev_l.final_signal, "LONG")
            bnb_fires += 1
        self.assertGreater(bnb_fires, 0)

        # 2) Real XRPUSDT SHORT bar-by-bar parity (including 2026-09-18 01:15 closed -> 01:30 entry)
        _, b_xrp = compute_coin_extras("XRPUSDT", tl, lf, sf)
        qf_xrp = prepare_q_features("XRPUSDT", b_xrp, tl, close_ts, btc_1h_up, gate_l, gate_s, lf, sf)
        _, ms_xrp = build_q_signal(qf_xrp, "Q4_QUIET_SWING_TRAP", jitter_mult=1.0)
        df15_xrp = pd.read_csv(data_dir / "XRPUSDT_15m.csv.gz", compression="gzip").drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

        xrp_fires = 0
        for idx_bar in sorted(set(list(range(s_test, e_test, 3)) + [int(x) for x in np.flatnonzero(ms_xrp[s_test:e_test]) + s_test])):
            now_b = int(close_ts[idx_bar])
            reg_b = evaluate_btc_l2_regime(df_btc4[df_btc4["timestamp"] <= now_b], now_b, df_btc_1h_raw=df_btc1h[df_btc1h["timestamp"] <= now_b])
            ev_s = evaluate_coin(
                "XRPUSDT", "Q4_QUIET_SWING_TRAP",
                df15_xrp[df15_xrp["timestamp"] < now_b].iloc[-600:],
                b_xrp["df1h"][b_xrp["df1h"]["timestamp"] <= now_b].iloc[-240:],
                b_xrp["df4h"][b_xrp["df4h"]["timestamp"] <= now_b].iloc[-600:],
                float(b_xrp["fr_bps"][idx_bar]) / 10000.0, now_b, s_cfg,
                btc_allow_short=reg_b.allow_short, btc_allow_long=False, funding_interval_hours=8.0, tier=2,
            )
            self.assertEqual(ev_s.final_signal == "SHORT", bool(ms_xrp[idx_bar]), f"XRP SHORT mismatch at {idx_bar}")
            if ms_xrp[idx_bar]:
                xrp_fires += 1
        self.assertGreater(xrp_fires, 0)

    def test_05_tier1_priority_and_dynamic_idle_gate_in_executor(self) -> None:
        cfg = _load_cfg()
        bar_ts = 1_795_000_000_000

        def _mk_s(sym: str, key: str, *, rvol: float, tier: int) -> CoinEvaluation:
            return CoinEvaluation(
                symbol=sym, key=key, bar_ts=bar_ts, close_price=100.0, rvol=rvol,
                adx15=20.0, bbw15=2.0, atr15_pct=0.35, funding_rate=0.0, funding_bps=0.0,
                div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False,
                slope4h_pct=-0.4, retail_ls_z=0.1, retail_ls_available=True,
                raw_signal="SHORT", final_signal="SHORT", tier=tier,
            )

        # Priority ordering test: low-RVOL Tier-1 MUST come before high-RVOL Tier-2; same-(sym, side) suppressed
        t1_dot = _mk_s("DOTUSDT", "K1_EMA_TREND_PB", rvol=1.05, tier=1)
        q4_dot_dup = _mk_s("DOTUSDT", "Q4_QUIET_SWING_TRAP", rvol=4.50, tier=2)
        q4_hbar = _mk_s("HBARUSDT", "Q4_QUIET_SWING_TRAP", rvol=3.90, tier=2)
        q4_xlm = _mk_s("XLMUSDT", "Q4_QUIET_SWING_TRAP", rvol=3.20, tier=2)
        ordered = build_ordered_entry_candidates({}, {"DOTUSDT": t1_dot}, [q4_dot_dup, q4_hbar, q4_xlm], q4_enabled=True)
        self.assertEqual([e.symbol for e in ordered], ["DOTUSDT", "HBARUSDT", "XLMUSDT"])
        self.assertEqual([e.tier for e in ordered], [1, 2, 2])
        self.assertEqual(build_ordered_entry_candidates({}, {"DOTUSDT": t1_dot}, [q4_hbar], q4_enabled=False), [t1_dot])

        # Executor test: 2 active positions + 2 Q4 signals in one bar -> 1st Q4 opens #3, 2nd Q4 blocked!
        # Then 2 Tier-1 signals freely open slots #4 and #5!
        with tempfile.TemporaryDirectory() as tmp:
            journal = VikaJournal(Path(tmp) / "tier_gate.db")
            mock = _AuditMockClient(wallet_balance=5000.0)
            for s in cfg["short_coins"] + cfg["long_coins"]:
                mock.market_prices[s["symbol"]] = 100.0
            sent: List[str] = []
            ex = VikaExecutor(cfg, mock, journal, notifier=sent.append, macro_guard=MacroCalendarGuard(ROOT / "config" / "macro_events_utc.json"))
            _attach_specs(ex)
            ex.last_btc_regime = BtcL2Regime(
                bar_ts_4h=bar_ts, close_4h=90000.0, ema20_4h=91000.0, ema50_4h=93000.0,
                v1_long=False, v1_short=True, day_ts_1d=bar_ts - DAY_MS, close_1d=90000.0, ema20_1d=92000.0,
                d1_dir=-1, atr1d_pct=2.5, in_storm=False, btc_1h_up=False,
            )
            # Pre-open 2 Tier-1 SHORT positions on an earlier bar
            prev_ts = bar_ts - 2 * M15_MS
            p1 = ex.open_signal(CoinEvaluation(
                symbol="DOTUSDT", key="K1_EMA_TREND_PB", bar_ts=prev_ts, close_price=100.0, rvol=1.4,
                adx15=20.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
                div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
                raw_signal="SHORT", final_signal="SHORT", tier=1,
            ))
            p2 = ex.open_signal(CoinEvaluation(
                symbol="LTCUSDT", key="K6_VWAP_RECLAIM", bar_ts=prev_ts, close_price=100.0, rvol=1.4,
                adx15=20.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
                div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
                raw_signal="SHORT", final_signal="SHORT", tier=1,
            ))
            self.assertIsNotNone(p1)
            self.assertIsNotNone(p2)
            self.assertEqual(len(journal.get_active_positions()), 2)

            # Same bar: 2 Q4 SHORT signals arrive -> 1st fills slot #3, 2nd dynamically blocked!
            q1_id = ex.open_signal(_mk_s("HBARUSDT", "Q4_QUIET_SWING_TRAP", rvol=2.8, tier=2))
            q2_id = ex.open_signal(_mk_s("XLMUSDT", "Q4_QUIET_SWING_TRAP", rvol=2.5, tier=2))
            self.assertIsNotNone(q1_id)
            self.assertIsNone(q2_id)
            self.assertEqual(len(journal.get_active_positions()), 3)

            # Tier-1 signals freely occupy slots #4 and #5 (on same bar, AntiSalvo <=2/bar checks <=2 Tier-1? Wait: AntiSalvo counts bar_entry_counts total, so test Tier-1 on next bar!)
            next_bar = bar_ts + M15_MS
            t4_id = ex.open_signal(CoinEvaluation(
                symbol="ENAUSDT", key="K8_SUPERTREND_BO", bar_ts=next_bar, close_price=100.0, rvol=1.5,
                adx15=20.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
                div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
                raw_signal="SHORT", final_signal="SHORT", tier=1,
            ))
            t5_id = ex.open_signal(CoinEvaluation(
                symbol="OPUSDT", key="K3_MACD_STOCH", bar_ts=next_bar, close_price=100.0, rvol=1.5,
                adx15=20.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
                div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
                raw_signal="SHORT", final_signal="SHORT", tier=1,
            ))
            self.assertIsNotNone(t4_id)
            self.assertIsNotNone(t5_id)
            self.assertEqual(len(journal.get_active_positions()), 5)

            # Verify Telegram UI & notifications show "Q4 (Swing Trap)" and clean HTML
            tg = VikaTelegramUI(cfg, ex, journal, get_latest_evals=lambda: {})
            status_txt = tg.format_status() + "\n" + tg.format_settings()  # static settings moved to ⚙️ Настройки
            pos_txt = tg.format_open_positions()
            welcome_txt = tg.format_startup_welcome({"DOTUSDT": "OK (15x Isolated)"})
            self.assertIn("ВХОД |", sent[-3])  # short entry notification (key is not shown any more)
            self.assertIn("Добор Q4 (Swing Trap): 🟢 вкл", status_txt)
            self.assertIn("Q4 (Swing Trap)", pos_txt)
            self.assertIn("Добор]", pos_txt)
            self.assertIn("Q4 (Swing Trap)", welcome_txt)
            for txt in (status_txt, pos_txt, welcome_txt, sent[-3]):
                cleaned = re.sub(r"</?(?:b|i|code|pre|u|s)>", "", txt)
                self.assertNotIn("<", cleaned)
                self.assertNotIn(">", cleaned)

    def test_06_kill_switch_disables_new_q4_but_manages_existing_q4_position(self) -> None:
        cfg_on = _load_cfg()
        cfg_off = _load_cfg()
        cfg_off["q4_idle_fill"]["enabled"] = False
        bar_ts = 1_795_000_000_000

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "switch.db"
            journal = VikaJournal(db_path)
            mock = _AuditMockClient(wallet_balance=3000.0)
            mock.market_prices["HBARUSDT"] = 100.0
            mock.market_prices["DOTUSDT"] = 100.0
            mock.market_prices["XLMUSDT"] = 100.0

            # 1) Open a Q4 position while enabled=True
            ex_on = VikaExecutor(cfg_on, mock, journal, macro_guard=MacroCalendarGuard(ROOT / "config" / "macro_events_utc.json"))
            _attach_specs(ex_on)
            ex_on.last_btc_regime = BtcL2Regime(
                bar_ts_4h=bar_ts, close_4h=90000.0, ema20_4h=91000.0, ema50_4h=93000.0,
                v1_long=False, v1_short=True, day_ts_1d=bar_ts - DAY_MS, close_1d=90000.0, ema20_1d=92000.0,
                d1_dir=-1, atr1d_pct=2.5, in_storm=False, btc_1h_up=False,
            )
            q_ev = CoinEvaluation(
                symbol="HBARUSDT", key="Q4_QUIET_SWING_TRAP", bar_ts=bar_ts, close_price=100.0, rvol=2.1,
                adx15=20.0, bbw15=2.0, atr15_pct=0.35, funding_rate=0.0, funding_bps=0.0,
                div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
                raw_signal="SHORT", final_signal="SHORT", tier=2,
            )
            q_pid = ex_on.open_signal(q_ev)
            self.assertIsNotNone(q_pid)

            # 2) Toggle enabled=False -> restart executor on same DB:
            #    new Q4 MUST be blocked, Tier-1 still opens, existing Q4 still moves to BE +0.30% & exits!
            sent_off: List[str] = []
            ex_off = VikaExecutor(cfg_off, mock, journal, notifier=sent_off.append, macro_guard=MacroCalendarGuard(ROOT / "config" / "macro_events_utc.json"))
            _attach_specs(ex_off)
            ex_off.last_btc_regime = ex_on.last_btc_regime

            q_blocked = ex_off.open_signal(CoinEvaluation(
                symbol="XLMUSDT", key="Q4_QUIET_SWING_TRAP", bar_ts=bar_ts + M15_MS, close_price=100.0, rvol=2.5,
                adx15=20.0, bbw15=2.0, atr15_pct=0.35, funding_rate=0.0, funding_bps=0.0,
                div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
                raw_signal="SHORT", final_signal="SHORT", tier=2,
            ))
            self.assertIsNone(q_blocked)

            t1_ok = ex_off.open_signal(CoinEvaluation(
                symbol="DOTUSDT", key="K1_EMA_TREND_PB", bar_ts=bar_ts + M15_MS, close_price=100.0, rvol=1.4,
                adx15=20.0, bbw15=2.0, atr15_pct=0.40, funding_rate=0.0, funding_bps=0.0,
                div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
                raw_signal="SHORT", final_signal="SHORT", tier=1,
            ))
            self.assertIsNotNone(t1_ok)

            # Existing HBARUSDT Q4 reaches BE +1.0% on closed bar -> SL moved to +0.30% & DCA cancelled!
            moved = ex_off.check_breakeven_on_closed_bar("HBARUSDT", bar_ts + M15_MS, closed_price=98.90)
            self.assertTrue(moved)
            hbar_pos = [p for p in journal.get_active_positions() if p["symbol"] == "HBARUSDT"][0]
            self.assertEqual(hbar_pos["be_active"], 1)
            self.assertEqual(hbar_pos["dca_status"], "CANCELLED_BE")

            # Existing HBARUSDT Q4 closes -> reconciled cleanly with Q4 (Swing Trap) label in history/alert
            mock.positions.pop("HBARUSDT")
            mock.closed_pnl_by_sym["HBARUSDT"] = [{"updatedTime": str(int(time.time() * 1000)), "closedPnl": "35.0", "avgExitPrice": "98.5"}]
            ex_off.sync_with_exchange()
            self.assertTrue(any("ВЫХОД | HBAR" in m for m in sent_off))

            tg_off = VikaTelegramUI(cfg_off, ex_off, journal, get_latest_evals=lambda: {})
            self.assertIn("Добор Q4 (Swing Trap): ⚪ выкл", tg_off.format_settings())
            self.assertIn("Q4 (Swing Trap)", tg_off.format_history())


if __name__ == "__main__":
    unittest.main(verbosity=2)
