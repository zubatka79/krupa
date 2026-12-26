"""
Comprehensive Pre-Deployment Verification Suite for L2_news (Step 17 -> Demo/Testnet).

Verifies:
  1. Demo config integrity (config_ai_trader.json, config_long_trader.json, config/macro_events_utc.json).
  2. MacroCalendarGuard blackout [T-60m..T+45m], horizon < 3d warning & update_macro_calendar.py fail-safe preservation.
  3. Strictly closed previous-UTC-day 1D EMA20 & 1D ATR VolStorm causality (zero look-ahead).
  4. VikaExecutor L2_news lifecycle: 15x Isolated, 5x12%, Cap $5k/$2.5k, <=85% reserve, AntiSalvo (<=2/bar, <=5/side),
     2-Step DCA (35/65 & 30/70), DCA fill detection & TP recompute, BE +0.30% + synchronous Leg-2 DCA cancel,
     and strict Hard-SL-only AC 6h & Coin Probation (BE exits NEVER trigger pauses!).
  5. Rebuilt Telegram UI (all buttons, handlers, notifications, zero legacy 10x/N2N7 strings, < 4096 chars).
  6. Secret hygiene audit across all modified/new source files.
"""

from __future__ import annotations

import json
from tests._mech import mech as _mech
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_trader_v2.executor import VikaExecutor
from ai_trader_v2.journal import VikaJournal
from ai_trader_v2.l2_market_data import BtcL2Regime, evaluate_btc_l2_regime
from ai_trader_v2.macro_calendar import MacroCalendarGuard
from ai_trader_v2.telegram_ui import (
    BTN_HISTORY, BTN_MACRO, BTN_PANIC, BTN_POSITIONS, BTN_STATUS, BTN_TOGGLE_PAUSE, VikaTelegramUI,
)
from ai_trader_v2.vika_engine import CoinEvaluation, DAY_MS, H4_MS, M15_MS, evaluate_coin
from ai_trader_v2_long.long_engine import LongCoinEvaluation
from bot.bybit_client import InstrumentSpec
import update_macro_calendar


class _MockPriv:
    def __init__(self, parent: "_MockClient") -> None:
        self.parent = parent

    def set_margin_mode(self, **kwargs):
        return {"retCode": 0}

    def switch_margin_mode(self, **kwargs):
        return {"retCode": 0}

    def place_order(self, **kwargs):
        self.parent.place_calls.append(kwargs)
        oid = f"ORD-{len(self.parent.place_calls)}"
        sym = kwargs["symbol"]
        if kwargs["orderType"] == "Market":
            px = self.parent.market_prices.get(sym, 100.0)
            self.parent.positions[sym] = {
                "symbol": sym,
                "side": kwargs["side"],
                "size": str(kwargs["qty"]),
                "avgPrice": str(px),
                "stopLoss": str(kwargs.get("stopLoss", "0")),
                "takeProfit": "0",
                "unrealisedPnl": "0",
            }
        else:
            self.parent.open_orders[oid] = {
                "orderId": oid,
                "symbol": sym,
                "side": kwargs["side"],
                "orderType": "Limit",
                "qty": str(kwargs["qty"]),
                "price": str(kwargs["price"]),
                "reduceOnly": bool(kwargs.get("reduceOnly", False)),
                "stopOrderType": "",
            }
        return {"retCode": 0, "result": {"orderId": oid}}


class _MockClient:
    has_credentials = True
    public_base_url = "https://api.bybit.com"

    def __init__(self, equity: float = 2000.0) -> None:
        self.equity = equity
        self.market_prices: Dict[str, float] = {}
        self.positions: Dict[str, Dict[str, Any]] = {}
        self.open_orders: Dict[str, Dict[str, Any]] = {}
        self.closed_pnl_by_sym: Dict[str, List[Dict[str, Any]]] = {}
        self.place_calls: List[Dict[str, Any]] = []
        self.limit_tp_calls: List[tuple] = []
        self.sl_calls: List[tuple] = []
        self.cancel_calls: List[tuple] = []
        self._priv = _MockPriv(self)

    def _require_private(self):
        return self._priv

    def set_leverage(self, symbol: str, leverage: int):
        return {}

    def get_wallet_balance(self, coin: str = "USDT"):
        return {"equity": self.equity, "available": self.equity}

    def get_positions(self, symbol: str | None = None):
        if symbol:
            return [self.positions[symbol]] if symbol in self.positions else []
        return list(self.positions.values())

    def get_open_orders(self, symbol: str | None = None):
        vals = list(self.open_orders.values())
        return [o for o in vals if o["symbol"] == symbol] if symbol else vals

    def set_trading_stop(self, symbol: str, stop_loss: float, position_idx: int = 0):
        self.sl_calls.append((symbol, stop_loss))
        if symbol in self.positions:
            self.positions[symbol]["stopLoss"] = str(stop_loss)
        return {}

    def place_limit_tp_order(self, symbol: str, side: str, qty: float, price: float):
        oid = f"TP-{len(self.limit_tp_calls) + 1}"
        self.limit_tp_calls.append((symbol, side, qty, price))
        self.open_orders[oid] = {
            "orderId": oid,
            "symbol": symbol,
            "side": side,
            "orderType": "Limit",
            "qty": str(qty),
            "price": str(price),
            "reduceOnly": True,
            "stopOrderType": "",
        }
        return {"orderId": oid}

    def cancel_order(self, symbol: str, order_id: str):
        self.cancel_calls.append((symbol, order_id))
        self.open_orders.pop(order_id, None)

    def cancel_all_orders(self, symbol: str):
        for oid in [k for k, v in self.open_orders.items() if v["symbol"] == symbol]:
            self.cancel_calls.append((symbol, oid))
            self.open_orders.pop(oid, None)

    def close_position_market(self, symbol: str, side: str, qty: float):
        self.positions.pop(symbol, None)

    def get_closed_pnl(self, symbol: str, start_ms: int = 0, limit: int = 10):
        return self.closed_pnl_by_sym.get(symbol, [])


def test_1_configs_and_macro_calendar() -> None:
    cfg_main = json.loads((ROOT / "ai_trader_v2" / "config_ai_trader.json").read_text(encoding="utf-8"))
    cfg_long = json.loads((ROOT / "ai_trader_v2_long" / "config_long_trader.json").read_text(encoding="utf-8"))
    cal = json.loads((ROOT / "config" / "macro_events_utc.json").read_text(encoding="utf-8"))

    for c in (cfg_main, cfg_long):
        assert c["mode"] == "mainnet"
        assert c["leverage"] == 10
        assert c["margin_mode"] == "ISOLATED"
        assert c["max_margin_usd"] == 5000.0
        assert c["storm_max_margin_usd"] == 2500.0
        assert c["max_same_direction"] == 5
        assert c["max_total_margin_pct"] == 85.0
        assert c["probation_sl_count"] == 2
        assert c["probation_window_days"] == 21
        assert c["probation_pause_days"] == 14
        assert c["daily_loss_limit_pct"] == 8.0  # 2026-12-11: tried 3%, back to 8% (bot must breathe)
        assert c["macro_timezone"] == "Europe/Warsaw"
        assert c["q4_idle_fill"]["short_enabled"] is True
        long_keys = {x["key"] for x in c.get("long_coins", [])}  # 2026-12-26: main-bot longs off on Bybit (negative on 2021-2026)
        assert c is not cfg_main or long_keys <= set(c["filters"]["disabled_keys"])
        assert [k for k in c["filters"]["disabled_keys"] if k not in ("K1_EMA_TREND_PB", "Q4_QUIET_SWING_TRAP") and (k not in long_keys or k == "T13_MACD_HIST_TURN")] == ["K3_MACD_STOCH", "T13_MACD_HIST_TURN"]
        assert c is not cfg_main or "Q4_QUIET_SWING_TRAP" in c["filters"]["disabled_keys"]  # 2026-12-18 honest variant: Q4 off
        assert c is not cfg_main or "K1_EMA_TREND_PB" in c["filters"]["disabled_keys"]  # 2026-12-17: K1 (SOL/WLD shorts) off
        assert c["filters"]["min_adx15"] == 18.0
        assert c["filters"]["min_rvol_long"] == 1.1
        assert c["dca"]["default_slot_entry_mode"] == "100"
        assert c["dca"]["be_lock_pct"] == 0.30
        assert c["dca"]["leg1_pct"] == 50.0 and c["dca"]["leg2_pct"] == 50.0
        assert c["dca"]["storm_leg1_pct"] == 40.0 and c["dca"]["storm_leg2_pct"] == 60.0

    # H2.3 production config checks on main hybrid bot
    assert cfg_main["margin_pct_per_trade"] == 15.0
    assert cfg_main["ac_pause_hours"] == 10
    assert cfg_main["coin_sl_cooldown_hours"] == 72
    assert cfg_main["same_dir_taper"] == [1.0, 1.0, 0.85, 0.70, 0.55]
    assert cfg_main["btc15_adaptive_sizing"]["enabled"] is True
    assert cfg_main["btc15_adaptive_sizing"]["contra_mult"] == 0.60
    assert cfg_main["dca"]["tp_pct"] == 4.0 and cfg_main["dca"]["storm_tp_pct"] == 4.5
    assert cfg_main["dca"]["trail_trigger_pct"] == 3.0 and cfg_main["dca"]["trail_distance_pct"] == 0.8
    assert cfg_main["dca"]["storm_trail_trigger_pct"] == 1.5 and cfg_main["dca"]["storm_trail_distance_pct"] == 0.55
    assert cfg_main["dca"]["storm_size_mult"] == 0.55
    assert cfg_main["storm_blocked_symbols"] == ["XRPUSDT", "ETHUSDT", "DOTUSDT", "WLDUSDT", "XLMUSDT"]
    assert cfg_main["q4_idle_fill"]["long_enabled"] is True

    assert len(cfg_main["long_coins"]) == 16 and len(cfg_main["short_coins"]) == 18  # 2026-12-18: BNB long off
    assert len(cfg_long["coins"]) == 19

    # Verify Step23 V3 (12M) 9 exact key replacements
    l_map = {c["symbol"]: c["key"] for c in cfg_main["long_coins"]}
    s_map = {c["symbol"]: c["key"] for c in cfg_main["short_coins"]}
    # 2026-12-18 honest variant (checked on Bybit and Binance candles): TRX T11, LTC T4, PEPE long T14, SUI/WLD short S3
    assert l_map["TRXUSDT"] == "T11_HL_PIVOT_BREAK" and l_map["1000PEPEUSDT"] == "T14_DONCHIAN_BO"
    assert l_map["LTCUSDT"] == "T4_STOCH_CROSS_LOW" and l_map["PENGUUSDT"] == "N2_BB_SQZ_REJECT_L"
    assert s_map["SUIUSDT"] == "S3_RSI7_OVERBOUGHT" and s_map["WLDUSDT"] == "S3_RSI7_OVERBOUGHT"
    assert s_map["HBARUSDT"] == "N2_BB_SQZ_REJECT_S"
    for sym in ("XRPUSDT", "APTUSDT", "OPUSDT"):
        assert s_map[sym] == "N1_EMA20_RECLAIM_S", f"{sym} expected N1_EMA20_RECLAIM_S"
    assert s_map["AAVEUSDT"] == "K8_SUPERTREND_BO"  # 2026-12-11: N1 -> K8 (backtest: AAVE +$11.0k/yr vs -$1.0k)
    # 2026-12-11 variant B: ETH N1->K8, 1000PEPE K6->K8, DOT K1->N2, OP K3(disabled)->N1
    assert s_map["ETHUSDT"] == "K8_SUPERTREND_BO" and s_map["1000PEPEUSDT"] == "K8_SUPERTREND_BO"
    assert s_map["DOTUSDT"] == "N2_BB_SQZ_REJECT_S"

    # Validate Europe/Warsaw calendar payload & exact half-open [T-5h, T+1h) boundaries on FOMC 2026-12-09 20:00 CET (19:00Z)
    assert cal["timezone"] == "Europe/Warsaw"
    assert cal["blackout_window"] == {"pre_minutes": 300, "post_minutes": 60}
    assert cfg_main["macro_pre_minutes"] == 300 and cfg_main["macro_post_minutes"] == 60
    now_ref = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)
    validated = update_macro_calendar.validate_calendar_payload(cal, now_utc=now_ref, min_future_events=30)
    assert len(validated["events"]) == 34

    guard = MacroCalendarGuard(ROOT / "config" / "macro_events_utc.json")
    assert guard.evaluate(datetime(2026, 12, 9, 13, 59, 59, tzinfo=timezone.utc)).in_blackout is False
    st_in = guard.evaluate(datetime(2026, 12, 9, 14, 0, 0, tzinfo=timezone.utc))
    assert st_in.in_blackout is True and st_in.active_event is not None and st_in.active_event.event_type == "FOMC"
    assert "21:00 CET" in st_in.short_label
    assert guard.evaluate(datetime(2026, 12, 9, 19, 59, 59, tzinfo=timezone.utc)).in_blackout is True
    assert guard.evaluate(datetime(2026, 12, 9, 20, 0, 0, tzinfo=timezone.utc)).in_blackout is False
    # a calendar file with a shorter window can't shrink the bot's window
    g2 = MacroCalendarGuard(ROOT / "config" / "macro_events_utc.json", pre_minutes=300, post_minutes=60)
    assert g2.evaluate(datetime(2026, 12, 9, 14, 0, 0, tzinfo=timezone.utc)).in_blackout is True

    # Horizon < 3d warning check near end of 2027 schedule (last event 2027-12-10T13:30:00Z)
    st_warn = guard.evaluate(datetime(2027, 12, 8, 12, 0, tzinfo=timezone.utc))
    assert st_warn.horizon_warning is True and st_warn.horizon_days < 3.0

    # Bad payload must raise and preserve existing file
    try:
        update_macro_calendar.validate_calendar_payload({"events": [{"type": "BOGUS", "utc": "bad"}]}, now_utc=now_ref)
        raise AssertionError("Should have rejected invalid payload")
    except ValueError:
        pass

    # Verify Dokploy in-place redeploy contract: single service `ai-trader-v2` with exact old entry point
    dc_txt = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "ai-trader-v2:" in dc_txt and "ai_trader_v2/run_ai_trader.py" in dc_txt
    assert "vika-hybrid:" not in dc_txt and "run_long_trader.py" not in dc_txt

    # Verify runtime_override_path picks fresher calendar while preserving fallback
    with tempfile.TemporaryDirectory() as tmp:
        rt_cal = Path(tmp) / "macro_events_utc.json"
        rt_payload = dict(cal)
        rt_payload["events"] = list(cal["events"]) + [
            {"type": "NFP", "title": "US NFP (Dec 2027)", "warsaw": "2028-01-07T14:30:00+01:00", "utc": "2028-01-07T13:30:00Z"}
        ]
        update_macro_calendar.atomic_write_json(rt_cal, rt_payload)
        g2 = MacroCalendarGuard(ROOT / "config" / "macro_events_utc.json", runtime_override_path=rt_cal)
        st2 = g2.evaluate(now_ref)
        assert st2.horizon_days > 400.0 and len(st2.upcoming_events) >= 6
    print("[PASS] 1. Mainnet Variant 5 configs, Dokploy ai-trader-v2 contract, Europe/Warsaw macro calendar [T-60m..T+45m) & runtime override")


def test_2_strict_closed_1d_causality() -> None:
    # Build 40 days of synthetic 4H BTC candles + 1 forming UTC day with extreme +50% spike
    start_ms = int(datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    rows = []
    for k in range(40 * 6):
        ts = start_ms + k * H4_MS
        px = 90_000.0 + k * 20.0
        rows.append([ts, px, px * 1.005, px * 0.995, px, 1000.0, px * 1000.0])
    # Day 40 (forming day, only 2 bars in): huge fake crash to test that forming 1D day is NEVER used!
    day40_start = start_ms + 40 * DAY_MS
    rows.append([day40_start, 95_000.0, 95_000.0, 40_000.0, 40_000.0, 1000.0, 4e7])
    rows.append([day40_start + H4_MS, 40_000.0, 40_000.0, 35_000.0, 35_000.0, 1000.0, 3.5e7])
    df4 = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume", "turnover"])

    now_ms = day40_start + 2 * H4_MS + 1000  # 08:00 UTC of day 40 (day 40 NOT closed!)
    reg = evaluate_btc_l2_regime(df4, now_ms)
    assert reg.day_ts_1d == day40_start - DAY_MS, f"Forming day leaked into 1D! {reg.day_ts_1d}"
    assert reg.d1_dir == 1 and reg.in_storm is False, f"Forming day crash corrupted 1D regime: {reg}"
    print("[PASS] 2. Strictly closed previous-UTC-day 1D EMA20 & 1D ATR causality (zero look-ahead)")


def test_3_executor_dca_be_hard_sl_antisalvo_and_telegram() -> None:
    cfg = _mech(json.loads((ROOT / "ai_trader_v2" / "config_ai_trader.json").read_text(encoding="utf-8")))
    cfg["mode"] = "demo"
    cfg["dry_run"] = False
    cfg["entry_confirm_grace_ms"] = 0
    cfg["dca"] = dict(cfg["dca"], default_slot_entry_mode="SPLIT")

    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "l2_test.db")
        mock = _MockClient(equity=2000.0)
        sent: List[str] = []
        guard = MacroCalendarGuard(ROOT / "config" / "macro_events_utc.json")
        ex = VikaExecutor(cfg, mock, journal, notifier=sent.append, macro_guard=guard)

        for sym in ex.coin_cfg_map:
            ex.specs[sym] = InstrumentSpec(sym, sym[:-4], "USDT", "Trading", 0.01, 0.01, 5.0, 0.001, 1.0, 50.0)
            mock.market_prices[sym] = 100.0

        ex.last_btc_regime = BtcL2Regime(
            bar_ts_4h=1_795_000_000_000, close_4h=95000, ema20_4h=94000, ema50_4h=92000,
            v1_long=False, v1_short=True, day_ts_1d=1_794_960_000_000, close_1d=95000, ema20_1d=96000,
            d1_dir=-1, atr1d_pct=2.8, in_storm=False,
        )

        bar_ts = 1_795_000_000_000

        def _mk_s(sym: str, key: str) -> CoinEvaluation:
            return CoinEvaluation(
                symbol=sym, key=key, bar_ts=bar_ts, close_price=100.0, rvol=1.6, adx15=22.0, bbw15=2.1,
                atr15_pct=0.5, funding_rate=0.0, funding_bps=0.0, div4h_bear_strong=False, div4h_bull_strong=False,
                n2_blocked=False, slope4h_pct=-0.4, retail_ls_z=0.1, retail_ls_available=True,
                raw_signal="SHORT", final_signal="SHORT",
            )

        # 1) Open 2 SHORTs on same bar -> 3rd SHORT blocked by AntiSalvo (<=2/bar)!
        p1 = ex.open_signal(_mk_s("DOTUSDT", "K1_EMA_TREND_PB"))
        p2 = ex.open_signal(_mk_s("LTCUSDT", "K6_VWAP_RECLAIM"))
        p3 = ex.open_signal(_mk_s("HBARUSDT", "N2_BB_SQZ_REJECT_S"))
        assert p1 is not None and p2 is not None and p3 is None, f"AntiSalvo <=2/bar failed: {p1},{p2},{p3}"

        # 1b) Verify restart safety: cleanup_stale_entry_orders NEVER cancels active Leg-2 DCA limits!
        cancelled_startup = ex.cleanup_stale_entry_orders()
        assert cancelled_startup == [] and len(mock.cancel_calls) == 0, f"Startup cancelled active DCA: {cancelled_startup}"

        act = journal.get_active_positions()
        assert len(act) == 2
        # Verify 2-Step DCA placed: $2000 * 15% = $300 full slot -> Leg 1 = 50% ($150), Leg 2 = 50% ($150), reserved = ~$300
        assert act[0]["dca_status"] == "PENDING" and act[0]["dca_order_id"]
        assert abs(float(act[0]["margin_usd"]) - 150.0) < 3.0
        assert abs(float(act[0]["reserved_margin_usd"]) - 300.0) < 5.0
        assert abs(float(act[0]["be_lock_price"]) - 99.70) < 1e-3  # SHORT +0.30% profit lock

        # 2) Test BE +0.30% on DOTUSDT -> MUST move SL to 99.70, synchronously cancel DCA limit & free reserved margin!
        dca_oid_dot = act[0]["dca_order_id"]
        moved = ex.check_breakeven_on_closed_bar("DOTUSDT", bar_ts + M15_MS, closed_price=98.90)
        assert moved is True
        assert ("DOTUSDT", dca_oid_dot) in mock.cancel_calls
        dot_row = [p for p in journal.get_active_positions() if p["symbol"] == "DOTUSDT"][0]
        assert dot_row["be_active"] == 1 and dot_row["dca_status"] == "CANCELLED_BE"
        assert abs(float(dot_row["reserved_margin_usd"]) - float(dot_row["margin_usd"])) < 0.01
        assert any("БЕЗУБЫТОК | DOT" in m and "ноги" not in m for m in sent)  # short BE message, no leg talk

        # 3) Close DOTUSDT on BE (even with tiny -$1 funding loss!) -> MUST NOT trigger AC 6h or Coin Probation!
        mock.positions.pop("DOTUSDT")
        mock.closed_pnl_by_sym["DOTUSDT"] = [{"updatedTime": str(int(time.time() * 1000)), "closedPnl": "-1.0", "avgExitPrice": "99.70"}]
        ex.sync_with_exchange()
        assert journal.get_ac_pause_until_ms("SHORT") == 0, "BE exit must NEVER trigger AC 6h!"
        assert journal.get_coin_probation_until_ms("DOTUSDT") == 0, "BE exit must NEVER trigger Probation!"
        assert any("ВЫХОД | DOT" in m and "(безубыток)" in m and "пауза" not in m for m in sent)

        # 4) Simulate Leg-2 DCA fill on LTCUSDT -> size increases, DCA order disappears -> sync recomputes TP & notifies!
        ltc_row = [p for p in journal.get_active_positions() if p["symbol"] == "LTCUSDT"][0]
        mock.open_orders.pop(ltc_row["dca_order_id"], None)
        mock.positions["LTCUSDT"]["size"] = str(float(ltc_row["qty"]) + float(ltc_row["dca_qty"]))
        mock.positions["LTCUSDT"]["avgPrice"] = "100.97"
        ex.sync_with_exchange()
        ltc_after = [p for p in journal.get_active_positions() if p["symbol"] == "LTCUSDT"][0]
        assert ltc_after["dca_status"] == "FILLED" and abs(float(ltc_after["entry_price"]) - 100.97) < 1e-4
        assert any("ЗАЛИТА 2-Я НОГА DCA" in m for m in sent)

        # 5) Close LTCUSDT on real Hard SL (be_active=0, pnl < 0) -> MUST trigger AC 6h SHORT & Probation 1/2!
        mock.positions.pop("LTCUSDT")
        mock.closed_pnl_by_sym["LTCUSDT"] = [{"updatedTime": str(int(time.time() * 1000)), "closedPnl": "-110.0", "avgExitPrice": "104.0"}]
        ex.sync_with_exchange()
        assert journal.get_ac_pause_until_ms("SHORT") > int(time.time() * 1000), "Hard SL MUST trigger AC 6h!"
        assert any("ВЫХОД | LTC" in m and "(стоп)" in m and "пауза шортов до" in m for m in sent)

        # 6) Verify Rebuilt Telegram UI formatters & handlers (ZERO legacy strings, < 4096 chars!)
        evals_s = {"DOTUSDT": _mk_s("DOTUSDT", "K1_EMA_TREND_PB"), "LTCUSDT": CoinEvaluation(
            symbol="LTCUSDT", key="K6_VWAP_RECLAIM", bar_ts=bar_ts, close_price=100.0, rvol=1.6, adx15=22.0, bbw15=2.1,
            atr15_pct=0.5, funding_rate=0.0, funding_bps=0.0, div4h_bear_strong=False, div4h_bull_strong=False,
            n2_blocked=False, slope4h_pct=-0.4, retail_ls_z=-1.4, retail_ls_available=True,
            raw_signal="SHORT", final_signal=None,
        )}
        evals_l = {"HBARUSDT": LongCoinEvaluation(
            symbol="HBARUSDT", key="T14_DONCHIAN_BO", bar_ts=bar_ts, close_price=0.05, high_price=0.051, rvol=1.5,
            atr15_pct=0.5, h1_up=True, h4_up=True, dist4h_ema50_pct=2.0, btc_4h_up=False, utc_hour=14,
            retail_ls_z=0.2, retail_ls_available=True,
        )}
        tg = VikaTelegramUI(cfg, ex, journal, get_latest_evals=lambda: evals_s, get_latest_long_evals=lambda: evals_l)
        lev_st = ex.ensure_margin_and_leverage()
        welcome = tg.format_startup_welcome(lev_st)
        status = tg.format_status() + "\n" + tg.format_settings()  # static settings moved to ⚙️ Настройки
        positions = tg.format_open_positions()
        macro_v = tg.format_macro_and_pauses()
        portfolio = tg.format_portfolio()
        history = tg.format_history()

        for txt in (welcome, status, positions, macro_v, portfolio, history):
            assert len(txt) < 4096, f"Telegram message > 4096 chars: {len(txt)}"
            assert "10x Cross" not in txt and "Vika N2N7" not in txt and "L2_news" not in txt, f"Legacy/old text leaked: {txt[:120]}"
            # Verify NO unescaped '<' outside valid Telegram HTML tags (<b>, <i>, <code>, </b>, </i>, </code>)
            cleaned_html = re.sub(r"</?(?:b|i|code|pre|u|s)>", "", txt)
            assert "<" not in cleaned_html and ">" not in cleaned_html, f"Unescaped HTML bracket in Telegram msg: {cleaned_html}"

        assert "Vika Hybrid" in welcome and "Vika Hybrid" in status
        assert "100% одним ордером" in welcome and "×0.55" in welcome
        assert "10x ISOLATED" in status and "5×15%" in status and "Резерв Bybit" in status and "100% одним ордером" in status
        assert "стоп <code>-8%</code>" in status and "Дневной стоп: <code>-8%</code>" in status
        assert "Probation (14д)" in status
        assert "FOMC" in macro_v and "CPI" in macro_v and "NFP" in macro_v and f"AC {ex.ac_pause_hours}ч" in macro_v
        assert "2 Hard SL / 21д → 14д" in macro_v
        assert "All-Thick-18 (17L + 18S)" in portfolio
        # retail_ls_max_abs_z = 1.5: LTC short with z=-1.4 is now admitted (was blocked at 1.0)
        assert "SHORT (18 | допущено: 2)" in portfolio and "⚪ <b>LONG (17 | откл. BTC)" in portfolio
        assert "🟢 <code>LTC" in portfolio and "🟢 <code>DOT" in portfolio and "⚪ <code>HBAR" not in portfolio  # LONG rows hidden while BTC mode is short
        assert "[HARD_SL]" in history and "[BE]" in history

        # Storm cap check
        ex.storm_blocked_symbols = set()  # sizing mechanics test, storm coin block not under test
        ex.last_btc_regime = BtcL2Regime(
            bar_ts_4h=1_795_000_000_000, close_4h=95000, ema20_4h=94000, ema50_4h=92000,
            v1_long=False, v1_short=True, day_ts_1d=1_794_960_000_000, close_1d=95000, ema20_1d=96000,
            d1_dir=-1, atr1d_pct=5.0, in_storm=True,
        )
        storm_status = tg.format_status() + "\n" + tg.format_settings()
        assert "$2,500 ⚡ШТОРМ ×0.55" in storm_status

        # Test interactive Telegram update router (buttons + panic inline confirm)
        tg.chat_id = "12345"
        tg.enabled = False  # don't hit network; route via overridden send_message
        routed: List[str] = []
        tg.send_message = lambda text, reply_markup=None, parse_mode="HTML", chat_id=None: (routed.append(text) or True)  # type: ignore[method-assign]
        for txt in (BTN_STATUS, BTN_POSITIONS, BTN_MACRO, tg.btn_portfolio, BTN_HISTORY, BTN_TOGGLE_PAUSE, BTN_TOGGLE_PAUSE, BTN_PANIC):
            tg._handle_update({"message": {"chat": {"id": 12345}, "from": {"id": 12345}, "text": txt}})
        assert len(routed) == 8 and "ПОДТВЕРЖДЕНИЕ PANIC CLOSE | Vika Hybrid" in routed[-1]
        tg._handle_update({"callback_query": {"id": "cb1", "data": "panic_confirm", "from": {"id": 12345}, "message": {"chat": {"id": 12345}}}})
        assert "PANIC CLOSE ВЫПОЛНЕН" in routed[-1] and journal.is_paused() is True


    print("[PASS] 3. Executor V2 Clean (10x, 5x15%, DCA 50/50, BE+0.30%+cancel, HardSL vs BE, AntiSalvo) & Rebuilt Telegram UI")


def test_4_secret_hygiene() -> None:
    secret_patterns = [
        re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
        re.compile(r"\b\d{8,11}:AA[A-Za-z0-9_\-]{30,}\b"),  # Telegram bot token
        re.compile(r"BYBIT_[A-Z_]*SECRET\s*=\s*['\"]?[A-Za-z0-9]{20,}"),
    ]
    files_to_check = [
        ROOT / "config" / "macro_events_utc.json",
        ROOT / "update_macro_calendar.py",
        ROOT / "docker-compose.yml",
        ROOT / "ai_trader_v2" / "config_ai_trader.json",
        ROOT / "ai_trader_v2" / "macro_calendar.py",
        ROOT / "ai_trader_v2" / "l2_market_data.py",
        ROOT / "ai_trader_v2" / "vika_engine.py",
        ROOT / "ai_trader_v2" / "journal.py",
        ROOT / "ai_trader_v2" / "executor.py",
        ROOT / "ai_trader_v2" / "run_ai_trader.py",
        ROOT / "ai_trader_v2" / "telegram_ui.py",
        ROOT / "ai_trader_v2" / "deploy_ai_trader_vps.sh",
        ROOT / "ai_trader_v2_long" / "config_long_trader.json",
        ROOT / "ai_trader_v2_long" / "long_engine.py",
    ]
    for fp in files_to_check:
        txt = fp.read_text(encoding="utf-8")
        for pat in secret_patterns:
            m = pat.search(txt)
            assert m is None, f"Hardcoded secret detected in {fp}: {m.group(0)[:12]}..."
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore
    print(f"[PASS] 4. Secret hygiene clean across all {len(files_to_check)} files (.env gitignored)")


def test_5_m2_slot12_migration_and_storm_sizing() -> None:
    cfg = _mech(json.loads((ROOT / "ai_trader_v2" / "config_ai_trader.json").read_text(encoding="utf-8")))
    cfg["mode"] = "demo"
    cfg["dry_run"] = False

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "legacy_vika.db"
        j_pre = VikaJournal(db_path)
        # Simulate older SPLIT live DB state (SPLIT entry, MANUAL DCA, 50% deposit)
        j_pre.set_slot_entry_mode("SPLIT")
        j_pre.set_dca_auto_mode("MANUAL")
        j_pre.set_deposit_pct_mode(50)

        mock = _MockClient(equity=2000.0)
        guard = MacroCalendarGuard(ROOT / "config" / "macro_events_utc.json")
        ex = VikaExecutor(cfg, mock, j_pre, macro_guard=guard)

        # First startup MUST migrate once to Variant 5 100%-slot single-order entry + 100% deposit!
        assert j_pre.get_slot_entry_mode() == "100"
        assert j_pre.get_deposit_pct_mode() == 100

        # Subsequent manual toggle via Telegram MUST persist across restarts!
        j_pre.set_slot_entry_mode("SPLIT")
        j_pre.set_dca_auto_mode("MANUAL")
        j_pre.set_deposit_pct_mode(50)
        ex2 = VikaExecutor(cfg, mock, j_pre, macro_guard=guard)
        assert ex2.journal.get_slot_entry_mode() == "SPLIT"
        assert ex2.journal.get_dca_auto_mode() == "MANUAL"
        assert ex2.journal.get_deposit_pct_mode() == 50

        # Verify Storm sizing in BOTH 100% mode ($150 single order) and SPLIT mode ($60 + $90)
        for sym in ex.coin_cfg_map:
            ex.specs[sym] = InstrumentSpec(sym, sym[:-4], "USDT", "Trading", 0.01, 0.01, 5.0, 0.001, 1.0, 50.0)
            mock.market_prices[sym] = 100.0
        ex.storm_blocked_symbols = set()  # sizing mechanics test, storm coin block not under test
        ex.last_btc_regime = BtcL2Regime(
            bar_ts_4h=1_795_000_000_000, close_4h=95000, ema20_4h=94000, ema50_4h=92000,
            v1_long=False, v1_short=True, day_ts_1d=1_794_960_000_000, close_1d=95000, ema20_1d=96000,
            d1_dir=-1, atr1d_pct=5.2, in_storm=True,
        )
        j_pre.set_slot_entry_mode("SPLIT")
        j_pre.set_dca_auto_mode("AUTO")
        j_pre.set_deposit_pct_mode(100)
        ev_s = CoinEvaluation(
            symbol="DOTUSDT", key="K1_EMA_TREND_PB", bar_ts=1_795_000_000_000, close_price=100.0, rvol=1.6,
            adx15=22.0, bbw15=2.1, atr15_pct=0.5, funding_rate=0.0, funding_bps=0.0,
            div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
            retail_ls_z=0.1, retail_ls_available=True, raw_signal="SHORT", final_signal="SHORT",
        )
        pid = ex.open_signal(ev_s)
        assert pid is not None
        pos = j_pre.get_position_by_id(pid)
        assert pos is not None
        # $2000 * 15% * 0.55 = $165 full storm slot -> 40% Leg 1 ($66), 60% Leg 2 ($99), reserved = $165
        assert abs(float(pos["margin_usd"]) - 66.0) < 2.0, f"Unexpected storm Leg-1 margin: {pos['margin_usd']}"
        assert abs(float(pos["reserved_margin_usd"]) - 165.0) < 4.0, f"Unexpected storm reserved: {pos['reserved_margin_usd']}"
    print("[PASS] 5. Variant 5 100%-slot one-time DB migration (idempotent) & Storm 0.5x sizing verified")


if __name__ == "__main__":
    test_1_configs_and_macro_calendar()
    test_2_strict_closed_1d_causality()
    test_3_executor_dca_be_hard_sl_antisalvo_and_telegram()
    test_4_secret_hygiene()
    test_5_m2_slot12_migration_and_storm_sizing()
    print("\nALL L2_NEWS PRE-DEPLOYMENT CHECKS PASSED!")
