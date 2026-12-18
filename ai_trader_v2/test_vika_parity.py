"""
Offline Parity & Unit Verification Suite for Vika Hybrid V2 Clean (`ai_trader_v2/`).

Verifies:
  1. Bit-for-bit signal & filter parity with optional research module when present.
  2. VikaJournal SQLite persistence, 10x Isolated / 15% sizing (50/50 DCA), closed-bar BE (+1.00% -> +0.30%), and max_same_key=2.
  3. Startup stale (>45m) entry Limit order cleanup while preserving active Leg-2 DCA & reduceOnly TP orders.
  4. Market IOC entry + atomic server-side Market SL (positionIdx=0) + resting reduceOnly Limit Maker TP & Leg-2 DCA Limit.
  5. Direction mode guard (`only_short` blocks LONG, allows SHORT) & K7 candle-color requirement.
"""

from __future__ import annotations

import importlib.util
import json
import sys as _sys
_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from tests._mech import mech as _mech
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_trader_v2.executor import VikaExecutor
from ai_trader_v2.journal import VikaJournal
from ai_trader_v2.telegram_ui import VikaTelegramUI
from ai_trader_v2.vika_engine import CoinEvaluation, M15_MS, evaluate_coin
from bot.bybit_client import BybitClient, InstrumentSpec, fmt_num


def _load_research_module():
    path = ROOT / "data" / "cache" / "analyze_vika_65stops_2m_15m.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("vika_research", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parity_with_research() -> None:
    mod = _load_research_module()
    if mod is None:
        print("[SKIP] Research reference script not present in data/cache/; skipping parity check.")
        return

    with open(ROOT / "ai_trader_v2" / "config_ai_trader.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
        cfg = _mech(cfg)
    filters_cfg = dict(cfg["filters"])
    filters_cfg["allowed_directions"] = "long_short"
    filters_cfg["k7_require_candle_dir"] = False
    filters_cfg["n2_atr15_pct_max"] = 1.50
    filters_cfg["max_atr15_pct_long"] = 1.50
    filters_cfg["max_coin_dist4h_ema50_pct_short"] = 0.0
    filters_cfg["disabled_keys"] = []

    test_cases = [
        ("BNBUSDT", "K6_VWAP_RECLAIM"),
        ("SUIUSDT", "K8_SUPERTREND_BO"),
        ("XRPUSDT", "K1_EMA_TREND_PB"),
    ]
    min_slope4 = float(filters_cfg.get("t4_min_4h_ema50_slope_pct", 0.15))
    cache_dir = ROOT / "data" / "cache" / "tv_top100_65d"
    for sym, key in test_cases:
        p15 = cache_dir / f"{sym}_15m.csv.gz"
        p1h = cache_dir / f"{sym}_1h.csv.gz"
        p4h = cache_dir / f"{sym}_4h.csv.gz"
        if not (p15.exists() and p1h.exists() and p4h.exists()):
            continue

        df15 = pd.read_csv(p15, compression="gzip").drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        df1h = pd.read_csv(p1h, compression="gzip").drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        df4h = pd.read_csv(p4h, compression="gzip").drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

        tl = df15["timestamp"].to_numpy(np.int64)
        rd = mod.load_vika_coin(sym, 0.0003, tl)
        sl_arr, ss_arr = rd["sigs"][key]
        n = len(tl)
        sig_idxs = [i for i in range(n - 1500, n - 5) if sl_arr[i] or ss_arr[i]]
        sample_idxs = sig_idxs[-6:] + [n - 10, n - 50]
        for idx in sample_idxs:
            bar_ts = int(tl[idx])
            now_ms = bar_ts + M15_MS + 1000
            df15_win = df15[df15["timestamp"] <= bar_ts].tail(320).reset_index(drop=True)
            df1h_win = df1h[df1h["timestamp"] <= bar_ts].tail(240).reset_index(drop=True)
            df4h_win = df4h[df4h["timestamp"] <= bar_ts].tail(240).reset_index(drop=True)
            fr_val = float(rd["fr_last_bps"][idx]) / 10000.0
            ev = evaluate_coin(sym, key, df15_win, df1h_win, df4h_win, fr_val, now_ms, filters_cfg)
            assert ev.bar_ts == bar_ts
            exp_adx = float(rd["adx15"][idx])
            exp_bbw = float(rd["bbw15"][idx])
            exp_atr_pct = float(rd["atr15_pct"][idx])
            exp_slope4 = float(rd["slope4h"][idx])
            exp_sig = "LONG" if sl_arr[idx] else ("SHORT" if ss_arr[idx] else None)
            exp_n2_block = (exp_adx >= 40.0) or (exp_bbw >= 6.5) or (exp_atr_pct >= 1.50)
            exp_final = exp_sig
            if exp_final is not None and exp_n2_block:
                exp_final = None
            if exp_final == "LONG" and float(rd["fr_last_bps"][idx]) >= 1.5:
                exp_final = None
            if exp_final == "SHORT" and float(rd["fr_last_bps"][idx]) <= -1.5:
                exp_final = None
            if exp_final == "LONG" and exp_slope4 <= min_slope4:
                exp_final = None
            if exp_final == "SHORT" and (-exp_slope4) <= min_slope4:
                exp_final = None
            assert ev.final_signal == exp_final


def test_journal_executor_and_telegram() -> None:
    with open(ROOT / "ai_trader_v2" / "config_ai_trader.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
        cfg = _mech(cfg)
    cfg["mode"] = "paper"
    cfg["dry_run"] = True
    cfg["allowed_directions"] = "long_short"
    cfg["dca"] = dict(cfg["dca"], default_slot_entry_mode="SPLIT")

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test_vika.db"
        journal = VikaJournal(db_path)
        client = BybitClient(mode="paper", cache_dir=tmp)
        sent_msgs = []
        executor = VikaExecutor(cfg, client, journal, notifier=sent_msgs.append)

        for sym in executor.coin_cfg_map:
            executor.specs[sym] = InstrumentSpec(
                symbol=sym, base_coin=sym.replace("USDT", ""), quote_coin="USDT",
                status="Trading", min_order_qty=0.01, qty_step=0.01,
                min_notional=5.0, tick_size=0.0001, min_leverage=1.0, max_leverage=50.0,
            )

        ev = CoinEvaluation(
            symbol="DOTUSDT", key="K1_EMA_TREND_PB", bar_ts=1_760_000_000_000,
            close_price=5.0000, rvol=1.4, adx15=24.5, bbw15=2.1, atr15_pct=0.45,
            funding_rate=0.00005, funding_bps=0.50,
            div4h_bear_strong=False, div4h_bull_strong=False,
            n2_blocked=False, n7_blocked_long=False, n7_blocked_short=False,
            raw_signal="SHORT", final_signal="SHORT", block_reason=None,
        )

        # Paper wallet=2000, 15% slot=$300 -> 50% Leg-1=$150, 50% Leg-2=$150, reserved=$300
        pos_id = executor.open_signal(ev)
        assert pos_id is not None
        active = journal.get_active_positions()
        assert len(active) == 1
        assert abs(active[0]["margin_usd"] - 150.0) < 2.0
        assert abs(active[0]["reserved_margin_usd"] - 300.0) < 3.0
        assert abs(active[0]["tp_price"] - 4.8000) < 1e-4  # SHORT -4.0% (H2.3)
        assert len(sent_msgs) == 1 and "ВХОД |" in sent_msgs[0]

        # Closed-bar BE trigger (+1.0% -> <= 4.9500 moves SL to 4.9850 and cancels DCA)
        executor.check_breakeven_on_closed_bar("DOTUSDT", ev.bar_ts + M15_MS, 4.9400)
        active = journal.get_active_positions()
        assert active[0]["be_active"] == 1 and active[0]["dca_status"] == "CANCELLED_BE"
        assert len(sent_msgs) == 2 and "БЕЗУБЫТОК" in sent_msgs[1]

        # Test max_same_key = 2 across bars: 2nd K1 opens, 3rd K1 is blocked, K6 opens freely
        ev_k1_2 = CoinEvaluation(
            symbol="SOLUSDT", key="K1_EMA_TREND_PB", bar_ts=1_760_000_000_000 + M15_MS,
            close_price=150.0, rvol=1.3, adx15=22.0, bbw15=2.5, atr15_pct=0.50,
            funding_rate=0.0, funding_bps=0.0, slope4h_pct=-0.45,
            div4h_bear_strong=False, div4h_bull_strong=False,
            n2_blocked=False, n7_blocked_long=False, n7_blocked_short=False,
            raw_signal="SHORT", final_signal="SHORT", block_reason=None,
        )
        ev_k1_3 = CoinEvaluation(
            symbol="WLDUSDT", key="K1_EMA_TREND_PB", bar_ts=1_760_000_000_000 + M15_MS,
            close_price=2.1000, rvol=1.2, adx15=21.0, bbw15=2.2, atr15_pct=0.50,
            funding_rate=0.0, funding_bps=0.0, slope4h_pct=-0.45,
            div4h_bear_strong=False, div4h_bull_strong=False,
            n2_blocked=False, n7_blocked_long=False, n7_blocked_short=False,
            raw_signal="SHORT", final_signal="SHORT", block_reason=None,
        )
        ev_k6 = CoinEvaluation(
            symbol="LTCUSDT", key="K6_VWAP_RECLAIM", bar_ts=1_760_000_000_000 + M15_MS,
            close_price=80.0, rvol=1.5, adx15=23.0, bbw15=2.8, atr15_pct=0.55,
            funding_rate=0.0, funding_bps=0.0, slope4h_pct=-0.55,
            div4h_bear_strong=False, div4h_bull_strong=False,
            n2_blocked=False, n7_blocked_long=False, n7_blocked_short=False,
            raw_signal="SHORT", final_signal="SHORT", block_reason=None,
        )
        assert executor.open_signal(ev_k1_2) is not None
        assert executor.open_signal(ev_k1_3) is None, "max_same_key=2 failed to block 3rd K1 trade"
        assert executor.open_signal(ev_k6) is not None, "K6_VWAP_RECLAIM should open despite K1 at cap"

        tg = VikaTelegramUI(cfg, executor, journal, get_latest_evals=lambda: {"DOTUSDT": ev, "LTCUSDT": ev_k6})
        lev_st = executor.ensure_margin_and_leverage()
        assert len(lev_st) == 29  # 27 unique symbols across 17L + 18S + 2 own-rules-only coins (AVAX, ETC; FIL/XLM/XMR/LTC/AAVE are in the pool)
        assert "Vika Hybrid" in tg.format_startup_welcome(lev_st)
        assert "Vika Hybrid | Bybit" in tg.format_status()
        assert "ОТКРЫТЫЕ ПОЗИЦИИ | Vika Hybrid" in tg.format_open_positions()
        assert "ПОРТФЕЛЬ All-Thick-18 (17L + 18S)" in tg.format_portfolio()

        panic_res = executor.panic_close_all()
        assert "PANIC CLOSE ВЫПОЛНЕН" in panic_res
        assert journal.is_paused() is True
        assert len(journal.get_active_positions()) == 0


def test_startup_stale_entry_order_cleanup_preserves_dca_and_tpsl() -> None:
    """Startup guard cancels >45m untracked opening Limit, preserves <45m Limit, active DCA & all TP/SL."""
    with open(ROOT / "ai_trader_v2" / "config_ai_trader.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
        cfg = _mech(cfg)
    cfg["mode"] = "demo"
    cfg["dry_run"] = False

    class MockBybitClient:
        has_credentials = True

        def __init__(self) -> None:
            self.positions: list = []
            self.open_orders: list = []
            self.cancelled_calls: list = []

        def get_positions(self, symbol=None):
            if symbol:
                return [p for p in self.positions if p["symbol"] == symbol]
            return list(self.positions)

        def get_open_orders(self, symbol=None):
            if symbol:
                return [o for o in self.open_orders if o["symbol"] == symbol]
            return list(self.open_orders)

        def cancel_order(self, symbol: str, order_id: str) -> bool:
            self.cancelled_calls.append((symbol, order_id))
            self.open_orders = [o for o in self.open_orders if o["orderId"] != order_id]
            return True

        def get_wallet_balance(self, coin: str = "USDT"):
            return {"equity": 2000.0, "available": 2000.0}

    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "ttl_test.db")
        mock = MockBybitClient()
        ex = VikaExecutor(cfg, mock, journal)  # type: ignore[arg-type]
        now_ms = int(time.time() * 1000)

        # Active position with a 2-hour-old Leg-2 DCA limit -> MUST NEVER be cancelled by stale cleanup!
        journal.add_position(
            symbol="DOTUSDT", side="SHORT", key_name="K1_EMA_TREND_PB", status="OPEN",
            order_id="MKT-1", entry_price=5.0, qty=300.0, margin_usd=150.0, reserved_margin_usd=300.0,
            leverage=10, tp_price=4.925, sl_price=5.20, be_trigger_price=4.95, be_lock_price=4.985,
            entry_bar_ts=now_ms - 8 * M15_MS, expire_ts=0, filters={},
            dca_order_id="ACTIVE-DCA-2H", dca_price=5.075, dca_qty=295.0, dca_margin_usd=150.0, dca_status="PENDING",
        )
        mock.open_orders = [
            {"orderId": "ACTIVE-DCA-2H", "symbol": "DOTUSDT", "orderType": "Limit", "side": "Sell",
             "price": "5.075", "reduceOnly": False, "stopOrderType": "", "createdTime": str(now_ms - 120 * 60_000)},
            {"orderId": "STALE-60M", "symbol": "LTCUSDT", "orderType": "Limit", "side": "Buy",
             "price": "40.0", "reduceOnly": False, "stopOrderType": "", "createdTime": str(now_ms - 60 * 60_000)},
            {"orderId": "FRESH-15M", "symbol": "NEARUSDT", "orderType": "Limit", "side": "Buy",
             "price": "2.7", "reduceOnly": False, "stopOrderType": "", "createdTime": str(now_ms - 15 * 60_000)},
            {"orderId": "OLD-TPSL", "symbol": "BNBUSDT", "orderType": "Limit", "side": "Buy",
             "price": "532.44", "reduceOnly": True, "stopOrderType": "TakeProfit", "createdTime": str(now_ms - 300 * 60_000)},
        ]
        cancelled = ex.cleanup_stale_entry_orders()
        assert len(cancelled) == 1 and "LTCUSDT" in cancelled[0]
        assert mock.cancelled_calls == [("LTCUSDT", "STALE-60M")]
        remaining_ids = {o["orderId"] for o in mock.open_orders}
        assert remaining_ids == {"ACTIVE-DCA-2H", "FRESH-15M", "OLD-TPSL"}


def test_market_entry_dca_and_limit_maker_tp() -> None:
    """Verify Market IOC entry (positionIdx=0) + atomic Market SL + Limit Maker TP + tagged Leg-2 DCA Limit."""
    with open(ROOT / "ai_trader_v2" / "config_ai_trader.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
        cfg = _mech(cfg)
    assert cfg["entry_order_type"] == "Market"
    assert cfg["tp_order_type"] == "Limit"
    cfg["mode"] = "demo"
    cfg["dry_run"] = False
    cfg["allowed_directions"] = "long_short"

    class MockPriv:
        def __init__(self, parent) -> None:
            self.parent = parent

        def place_order(self, **kwargs):
            self.parent.place_order_calls.append(kwargs)
            oid = f"ORD-{len(self.parent.place_order_calls)}"
            if kwargs["orderType"] == "Market":
                self.parent.positions = [{
                    "symbol": kwargs["symbol"],
                    "side": kwargs["side"],
                    "size": kwargs["qty"],
                    "avgPrice": "0.1802",
                    "stopLoss": kwargs["stopLoss"],
                    "takeProfit": "0",
                }]
            else:
                self.parent.open_orders.append({
                    "orderId": oid, "symbol": kwargs["symbol"], "side": kwargs["side"],
                    "orderType": "Limit", "reduceOnly": kwargs.get("reduceOnly", False),
                    "stopOrderType": "", "qty": str(kwargs["qty"]), "price": str(kwargs["price"]),
                    "orderLinkId": kwargs.get("orderLinkId", ""),
                })
            return {"retCode": 0, "result": {"orderId": oid}}

    class MockClient:
        has_credentials = True

        def __init__(self) -> None:
            self.place_order_calls: list = []
            self.limit_tp_calls: list = []
            self.sl_calls: list = []
            self.cancelled_calls: list = []
            self.positions: list = []
            self.open_orders: list = []
            self._priv = MockPriv(self)

        def _require_private(self):
            return self._priv

        def get_wallet_balance(self, coin: str = "USDT"):
            return {"equity": 2000.0, "available": 2000.0}

        def get_positions(self, symbol=None):
            if symbol:
                return [p for p in self.positions if p["symbol"] == symbol]
            return list(self.positions)

        def get_open_orders(self, symbol=None):
            if symbol:
                return [o for o in self.open_orders if o["symbol"] == symbol]
            return list(self.open_orders)

        def set_trading_stop(self, symbol: str, stop_loss: float, position_idx: int = 0):
            self.sl_calls.append((symbol, stop_loss))
            for p in self.positions:
                if p["symbol"] == symbol:
                    p["stopLoss"] = str(stop_loss)
            return {}

        def place_limit_tp_order(self, symbol: str, side: str, qty: float, price: float):
            self.limit_tp_calls.append((symbol, side, qty, price))
            oid = f"TP-{len(self.limit_tp_calls)}"
            self.open_orders.append({
                "orderId": oid, "symbol": symbol, "side": side,
                "orderType": "Limit", "reduceOnly": True, "stopOrderType": "",
                "qty": str(qty), "price": str(price),
            })
            return {"orderId": oid}

        def cancel_order(self, symbol: str, order_id: str) -> bool:
            self.cancelled_calls.append((symbol, order_id))
            self.open_orders = [o for o in self.open_orders if o["orderId"] != order_id]
            return True

    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "mkt_test.db")
        mock = MockClient()
        sent = []
        ex = VikaExecutor(cfg, mock, journal, notifier=sent.append)  # type: ignore[arg-type]
        journal.set_slot_entry_mode("SPLIT")
        ex.specs["DOGEUSDT"] = InstrumentSpec(
            symbol="DOGEUSDT", base_coin="DOGE", quote_coin="USDT",
            status="Trading", min_order_qty=1.0, qty_step=1.0,
            min_notional=5.0, tick_size=0.0001, min_leverage=1.0, max_leverage=50.0,
        )

        ev = CoinEvaluation(
            symbol="DOGEUSDT", key="T11_HL_PIVOT_BREAK", bar_ts=1_760_000_000_000,
            close_price=0.1800, rvol=1.6, adx15=24.0, bbw15=2.5, atr15_pct=0.55,
            funding_rate=0.00004, funding_bps=0.40, slope4h_pct=0.55,
            div4h_bear_strong=False, div4h_bull_strong=False,
            n2_blocked=False, n7_blocked_long=False, n7_blocked_short=False,
            raw_signal="LONG", final_signal="LONG", block_reason=None,
        )
        pos_id = ex.open_signal(ev)
        assert pos_id is not None
        assert len(mock.place_order_calls) == 2  # Leg-1 Market + Leg-2 Limit DCA
        po_mkt = mock.place_order_calls[0]
        po_dca = mock.place_order_calls[1]
        assert po_mkt["orderType"] == "Market" and po_mkt["timeInForce"] == "IOC" and po_mkt["positionIdx"] == 0
        assert float(po_mkt["stopLoss"]) > 0 and "takeProfit" not in po_mkt
        assert po_dca["orderType"] == "Limit" and po_dca["positionIdx"] == 0 and str(po_dca["orderLinkId"]).startswith("vika-dca-")
        # Resting Limit Maker TP placed from actual avgPrice 0.1802 (+4.0% = 0.1874)
        assert len(mock.limit_tp_calls) == 1
        assert mock.limit_tp_calls[0][1] == "Sell"
        assert abs(mock.limit_tp_calls[0][3] - 0.1874) < 1e-6

        # If Limit Maker TP disappears during sync -> automatically restored (keep DCA order intact)
        mock.open_orders = [o for o in mock.open_orders if not o.get("reduceOnly")]
        ex.sync_with_exchange()
        assert len(mock.limit_tp_calls) == 2


def test_only_short_override_and_fmt_num() -> None:
    """Verify allowed_directions=only_short blocks LONG, allows SHORT, and fmt_num handles micro/large values."""
    with open(ROOT / "ai_trader_v2" / "config_ai_trader.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
        cfg = _mech(cfg)
    assert cfg["mode"] == "mainnet"
    assert cfg["dca"]["default_slot_entry_mode"] == "100"
    assert cfg["filters"]["min_adx15"] == 18.0 and cfg["filters"]["min_rvol_long"] == 1.1
    assert cfg["allowed_directions"] == "long_short"
    assert cfg["filters"]["k7_require_candle_dir"] is True

    cfg_paper = dict(cfg)
    cfg_paper["mode"] = "paper"
    cfg_paper["dry_run"] = True
    cfg_paper["allowed_directions"] = "only_short"
    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "dir_test.db")
        client = BybitClient(mode="paper", cache_dir=tmp)
        ex = VikaExecutor(cfg_paper, client, journal)
        ex.specs["XLMUSDT"] = InstrumentSpec(
            symbol="XLMUSDT", base_coin="XLM", quote_coin="USDT",
            status="Trading", min_order_qty=1.0, qty_step=1.0,
            min_notional=5.0, tick_size=0.0001, min_leverage=1.0, max_leverage=50.0,
        )
        ev_l = CoinEvaluation(
            symbol="XLMUSDT", key="K7_SFP_LIQ_SWEEP", bar_ts=1_760_000_000_000,
            close_price=0.1000, rvol=1.5, adx15=20.0, bbw15=2.0, atr15_pct=0.50,
            funding_rate=0.0, funding_bps=0.0, slope4h_pct=0.40,
            div4h_bear_strong=False, div4h_bull_strong=False,
            n2_blocked=False, n7_blocked_long=False, n7_blocked_short=False,
            raw_signal="LONG", final_signal="LONG", block_reason=None,
        )
        assert ex.open_signal(ev_l) is None, "only_short mode must block LONG in executor"

        ev_s = CoinEvaluation(
            symbol="XLMUSDT", key="K7_SFP_LIQ_SWEEP", bar_ts=1_760_000_000_000,
            close_price=0.1000, rvol=1.5, adx15=20.0, bbw15=2.0, atr15_pct=0.50,
            funding_rate=0.0, funding_bps=0.0, slope4h_pct=-0.40,
            div4h_bear_strong=False, div4h_bull_strong=False,
            n2_blocked=False, n7_blocked_long=False, n7_blocked_short=False,
            raw_signal="SHORT", final_signal="SHORT", block_reason=None,
        )
        assert ex.open_signal(ev_s) is not None, "only_short mode must allow SHORT in executor"

        assert fmt_num(783500.0) == "783500"
        assert fmt_num(0.002586) == "0.002586"
        assert fmt_num(0.00009) == "0.00009"


if __name__ == "__main__":
    test_parity_with_research()
    test_journal_executor_and_telegram()
    test_startup_stale_entry_order_cleanup_preserves_dca_and_tpsl()
    test_market_entry_dca_and_limit_maker_tp()
    test_only_short_override_and_fmt_num()
    print("\nALL VIKA HYBRID PARITY & UNIT TESTS PASSED!")
