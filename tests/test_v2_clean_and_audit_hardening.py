"""
Comprehensive Regression Suite for V2 Clean (Variant 1: 10x / 15% / 8.0% Daily Stop)
and All 6 Production Execution & Sync Hardening Fixes.
"""

from __future__ import annotations

import json
from tests._mech import mech as _mech
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_trader_v2.executor import VikaExecutor
from ai_trader_v2.journal import VikaJournal, resolve_mode_db_path
from ai_trader_v2.l2_market_data import BtcL2Regime
from ai_trader_v2.telegram_ui import VikaTelegramUI
from ai_trader_v2.vika_engine import CoinEvaluation, DAY_MS, H1_MS, H4_MS, M15_MS, evaluate_coin
from ai_trader_v2_long.long_engine import BtcRegimeState, evaluate_long_coin
from bot.bybit_client import InstrumentSpec

COLS = ["timestamp", "open", "high", "low", "close", "volume", "turnover"]


def _load_cfg() -> Dict[str, Any]:
    cfg = _mech(json.loads((ROOT / "ai_trader_v2" / "config_ai_trader.json").read_text(encoding="utf-8")))
    cfg["mode"] = "demo"
    cfg["dry_run"] = False
    cfg["closed_pnl_retry_sleep_sec"] = 0.01
    return cfg


def _regime(in_storm: bool = False, allow_l: bool = False, allow_s: bool = True) -> BtcL2Regime:
    now_ms = 1_795_000_000_000
    return BtcL2Regime(
        bar_ts_4h=now_ms,
        close_4h=95000.0,
        ema20_4h=96000.0 if allow_s else 94000.0,
        ema50_4h=98000.0 if allow_s else 92000.0,
        v1_long=allow_l,
        v1_short=allow_s,
        day_ts_1d=now_ms - DAY_MS,
        close_1d=95000.0,
        ema20_1d=97000.0 if allow_s else 93000.0,
        d1_dir=-1 if allow_s else 1,
        atr1d_pct=5.2 if in_storm else 2.5,
        in_storm=in_storm,
        btc_1h_up=allow_l,
    )


class _HardeningPriv:
    def __init__(self, parent: "_HardeningClient") -> None:
        self.parent = parent

    def switch_position_mode(self, **kwargs):
        return self.parent.pos_mode_resp

    def set_margin_mode(self, **kwargs):
        return self.parent.uta_margin_resp

    def get_account_info(self):
        return self.parent.acct_info_resp

    def switch_margin_mode(self, **kwargs):
        return self.parent.sym_margin_resp

    def set_auto_add_margin(self, **kwargs):
        self.parent.auto_add_calls.append(kwargs)
        return {"retCode": 0}

    def place_order(self, **kwargs):
        self.parent.place_calls.append(kwargs)
        if self.parent.fail_market_order and kwargs.get("orderType") == "Market":
            return {"retCode": 110007, "retMsg": "ab not enough for new order"}
        oid = f"ORD-{len(self.parent.place_calls)}"
        sym = kwargs["symbol"]
        if kwargs["orderType"] == "Market":
            px = self.parent.market_prices.get(sym, 100.0)
            prev = self.parent.positions.get(sym)
            prev_sz = float(prev.get("size") or 0.0) if prev else 0.0
            new_sz = prev_sz + float(kwargs["qty"])
            self.parent.positions[sym] = {
                "symbol": sym,
                "side": kwargs["side"],
                "size": str(new_sz),
                "avgPrice": str(px),
                "markPrice": str(px),
                "liqPrice": str(self.parent.liq_prices.get(sym, 0.0)),
                "stopLoss": str(kwargs.get("stopLoss") or (prev.get("stopLoss") if prev else "0") or "0"),
                "takeProfit": "0",
                "unrealisedPnl": "0",
            }
        else:
            self.parent.open_orders[oid] = {
                "orderId": oid,
                "orderLinkId": str(kwargs.get("orderLinkId", "")),
                "symbol": sym,
                "side": kwargs["side"],
                "orderType": "Limit",
                "qty": str(kwargs["qty"]),
                "leavesQty": str(kwargs["qty"]),
                "cumExecQty": "0",
                "price": str(kwargs["price"]),
                "reduceOnly": bool(kwargs.get("reduceOnly", False)),
                "stopOrderType": "",
                "createdTime": str(int(time.time() * 1000)),
            }
        return {"retCode": 0, "result": {"orderId": oid}}


class _HardeningClient:
    has_credentials = True
    public_base_url = "https://api.bybit.com"

    def __init__(self, wallet_balance: float = 2000.0, equity: Optional[float] = None) -> None:
        self.wallet_balance = wallet_balance
        self.equity = wallet_balance if equity is None else equity
        self.market_prices: Dict[str, float] = {}
        self.liq_prices: Dict[str, float] = {}
        self.positions: Dict[str, Dict[str, Any]] = {}
        self.open_orders: Dict[str, Dict[str, Any]] = {}
        self.closed_pnl_queue: Dict[str, List[List[Dict[str, Any]]]] = {}
        self.closed_pnl_static: Dict[str, List[Dict[str, Any]]] = {}
        self.place_calls: List[Dict[str, Any]] = []
        self.cancel_calls: List[tuple] = []
        self.sl_calls: List[tuple] = []
        self.lev_calls: Dict[str, int] = {}
        self.auto_add_calls: List[Dict[str, Any]] = []
        self.fail_cancel_times: Dict[str, int] = {}
        self.fail_market_order: bool = False
        self.pos_mode_resp: Dict[str, Any] = {"retCode": 0}
        self.uta_margin_resp: Dict[str, Any] = {"retCode": 0}
        self.acct_info_resp: Dict[str, Any] = {"retCode": 0, "result": {"marginMode": "ISOLATED_MARGIN"}}
        self.sym_margin_resp: Dict[str, Any] = {"retCode": 0}
        self._priv = _HardeningPriv(self)

    def _require_private(self):
        return self._priv

    def set_leverage(self, symbol: str, leverage: int):
        self.lev_calls[symbol] = int(leverage)

    def get_wallet_balance(self, coin: str = "USDT"):
        return {
            "wallet_balance": self.wallet_balance,
            "total_equity": self.equity,
            "equity": self.equity,
            "available": self.equity,
        }

    def get_positions(self, symbol: Optional[str] = None):
        if symbol:
            return [self.positions[symbol]] if symbol in self.positions else []
        return list(self.positions.values())

    def get_open_orders(self, symbol: Optional[str] = None):
        vals = list(self.open_orders.values())
        return [o for o in vals if o["symbol"] == symbol] if symbol else vals

    def set_trading_stop(self, symbol: str, stop_loss: float, position_idx: int = 0):
        self.sl_calls.append((symbol, stop_loss))
        if symbol in self.positions:
            self.positions[symbol]["stopLoss"] = str(stop_loss)
        return {}

    def place_limit_tp_order(self, symbol: str, side: str, qty: float, price: float):
        oid = f"TP-{len(self.open_orders) + 1}"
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

    def cancel_order(self, symbol: str, order_id: str) -> bool:
        rem_fails = self.fail_cancel_times.get(order_id, 0)
        if rem_fails > 0:
            self.fail_cancel_times[order_id] = rem_fails - 1
            raise RuntimeError("502 Bad Gateway")
        self.cancel_calls.append((symbol, order_id))
        self.open_orders.pop(order_id, None)
        return True

    def get_closed_pnl(self, symbol: str, start_ms: int = 0, limit: int = 50):
        q = self.closed_pnl_queue.get(symbol)
        if q:
            return q.pop(0)
        return self.closed_pnl_static.get(symbol, [])


def _attach_specs(ex: VikaExecutor, custom_max_lev: Optional[Dict[str, float]] = None) -> None:
    max_map = custom_max_lev or {}
    for sym in ex.coin_cfg_map:
        ex.specs[sym] = InstrumentSpec(
            sym, sym[:-4], "USDT", "Trading", 0.01, 0.01, 5.0, 0.01, 1.0, float(max_map.get(sym, 50.0))
        )


def test_v2_clean_filters_directional_atr_disabled_keys_and_q4_split() -> None:
    """Verify V2 Clean: directional ATR15% (0.85L / 0.65S), disabled_keys, Q4 LONG off / Q4 SHORT on."""
    now_ms = int(pd.Timestamp("2026-09-15 14:00:00", tz="UTC").timestamp() * 1000)
    # Build 120 15m bars + 80 1H + 80 4H bars in clean uptrend for LONG tests
    rows_4h = [[now_ms - (80 - k) * H4_MS, 95 + k * 0.1, 95.3 + k * 0.1, 94.8 + k * 0.1, 95.1 + k * 0.1, 1000.0, 1e5] for k in range(80)]
    rows_1h = [[now_ms - (80 - k) * H1_MS, 100 + k * 0.04, 100.2 + k * 0.04, 99.9 + k * 0.04, 100.1 + k * 0.04, 500.0, 5e4] for k in range(80)]
    rows_15 = []
    px = 103.0
    for k in range(120):
        ts = now_ms - (120 - k) * M15_MS
        if k < 117:
            px += 0.01
            rows_15.append([ts, px - 0.01, px + 0.15, px - 0.15, px, 100.0, 1e4])
        elif k == 117:
            rows_15.append([ts, px, px + 0.1, px - 0.6, px - 0.5, 120.0, 1.2e4])
        elif k == 118:
            rows_15.append([ts, px - 0.5, px - 0.4, px - 1.1, px - 1.0, 120.0, 1.2e4])
        else:
            # Q4 LONG hammer + MACD turn candidate
            rows_15.append([ts, px - 0.9, px + 0.1, px - 1.5, px + 0.05, 300.0, 3e4])

    df15 = pd.DataFrame(rows_15, columns=COLS)
    df1h = pd.DataFrame(rows_1h, columns=COLS)
    df4h = pd.DataFrame(rows_4h, columns=COLS)
    eval_now = int(df15["timestamp"].iloc[-1]) + M15_MS + 1000
    btc_reg = BtcRegimeState(int(df4h["timestamp"].iloc[-1]), 100000.0, 99000.0, 96000.0, True, 4.1)

    cfg = _load_cfg()
    f_long = {
        "btc_4h_up_switch": True,
        "btc_1d_ema20_lock": True,
        "retail_ls_enabled": False,
        "skip_utc_hours": [8, 9, 10, 11],
        "max_coin_dist4h_ema50_pct": 10.0,
        "min_atr15_pct": 0.10,
        "max_atr15_pct": 0.85,
        "disabled_keys": cfg["filters"]["disabled_keys"],
        "q4_idle_fill": cfg["q4_idle_fill"],
    }
    # Q4 LONG is blocked when q4_idle_fill.long_enabled == False
    q4_off = dict(cfg["q4_idle_fill"], long_enabled=False)
    f_long_q4_off = dict(f_long, q4_idle_fill=q4_off)
    ev_ql = evaluate_long_coin(
        "BNBUSDT", "Q4_QUIET_SWING_TRAP", df15, df1h, df4h, btc_reg, 0.0, eval_now, f_long_q4_off,
        btc_1d_up=True, btc_1h_up=True, q4_cfg=q4_off, tier=2,
    )
    if ev_ql.raw_signal == "LONG":
        assert ev_ql.final_signal is None
        assert "Q4_LONG_DISABLED" in (ev_ql.block_reason or "")

    # Disabled key T13_MACD_HIST_TURN is always blocked even if raw fires
    f_dis = dict(f_long, max_atr15_pct=5.0)
    ev_t13 = evaluate_long_coin(
        "ETHUSDT", "T13_MACD_HIST_TURN", df15, df1h, df4h, btc_reg, 0.0, eval_now, f_dis,
        btc_1d_up=True, btc_1h_up=True, tier=1,
    )
    assert ev_t13.final_signal is None

    # Executor also blocks Q4 LONG when long_enabled=False while allowing Q4 SHORT!
    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "q4_dir.db")
        mock = _HardeningClient(wallet_balance=2000.0)
        cfg_q4_off = dict(cfg, q4_idle_fill=q4_off)
        ex = VikaExecutor(cfg_q4_off, mock, journal)
        _attach_specs(ex)
        mock.market_prices["BNBUSDT"] = 600.0
        ex.last_btc_regime = _regime(allow_l=True, allow_s=False)
        q4_l_ev = CoinEvaluation(
            symbol="BNBUSDT", key="Q4_QUIET_SWING_TRAP", bar_ts=now_ms, close_price=600.0, rvol=2.0,
            adx15=20.0, bbw15=2.0, atr15_pct=0.3, funding_rate=0.0, funding_bps=0.0,
            div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=0.5,
            raw_signal="LONG", final_signal="LONG", tier=2,
        )
        assert ex.open_signal(q4_l_ev) is None, "Q4 LONG must be blocked when long_enabled=false!"

        ex.last_btc_regime = _regime(allow_l=False, allow_s=True)
        q4_s_ev = CoinEvaluation(
            symbol="BNBUSDT", key="Q4_QUIET_SWING_TRAP", bar_ts=now_ms + M15_MS, close_price=600.0, rvol=2.0,
            adx15=20.0, bbw15=2.0, atr15_pct=0.3, funding_rate=0.0, funding_bps=0.0,
            div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.5,
            raw_signal="SHORT", final_signal="SHORT", tier=2,
        )
        assert ex.open_signal(q4_s_ev) is not None, "Q4 SHORT on BNBUSDT must remain active!"


def test_bug1_cross_margin_fail_closed_max_leverage_and_liq_guard() -> None:
    """BUG-1: Fail-closed when account remains in Cross Margin, cap per-symbol maxLeverage, clamp SL vs liqPrice."""
    cfg = _load_cfg()
    sent: List[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "bug1.db")
        mock = _HardeningClient(wallet_balance=2000.0)
        # Simulate UTA account stuck in REGULAR_MARGIN (Cross) where both UTA and symbol switch fail
        mock.uta_margin_resp = {"retCode": 110082, "retMsg": "open orders exist"}
        mock.acct_info_resp = {"retCode": 0, "result": {"marginMode": "REGULAR_MARGIN"}}
        mock.sym_margin_resp = {"retCode": 100028, "retMsg": "Unified account is forbidden"}

        ex = VikaExecutor(cfg, mock, journal, notifier=sent.append)
        _attach_specs(ex, custom_max_lev={"PUMPFUNUSDT": 5.0})
        mock.market_prices["DOTUSDT"] = 100.0
        mock.market_prices["PUMPFUNUSDT"] = 10.0
        ex.last_btc_regime = _regime(allow_s=True)

        res = ex.ensure_margin_and_leverage()
        assert ex.margin_mode_verified is False
        assert all(v.startswith("ERR") for v in res.values())

        # Trade opening MUST fail-closed and alert Telegram!
        ev_dot = CoinEvaluation(
            symbol="DOTUSDT", key="K1_EMA_TREND_PB", bar_ts=1_795_000_000_000, close_price=100.0, rvol=1.5,
            adx15=20.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
            div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
            raw_signal="SHORT", final_signal="SHORT",
        )
        assert ex.open_signal(ev_dot) is None
        assert len(mock.place_calls) == 0
        assert any("НЕ АКТИВНА ИЗОЛИРОВАННАЯ МАРЖА" in m for m in sent)

        # Once UTA account reports ISOLATED_MARGIN, verify per-symbol maxLeverage cap (PUMPFUNUSDT -> 5x, others -> 10x)
        mock.uta_margin_resp = {"retCode": 0}
        mock.acct_info_resp = {"retCode": 0, "result": {"marginMode": "ISOLATED_MARGIN"}}
        res_ok = ex.ensure_margin_and_leverage()
        assert ex.margin_mode_verified is True
        assert res_ok["PUMPFUNUSDT"] == "OK (5x Isolated)"
        assert res_ok["DOTUSDT"] == "OK (10x Isolated)"
        assert mock.lev_calls["PUMPFUNUSDT"] == 5

        # Verify live liqPrice SL clamp: if exchange reports tight SHORT liqPrice=103.50 vs raw SL=104.00 -> clamped inside 103.50!
        mock.liq_prices["DOTUSDT"] = 103.50
        pid = ex.open_signal(ev_dot)
        assert pid is not None
        pos = journal.get_position_by_id(pid)
        assert pos is not None and float(pos["sl_price"]) < 103.50


def test_bug2_and_bug3_orphan_dca_elimination() -> None:
    """
    BUG-2 & BUG-3:
      - Confirmed OPEN position closed < 30s after entry cancels Leg-2 DCA immediately (never skipped by 30s grace!).
      - Transient cancel_order failure queues into SQLite pending_cancels and drains on next sync.
      - Untracked orphan `vika-dca-*` limit order is swept automatically.
    """
    cfg = _load_cfg()
    cfg["entry_confirm_grace_ms"] = 30_000  # production 30s grace window ENABLED!
    sent: List[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "bug23.db")
        mock = _HardeningClient(wallet_balance=2000.0)
        mock.market_prices["DOTUSDT"] = 100.0
        ex = VikaExecutor(cfg, mock, journal, notifier=sent.append)
        journal.set_slot_entry_mode("SPLIT")
        _attach_specs(ex)
        ex.last_btc_regime = _regime(allow_s=True)

        ev = CoinEvaluation(
            symbol="DOTUSDT", key="K1_EMA_TREND_PB", bar_ts=1_795_000_000_000, close_price=100.0, rvol=1.6,
            adx15=20.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
            div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
            raw_signal="SHORT", final_signal="SHORT",
        )
        pid = ex.open_signal(ev)
        assert pid is not None
        pos = journal.get_position_by_id(pid)
        assert pos is not None and pos["status"] == "OPEN"
        dca_oid = str(pos["dca_order_id"])
        assert dca_oid in mock.open_orders

        # Simulate fast TP exit 2 seconds after entry AND transient 502 error on all 3 immediate cancel attempts
        mock.positions.pop("DOTUSDT")
        mock.closed_pnl_static["DOTUSDT"] = [{"updatedTime": str(int(time.time() * 1000)), "closedPnl": "22.5", "avgExitPrice": "98.5"}]
        mock.fail_cancel_times[dca_oid] = 3  # fail all 3 immediate retries

        ex.sync_with_exchange()
        # Position MUST be closed immediately despite age < 30s, AND failed DCA cancel MUST be persisted in SQLite!
        pos_closed = journal.get_position_by_id(pid)
        assert pos_closed is not None and pos_closed["status"] == "CLOSED" and pos_closed["exit_reason"] == "TP"
        pend = journal.get_pending_cancels()
        assert len(pend) == 1 and pend[0]["order_id"] == dca_oid

        # Also plant a stray orphan "vika-dca-999" order on XRPUSDT (no active DB position)
        mock.open_orders["ORPHAN-DCA-999"] = {
            "orderId": "ORPHAN-DCA-999",
            "orderLinkId": "vika-dca-999-1795000000",
            "symbol": "XRPUSDT",
            "side": "Sell",
            "orderType": "Limit",
            "qty": "50",
            "price": "2.05",
            "reduceOnly": False,
            "stopOrderType": "",
        }

        # Next sync cycle (502 resolved): drains pending_cancels AND sweeps ORPHAN-DCA-999!
        ex.sync_with_exchange()
        assert journal.get_pending_cancels() == []
        assert dca_oid not in mock.open_orders
        assert "ORPHAN-DCA-999" not in mock.open_orders


def test_bug4_delayed_closed_pnl_retries_and_deferred_sync_missing_upgrade() -> None:
    """BUG-4: Delayed Bybit closedPnl (>1 cycle lag) upgrades SYNC_MISSING -> HARD_SL and triggers AC 6h + Probation."""
    cfg = _load_cfg()
    cfg["entry_confirm_grace_ms"] = 0
    cfg["closed_pnl_retry_attempts"] = 2
    cfg["closed_pnl_retry_sleep_sec"] = 0.0
    cfg["sync_missing_retry_base_ms"] = 0
    sent: List[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "bug4.db")
        mock = _HardeningClient(wallet_balance=2000.0)
        mock.market_prices["SOLUSDT"] = 100.0
        ex = VikaExecutor(cfg, mock, journal, notifier=sent.append)
        _attach_specs(ex)
        ex.last_btc_regime = _regime(allow_s=True)

        ev = CoinEvaluation(
            symbol="SOLUSDT", key="K1_EMA_TREND_PB", bar_ts=1_795_000_000_000, close_price=100.0, rvol=1.6,
            adx15=20.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
            div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
            raw_signal="SHORT", final_signal="SHORT",
        )
        pid = ex.open_signal(ev)
        assert pid is not None

        # Cycle 1: position disappears on Hard SL, but Bybit closedPnl lags across all attempts -> SYNC_MISSING
        mock.positions.pop("SOLUSDT")
        mock.closed_pnl_queue["SOLUSDT"] = [[], [], []]  # empty during Cycle 1
        ex.sync_with_exchange()

        p_mid = journal.get_position_by_id(pid)
        assert p_mid is not None and p_mid["exit_reason"] == "SYNC_MISSING"
        assert journal.get_ac_pause_until_ms("SHORT") == 0

        # Cycle 2 (20s later): Bybit closedPnl finally settles with -$62.0 Hard SL!
        mock.closed_pnl_static["SOLUSDT"] = [
            {"updatedTime": str(int(time.time() * 1000)), "closedPnl": "-62.0", "avgExitPrice": "104.0", "closedSize": "15"}
        ]
        ex.sync_with_exchange()

        p_after = journal.get_position_by_id(pid)
        assert p_after is not None and p_after["exit_reason"] == "HARD_SL"
        assert abs(float(p_after["pnl_usd"]) - (-62.0)) < 0.01
        assert journal.get_ac_pause_until_ms("SHORT") > int(time.time() * 1000), "Deferred Hard SL MUST activate AC 6h!"
        stats = journal.get_total_realized_stats()
        assert stats["sl"] == 1 and abs(stats["pnl_usd"] - (-62.0)) < 0.01
        assert any("ДОСВЕРКА BYBIT (SYNC_MISSING → HARD_SL)" in m for m in sent)


def test_bug5_manual_dca_enforces_100pct_block_storm_cap_and_reserve_limit() -> None:
    """BUG-5: trigger_manual_dca rejects 100%-slot entries, Storm $2,500 cap, and >85% account reserve."""
    cfg = _load_cfg()
    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "bug5.db")
        mock = _HardeningClient(wallet_balance=1000.0)
        ex = VikaExecutor(cfg, mock, journal)
        _attach_specs(ex)

        now_ms = int(time.time() * 1000)
        # 1) 100% slot entry -> manual DCA must be rejected!
        p_100 = journal.add_position(
            symbol="DOTUSDT", side="SHORT", key_name="K1_EMA_TREND_PB", status="OPEN",
            order_id="M1", entry_price=100.0, qty=15.0, margin_usd=150.0, reserved_margin_usd=150.0,
            leverage=10, tp_price=98.5, sl_price=104.0, be_trigger_price=99.0, be_lock_price=99.7,
            entry_bar_ts=now_ms, expire_ts=0, filters={"slot_entry_mode": "100"},
        )
        ok_100, msg_100 = ex.trigger_manual_dca(p_100)
        assert ok_100 is False and "100% слота" in msg_100
        journal.mark_closed(p_100, 100.0, "TP", 0.0, 0.0)

        # 2) Storm position already at $2,500 cap -> manual DCA must be rejected!
        mock.wallet_balance = 50_000.0
        mock.equity = 50_000.0
        mock.positions["SOLUSDT"] = {"symbol": "SOLUSDT", "side": "Sell", "size": "250", "avgPrice": "100.0", "markPrice": "100.0", "stopLoss": "105.0"}
        p_storm = journal.add_position(
            symbol="SOLUSDT", side="SHORT", key_name="K1_EMA_TREND_PB", status="OPEN",
            order_id="M2", entry_price=100.0, qty=250.0, margin_usd=2500.0, reserved_margin_usd=2500.0,
            leverage=10, tp_price=98.4, sl_price=105.0, be_trigger_price=99.0, be_lock_price=99.7,
            entry_bar_ts=now_ms, expire_ts=0, filters={"slot_entry_mode": "SPLIT"}, in_storm=True,
        )
        ok_st, msg_st = ex.trigger_manual_dca(p_storm)
        assert ok_st is False and "2,500" in msg_st
        journal.mark_closed(p_storm, 100.0, "TP", 0.0, 0.0)

        # 3) Account already at 80% reserved ($800 / $1000) -> manual +$150 DCA would hit 95% > 85% -> rejected!
        mock.wallet_balance = 1000.0
        mock.equity = 1000.0
        journal.add_position(
            symbol="ETHUSDT", side="SHORT", key_name="N1_EMA20_RECLAIM_S", status="OPEN",
            order_id="M3", entry_price=2000.0, qty=3.5, margin_usd=700.0, reserved_margin_usd=700.0,
            leverage=10, tp_price=1970.0, sl_price=2080.0, be_trigger_price=1980.0, be_lock_price=1994.0,
            entry_bar_ts=now_ms, expire_ts=0, filters={"slot_entry_mode": "SPLIT"},
        )
        mock.positions["ADAUSDT"] = {"symbol": "ADAUSDT", "side": "Sell", "size": "10", "avgPrice": "100.0", "markPrice": "100.0", "stopLoss": "104.0"}
        p_res = journal.add_position(
            symbol="ADAUSDT", side="SHORT", key_name="K8_SUPERTREND_BO", status="OPEN",
            order_id="M4", entry_price=100.0, qty=10.0, margin_usd=100.0, reserved_margin_usd=100.0,
            leverage=10, tp_price=98.5, sl_price=104.0, be_trigger_price=99.0, be_lock_price=99.7,
            entry_bar_ts=now_ms, expire_ts=0, filters={"slot_entry_mode": "SPLIT"}, dca_qty=10.0, dca_price=101.5,
        )
        ok_res, msg_res = ex.trigger_manual_dca(p_res)
        assert ok_res is False and "85%" in msg_res


def test_bug6_paused_banner_low_margin_alert_daily_stop_8pct_and_db_mode_guard() -> None:
    """BUG-6: Startup PAUSED banner, <$10 margin alert, -8.0% UTC daily stop, and demo/mainnet DB isolation."""
    # 1. DB mode isolation: mainnet auto-suffix + refusal to mix demo & mainnet on same DB file
    assert resolve_mode_db_path("data/ai_trader_v2/vika_trades.db", "demo").name == "vika_trades.db"
    assert resolve_mode_db_path("data/ai_trader_v2/vika_trades.db", "mainnet").name == "vika_trades_mainnet.db"

    with tempfile.TemporaryDirectory() as tmp:
        shared_db = Path(tmp) / "custom.db"
        j_demo = VikaJournal(shared_db)
        j_demo.ensure_db_mode("demo")
        with pytest.raises(RuntimeError, match="mode mismatch"):
            j_demo.ensure_db_mode("mainnet")

        # 2. Startup welcome prominently warns when paused == True
        cfg = _load_cfg()
        sent: List[str] = []
        mock = _HardeningClient(wallet_balance=100.0)
        ex = VikaExecutor(cfg, mock, j_demo, notifier=sent.append)
        _attach_specs(ex)
        ex.storm_blocked_symbols = set()  # sizing mechanics test, storm coin block not under test
        ex.last_btc_regime = _regime(allow_s=True, in_storm=True)
        j_demo.set_paused(True)
        tg = VikaTelegramUI(cfg, ex, j_demo, get_latest_evals=lambda: {})
        welcome_paused = tg.format_startup_welcome({"DOTUSDT": "OK (10x Isolated)"})
        assert "БОТ НА ПАУЗЕ — НОВЫЕ ВХОДЫ ЗАБЛОКИРОВАНЫ" in welcome_paused

        # 3. Unpause, set 50% deposit in Storm on $100 wallet -> $100 * 15% * 0.5 * 0.5 = $3.75 < $10 -> alerts Telegram!
        j_demo.set_paused(False)
        j_demo.set_deposit_pct_mode(50)
        ev = CoinEvaluation(
            symbol="DOTUSDT", key="K1_EMA_TREND_PB", bar_ts=1_795_000_000_000, close_price=10.0, rvol=1.6,
            adx15=20.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
            div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
            raw_signal="SHORT", final_signal="SHORT",
        )
        assert ex.open_signal(ev) is None
        assert any("МАРЖА СЛОТА МЕНЬШЕ $10" in m for m in sent)

        # 4. Daily Loss Limit 8.0%: start equity $1,000 -> drop to $915 (-8.5%) -> halts entries & notifies Telegram!
        sent.clear()
        j_daily = VikaJournal(Path(tmp) / "daily8.db")
        mock_d = _HardeningClient(wallet_balance=1000.0, equity=1000.0)
        ex_d = VikaExecutor(cfg, mock_d, j_daily, notifier=sent.append)
        _attach_specs(ex_d)
        ex_d.last_btc_regime = _regime(allow_s=True, in_storm=False)
        ds0 = ex_d.check_daily_stop()
        assert ds0["halted"] is False

        # Live daily stop 8%: -7.5% must NOT halt, -8.5% must halt.
        mock_d.equity = 925.0
        mock_d.wallet_balance = 925.0
        assert ex_d.check_daily_stop()["halted"] is False
        mock_d.equity = 915.0  # -8.5% <= -8.0%
        mock_d.wallet_balance = 915.0
        assert ex_d.open_signal(ev) is None
        assert any("ДНЕВНОЙ СТОП -8.0% UTC АКТИВИРОВАН" in m for m in sent)


def test_variant5_adx15_rvol_100pct_slot_and_warsaw_dst_news_filter() -> None:
    """
    Verify Variant 5 production package:
      1. Mainnet config + default 100% single-order slot entry (no Leg-2 DCA, full 15% margin in 1 Market IOC + SL).
      2. TA Filters: LONG RVOL >= 1.1 and ADX15 >= 18.0 on Tier-1 LONG & SHORT (Q4 Tier-2 SHORT unaffected).
      3. Europe/Warsaw (CET/CEST) news calendar across winter, March US->EU DST gap, summer, and Nov EU->US DST gap,
         with exact [T - 60m, T + 45m) pause start & return-to-work notifications.
    """
    from datetime import datetime, timezone
    from ai_trader_v2.macro_calendar import WARSAW_TZ, MacroCalendarGuard
    import update_macro_calendar

    raw_cfg = _mech(json.loads((ROOT / "ai_trader_v2" / "config_ai_trader.json").read_text(encoding="utf-8")))
    assert raw_cfg["mode"] == "mainnet"
    assert raw_cfg["dca"]["default_slot_entry_mode"] == "100"
    assert raw_cfg["filters"]["min_adx15"] == 18.0
    assert raw_cfg["filters"]["min_rvol_long"] == 1.1

    # 1. Default 100%-slot single-order execution ($2,000 * 15% = $300 single Market order, 0 DCA orders)
    cfg = _load_cfg()
    sent: List[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "var5.db")
        mock = _HardeningClient(wallet_balance=2000.0)
        mock.market_prices["DOTUSDT"] = 100.0
        guard = MacroCalendarGuard(ROOT / "config" / "macro_events_utc.json")
        ex = VikaExecutor(cfg, mock, journal, notifier=sent.append, macro_guard=guard)
        _attach_specs(ex)
        ex.last_btc_regime = _regime(allow_s=True)
        assert journal.get_slot_entry_mode() == "100"

        # Outside macro blackout (2026-12-08 15:00 CET)
        ts_open = int(datetime(2026, 12, 8, 13, 45, tzinfo=timezone.utc).timestamp() * 1000)
        ev = CoinEvaluation(
            symbol="DOTUSDT", key="K1_EMA_TREND_PB", bar_ts=ts_open, close_price=100.0, rvol=1.6,
            adx15=24.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
            div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
            raw_signal="SHORT", final_signal="SHORT",
        )
        pid = ex.open_signal(ev)
        assert pid is not None
        pos = journal.get_position_by_id(pid)
        assert pos is not None
        assert abs(float(pos["margin_usd"]) - 300.0) < 2.0  # $2000 * 15%
        assert abs(float(pos["reserved_margin_usd"]) - 300.0) < 2.0
        assert pos["dca_status"] == "NONE" and pos["dca_order_id"] == ""
        mkt_orders = [c for c in mock.place_calls if c.get("orderType") == "Market"]
        dca_orders = [c for c in mock.place_calls if c.get("orderType") == "Limit" and not c.get("reduceOnly")]
        assert len(mkt_orders) == 1 and len(dca_orders) == 0

        tg = VikaTelegramUI(cfg, ex, journal, get_latest_evals=lambda: {})
        assert tg._positions_inline_keyboard() is None, "100%-slot position must not show manual Leg-2 DCA button"

        # 2. Polish (Europe/Warsaw) winter/summer & US/EU DST-gap calendar verification
        # Case A (Winter CET +01:00): FOMC 2026-12-09 20:00 CET -> pause [19:00:00 CET, 20:45:00 CET)
        assert guard.evaluate(datetime(2026, 12, 9, 18, 59, 59, tzinfo=WARSAW_TZ)).in_blackout is False
        st_w = guard.evaluate(datetime(2026, 12, 9, 19, 0, 0, tzinfo=WARSAW_TZ))
        assert st_w.in_blackout is True and "20:45 CET" in st_w.short_label
        assert guard.evaluate(datetime(2026, 12, 9, 20, 44, 59, tzinfo=WARSAW_TZ)).in_blackout is True
        assert guard.evaluate(datetime(2026, 12, 9, 20, 45, 0, tzinfo=WARSAW_TZ)).in_blackout is False

        # Case B (March US->EU DST gap: US on EDT, Poland still on CET!): FOMC 2027-03-17 14:00 EDT == 19:00 CET!
        assert guard.evaluate(datetime(2027, 3, 17, 17, 59, 59, tzinfo=WARSAW_TZ)).in_blackout is False
        st_mar = guard.evaluate(datetime(2027, 3, 17, 18, 0, 0, tzinfo=WARSAW_TZ))
        assert st_mar.in_blackout is True and "19:45 CET" in st_mar.short_label
        assert guard.evaluate(datetime(2027, 3, 17, 19, 45, 0, tzinfo=WARSAW_TZ)).in_blackout is False

        # Case C (Summer CEST +02:00): NFP 2027-04-02 08:30 EDT == 14:30 CEST!
        assert guard.evaluate(datetime(2027, 4, 2, 13, 29, 59, tzinfo=WARSAW_TZ)).in_blackout is False
        st_sum = guard.evaluate(datetime(2027, 4, 2, 13, 30, 0, tzinfo=WARSAW_TZ))
        assert st_sum.in_blackout is True and "15:15 CEST" in st_sum.short_label
        assert guard.evaluate(datetime(2027, 4, 2, 15, 15, 0, tzinfo=WARSAW_TZ)).in_blackout is False

        # Case D (November EU->US DST gap: Poland back on CET, US still on EDT!): NFP 2027-11-05 08:30 EDT == 13:30 CET!
        assert guard.evaluate(datetime(2027, 11, 5, 12, 29, 59, tzinfo=WARSAW_TZ)).in_blackout is False
        st_nov = guard.evaluate(datetime(2027, 11, 5, 12, 30, 0, tzinfo=WARSAW_TZ))
        assert st_nov.in_blackout is True and "14:15 CET" in st_nov.short_label
        assert guard.evaluate(datetime(2027, 11, 5, 14, 15, 0, tzinfo=WARSAW_TZ)).in_blackout is False

        # Verify pause start AND return-to-work Telegram notifications in Polish time
        sent.clear()
        ex.check_macro_calendar(notify_events=True, now_utc=datetime(2027, 4, 2, 13, 30, 0, tzinfo=WARSAW_TZ))
        assert any("МАКРО-ПАУЗА [NFP]" in m and "14:30 CEST" in m and "15:15 CEST" in m for m in sent)
        ex.check_macro_calendar(notify_events=True, now_utc=datetime(2027, 4, 2, 15, 15, 0, tzinfo=WARSAW_TZ))
        assert any("МАКРО-ПАУЗА ЗАВЕРШЕНА [NFP]" in m and "15:15 CEST" in m for m in sent)

        # Verify mismatch between warsaw and utc in JSON raises ValueError
        with pytest.raises(ValueError):
            update_macro_calendar.validate_calendar_payload(
                {
                    "events": [
                        {"type": "CPI", "title": "Shifted", "warsaw": "2027-04-13T15:30:00+02:00", "utc": "2027-04-13T12:30:00Z"}
                    ]
                },
                now_utc=datetime(2027, 1, 1, tzinfo=timezone.utc),
            )

    # 3. Verify Variant 5 LONG RVOL >= 1.1 & ADX15 >= 18.0 filters in long_engine & vika_engine
    now_ms = int(pd.Timestamp("2026-09-15 14:00:00", tz="UTC").timestamp() * 1000)
    rows_4h = [[now_ms - (80 - k) * H4_MS, 90 + k * 0.15, 90.4 + k * 0.15, 89.8 + k * 0.15, 90.2 + k * 0.15, 1000.0, 1e5] for k in range(80)]
    rows_1h = [[now_ms - (80 - k) * H1_MS, 98 + k * 0.05, 98.3 + k * 0.05, 97.9 + k * 0.05, 98.2 + k * 0.05, 500.0, 5e4] for k in range(80)]
    # Choppy low-ADX 15m series triggering T1_BB_BOUNCE with low volume on last bar
    rows_15 = []
    for k in range(119):
        ts = now_ms - (120 - k) * M15_MS
        p = 102.0 + (0.25 if k % 2 == 0 else -0.25)
        rows_15.append([ts, p, p + 0.30, p - 0.30, p, 100.0, 1e4])
    # Last bar dips below lower BB (101.20) and closes green (102.30 > 102.25 prev close), volume=102 (RVOL ~1.02 < 1.1) and ADX15 < 18
    rows_15.append([now_ms - M15_MS, 101.40, 102.35, 101.20, 102.30, 102.0, 1e4])
    df15 = pd.DataFrame(rows_15, columns=COLS)
    df1h = pd.DataFrame(rows_1h, columns=COLS)
    df4h = pd.DataFrame(rows_4h, columns=COLS)
    eval_now = int(df15["timestamp"].iloc[-1]) + M15_MS + 1000
    btc_reg = BtcRegimeState(int(df4h["timestamp"].iloc[-1]), 100000.0, 99000.0, 96000.0, True, 4.1)

    ev_l_pass = evaluate_long_coin(
        "WLDUSDT", "T1_BB_BOUNCE", df15, df1h, df4h, btc_reg, 0.0, eval_now,
        {"btc_4h_up_switch": True, "skip_utc_hours": [], "min_rvol_long": 0.0, "min_adx15": 0.0},
    )
    assert ev_l_pass.raw_signal == "LONG" and ev_l_pass.final_signal == "LONG"

    ev_l_blk = evaluate_long_coin(
        "WLDUSDT", "T1_BB_BOUNCE", df15, df1h, df4h, btc_reg, 0.0, eval_now,
        {"btc_4h_up_switch": True, "skip_utc_hours": [], "min_rvol_long": 1.1, "min_adx15": 18.0},
    )
    assert ev_l_blk.raw_signal == "LONG"
    assert ev_l_blk.final_signal is None
    assert "LOW_RVOL" in (ev_l_blk.block_reason or "") and "LOW_ADX15" in (ev_l_blk.block_reason or "")


def test_variant5_telegram_ui_storm_slot_toggle_and_2step_lock_reset() -> None:
    """H2.3 Telegram UI: clean 100%-mode texts, Storm Slot 50%/100% toggle (persisted), and 2-step lock reset."""
    cfg = _load_cfg()
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "v5_ui.db"
        journal = VikaJournal(db_path)
        mock = _HardeningClient(wallet_balance=2000.0, equity=2000.0)
        mock.market_prices["DOTUSDT"] = 100.0
        mock.market_prices["SOLUSDT"] = 100.0
        ex = VikaExecutor(cfg, mock, journal)
        _attach_specs(ex)
        ex.storm_blocked_symbols = set()  # sizing mechanics test, storm coin block not under test
        ex.last_btc_regime = _regime(allow_l=True, allow_s=True, in_storm=True)

        tg = VikaTelegramUI(cfg, ex, journal, get_latest_evals=lambda: {})
        tg.chat_id = "12345"
        sent_msgs: List[Tuple[str, Any]] = []
        edited_msgs: List[Tuple[str, Any]] = []
        tg.send_message = lambda text, reply_markup=None, parse_mode="HTML", chat_id=None: (sent_msgs.append((text, reply_markup)) or True)
        tg.edit_message_text = lambda cid, mid, text, reply_markup=None, parse_mode="HTML": (edited_msgs.append((text, reply_markup)) or True)
        tg._answer_callback = lambda cid, text="": None

        # 1. H2.3 startup & /status texts: strictly 100% single-order, zero DCA / 2nd-leg mentions
        from ai_trader_v2.telegram_ui import BTN_POSITIONS
        assert BTN_POSITIONS == "📈 Позиции"
        welcome = tg.format_startup_welcome({"DOTUSDT": "OK (10x Isolated)"})
        status_txt = tg.format_status() + "\n" + tg.format_settings()  # static settings moved to ⚙️ Настройки
        pos_txt = tg.format_open_positions()
        for txt in (welcome, status_txt, pos_txt):
            assert "DCA" not in txt
            assert "2-е колено" not in txt
            assert "50/50" not in txt and "40/60" not in txt
        for txt in (welcome, status_txt):
            assert "100% одним ордером" in txt
            assert "ADX15 ≥ 18" in txt and "LONG RVOL ≥ 1.1" in txt
            assert "Europe/Warsaw" in txt
            assert "15%" in txt and "8.25%" in txt  # slot 15% / storm 15% x 0.55
            assert "Trail(15m)" in txt

        kb = tg._status_inline_keyboard()
        cb_ids = [btn["callback_data"] for row in kb["inline_keyboard"] for btn in row]
        assert {"toggle_deposit_pct", "toggle_storm_slot_pct", "show_settings", "reset_locks_prompt"} <= set(cb_ids)
        assert tg._positions_inline_keyboard() is None

        # 2. Storm Slot 50% (default 0.55x) -> $165 margin; toggle to 100% -> 1.0x = $300 margin + survives restart
        assert journal.get_storm_slot_pct_mode() == 50
        ev_dot = CoinEvaluation(
            symbol="DOTUSDT", key="K1_EMA_TREND_PB", bar_ts=1_795_000_000_000, close_price=100.0, rvol=1.6,
            adx15=22.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
            div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
            raw_signal="SHORT", final_signal="SHORT",
        )
        pid_50 = ex.open_signal(ev_dot)
        assert pid_50 is not None
        pos_50 = journal.get_position_by_id(pid_50)
        assert abs(float(pos_50["margin_usd"]) - 165.0) < 1.0
        assert abs(float(pos_50["sl_price"]) - 105.0) < 0.05  # Storm -5% SL preserved
        assert abs(float(pos_50["tp_price"]) - 95.5) < 0.05   # Storm +4.5% TP (H2.3)

        # Toggle Storm Slot via Telegram callback
        tg._handle_update({
            "callback_query": {
                "id": "cb1",
                "from": {"id": 12345},
                "message": {"chat": {"id": 12345}, "message_id": 10},
                "data": "toggle_storm_slot_pct",
            }
        })
        assert journal.get_storm_slot_pct_mode() == 100
        assert "Vika Hybrid" in edited_msgs[-1][0]  # status re-rendered after the toggle

        # Simulate restart: new journal & executor reading same SQLite DB
        journal2 = VikaJournal(db_path)
        assert journal2.get_storm_slot_pct_mode() == 100
        ex2 = VikaExecutor(cfg, mock, journal2)
        _attach_specs(ex2)
        ex2.storm_blocked_symbols = set()  # sizing mechanics test, storm coin block not under test
        ex2.last_btc_regime = _regime(allow_l=True, allow_s=True, in_storm=True)
        ev_sol = CoinEvaluation(
            symbol="SOLUSDT", key="K6_VWAP_RECLAIM", bar_ts=1_795_000_000_000, close_price=100.0, rvol=1.6,
            adx15=22.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
            div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
            raw_signal="SHORT", final_signal="SHORT",
        )
        pid_100 = ex2.open_signal(ev_sol)
        assert pid_100 is not None
        pos_100 = journal2.get_position_by_id(pid_100)
        assert abs(float(pos_100["margin_usd"]) - 300.0) < 1.0
        assert abs(float(pos_100["sl_price"]) - 105.0) < 0.05
        assert abs(float(pos_100["tp_price"]) - 96.625) < 0.05  # K6 = variant 7 TP 3% key: storm 4.5% x 0.75

        # 3. 2-step Lock Reset: set daily stop, AC 6h, Probation, cooldown, AntiSalvo; cancel -> intact; confirm -> cleared
        now_ms = int(time.time() * 1000)
        journal2.ensure_daily_state(2000.0)
        journal2.mark_daily_halted(True)
        journal2.set_ac_pause_until_ms("LONG", now_ms + 3_600_000)
        journal2.set_ac_pause_until_ms("SHORT", now_ms + 3_600_000)
        journal2.record_coin_hard_sl("ADAUSDT", now_ms, threshold=1, pause_days=14)
        journal2.set_cooldown_until_ms("ETHUSDT", now_ms + 1_800_000, side="SHORT")
        ex2._bar_entry_counts[(1_795_000_000_000, "SHORT")] = 2

        tg2 = VikaTelegramUI(cfg, ex2, journal2, get_latest_evals=lambda: {})
        tg2.chat_id = "12345"
        sent2: List[Tuple[str, Any]] = []
        edited2: List[Tuple[str, Any]] = []
        tg2.send_message = lambda text, reply_markup=None, parse_mode="HTML", chat_id=None: (sent2.append((text, reply_markup)) or True)
        tg2.edit_message_text = lambda cid, mid, text, reply_markup=None, parse_mode="HTML": (edited2.append((text, reply_markup)) or True)
        tg2._answer_callback = lambda cid, text="": None

        # Step 1: prompt does NOT clear locks yet
        tg2._handle_update({
            "callback_query": {"id": "cb2", "from": {"id": 12345}, "message": {"chat": {"id": 12345}, "message_id": 20}, "data": "reset_locks_prompt"}
        })
        assert journal2.ensure_daily_state(1800.0)["halted"] is True
        assert any("reset_locks_confirm" in str(m[1]) for m in sent2)

        # Cancel leaves all locks intact
        tg2._handle_update({
            "callback_query": {"id": "cb3", "from": {"id": 12345}, "message": {"chat": {"id": 12345}, "message_id": 21}, "data": "reset_locks_cancel"}
        })
        assert journal2.get_ac_pause_until_ms("LONG") > now_ms

        # Step 2: confirm clears all locks without touching open positions!
        open_before = len(journal2.get_active_positions())
        ex_pos_before = dict(mock.positions)
        tg2._handle_update({
            "callback_query": {"id": "cb4", "from": {"id": 12345}, "message": {"chat": {"id": 12345}, "message_id": 22}, "data": "reset_locks_confirm"}
        })
        assert journal2.ensure_daily_state(2000.0)["halted"] is False
        assert journal2.get_ac_pause_until_ms("LONG") == 0
        assert journal2.get_ac_pause_until_ms("SHORT") == 0
        assert journal2.get_coin_probation_until_ms("ADAUSDT") == 0
        assert journal2.get_cooldown_until_ms("ETHUSDT", "SHORT") == 0
        assert ex2._bar_entry_counts == {}
        assert len(journal2.get_active_positions()) == open_before
        assert mock.positions == ex_pos_before
        report_txt = edited2[-1][0]
        assert "Дневной стоп" in report_txt
        assert "LONG, SHORT" in report_txt
        assert "ADA" in report_txt
        assert "ETHUSDT_SHORT" in report_txt


def test_bybit_10006_rate_limit_retry_backoff() -> None:
    """Verify fetch_recent_klines & BybitClient._public_get retry retCode=10006 up to 3 times with 0.5/1.0/1.5s pauses."""
    from unittest.mock import MagicMock, patch
    from ai_trader_v2.run_ai_trader import fetch_recent_klines
    from bot.bybit_client import BybitClient

    def _mk_resp(payload: Dict[str, Any]) -> MagicMock:
        r = MagicMock()
        r.status_code = 200
        r.raise_for_status.return_value = None
        r.json.return_value = payload
        return r

    rate_err = {"retCode": 10006, "retMsg": "Too many visits. Exceeded the API Rate Limit."}
    ok_kline = {"retCode": 0, "result": {"list": [["1760000000000", "100", "101", "99", "100.5", "10", "1000"]]}}

    # 1. fetch_recent_klines succeeds on 4th attempt; retCode 10006 back-off is exponential 0.6/1.2/2.4s (+ jitter, patched to 0)
    fake_sess = MagicMock()
    fake_sess.get.side_effect = [_mk_resp(rate_err), _mk_resp(rate_err), _mk_resp(rate_err), _mk_resp(ok_kline)]
    sleeps: List[float] = []
    cli = BybitClient(mode="paper")
    with patch("ai_trader_v2.run_ai_trader._get_thread_session", return_value=fake_sess), patch(
        "ai_trader_v2.run_ai_trader.time.sleep", side_effect=sleeps.append
    ), patch("ai_trader_v2.run_ai_trader.random.uniform", return_value=0.0):
        df = fetch_recent_klines(cli, "DOTUSDT", "15", limit=10)
    assert len(df) == 1 and float(df["close"].iloc[0]) == 100.5
    # time.sleep is mocked, so the shared pacing back-off also "sleeps" the same delay once more: keep unique steps
    retry_sleeps = [round(x, 3) for x in sleeps if round(x, 3) in (0.6, 1.2, 2.4)]
    assert [x for i, x in enumerate(retry_sleeps) if i == 0 or x != retry_sleeps[i - 1]] == [0.6, 1.2, 2.4]
    assert fake_sess.get.call_count == 4

    # 2. BybitClient._public_get succeeds on 4th attempt (after 3 retries with 0.5, 1.0, 1.5s)
    fake_pub = MagicMock()
    fake_pub.get.side_effect = [_mk_resp(rate_err), _mk_resp(rate_err), _mk_resp(rate_err), _mk_resp({"retCode": 0, "result": {"ok": 1}})]
    sleeps2: List[float] = []
    with patch.object(cli, "_get_public_session", return_value=fake_pub), patch(
        "bot.bybit_client.time.sleep", side_effect=sleeps2.append
    ):
        res = cli._public_get("/v5/market/kline", params={"symbol": "DOTUSDT"})
    assert res == {"ok": 1}
    assert sleeps2 == [0.5, 1.0, 1.5]


def test_telegram_scan_report_and_bot_errors_buttons() -> None:
    """Verify 🔍 Отчёт по скану and 🩺 Ошибки бота menu buttons, 24h scan stats, top-5 candidates, and 24h error log."""
    import logging
    import re
    from ai_trader_v2.diagnostics import BotDiagnostics
    from ai_trader_v2.telegram_ui import BTN_BOT_ERRORS, BTN_SCAN_REPORT
    from ai_trader_v2_long.long_engine import LongCoinEvaluation

    cfg = _load_cfg()
    cfg["filters"] = dict(cfg["filters"], disabled_keys=[k for k in cfg["filters"]["disabled_keys"] if k != "K1_EMA_TREND_PB"])  # test uses K1 rows
    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "diag.db")
        mock = _HardeningClient(wallet_balance=2000.0, equity=2000.0)
        ex = VikaExecutor(cfg, mock, journal)
        _attach_specs(ex)
        ex.storm_blocked_symbols = set()  # sizing mechanics test, storm coin block not under test
        ex.last_btc_regime = _regime(allow_l=False, allow_s=True, in_storm=True)

        now_ms = int(time.time() * 1000)
        state_file = Path(tmp) / "diagnostics_state.json"
        diag = BotDiagnostics(started_at_ms=now_ms - 3_725_000, state_path=state_file)  # ~1h 2m uptime
        tg = VikaTelegramUI(cfg, ex, journal, get_latest_evals=lambda: {}, diagnostics=diag)
        tg.chat_id = "12345"
        sent: List[str] = []
        tg.send_message = lambda text, reply_markup=None, parse_mode="HTML", chat_id=None: (sent.append(text) or True)

        # 1. Verify both buttons exist in main menu keyboard & commands
        kb_texts = [b["text"] for row in tg.main_keyboard["keyboard"] for b in row]
        assert BTN_SCAN_REPORT in kb_texts and BTN_BOT_ERRORS in kb_texts
        cmd_names = [c["command"] for c in tg.bot_commands]
        assert "scan" in cmd_names and "errors" in cmd_names

        # 2. Populate scan diagnostics with raw signals blocked by ADX15, RVOL, Retail L/S, BTC, and Macro blackout
        s_evals = {
            "DOTUSDT": CoinEvaluation(
                symbol="DOTUSDT", key="K1_EMA_TREND_PB", bar_ts=now_ms, close_price=5.0, rvol=1.8,
                adx15=24.0, bbw15=2.1, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
                div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
                retail_ls_z=0.1, retail_ls_available=True, raw_signal="SHORT", final_signal="SHORT",
            ),
            "SOLUSDT": CoinEvaluation(
                symbol="SOLUSDT", key="K1_EMA_TREND_PB", bar_ts=now_ms, close_price=150.0, rvol=1.7,
                adx15=14.2, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
                div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
                retail_ls_z=0.2, retail_ls_available=True, raw_signal="SHORT", final_signal=None,
                block_reason="LOW_ADX15_14.2<18",
            ),
            "LTCUSDT": CoinEvaluation(
                symbol="LTCUSDT", key="K6_VWAP_RECLAIM", bar_ts=now_ms, close_price=80.0, rvol=1.5,
                adx15=22.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
                div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
                retail_ls_z=-1.65, retail_ls_available=True, raw_signal="SHORT", final_signal=None,
                block_reason="RETAIL_LS_z=-1.65",
            ),
        }
        l_evals = {
            "HBARUSDT": LongCoinEvaluation(
                symbol="HBARUSDT", key="T14_DONCHIAN_BO", bar_ts=now_ms, close_price=0.2, high_price=0.21,
                rvol=0.85, atr15_pct=0.4, h1_up=True, h4_up=True, dist4h_ema50_pct=1.0, btc_4h_up=False,
                utc_hour=14, adx15=21.0, retail_ls_z=0.3, retail_ls_available=True,
                raw_signal="LONG", final_signal=None, block_reason="BTC_4H_DOWN, LOW_RVOL_0.85<1.1",
            ),
            "ARBUSDT": LongCoinEvaluation(
                symbol="ARBUSDT", key="T9_LIQ_SWEEP_HAMMER", bar_ts=now_ms, close_price=1.0, high_price=1.02,
                rvol=1.2, atr15_pct=0.4, h1_up=True, h4_up=True, dist4h_ema50_pct=1.0, btc_4h_up=False,
                utc_hour=14, adx15=19.5, retail_ls_z=0.1, retail_ls_available=True,
                raw_signal=None, final_signal=None,
            ),
        }
        diag.record_scan(
            bar_ts_ms=now_ms,
            long_evals=l_evals,
            short_evals=s_evals,
            executor_skips={("DOTUSDT", "SHORT"): "MACRO_BLACKOUT"},
            cfg_filters=cfg["filters"],
            btc_allow_long=False,
            btc_allow_short=True,
            now_ms=now_ms,
        )

        # Trigger 🔍 Отчёт по скану via button text
        tg._handle_update({"message": {"chat": {"id": 12345}, "from": {"id": 12345}, "text": BTN_SCAN_REPORT}})
        scan_msg = sent[-1]
        assert "ОТЧЁТ ПО СКАНУ" in scan_msg
        assert "SHORT" in scan_msg and "ШТОРМ" in scan_msg and f"{ex.last_btc_regime.atr1d_pct:.2f}%" in scan_msg
        assert "Топ-5 ближайших к сделке" in scan_msg
        assert "DOT" in scan_msg and "макропауза" in scan_msg
        assert "SOL" in scan_msg and "ADX15 14.2 &lt; 18" in scan_msg
        assert "LTC" in scan_msg and "Retail L/S z=-1.65 &lt; -1.5" in scan_msg
        assert "HBAR" not in scan_msg  # long coin hidden while BTC mode forbids longs
        assert "Сводка за 24ч" in scan_msg

        # 3. External/manual position warnings MUST NOT count as errors or turn health red
        ex.stale_warnings = ["POS BTCUSDT Buy qty=0.01"]
        test_logger = logging.getLogger("test.vika.diag")
        handler = diag.attach_to_logger(test_logger)
        try:
            test_logger.warning("Pre-existing untracked exchange items found: ['POS BTCUSDT Buy qty=0.01']")
            tg._handle_update({"message": {"chat": {"id": 12345}, "from": {"id": 12345}, "text": BTN_BOT_ERRORS}})
            err_clean = sent[-1]
            assert "Всё чисто" in err_clean and "1ч 2м" in err_clean
            assert "Внешние позиции/ордера" in err_clean and "BTCUSDT" in err_clean

            # Now log real events and verify brief raw API/warning details appear
            test_logger.warning("Bybit retCode=10006 on kline SOLUSDT 15m (attempt 1/4); retrying in 0.5s")
            test_logger.warning("Telegram poll retry: ReadTimeout on network")
            test_logger.warning("In-bot macro calendar refresh failed (timeout) — keeping existing calendar untouched.")
            test_logger.error("Failed opening DOTUSDT SHORT: place_order error 110007")
        finally:
            test_logger.removeHandler(handler)

        tg._handle_update({"message": {"chat": {"id": 12345}, "from": {"id": 12345}, "text": BTN_BOT_ERRORS}})
        err_msg = sent[-1]
        assert "ОШИБКИ И ЗДОРОВЬЕ БОТА (24ч)" in err_msg
        assert "требующие внимания" in err_msg
        assert "API Bybit / retCode=10006: <code>1</code>" in err_msg
        assert "Выставление ордеров / стопов: <code>1</code>" in err_msg
        assert "Сеть / таймауты: <code>1</code>" in err_msg
        assert "Макрокалендарь: <code>1</code>" in err_msg
        assert "SOL" in err_msg and "справился автоповтором" in err_msg and "retCode=10006" in err_msg
        assert "DOT" in err_msg and "требуется внимание" in err_msg and "place_order error 110007" in err_msg

        # 4. Verify persistence across restart via diagnostics_state.json
        assert state_file.exists()
        diag_reloaded = BotDiagnostics(state_path=state_file)
        assert diag_reloaded.get_24h_scan_summary()["scans_count"] == 1
        assert diag_reloaded.get_24h_error_summary()["total"] == 4

        # 5. Verify macro_auto_refresh_enabled is disabled by default in config
        assert cfg.get("macro_auto_refresh_enabled") is False

        # Verify strict Telegram HTML safety & length < 4096
        for txt in (scan_msg, err_clean, err_msg):
            assert len(txt) < 4096
            cleaned = re.sub(r"</?(?:b|i|code|pre|u|s)>", "", txt)
            assert "<" not in cleaned and ">" not in cleaned


def test_missing_funding_rate_fails_closed_without_zero_fallback() -> None:
    """Missing/empty fundingRate from Bybit must never fall back to 0.0 and must skip entry (FUNDING_UNAVAILABLE)."""
    from bot.bybit_client import BybitClient

    client = BybitClient(mode="testnet")
    client._public_get = lambda path, params=None: {
        "list": [
            {"symbol": "EMPTYUSDT", "lastPrice": "10.0", "turnover24h": "1000000", "fundingRate": ""},
            {"symbol": "MISSINGUSDT", "lastPrice": "10.0", "turnover24h": "1000000"},
            {"symbol": "ZEROUSDT", "lastPrice": "10.0", "turnover24h": "1000000", "fundingRate": "0"},
            {"symbol": "REALUSDT", "lastPrice": "10.0", "turnover24h": "1000000", "fundingRate": "-0.0001"},
        ]
    }
    tickers = client.get_tickers()
    assert tickers["EMPTYUSDT"]["funding_rate"] is None
    assert tickers["EMPTYUSDT"]["funding_rate_available"] is False
    assert tickers["MISSINGUSDT"]["funding_rate"] is None
    assert tickers["MISSINGUSDT"]["funding_rate_available"] is False
    assert tickers["ZEROUSDT"]["funding_rate"] == 0.0
    assert tickers["ZEROUSDT"]["funding_rate_available"] is True
    assert abs(float(tickers["REALUSDT"]["funding_rate"]) - (-0.0001)) < 1e-12
    assert tickers["REALUSDT"]["funding_rate_available"] is True

    # Verify both evaluate_coin and evaluate_long_coin fail closed with FUNDING_UNAVAILABLE when funding_rate=None
    now_ms = int(pd.Timestamp("2026-09-15 14:00:00", tz="UTC").timestamp() * 1000)
    rows_4h = [[now_ms - (80 - k) * H4_MS, 90 + k * 0.15, 90.4 + k * 0.15, 89.8 + k * 0.15, 90.2 + k * 0.15, 1000.0, 1e5] for k in range(80)]
    rows_1h = [[now_ms - (80 - k) * H1_MS, 98 + k * 0.05, 98.3 + k * 0.05, 97.9 + k * 0.05, 98.2 + k * 0.05, 500.0, 5e4] for k in range(80)]
    rows_15 = []
    for k in range(119):
        ts = now_ms - (120 - k) * M15_MS
        p = 102.0 + (0.25 if k % 2 == 0 else -0.25)
        rows_15.append([ts, p, p + 0.30, p - 0.30, p, 100.0, 1e4])
    rows_15.append([now_ms - M15_MS, 101.40, 102.35, 101.20, 102.30, 200.0, 2e4])
    df15 = pd.DataFrame(rows_15, columns=COLS)
    df1h = pd.DataFrame(rows_1h, columns=COLS)
    df4h = pd.DataFrame(rows_4h, columns=COLS)
    eval_now = int(df15["timestamp"].iloc[-1]) + M15_MS + 1000
    btc_reg = BtcRegimeState(int(df4h["timestamp"].iloc[-1]), 100000.0, 99000.0, 96000.0, True, 4.1)

    ev_long = evaluate_long_coin(
        "WLDUSDT", "T1_BB_BOUNCE", df15, df1h, df4h, btc_reg, None, eval_now,
        {"btc_4h_up_switch": True, "skip_utc_hours": [], "min_rvol_long": 0.0, "min_adx15": 0.0},
    )
    assert ev_long.raw_signal == "LONG"
    assert ev_long.final_signal is None
    assert "FUNDING_UNAVAILABLE" in (ev_long.block_reason or "")

    # Build a 15m series that triggers K1_EMA_TREND_PB LONG (dip on bar -2 so RSI <= 48, reclaim above EMA21 on bar -1)
    rows_15_k1 = []
    for k in range(118):
        ts = now_ms - (120 - k) * M15_MS
        p = 102.0 + (0.15 if k % 2 == 0 else -0.15)
        rows_15_k1.append([ts, p, p + 0.25, p - 0.25, p, 100.0, 1e4])
    rows_15_k1.append([now_ms - 2 * M15_MS, 102.0, 102.1, 101.0, 101.1, 120.0, 1.2e4])
    rows_15_k1.append([now_ms - M15_MS, 101.2, 102.5, 101.1, 102.4, 150.0, 1.5e4])
    df15_k1 = pd.DataFrame(rows_15_k1, columns=COLS)

    ev_vika_ok = evaluate_coin(
        "DOTUSDT", "K1_EMA_TREND_PB", df15_k1, df1h, df4h, 0.0, eval_now,
        {"btc_4h_up_switch": False, "skip_utc_hours": [], "min_rvol_long": 0.0, "min_adx15": 0.0, "t4_min_slope4h_pct": -99.0},
        btc_allow_long=True, btc_allow_short=True,
    )
    assert ev_vika_ok.raw_signal == "LONG" and ev_vika_ok.final_signal == "LONG"

    ev_vika_none = evaluate_coin(
        "DOTUSDT", "K1_EMA_TREND_PB", df15_k1, df1h, df4h, None, eval_now,
        {"btc_4h_up_switch": False, "skip_utc_hours": [], "min_rvol_long": 0.0, "min_adx15": 0.0, "t4_min_slope4h_pct": -99.0},
        btc_allow_long=True, btc_allow_short=True,
    )
    assert ev_vika_none.raw_signal == "LONG"
    assert ev_vika_none.final_signal is None
    assert ev_vika_none.n7_blocked_long is True and ev_vika_none.n7_blocked_short is True
    assert "FUNDING_UNAVAILABLE" in (ev_vika_none.block_reason or "")


def test_h23_variant_a_trailing_taper_btc15_and_sl_cooldown() -> None:
    """
    Verify H2.3 production mechanics end-to-end:
      1. Closed-bar BTC 15m EMA20 causality (evaluate_btc_15m_up strips forming bar).
      2. BTC 15m adaptive sizing (0.60x contra) + GentleTaper [1.0, 1.0, 0.85, 0.70, 0.55].
      3. 72h per-coin Hard-SL cooldown (COIN_SL_COOLDOWN) + cleared by reset_all_entry_locks.
      4. Variant A closed-15m Trailing Stop (+1.5% / 0.55%): BE -> Trail SL ratchet -> no backward move -> TRAIL exit != Hard SL.
    """
    from ai_trader_v2.l2_market_data import evaluate_btc_15m_up

    # 1. evaluate_btc_15m_up strips forming 15m candle
    now_ms = int(pd.Timestamp("2026-10-10 12:05:00", tz="UTC").timestamp() * 1000)
    last_closed_ts = int(pd.Timestamp("2026-10-10 11:45:00", tz="UTC").timestamp() * 1000)
    rows_b15 = [
        [last_closed_ts - (30 - k) * M15_MS, 60000 + k * 20, 60050 + k * 20, 59950 + k * 20, 60000 + k * 20, 100.0, 1e6]
        for k in range(31)
    ]
    # Append forming bar crashing down (timestamp = 12:00, close_ts = 12:15 > 12:05) -> MUST be stripped!
    rows_b15.append([last_closed_ts + M15_MS, 60600.0, 60600.0, 50000.0, 50000.0, 999.0, 1e7])
    b15_up, b15_ts = evaluate_btc_15m_up(pd.DataFrame(rows_b15, columns=COLS), now_ms)
    assert b15_up is True and b15_ts == last_closed_ts

    cfg = _load_cfg()
    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "h23.db")
        mock = _HardeningClient(wallet_balance=2000.0, equity=2000.0)
        for s in ("DOTUSDT", "SOLUSDT", "ADAUSDT", "LTCUSDT"):
            mock.market_prices[s] = 100.0
        ex = VikaExecutor(cfg, mock, journal)
        _attach_specs(ex)
        # Mechanics below are checked with the +1.5% / 0.55% trail (since 2026-12-14 this is the storm trail).
        ex.trail_trigger_pct, ex.trail_distance_pct = 0.015, 0.0055
        # BTC 15m DOWN -> SHORT is aligned (1.0x), LONG is contra (0.60x)
        ex.last_btc_regime = BtcL2Regime(
            bar_ts_4h=1_795_000_000_000, close_4h=60000.0, ema20_4h=61000.0, ema50_4h=62000.0,
            v1_long=True, v1_short=True, day_ts_1d=1_795_000_000_000, close_1d=60000.0, ema20_1d=61000.0,
            d1_dir=-1, atr1d_pct=3.0, in_storm=False, btc_1h_up=False, btc_15m_up=False,
        )

        def _ev(sym: str, key: str, side: str, ts_bar: int, aligned: Optional[bool] = None) -> CoinEvaluation:
            return CoinEvaluation(
                symbol=sym, key=key, bar_ts=ts_bar, close_price=100.0, rvol=1.6, adx15=22.0, bbw15=2.0,
                atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0, div4h_bear_strong=False, div4h_bull_strong=False,
                n2_blocked=False, slope4h_pct=-0.4, raw_signal=side, final_signal=side, btc_15m_aligned=aligned,
            )

        t0 = 1_795_000_000_000
        # 2. GentleTaper [1.0, 1.0, 0.85, ...]: 1st SHORT=$300, 2nd SHORT=$300, 3rd SHORT=$255 (0.85x), contra LONG=$180 (0.60x)!
        p1 = ex.open_signal(_ev("DOTUSDT", "K1_EMA_TREND_PB", "SHORT", t0, aligned=True))
        p2 = ex.open_signal(_ev("SOLUSDT", "K6_VWAP_RECLAIM", "SHORT", t0, aligned=True))
        p3 = ex.open_signal(_ev("ADAUSDT", "K8_SUPERTREND_BO", "SHORT", t0 + M15_MS, aligned=True))
        # Allow LONG on L2 (d1_dir=+1) while BTC 15m is DOWN (contra -> 0.60x = $180)
        ex.last_btc_regime = BtcL2Regime(
            bar_ts_4h=1_795_000_000_000, close_4h=60000.0, ema20_4h=59000.0, ema50_4h=58000.0,
            v1_long=True, v1_short=True, day_ts_1d=1_795_000_000_000, close_1d=60000.0, ema20_1d=59000.0,
            d1_dir=1, atr1d_pct=3.0, in_storm=False, btc_1h_up=True, btc_15m_up=False,
        )
        p4 = ex.open_signal(_ev("LTCUSDT", "K6_VWAP_RECLAIM", "LONG", t0 + M15_MS, aligned=False))
        ex.last_btc_regime = BtcL2Regime(
            bar_ts_4h=1_795_000_000_000, close_4h=60000.0, ema20_4h=61000.0, ema50_4h=62000.0,
            v1_long=True, v1_short=True, day_ts_1d=1_795_000_000_000, close_1d=60000.0, ema20_1d=61000.0,
            d1_dir=-1, atr1d_pct=3.0, in_storm=False, btc_1h_up=False, btc_15m_up=False,
        )
        assert all(x is not None for x in (p1, p2, p3, p4))
        assert abs(float(journal.get_position_by_id(p1)["margin_usd"]) - 300.0) < 2.0
        assert abs(float(journal.get_position_by_id(p2)["margin_usd"]) - 300.0) < 2.0
        assert abs(float(journal.get_position_by_id(p3)["margin_usd"]) - 255.0) < 2.0
        assert abs(float(journal.get_position_by_id(p4)["margin_usd"]) - 180.0) < 2.0

        # 3. Variant A closed-15m Trailing Stop (+1.5% / 0.55%) on DOTUSDT SHORT (entry=100.0)
        # Bar +1: close=98.90 (+1.10%) -> BE (+0.30% -> 99.70), trail_active still 0
        assert ex.check_breakeven_on_closed_bar("DOTUSDT", t0 + M15_MS, 98.90) is True
        d1 = journal.get_position_by_id(p1)
        assert d1["be_active"] == 1 and d1["trail_active"] == 0
        assert abs(float(d1["sl_price"]) - 99.70) < 0.02

        # Bar +2: close=98.40 (+1.60% >= 1.50%) -> Trail engages! SL = 98.40 * 1.0055 = 98.94
        assert ex.check_breakeven_on_closed_bar("DOTUSDT", t0 + 2 * M15_MS, 98.40) is True
        d2 = journal.get_position_by_id(p1)
        assert d2["trail_active"] == 1 and abs(float(d2["best_price"]) - 98.40) < 0.02
        assert abs(float(d2["sl_price"]) - 98.94) < 0.03

        # Bar +3: close=97.50 (+2.50%) -> Trail ratchets SL down to 97.50 * 1.0055 = 98.04
        assert ex.check_breakeven_on_closed_bar("DOTUSDT", t0 + 3 * M15_MS, 97.50) is True
        d3 = journal.get_position_by_id(p1)
        assert abs(float(d3["best_price"]) - 97.50) < 0.02
        assert abs(float(d3["sl_price"]) - 98.04) < 0.03

        # Bar +4: pullback close=98.00 -> SL MUST NOT move backward!
        assert ex.check_breakeven_on_closed_bar("DOTUSDT", t0 + 4 * M15_MS, 98.00) is False
        d4 = journal.get_position_by_id(p1)
        assert abs(float(d4["sl_price"]) - 98.04) < 0.03

        # Exit on TRAIL MUST NOT trigger Hard SL / AC / 72h coin SL cooldown
        reason, is_hard = ex._exit_reason_for(d4, pnl_usd=60.0, exit_px=98.04)
        assert reason == "TRAIL" and is_hard is False

        # Edge case A: deep negative PnL (< -50% of margin) MUST override trail_active -> HARD_SL
        reason_deep, is_hard_deep = ex._exit_reason_for(d4, pnl_usd=-250.0, exit_px=106.0)
        assert reason_deep == "HARD_SL" and is_hard_deep is True

        # Edge case B: transient set_trading_stop failure MUST NOT persist unreachable best_price
        orig_set_sl = mock.set_trading_stop
        mock.set_trading_stop = lambda sym, sl, position_idx=0: (_ for _ in ()).throw(RuntimeError("network timeout"))
        assert ex.check_breakeven_on_closed_bar("DOTUSDT", t0 + 5 * M15_MS, 96.00) is False
        d5 = journal.get_position_by_id(p1)
        assert abs(float(d5["best_price"]) - 97.50) < 0.02  # NOT 96.00!

        # Edge case C: price already breached cand_sl -> set_trading_stop rejects with base_price -> market-close & no phantom best_price
        closed_mkt: List[Tuple[str, str, float]] = []
        mock.close_position_market = lambda sym, side, qty: (closed_mkt.append((sym, side, qty)) or {"orderId": "MKT-TRAIL"})
        mock.set_trading_stop = lambda sym, sl, position_idx=0: (_ for _ in ()).throw(
            RuntimeError("ErrCode: 10001 StopLoss should be greater than base_price")
        )
        assert ex.check_breakeven_on_closed_bar("DOTUSDT", t0 + 6 * M15_MS, 96.00) is True
        assert len(closed_mkt) == 1 and closed_mkt[0][0] == "DOTUSDT" and closed_mkt[0][1] == "Buy"
        d6 = journal.get_position_by_id(p1)
        assert abs(float(d6["best_price"]) - 97.50) < 0.02  # NOT 96.00!
        mock.set_trading_stop = orig_set_sl

        # 4. 72h per-coin Hard-SL cooldown blocks re-entry until reset_all_entry_locks
        now_live_ms = int(time.time() * 1000)
        journal.set_coin_sl_cooldown_until_ms("XRPUSDT", now_live_ms + 72 * 3_600_000)
        mock.market_prices["XRPUSDT"] = 100.0
        assert ex.open_signal(_ev("XRPUSDT", "N1_EMA20_RECLAIM_S", "SHORT", t0 + 7 * M15_MS, aligned=True)) is None
        assert ex.last_skip_reason == "COIN_SL_COOLDOWN"
        ex.reset_all_entry_locks()
        assert journal.get_coin_sl_cooldown_until_ms("XRPUSDT") == 0




def test_trail_late_calm_storm_keeps_early_trail() -> None:
    """Since 2026-12-14: normal positions trail from +3.0% at 0.8%; positions opened in storm keep +1.5% / 0.55%."""
    cfg = _load_cfg()
    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "trail.db")
        mock = _HardeningClient(wallet_balance=2000.0, equity=2000.0)
        ex = VikaExecutor(cfg, mock, journal)
        _attach_specs(ex)
        assert abs(ex.trail_trigger_pct - 0.03) < 1e-12 and abs(ex.trail_distance_pct - 0.008) < 1e-12
        assert abs(ex.storm_trail_trigger_pct - 0.015) < 1e-12 and abs(ex.storm_trail_distance_pct - 0.0055) < 1e-12
        assert ex._trail_params({"in_storm": 0}) == (ex.trail_trigger_pct, ex.trail_distance_pct)
        assert ex._trail_params({"in_storm": 1}) == (ex.storm_trail_trigger_pct, ex.storm_trail_distance_pct)
        # SHORT entry 100, BE already at 99.70; best close 97.50 (+2.5%)
        base = {"entry_price": 100.0, "best_price": 0.0, "sl_price": 99.70, "qty": 1.0, "id": 1, "side": "SHORT", "symbol": "DOTUSDT"}
        calm = dict(base, in_storm=0)
        storm = dict(base, in_storm=1)
        calls = []
        mock_set = mock.set_trading_stop
        mock.set_trading_stop = lambda sym, sl, *a, **k: calls.append((sym, sl))
        try:
            # +2.5% < +3.0% -> normal trail does not engage, SL stays at BE
            assert ex._apply_closed_bar_trailing(calm, "DOTUSDT", False, 0.01, 97.50) is False
            # storm position: +2.5% >= +1.5% -> SL = 97.50 * 1.0055 = 98.04
            ex._apply_closed_bar_trailing(storm, "DOTUSDT", False, 0.01, 97.50)
            assert any(abs(sl - 98.04) < 0.02 for _, sl in calls)
        finally:
            mock.set_trading_stop = mock_set


def test_storm_blocked_symbols_skip_only_in_storm() -> None:
    """Since 2026-12-14: XRP/ETH/DOT/WLD/XLM open no new positions while BTC is in storm; normal mode unaffected."""
    cfg = _load_cfg()
    assert set(cfg["storm_blocked_symbols"]) == {"XRPUSDT", "ETHUSDT", "DOTUSDT", "WLDUSDT", "XLMUSDT"}
    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "storm_block.db")
        mock = _HardeningClient(wallet_balance=2000.0, equity=2000.0)
        for s in ("DOTUSDT", "LTCUSDT"):
            mock.market_prices[s] = 100.0
        ex = VikaExecutor(cfg, mock, journal)
        _attach_specs(ex)

        def _reg(storm: bool) -> BtcL2Regime:
            return BtcL2Regime(
                bar_ts_4h=1_795_000_000_000, close_4h=60000.0, ema20_4h=61000.0, ema50_4h=62000.0,
                v1_long=True, v1_short=True, day_ts_1d=1_795_000_000_000, close_1d=60000.0, ema20_1d=61000.0,
                d1_dir=-1, atr1d_pct=7.0 if storm else 3.0, in_storm=storm, btc_1h_up=False, btc_15m_up=False,
            )

        def _ev(sym: str, key: str, ts_bar: int) -> CoinEvaluation:
            return CoinEvaluation(
                symbol=sym, key=key, bar_ts=ts_bar, close_price=100.0, rvol=1.6, adx15=22.0, bbw15=2.0,
                atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0, div4h_bear_strong=False, div4h_bull_strong=False,
                n2_blocked=False, slope4h_pct=-0.4, raw_signal="SHORT", final_signal="SHORT", btc_15m_aligned=True,
            )

        t0 = 1_795_000_000_000
        ex.last_btc_regime = _reg(True)
        assert ex.open_signal(_ev("DOTUSDT", "N2_BB_SQZ_REJECT_S", t0)) is None
        assert ex.last_skip_reason == "STORM_COIN_BLOCK"
        assert ex.open_signal(_ev("LTCUSDT", "K6_VWAP_RECLAIM", t0)) is not None
        ex.last_btc_regime = _reg(False)
        assert ex.open_signal(_ev("DOTUSDT", "N2_BB_SQZ_REJECT_S", t0 + M15_MS)) is not None
