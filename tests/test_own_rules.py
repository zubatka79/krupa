import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader_v2 import own_rules as OWN
from ai_trader_v2.executor import VikaExecutor
from ai_trader_v2.journal import VikaJournal
from tests.test_v2_clean_and_audit_hardening import _HardeningClient, _attach_specs, _load_cfg, _regime
from types import SimpleNamespace

M15 = 15 * 60 * 1000


def test_config_six_strategies_and_all_rules_parse():
    cfg = _load_cfg()
    oc = OWN.OwnConfig.from_cfg(cfg["own_coins"])
    assert oc.enabled and len(oc.strategies) == 43 and abs(oc.margin_pct - 0.15) < 1e-9 and oc.max_hold_hours == 72
    keys = {s.key for s in oc.strategies}
    assert {"OWN_XLM_L", "OWN_AAVE_L", "OWN_AVAX_S", "OWN_ETC_S", "OWN_XLM_S", "OWN_LTC_S", "OWN_GALA_Sc", "OWN_XMR_Lc", "OWN_XMR_Sc", "OWN_GALA_Sc15", "OWN_GALA_Lc", "OWN_NEAR_Sc", "OWN_NEAR_Lc60", "OWN_AAVE_Sc", "OWN_AAVE_Sc60", "OWN_XMR_Lc15", "OWN_XMR_Sc15", "OWN_LTC_Lc15", "OWN_HBAR_Sc15", "OWN_HBAR_Lc15", "OWN_SHIB1000_Lc15", "OWN_UNI_Sc15", "OWN_LTC_Sc60", "OWN_UNI_Sc15b", "OWN_NEAR_Sc60", "OWN_XMR_Lc15b", "OWN_BCH_Sc", "OWN_BCH_Lc", "OWN_BNB_Lc", "OWN_ICP_Sc", "OWN_ICP_Lc", "OWN_SOL_Sc"} <= keys and len(keys) == 43
    rng = np.random.default_rng(1)
    n = 4000
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    B = {"open": np.r_[c[0], c[:-1]], "close": c, "high": c * 1.003, "low": c * 0.997, "volume": rng.uniform(1, 10, n)}
    for st in oc.strategies:  # every trigger / filter name resolves and gives a boolean series
        sig = OWN.signal_series(st, B, c * 300)
        assert sig.dtype == bool and len(sig) == n
    assert OWN.is_own_key("OWN_LTC_S") and not OWN.is_own_key("K8_SUPERTREND_BO")


def _ex(tmp):
    cfg = _load_cfg()
    journal = VikaJournal(Path(tmp) / "own.db")
    mock = _HardeningClient(wallet_balance=2000.0, equity=2000.0)
    for s in ("AVAXUSDT", "XLMUSDT", "SOLUSDT"):
        mock.market_prices[s] = 100.0
    ex = VikaExecutor(cfg, mock, journal, notifier=lambda m: sent.append(m))
    _attach_specs(ex)
    ex.last_btc_regime = _regime(allow_l=True, allow_s=True, in_storm=True)  # storm + regime must not matter
    return ex, journal, mock


sent = []


def _ev(st, bar_ts):
    return SimpleNamespace(symbol=st.symbol, key=st.key, bar_ts=bar_ts, close_price=100.0, final_signal=st.side,
                           raw_signal=st.side, tier=1)


def test_own_entry_sizes_levels_and_bypasses_bot_filters():
    with tempfile.TemporaryDirectory() as tmp:
        ex, journal, mock = _ex(tmp)
        st = ex.own.by_key("OWN_AVAX_S")
        now = int(time.time() * 1000)
        journal.set_ac_pause_until_ms("SHORT", now + 3_600_000) if hasattr(journal, "set_ac_pause_until_ms") else None
        t0 = (now // 3_600_000) * 3_600_000 - M15
        pid = ex.open_signal(_ev(st, t0), own=st)
        assert pid is not None, ex.last_skip_reason
        p = journal.get_position_by_id(pid)
        assert p["key_name"] == "OWN_AVAX_S"
        assert abs(float(p["margin_usd"]) - 300.0) < 1.0             # 15% of $2000, no storm x0.55
        ep = float(p["entry_price"])
        assert abs(float(p["tp_price"]) - ep * 0.98) < 0.02            # TP 2% short
        assert abs(float(p["sl_price"]) - ep * 1.06) < 0.02            # SL 6% short
        assert abs(float(p["be_trigger_price"]) - ep * 0.99) < 0.02
        assert not int(p["in_storm"] or 0)


def test_own_be_on_hour_close_and_time_exit():
    with tempfile.TemporaryDirectory() as tmp:
        ex, journal, mock = _ex(tmp)
        st = ex.own.by_key("OWN_AVAX_S")
        h0 = 1_798_761_600_000
        pid = ex.open_signal(_ev(st, h0 - M15), own=st)
        assert pid is not None
        ep = float(journal.get_position_by_id(pid)["entry_price"])
        # +1.2% at a 15m close that is NOT an hour close -> no BE (1h strategy)
        ex.check_breakeven_on_closed_bar("AVAXUSDT", h0 + M15, ep * 0.988)
        assert not int(journal.get_position_by_id(pid)["be_active"])
        # same at the hour close -> BE +0.3%
        ex.check_breakeven_on_closed_bar("AVAXUSDT", h0 + 3 * M15, ep * 0.988)
        p = journal.get_position_by_id(pid)
        assert int(p["be_active"]) == 1 and abs(float(p["sl_price"]) - ep * 0.997) < 0.02
        # no variant-7 steps / bot trailing on own positions
        ex.check_breakeven_on_closed_bar("AVAXUSDT", h0 + 7 * M15, ep * 0.975)
        assert abs(float(journal.get_position_by_id(pid)["sl_price"]) - ep * 0.997) < 0.02
        # 72h after entry -> market close + time exit flag
        closed = []
        mock.close_position_market = lambda sym, side, qty: closed.append((sym, side, qty))
        ex.check_breakeven_on_closed_bar("AVAXUSDT", h0 + 72 * 4 * M15 - M15, ep * 0.995)
        assert journal.get_kv(f"own_timeexit_{pid}", "") == "1"
        assert closed and closed[0][0] == "AVAXUSDT" and closed[0][1] == "Buy"


def test_own_stop_does_not_pause_the_bot():
    with tempfile.TemporaryDirectory() as tmp:
        ex, journal, mock = _ex(tmp)
        st = ex.own.by_key("OWN_AVAX_S")
        pid = ex.open_signal(_ev(st, int(time.time() * 1000) - M15), own=st)
        assert pid is not None
        mock.positions.pop("AVAXUSDT", None)
        mock.closed_pnl_static["AVAXUSDT"] = [
            {"updatedTime": str(int(time.time() * 1000)), "closedPnl": "-125.0", "avgExitPrice": "106.0", "closedSize": "20"}
        ]
        ex.sync_with_exchange()
        p = journal.get_position_by_id(pid)
        assert p["exit_reason"] == "OWN_SL"
        assert journal.get_ac_pause_until_ms("SHORT") == 0
        assert journal.get_coin_sl_cooldown_until_ms("AVAXUSDT") == 0


def test_own_positions_do_not_use_bot_direction_slots():
    with tempfile.TemporaryDirectory() as tmp:
        ex, journal, mock = _ex(tmp)
        ex.max_same_dir = 1
        st = ex.own.by_key("OWN_AVAX_S")
        assert ex.open_signal(_ev(st, int(time.time() * 1000) - M15), own=st) is not None
        from ai_trader_v2.vika_engine import CoinEvaluation
        ev_sol = CoinEvaluation(
            symbol="SOLUSDT", key="K8_SUPERTREND_BO", bar_ts=int(time.time() * 1000) - M15, close_price=100.0, rvol=1.6,
            adx15=22.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
            div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
            raw_signal="SHORT", final_signal="SHORT",
        )
        ex.last_btc_regime = _regime(allow_l=False, allow_s=True, in_storm=False)
        assert ex.open_signal(ev_sol) is not None, ex.last_skip_reason  # bot short still allowed (own short not counted)


def test_switches_and_texts():
    with tempfile.TemporaryDirectory() as tmp:
        ex, journal, mock = _ex(tmp)
        oc = ex.own
        assert OWN.enabled(oc, journal) and "Монеты (43): ВКЛ" in OWN.status_rows(oc, journal)[0][0]["text"]
        journal.set_kv("own_OWN_LTC_S", "0")
        st = oc.by_key("OWN_LTC_S")
        assert not OWN.enabled(oc, journal, st) and OWN.enabled(oc, journal, oc.by_key("OWN_ETC_S"))
        assert "⛔ LTC шорт 15м" in OWN.info_line(oc, journal)
        journal.set_kv("own_all", "0")
        assert not OWN.enabled(oc, journal, oc.by_key("OWN_ETC_S"))


def test_last_closed_signal_uses_closed_bars_only():
    oc = OWN.OwnConfig.from_cfg(_load_cfg()["own_coins"])
    st = oc.by_key("OWN_ETC_S")
    n = 1500
    ts = 1_798_761_600_000 + np.arange(n) * 3_600_000
    c = np.full(n, 100.0)
    df = pd.DataFrame({"timestamp": ts, "open": c, "high": c, "low": c, "close": c, "volume": np.ones(n)})
    assert OWN.last_closed_signal(st, df, df, int(ts[-1]) + 1000) is None  # flat market, no signal; forming bar ignored


def test_q4_only_with_btc15_direction():
    from ai_trader_v2.vika_engine import CoinEvaluation
    with tempfile.TemporaryDirectory() as tmp:
        ex, journal, mock = _ex(tmp)
        assert not ex.q4_btc15_aligned_only  # live config: Q4 as before
        ex.q4_btc15_aligned_only = True  # the switch itself still works
        ex.last_btc_regime = _regime(allow_l=False, allow_s=True, in_storm=False)
        mk = lambda sym, al: SimpleNamespace(symbol=sym, key="Q4_QUIET_SWING_TRAP", tier=2, bar_ts=int(time.time() * 1000) - M15,
                                             close_price=100.0, final_signal="SHORT", raw_signal="SHORT", btc_15m_aligned=al)
        assert ex.open_signal(mk("SOLUSDT", False)) is None and ex.last_skip_reason == "Q4_B15_CONTRA"
        assert ex.open_signal(mk("SOLUSDT", True)) is not None, ex.last_skip_reason


def test_own_entries_do_not_use_bot_antisalvo_budget():
    with tempfile.TemporaryDirectory() as tmp:
        ex, journal, mock = _ex(tmp)
        st = ex.own.by_key("OWN_AVAX_S")
        bt = int(time.time() * 1000) - M15
        assert ex.open_signal(_ev(st, bt), own=st) is not None
        assert ex._bar_entry_counts.get((bt, "SHORT"), 0) == 0


def test_k1_switched_off_in_live_config():
    assert "K1_EMA_TREND_PB" in _load_cfg()["filters"]["disabled_keys"]


def test_dd_halt_stops_main_bot_only_and_resets():
    from ai_trader_v2.vika_engine import CoinEvaluation
    with tempfile.TemporaryDirectory() as tmp:
        ex, journal, mock = _ex(tmp)
        assert ex.dd_halt_enabled and ex.dd_halt_pct == 35.0
        assert ex.check_dd_halt(2000.0) is False          # peak 2000
        assert ex.check_dd_halt(1400.0) is False          # -30%
        assert ex.check_dd_halt(1290.0) is True           # -35.5% -> halt
        assert ex.check_dd_halt(2500.0) is True           # stays halted until reset
        mock.wallet_balance = mock.equity = 1290.0
        ex.last_btc_regime = _regime(allow_l=False, allow_s=True, in_storm=False)
        ev_sol = CoinEvaluation(
            symbol="SOLUSDT", key="K8_SUPERTREND_BO", bar_ts=int(time.time() * 1000) - M15, close_price=100.0, rvol=1.6,
            adx15=22.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
            div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
            raw_signal="SHORT", final_signal="SHORT",
        )
        assert ex.open_signal(ev_sol) is None and ex.last_skip_reason == "DD_HALT"
        st = ex.own.by_key("OWN_AVAX_S")
        assert ex.open_signal(_ev(st, int(time.time() * 1000) - M15), own=st) is not None   # own coins keep trading
        ex.reset_dd_halt()  # peak restarts from the fresh exchange balance
        assert journal.get_kv("dd_halt") == "0" and abs(float(journal.get_kv("dd_peak")) - 1290.0) < 0.01


def test_wild_coins_get_no_new_entries_but_keep_their_rules():
    cfg = json.load(open(Path(__file__).resolve().parents[1] / "ai_trader_v2" / "config_ai_trader.json", encoding="utf-8"))
    oc = OWN.OwnConfig.from_cfg(cfg["own_coins"])
    wild = {c + "USDT" for c in "DYDX GALA NEAR SOL ICP AAVE XMR HBAR LTC UNI".split()}
    assert {s.symbol for s in oc.strategies if s.off} == wild
    assert sum(not s.off for s in oc.strategies) == 12

    class J:
        def get_kv(self, k, d=None): return "1"

    for s in oc.strategies:
        assert OWN.enabled(oc, J(), s) is (not s.off)
        assert oc.by_key(s.key) is s  # an open position still finds its rules
