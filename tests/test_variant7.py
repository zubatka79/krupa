import numpy as np
import pandas as pd

from ai_trader_v2 import variant7 as V7

M15 = 15 * 60 * 1000


class _J:
    def __init__(self):
        self.kv = {}

    def get_kv(self, k, d=None):
        return self.kv.get(k, d)

    def set_kv(self, k, v):
        self.kv[k] = str(v)


def _cfg(**kw):
    base = {"enabled": True}
    base.update(kw)
    return V7.V7Config.from_cfg(base)


def test_switches_default_on_and_toggle():
    cfg, j = _cfg(), _J()
    assert all(V7.part_on(cfg, j, p) for p in V7.PARTS)
    V7.set_part(j, "eql", False)
    assert not V7.part_on(cfg, j, "eql") and V7.part_on(cfg, j, "steps")
    rows = V7.keyboard_rows(cfg, j)
    assert [r[0]["callback_data"] for r in rows] == [f"v7_toggle:{p}" for p in V7.PARTS]
    assert "ВЫКЛ" in rows[2][0]["text"]
    off = V7.V7Config.from_cfg({"enabled": False})
    assert not V7.part_on(off, j, "night") and V7.keyboard_rows(off, j) == []


def test_night_block_by_signal_bar_open_hour_utc():
    cfg, j = _cfg(), _J()
    day = 1_798_761_600_000  # 2027-01-01 00:00 UTC
    assert not V7.night_blocks(cfg, j, day + 20 * 3_600_000 + 45 * 60_000)
    assert V7.night_blocks(cfg, j, day + 21 * 3_600_000)
    assert V7.night_blocks(cfg, j, day + 23 * 3_600_000 + 45 * 60_000)
    assert not V7.night_blocks(cfg, j, day + 24 * 3_600_000)
    V7.set_part(j, "night", False)
    assert not V7.night_blocks(cfg, j, day + 22 * 3_600_000)


def test_tp3_only_for_mean_reversion_keys_and_q4():
    cfg, j = _cfg(), _J()
    for k in ("N2_BB_SQZ_REJECT_S", "T3_RSI7_OVERSOLD", "S3_RSI7_OVERBOUGHT", "K6_VWAP_RECLAIM", "Q4_QUIET_SWING_TRAP"):
        assert V7.tp_mult_for(cfg, j, k) == 0.75
    for k in ("K8_SUPERTREND_BO", "K1_EMA_TREND_PB", "T9_X"):
        assert V7.tp_mult_for(cfg, j, k) == 1.0
    V7.set_part(j, "tp3", False)
    assert V7.tp_mult_for(cfg, j, "T3_RSI7_OVERSOLD") == 1.0


def _df(lows, highs, closes, t0=0):
    n = len(closes)
    return pd.DataFrame({"timestamp": t0 + np.arange(n) * M15, "high": highs, "low": lows, "close": closes})


def test_equal_lows_shelf_found_and_consumed():
    # two swing lows at 99.0 and 99.05 (within 0.1%), price then sits above them
    lows = [100.0 + 0.2 * i for i in range(60)]  # rising floor: no swing lows except the two dips
    lows[10] = 99.0
    lows[30] = 99.05
    highs = [x + 1.0 for x in lows]
    closes = [x + 0.5 for x in lows]
    d = _df(lows, highs, closes)
    lvl = V7.equal_level(d, "SHORT", int(d.timestamp.iloc[-1]), tol=0.001, swing=5, max_age_bars=480)
    assert lvl == 99.0
    assert V7.eql_between(lvl, "SHORT", close=closes[-1], tp=97.5)
    assert not V7.eql_between(lvl, "SHORT", close=closes[-1], tp=99.5)
    # a later bar trades through the shelf -> level gone
    lows2 = lows + [98.9] + [112.0 + 0.2 * i for i in range(5)]
    d2 = _df(lows2, [x + 1.0 for x in lows2], [x + 0.5 for x in lows2])
    assert V7.equal_level(d2, "SHORT", int(d2.timestamp.iloc[-1]), tol=0.001, swing=5, max_age_bars=480) is None


def test_btc_break_flags_last_closed_bar():
    h = [100, 101, 102, 101, 103, 999]
    lo = [99, 99, 99, 99, 99, 0]
    c = [100, 100, 100, 100, 102.5, 500]
    d = pd.DataFrame({"timestamp": np.arange(6) * M15, "high": h, "low": lo, "close": c})
    ts, up, dn = V7.btc_break_flags(d, now_ms=5 * M15 + 1000, bars=4)  # last bar is still forming
    assert ts == 4 * M15 and up is True and dn is False


def test_tightened_stop_btc_pull_and_steps_only_tighten():
    kw = dict(side="SHORT", entry=100.0, be_lock=99.7, steps=((0.022, 0.007), (0.026, 0.012)))
    # EQL stop at -2% (102), BTC turned against -> pull to lock
    assert V7.tightened_stop(cur_sl=102.0, close=98.9, best=98.9, btc_against=True, **kw) == 99.7
    assert V7.tightened_stop(cur_sl=102.0, close=98.9, best=98.9, btc_against=False, **kw) == 102.0
    # lock already behind price -> no pull
    assert V7.tightened_stop(cur_sl=102.0, close=99.8, best=98.9, btc_against=True, **kw) == 102.0
    assert abs(V7.tightened_stop(cur_sl=99.7, close=97.8, best=98.0, btc_against=False, **kw) - 99.3) < 1e-9
    assert abs(V7.tightened_stop(cur_sl=99.7, close=97.3, best=97.3, btc_against=False, **kw) - 98.8) < 1e-9
    assert V7.tightened_stop(cur_sl=98.0, close=97.3, best=97.3, btc_against=True, **kw) == 98.0
    lg = V7.tightened_stop(side="LONG", entry=100.0, be_lock=100.3, steps=((0.022, 0.007),),
                           cur_sl=98.0, close=101.5, best=101.5, btc_against=True)
    assert lg == 100.3


def test_executor_eql_be_btc_pull_and_steps_end_to_end():
    import tempfile
    from pathlib import Path

    from ai_trader_v2.executor import VikaExecutor
    from ai_trader_v2.journal import VikaJournal
    from ai_trader_v2.vika_engine import CoinEvaluation
    from tests.test_v2_clean_and_audit_hardening import _HardeningClient, _attach_specs, _load_cfg, _regime

    cfg = _load_cfg()
    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "v7.db")
        mock = _HardeningClient(wallet_balance=2000.0, equity=2000.0)
        mock.market_prices["SOLUSDT"] = 100.0
        ex = VikaExecutor(cfg, mock, journal)
        _attach_specs(ex)
        ex.last_btc_regime = _regime(allow_l=False, allow_s=True, in_storm=False)
        t0 = 1_798_761_600_000
        ev = CoinEvaluation(
            symbol="SOLUSDT", key="K8_SUPERTREND_BO", bar_ts=t0, close_price=100.0, rvol=1.6,
            adx15=22.0, bbw15=2.0, atr15_pct=0.4, funding_rate=0.0, funding_bps=0.0,
            div4h_bear_strong=False, div4h_bull_strong=False, n2_blocked=False, slope4h_pct=-0.4,
            raw_signal="SHORT", final_signal="SHORT",
        )
        pid = ex.open_signal(ev)
        assert pid is not None
        pos = journal.get_position_by_id(pid)
        ep = float(pos["entry_price"])
        assert abs(float(pos["tp_price"]) - ep * 0.96) < 0.02  # trend key keeps TP 4%

        # 15m history with an equal-lows shelf at 98.0 (between price -1.1% and TP -4%)
        n = 80
        lows = [101.0 - 0.02 * i for i in range(n)]  # falling floor, no swing lows except the dips
        lows[40] = 98.0
        lows[60] = 98.05
        for i in range(61, n):
            lows[i] = max(lows[i], 98.5)
        bars_ts = t0 + (np.arange(n) - (n - 1) + 1) * M15
        df = pd.DataFrame({"timestamp": bars_ts, "high": [x + 1.0 for x in lows], "low": lows,
                           "close": [x + 0.4 for x in lows]})
        ex.kline_fetcher = lambda sym, lim: df
        b1 = int(bars_ts[-1])
        close1 = ep * 0.989
        ex.v7_btc_flags = (b1, False, False)
        ex.check_breakeven_on_closed_bar("SOLUSDT", b1, close1)
        pos = journal.get_position_by_id(pid)
        assert int(pos["be_active"]) == 1
        assert abs(float(pos["sl_price"]) - ep * 1.02) < 0.02  # shelf ahead -> stop -2%

        # BTC closes above its last-hour high -> stop pulled to +0.3%
        b2 = b1 + M15
        ex.v7_btc_flags = (b2, True, False)
        ex.check_breakeven_on_closed_bar("SOLUSDT", b2, ep * 0.988)
        pos = journal.get_position_by_id(pid)
        assert abs(float(pos["sl_price"]) - float(pos["be_lock_price"])) < 0.02

        # price +2.3% -> step lock +0.7%
        b3 = b2 + M15
        ex.v7_btc_flags = (b3, False, False)
        ex.check_breakeven_on_closed_bar("SOLUSDT", b3, ep * 0.977)
        pos = journal.get_position_by_id(pid)
        assert abs(float(pos["sl_price"]) - ep * 0.993) < 0.02
        assert int(pos["trail_active"] or 0) == 0
        assert V7.get_marks(journal, pid) == ["eql", "btc", "step"]
        assert "полка EQL" in V7.marks_text(V7.get_marks(journal, pid))


def test_info_line_and_night_skip_label():
    from ai_trader_v2.diagnostics import classify_and_humanize_reason

    cfg, j = _cfg(), _J()
    V7.set_part(j, "steps", False)
    line = V7.info_line(cfg, j)
    assert "Вариант 7" in line and "21–24 UTC" in line and "⛔ ступени" in line
    cat, det = classify_and_humanize_reason("V7_NIGHT_21_24", ev=None, side="SHORT", cfg_filters={})
    assert "21-24" in cat


def test_v7_trade_what_if_in_skipped_report():
    import tempfile
    from pathlib import Path

    from ai_trader_v2.skipped_journal import SkippedJournal

    cfg = {"dca": {"sl_pct": 4.0, "tp_pct": 4.0, "be_trigger_pct": 1.0, "be_lock_pct": 0.3,
                   "trail_trigger_pct": 3.0, "trail_distance_pct": 0.8, "default_slot_entry_mode": "100"}}
    with tempfile.TemporaryDirectory() as tmp:
        sj = SkippedJournal(Path(tmp) / "s.db", cfg)
        t0 = 1_798_761_600_000
        pos = {"id": 7, "symbol": "SOLUSDT", "side": "SHORT", "key_name": "T3_RSI7_OVERSOLD",
               "entry_price": 100.0, "entry_bar_ts": t0, "in_storm": 0}
        now = t0 + 20 * M15
        sj.record_v7_trade(pos, "TP", 97.0, ["tp3"], now_ms=now)  # real: TP 3% hit
        # afterwards price goes on to -4.2% -> old rules: TP 4%
        closes = [99.5, 98.8, 98.0, 97.0, 96.5, 95.8] + [96.0] * 10
        df = pd.DataFrame({"timestamp": t0 + np.arange(1, 17) * M15, "high": [c + 0.2 for c in closes],
                           "low": [c - 0.2 for c in closes], "close": closes})
        assert sj.resolve_pending(lambda s, n: df, now_ms=now) >= 1
        r = sj.v7_rows(48, now_ms=now)[0]
        assert r["alt_outcome"] == "TP" and abs(float(r["alt_pct"]) - 4.0) < 1e-6 and abs(float(r["real_pct"]) - 3.0) < 1e-6
        txt = sj.format_report(hours=48, now_ms=now)
        assert "Вариант 7 сработал" in txt and "без В7" in txt and "тейк 3%" in txt


def test_skipped_replay_uses_step_locks():
    from ai_trader_v2.skipped_journal import ExitParams, simulate_exit

    p = ExitParams(0.04, 0.04, 0.01, 0.003, 0.03, 0.008, 1.0, 0.015)
    hi = [100.2, 98.0, 99.8]
    lo = [99.0, 97.6, 97.9]
    cl = [99.0, 97.8, 99.5]
    out_old = simulate_exit("SHORT", 100.0, hi, lo, cl, p)
    out_v7 = simulate_exit("SHORT", 100.0, hi, lo, cl, p, ((0.022, 0.007),))
    assert out_old[0] == "BE" and abs(out_old[1] - 0.3) < 1e-6
    assert out_v7[0] == "BE" and abs(out_v7[1] - 0.7) < 1e-6


def test_mode_alerts_switches():
    from types import SimpleNamespace

    from ai_trader_v2 import mode_alerts as MA
    from ai_trader_v2.btc_rsi_filter import R3Config

    r3 = R3Config(enabled=True, period=56, threshold=48.98, bars=200) if "bars" in R3Config.__dataclass_fields__ \
        else R3Config(enabled=True, threshold=48.98)
    j, sent = _J(), []
    reg = lambda l, s, st: SimpleNamespace(allow_long=l, allow_short=s, in_storm=st, atr1d_pct=7.3, storm_thr=6.0)
    assert MA.check_and_notify(j, sent.append, reg(False, True, True), 57.3, r3) is None  # first run: store only
    assert MA.check_and_notify(j, sent.append, reg(False, True, True), 57.0, r3) is None  # nothing changed
    msg = MA.check_and_notify(j, sent.append, reg(False, True, True), 50.2, r3)
    assert "шорты <b>РАЗРЕШЕНЫ" in msg and "шорт ✅" in msg and "лонги" not in msg
    msg = MA.check_and_notify(j, sent.append, reg(False, True, False), None, r3)  # RSI unknown -> keep R3 state
    assert "Шторм <b>ВЫКЛЮЧЕН" in msg and "R3" not in msg
    msg = MA.check_and_notify(j, sent.append, reg(False, False, False), 50.0, r3)
    assert "нейтрально" in msg and "шорт ⛔" in msg
    assert len(sent) == 3
