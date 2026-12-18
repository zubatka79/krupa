import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from ai_trader_v2.skipped_journal import M15_MS, ExitParams, SkippedJournal, exit_params_from_cfg, simulate_exit

CFG_PATH = Path(__file__).resolve().parents[1] / "ai_trader_v2" / "config_ai_trader.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
T0 = 1_795_000_000_000 // M15_MS * M15_MS

P = ExitParams(sl_pct=0.05, tp_pct=0.045, be_trigger_pct=0.01, be_lock_pct=0.003,
               trail_trigger_pct=0.015, trail_distance_pct=0.0055, leg1_frac=1.0, step_pct=0.02)


def test_short_take_profit_and_stop():
    out, pnl, bars = simulate_exit("SHORT", 100.0, [100.1, 99.4], [99.0, 95.0], [99.5, 95.2], P)
    assert out in ("TP", "Trail") and pnl > 0 and bars == 2
    out, pnl, bars = simulate_exit("SHORT", 100.0, [105.5], [99.9], [105.0], P)
    assert out == "SL" and abs(pnl + 5.0) < 1e-9 and bars == 1


def test_long_be_and_trailing():
    # +1.2% then back to entry: stop moved to +0.3% lock -> BE
    out, pnl, _ = simulate_exit("LONG", 100.0, [101.2, 100.5, 100.2], [100.0, 100.1, 100.1], [101.0, 100.4, 100.1], P)
    assert out == "BE" and abs(pnl - 0.3) < 1e-9
    # +2% (trail armed), then pullback >0.55% from the high: Trail with positive pnl
    out, pnl, _ = simulate_exit("LONG", 100.0, [102.0, 101.5], [101.0, 101.2], [101.8, 101.3], P)
    assert out == "Trail" and pnl > 1.0


def test_still_open_and_leg2():
    out, pnl, bars = simulate_exit("SHORT", 100.0, [100.2, 100.3], [99.8, 99.7], [100.0, 99.9], P)
    assert out == "open" and bars == 2
    split = ExitParams(**{**P.__dict__, "leg1_frac": 0.4})
    # price rises 2% -> leg 2 fills, average entry moves up; then drops to the new TP
    out, pnl, _ = simulate_exit("SHORT", 100.0, [102.1, 102.0], [100.5, 96.5], [101.0, 97.0], split)
    assert out in ("TP", "Trail") and pnl > 0


def test_exit_params_storm_and_mode():
    s = exit_params_from_cfg(CFG, in_storm=True, entry_mode="100")
    n = exit_params_from_cfg(CFG, in_storm=False, entry_mode="SPLIT")
    assert s.leg1_frac == 1.0 and n.leg1_frac == CFG["dca"]["leg1_pct"] / 100.0
    assert s.sl_pct == CFG["dca"]["storm_sl_pct"] / 100.0 and n.sl_pct == CFG["dca"]["sl_pct"] / 100.0


def _ev(sym, side, raw, final, reason="", key="K8_SUPERTREND_BO", price=100.0, bar=T0):
    return SimpleNamespace(symbol=sym, key=key, raw_signal=raw, final_signal=final, block_reason=reason,
                           close_price=price, adx15=25.0, rvol=1.3, bar_ts=bar)


def test_record_and_dedupe(tmp_path):
    sj = SkippedJournal(tmp_path / "skipped.db", CFG)
    shorts = {
        "AAAUSDT": _ev("AAAUSDT", "SHORT", "SHORT", None, "N2 Anti-Climax (ADX15=41.0>=40)"),
        "BBBUSDT": _ev("BBBUSDT", "SHORT", "SHORT", "SHORT"),     # passed, executor chase skip
        "CCCUSDT": _ev("CCCUSDT", "SHORT", "SHORT", "SHORT"),     # passed and opened -> not stored
        "DDDUSDT": _ev("DDDUSDT", "SHORT", None, None),           # no raw signal -> not stored
        "EEEUSDT": _ev("EEEUSDT", "SHORT", "SHORT", "SHORT"),     # DUP_BAR -> not stored
    }
    skips = {("BBBUSDT", "SHORT"): "BTC_CHASE", ("EEEUSDT", "SHORT"): "DUP_BAR"}
    kw = dict(long_evals={}, short_evals=shorts, executor_skips=skips, opened_pairs=[("CCCUSDT", "SHORT")],
              cfg_filters=CFG["filters"], in_storm=True, btc_move_pct=-0.9)
    assert sj.record_scan(**kw) == 2
    assert sj.record_scan(**kw) == 0  # same bar again: no duplicates
    rows = {r["symbol"]: r for r in sj.fetch_rows(24, now_ms=T0 + M15_MS)}
    assert set(rows) == {"AAAUSDT", "BBBUSDT"}
    assert rows["BBBUSDT"]["category"] == "Вход вдогонку" and rows["BBBUSDT"]["in_storm"] == 1
    assert "N2" in rows["AAAUSDT"]["code"] or "Anti" in rows["AAAUSDT"]["code"]


def _candles(rows, t_first):
    return pd.DataFrame({"timestamp": [t_first + i * M15_MS for i in range(len(rows))],
                         "open": [r[0] for r in rows], "high": [r[1] for r in rows],
                         "low": [r[2] for r in rows], "close": [r[3] for r in rows]})


def test_resolve_and_report(tmp_path):
    sj = SkippedJournal(tmp_path / "skipped.db", CFG)
    sj.record_scan(long_evals={}, short_evals={"BBBUSDT": _ev("BBBUSDT", "SHORT", "SHORT", "SHORT", price=100.0)},
                   executor_skips={("BBBUSDT", "SHORT"): "BTC_CHASE"}, opened_pairs=[], cfg_filters=CFG["filters"],
                   in_storm=True, btc_move_pct=-1.0)
    # candles: signal bar + 6 later bars falling ~5% -> TP
    rows = [(100, 100, 100, 100)] + [(100 - i, 100.2 - i, 99.5 - i, 99.8 - i) for i in range(1, 7)]
    df = _candles(rows, T0)
    now_ms = T0 + 8 * M15_MS
    assert sj.resolve_pending(lambda s, lim: df, now_ms=now_ms) == 1
    r = sj.fetch_rows(24, now_ms=now_ms)[0]
    assert r["outcome"] in ("TP", "Trail") and r["pnl_pct"] > 0 and r["resolved"] == 1
    txt = sj.format_report(24, now_ms=now_ms)
    assert "Вход вдогонку" in txt and "BBB" in txt


def test_disabled_without_path_and_never_raises(tmp_path):
    sj = SkippedJournal(None, CFG)
    assert sj.enabled is False
    assert sj.record_scan(long_evals={}, short_evals={}) == 0
    assert "выключен" in sj.format_report()
    bad = SkippedJournal(tmp_path / "x.db", CFG)
    assert bad.record_scan(long_evals={"A": object()}, short_evals={}) == 0  # garbage in -> no crash


def test_only_working_coins_and_side_recorded(tmp_path):
    sj = SkippedJournal(tmp_path / "skipped.db", CFG)
    shorts = {
        "AAAUSDT": _ev("AAAUSDT", "SHORT", "SHORT", "SHORT"),   # works in storm -> stored
        "ETHUSDT": _ev("ETHUSDT", "SHORT", "SHORT", "SHORT"),   # storm-blocked coin -> hidden
    }
    longs = {"XMRUSDT": _ev("XMRUSDT", "LONG", "LONG", None, "REGIME")}  # long while BTC short -> hidden
    skips = {("AAAUSDT", "SHORT"): "BTC_CHASE", ("ETHUSDT", "SHORT"): "BTC_CHASE"}
    kw = dict(long_evals=longs, short_evals=shorts, executor_skips=skips, opened_pairs=[],
              cfg_filters=CFG["filters"], in_storm=True, btc_move_pct=-0.9,
              storm_hidden=["ETHUSDT"], disabled_keys=[], allow_long=False, allow_short=True)
    assert sj.record_scan(**kw) == 1
    assert {r["symbol"] for r in sj.fetch_rows(24, now_ms=T0 + M15_MS)} == {"AAAUSDT"}
    # old rows of a now-hidden coin are purged on the next scan
    sj.record_scan(**{**kw, "storm_hidden": ["AAAUSDT"]})
    assert {r["symbol"] for r in sj.fetch_rows(24, now_ms=T0 + M15_MS)} == {"ETHUSDT"}  # AAA purged, ETH now allowed


def test_other_direction_signal_not_recorded(tmp_path):
    sj = SkippedJournal(tmp_path / "skipped.db", CFG)
    # short-list coin whose key produced a LONG raw signal (blocked by only_short): not a real skip
    shorts = {
        "AAAUSDT": _ev("AAAUSDT", "LONG", "LONG", None, "Direction Mode (only_short)"),
        "BBBUSDT": _ev("BBBUSDT", "SHORT", "SHORT", None, "N2 Anti-Climax (ADX15=41.0>=40)"),
    }
    kw = dict(long_evals={}, short_evals=shorts, executor_skips={}, opened_pairs=[],
              cfg_filters=CFG["filters"], in_storm=False, btc_move_pct=0.0,
              disabled_keys=[], allow_long=False, allow_short=True)
    assert sj.record_scan(**kw) == 1
    assert {r["symbol"] for r in sj.fetch_rows(24, now_ms=T0 + M15_MS)} == {"BBBUSDT"}
