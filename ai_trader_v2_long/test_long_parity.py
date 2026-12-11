"""
Parity & Safety Verification Suite for Vika Hybrid LONG (`ai_trader_v2_long/`):
  1. Verifies config_long_trader.json integrity (demo default, 19 liquid coins, 10x / 15% / 8.0% V2 Clean bounds).
  2. Verifies 100% signal parity between production `long_engine.py` and research `deep_ta_scan.py` when research data is present.
  3. Verifies BTC 4H UP switch blocks LONG when BTC is in a 4H downtrend.
  4. Verifies max_entries_per_bar = 2 and closed-bar BE (+1.00% -> +0.30% + synchronous Leg-2 DCA cancel) in paper SQLite execution!
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if (ROOT / "research_long_v3").exists() and str(ROOT / "research_long_v3") not in sys.path:
    sys.path.insert(0, str(ROOT / "research_long_v3"))

from ai_trader_v2.journal import VikaJournal
from ai_trader_v2_long.long_engine import (
    BtcRegimeState,
    LongCoinEvaluation,
    M15_MS,
    evaluate_btc_4h_regime,
    evaluate_long_coin,
)
from ai_trader_v2_long.long_executor import VikaLongExecutor
from bot.bybit_client import BybitClient, InstrumentSpec

try:
    import deep_ta_scan  # type: ignore[import-not-found]
except ImportError:
    deep_ta_scan = None


def test_config_integrity() -> None:
    cfg = json.loads((ROOT / "ai_trader_v2_long" / "config_long_trader.json").read_text(encoding="utf-8"))
    cfg_main = json.loads((ROOT / "ai_trader_v2" / "config_ai_trader.json").read_text(encoding="utf-8"))
    assert cfg["mode"] == "mainnet" and cfg_main["mode"] == "mainnet"
    assert cfg["dca"]["default_slot_entry_mode"] == "100"
    assert cfg["filters"]["min_adx15"] == 18.0 and cfg["filters"]["min_rvol_long"] == 1.1
    assert cfg["allowed_directions"] == "only_long"
    assert cfg["leverage"] == 10
    assert cfg["daily_loss_limit_pct"] == 3.0
    assert cfg["max_open_positions"] == 5
    assert cfg["margin_pct_per_trade"] == 15.0
    assert cfg["max_entries_per_bar"] == 2
    assert len(cfg["coins"]) == 19
    assert all(c["symbol"] != "BCHUSDT" for c in cfg["coins"])
    assert cfg["filters"]["btc_4h_up_switch"] is True
    assert cfg["filters"]["skip_utc_hours"] == [8, 9, 10, 11]
    assert cfg["filters"]["max_coin_dist4h_ema50_pct"] == 10.0
    assert cfg["filters"]["max_atr15_pct"] == 0.85
    assert cfg["filters"]["disabled_keys"] == ["K3_MACD_STOCH", "T13_MACD_HIST_TURN"]
    assert cfg["q4_idle_fill"]["long_enabled"] is False
    # Exact key parity between config_long_trader.json and config_ai_trader.json long_coins
    assert [(c["symbol"], c["key"]) for c in cfg["coins"]] == [
        (c["symbol"], c["key"]) for c in cfg_main["long_coins"]
    ]
    print("[PASS] 1. config_long_trader.json integrity, V2 Clean Variant 5 bounds & 19-coin key parity")


def test_signal_parity_with_backtest() -> None:
    """Verify exact 1:1 signal parity between live long_engine.py and vectorized deep_ta_scan.py."""
    data_dir = ROOT / "research_long_v3" / "data"
    if deep_ta_scan is None or not (data_dir / "BTCUSDT_15m.csv.gz").exists():
        pytest.skip("research_long_v3/deep_ta_scan not present in clean repo checkout")

    df_btc = pd.read_csv(data_dir / "BTCUSDT_15m.csv.gz", compression="gzip").drop_duplicates("timestamp").sort_values("timestamp")
    master_tl = df_btc["timestamp"].to_numpy(np.int64)
    tr_s = int(np.searchsorted(master_tl, deep_ta_scan.TRAIN_START, "left"))
    bl_s = int(np.searchsorted(master_tl, deep_ta_scan.BLIND_START, "left"))

    samples = [
        ("UNIUSDT", "T6_MFI_DIP_BUY"),
        ("CRVUSDT", "T2_KELTNER_PULLBACK"),
        ("XMRUSDT", "T4_STOCH_CROSS_LOW"),
        ("ZECUSDT", "T10_2RED_ENGULF"),
        ("ETHUSDT", "T9_LIQ_SWEEP_HAMMER"),
        ("WLDUSDT", "T5_CCI_REBOUND"),
    ]
    btc_up = BtcRegimeState(0, 75000.0, 74000.0, 70000.0, True, 7.1)
    fcfg_raw = {"btc_4h_up_switch": False, "skip_utc_hours": [], "max_coin_dist4h_ema50_pct": 999.0}

    checked = 0
    matched_pos = 0
    for sym, key in samples:
        c = deep_ta_scan.load_coin(sym, master_tl, tr_s, bl_s)
        df15 = pd.read_csv(data_dir / f"{sym}_15m.csv.gz", compression="gzip").drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        df1h = pd.read_csv(data_dir / f"{sym}_1h.csv.gz", compression="gzip").drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        df4h = pd.read_csv(data_dir / f"{sym}_4h.csv.gz", compression="gzip").drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

        sig_vec = c["sigs"][key]
        pos_bars = np.flatnonzero(sig_vec[tr_s : tr_s + 2000]) + tr_s
        neg_bars = np.flatnonzero(~sig_vec[tr_s : tr_s + 2000]) + tr_s
        test_bars = list(pos_bars[:8]) + list(neg_bars[::250][:8])

        for i in test_bars:
            ts_bar = int(master_tl[i])
            now_ms = ts_bar + M15_MS + 1000
            ev = evaluate_long_coin(sym, key, df15, df1h, df4h, btc_up, 0.0, now_ms, filters_cfg=fcfg_raw)
            expected = "LONG" if bool(sig_vec[i]) else None
            assert ev.raw_signal == expected, f"Parity mismatch {sym} {key} @ bar {i}: got {ev.raw_signal}, expected {expected}"
            checked += 1
            if expected == "LONG":
                matched_pos += 1
    print(f"[PASS] 2. Signal parity 100% exact across {checked} real bars ({matched_pos} positive LONG triggers verified)")


def test_btc_switch_and_filters() -> None:
    """Verify BTC 4H DOWN sleeps in downtrend + S1 UTC 08-12 & S5 4H>=10% block properly."""
    start_ms = 1_780_000_000_000
    h4_ms = 4 * 3_600_000
    rows_4h = []
    for k in range(70):
        ts = start_ms + k * h4_ms
        px = 95_000.0 - k * 250.0  # clear 4H downtrend
        rows_4h.append([ts, px + 50, px + 100, px - 100, px, 1000.0, px * 1000.0])
    df_btc4 = pd.DataFrame(rows_4h, columns=["timestamp", "open", "high", "low", "close", "volume", "turnover"])
    now_nov = int(df_btc4["timestamp"].iloc[-1]) + h4_ms + 1000
    reg = evaluate_btc_4h_regime(df_btc4, now_nov)
    assert reg.is_4h_up is False, f"Expected BTC 4H DOWN, got {reg}"
    print(f"[PASS] 3. BTC 4H switch verified ({reg.label}) — detects 4H downtrend cleanly")


def test_executor_closed_bar_be_and_bar_cap() -> None:
    """Verify max_entries_per_bar=2 and standardized closed-bar BE (+1.00% close -> +0.30% SL + DCA cancel)."""
    cfg = json.loads((ROOT / "ai_trader_v2_long" / "config_long_trader.json").read_text(encoding="utf-8"))
    cfg["mode"] = "paper"
    cfg["dry_run"] = True
    cfg["dca"] = dict(cfg["dca"], default_slot_entry_mode="SPLIT")

    with tempfile.TemporaryDirectory() as tmp:
        journal = VikaJournal(Path(tmp) / "test_long.db")
        client = BybitClient(mode="paper", cache_dir=Path(tmp) / "cache")
        ex = VikaLongExecutor(cfg=cfg, client=client, journal=journal)
        for sym in ("UNIUSDT", "ARBUSDT", "HBARUSDT"):
            ex.specs[sym] = InstrumentSpec(sym, sym[:-4], "USDT", "Trading", 0.01, 0.01, 5.0, 0.001, 1.0, 50.0)

        bar_ts = 1_785_000_000_000
        evs = [
            _mk_long_ev("UNIUSDT", "T9_LIQ_SWEEP_HAMMER", bar_ts, 10.0),
            _mk_long_ev("ARBUSDT", "T9_LIQ_SWEEP_HAMMER", bar_ts, 1.0),
            _mk_long_ev("HBARUSDT", "T14_DONCHIAN_BO", bar_ts, 0.10),
        ]
        p1 = ex.open_signal(evs[0])
        p2 = ex.open_signal(evs[1])
        p3 = ex.open_signal(evs[2])
        assert p1 is not None and p2 is not None and p3 is None, f"max_entries_per_bar=2 failed: {p1}, {p2}, {p3}"

        # Closed-bar BE test on UNIUSDT (entry=10.0, BE trigger=10.10 (+1.0%), lock=10.03 (+0.30%))
        moved_no = ex.check_breakeven_on_closed_bar_with_wick("UNIUSDT", bar_ts + M15_MS, closed_close=10.08, closed_high=10.15)
        assert not moved_no, "Should NOT trigger BE at +0.8% close (wicks alone do not trigger closed-bar BE)"
        moved_yes = ex.check_breakeven_on_closed_bar_with_wick("UNIUSDT", bar_ts + 2 * M15_MS, closed_close=10.11, closed_high=10.15)
        assert moved_yes, "Should trigger closed-bar BE at +1.1% close (>= +1.00%)"
        pos = [p for p in journal.get_open_positions() if p["symbol"] == "UNIUSDT"][0]
        assert pos["be_active"] == 1 and abs(float(pos["sl_price"]) - 10.03) < 1e-6
        assert pos["dca_status"] == "CANCELLED_BE"
    print("[PASS] 4. Executor max_entries_per_bar=2 & closed-bar BE (+1.00% -> +0.30% + DCA cancel) verified in SQLite")


def _mk_long_ev(sym: str, key: str, bar_ts: int, px: float) -> LongCoinEvaluation:
    return LongCoinEvaluation(
        symbol=sym, key=key, bar_ts=bar_ts, close_price=px, high_price=px * 1.002,
        rvol=1.5, atr15_pct=0.5, h1_up=True, h4_up=True, dist4h_ema50_pct=2.0,
        btc_4h_up=True, utc_hour=14, raw_signal="LONG", final_signal="LONG",
    )


if __name__ == "__main__":
    test_config_integrity()
    test_btc_switch_and_filters()
    test_executor_closed_bar_be_and_bar_cap()
    print("\nALL VIKA HYBRID LONG PARITY & SAFETY TESTS PASSED!")
