import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_trader_v2 import eq_filter as EQF

M15 = 15 * 60 * 1000


def _candles(lows_at=(1500, 1560), level=99.5, n=1700):
    c = np.full(n, 100.0); h = c + 0.2; low = c - 0.2
    h -= np.arange(n) * 1e-6; low += np.arange(n) * 1e-6  # no accidental pivots
    for i in lows_at:
        low[i] = level
    return pd.DataFrame({"timestamp": np.arange(n) * M15, "high": h, "low": low, "close": c})


def test_equal_lows_block_short_only():
    df = _candles()
    ts = int(df["timestamp"].iloc[-1])
    assert EQF.blocking_level(df, "SHORT", ts, 1.0) == (True, 99.5)
    assert EQF.blocking_level(df, "SHORT", ts, 0.4)[0] is False  # 0.5% away
    assert EQF.blocking_level(df, "LONG", ts, 0.1)[0] is False


def test_equal_highs_block_long_and_broken_level_is_dropped():
    df = _candles(lows_at=())
    df.loc[[1500, 1560], "high"] = 100.6
    ts = int(df["timestamp"].iloc[-1])
    assert EQF.blocking_level(df, "LONG", ts, 1.0) == (True, 100.6)
    df.loc[1600, ["high", "close"]] = [101.2, 101.0]  # close above -> level gone
    assert EQF.blocking_level(df, "LONG", ts, 1.0)[0] is False


def test_bars_after_signal_are_ignored_and_short_history_raises():
    df = _candles()
    ts = int(df["timestamp"].iloc[1499])
    assert EQF.blocking_level(df, "SHORT", ts, 1.0)[0] is False  # the two lows are still in the future
    with pytest.raises(ValueError):
        EQF.blocking_level(df.iloc[:500], "SHORT", int(df["timestamp"].iloc[499]), 1.0)


def test_config_enables_filter():
    cfg = json.loads((Path(__file__).parents[1] / "ai_trader_v2" / "config_ai_trader.json").read_text())
    assert cfg["eq_filter"] == {"enabled": True, "dist_pct": 1.0}


def test_executor_skips_entry_at_equal_lows(tmp_path):
    from types import SimpleNamespace

    from tests.test_own_rules import _ex

    ex, journal, _ = _ex(str(tmp_path))
    df = _candles()
    ex.eq_fetcher = lambda sym: df
    ev = SimpleNamespace(symbol="SOLUSDT", key="OWN_SOL_Sc", bar_ts=int(df["timestamp"].iloc[-1]), close_price=100.0,
                         final_signal="SHORT", raw_signal="SHORT", tier=1, rvol=0.0, retail_ls_z=0.0, funding_bps=0.0)
    st = next(s for s in __import__("ai_trader_v2.own_rules", fromlist=["x"]).OwnConfig.from_cfg(ex.cfg["own_coins"]).strategies
              if s.key == "OWN_SOL_Sc")
    assert ex.open_signal(ev, own=st) is None and ex.last_skip_reason == "EQ_LEVEL"
    assert not journal.get_active_positions()
