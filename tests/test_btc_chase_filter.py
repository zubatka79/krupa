import json
from pathlib import Path

import pandas as pd

from ai_trader_v2.btc_chase_filter import M15_MS, ChaseConfig, btc_move_last_closed, chase_blocks

CFG = ChaseConfig(enabled=True, bars=4, max_move_pct=0.7)


def _df(closes, t0=1_795_000_000_000):
    return pd.DataFrame({"timestamp": [t0 + i * M15_MS for i in range(len(closes))], "close": closes})


def test_move_uses_closed_bars_only_and_blocks_chase():
    # 6 closed bars: 100 -> 101 (last 4 bars +1.0%), plus a forming bar crashing that must be ignored
    df = _df([100.0, 100.0, 100.2, 100.5, 100.8, 101.0, 90.0])
    now_ms = 1_795_000_000_000 + 6 * M15_MS + 60_000  # inside the 7th (forming) bar
    mv = btc_move_last_closed(df, now_ms, CFG)
    assert abs(mv - 1.0) < 1e-9
    assert chase_blocks("LONG", mv, CFG) is True      # BTC already +1.0% -> no chasing longs
    assert chase_blocks("SHORT", mv, CFG) is False
    assert chase_blocks("SHORT", -0.8, CFG) is True   # BTC already -0.8% -> no chasing shorts
    assert chase_blocks("LONG", 0.7, CFG) is False    # strictly greater than the limit


def test_fail_open_and_disabled():
    assert btc_move_last_closed(None, 0, CFG) is None
    assert btc_move_last_closed(_df([100.0, 101.0]), 1_795_000_000_000 + 10 * M15_MS, CFG) is None
    assert chase_blocks("LONG", None, CFG) is False
    assert chase_blocks("LONG", 5.0, ChaseConfig(enabled=False)) is False


def test_live_config_enables_chase_filter():
    cfg = json.loads((Path(__file__).resolve().parents[1] / "ai_trader_v2" / "config_ai_trader.json").read_text())
    assert cfg["btc_chase_filter"] == {"enabled": True, "bars": 4, "max_move_pct": 0.7}
