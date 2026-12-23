import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from ai_trader_v2 import spike_filter as SPK

M15 = 15 * 60 * 1000


def _candles(spike_at=None, share=0.6, n=200):
    vol, buy = [100.0] * n, [50.0] * n
    if spike_at is not None:
        vol[spike_at], buy[spike_at] = 2000.0, 2000.0 * share
    return pd.DataFrame({"timestamp": [i * M15 for i in range(n)], "volume": vol, "taker_buy": buy})


def _ts(df):
    return int(df["timestamp"].iloc[-1])


def test_buy_spike_blocks_short_only():
    df = _candles(spike_at=199)
    assert SPK.blocked(df, "SHORT", _ts(df))[0] is True
    assert SPK.blocked(df, "LONG", _ts(df))[0] is False


def test_sell_spike_blocks_long_only():
    df = _candles(spike_at=199, share=0.4)
    assert SPK.blocked(df, "LONG", _ts(df))[0] is True
    assert SPK.blocked(df, "SHORT", _ts(df))[0] is False


def test_block_expires_and_future_bars_are_ignored():
    df = _candles(spike_at=180)  # the hourly sum holds the spike on bars 180..183, block lasts to 198
    assert SPK.blocked(df, "SHORT", 198 * M15)[0] is True
    assert SPK.blocked(df, "SHORT", 199 * M15)[0] is False
    assert SPK.blocked(df, "SHORT", 179 * M15)[0] is False


def test_missing_bar_raises():
    df = _candles()
    with pytest.raises(ValueError):
        SPK.blocked(df, "SHORT", _ts(df) + M15)
    with pytest.raises(ValueError):
        SPK.blocked(df.drop(index=150), "SHORT", _ts(df))


def test_configs_enable_filter():
    for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
        cfg = json.loads((Path(__file__).parents[1] / "ai_trader_v2" / name).read_text())
        assert cfg["spike_filter"] == {"enabled": True, "vol_mult": 3.0, "buy_share": 0.53,
                                       "sell_share": 0.47, "hold_bars": 16}


def _signal(ex):
    st = next(s for s in __import__("ai_trader_v2.own_rules", fromlist=["x"]).OwnConfig.from_cfg(ex.cfg["own_coins"]).strategies
              if s.key == "OWN_SOL_Sc")
    ev = SimpleNamespace(symbol="SOLUSDT", key="OWN_SOL_Sc", bar_ts=199 * M15, close_price=100.0, final_signal="SHORT",
                         raw_signal="SHORT", tier=1, rvol=0.0, retail_ls_z=0.0, funding_bps=0.0)
    return ev, st


def test_executor_skips_short_on_buy_spike(tmp_path):
    from tests.test_own_rules import _ex

    ex, journal, _ = _ex(str(tmp_path))
    ex.spike_fetcher = lambda: _candles(spike_at=199)
    ev, st = _signal(ex)
    assert ex.open_signal(ev, own=st) is None and ex.last_skip_reason == "BTC_SPIKE"
    assert not journal.get_active_positions()


def test_no_binance_data_does_not_block_and_warns_once(tmp_path):
    from tests.test_own_rules import _ex

    ex, _, _ = _ex(str(tmp_path))
    sent = []
    ex.notify = sent.append

    def boom():
        raise OSError("blocked")

    ex.spike_fetcher = boom
    ev, st = _signal(ex)
    assert ex._spike_share(ev) is None and ex._spike_share(ev) is None
    ex.open_signal(ev, own=st)
    assert ex.last_skip_reason != "BTC_SPIKE"
    assert sum("всплеска" in m for m in sent) == 1
