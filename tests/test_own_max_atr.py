"""SHIB own keys take no entry while the 15m ATR14 is above 1.2% of price."""
import json
from pathlib import Path

import numpy as np

from ai_trader_v2 import own_rules as OR

ROOT = Path(__file__).resolve().parents[1]


def _bars(rng_pct, n=300):
    c = np.full(n, 100.0)
    return {"open": c, "high": c * (1 + rng_pct / 200), "low": c * (1 - rng_pct / 200), "close": c, "volume": np.ones(n)}


def test_atr_pct():
    assert abs(OR.atr_pct(_bars(2.0))[-1] - 2.0) < 1e-9


def test_filter_only_cuts_volatile_bars(monkeypatch):
    cfg = OR.OwnConfig.from_cfg({"strategies": [{"symbol": "SHIB1000USDT", "side": "LONG", "tf_min": 15, "trig": "x", "filt": "none",
                                                  "sl_pct": 6, "tp_pct": 0.6, "max_atr_pct": 1.2}]})
    monkeypatch.setattr(OR, "_rule_series", lambda st, B, b, ts=None: np.ones(len(B["close"]), bool))
    assert OR.signal_series(cfg.strategies[0], _bars(1.0), None).all()
    assert not OR.signal_series(cfg.strategies[0], _bars(2.0), None).any()


def test_live_config():
    cfg = json.loads((ROOT / "ai_trader_v2" / "config_ai_trader.json").read_text())
    st = cfg["own_coins"]["strategies"]
    assert [s.get("max_atr_pct") for s in st if s["symbol"] == "SHIB1000USDT"] == [1.2, 1.2]
    assert not [s for s in st if s["symbol"] != "SHIB1000USDT" and s.get("max_atr_pct")]
