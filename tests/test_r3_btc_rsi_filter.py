"""R3 BTC RSI filter: direction logic, closed-bar handling, fail-open, config switch, live config wiring."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader_v2.btc_rsi_filter import M15_MS, R3Config, btc_rsi_last_closed, btc_rsi_series, r3_blocks

ROOT = Path(__file__).resolve().parent.parent
ON = R3Config(enabled=True)


def _df(closes, t0=1_700_000_000_000):
    n = len(closes)
    return pd.DataFrame({"timestamp": t0 + np.arange(n, dtype=np.int64) * M15_MS, "close": np.asarray(closes, float)})


def test_long_blocked_when_btc_weak_and_passes_when_strong():
    assert r3_blocks("LONG", 45.0, ON) is True
    assert r3_blocks("LONG", 48.98, ON) is True
    assert r3_blocks("LONG", 49.5, ON) is False
    assert r3_blocks("LONG", 55.0, ON) is False


def test_short_blocked_when_btc_rising_and_passes_when_falling():
    assert r3_blocks("SHORT", 55.0, ON) is True
    assert r3_blocks("SHORT", 51.02, ON) is True
    assert r3_blocks("SHORT", 50.5, ON) is False
    assert r3_blocks("SHORT", 45.0, ON) is False


def test_neutral_zone_passes_both_sides():
    for rsi in (49.5, 50.0, 50.5):
        assert r3_blocks("LONG", rsi, ON) is False
        assert r3_blocks("SHORT", rsi, ON) is False


def test_fail_open_and_disabled_never_block():
    assert r3_blocks("LONG", None, ON) is False
    assert r3_blocks("SHORT", None, ON) is False
    off = R3Config(enabled=False)
    assert r3_blocks("LONG", 10.0, off) is False
    assert r3_blocks("SHORT", 90.0, off) is False
    assert r3_blocks("", 10.0, ON) is False


def test_short_or_missing_data_returns_none():
    assert btc_rsi_last_closed(None, 0, ON) is None
    assert btc_rsi_last_closed(_df([]), 0, ON) is None
    d = _df(np.linspace(100, 110, 300))
    assert btc_rsi_last_closed(d, int(d.timestamp.iloc[-1]) + M15_MS, ON) is None  # < min_bars


def test_forming_bar_is_ignored():
    rng = np.random.default_rng(1)
    closes = 30000 + np.cumsum(rng.normal(0, 30, 1001))
    d = _df(closes)
    last_closed_ts = int(d.timestamp.iloc[-2])
    now = last_closed_ts + M15_MS + 5_000  # last row is still forming
    got = btc_rsi_last_closed(d, now, ON)
    want = btc_rsi_series(closes[:-1], 56)[-1]
    assert abs(got - want) < 1e-9


def test_rsi_direction_sanity():
    up = _df(np.linspace(100, 200, 1000))
    dn = _df(np.linspace(200, 100, 1000))
    now = int(up.timestamp.iloc[-1]) + M15_MS
    assert btc_rsi_last_closed(up, now, ON) > 90
    assert btc_rsi_last_closed(dn, now, ON) < 10


def test_live_config_has_r3_enabled_with_tested_parameters():
    cfg = json.loads((ROOT / "ai_trader_v2" / "config_ai_trader.json").read_text())
    r3 = R3Config.from_cfg(cfg.get("r3_btc_rsi_filter"))
    assert r3.enabled is True
    assert r3.period == 56
    assert abs(r3.threshold - 48.98) < 1e-9
    assert r3.bars >= r3.min_bars >= 600


def test_variant_b_short_keys():
    cfg = json.loads((ROOT / "ai_trader_v2" / "config_ai_trader.json").read_text())
    want = {
        "ETHUSDT": "K8_SUPERTREND_BO",
        "1000PEPEUSDT": "K8_SUPERTREND_BO",
        "DOTUSDT": "N2_BB_SQZ_REJECT_S",
        "OPUSDT": "N1_EMA20_RECLAIM_S",
    }
    for section in ("short_coins", "coins"):
        got = {c["symbol"]: c["key"] for c in cfg[section]}
        for sym, key in want.items():
            assert got[sym] == key, (section, sym, got[sym])


def test_daily_loss_limit_is_8pct():
    for p in (ROOT / "ai_trader_v2" / "config_ai_trader.json", ROOT / "ai_trader_v2_long" / "config_long_trader.json"):
        assert json.loads(p.read_text())["daily_loss_limit_pct"] == 8.0


def test_telegram_r3_line_display_only():
    from types import SimpleNamespace
    from ai_trader_v2.telegram_ui import VikaTelegramUI

    def line(status):
        return VikaTelegramUI._r3_line(SimpleNamespace(get_r3_status=(lambda: status)))

    assert VikaTelegramUI._r3_line(SimpleNamespace(get_r3_status=None)) is None
    assert "выкл" in line((False, 60.0, 48.98))
    assert "ждёт данных" in line((True, None, 48.98))
    up = line((True, 56.3, 48.98))  # BTC rising: shorts blocked, longs allowed
    assert "56.3" in up and "LONG ✅" in up and "SHORT ⛔" in up
    dn = line((True, 44.0, 48.98))  # BTC falling: longs blocked, shorts allowed
    assert "LONG ⛔" in dn and "SHORT ✅" in dn
    mid = line((True, 50.0, 48.98))
    assert "LONG ✅" in mid and "SHORT ✅" in mid


def test_diagnostics_knows_r3_skip_reason():
    from ai_trader_v2.diagnostics import classify_and_humanize_reason

    cat, detail = classify_and_humanize_reason("R3_BTC_RSI")
    assert "R3" in cat and "R3" in detail
