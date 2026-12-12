import json
from pathlib import Path

from ai_trader_v2.l2_market_data import BtcL2Regime
from ai_trader_v2.telegram_ui import VikaTelegramUI

ROOT = Path(__file__).resolve().parents[1]


def _reg(atr, storm, thr):
    return BtcL2Regime(bar_ts_4h=0, close_4h=1, ema20_4h=1, ema50_4h=1, v1_long=False, v1_short=True,
                       day_ts_1d=0, close_1d=1, ema20_1d=2, d1_dir=-1, atr1d_pct=atr, in_storm=storm, storm_thr=thr)


def test_config_storm_threshold_is_6():
    cfg = json.loads((ROOT / "ai_trader_v2" / "config_ai_trader.json").read_text(encoding="utf-8"))
    assert float(cfg["storm_atr1d_threshold_pct"]) == 6.0


def test_mode_label_uses_threshold():
    assert "&gt; 6%" in _reg(7.77, True, 6.0).mode_label
    assert "ШТОРМ" not in _reg(5.0, False, 6.0).mode_label


def test_entry_z_text():
    assert VikaTelegramUI._entry_z_txt({"filters_json": json.dumps({"retail_ls_z": -1.23})}) == " | z на входе: <code>-1.23</code>"
    assert VikaTelegramUI._entry_z_txt({"filters_json": None}) == ""
    assert VikaTelegramUI._entry_z_txt({"filters_json": "bad"}) == ""
