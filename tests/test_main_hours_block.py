"""Main bot takes no new entries when the signal bar opens 08:00-11:45 UTC; own coins are not affected."""
import json
from pathlib import Path

from ai_trader_v2.btc_chase_filter import hours_block

ROOT = Path(__file__).resolve().parents[1]
CFG = {"enabled": True, "utc_hours": [8, 9, 10, 11]}
H = 3_600_000
DAY = 20_000 * 24 * H


def test_blocked_window_edges():
    assert not hours_block(DAY + 8 * H - 1, CFG)
    assert hours_block(DAY + 8 * H, CFG)
    assert hours_block(DAY + 12 * H - 1, CFG)
    assert not hours_block(DAY + 12 * H, CFG)


def test_disabled_or_unknown_never_blocks():
    assert not hours_block(DAY + 9 * H, {"enabled": False, "utc_hours": [9]})
    assert not hours_block(DAY + 9 * H, None)
    assert not hours_block(0, CFG)


def test_live_config_and_own_coins_untouched():
    cfg = json.loads((ROOT / "ai_trader_v2" / "config_ai_trader.json").read_text())
    assert cfg["main_hours_block"] == CFG
    src = (ROOT / "ai_trader_v2" / "run_ai_trader.py").read_text()
    own = src[src.index("def _check_own_coins"):src.index("def _check_own_coins") + 6000].split("\n    def ")[0]
    assert "hours_block" not in own
