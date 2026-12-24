"""A restart leaves open positions' leverage alone; the configured one comes back before the next entry."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_audit_fixes import _AuditMockClient, _attach_specs, _load_cfg

from ai_trader_v2.executor import VikaExecutor
from ai_trader_v2.journal import VikaJournal


class _Client(_AuditMockClient):
    def __init__(self) -> None:
        super().__init__()
        self.lev_calls: list[str] = []
        self.fail_positions = False

    def set_leverage(self, symbol: str, leverage: int):
        self.lev_calls.append(symbol)
        return {}

    def get_positions(self, symbol=None):
        if self.fail_positions:
            raise RuntimeError("timeout")
        return super().get_positions(symbol)


class TestKeepOpenLeverage(unittest.TestCase):
    def setUp(self) -> None:
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.client = _Client()
        cfg = _load_cfg()
        cfg.update(dry_run=False, mode="demo")
        self.ex = VikaExecutor(cfg, self.client, VikaJournal(Path(self.tmp.name) / "t.db"))
        _attach_specs(self.ex)
        self.sym = next(iter(self.ex.coin_cfg_map))
        self.client.positions[self.sym] = {"symbol": self.sym, "side": "Sell", "size": "1", "leverage": "5"}

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_open_position_untouched_others_set(self) -> None:
        res = self.ex.ensure_margin_and_leverage()
        self.assertNotIn(self.sym, self.client.lev_calls)
        self.assertEqual(len(self.client.lev_calls), len(self.ex.coin_cfg_map) - 1)
        self.assertTrue(res[self.sym].startswith("OK"))
        self.assertIn(self.sym, self.ex.leverage_kept)

    def test_leverage_restored_after_close(self) -> None:
        self.ex.ensure_margin_and_leverage()
        self.client.positions.clear()
        self.ex.ensure_margin_and_leverage([self.sym])
        self.assertIn(self.sym, self.client.lev_calls)
        self.assertNotIn(self.sym, self.ex.leverage_kept)

    def test_unknown_positions_change_nothing(self) -> None:
        self.client.fail_positions = True
        res = self.ex.ensure_margin_and_leverage()
        self.assertEqual(self.client.lev_calls, [])
        self.assertTrue(res[self.sym].startswith("ERR"))


if __name__ == "__main__":
    unittest.main()
