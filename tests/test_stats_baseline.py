import tempfile
import unittest
from pathlib import Path

from ai_trader_v2.journal import VikaJournal


def _ins(j, closed_at, pnl, reason):
    with j._lock, j._connect() as c:
        c.execute(
            "INSERT INTO positions (symbol, side, key_name, status, entry_price, qty, margin_usd, leverage,"
            " tp_price, sl_price, be_trigger_price, be_lock_price, entry_bar_ts, opened_at, closed_at, pnl_usd, exit_reason)"
            " VALUES ('ADAUSDT','LONG','K1','CLOSED',1,1,1,10,1,1,1,1,0,0,?,?,?)",
            (closed_at, pnl, reason),
        )


class TestStatsBaseline(unittest.TestCase):
    def test_reset_counts_only_new_trades_and_keeps_history_and_locks(self):
        with tempfile.TemporaryDirectory() as d:
            j = VikaJournal(Path(d) / "j.db")
            _ins(j, 1000, -50.0, "HARD_SL")
            _ins(j, 2000, -99.0, "HARD_SL")
            j.set_kv("ac_pause_SHORT", "9999999999999")
            self.assertEqual(j.get_total_realized_stats()["trades"], 2)
            j.reset_stats_baseline(now_ms=3000)
            s = j.get_total_realized_stats()
            self.assertEqual((s["trades"], s["pnl_usd"], s["sl"]), (0, 0.0, 0))
            _ins(j, 4000, 10.0, "TP")
            self.assertEqual(j.get_total_realized_stats()["trades"], 1)
            self.assertEqual(j.get_total_realized_stats(since_baseline=False)["trades"], 3)
            self.assertEqual(j.get_kv("ac_pause_SHORT"), "9999999999999")


if __name__ == "__main__":
    unittest.main()
