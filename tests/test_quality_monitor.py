"""Quality monitor: rolling WR / hard-stop rate vs backtest (display and alerts only)."""
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from ai_trader_v2 import quality_monitor as QM
from ai_trader_v2.journal import VikaJournal

CFG = QM.QualityConfig()


def _ms(y, mo, d, h=0):
    return int(datetime(y, mo, d, h, tzinfo=timezone.utc).timestamp() * 1000)


def test_line_waits_for_enough_trades():
    line = QM.format_line({"trades": 7, "wr": 100.0, "sl_rate": 0.0}, CFG)
    assert "набирается" in line and "7/20" in line


def test_line_shows_live_vs_backtest():
    ok = QM.format_line({"trades": 50, "wr": 90.0, "sl_rate": 8.0}, CFG)
    assert "WR <code>90.0%</code> (тест 88.5%)" in ok and "стопы <code>8.0%</code> (тест 11.4%)" in ok and "🟢" in ok
    bad = QM.format_line({"trades": 50, "wr": 80.0, "sl_rate": 18.0}, CFG)
    assert "🔴" in bad


def test_alert_once_on_drop_and_once_on_recovery():
    low = {"trades": 50, "wr": 80.0, "sl_rate": 18.0}
    active, msg = QM.evaluate_alert(low, CFG, False)
    assert active is True and "УПАЛО" in msg
    active, msg = QM.evaluate_alert(low, CFG, True)  # still low: no repeat
    assert active is True and msg is None
    edge = {"trades": 50, "wr": 82.5, "sl_rate": 12.0}  # above 82 but inside recovery margin: still active, silent
    assert QM.evaluate_alert(edge, CFG, True) == (True, None)
    good = {"trades": 50, "wr": 86.0, "sl_rate": 10.0}
    active, msg = QM.evaluate_alert(good, CFG, True)
    assert active is False and "восстановилось" in msg


def test_no_alert_with_few_trades_or_disabled():
    low_few = {"trades": 10, "wr": 50.0, "sl_rate": 40.0}
    assert QM.evaluate_alert(low_few, CFG, False) == (False, None)
    off = QM.QualityConfig(enabled=False)
    assert QM.evaluate_alert({"trades": 50, "wr": 50.0, "sl_rate": 40.0}, off, False) == (False, None)


def test_weekly_report_monday_once_per_week():
    mon_early = _ms(2026, 12, 14, 5)  # Monday 05:00 UTC: too early
    mon_late = _ms(2026, 12, 14, 9)
    wed = _ms(2026, 12, 16, 12)
    assert QM.weekly_due(mon_early, "", CFG)[0] is False
    due, key = QM.weekly_due(mon_late, "", CFG)
    assert due is True
    assert QM.weekly_due(wed, key, CFG)[0] is False  # already sent this week
    assert QM.weekly_due(wed, "2026-W49", CFG)[0] is True  # missed Monday (bot was down): catch up


def test_journal_rolling_quality_uses_last_n_closed():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "q.db"
        j = VikaJournal(db)
        conn = sqlite3.connect(db)
        cols = ("symbol, side, key_name, status, entry_price, qty, margin_usd, leverage, tp_price, sl_price, "
                "be_trigger_price, be_lock_price, entry_bar_ts, opened_at, closed_at, exit_reason, pnl_usd")
        rows = []
        # 10 old losers (outside window of 5), then 4 winners + 1 hard SL, plus one SYNC_MISSING to ignore
        for i in range(10):
            rows.append(("DOTUSDT", "SHORT", "K", "CLOSED", 1, 1, 1, 10, 1, 1, 1, 1, 0, 0, 1000 + i, "HARD_SL", -5.0))
        for i in range(4):
            rows.append(("DOTUSDT", "SHORT", "K", "CLOSED", 1, 1, 1, 10, 1, 1, 1, 1, 0, 0, 2000 + i, "TRAIL", 3.0))
        rows.append(("DOTUSDT", "SHORT", "K", "CLOSED", 1, 1, 1, 10, 1, 1, 1, 1, 0, 0, 3000, "HARD_SL", -5.0))
        rows.append(("DOTUSDT", "SHORT", "K", "CLOSED", 1, 1, 1, 10, 1, 1, 1, 1, 0, 0, 4000, "SYNC_MISSING", 0.0))
        conn.executemany(f"INSERT INTO positions ({cols}) VALUES ({','.join('?' * 17)})", rows)
        conn.commit()
        conn.close()
        q = j.get_rolling_quality(5)
        assert q == {"trades": 5, "wr": 80.0, "sl_rate": 20.0}


def test_reset_daily_stop_only_keeps_other_pauses():
    with tempfile.TemporaryDirectory() as tmp:
        j = VikaJournal(Path(tmp) / "d.db")
        j.ensure_daily_state(500.0)
        j.mark_daily_halted(True)
        j.set_kv("ac_pause_SHORT", str(10**15))
        j.set_kv("prob_until_DOTUSDT", str(10**15))
        assert j.is_daily_halted() is True
        assert j.reset_daily_stop_only(480.0) is True
        assert j.is_daily_halted() is False
        st = j.ensure_daily_state(480.0)
        assert st["start_equity"] == 480.0 and st["halted"] is False
        assert j.get_kv("ac_pause_SHORT") == str(10**15)  # AC pause untouched
        assert j.get_kv("prob_until_DOTUSDT") == str(10**15)  # probation untouched
        assert j.reset_daily_stop_only(470.0) is False  # nothing active: start equity unchanged
        assert j.ensure_daily_state(470.0)["start_equity"] == 480.0


def test_status_keyboard_shows_daily_only_button_when_halted():
    from types import SimpleNamespace
    from ai_trader_v2.telegram_ui import VikaTelegramUI

    def kb(halted):
        journal = SimpleNamespace(
            get_deposit_pct_mode=lambda: 100, get_storm_slot_pct_mode=lambda: 50, is_daily_halted=lambda: halted,
            get_ac_pause_until_ms=lambda sd: 0,
        )
        k = VikaTelegramUI._status_inline_keyboard(SimpleNamespace(journal=journal, _news_freezes=lambda: []))
        return [b["callback_data"] for row in k["inline_keyboard"] for b in row]

    assert "reset_daily_prompt" in kb(True)
    assert "reset_daily_prompt" not in kb(False)
    assert "reset_locks_prompt" in kb(True) and "reset_locks_prompt" in kb(False)


def test_rolling_quality_counts_from_stats_reset_like_total():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "r.db"
        j = VikaJournal(db)
        conn = sqlite3.connect(db)
        cols = ("symbol, side, key_name, status, entry_price, qty, margin_usd, leverage, tp_price, sl_price, "
                "be_trigger_price, be_lock_price, entry_bar_ts, opened_at, closed_at, exit_reason, pnl_usd")
        rows = [("DOTUSDT", "SHORT", "K", "CLOSED", 1, 1, 1, 10, 1, 1, 1, 1, 0, 0, 1000 + i, "HARD_SL", -5.0) for i in range(4)]
        rows += [("DOTUSDT", "SHORT", "K", "CLOSED", 1, 1, 1, 10, 1, 1, 1, 1, 0, 0, 5000 + i, "TRAIL", 3.0) for i in range(11)]
        conn.executemany(f"INSERT INTO positions ({cols}) VALUES ({','.join('?' * 17)})", rows)
        conn.commit()
        conn.close()
        j.reset_stats_baseline(now_ms=2000)  # the 4 old losers are before the reset
        q = j.get_rolling_quality(50)
        assert q["trades"] == j.get_total_realized_stats()["trades"] == 11
        assert q["wr"] == 100.0 and q["sl_rate"] == 0.0


def test_clear_ac_pause_only_that_side():
    import time as _t
    with tempfile.TemporaryDirectory() as tmp:
        j = VikaJournal(Path(tmp) / "p.db")
        until = int(_t.time() * 1000) + 3_600_000
        j.set_ac_pause_until_ms("SHORT", until)
        j.set_ac_pause_until_ms("LONG", until)
        j.set_coin_sl_cooldown_until_ms("ENAUSDT", until)
        assert j.clear_ac_pause("SHORT") is True
        assert j.get_ac_pause_until_ms("SHORT") == 0
        assert j.get_ac_pause_until_ms("LONG") == until  # other side untouched
        assert j.get_coin_sl_cooldown_until_ms("ENAUSDT") == until  # coin cooldown untouched
        assert j.clear_ac_pause("SHORT") is False


def test_status_keyboard_shows_unpause_button_only_when_paused():
    import time as _t
    from types import SimpleNamespace
    from ai_trader_v2.telegram_ui import VikaTelegramUI

    def kb(short_until):
        journal = SimpleNamespace(
            get_deposit_pct_mode=lambda: 100, get_storm_slot_pct_mode=lambda: 50, is_daily_halted=lambda: False,
            get_ac_pause_until_ms=lambda sd: short_until if sd == "SHORT" else 0,
        )
        k = VikaTelegramUI._status_inline_keyboard(SimpleNamespace(journal=journal, _news_freezes=lambda: []))
        return [b["callback_data"] for row in k["inline_keyboard"] for b in row]

    assert "ac_un:SHORT" in kb(int(_t.time() * 1000) + 60_000) and "ac_un:LONG" not in kb(int(_t.time() * 1000) + 60_000)
    assert "ac_un:SHORT" not in kb(0)
