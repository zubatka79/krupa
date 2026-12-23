"""/history N: all trades of the last N days, split into Telegram-sized messages; plain /history is unchanged."""
import tempfile
import time
from pathlib import Path

from ai_trader_v2.executor import VikaExecutor
from ai_trader_v2.journal import VikaJournal
from ai_trader_v2.telegram_ui import VikaTelegramUI
from tests.test_v2_clean_and_audit_hardening import _HardeningClient, _load_cfg

DAY = 86_400_000


def _ui(d, n_recent):
    cfg = _load_cfg()
    j = VikaJournal(str(Path(d) / "j.db"))
    now = int(time.time() * 1000)
    rows = [(now - 5 * DAY + i * 60_000, "OWN_SL" if i % 10 == 0 else "TP", -40.0 if i % 10 == 0 else 5.0) for i in range(n_recent)]
    rows.append((now - 20 * DAY, "HARD_SL", -99.0))
    with j._lock, j._connect() as c:
        for t, why, pnl in rows:
            c.execute("INSERT INTO positions (symbol, side, key_name, status, entry_price, qty, margin_usd, leverage, tp_price, sl_price, "
                      "be_trigger_price, be_lock_price, entry_bar_ts, opened_at, closed_at, exit_price, exit_reason, pnl_usd, pnl_pct) "
                      "VALUES ('LTCUSDT','SHORT','OWN_LTC_S','CLOSED',1,1,75,10,1,1,1,1,?,?,?,1,?,?,?)", (t, t - 3_600_000, t, why, pnl, pnl / 75))
        c.commit()
    ui = VikaTelegramUI(cfg, VikaExecutor(cfg, _HardeningClient(), j), j, get_latest_evals=lambda: {})
    sent = []
    ui.send_message = lambda text, **k: sent.append(text) or True
    ui.is_authorized = lambda chat, user: True
    return ui, sent


def _say(ui, text):
    ui._handle_update({"message": {"chat": {"id": 1}, "from": {"id": 1}, "text": text}})


def test_history_days_lists_every_trade_in_the_window():
    with tempfile.TemporaryDirectory() as d:
        ui, sent = _ui(d, 150)
        _say(ui, "/history 7")
        assert len(sent) > 1 and all(len(m) < 4090 for m in sent)
        assert sum(m.count("<b>LTC</b>(S)") for m in sent) == 150
        assert "Всего: 150 | в плюс: 135 | по стопу: 15" in sent[0]
        assert "+75.00$" in sent[0]
        sent.clear()
        _say(ui, "/history 30")
        assert sum(m.count("<b>LTC</b>(S)") for m in sent) == 151 and "-99.00$" in sent[0]


def test_plain_history_still_shows_last_ten():
    with tempfile.TemporaryDirectory() as d:
        ui, sent = _ui(d, 30)
        _say(ui, "/history")
        _say(ui, "📜 История сделок")
        assert len(sent) == 2 and all("ПОСЛЕДНИЕ 10 СДЕЛОК" in m and m.count("LTC") == 10 for m in sent)
        sent.clear()
        _say(ui, "/history 0")
        assert len(sent) == 1 and "ЗА 1 ДН." in sent[0]
