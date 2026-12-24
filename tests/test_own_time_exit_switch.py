import tempfile
from pathlib import Path
from types import SimpleNamespace

from ai_trader_v2 import own_rules as OWN
from ai_trader_v2.executor import VikaExecutor
from ai_trader_v2.journal import VikaJournal
from ai_trader_v2.telegram_ui import VikaTelegramUI
from tests.test_v2_clean_and_audit_hardening import _load_cfg

H = 3_600_000


def _manage(j, closed):
    st = SimpleNamespace(max_hold_h=0.0, tf_min=60, be_trig=0.0, trail_trig=0.0)
    cl = SimpleNamespace(has_credentials=True, get_positions=lambda s: [{"size": "2"}],
                         close_position_market=lambda *a: closed.append(a))
    fake = SimpleNamespace(own=SimpleNamespace(by_key=lambda k: st, max_hold_hours=72.0), journal=j, dry_run=False, client=cl, notify=lambda m: None)
    pos = {"id": 7, "key_name": "OWN_X", "entry_bar_ts": 0, "side": "SHORT", "be_active": 0}
    return VikaExecutor._own_manage(fake, pos, "XMRUSDT", False, 0.01, 80 * H, 1.0)


def test_switch_off_keeps_trade_and_on_closes_it():
    with tempfile.TemporaryDirectory() as d:
        j = VikaJournal(Path(d) / "j.db"); closed = []
        assert OWN.time_exit_on(j)  # default: works as before
        j.set_kv("own_time_exit", "0")
        assert _manage(j, closed) is False and not closed
        j.set_kv("own_time_exit", "1")
        assert _manage(j, closed) is True and closed == [("XMRUSDT", "Buy", 2.0)]


def test_button_and_texts():
    with tempfile.TemporaryDirectory() as d:
        j = VikaJournal(Path(d) / "j.db"); oc = OWN.OwnConfig.from_cfg(_load_cfg()["own_coins"]); sent = []
        ui = SimpleNamespace(
            journal=j, executor=SimpleNamespace(own=oc), allowed_chat_ids={"1"}, chat_id="1", sent=sent,
            _answer_callback=lambda *a, **k: None, _status_inline_keyboard=lambda: {}, format_status=lambda: "s",
            edit_message_text=lambda *a, **k: None, send_message=lambda t, **k: sent.append(t),
            _is_authorized=lambda *a, **k: True, is_authorized=lambda *a, **k: True,
        )
        for n in ("scanner_chat", "_handle_scanner_chat", "_handle_callback", "_handle_message"):
            setattr(ui, n, getattr(VikaTelegramUI, n).__get__(ui))
        btn = lambda: OWN.status_rows(oc, j)[1][0]
        assert btn() == {"text": "⏱ Свои монеты, выход через 72ч: ВКЛ", "callback_data": "own_time_exit"}
        assert "выход через 72ч" in OWN.info_line(oc, j)
        press = lambda: _press(ui)
        press()
        assert not OWN.time_exit_on(j) and btn()["text"].endswith("ВЫКЛ") and "выход по времени ВЫКЛ" in OWN.info_line(oc, j) and "ВЫКЛЮЧЕН" in sent[-1]
        press()
        assert OWN.time_exit_on(j) and btn()["text"].endswith(": ВКЛ") and "старше 72ч" in sent[-1]
        assert OWN.enabled(oc, j)  # the coins themselves are not touched


def _press(ui):
    VikaTelegramUI._handle_update(ui, {"callback_query": {"id": "c", "data": "own_time_exit", "from": {"id": 1}, "message": {"chat": {"id": 1}, "message_id": 5}}})
