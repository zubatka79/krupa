"""Pattern scanner in its own Telegram group (information only, no trading)."""
import threading
import unittest
from types import SimpleNamespace

from ai_trader_v2.telegram_ui import KV_SCANNER_CHAT, VikaTelegramUI


class _Journal:
    def __init__(self):
        self.kv = {}

    def get_kv(self, k, default=None):
        return self.kv.get(k, default)

    def set_kv(self, k, v):
        self.kv[k] = str(v)


class _Scanner:
    def __init__(self):
        self.cfg, self.on = SimpleNamespace(enabled=True), True

    def is_on(self):
        return self.on

    def set_on(self, on):
        self.on = on

    def run_now(self, test=False):
        return True


def _ui(fail_chats=()):
    ui = object.__new__(VikaTelegramUI)
    ui.enabled, ui.chat_id, ui.allowed_users = True, "7", set()
    ui.journal = _Journal()
    ui.rev_scanner, ui.rev_scanner_1h = _Scanner(), _Scanner()
    ui.rev_big = {k: _Scanner() for k in ("1d", "1w", "1mo")}
    ui.sent, ui.edited, ui.answers = [], [], []

    def send(text, reply_markup=None, parse_mode="HTML", chat_id=None):
        target = str(chat_id or ui.chat_id)
        ui.sent.append((target, text, reply_markup))
        return target not in fail_chats

    ui.send_message = send
    ui.edit_message_text = lambda cid, mid, text, reply_markup=None: ui.edited.append((cid, text, reply_markup))
    ui._answer_callback = lambda i, text="": ui.answers.append(text)
    ui.register_scanner_commands = lambda: None
    return ui


def _msg(text, chat="-100", user="7", kind="supergroup"):
    return {"message": {"text": text, "chat": {"id": int(chat), "type": kind}, "from": {"id": int(user)}}}


def _press(data, chat="-100", user="7"):
    return {"callback_query": {"id": "1", "data": data, "from": {"id": int(user)},
                               "message": {"message_id": 5, "chat": {"id": int(chat)}}}}


class ScannerGroupTest(unittest.TestCase):
    def test_owner_links_group_and_signals_move(self):
        ui = _ui()
        ui.send_scanner("before")
        self.assertEqual(ui.sent[-1][0], "7")
        ui._handle_update(_msg("/skaner@vika_bot"))
        self.assertEqual(ui.journal.kv[KV_SCANNER_CHAT], "-100")
        ui.send_scanner("after")
        self.assertEqual(ui.sent[-1][:2], ("-100", "after"))

    def test_stranger_cannot_link_or_press(self):
        ui = _ui()
        ui._handle_update(_msg("/skaner", user="8"))
        self.assertNotIn(KV_SCANNER_CHAT, ui.journal.kv)
        ui._handle_update(_msg("/skaner"))
        ui._handle_update(_press("rev_toggle", user="8"))
        self.assertTrue(ui.rev_scanner.on)

    def test_private_chat_is_not_linked(self):
        ui = _ui()
        ui._handle_update(_msg("/skaner", chat="7", kind="private"))
        self.assertNotIn(KV_SCANNER_CHAT, ui.journal.kv)

    def test_buttons_work_in_group_only(self):
        ui = _ui()
        ui._handle_update(_msg("/skaner"))
        ui._handle_update(_press("rev_toggle"))
        self.assertFalse(ui.rev_scanner.on)
        self.assertIn("СКАНЕР", ui.edited[-1][1])
        ui._handle_update(_press("rev1_toggle", chat="7"))  # old button in the trading chat
        self.assertTrue(ui.rev_scanner_1h.on)

    def test_no_trading_commands_in_group(self):
        ui = _ui()
        ui.allowed_users = {"7"}
        ui._handle_update(_msg("/skaner"))
        n = len(ui.sent)
        ui._handle_update(_msg("/panic"))
        ui._handle_update(_press("panic_confirm"))
        self.assertEqual(len(ui.sent), n)

    def test_refused_group_falls_back_to_trading_chat(self):
        ui = _ui(fail_chats=("-100",))
        ui.journal.set_kv(KV_SCANNER_CHAT, "-100")
        ui.send_scanner("signal")
        self.assertEqual(ui.sent[-1][0], "7")
        self.assertIn("signal", ui.sent[-1][1])

    def test_trading_menu_never_reaches_group(self):
        ui = _ui()
        del ui.send_message  # the real sender, with a stand-in network session
        ui.journal.set_kv(KV_SCANNER_CHAT, "-100")
        posted = []
        ui._send_lock = threading.Lock()
        ui.main_keyboard = {"keyboard": [["PANIC"]]}
        ui.api_base = "x"
        ui._send_session = SimpleNamespace(post=lambda url, json=None, timeout=None: posted.append(json) or SimpleNamespace(status_code=200, json=lambda: {"ok": True}))
        ui.send_message("report", chat_id="-100")
        ui.send_message("trade")
        self.assertNotIn("keyboard", posted[0]["reply_markup"])
        self.assertEqual(posted[1]["reply_markup"], ui.main_keyboard)


if __name__ == "__main__":
    unittest.main()
