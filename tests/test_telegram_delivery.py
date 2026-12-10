"""Telegram notification delivery: 429 retry, network retry, ordered paced queue (no strategy logic touched)."""
import queue
import threading
import time
import unittest
from unittest import mock

from ai_trader_v2 import telegram_ui
from ai_trader_v2.telegram_ui import VikaTelegramUI


class _Resp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body

    def json(self):
        return self._body


class _Session:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def post(self, url, json=None, timeout=None):
        self.calls.append(json)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _make_ui(script):
    ui = object.__new__(VikaTelegramUI)
    ui.enabled = True
    ui.token = "t"
    ui.chat_id = "1"
    ui.allowed_users = set()
    ui.api_base = "https://example.invalid/bot"
    ui.main_keyboard = {"keyboard": []}
    ui._send_session = _Session(script)
    ui._send_lock = threading.Lock()
    ui._stop_evt = threading.Event()
    ui._out_q = queue.Queue(maxsize=50)
    ui._out_thread = None
    ui._out_thread_lock = threading.Lock()
    return ui


OK = _Resp(200, {"ok": True})
R429 = _Resp(429, {"ok": False, "error_code": 429, "parameters": {"retry_after": 2}})


class TelegramDeliveryTests(unittest.TestCase):
    def test_429_is_retried_after_retry_after(self):
        ui = _make_ui([R429, OK])
        with mock.patch.object(telegram_ui.time, "sleep") as sl:
            self.assertTrue(ui.send_message("hello"))
        self.assertEqual(len(ui._send_session.calls), 2)
        self.assertGreaterEqual(sl.call_args_list[0].args[0], 2.0)

    def test_429_gives_up_after_all_attempts(self):
        ui = _make_ui([R429] * telegram_ui.TG_SEND_ATTEMPTS)
        with mock.patch.object(telegram_ui.time, "sleep"):
            self.assertFalse(ui.send_message("hello"))
        self.assertEqual(len(ui._send_session.calls), telegram_ui.TG_SEND_ATTEMPTS)

    def test_network_error_is_retried(self):
        ui = _make_ui([RuntimeError("boom"), OK])
        with mock.patch.object(telegram_ui.time, "sleep"):
            self.assertTrue(ui.send_message("hello"))
        self.assertEqual(len(ui._send_session.calls), 2)

    def test_html_400_still_falls_back_to_plain_text(self):
        bad = _Resp(400, {"ok": False, "error_code": 400, "description": "can't parse entities"})
        ui = _make_ui([bad, OK])
        self.assertTrue(ui.send_message("<b>x"))
        self.assertIn("parse_mode", ui._send_session.calls[0])
        self.assertNotIn("parse_mode", ui._send_session.calls[1])

    def test_queue_delivers_burst_in_order_without_loss(self):
        ui = _make_ui([R429, OK, OK, OK, OK])  # first send hits 429, every message must still arrive
        with mock.patch.object(telegram_ui, "TG_MIN_SEND_INTERVAL_SEC", 0.0), mock.patch.object(
            telegram_ui.time, "sleep", lambda *_a, **_k: None
        ):
            for i in range(4):
                ui.enqueue_message(f"msg{i}")
            deadline = time.monotonic() + 5
            while len(ui._send_session.calls) < 5 and time.monotonic() < deadline:
                time.sleep(0.01)
        ui._stop_evt.set()
        texts = [c["text"] for c in ui._send_session.calls]
        self.assertEqual(texts, ["msg0", "msg0", "msg1", "msg2", "msg3"])

    def test_enqueue_does_not_block_caller(self):
        ui = _make_ui([OK] * 10)
        t0 = time.monotonic()
        with mock.patch.object(telegram_ui, "TG_MIN_SEND_INTERVAL_SEC", 0.5):
            for i in range(3):
                ui.enqueue_message(f"m{i}")
        self.assertLess(time.monotonic() - t0, 0.3)
        ui._stop_evt.set()

    def test_disabled_ui_does_not_start_worker(self):
        ui = _make_ui([])
        ui.enabled = False
        ui.enqueue_message("x")
        self.assertIsNone(ui._out_thread)


if __name__ == "__main__":
    unittest.main()
