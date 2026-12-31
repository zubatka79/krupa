"""
Telegram Control & Live Monitoring Interface rebuilt exclusively for L2_news
(15x Isolated, 5x12%, Cap $5,000 / $2,500 storm, All-Thick-18: 18L + 18S,
2-Step DCA 35/65, BE +0.30% with DCA cancel, Hard-SL-only AC 6h & Probation,
Retail L/S z > +1.0 LONG / z < -1.0 SHORT, US Macro Blackout [T-60m..T+45m]).

ReplyKeyboard Buttons:
  1. 📊 Статус L2_news          | 📈 Позиции и DCA
  2. 🌐 Макро и Паузы            | 🪙 Портфель (18L+18S)
  3. 📜 История сделок           | ⏸ Пауза / ▶️ Старт
  4. 🛑 Panic Close (inline confirmation)
"""

from __future__ import annotations

import html
import json
import logging
import os
import queue
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from ai_trader_v2 import paper_book as PB
from ai_trader_v2 import reversal_scanner as RS
from ai_trader_v2 import variant7 as V7
from ai_trader_v2 import own_rules as OWN

from ai_trader_v2.diagnostics import BotDiagnostics, ERROR_CATEGORY_LABELS, format_uptime_ru, short_raw_detail
from ai_trader_v2.executor import VikaExecutor
from ai_trader_v2.journal import VikaJournal
from ai_trader_v2.l2_market_data import BtcL2Regime
from ai_trader_v2.macro_calendar import MacroCalendarStatus, fmt_warsaw_ts_ms
from ai_trader_v2.vika_engine import CoinEvaluation, KEY_SHORT_NAMES
from ai_trader_v2_long.long_engine import LONG_KEY_SHORT_NAMES, LongCoinEvaluation

logger = logging.getLogger("vika.telegram")

# Outgoing notification delivery: Telegram allows ~1 message/sec per chat, so bursts (e.g. four trailing-stop
# updates on one 15m bar close) used to be dropped with HTTP 429 and never retried.
TG_MIN_SEND_INTERVAL_SEC = float(os.getenv("TG_MIN_SEND_INTERVAL_SEC", "1.1") or 1.1)
TG_SEND_ATTEMPTS = 4
TG_RETRY_AFTER_CAP_SEC = 30.0
TG_QUEUE_MAX = 500

BTN_STATUS = "📊 Статус Vika Hybrid"
BTN_POSITIONS = "📈 Позиции"
BTN_MACRO = "🌐 Макро и Паузы"
BTN_PORTFOLIO_PREFIX = "🪙 Портфель"
BTN_HISTORY = "📜 История сделок"
BTN_TOGGLE_PAUSE = "⏸ Пауза / ▶️ Старт"
BTN_SCAN_REPORT = "🔍 Отчёт по скану"
BTN_BOT_ERRORS = "🩺 Ошибки бота"
BTN_SKIPPED = "🗂 Отсечённые сигналы"
BTN_PANIC = "🛑 Panic Close"

# The pattern scanner can live in its own Telegram group (same bot): /skaner typed there by the owner links it.
SCANNER_CMD = "/skaner"
KV_SCANNER_CHAT = "scanner_chat_id"
SCANNER_PANEL_KB: Dict[str, Any] = {"inline_keyboard": [[{"text": "⚙️ Настройки сканера", "callback_data": "scanner_panel"}, {"text": "📋 Сделки", "callback_data": "rev_trades"}]]}
SCANNER_CALLBACKS = ("rev_toggle", "rev_now", "rev_test", "rev1_toggle", "rev1_now", "revb_toggle", "rev_div", "rev_trades", "rev_stats", "scan_errors", "scanner_panel")
# The 11 rules have a group of their own, linked by /pravila; nothing is scanned or sent before that.
RULES_CMD = "/pravila"
KV_RULES_CHAT = "rules_chat_id"
RULES_PANEL_KB: Dict[str, Any] = {"inline_keyboard": [[{"text": "⚙️ Настройки", "callback_data": "rule_panel"}, {"text": "📋 Сделки", "callback_data": "rule_trades"}, {"text": "📊 Итоги", "callback_data": "rule_stats"}]]}
# The 4h/1d pattern scanner (doji, hammer, engulfing) has its own group, linked by /signaly; nothing is scanned before that.
PATTERNS_CMD = "/signaly"
# The paper bot on per-coin keys has its own group, linked by /klyuchi; nothing is scanned or sent before that.
KEYS_CMD = "/klyuchi"
KV_KEYS_CHAT = "keys_chat_id"
# the second paper bot, with every key from 3 cases: its own group. (command, journal key of the group, attribute of the bot)
KEYS3_CMD = "/klyuchi3"
KV_KEYS3_CHAT = "keys3_chat_id"
KEY_GROUPS = ((KEYS_CMD, KV_KEYS_CHAT, "key_bot"), (KEYS3_CMD, KV_KEYS3_CHAT, "key_bot_all"),
              ("/klyuchi5", "keys5_chat_id", "key_bot_5"), ("/klyuchi53", "keys53_chat_id", "key_bot_5_all"),
              ("/klyuchi05", "keys05_chat_id", "key_bot_half"),
              ("/klyuchi505", "keys505_chat_id", "key_bot_5_half"),
              ("/stakan15", "stakan15_chat_id", "key_bot_stakan15"),
              ("/miks", "miks_chat_id", "key_bot_miks"),
              ("/miks2", "miks2_chat_id", "key_bot_miks2"),
              ("/binance", "binance_chat_id", "key_bot_binance"),
              ("/otskok", "otskok_chat_id", "key_bot_bounce"))
# the main bot on paper lives in the main chat, so its buttons have their own names: "stop" here stops the paper only
PAPER_KB: Dict[str, Any] = {"inline_keyboard": [[{"text": "⚙️ Настройки", "callback_data": "mp_panel"}, {"text": "📋 Сделки", "callback_data": "mp_trades"}, {"text": "📊 Итоги", "callback_data": "mp_stats"}],
                                             [{"text": "⏯ Бумага вкл/выкл", "callback_data": "mp_toggle"}, {"text": "❌ Закрыть все (бумага)", "callback_data": "mp_close"}]]}
KEYS_PANEL_KB: Dict[str, Any] = {"inline_keyboard": [[{"text": "⚙️ Настройки", "callback_data": "key_panel"}, {"text": "📋 Сделки", "callback_data": "key_trades"}, {"text": "📊 Итоги", "callback_data": "key_stats"}],
                                                   [{"text": "⏹ Остановить бота", "callback_data": "key_stop"}, {"text": "❌ Закрыть все", "callback_data": "key_close"}]]}


def _hold_row(bot: Any) -> List[Dict[str, str]]:
    """The open-loss limit's button shows whether it is on (owner, 2026-12-28). No button on a bot without the limit."""
    if bot is not None and not bot.variant.open_limit:
        return []
    held = bot is not None and bot.held()
    return [{"text": "🔴 ЗАЩИТА ВКЛЮЧЕНА, снять" if held else "🟢 Защита не сработала", "callback_data": "key_release"}]
KV_PATTERNS_CHAT = "patterns_chat_id"
PATTERNS_PANEL_KB: Dict[str, Any] = {"inline_keyboard": [[{"text": "⚙️ Настройки", "callback_data": "pat_panel"}, {"text": "📋 Сделки", "callback_data": "pat_trades"}, {"text": "📊 Итоги", "callback_data": "pat_stats"}]]}


def _div_row(scanner: Any, data: str) -> List[Dict[str, str]]:
    return [{"text": f"🔀 Только с дивергенцией: {'ВКЛ' if scanner.only_div() else 'ВЫКЛ'}", "callback_data": data}]


def _div_note(scanner: Any) -> str:
    return "Приходят только сигналы с дивергенцией" if scanner.only_div() else "Приходят все сигналы, как раньше"


def is_scanner_callback(cdata: str) -> bool:
    return cdata in SCANNER_CALLBACKS or cdata.startswith("revb_")


def visible_scan_candidates(cands: Any, disabled_keys: Any, storm_hidden: Any) -> List[Any]:
    """Candidates shown in the scan report: drop disabled keys and, during a storm, coins that cannot open now."""
    dis = {str(x) for x in (disabled_keys or [])}
    hid = {str(x).upper() for x in (storm_hidden or [])}
    return [c for c in (cands or []) if str(c.key) not in dis and str(c.symbol).upper() not in hid]


def _fmt_until(ts_ms: int, now_ms: int) -> str:
    if ts_ms <= now_ms:
        return "🟢 нет"
    rem_min = max(1, int((ts_ms - now_ms) // 60_000))
    hrs, mins = divmod(rem_min, 60)
    dt_s = fmt_warsaw_ts_ms(ts_ms, "%d.%m %H:%M %Z")
    return f"🧊 до {dt_s} ({hrs}ч {mins:02d}м)"


class VikaTelegramUI:
    def __init__(
        self,
        cfg: Dict[str, Any],
        executor: VikaExecutor,
        journal: VikaJournal,
        get_latest_evals: Callable[[], Dict[str, CoinEvaluation]],
        get_latest_long_evals: Optional[Callable[[], Dict[str, LongCoinEvaluation]]] = None,
        get_btc_regime: Optional[Callable[[], Optional[BtcL2Regime]]] = None,
        get_macro_status: Optional[Callable[[], MacroCalendarStatus]] = None,
        diagnostics: Optional[BotDiagnostics] = None,
        get_r3_status: Optional[Callable[[], Tuple[bool, Optional[float], float]]] = None,
    ) -> None:
        self.cfg = cfg
        # (enabled, last BTC RSI56 or None, threshold) — display only
        self.get_r3_status = get_r3_status
        self.news: Any = None  # NewsWatch, attached by the runner
        self.skipped: Any = None  # SkippedJournal, attached by the runner
        self.rev_scanner: Any = None  # ReversalScanner, attached by the runner
        self.rev_scanner_1h: Any = None  # the same for 1h candles
        self.rule_scanner: Any = None  # RuleScanner (11 fixed rules)
        self.key_bot: Any = None  # KeyBot (paper bot on per-coin keys)
        self.key_bot_all: Any = None  # the same on every key from 3 cases
        self.key_bot_5: Any = None  # the same two on 5m candles
        self.key_bot_5_all: Any = None
        self.key_bot_5_half: Any = None  # "5 weak" with take 0.5%
        self.key_bot_half: Any = None  # "15 weak" with take 0.5%
        self.key_bot_stakan15: Any = None  # the order book on the 15m keys
        self.key_bot_miks: Any = None  # the order book alone, three takes
        self.key_bot_miks2: Any = None  # the same with one take and a stricter shelf
        self.key_bot_binance: Any = None  # the order book alone on Binance futures
        self.key_bot_bounce: Any = None  # the bounce off the shelf, chosen coins of Binance
        self.main_paper: Any = None  # the main bot's entries on paper, /bumaga in the main chat
        self.pattern_scanner: Any = None  # PatternScanner (4h doji/hammer, 1d engulfing)
        self.rev_big: Dict[str, Any] = {}  # day / week / month scanners by "1d", "1w", "1mo"
        self.executor = executor
        self.journal = journal
        self.get_latest_evals = get_latest_evals
        self.get_latest_long_evals = get_latest_long_evals or (lambda: {})
        self.get_btc_regime = get_btc_regime or (lambda: executor.last_btc_regime)
        self.get_macro_status = get_macro_status or (
            lambda: executor.macro_guard.evaluate() if executor.macro_guard else None
        )
        self.diagnostics = diagnostics if diagnostics is not None else BotDiagnostics()

        self.n_long = len(cfg.get("long_coins", []))
        self.n_short = len(cfg.get("short_coins", cfg.get("coins", [])))
        self.btn_portfolio = f"{BTN_PORTFOLIO_PREFIX} ({self.n_long}L+{self.n_short}S)"

        self.main_keyboard: Dict[str, Any] = {
            "keyboard": [
                [{"text": BTN_STATUS}, {"text": BTN_POSITIONS}],
                [{"text": BTN_MACRO}, {"text": self.btn_portfolio}],
                [{"text": BTN_SCAN_REPORT}, {"text": BTN_BOT_ERRORS}],
                [{"text": BTN_HISTORY}, {"text": BTN_TOGGLE_PAUSE}],
                [{"text": BTN_SKIPPED}],
                [{"text": BTN_PANIC}],
            ],
            "resize_keyboard": True,
            "is_persistent": True,
        }
        slot_pct_i = int(round(self.executor.margin_pct * 100))
        slots_cmd_lbl = f"{self.executor.max_same_dir}×{slot_pct_i}%"
        res_lim_i = int(round(self.executor.max_total_margin_pct * 100))
        self.bot_commands: List[Dict[str, str]] = [
            {"command": "status", "description": f"Vika Hybrid — баланс, {self.executor.leverage}x, {slots_cmd_lbl}, резерв ≤{res_lim_i}%, BTC и макро"},
            {"command": "positions", "description": "Открытые позиции, SL/TP и BE +0.30%"},
            {"command": "scan", "description": "Отчёт по последнему 15m скану и сводка отклонений за 24ч"},
            {"command": "errors", "description": "Здоровье бота, аптайм и ошибки за 24ч"},
            {"command": "skipped", "description": "Журнал отсечённых сигналов: монета, причина, чем закончился бы вход"},
            {"command": "macro", "description": f"Макроокно FOMC/CPI/NFP, паузы AC {self.executor.ac_pause_hours}ч и Probation"},
            {"command": "portfolio", "description": f"Пул All-Thick-18 ({self.n_long}L+{self.n_short}S) и Retail L/S"},
            {"command": "history", "description": "Последние 10 сделок (TP / BE+0.30% / Hard SL)"},
            {"command": "pause", "description": "Пауза / Возобновление торговли"},
            {"command": "panic", "description": "Panic Close — закрыть все позиции и отменить ордера"},
        ]

        self.token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
        raw_users = os.getenv("TELEGRAM_ALLOWED_USER_IDS", "").strip()
        self.allowed_users = {u.strip() for u in raw_users.split(",") if u.strip()}
        self.enabled = bool(
            self.token
            and "your_telegram" not in self.token.lower()
            and (self.chat_id or self.allowed_users)
        )
        self.api_base = f"https://api.telegram.org/bot{self.token}" if self.enabled else ""

        self._send_session = requests.Session()
        self._send_lock = threading.Lock()
        self._poll_session = requests.Session()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._offset = 0
        self._out_q: "queue.Queue[str]" = queue.Queue(maxsize=TG_QUEUE_MAX)
        self._out_thread: Optional[threading.Thread] = None
        self._out_thread_lock = threading.Lock()

    def _exchange_name(self) -> str:
        client = getattr(self.executor, "client", None)
        return "Binance" if getattr(client, "exchange", "bybit") == "binance" else "Bybit"

    def is_authorized(self, chat: Dict[str, Any], user: Dict[str, Any]) -> bool:
        cid = str(chat.get("id", ""))
        uid = str(user.get("id", ""))
        if self.chat_id and cid == self.chat_id:
            return True
        if self.allowed_users and (uid in self.allowed_users or cid in self.allowed_users):
            return True
        return False

    def register_commands(self) -> bool:
        if not self.enabled:
            return False
        try:
            with self._send_lock:
                r = self._send_session.post(
                    f"{self.api_base}/setMyCommands",
                    json={"commands": self.bot_commands},
                    timeout=15,
                )
            data = r.json()
            ok = bool(data.get("ok"))
            if not ok:
                logger.warning("Telegram setMyCommands failed: %s", data)
            return ok
        except Exception as exc:
            logger.warning("Telegram setMyCommands exception: %s", exc)
            return False

    def send_message(
        self,
        text: str,
        reply_markup: Optional[Dict[str, Any]] = None,
        parse_mode: str = "HTML",
        chat_id: Optional[str] = None,
    ) -> bool:
        if not self.enabled:
            logger.info("[TG DISABLED] %s", text.replace("\n", " | "))
            return False
        target_chat = str(chat_id or self.chat_id or next(iter(self.allowed_users), "")).strip()
        if not target_chat:
            return False
        if reply_markup is None and target_chat == VikaTelegramUI.scanner_chat(self):
            reply_markup = SCANNER_PANEL_KB  # the trading menu never appears in the scanner group
        if reply_markup is None and target_chat == VikaTelegramUI.rules_chat(self):
            reply_markup = RULES_PANEL_KB
        if reply_markup is None and target_chat == VikaTelegramUI.patterns_chat(self):
            reply_markup = PATTERNS_PANEL_KB
        if reply_markup is None:
            for _cmd, kv, attr in KEY_GROUPS:
                if target_chat == VikaTelegramUI.keys_chat(self, kv):
                    reply_markup = {"inline_keyboard": KEYS_PANEL_KB["inline_keyboard"] + [r for r in [_hold_row(getattr(self, attr, None))] if r]}
                    break
        payload: Dict[str, Any] = {
            "chat_id": target_chat,
            "text": text[:4090],
            "parse_mode": parse_mode,
            "disable_web_page_preview": True,
            "reply_markup": reply_markup if reply_markup is not None else self.main_keyboard,
        }
        for attempt in range(TG_SEND_ATTEMPTS):
            last_attempt = attempt >= TG_SEND_ATTEMPTS - 1
            try:
                with self._send_lock:
                    r = self._send_session.post(f"{self.api_base}/sendMessage", json=payload, timeout=15)
                data = r.json()
            except Exception as exc:
                if not last_attempt:
                    logger.warning(
                        "Telegram sendMessage exception (chat=%s, attempt %d/%d): %s - retrying",
                        target_chat, attempt + 1, TG_SEND_ATTEMPTS, exc,
                    )
                    time.sleep(min(1.0 * (attempt + 1), 3.0))
                    continue
                logger.warning("Telegram sendMessage exception (chat=%s): %s", target_chat, exc)
                return False
            if data.get("ok"):
                return True
            if r.status_code == 429 and not last_attempt:
                try:
                    retry_after = float((data.get("parameters") or {}).get("retry_after", 1.0))
                except (TypeError, ValueError):
                    retry_after = 1.0
                wait = min(max(retry_after, 0.5) + 0.2, TG_RETRY_AFTER_CAP_SEC)
                logger.warning(
                    "Telegram sendMessage 429 (chat=%s, attempt %d/%d): retry after %.1fs",
                    target_chat, attempt + 1, TG_SEND_ATTEMPTS, wait,
                )
                time.sleep(wait)
                continue
            logger.warning("Telegram sendMessage failed (chat=%s): %s", target_chat, data)
            moved = (data.get("parameters") or {}).get("migrate_to_chat_id")
            if moved and target_chat == self.scanner_chat():
                self.journal.set_kv(KV_SCANNER_CHAT, str(moved))
            if moved and target_chat == self.rules_chat():
                self.journal.set_kv(KV_RULES_CHAT, str(moved))
            if moved and target_chat == self.patterns_chat():
                self.journal.set_kv(KV_PATTERNS_CHAT, str(moved))
            for _cmd, kv, _attr in KEY_GROUPS:
                if moved and target_chat == self.keys_chat(kv):
                    self.journal.set_kv(kv, str(moved))
            if parse_mode == "HTML" and r.status_code == 400:
                # Fallback to plain text if any dynamic string had unexpected HTML characters
                plain_payload = dict(payload)
                plain_payload.pop("parse_mode", None)
                try:
                    with self._send_lock:
                        r2 = self._send_session.post(f"{self.api_base}/sendMessage", json=plain_payload, timeout=15)
                    if r2.json().get("ok"):
                        return True
                except Exception as exc:
                    logger.warning("Telegram plain-text fallback exception (chat=%s): %s", target_chat, exc)
            return False
        return False

    def enqueue_message(self, text: str) -> None:
        """Non-blocking notification path used by the trading threads (ordered, paced, retried by a worker)."""
        if not self.enabled:
            self.send_message(text)  # logs "[TG DISABLED]" and returns
            return
        self._ensure_out_worker()
        try:
            self._out_q.put_nowait(text)
        except queue.Full:
            logger.warning("Telegram outgoing queue full (%d) - dropping notification", TG_QUEUE_MAX)

    def _note_send_error(self, text: str) -> None:
        """Kept for the scanner check button: which messages Telegram did not take."""
        line = datetime.now(RS.WARSAW).strftime("%d.%m %H:%M ") + re.sub(r"<[^>]+>", "", text.split("\n", 1)[0])[:80]
        self.send_errors = (getattr(self, "send_errors", []) + [line])[-10:]

    def _ensure_out_worker(self) -> None:
        with self._out_thread_lock:
            if self._out_thread is not None and self._out_thread.is_alive():
                return
            self._out_thread = threading.Thread(target=self._out_loop, name="l2-tg-out", daemon=True)
            self._out_thread.start()

    def _out_loop(self) -> None:
        while True:
            try:
                text = self._out_q.get(timeout=1.0)
            except queue.Empty:
                if self._stop_evt.is_set():
                    return
                continue
            kind, text = text if isinstance(text, tuple) else ("", text)
            send = {"scanner": self.send_scanner, "rules": self.send_rules, "patterns": self.send_patterns,
                    "keys": self.send_keys, "keys3": self.send_keys_all,
                    "keys5": lambda t: self.send_keys(t, "keys5_chat_id"), "keys53": lambda t: self.send_keys(t, "keys53_chat_id"),
                    "keys05": lambda t: self.send_keys(t, "keys05_chat_id"),
                    "keys505": lambda t: self.send_keys(t, "keys505_chat_id"),
                    "stakan15": lambda t: self.send_keys(t, "stakan15_chat_id"),
                    "miks": lambda t: self.send_keys(t, "miks_chat_id"),
                    "miks2": lambda t: self.send_keys(t, "miks2_chat_id"),
                    "binance": lambda t: self.send_keys(t, "binance_chat_id"),
                    "bounce": lambda t: self.send_keys(t, "otskok_chat_id")}.get(kind, self.send_message)
            try:
                if not send(text):
                    self._note_send_error(text)
            except Exception as exc:  # never let the worker die
                logger.warning("Telegram outgoing worker error: %s", exc)
                self._note_send_error(text)
            time.sleep(TG_MIN_SEND_INTERVAL_SEC)

    def _answer_callback(self, callback_id: str, text: str = "") -> None:
        if not self.enabled:
            return
        try:
            with self._send_lock:
                self._send_session.post(
                    f"{self.api_base}/answerCallbackQuery",
                    json={"callback_query_id": callback_id, "text": text},
                    timeout=10,
                )
        except Exception:
            pass

    def edit_message_text(
        self,
        chat_id: str,
        message_id: int,
        text: str,
        reply_markup: Optional[Dict[str, Any]] = None,
        parse_mode: str = "HTML",
    ) -> bool:
        if not self.enabled:
            logger.info("[TG DISABLED EDIT] %s", text.replace("\n", " | "))
            return False
        payload: Dict[str, Any] = {
            "chat_id": str(chat_id),
            "message_id": int(message_id),
            "text": text[:4090],
            "parse_mode": parse_mode,
            "disable_web_page_preview": True,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        try:
            with self._send_lock:
                r = self._send_session.post(f"{self.api_base}/editMessageText", json=payload, timeout=15)
            data = r.json()
            if not data.get("ok"):
                logger.warning("Telegram editMessageText failed (chat=%s msg=%s): %s", chat_id, message_id, data)
                return False
            return True
        except Exception as exc:
            logger.warning("Telegram editMessageText exception (chat=%s msg=%s): %s", chat_id, message_id, exc)
            return False

    def _split_labels(self) -> Tuple[str, str]:
        l1 = int(round(self.executor.dca_leg1_pct * 100))
        s1 = int(round(self.executor.storm_leg1_pct * 100))
        return f"{l1}/{100 - l1}", f"{s1}/{100 - s1}"

    def _status_inline_keyboard(self) -> Dict[str, Any]:
        dep_mode = self.journal.get_deposit_pct_mode()
        storm_slot_mode = self.journal.get_storm_slot_pct_mode()
        return {
            "inline_keyboard": [
                [{"text": f"💼 Депозит: {dep_mode}%", "callback_data": "toggle_deposit_pct"}],
                [{"text": f"⚡ Шторм слот: {storm_slot_mode}%", "callback_data": "toggle_storm_slot_pct"}],
                [{"text": "⚙️ Настройки", "callback_data": "show_settings"}],
                *(
                    V7.keyboard_rows(getattr(getattr(self, "executor", None), "v7", V7.V7Config()), self.journal)
                ),
                *(
                    [[{"text": "▶️ Снять стоп просадки", "callback_data": "dd_reset"}]]
                    if (getattr(getattr(self, "executor", None), "dd_halt_enabled", False) and self.journal.get_kv("dd_halt", "0") == "1")
                    else []
                ),
                *(
                    OWN.status_rows(getattr(getattr(self, "executor", None), "own", OWN.OwnConfig(False, 0.1, 72, ())), self.journal)
                ),
                *VikaTelegramUI._menu_scanner_rows(self),
                *(
                    [[{"text": "📅 Снять только дневной стоп", "callback_data": "reset_daily_prompt"}]]
                    if self.journal.is_daily_halted() else []
                ),
                *[
                    [{"text": f"🔥 Разморозить {sym.replace('USDT', '')} {side}", "callback_data": f"nf_un:{sym}:{side}"}]
                    for sym, side, _u in self._news_freezes()
                ],
                *[
                    [{"text": f"⏯ Снять паузу {'шортов' if sd == 'SHORT' else 'лонгов'}", "callback_data": f"ac_un:{sd}"}]
                    for sd in ("SHORT", "LONG")
                    if int(self.journal.get_ac_pause_until_ms(sd) or 0) > int(time.time() * 1000)
                ],
                [{"text": "🔓 Сброс блокировок", "callback_data": "reset_locks_prompt"}],
                [{"text": "🧹 Сброс статистики", "callback_data": "reset_stats_prompt"}],
            ]
        }

    def _scanner_rows(self) -> List[List[Dict[str, str]]]:
        rows: List[List[Dict[str, str]]] = []
        rs = getattr(self, "rev_scanner", None)
        if rs is not None and rs.cfg.enabled:
            rows.append([{"text": f"🔎 Развороты 4ч: {'ВКЛ' if rs.is_on() else 'ВЫКЛ'}", "callback_data": "rev_toggle"},
                         {"text": "🔄 Проверить сейчас", "callback_data": "rev_now"}])
            rows.append([{"text": "🧪 Тест сканера (слабые условия)", "callback_data": "rev_test"}])
        r1 = getattr(self, "rev_scanner_1h", None)
        if r1 is not None and r1.cfg.enabled:
            rows.append([{"text": f"⏱ Развороты 1ч: {'ВКЛ' if r1.is_on() else 'ВЫКЛ'}", "callback_data": "rev1_toggle"},
                         {"text": "🔄 Час сейчас", "callback_data": "rev1_now"}])
        big = {k: v for k, v in getattr(self, "rev_big", {}).items() if v.cfg.enabled}
        if big:
            rows.append([{"text": f"📅 День / неделя / месяц: {'ВКЛ' if any(x.is_on() for x in big.values()) else 'ВЫКЛ'}", "callback_data": "revb_toggle"}])
            rows.append([{"text": label, "callback_data": f"revb_{k}"} for k, label in (("1d", "📅 День"), ("1w", "🗓 Неделя"), ("1mo", "🌙 Месяц")) if k in big])
        if rs is not None and hasattr(rs, "only_div"):
            rows.append(_div_row(rs, "rev_div"))
            rows.append([{"text": "📋 Сделки", "callback_data": "rev_trades"}, {"text": "📊 Итоги", "callback_data": "rev_stats"}])
        if rs is not None:
            rows.append([{"text": "🛠 Ошибки сканера и отсеянное", "callback_data": "scan_errors"}])
        return rows

    def _send_trades(self, scanners: List[Any], cid: str) -> threading.Thread:
        """The list of paper trades; in its own thread, because the current prices are asked from Bybit."""
        def work() -> None:
            try:
                both = [x.paper() for x in scanners]
                open_, done = [t for a, _ in both for t in a], [t for _, b in both for t in b]
                prices: Dict[str, float] = {}
                try:
                    prices = (scanners[0].api or RS.BybitPublic(5)).prices() if open_ else {}
                except Exception as exc:
                    logger.info("Paper trades, prices: %s", exc)
                every = getattr(getattr(scanners[0], "variant", None), "tf", 15)  # the key bots on 5m look every 5 minutes
                full = len(scanners) == 1 and hasattr(scanners[0], "variant")  # the key bots list every closed trade
                texts = PB.trades_text(open_, done, prices, every, full)
                if len(scanners) == 1 and hasattr(scanners[0], "money"):
                    texts[-1] += "\n\n" + scanners[0].money(prices)
                elif all(getattr(x, "shows_money", False) for x in scanners):
                    texts[-1] += "\n\n" + PB.money_text(done, getattr(scanners[0], "entry_worse", 0.0))
                for i, text in enumerate(texts):
                    if i and len(texts) > 10:
                        time.sleep(3)  # Telegram takes about 20 messages a minute in a group
                    self.send_message(text, chat_id=cid)
            except Exception as exc:
                logger.warning("Paper trades list: %s", exc)
                self.send_message("⚠️ Не получилось собрать список сделок, попробуйте ещё раз.", chat_id=cid)
        th = threading.Thread(target=work, name="paper-list", daemon=True)
        th.start()
        return th

    def _menu_scanner_rows(self) -> List[List[Dict[str, str]]]:
        """Scanner buttons of the trading menu: none once the scanner has its own group."""
        return [] if VikaTelegramUI.scanner_chat(self) else VikaTelegramUI._scanner_rows(self)

    # ---- group of the 11 rules -----------------------------------------
    def rules_chat(self) -> str:
        journal = getattr(self, "journal", None)
        try:
            return str(journal.get_kv(KV_RULES_CHAT, "") or "") if journal is not None else ""
        except Exception:
            return ""

    def _rules_kb(self) -> Dict[str, Any]:
        on = self.rule_scanner.is_on()
        return {"inline_keyboard": [[{"text": f"🎯 Сигналы: {'ВКЛ' if on else 'ВЫКЛ'}", "callback_data": "rule_toggle"}],
                                    _div_row(self.rule_scanner, "rule_div"),
                                    [{"text": "📋 Сделки", "callback_data": "rule_trades"}, {"text": "📊 Итоги", "callback_data": "rule_stats"}],
                                    [{"text": "🛠 Проверка", "callback_data": "rule_check"}]]}

    def format_rules_panel(self) -> str:
        c = self.rule_scanner.cfg
        return (f"🎯 <b>СИГНАЛЫ ПО ПРАВИЛАМ</b>\nДоджи, молот, поглощение на 15м, 1ч, 4ч и дне. Тейк {c.take_pct:g}%, стоп {c.stop_pct:g}%.\n"
                + ("Только когда BTC за последний час идёт в сторону сделки.\n" if c.btc_hour else "")
                + f"Только сигналы, сделки по ним не открываются.\n\n{'🟢 ВКЛ' if self.rule_scanner.is_on() else '⚪ ВЫКЛ'}")

    def register_rules_commands(self) -> None:
        cid = self.rules_chat()
        if not (self.enabled and cid):
            return
        try:
            with self._send_lock:
                self._send_session.post(f"{self.api_base}/setMyCommands", timeout=15, json={
                    "commands": [{"command": RULES_CMD[1:], "description": "Настройки сигналов по правилам"}],
                    "scope": {"type": "chat", "chat_id": cid}})
        except Exception as exc:
            logger.warning("Telegram rules commands: %s", exc)

    def send_rules(self, text: str) -> bool:
        """A signal of the 11 rules: only to its own group, to the trading chat when the group refuses it."""
        cid = self.rules_chat()
        if not cid:
            return True  # not linked yet: nothing is sent anywhere
        if self.send_message(text, chat_id=cid):
            return True
        new_cid = self.rules_chat()
        if new_cid != cid and self.send_message(text, chat_id=new_cid):
            return True
        self._note_send_error(text)
        return self.send_message("⚠️ <i>Не дошло в группу сигналов (/pravila), присылаю сюда.</i>\n" + text)

    def enqueue_rules(self, text: str) -> None:
        if not self.enabled:
            return
        self._ensure_out_worker()
        try:
            self._out_q.put_nowait(("rules", text))
        except queue.Full:
            logger.warning("Telegram outgoing queue full (%d) - dropping a rule signal", TG_QUEUE_MAX)

    # ---- group of the 4h/1d pattern scanner (/signaly) ------------------
    def patterns_chat(self) -> str:
        journal = getattr(self, "journal", None)
        try:
            return str(journal.get_kv(KV_PATTERNS_CHAT, "") or "") if journal is not None else ""
        except Exception:
            return ""

    def _patterns_kb(self) -> Dict[str, Any]:
        on = self.pattern_scanner.is_on()
        return {"inline_keyboard": [[{"text": f"🎯 Сигналы: {'ВКЛ' if on else 'ВЫКЛ'}", "callback_data": "pat_toggle"}],
                                    _div_row(self.pattern_scanner, "pat_div"),
                                    [{"text": "🔄 Проверить сейчас", "callback_data": "pat_now"}],
                                    [{"text": "📋 Сделки", "callback_data": "pat_trades"}, {"text": "📊 Итоги", "callback_data": "pat_stats"}],
                                    [{"text": "🛠 Проверка", "callback_data": "pat_check"}]]}

    def format_patterns_panel(self) -> str:
        return ("🎯 <b>СИГНАЛЫ: ДОДЖИ, МОЛОТ</b>\n"
                "Доджи и молот на 4ч и на дневном графике. В карточке пометка: по тренду BTC или против, пауза вокруг CPI/NFP/FOMC.\n"
                f"Только сигналы, сделки по ним не открываются.\n\n{'🟢 ВКЛ' if self.pattern_scanner.is_on() else '⚪ ВЫКЛ'}")

    def register_patterns_commands(self) -> None:
        cid = self.patterns_chat()
        if not (self.enabled and cid):
            return
        try:
            with self._send_lock:
                self._send_session.post(f"{self.api_base}/setMyCommands", timeout=15, json={
                    "commands": [{"command": PATTERNS_CMD[1:], "description": "Настройки сигналов (доджи, молот)"}],
                    "scope": {"type": "chat", "chat_id": cid}})
        except Exception as exc:
            logger.warning("Telegram patterns commands: %s", exc)

    def send_patterns(self, text: str) -> bool:
        """A signal of the 4h/1d pattern scanner: only to its own group, fallback to trading chat on delivery error."""
        cid = self.patterns_chat()
        if not cid:
            return True  # not linked yet: nothing is sent anywhere
        if self.send_message(text, chat_id=cid):
            return True
        new_cid = self.patterns_chat()
        if new_cid != cid and self.send_message(text, chat_id=new_cid):
            return True
        self._note_send_error(text)
        return self.send_message("⚠️ <i>Не дошло в группу сигналов (/signaly), присылаю сюда.</i>\n" + text)

    def enqueue_patterns(self, text: str) -> None:
        if not self.enabled:
            return
        self._ensure_out_worker()
        try:
            self._out_q.put_nowait(("patterns", text))
        except queue.Full:
            logger.warning("Telegram outgoing queue full (%d) - dropping a pattern signal", TG_QUEUE_MAX)

    # ---- groups of the paper bots on keys (/klyuchi, /klyuchi3) ----------
    def keys_chat(self, kv: str = KV_KEYS_CHAT) -> str:
        journal = getattr(self, "journal", None)
        try:
            return str(journal.get_kv(kv, "") or "") if journal is not None else ""
        except Exception:
            return ""

    def _keys_kb(self, bot: Any = None) -> Dict[str, Any]:
        on = (bot or self.key_bot).is_on()
        stops = [[{"text": "🧾 Вся история", "callback_data": "key_stops"}]] if (bot or self.key_bot).variant.all_done else []
        rows = [[{"text": "⏹ Остановить бота" if on else "▶️ Запустить бота", "callback_data": "key_toggle"}],
                                    [{"text": "❌ Закрыть все сделки", "callback_data": "key_close"}],
                                    _hold_row(bot or self.key_bot),
                                    [{"text": "📋 Сделки", "callback_data": "key_trades"}, {"text": "📊 Итоги", "callback_data": "key_stats"}],
                                    *stops,
                                    *([[{"text": "🪙 По монетам", "callback_data": "key_coins"}]] if hasattr(bot, "coins_list") else []),
                                    *([[{"text": "🗂 Вся статистика", "callback_data": "key_all"}]] if getattr(bot, "all_list", None) else []),
                                    *([[{"text": "🗑 Выкинутые ключи", "callback_data": "key_banned"}]]
                                      if (bot or self.key_bot).variant.ban_stopped else []),
                                    [{"text": "🛠 Проверка", "callback_data": "key_check"}]]
        return {"inline_keyboard": [r for r in rows if r]}

    def format_keys_panel(self, bot: Any = None) -> str:
        bot = bot or self.key_bot
        c, v = bot.cfg, bot.variant
        if hasattr(bot, "panel_head"):
            return bot.panel_head() + "\n\n" + bot.state_line()
        return (f"{v.mark} <b>БУМАЖНЫЙ БОТ НА КЛЮЧАХ</b>\n{v.about}, у каждой монеты свои, {v.tf} минут. Тейк {c.take_pct:g}%, стоп {c.stop_pct:g}%.\n"
                "Перед CPI/NFP/FOMC сигналов нет. Сделки на бирже не открываются.\n\n"
                + bot.state_line())

    def register_keys_commands(self) -> None:
        for cmd, kv, _attr in KEY_GROUPS:
            cid = self.keys_chat(kv)
            if not (self.enabled and cid):
                continue
            try:
                with self._send_lock:
                    self._send_session.post(f"{self.api_base}/setMyCommands", timeout=15, json={
                        "commands": [{"command": cmd[1:], "description": "Бумажный бот на ключах"}],
                        "scope": {"type": "chat", "chat_id": cid}})
            except Exception as exc:
                logger.warning("Telegram keys commands: %s", exc)

    def send_keys(self, text: str, kv: str = KV_KEYS_CHAT) -> bool:
        """A signal of a paper bot: only to its own group, never to the trading chat."""
        cid = self.keys_chat(kv)
        if not cid:
            return True
        if self.send_message(text, chat_id=cid):
            return True
        new_cid = self.keys_chat(kv)
        return new_cid != cid and self.send_message(text, chat_id=new_cid)

    def send_keys_all(self, text: str) -> bool:
        return self.send_keys(text, KV_KEYS3_CHAT)

    def enqueue_keys(self, text: str, kind: str = "keys") -> None:
        if not self.enabled:
            return
        self._ensure_out_worker()
        try:
            self._out_q.put_nowait((kind, text))
        except queue.Full:
            logger.warning("Telegram outgoing queue full (%d) - dropping a key signal", TG_QUEUE_MAX)

    def enqueue_keys_all(self, text: str) -> None:
        self.enqueue_keys(text, "keys3")

    def enqueue_keys_5(self, text: str) -> None:
        self.enqueue_keys(text, "keys5")

    def enqueue_keys_5_all(self, text: str) -> None:
        self.enqueue_keys(text, "keys53")

    def enqueue_keys_half(self, text: str) -> None:
        self.enqueue_keys(text, "keys05")

    def enqueue_keys_5_half(self, text: str) -> None:
        self.enqueue_keys(text, "keys505")

    def enqueue_stakan15(self, text: str) -> None:
        self.enqueue_keys(text, "stakan15")

    def enqueue_miks(self, text: str) -> None:
        self.enqueue_keys(text, "miks")

    def enqueue_miks2(self, text: str) -> None:
        self.enqueue_keys(text, "miks2")

    def enqueue_binance(self, text: str) -> None:
        self.enqueue_keys(text, "binance")

    def enqueue_bounce(self, text: str) -> None:
        self.enqueue_keys(text, "bounce")

    def _handle_keys_chat(self, upd: Dict[str, Any]) -> bool:
        """Linking the groups of the paper bots and everything typed or pressed there."""
        return any(VikaTelegramUI._handle_key_group(self, upd, cmd, kv, attr) for cmd, kv, attr in KEY_GROUPS)

    def _handle_key_group(self, upd: Dict[str, Any], cmd: str, kv: str, attr: str) -> bool:
        bot = getattr(self, attr, None)
        if bot is None or not bot.cfg.enabled:
            return False
        linked = self.keys_chat(kv)
        if "callback_query" in upd:
            cq = upd["callback_query"]
            cq_msg = cq.get("message", {}) or {}
            cid, cdata = str((cq_msg.get("chat") or {}).get("id", "")), cq.get("data", "")
            if not linked or cid != linked:
                return False
            if not self.is_owner(cq.get("from", {}) or {}):
                self._answer_callback(cq["id"], "Кнопки только для владельца")
            elif cdata == "key_toggle":
                bot.set_on(not bot.is_on())
                self._answer_callback(cq["id"], f"Сигналы: {'ВКЛ' if bot.is_on() else 'ВЫКЛ'}")
                self.edit_message_text(cid, int(cq_msg.get("message_id") or 0), self.format_keys_panel(bot), reply_markup=self._keys_kb(bot))
            elif cdata == "key_stop":
                bot.set_on(False)
                self._answer_callback(cq["id"], "Бот остановлен")
                self.send_message("⏹ Бот остановлен: новых сделок не будет. Открытые сопровождаются до тейка или стопа.\n\n"
                                  + self.format_keys_panel(bot), reply_markup=self._keys_kb(bot), chat_id=cid)
            elif cdata == "key_release":
                self._answer_callback(cq["id"])
                try:
                    text = bot.release()
                except Exception as exc:
                    logger.warning("Paper release: %s", exc)
                    text = "⚠️ Не получилось получить цены, защита не снята. Нажмите ещё раз."
                self.send_message(text, chat_id=cid)
            elif cdata == "key_close":
                self._answer_callback(cq["id"])
                n = len(bot.book.open())
                self.send_message(f"Закрыть все открытые сделки ({n}) по текущей цене?", chat_id=cid, reply_markup={"inline_keyboard": [[
                    {"text": "✅ Да, закрыть все", "callback_data": "key_close_yes"}, {"text": "Отмена", "callback_data": "key_close_no"}]]})
            elif cdata in ("key_close_yes", "key_close_no"):
                self._answer_callback(cq["id"])
                if cdata == "key_close_yes":
                    try:
                        text = bot.close_all()
                    except Exception as exc:
                        logger.warning("Paper close all: %s", exc)
                        text = "⚠️ Не получилось получить цены, ничего не закрыто. Нажмите ещё раз."
                else:
                    text = "Ничего не закрыто."
                self.edit_message_text(cid, int(cq_msg.get("message_id") or 0), text, reply_markup={"inline_keyboard": []})
            elif cdata == "key_trades":
                self._answer_callback(cq["id"], "📋 Собираю сделки")
                VikaTelegramUI._send_trades(self, [bot], cid)
            elif cdata == "key_stops":
                self._answer_callback(cq["id"], "🧾 Собираю сделки")
                for part in bot.stops_text():
                    self.send_message(part, chat_id=cid)
            elif cdata == "key_coins" and hasattr(bot, "coins_list"):
                self._answer_callback(cq["id"], "🪙 Собираю монеты")
                for part in bot.coins_list():
                    self.send_message(part, chat_id=cid)
            elif cdata == "key_all" and getattr(bot, "all_list", None):
                self._answer_callback(cq["id"], "🗂 Собираю всю статистику")
                for part in bot.all_list():
                    self.send_message(part, chat_id=cid)
            elif cdata == "key_banned":
                self._answer_callback(cq["id"])
                for part in bot.banned_text():
                    self.send_message(part, chat_id=cid)
            elif cdata in ("key_panel", "key_stats", "key_check"):
                self._answer_callback(cq["id"])
                if cdata == "key_panel":
                    self.send_message(self.format_keys_panel(bot), reply_markup=self._keys_kb(bot), chat_id=cid)
                else:
                    self.send_message(bot.stats() if cdata == "key_stats" else bot.status(), chat_id=cid)
            return True
        msg = upd.get("message") or {}
        chat = msg.get("chat", {}) or {}
        cid = str(chat.get("id", ""))
        if linked and cid == linked and msg.get("migrate_to_chat_id"):
            self.journal.set_kv(kv, str(msg["migrate_to_chat_id"]))
            self.register_keys_commands()
            return True
        words = (msg.get("text") or "").split()
        if words and words[0].split("@")[0].lower() == cmd:
            if not self.is_owner(msg.get("from", {}) or {}):
                return True
            taken = (self.chat_id, self.scanner_chat(), self.rules_chat(), self.patterns_chat(),
                     *(self.keys_chat(other) for _c, other, _a in KEY_GROUPS if other != kv))
            if chat.get("type") not in ("group", "supergroup") or cid in taken:
                self.send_message(f"Создайте новую группу, добавьте туда этого бота и напишите там {cmd}", chat_id=cid)
                return True
            if cid != linked:
                self.journal.set_kv(kv, cid)
                self.register_keys_commands()
                self.send_message("✅ Готово: сюда будут приходить сигналы бумажного бота на ключах, одним сообщением после свечи. "
                                  f"Настройки: {cmd}", reply_markup={"remove_keyboard": True}, chat_id=cid)
            self.send_message(self.format_keys_panel(bot), reply_markup=self._keys_kb(bot), chat_id=cid)
            return True
        return bool(linked and cid == linked)  # no trading commands in this group

    # ---- scanner group -------------------------------------------------
    def scanner_chat(self) -> str:
        journal = getattr(self, "journal", None)
        try:
            return str(journal.get_kv(KV_SCANNER_CHAT, "") or "") if journal is not None else ""
        except Exception:
            return ""

    def is_owner(self, user: Dict[str, Any]) -> bool:
        """The person who may link the scanner group and press its buttons."""
        uid = str(user.get("id", ""))
        if not uid:
            return False
        if uid == self.chat_id or uid in self.allowed_users:
            return True
        if self.chat_id.startswith("-"):  # the trading chat is itself a group: its admins are the owners
            try:
                r = self._poll_session.get(f"{self.api_base}/getChatMember",
                                           params={"chat_id": self.chat_id, "user_id": uid}, timeout=10).json()
                return (r.get("result") or {}).get("status") in ("creator", "administrator")
            except Exception as exc:
                logger.warning("Telegram getChatMember failed: %s", exc)
        return False

    def register_scanner_commands(self) -> None:
        """In the scanner group the command menu shows the scanner only, never the trading commands."""
        cid = self.scanner_chat()
        if not (self.enabled and cid):
            return
        try:
            with self._send_lock:
                self._send_session.post(f"{self.api_base}/setMyCommands", timeout=15, json={
                    "commands": [{"command": SCANNER_CMD[1:], "description": "Настройки сканера паттернов"}],
                    "scope": {"type": "chat", "chat_id": cid}})
        except Exception as exc:
            logger.warning("Telegram scanner commands: %s", exc)

    def format_scanner_panel(self) -> str:
        named = [("1 час", getattr(self, "rev_scanner_1h", None)), ("4 часа", getattr(self, "rev_scanner", None))]
        named += [(label, getattr(self, "rev_big", {}).get(k)) for k, label in (("1d", "День"), ("1w", "Неделя"), ("1mo", "Месяц"))]
        lines = ["🔎 <b>СКАНЕР ПАТТЕРНОВ</b>", "Только сигналы, сделки по ним не открываются.", ""]
        lines += [f"{'🟢' if sc.is_on() else '⚪'} {name}: {'ВКЛ' if sc.is_on() else 'ВЫКЛ'}"
                  for name, sc in named if sc is not None and sc.cfg.enabled]
        return "\n".join(lines)

    def send_scanner_panel(self, chat_id: str) -> bool:
        return self.send_message(self.format_scanner_panel(), reply_markup={"inline_keyboard": self._scanner_rows()}, chat_id=chat_id)

    def send_scanner(self, text: str) -> bool:
        """A scanner message: to the linked group, to the trading chat when there is none or the group refuses it."""
        cid = self.scanner_chat()
        if not cid:
            return self.send_message(text)
        if self.send_message(text, reply_markup=SCANNER_PANEL_KB, chat_id=cid):
            return True
        new_cid = self.scanner_chat()
        if new_cid != cid and self.send_message(text, reply_markup=SCANNER_PANEL_KB, chat_id=new_cid):
            return True
        self._note_send_error(text)
        return self.send_message("⚠️ <i>Не дошло в группу сканера, присылаю сюда.</i>\n" + text)

    def enqueue_scanner(self, text: str) -> None:
        if not self.enabled:
            self.send_message(text)
            return
        self._ensure_out_worker()
        try:
            self._out_q.put_nowait(("scanner", text))
        except queue.Full:
            logger.warning("Telegram outgoing queue full (%d) - dropping scanner message", TG_QUEUE_MAX)

    def _scanner_panel_reply(self, cid: str, msg_id: int) -> None:
        if cid == self.scanner_chat():
            kb = {"inline_keyboard": self._scanner_rows()}
            txt = self.format_scanner_panel()
        else:
            kb = self._status_inline_keyboard()
            txt = self.format_status()
        if msg_id > 0:
            self.edit_message_text(cid, msg_id, txt, reply_markup=kb)
        else:
            self.send_message(txt, reply_markup=kb, chat_id=cid)

    def _macro_inline_keyboard(self) -> Dict[str, Any]:
        return {
            "inline_keyboard": [
                [{"text": "🔓 Сброс блокировок", "callback_data": "reset_locks_prompt"}],
            ]
        }

    @staticmethod
    def _reset_locks_confirm_keyboard() -> Dict[str, Any]:
        return {
            "inline_keyboard": [
                [
                    {"text": "✅ Да, сбросить блокировки", "callback_data": "reset_locks_confirm"},
                    {"text": "❌ Отмена", "callback_data": "reset_locks_cancel"},
                ]
            ]
        }

    def _handle_news_callback(self, cdata: str, cq: Dict[str, Any], cid: str, msg_id: int) -> None:
        from ai_trader_v2 import news_watch as NW
        n = getattr(self, "news", None)
        if cdata == "nf_no":
            self._answer_callback(cq["id"], "Ок, не замораживаем")
            if msg_id > 0:
                self.edit_message_reply_markup_safe(cid, msg_id, "❌ <i>Решение: не замораживать.</i>")
            return
        parts = cdata.split(":")
        valid_syms = set(n.long_syms) | set(n.short_syms) if n is not None else set()
        if len(parts) < 3 or parts[1] not in valid_syms or parts[2] not in ("LONG", "SHORT"):
            self._answer_callback(cq["id"], "Неизвестная монета")
            return
        sym, side = parts[1], parts[2]
        coin = sym.replace("USDT", "")
        side_ru = "шортов" if side == "SHORT" else "лонгов"
        if parts[0] == "nf_un":
            NW.clear_freeze(self.journal, sym, side)
            self._answer_callback(cq["id"], f"🔥 {coin}: заморозка снята")
            self.send_message(f"🔥 <b>{coin}</b>: заморозка {side_ru} снята досрочно.", chat_id=cid)
            return
        try:
            hours = max(1, min(168, int(parts[3])))
        except Exception:
            hours = 24
        until = int(time.time() * 1000) + hours * 3_600_000
        NW.set_freeze(self.journal, sym, side, until)
        self._answer_callback(cq["id"], f"🧊 {coin}: без {side_ru} {hours}ч")
        note = (
            f"🧊 <b>Решение: {coin} без {side_ru} {hours}ч</b> (до <code>{fmt_warsaw_ts_ms(until, '%d.%m %H:%M')}</code>).\n"
            "Открытые сделки не трогаются. Снять досрочно — кнопкой в «Статусе»."
        )
        if msg_id > 0:
            self.edit_message_reply_markup_safe(cid, msg_id, note)
        else:
            self.send_message(note, chat_id=cid)

    def edit_message_reply_markup_safe(self, cid: str, msg_id: int, appended: str) -> None:
        """Remove the buttons from a proposal and append the decision (keeps the original news text)."""
        try:
            with self._send_lock:
                self._send_session.post(
                    f"{self.api_base}/editMessageReplyMarkup",
                    json={"chat_id": str(cid), "message_id": int(msg_id), "reply_markup": {"inline_keyboard": []}},
                    timeout=10,
                )
        except Exception:
            pass
        self.send_message(appended, chat_id=cid)

    def _daily_limit_label(self) -> str:
        lim = float(self.executor.daily_loss_limit_pct)
        return f"-{lim:g}%" if lim > 0 else "выкл"

    def _format_reset_locks_report(self, res: Dict[str, Any]) -> str:
        cleared: List[str] = []
        if res.get("daily_stop"):
            lim_s = f"-{self.executor.daily_loss_limit_pct:g}%" if self.executor.daily_loss_limit_pct > 0 else ""
            cleared.append(f"• Дневной стоп ({lim_s} UTC) — снят, базовое эквити обновлено")
        ac_list = res.get("ac_pauses") or []
        if ac_list:
            cleared.append(f"• Паузы AC {self.executor.ac_pause_hours}ч: <code>{', '.join(ac_list)}</code>")
        prob_list = res.get("probations") or []
        if prob_list:
            short_p = [s.replace("USDT", "") for s in prob_list]
            cleared.append(f"• Coin Probation: <code>{', '.join(short_p)}</code>")
        cd_list = res.get("cooldowns") or []
        if cd_list:
            cleared.append(f"• Кулдауны после закрытия: <code>{', '.join(cd_list)}</code>")
        sl_hist_cnt = int(res.get("sl_histories_cleared") or 0)
        if sl_hist_cnt > 0:
            cleared.append(f"• Счётчики Hard SL (Probation): <code>{sl_hist_cnt}</code> монет")
        salvo_cnt = int(res.get("antisalvo_cleared") or 0)
        if salvo_cnt > 0:
            cleared.append(f"• Счётчик AntiSalvo текущего бара: <code>{salvo_cnt}</code>")

        if cleared:
            body = "\n".join(cleared)
            return (
                "🔓 <b>БЛОКИРОВКИ ВХОДОВ СБРОШЕНЫ</b>\n"
                "Открытые позиции и их SL/TP на бирже не затронуты.\n\n"
                f"<b>Снято:</b>\n{body}"
            )
        return (
            "🔓 <b>СБРОС БЛОКИРОВОК ВЫПОЛНЕН</b>\n"
            "Активных локальных блокировок не было — входы свободны 🟢\n"
            "Открытые позиции и их SL/TP на бирже не затронуты."
        )

    def _positions_inline_keyboard(self) -> Optional[Dict[str, Any]]:
        return None

    # ------------------------------------------------------------------
    # L2_news View Formatters
    # ------------------------------------------------------------------
    def _btc_line(self, btc: Any) -> str:
        """One line: regime + storm with the daily ATR % vs threshold."""
        if btc is None:
            return "BTC: ⏳ режим ещё считается"
        if btc.allow_short:
            mode = "🔴 только шорты"
        elif btc.allow_long:
            mode = "🟢 только лонги"
        else:
            mode = "⚪ спим (лонги и шорты закрыты)"
        thr = float(self.cfg.get("storm_atr1d_threshold_pct", 4.0) or 4.0)
        if btc.in_storm:
            storm = f"⚡ шторм (ATR <code>{btc.atr1d_pct:.2f}%</code> &gt; {thr:g}%)"
        else:
            storm = f"🌤 без шторма (ATR <code>{btc.atr1d_pct:.2f}%</code>, шторм при &gt; {thr:g}%)"
        return f"BTC: <b>{mode}</b> | {storm}"

    def _pauses_line(self, now_ms: int) -> List[str]:
        parts: List[str] = []
        for side in ("LONG", "SHORT"):
            until = int(self.journal.get_ac_pause_until_ms(side) or 0)
            if until > now_ms:
                parts.append(f"AC {'лонг' if side == 'LONG' else 'шорт'} до {fmt_warsaw_ts_ms(until, '%H:%M')}")
        probs = self.journal.get_all_active_probations(now_ms)
        if probs:
            parts.append("карантин: " + ", ".join(s.replace("USDT", "") for s, _ in probs))
        return [f"🧊 Паузы: {'; '.join(parts) if parts else 'нет'}"]

    def format_status(self) -> str:
        """Compact live status: only what changes. Static settings live in format_settings()."""
        try:
            ds = self.executor.check_daily_stop()
        except Exception as exc:
            logger.warning("format_status balance refresh fallback: %s", exc)
            eq = self.executor.last_equity
            ds = self.journal.ensure_daily_state(eq)
            pnl = eq - ds["start_equity"]
            ds["current_equity"] = eq
            ds["daily_pnl_usd"] = round(pnl, 2)
            ds["daily_pnl_pct"] = round((pnl / ds["start_equity"] * 100.0) if ds["start_equity"] > 0 else 0.0, 2)

        now_ms = int(time.time() * 1000)
        stats = self.journal.get_total_realized_stats()
        snap = self.executor.get_margin_reserve_snapshot()
        paused = self.journal.is_paused()
        btc = self.get_btc_regime()
        macro_st = self.get_macro_status()
        daily_halted = (self.executor.daily_loss_limit_pct > 0) and bool(ds.get("halted"))
        run_state = "⏸ ПАУЗА" if paused else (f"🚨 СТОП -{self.executor.daily_loss_limit_pct:.0f}% UTC" if daily_halted else "▶️ В РАБОТЕ")
        limit_lbl = f"-{self.executor.daily_loss_limit_pct:.0f}%" if self.executor.daily_loss_limit_pct > 0 else "выкл"
        macro_line = macro_st.short_label if macro_st else "⚪ календарь не подключён"

        lines = [f"📊 <b>Vika Hybrid | {self._exchange_name()} {self.executor.mode.upper()} | {run_state}</b>"]
        if getattr(self.executor, "dd_halt_enabled", False) and self.journal.get_kv("dd_halt", "0") == "1":
            lines.append(f"🛑 <b>Основной бот остановлен (просадка −{self.executor.dd_halt_pct:.0f}%)</b> — свои монеты торгуют")
        if not self.executor.margin_mode_verified:
            safe_err = str(self.executor.margin_mode_error).replace("<", "&lt;").replace(">", "&gt;")
            lines.append(f"🚨 <b>ОШИБКА ИЗОЛИРОВАННОЙ МАРЖИ — ВХОДЫ ЗАБЛОКИРОВАНЫ:</b> <code>{safe_err}</code>")
        news = self._news_lines()
        news_head = news[0] if news else ""
        lines.extend([
            self._btc_line(btc),
            *( [r3s] if (r3s := self._r3_line()) else [] ),
            f"💰 <b>${ds['current_equity']:,.2f}</b> (плав. <code>{snap['unr_open']:+,.2f}$</code>) | "
            f"день <b>{ds['daily_pnl_usd']:+,.2f}$</b> / стоп <code>{limit_lbl}</code>",
            f"🏆 <b>{stats['pnl_usd']:+,.2f}$</b> | {stats['trades']} сделок | WR {stats['wr']:.1f}% | стопов {stats['sl']}",
            *( [ql] if (ql := self._quality_line()) else [] ),
            f"🧩 Позиции: шорт <b>{snap['open_short']}/{self.executor.max_same_dir}</b> | лонг <b>{snap['open_long']}/{self.executor.max_same_dir}</b> | "
            f"всего <b>{snap['open_total']}/{self.executor.max_open}</b>",
            " | ".join(x for x in (news_head, self._pauses_line(now_ms)[0]) if x),
            *news[1:],
            f"🗓 Макро: {macro_line}",
        ])
        if self.executor.stale_warnings:
            lines.append("\n⚠️ <b>Внешние позиции/ордера на бирже:</b>")
            for w in self.executor.stale_warnings[:4]:
                lines.append(f"  • <code>{w}</code>")
        return "\n".join(lines)

    def format_settings(self) -> str:
        """Static trading settings (moved out of the live status)."""
        snap = self.executor.get_margin_reserve_snapshot()
        dep_mode = self.journal.get_deposit_pct_mode()
        storm_slot_mode = self.journal.get_storm_slot_pct_mode()
        eff_storm_mult = self.executor.get_effective_storm_size_mult()
        limit_lbl = f"-{self.executor.daily_loss_limit_pct:.0f}%" if self.executor.daily_loss_limit_pct > 0 else "выкл"
        storm_mult_note = f" ×{eff_storm_mult:g}" if snap["in_storm"] else ""
        cap_tag = f"${snap['effective_cap_usd']:,.0f}" + (f" ⚡ШТОРМ{storm_mult_note}" if snap["in_storm"] else "")
        norm_slot_pct = self.executor.margin_pct * 100.0
        storm_slot_pct = norm_slot_pct * eff_storm_mult
        fcfg = self.cfg.get("filters", {}) or {}
        min_adx15 = float(fcfg.get("min_adx15", 0.0) or 0.0)
        min_rvol_l = float(fcfg.get("min_rvol_long", 0.0) or 0.0)
        sl_n, tp_n = self.executor.dca_sl_pct * 100.0, self.executor.dca_tp_pct * 100.0
        sl_s, tp_s = self.executor.storm_sl_pct * 100.0, self.executor.storm_tp_pct * 100.0
        be_tr, be_lk = self.executor.be_trigger_pct * 100.0, self.executor.be_lock_pct * 100.0
        tr_tr, tr_ds = self.executor.trail_trigger_pct * 100.0, self.executor.trail_distance_pct * 100.0
        str_tr, str_ds = self.executor.storm_trail_trigger_pct * 100.0, self.executor.storm_trail_distance_pct * 100.0
        trail_txt = (f" | Trail(15m): <code>+{tr_tr:g}% / -{tr_ds:g}%</code>" if (tr_tr > 0 and tr_ds > 0) else "") + (
            f" | Trail⚡: <code>+{str_tr:g}% / -{str_ds:g}%</code>" if (str_tr > 0 and str_ds > 0) and (str_tr, str_ds) != (tr_tr, tr_ds) else "") + (
            " | ⚡без: " + ", ".join(sorted(x.replace("USDT", "") for x in self.executor.storm_blocked_symbols))
            if self.executor.storm_blocked_symbols else "")
        taper_txt = "/".join(f"{x:g}" for x in self.executor.same_dir_taper)
        adapt_txt = (
            f" | BTC15-против: <code>×{self.executor.btc15_contra_mult:g}</code> | Taper: <code>{taper_txt}</code>"
            if self.executor.btc15_adaptive_enabled else ""
        )
        q4_dir_note = ""
        if self.executor.q4_idle_enabled:
            if self.executor.q4_short_enabled and not self.executor.q4_long_enabled:
                q4_dir_note = "только SHORT, "
            elif self.executor.q4_long_enabled and not self.executor.q4_short_enabled:
                q4_dir_note = "только LONG, "
        q4_state = (
            f"🟢 вкл ({q4_dir_note}добор при ≤{self.executor.q4_max_open_for_entry} слотах)"
            if self.executor.q4_idle_enabled else "⚪ выкл"
        )
        return "\n".join([
            f"⚙️ <b>НАСТРОЙКИ Vika Hybrid (H2.3)</b>",
            f"Плечо: <code>{self.executor.leverage}x {self.executor.margin_mode}</code> | Дневной стоп: <code>{limit_lbl}</code>",
            f"🎯 Вход: <b>100% одним ордером</b> | Депозит: <b>{dep_mode}%</b>",
            f"📐 Слот ({self.executor.max_same_dir}×{norm_slot_pct:g}%): <code>{norm_slot_pct:g}%</code> обычный / <code>{storm_slot_pct:g}%</code> шторм (⚡Шторм слот: <b>{storm_slot_mode}%</b>){adapt_txt}",
            f"🛡 SL/TP: <code>-{sl_n:g}% / +{tp_n:g}%</code> (шторм <code>-{sl_s:g}% / +{tp_s:g}%</code>) | BE: <code>+{be_tr:g}% → +{be_lk:.2f}%</code>{trail_txt}",
            *( [v7l] if (v7l := V7.info_line(getattr(self.executor, "v7", V7.V7Config()), self.journal)) else [] ),
            *( [owl] if (owl := OWN.info_line(getattr(self.executor, "own", OWN.OwnConfig(False, 0.1, 72, ())), self.journal)) else [] ),
            f"🔎 Фильтры H2.3: <code>ADX15 ≥ {min_adx15:g}</code> | <code>LONG RVOL ≥ {min_rvol_l:g}</code> (при BTC15▲/▼: 14 / 0.95)",
            f"🎯 Добор Q4 (Swing Trap): {q4_state}",
            self._btc_filters_line(),
            f"💼 Кап слота: <code>{cap_tag}</code> | Резерв {self._exchange_name()}: <b>{snap['reserve_pct']:.1f}% / {snap['limit_pct']:.0f}%</b> (<code>${snap['reserved_usd']:,.1f}</code>)",
            f"🧊 Паузы после Hard SL: AC {self.executor.ac_pause_hours}ч | SL-кулдаун монеты <code>{self.executor.coin_sl_cooldown_hours}ч</code> | Probation ({self.executor.probation_pause_days}д)",
            "🗓 Макрокалендарь: Europe/Warsaw, пауза входов [-60м..+45м) вокруг FOMC/CPI/NFP",
        ])

    def _btc_filters_line(self) -> str:
        """All entry filters tied to BTC / crowd, for the Settings screen and the startup message."""
        cfg = self.cfg or {}
        parts = ["режим BTC 4H+1D"]
        ls_z = float((cfg.get("filters") or {}).get("retail_ls_max_abs_z", 0.0) or 0.0)
        if ls_z > 0:
            parts.append(f"Retail L/S: лонг ⛔ при <code>z &gt; +{ls_z:g}</code>, шорт ⛔ при <code>z &lt; -{ls_z:g}</code>")
        r3 = cfg.get("r3_btc_rsi_filter") or {}
        if r3.get("enabled"):
            thr = float(r3.get("threshold", 50.0))
            parts.append(f"R3 RSI{int(r3.get('period', 56))} BTC (лонг при &gt;{thr:.0f}, шорт при &lt;{100 - thr:.0f})")
        ch = cfg.get("btc_chase_filter") or {}
        if ch.get("enabled"):
            mins = int(ch.get("bars", 4)) * 15
            parts.append(f"Вдогонку: пропуск, если BTC за {mins}м &gt; <code>{float(ch.get('max_move_pct', 0.7)):g}%</code> в сторону сделки")
        os_ = cfg.get("btc_oversold_long") or {}
        if os_.get("enabled"):
            parts.append(f"BTC перепродан: лонг ⛔ при стохастике 15м ≤ <code>{float(os_.get('k_max', 26.05)):g}</code>")
        hb = cfg.get("main_hours_block") or {}
        hrs = sorted(int(h) for h in hb.get("utc_hours", ()))
        if hb.get("enabled") and hrs:
            parts.append(f"Основной бот: нет входов {hrs[0]:02d}–{hrs[-1] + 1:02d} UTC")
        return "🧭 Фильтры BTC: " + " | ".join(parts)

    def format_open_positions(self) -> str:
        active = self.journal.get_active_positions()
        snap = self.executor.get_margin_reserve_snapshot()
        header = (
            f"📈 <b>ОТКРЫТЫЕ ПОЗИЦИИ | Vika Hybrid</b>\n"
            f"🟢 LONG: <b>{snap['open_long']}/{self.executor.max_same_dir}</b> | 🔴 SHORT: <b>{snap['open_short']}/{self.executor.max_same_dir}</b> | "
            f"Резерв: <b>{snap['reserve_pct']:.1f}% / {snap['limit_pct']:.0f}%</b>"
        )
        if not active:
            return header + "\n\nСейчас открытых позиций нет."

        ex_map = self.executor.last_exchange_positions
        lines = [header]
        for p in active:
            sym = p["symbol"]
            badge = "🟢 LONG" if p["side"] == "LONG" else "🔴 SHORT"
            k_short = KEY_SHORT_NAMES.get(p["key_name"], LONG_KEY_SHORT_NAMES.get(p["key_name"], p["key_name"]))
            q4_tag = " [Добор]" if p["key_name"] == "Q4_QUIET_SWING_TRAP" else ""
            be_txt = "🛡 <b>BE +0.30% активен</b>" if p["be_active"] else f"⏳ BE при <code>{p['be_trigger_price']}</code>"
            storm_tag = " ⚡ШТОРМ" if p.get("in_storm") else ""

            upnl_txt = "—"
            if sym in ex_map:
                upnl = float(ex_map[sym].get("unrealisedPnl") or 0.0)
                margin = max(float(p["margin_usd"]), 1.0)
                upnl_txt = f"<b>{upnl:+,.2f}$ ({upnl / margin * 100.0:+.1f}%)</b>"

            lines.append(
                f"\n<b>{sym}</b> {badge} <code>{p['leverage']}x</code>{storm_tag}{q4_tag} | <code>{k_short}</code>\n"
                f"  Вход: <code>{p['entry_price']}</code> | PnL: {upnl_txt}\n"
                f"  TP: <code>{p['tp_price']}</code> | SL: <code>{p['sl_price']}</code> | {be_txt}\n"
                f"  Маржа: <code>${float(p['margin_usd']):,.1f}</code>{self._entry_z_txt(p)}"
            )
        return "\n".join(lines)

    @staticmethod
    def _entry_z_txt(p: Dict[str, Any]) -> str:
        """Retail L/S z saved at entry (display only)."""
        try:
            f = json.loads(p.get("filters_json") or "{}")
            z = f.get("retail_ls_z")
            return "" if z is None else f" | z на входе: <code>{float(z):+.2f}</code>"
        except Exception:
            return ""

    def format_macro_and_pauses(self) -> str:
        now_ms = int(time.time() * 1000)
        macro_st = self.get_macro_status()
        lines = ["🌐 <b>МАКРОКАЛЕНДАРЬ И ПАУЗЫ | Vika Hybrid</b>"]
        if macro_st is None:
            lines.append("Календарь: <code>отключён</code>")
        else:
            lines.append(f"Статус окна <code>[-{macro_st.pre_minutes}m .. +{macro_st.post_minutes}m)</code>: {macro_st.short_label}")
            hz_warn = " ⚠️ <b>&lt; 3 дн. — обнови!</b>" if macro_st.horizon_warning else " ✅"
            lines.append(f"Горизонт календаря: <code>{macro_st.horizon_days:.1f} дн.</code> | Часовой пояс: <code>Europe/Warsaw</code>{hz_warn}")
            if macro_st.upcoming_events:
                lines.append("\n📅 <b>Ближайшие FOMC / CPI / NFP (Польша, CET/CEST):</b>")
                for ev in macro_st.upcoming_events[:6]:
                    dt_s = ev.dt_warsaw.strftime("%Y-%m-%d %H:%M %Z")
                    w_start, w_end = ev.window_warsaw(macro_st.pre_minutes, macro_st.post_minutes)
                    win_s = f"{w_start.strftime('%H:%M')}–{w_end.strftime('%H:%M')}"
                    lines.append(f"  • <b>{ev.event_type:<4}</b> <code>{dt_s}</code> (пауза <code>{win_s}</code>) — {ev.title}")
            else:
                lines.append("\n⚠️ Будущих событий в <code>config/macro_events_utc.json</code> нет!")

        ac_l = _fmt_until(self.journal.get_ac_pause_until_ms("LONG"), now_ms)
        ac_s = _fmt_until(self.journal.get_ac_pause_until_ms("SHORT"), now_ms)
        probs = self.journal.get_all_active_probations(now_ms)
        lines.append(f"\n🧊 <b>AC {self.executor.ac_pause_hours}ч (Anti-Cascade, только Hard SL):</b>")
        lines.append(f"  • 🟢 LONG: {ac_l}")
        lines.append(f"  • 🔴 SHORT: {ac_s}")
        lines.append(f"\n⛔ <b>Coin Probation ({self.executor.probation_sl_count} Hard SL / {self.executor.probation_window_days}д → {self.executor.probation_pause_days}д):</b>")
        if probs:
            for sym, until_ms in probs:
                lines.append(f"  • <b>{sym}</b>: {_fmt_until(until_ms, now_ms)}")
        else:
            lines.append("  • Активных карантинов нет 🟢")
        return "\n".join(lines)

    def format_portfolio(self) -> str:
        l_evals = self.get_latest_long_evals()
        s_evals = self.get_latest_evals()
        btc = self.get_btc_regime()
        now_ms = int(time.time() * 1000)
        prob_syms = {s for s, _ in self.journal.get_all_active_probations(now_ms)}
        fcfg = self.cfg.get("filters", {}) or {}
        ls_max_z = float(fcfg.get("retail_ls_max_abs_z", 1.0))
        disabled_keys = {str(x) for x in (fcfg.get("disabled_keys") or [])}
        allow_long = bool(btc.allow_long) if btc else False
        allow_short = bool(btc.allow_short) if btc else False
        storm_hidden = (
            {str(x).upper() for x in (getattr(self.executor, "storm_blocked_symbols", None) or [])}
            if (btc is not None and bool(getattr(btc, "in_storm", False)))
            else set()
        )

        lines = [f"🪙 <b>ПОРТФЕЛЬ All-Thick-18 ({self.n_long}L + {self.n_short}S)</b>"]
        if btc:
            lines.append(btc.mode_label)
        lines.append(
            f"<i>🟢 допущена | ⛔ блок z &gt; +{ls_max_z:.1f} (LONG), z &lt; -{ls_max_z:.1f} (SHORT) / Probation / откл.ключ | ⚪ откл. BTC</i>"
        )

        if self.n_long > 0:
            l_rows: List[str] = []
            allowed_l = 0
            for c in self.cfg.get("long_coins", []):
                sym = c["symbol"]
                if sym.upper() in storm_hidden:
                    continue
                k_full = str(c["key"])
                ks = k_full.split("_")[0] + ("L" if k_full.startswith("K") and k_full.endswith("_L") else "")
                is_k_off = k_full in disabled_keys
                ev = l_evals.get(sym)
                if ev is None:
                    if is_k_off:
                        l_rows.append(f"⛔ <code>{sym[:-4]:<9}</code> {ks:<3} | откл. ключ")
                    else:
                        l_rows.append(f"• <code>{sym[:-4]:<9}</code> {ks} | ⏳")
                    continue
                ls_s = f"z={ev.retail_ls_z:+.1f}" if ev.retail_ls_available else "z=n/a"
                in_prob = sym in prob_syms
                ls_blk = ev.retail_ls_available and (ev.retail_ls_z > ls_max_z)
                if not allow_long:
                    ico = "⚪"
                elif is_k_off or in_prob or ls_blk:
                    ico = "⛔"
                else:
                    ico = "🟢"
                    allowed_l += 1
                prob_tag = " [P]" if in_prob else (" [откл.ключ]" if is_k_off else "")
                l_rows.append(f"{ico} <code>{sym[:-4]:<9}</code> {ks:<3} | {ls_s}{prob_tag}")
            l_hdr = (
                f"\n🟢 <b>LONG ({self.n_long} | допущено: {allowed_l}):</b>"
                if allow_long
                else f"\n⚪ <b>LONG ({self.n_long} | откл. BTC):</b>"
            )
            lines.append(l_hdr)
            if allow_long:
                lines.extend(l_rows)

        if self.n_short > 0:
            s_rows: List[str] = []
            allowed_s = 0
            for c in self.cfg.get("short_coins", self.cfg.get("coins", [])):
                sym = c["symbol"]
                if sym.upper() in storm_hidden:
                    continue
                k_full = str(c["key"])
                ks = k_full.split("_")[0]
                is_k_off = k_full in disabled_keys
                ev = s_evals.get(sym)
                if ev is None:
                    if is_k_off:
                        s_rows.append(f"⛔ <code>{sym[:-4]:<9}</code> {ks:<3} | откл. ключ (Q4 активен)")
                    else:
                        s_rows.append(f"• <code>{sym[:-4]:<9}</code> {ks} | ⏳")
                    continue
                ls_s = f"z={ev.retail_ls_z:+.1f}" if ev.retail_ls_available else "z=n/a"
                in_prob = sym in prob_syms
                ls_blk = ev.retail_ls_available and (ev.retail_ls_z < -ls_max_z)
                if not allow_short:
                    ico = "⚪"
                elif is_k_off or in_prob or ls_blk:
                    ico = "⛔"
                else:
                    ico = "🟢"
                    allowed_s += 1
                prob_tag = " [P]" if in_prob else (" [откл.T1, Q4 вкл]" if is_k_off else "")
                s_rows.append(f"{ico} <code>{sym[:-4]:<9}</code> {ks:<3} | {ls_s}{prob_tag} | 4H:{ev.slope4h_pct:+.1f}%")
            s_hdr = (
                f"\n🔴 <b>SHORT ({self.n_short} | допущено: {allowed_s}):</b>"
                if allow_short
                else f"\n⚪ <b>SHORT ({self.n_short} | откл. BTC):</b>"
            )
            lines.append(s_hdr)
            if allow_short:
                lines.extend(s_rows)

        if storm_hidden:
            lines.append("\n⚡ <i>В шторм не торгуют: " + ", ".join(sorted(x.replace("USDT", "") for x in storm_hidden)) + "</i>")

        return "\n".join(lines)

    def format_history(self) -> str:
        closed = self.journal.get_recent_closed(limit=10)
        if not closed:
            return "📜 <b>ИСТОРИЯ СДЕЛОК | Vika Hybrid</b>\nЗакрытых сделок пока нет."
        lines = ["📜 <b>ПОСЛЕДНИЕ 10 СДЕЛОК | Vika Hybrid</b>"]
        for r in closed:
            pnl = float(r.get("pnl_usd") or 0.0)
            pct = float(r.get("pnl_pct") or 0.0)
            reason = str(r.get("exit_reason") or "CLOSED")
            if reason in ("SL", "HARD_SL", "EQL_SL", "OWN_SL"):
                icon = "❌"
            elif reason == "BE":
                icon = "🛡"
            elif reason == "SYNC_MISSING":
                icon = "⚠️"
            elif reason == "PANIC_CLOSE" and pnl <= 0:
                icon = "🛑"
            else:
                icon = "✅"
            dt = fmt_warsaw_ts_ms(int(r["closed_at"]), "%m-%d %H:%M")
            side_s = "L" if r["side"] == "LONG" else "S"
            kn = str(r.get("key_name") or "")
            k_lbl = KEY_SHORT_NAMES.get(kn, LONG_KEY_SHORT_NAMES.get(kn, kn.split("_")[0] if kn else ""))
            k_tag = f" {k_lbl}" if kn == "Q4_QUIET_SWING_TRAP" else ""
            lines.append(
                f"{icon} <code>{dt}</code> <b>{r['symbol'][:-4]}</b>({side_s}){k_tag} [{reason}] "
                f"<b>{pnl:+,.2f}$ ({pct:+.1f}%)</b>"
            )
        return "\n".join(lines)

    def format_history_days(self, days: int) -> List[str]:
        """/history N: every trade closed in the last N days, split into messages that fit Telegram's limit."""
        days = min(365, max(1, int(days)))
        rows = self.journal.get_closed_since(int(time.time() * 1000) - days * 86_400_000)
        head = f"📜 <b>СДЕЛКИ ЗА {days} ДН. | Vika Hybrid</b>"
        if not rows:
            return [head + "\nЗакрытых сделок нет."]
        stops = ("SL", "HARD_SL", "EQL_SL", "OWN_SL")
        pnls = [float(r.get("pnl_usd") or 0.0) for r in rows]
        lines = [
            head,
            f"Всего: {len(rows)} | в плюс: {sum(p > 0 for p in pnls)} | "
            f"по стопу: {sum(str(r.get('exit_reason')) in stops for r in rows)} | итог: <b>{sum(pnls):+,.2f}$</b>",
            "Вход → выход (Варшава), монета, причина, результат:",
        ]
        for r, pnl in zip(rows, pnls):
            reason = str(r.get("exit_reason") or "CLOSED")
            icon = "❌" if reason in stops else ("✅" if pnl > 0 else "➖")
            t_in = fmt_warsaw_ts_ms(int(r["opened_at"]), "%d.%m %H:%M")
            t_out = fmt_warsaw_ts_ms(int(r["closed_at"]), "%d.%m %H:%M")
            own = "свои" if str(r.get("key_name") or "").startswith("OWN_") else "осн"
            lines.append(
                f"{icon} {t_in} → {t_out} <b>{r['symbol'][:-4]}</b>({'L' if r['side'] == 'LONG' else 'S'}) {own} "
                f"[{html.escape(reason)}] {pnl:+,.2f}$ ({float(r.get('pnl_pct') or 0.0):+.1f}%)"
            )
        out, cur = [], ""
        for ln in lines:
            if cur and len(cur) + 1 + len(ln) > 3800:
                out.append(cur)
                cur = ln
            else:
                cur = f"{cur}\n{ln}" if cur else ln
        return out + [cur]

    def format_skipped(self, text: str = "") -> str:
        """/skipped [hours] - journal of skipped signals (display only)."""
        sj = getattr(self, "skipped", None)
        if sj is None:
            return "Журнал отсечённых сигналов недоступен."
        hours = 24.0
        parts = str(text or "").split()
        if len(parts) > 1:
            try:
                hours = min(720.0, max(1.0, float(parts[1].replace(",", "."))))
            except ValueError:
                pass
        return sj.format_report(hours=hours)

    def format_scan_report(self) -> str:
        now_ms = int(time.time() * 1000)
        btc = self.get_btc_regime()
        macro_st = self.get_macro_status()
        snap = self.executor.get_margin_reserve_snapshot()
        dep_mode = self.journal.get_deposit_pct_mode()
        storm_slot_mode = self.journal.get_storm_slot_pct_mode()
        eff_storm_mult = self.executor.get_effective_storm_size_mult()
        norm_slot_pct = self.executor.margin_pct * 100.0
        eff_slot_pct = norm_slot_pct * (eff_storm_mult if snap["in_storm"] else 1.0) * (dep_mode / 100.0)
        free_slots = max(0, self.executor.max_open - int(snap["open_total"]))

        if btc is not None:
            btc_dir = (
                "🟢 LONG" if btc.allow_long else ("🔴 SHORT" if btc.allow_short else "⚪ NEUTRAL (входы закрыты)")
            )
            storm_txt = f"⚡ ШТОРМ (1D ATR <code>{btc.atr1d_pct:.2f}%</code> &gt; {float(self.cfg.get('storm_atr1d_threshold_pct', 4.0) or 4.0):g}%)" if btc.in_storm else f"🟢 Норма (1D ATR <code>{btc.atr1d_pct:.2f}%</code>)"
        else:
            btc_dir = "⏳ сканируется"
            storm_txt = "⏳ нет данных"

        macro_line = macro_st.short_label if macro_st else "⚪ выкл"
        latest = self.diagnostics.get_latest_scan()
        if latest is None:
            l_ev = self.get_latest_long_evals()
            s_ev = self.get_latest_evals()
            if l_ev or s_ev:
                latest = self.diagnostics.record_scan(
                    bar_ts_ms=now_ms,
                    long_evals=l_ev,
                    short_evals=s_ev,
                    cfg_filters=self.cfg.get("filters", {}),
                    btc_allow_long=bool(btc.allow_long) if btc else True,
                    btc_allow_short=bool(btc.allow_short) if btc else True,
                    now_ms=now_ms,
                )

        summary_24h = self.diagnostics.get_24h_scan_summary(now_ms)
        scan_time = fmt_warsaw_ts_ms(latest.bar_ts_ms, "%d.%m %H:%M %Z") if latest else "ещё не было"

        lines = [
            "🔍 <b>ОТЧЁТ ПО СКАНУ | Vika Hybrid</b>",
            f"Последний 15m скан: <code>{scan_time}</code>",
            "",
            "<b>Глобальные условия:</b>",
            f"  • Режим BTC: <b>{btc_dir}</b>",
            f"  • Волатильность: {storm_txt}",
            f"  • Макрокалендарь (Europe/Warsaw): {macro_line}",
            *( [f"  • {r3l}"] if (r3l := self._r3_line()) else [] ),
            f"  • Слоты: занято <b>{snap['open_total']}/{self.executor.max_open}</b> (свободно <b>{free_slots}</b> | 🟢L {snap['open_long']} / 🔴S {snap['open_short']})",
            f"  • Риск: <code>{self.executor.leverage}x</code> | слот <code>{eff_slot_pct:g}%</code> (шторм <code>{storm_slot_mode}%</code>, деп <code>{dep_mode}%</code>) | резерв <code>{snap['reserve_pct']:.1f}%/{snap['limit_pct']:.0f}%</code>",
            "",
        ]

        _dis = (self.cfg.get("filters", {}) or {}).get("disabled_keys") or []
        _storm_hide = (
            getattr(self.executor, "storm_blocked_symbols", None) or []
            if (btc is not None and bool(getattr(btc, "in_storm", False)))
            else []
        )
        cands = visible_scan_candidates(latest.candidates if latest is not None else [], _dis, _storm_hide)
        if latest is None or not cands:
            lines.append("⏳ <b>Кандидаты:</b> данных последнего скана пока нет.")
        else:
            lines.append(
                f"🎯 <b>Топ-5 ближайших к сделке</b> (сырых сигналов: <code>{latest.raw_signals_count}</code>, открыто: <code>{latest.opened_count}</code>):"
            )
            for idx, c in enumerate(cands[:5], 1):
                s_ico = "🟢L" if c.side == "LONG" else "🔴S"
                sym_s = c.symbol[:-4] if c.symbol.endswith("USDT") else c.symbol
                k_short = KEY_SHORT_NAMES.get(c.key, LONG_KEY_SHORT_NAMES.get(c.key, c.key.split("_")[0]))
                z_part = f", z={c.retail_ls_z:+.2f}" if c.retail_ls_z is not None else ""
                lines.append(
                    f"  {idx}. <b>{sym_s}</b> {s_ico} (<code>{k_short}</code>) — {c.reason_ru}\n"
                    f"     <i>ADX15={c.adx15:.1f}, RVOL={c.rvol:.2f}{z_part}</i>"
                )

        lines.append("")
        lines.append(
            f"📊 <b>Сводка за 24ч</b> (сканов: <code>{summary_24h['scans_count']}</code> | сырых: <code>{summary_24h['raw_signals']}</code> | открыто: <code>{summary_24h['opened_trades']}</code>):"
        )
        rej_map = summary_24h["rejections_by_category"]
        if rej_map:
            for cat, cnt in list(rej_map.items())[:8]:
                safe_cat = str(cat).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                lines.append(f"  • {safe_cat}: <code>{cnt}</code>")
        else:
            lines.append("  • Отклонений по фильтрам за 24ч не зафиксировано")
        return "\n".join(lines)

    def _news_freezes(self) -> List[Tuple[str, str, int]]:
        try:
            from ai_trader_v2 import news_watch as NW
            n = getattr(self, "news", None)
            if n is None:
                return []
            return NW.active_freezes(self.journal, {"LONG": n.long_syms, "SHORT": n.short_syms})
        except Exception:
            return []

    def _news_lines(self) -> List[str]:
        n = getattr(self, "news", None)
        if n is None:
            return []
        if not n.cfg.enabled:
            return ["📰 Новости: <b>выкл</b>"]
        warn = "" if n.anthropic_key() else " | ⚠️ нет ключа модели"
        lines = [f"📰 Новости: вкл{warn}"]
        for sym, side, until in self._news_freezes():
            lines.append(
                f"  🧊 {sym.replace('USDT', '')} без {'шортов' if side == 'SHORT' else 'лонгов'} до "
                f"<code>{fmt_warsaw_ts_ms(until, '%d.%m %H:%M')}</code>"
            )
        return lines

    def _quality_line(self) -> Optional[str]:
        """Rolling live WR / hard-stop rate vs backtest (display only)."""
        try:
            from ai_trader_v2 import quality_monitor as QM
            qc = QM.QualityConfig.from_cfg(self.cfg.get("quality_monitor"))
            if not qc.enabled:
                return None
            return QM.format_line(self.journal.get_rolling_quality(qc.window), qc)
        except Exception:
            return None

    def _r3_line(self) -> Optional[str]:
        """One-line R3 status for Telegram (display only, never affects trading)."""
        if self.get_r3_status is None:
            return None
        try:
            enabled, rsi, thr = self.get_r3_status()
        except Exception:
            return None
        if not enabled:
            return "🎯 R3: <b>выкл</b>"
        if rsi is None:
            return "🎯 R3: ⏳ ждёт данных BTC (пока ничего не блокирует)"
        long_ok = rsi > thr
        short_ok = (100.0 - rsi) > thr
        l_txt = "✅" if long_ok else "⛔"
        s_txt = "✅" if short_ok else "⛔"
        return f"🎯 R3: RSI BTC <code>{rsi:.1f}</code> → лонг {l_txt} / шорт {s_txt} <i>(лонг при &gt;{thr:.0f}, шорт при &lt;{100.0 - thr:.0f})</i>"

    def format_bot_errors(self) -> str:
        now_ms = int(time.time() * 1000)
        summary = self.diagnostics.get_24h_error_summary(now_ms)
        uptime_s = format_uptime_ru(summary["uptime_sec"])
        total = summary["total"]
        unrec = summary["unrecovered_count"]
        rec = summary["recovered_count"]

        if unrec == 0 and total == 0:
            health = "🟢 <b>Всё чисто — сбоев за 24ч не было</b>"
        elif unrec == 0:
            health = f"🟡 <b>Работает штатно</b> (было <code>{rec}</code> врем. предупреждений — бот справился автоповтором)"
        else:
            health = f"🔴 <b>Есть сбои, требующие внимания:</b> <code>{unrec}</code> (автоповтором решено: <code>{rec}</code>)"

        lines = [
            "🩺 <b>ОШИБКИ И ЗДОРОВЬЕ БОТА (24ч) | Vika Hybrid</b>",
            f"Статус: {health}",
            f"Аптайм с перезапуска: <code>{uptime_s}</code>",
            "",
            f"<b>События по категориям (всего {total}):</b>",
        ]
        by_cat = summary["by_category"]
        for cat_key in ("api_bybit", "orders_sl", "network", "macro", "other"):
            cnt = int(by_cat.get(cat_key, 0))
            if cat_key == "other" and cnt == 0:
                continue
            lines.append(f"  • {ERROR_CATEGORY_LABELS[cat_key]}: <code>{cnt}</code>")

        unrec_recent = summary.get("recent_unrecovered") or []
        if unrec_recent:
            lines.append("")
            lines.append(f"🔴 <b>Сбои, требующие внимания (последние {len(unrec_recent)}):</b>")
            for ev in unrec_recent:
                dt_s = fmt_warsaw_ts_ms(ev.ts_ms, "%d.%m %H:%M:%S %Z")
                sym_tag = f" <b>{ev.symbol[:-4] if ev.symbol.endswith('USDT') else ev.symbol}</b>" if ev.symbol else ""
                raw_s = short_raw_detail(ev.raw_message, max_len=160)
                detail_line = f"\n     <code>{raw_s}</code>" if raw_s else ""
                lines.append(f"  🔴 <code>{dt_s}</code>{sym_tag} — {ev.summary_ru}{detail_line}")

        recent = summary["recent_5"]
        lines.append("")
        if not recent:
            lines.append("✅ <b>Последние 5 ошибок:</b> журнал чист.")
        else:
            lines.append(f"📋 <b>Последние {len(recent)} событий:</b>")
            for ev in recent:
                dt_s = fmt_warsaw_ts_ms(ev.ts_ms, "%d.%m %H:%M:%S %Z")
                sym_tag = f" <b>{ev.symbol[:-4] if ev.symbol.endswith('USDT') else ev.symbol}</b>" if ev.symbol else ""
                ico = "🟡" if ev.recovered else "🔴"
                raw_s = short_raw_detail(ev.raw_message, max_len=120)
                detail_line = f"\n     <code>{raw_s}</code>" if raw_s else ""
                lines.append(f"  {ico} <code>{dt_s}</code>{sym_tag} — {ev.summary_ru}{detail_line}")

        if self.executor.stale_warnings:
            lines.append("\nℹ️ <b>Внешние позиции/ордера (не влияют на статус здоровья):</b>")
            for w in self.executor.stale_warnings[:4]:
                lines.append(f"  • <code>{short_raw_detail(w, max_len=100)}</code>")
        return "\n".join(lines)

    def format_startup_welcome(self, lev_status: Dict[str, str]) -> str:
        ds = self.executor.check_daily_stop()
        snap = self.executor.get_margin_reserve_snapshot()
        btc = self.get_btc_regime()
        macro_st = self.get_macro_status()
        paused = self.journal.is_paused()
        daily_halted = (self.executor.daily_loss_limit_pct > 0) and bool(ds.get("halted"))
        n_uniq = len(lev_status)
        ok_cnt = sum(1 for v in lev_status.values() if v.startswith("OK") or v.startswith("DRY_RUN"))
        fcfg = self.cfg.get("filters", {}) or {}
        ls_max_z = float(fcfg.get("retail_ls_max_abs_z", 1.0))
        min_adx15 = float(fcfg.get("min_adx15", 0.0) or 0.0)
        min_rvol_l = float(fcfg.get("min_rvol_long", 0.0) or 0.0)

        norm_slot_pct = self.executor.margin_pct * 100.0
        storm_slot_mode = self.journal.get_storm_slot_pct_mode()
        eff_storm_mult = self.executor.get_effective_storm_size_mult()
        storm_slot_pct = norm_slot_pct * eff_storm_mult
        q4_dir_note = ""
        if self.executor.q4_idle_enabled:
            if self.executor.q4_short_enabled and not self.executor.q4_long_enabled:
                q4_dir_note = "только SHORT, "
            elif self.executor.q4_long_enabled and not self.executor.q4_short_enabled:
                q4_dir_note = "только LONG, "
        q4_txt = f"вкл ({q4_dir_note}при ≤{self.executor.q4_max_open_for_entry} слотах)" if self.executor.q4_idle_enabled else "выкл"
        dep_mode = self.journal.get_deposit_pct_mode()
        limit_lbl = f"-{self.executor.daily_loss_limit_pct:.0f}%" if self.executor.daily_loss_limit_pct > 0 else "выкл"
        sl_n = self.executor.dca_sl_pct * 100.0
        tp_n = self.executor.dca_tp_pct * 100.0
        sl_s = self.executor.storm_sl_pct * 100.0
        tp_s = self.executor.storm_tp_pct * 100.0
        be_tr = self.executor.be_trigger_pct * 100.0
        be_lk = self.executor.be_lock_pct * 100.0
        tr_tr = self.executor.trail_trigger_pct * 100.0
        tr_ds = self.executor.trail_distance_pct * 100.0
        str_tr, str_ds = self.executor.storm_trail_trigger_pct * 100.0, self.executor.storm_trail_distance_pct * 100.0
        trail_txt = (f" | Trail(15m): <code>+{tr_tr:g}% / -{tr_ds:g}%</code>" if (tr_tr > 0 and tr_ds > 0) else "") + (
            f" | Trail⚡: <code>+{str_tr:g}% / -{str_ds:g}%</code>" if (str_tr > 0 and str_ds > 0) and (str_tr, str_ds) != (tr_tr, tr_ds) else "") + (
            " | ⚡без: " + ", ".join(sorted(x.replace("USDT", "") for x in self.executor.storm_blocked_symbols))
            if self.executor.storm_blocked_symbols else "")

        lines = [
            f"🤖 <b>ЗАПУСК: Vika Hybrid — H2.3 (All-Thick-18)</b>",
        ]
        if not self.executor.margin_mode_verified:
            safe_err = str(self.executor.margin_mode_error).replace("<", "&lt;").replace(">", "&gt;")
            lines.append(f"🚨 <b>ОШИБКА ИЗОЛИРОВАННОЙ МАРЖИ — ВХОДЫ ЗАБЛОКИРОВАНЫ! ({safe_err})</b>")
        if paused:
            lines.append("⏸ <b>ВНИМАНИЕ: БОТ НА ПАУЗЕ — НОВЫЕ ВХОДЫ ЗАБЛОКИРОВАНЫ! (нажмите ▶️ Старт)</b>")
        elif daily_halted:
            lines.append(f"🚨 <b>ДНЕВНОЙ СТОП -{self.executor.daily_loss_limit_pct:.0f}% UTC АКТИВЕН — ВХОДЫ ДО 00:00 UTC ОТКЛЮЧЕНЫ</b>")
        else:
            lines.append("Состояние: <b>▶️ В РАБОТЕ (поиск сделок активен)</b>")
        lines.extend([
            f"Биржа: <code>{self._exchange_name()} {self.executor.mode.upper()} | {self.executor.leverage}x {self.executor.margin_mode} ({ok_cnt}/{n_uniq})</code>",
            f"Пул: <b>{self.n_long} LONG + {self.n_short} SHORT</b> | Добор <code>Q4 (Swing Trap)</code>: <b>{q4_txt}</b> | Retail L/S: <code>z &gt; +{ls_max_z:.1f}</code> (LONG), <code>z &lt; -{ls_max_z:.1f}</code> (SHORT)",
            f"Фильтры H2.3: <code>ADX15 ≥ {min_adx15:g}</code> | <code>LONG RVOL ≥ {min_rvol_l:g}</code> (при BTC15▲/▼: 14 / 0.95)",
            self._btc_filters_line(),
            f"Слот: <code>{norm_slot_pct:g}%</code> обычный / <code>{storm_slot_pct:g}%</code> шторм (⚡Шторм слот: <b>{storm_slot_mode}%</b>, ×{eff_storm_mult:g}) | Депозит: <b>{dep_mode}%</b>",
            f"Риск: кап <code>${self.executor.max_margin_usd:,.0f}</code> (шторм <code>${self.executor.storm_max_margin_usd:,.0f}</code>) | Резерв <code>≤{self.executor.max_total_margin_pct*100:.0f}%</code> | Дн.стоп: <code>{limit_lbl}</code>",
            f"SL/TP: <code>-{sl_n:g}% / +{tp_n:g}%</code> (шторм <code>-{sl_s:g}% / +{tp_s:g}%</code>) | BE: <code>+{be_tr:g}% → +{be_lk:.2f}%</code>{trail_txt}",
            *( [v7l] if (v7l := V7.info_line(getattr(self.executor, "v7", V7.V7Config()), self.journal)) else [] ),
            *( [owl] if (owl := OWN.info_line(getattr(self.executor, "own", OWN.OwnConfig(False, 0.1, 72, ())), self.journal)) else [] ),
            f"Режим входа: <b>100% одним ордером</b> | AC {self.executor.ac_pause_hours}ч, SL-CD {self.executor.coin_sl_cooldown_hours}ч &amp; Probation: <code>только Hard SL</code>",
            f"Баланс: <b>${ds['current_equity']:,.2f}</b> | Резерв: <code>{snap['reserve_pct']:.1f}%</code>",
            f"BTC: {btc.mode_label if btc else '⏳ сканируется'}",
            *( [r3b] if (r3b := self._r3_line()) else [] ),
            f"Макро (Europe/Warsaw): {macro_st.short_label if macro_st else '⚪ выкл'}",
        ])
        if self.executor.stale_warnings:
            lines.append("\n⚠️ <b>Внешние позиции/ордера (не закрыты):</b>")
            for w in self.executor.stale_warnings[:4]:
                lines.append(f"  • <code>{w}</code>")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Polling Loop & Command Router
    # ------------------------------------------------------------------
    def start_polling(self) -> None:
        if not self.enabled:
            return
        try:
            r = self._poll_session.get(f"{self.api_base}/getUpdates", params={"timeout": 1, "offset": -1}, timeout=10).json()
            if r.get("ok") and r.get("result"):
                self._offset = int(r["result"][-1]["update_id"]) + 1
        except Exception as exc:
            logger.warning("Telegram initial offset flush note: %s", exc)
        self._thread = threading.Thread(target=self._poll_loop, name="l2-tg-poll", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        # Give already queued notifications a short chance to go out before shutdown.
        deadline = time.monotonic() + 8.0
        while not self._out_q.empty() and time.monotonic() < deadline:
            time.sleep(0.2)
        self._stop_evt.set()

    def _poll_loop(self) -> None:
        if (
            not self.executor.dry_run
            and getattr(self.executor.client, "has_credentials", False)
            and hasattr(self.executor.client, "ensure_thread_private_client")
        ):
            try:
                self.executor.client.ensure_thread_private_client()
            except Exception as exc:
                logger.warning("Telegram thread private client init warning: %s", exc)
        while not self._stop_evt.is_set():
            try:
                r = self._poll_session.get(
                    f"{self.api_base}/getUpdates",
                    params={"timeout": 20, "offset": self._offset},
                    timeout=30,
                )
                data = r.json()
                if not data.get("ok"):
                    time.sleep(3)
                    continue
                for upd in data.get("result", []):
                    self._offset = int(upd["update_id"]) + 1
                    try:
                        self._handle_update(upd)
                    except Exception as exc:
                        logger.warning("Telegram _handle_update error: %s", exc)
            except Exception as exc:
                logger.warning("Telegram poll retry: %s", exc)
                time.sleep(3)

    def _handle_patterns_chat(self, upd: Dict[str, Any]) -> bool:
        """Linking the group of the 4h/1d pattern scanner and everything typed or pressed there."""
        pats = getattr(self, "pattern_scanner", None)
        if pats is None or not pats.cfg.enabled:
            return False
        linked = self.patterns_chat()
        if "callback_query" in upd:
            cq = upd["callback_query"]
            cq_msg = cq.get("message", {}) or {}
            cid, cdata = str((cq_msg.get("chat") or {}).get("id", "")), cq.get("data", "")
            if not linked or cid != linked:
                return False
            if not self.is_owner(cq.get("from", {}) or {}):
                self._answer_callback(cq["id"], "Кнопки только для владельца")
            elif cdata == "pat_toggle":
                pats.set_on(not pats.is_on())
                self._answer_callback(cq["id"], f"Сигналы: {'ВКЛ' if pats.is_on() else 'ВЫКЛ'}")
                self.edit_message_text(cid, int(cq_msg.get("message_id") or 0), self.format_patterns_panel(), reply_markup=self._patterns_kb())
            elif cdata == "pat_div":
                pats.set_only_div(not pats.only_div())
                self._answer_callback(cq["id"], _div_note(pats))
                self.edit_message_text(cid, int(cq_msg.get("message_id") or 0), self.format_patterns_panel(), reply_markup=self._patterns_kb())
            elif cdata == "pat_trades":
                self._answer_callback(cq["id"], "📋 Собираю сделки")
                VikaTelegramUI._send_trades(self, [pats], cid)
            elif cdata == "pat_now":
                started = pats.run_now()
                self._answer_callback(cq["id"], "🔎 Проверяю последнюю 4ч свечу, ответ через ~15 с" if started else "🔎 Проверка уже идёт")
            elif cdata in ("pat_panel", "pat_stats", "pat_check"):
                self._answer_callback(cq["id"])
                if cdata == "pat_panel":
                    self.send_message(self.format_patterns_panel(), reply_markup=self._patterns_kb(), chat_id=cid)
                else:
                    self.send_message(pats.stats() if cdata == "pat_stats" else pats.status(), chat_id=cid)
            return True
        msg = upd.get("message") or {}
        chat = msg.get("chat", {}) or {}
        cid = str(chat.get("id", ""))
        if linked and cid == linked and msg.get("migrate_to_chat_id"):
            self.journal.set_kv(KV_PATTERNS_CHAT, str(msg["migrate_to_chat_id"]))
            self.register_patterns_commands()
            return True
        words = (msg.get("text") or "").split()
        if words and words[0].split("@")[0].lower() == PATTERNS_CMD:
            if not self.is_owner(msg.get("from", {}) or {}):
                return True
            if chat.get("type") not in ("group", "supergroup") or cid in (self.chat_id, self.scanner_chat(), self.rules_chat()):
                self.send_message(f"Создайте новую группу, добавьте туда этого бота и напишите там {PATTERNS_CMD}", chat_id=cid)
                return True
            if cid != linked:
                self.journal.set_kv(KV_PATTERNS_CHAT, cid)
                self.register_patterns_commands()
                self.send_message("✅ Готово: сюда будут приходить сигналы (доджи и молот на 4ч и на дневном графике). "
                                  f"Проверка после закрытия каждой 4ч свечи, если сигналов нет — бот молчит. Настройки: {PATTERNS_CMD}",
                                  reply_markup={"remove_keyboard": True}, chat_id=cid)
            self.send_message(self.format_patterns_panel(), reply_markup=self._patterns_kb(), chat_id=cid)
            return True
        return bool(linked and cid == linked)  # no trading commands in this group

    def _handle_rules_chat(self, upd: Dict[str, Any]) -> bool:
        """Linking the group of the 11 rules and everything typed or pressed there. True: the update is dealt with."""
        rules = getattr(self, "rule_scanner", None)
        if rules is None or not rules.cfg.enabled:
            return False
        linked = self.rules_chat()
        if "callback_query" in upd:
            cq = upd["callback_query"]
            cq_msg = cq.get("message", {}) or {}
            cid, cdata = str((cq_msg.get("chat") or {}).get("id", "")), cq.get("data", "")
            if not linked or cid != linked:
                return False
            if not self.is_owner(cq.get("from", {}) or {}):
                self._answer_callback(cq["id"], "Кнопки только для владельца")
            elif cdata == "rule_toggle":
                rules.set_on(not rules.is_on())
                self._answer_callback(cq["id"], f"Сигналы: {'ВКЛ' if rules.is_on() else 'ВЫКЛ'}")
                self.edit_message_text(cid, int(cq_msg.get("message_id") or 0), self.format_rules_panel(), reply_markup=self._rules_kb())
            elif cdata == "rule_div":
                rules.set_only_div(not rules.only_div())
                self._answer_callback(cq["id"], _div_note(rules))
                self.edit_message_text(cid, int(cq_msg.get("message_id") or 0), self.format_rules_panel(), reply_markup=self._rules_kb())
            elif cdata == "rule_trades":
                self._answer_callback(cq["id"], "📋 Собираю сделки")
                VikaTelegramUI._send_trades(self, [rules], cid)
            elif cdata in ("rule_panel", "rule_stats", "rule_check"):
                self._answer_callback(cq["id"])
                if cdata == "rule_panel":
                    self.send_message(self.format_rules_panel(), reply_markup=self._rules_kb(), chat_id=cid)
                else:
                    self.send_message(rules.stats() if cdata == "rule_stats" else rules.status(), chat_id=cid)
            return True
        msg = upd.get("message") or {}
        chat = msg.get("chat", {}) or {}
        cid = str(chat.get("id", ""))
        if linked and cid == linked and msg.get("migrate_to_chat_id"):
            self.journal.set_kv(KV_RULES_CHAT, str(msg["migrate_to_chat_id"]))
            self.register_rules_commands()
            return True
        words = (msg.get("text") or "").split()
        if words and words[0].split("@")[0].lower() == RULES_CMD:
            if not self.is_owner(msg.get("from", {}) or {}):
                return True
            if chat.get("type") not in ("group", "supergroup") or cid in (self.chat_id, self.scanner_chat()):
                self.send_message(f"Создайте новую группу, добавьте туда этого бота и напишите там {RULES_CMD}", chat_id=cid)
                return True
            if cid != linked:
                self.journal.set_kv(KV_RULES_CHAT, cid)
                self.register_rules_commands()
                self.send_message("✅ Готово: сигналы по правилам будут приходить сюда. Проверка после закрытия каждой 15-минутной свечи, "
                                  f"если сигналов нет, бот молчит. Настройки: {RULES_CMD}", reply_markup={"remove_keyboard": True}, chat_id=cid)
            self.send_message(self.format_rules_panel(), reply_markup=self._rules_kb(), chat_id=cid)
            return True
        return bool(linked and cid == linked)  # no trading commands in this group

    def _handle_scanner_chat(self, upd: Dict[str, Any]) -> bool:
        """Linking the scanner group and everything typed or pressed there. True: the update is dealt with."""
        linked = self.scanner_chat()
        if "callback_query" in upd:
            cq = upd["callback_query"]
            cq_msg = cq.get("message", {}) or {}
            cid = str((cq_msg.get("chat") or {}).get("id", ""))
            cdata = cq.get("data", "")
            if linked and cid == linked:
                if not self.is_owner(cq.get("from", {}) or {}):
                    self._answer_callback(cq["id"], "Кнопки только для владельца")
                elif cdata == "scanner_panel":
                    self._answer_callback(cq["id"])
                    self.send_scanner_panel(cid)
                elif is_scanner_callback(cdata):
                    self._handle_callback(cq, cid, int(cq_msg.get("message_id") or 0), cdata)
                return True
            if linked and is_scanner_callback(cdata):  # an old button left in the trading chat
                self._answer_callback(cq["id"], "Кнопки сканера теперь в группе сканера")
                return True
            return False
        msg = upd.get("message") or {}
        chat = msg.get("chat", {}) or {}
        cid = str(chat.get("id", ""))
        if linked and cid == linked and msg.get("migrate_to_chat_id"):
            self.journal.set_kv(KV_SCANNER_CHAT, str(msg["migrate_to_chat_id"]))
            self.register_scanner_commands()
            return True
        words = (msg.get("text") or "").split()
        cmd = words[0].split("@")[0].lower() if words else ""
        if cmd == SCANNER_CMD:
            if not self.is_owner(msg.get("from", {}) or {}):
                return True
            if chat.get("type") not in ("group", "supergroup") or cid == self.chat_id:
                self.send_message("Создайте новую группу, добавьте туда этого бота и напишите там /skaner", chat_id=cid)
                return True
            first = cid != linked
            self.journal.set_kv(KV_SCANNER_CHAT, cid)
            if first:
                self.register_scanner_commands()
                self.send_message("✅ Сканер переехал в эту группу: сюда приходят сигналы и здесь его настройки. "
                                  "Вызвать настройки: /skaner", reply_markup={"remove_keyboard": True}, chat_id=cid)
                if self.chat_id:
                    self.send_message("🔎 Сканер паттернов переехал в отдельную группу. Здесь остаётся только торговый бот.")
            self.send_scanner_panel(cid)
            return True
        return bool(linked and cid == linked)  # no trading commands in the scanner group

    def _handle_update(self, upd: Dict[str, Any]) -> None:
        if VikaTelegramUI._handle_keys_chat(self, upd):
            return
        if VikaTelegramUI._handle_patterns_chat(self, upd) or VikaTelegramUI._handle_rules_chat(self, upd) or self._handle_scanner_chat(upd):
            return
        if "callback_query" in upd:
            cq = upd["callback_query"]
            cq_msg = cq.get("message", {}) or {}
            chat = cq_msg.get("chat", {}) or {}
            user = cq.get("from", {}) or {}
            if not self.is_authorized(chat, user):
                return
            cid = str(chat.get("id", ""))
            msg_id = int(cq_msg.get("message_id") or 0)
            self._handle_callback(cq, cid, msg_id, cq.get("data", ""))
            return
        self._handle_message(upd)

    def send_paper(self, text: str, chat_id: Optional[str] = None) -> None:
        self.send_message(text, reply_markup=PAPER_KB, chat_id=chat_id)

    def send_paper_report(self, parts: List[str], chat_id: Optional[str] = None) -> None:
        """Open and closed trades in one message; a long list is split, the buttons only under the last."""
        chunks: List[str] = []
        for part in parts:
            if chunks and len(chunks[-1]) + len(part) + 2 <= 4000:
                chunks[-1] += "\n\n" + part
            else:
                chunks.append(part)
        for chunk in chunks[:-1]:
            self.send_message(chunk, chat_id=chat_id)
        if chunks:
            self.send_paper(chunks[-1], chat_id)

    def _handle_paper(self, cq: Dict[str, Any], cid: str, cdata: str) -> None:
        """The buttons of the main bot's paper book. They never touch the real trading."""
        bot = self.main_paper
        self._answer_callback(cq["id"])
        try:
            if cdata == "mp_toggle":
                bot.set_on(not bot.is_on())
            if cdata in ("mp_panel", "mp_toggle"):
                self.send_paper(bot.panel(), cid)
            elif cdata == "mp_stats":
                self.send_paper(bot.totals(), cid)
            elif cdata == "mp_trades":
                self.send_paper_report(bot.report(), cid)
            elif cdata == "mp_close":
                self.send_message(f"Закрыть все бумажные сделки ({len(bot.book.open())}) по текущей цене?", chat_id=cid, reply_markup={"inline_keyboard": [[
                    {"text": "✅ Да, закрыть", "callback_data": "mp_close_yes"}, {"text": "Отмена", "callback_data": "mp_close_no"}]]})
            elif cdata == "mp_close_yes":
                self.send_paper(bot.close_all(), cid)
            elif cdata == "mp_close_no":
                self.send_paper("Ничего не закрыто.", cid)
        except Exception as exc:
            logger.warning("Main paper button failed (no trading impact): %s", exc)
            self.send_message("⚠️ Не получилось, нажмите ещё раз.", chat_id=cid)

    def _handle_callback(self, cq: Dict[str, Any], cid: str, msg_id: int, cdata: str) -> None:
            if cdata.startswith("mp_") and getattr(self, "main_paper", None) is not None:
                VikaTelegramUI._handle_paper(self, cq, cid, cdata)
                return
            if cdata == "panic_confirm":
                self._answer_callback(cq["id"])
                self.send_message(self.executor.panic_close_all(), chat_id=cid)
            elif cdata == "panic_cancel":
                self._answer_callback(cq["id"])
                self.send_message("❌ Panic Close отменён. Vika Hybrid продолжает работу.", chat_id=cid)
            elif cdata == "toggle_deposit_pct":
                cur_dep = self.journal.get_deposit_pct_mode()
                new_dep = self.journal.set_deposit_pct_mode(50 if cur_dep == 100 else 100)
                self._answer_callback(cq["id"], f"💼 Депозит: {new_dep}%")
                kb = self._status_inline_keyboard()
                txt = self.format_status()
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, txt, reply_markup=kb)
                else:
                    self.send_message(txt, reply_markup=kb, chat_id=cid)
            elif cdata == "dd_reset":
                self.executor.reset_dd_halt()
                self._answer_callback(cq["id"], "▶️ Основной бот снова открывает сделки")
                logger.warning("DD halt reset from Telegram")
                self.send_message("▶️ <b>Стоп просадки снят.</b> Основной бот снова открывает сделки, просадка считается заново от текущего баланса.", chat_id=cid)
                kb = self._status_inline_keyboard(); txt = self.format_status()
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, txt, reply_markup=kb)
                else:
                    self.send_message(txt, reply_markup=kb, chat_id=cid)
            elif cdata == "own_all":
                new_on = not OWN.enabled(self.executor.own, self.journal)
                self.journal.set_kv("own_all", "1" if new_on else "0")
                self._answer_callback(cq["id"], f"🧩 Свои монеты: {'ВКЛ' if new_on else 'ВЫКЛ'}")
                logger.info("Own-rules coins switched %s (Telegram)", "ON" if new_on else "OFF")
                kb = self._status_inline_keyboard(); txt = self.format_status()
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, txt, reply_markup=kb)
                else:
                    self.send_message(txt, reply_markup=kb, chat_id=cid)
            elif cdata == "rev1_toggle" and self.rev_scanner_1h is not None:
                new_on = not self.rev_scanner_1h.is_on()
                self.rev_scanner_1h.set_on(new_on)
                self._answer_callback(cq["id"], f"⏱ Развороты 1ч: {'ВКЛ' if new_on else 'ВЫКЛ'}")
                self._scanner_panel_reply(cid, msg_id)
            elif cdata == "rev_div" and self.rev_scanner is not None:
                self.rev_scanner.set_only_div(not self.rev_scanner.only_div())
                self._answer_callback(cq["id"], _div_note(self.rev_scanner))
                self._scanner_panel_reply(cid, msg_id)
            elif cdata in ("rev_trades", "rev_stats") and self.rev_scanner is not None:
                scanners = [x for x in (getattr(self, "rev_scanner_1h", None), self.rev_scanner, *getattr(self, "rev_big", {}).values()) if x is not None and x.cfg.enabled]
                self._answer_callback(cq["id"], "📋 Собираю сделки")
                if cdata == "rev_stats":
                    self.send_message(RS.paper_stats(scanners), chat_id=cid)
                else:
                    VikaTelegramUI._send_trades(self, scanners, cid)
            elif cdata == "rev1_now" and self.rev_scanner_1h is not None:
                started = self.rev_scanner_1h.run_now()
                self._answer_callback(cq["id"], "⏱ Проверяю часовую свечу, ответ через минуту" if started else "⏱ Проверка уже идёт")
            elif cdata == "scan_errors" and self.rev_scanner is not None:
                scanners = [x for x in (getattr(self, "rev_scanner_1h", None), self.rev_scanner, *getattr(self, "rev_big", {}).values()) if x is not None]
                self._answer_callback(cq["id"], "🛠 Собираю отчёт")
                self.send_message(RS.status_report(scanners, list(getattr(self, "send_errors", [])), int(time.time() * 1000)), chat_id=cid)
            elif cdata == "revb_toggle" and self.rev_big:
                new_on = not any(x.is_on() for x in self.rev_big.values())
                for x in self.rev_big.values():
                    x.set_on(new_on)
                self._answer_callback(cq["id"], f"📅 День / неделя / месяц: {'ВКЛ' if new_on else 'ВЫКЛ'}")
                self._scanner_panel_reply(cid, msg_id)
            elif cdata.startswith("revb_") and cdata[5:] in self.rev_big:
                started = self.rev_big[cdata[5:]].run_now()
                self._answer_callback(cq["id"], "🔎 Проверяю, ответ через пару минут" if started else "🔎 Проверка уже идёт")
            elif cdata == "rev_toggle" and self.rev_scanner is not None:
                new_on = not self.rev_scanner.is_on()
                self.rev_scanner.set_on(new_on)
                self._answer_callback(cq["id"], f"🔎 Развороты 4ч: {'ВКЛ' if new_on else 'ВЫКЛ'}")
                self._scanner_panel_reply(cid, msg_id)
            elif cdata in ("rev_now", "rev_test") and self.rev_scanner is not None:
                started = self.rev_scanner.run_now(test=cdata == "rev_test")
                self._answer_callback(cq["id"], "🔎 Проверяю, ответ через пару минут" if started else "🔎 Проверка уже идёт")
            elif cdata == "own_time_exit":
                new_on = not OWN.time_exit_on(self.journal)
                self.journal.set_kv("own_time_exit", "1" if new_on else "0")
                hh = f"{self.executor.own.max_hold_hours:g}"
                self._answer_callback(cq["id"], f"⏱ Выход через {hh}ч: {'ВКЛ' if new_on else 'ВЫКЛ'}")
                logger.info("Own-rules time exit switched %s (Telegram)", "ON" if new_on else "OFF")
                kb = self._status_inline_keyboard(); txt = self.format_status()
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, txt, reply_markup=kb)
                else:
                    self.send_message(txt, reply_markup=kb, chat_id=cid)
                self.send_message(
                    (f"⏱ <b>Свои монеты: выход через {hh}ч ВКЛЮЧЁН</b>\nСделки своих монет старше {hh}ч закроются по рынку в ближайшие 15 минут."
                     if new_on else
                     f"⏱ <b>Свои монеты: выход через {hh}ч ВЫКЛЮЧЕН</b>\nСделки ждут тейк или стоп, сколько бы ни прошло. Стопы на бирже стоят как раньше."),
                    chat_id=cid,
                )
            elif cdata == "own_list" or cdata.startswith("own_t:"):
                if cdata.startswith("own_t:"):
                    k = cdata.split(":", 1)[1]
                    if self.executor.own.by_key(k) is not None:
                        cur = str(self.journal.get_kv(f"own_{k}", "1") or "1") == "1"
                        self.journal.set_kv(f"own_{k}", "0" if cur else "1")
                        logger.info("Own-rules %s switched %s (Telegram)", k, "OFF" if cur else "ON")
                self._answer_callback(cq["id"])
                kb = {"inline_keyboard": OWN.list_rows(self.executor.own, self.journal)}
                txt = ("🧩 <b>Свои монеты</b> — нажми, чтобы включить/выключить монету.\n"
                       "Открытые сделки кнопка не закрывает, только новые входы."
                       + ("" if OWN.enabled(self.executor.own, self.journal) else "\n⛔ Сейчас выключены все (общая кнопка в «Статусе»)."))
                if cdata.startswith("own_t:") and msg_id > 0:
                    self.edit_message_text(cid, msg_id, txt, reply_markup=kb)
                else:
                    self.send_message(txt, reply_markup=kb, chat_id=cid)
            elif cdata.startswith("v7_toggle:") and cdata.split(":", 1)[1] in V7.PARTS:
                part = cdata.split(":", 1)[1]
                new_on = not V7.part_on(self.executor.v7, self.journal, part)
                V7.set_part(self.journal, part, new_on)
                self._answer_callback(cq["id"], f"{V7.PART_LABELS[part]}: {'ВКЛ' if new_on else 'ВЫКЛ'}")
                logger.info("Variant 7 switch %s -> %s (Telegram)", part, "ON" if new_on else "OFF")
                kb = self._status_inline_keyboard()
                txt = self.format_status()
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, txt, reply_markup=kb)
                else:
                    self.send_message(txt, reply_markup=kb, chat_id=cid)
            elif cdata == "toggle_storm_slot_pct":
                cur_st = self.journal.get_storm_slot_pct_mode()
                new_st = self.journal.set_storm_slot_pct_mode(100 if cur_st == 50 else 50)
                self._answer_callback(cq["id"], f"⚡ Шторм слот: {new_st}%")
                kb = self._status_inline_keyboard()
                txt = self.format_status()
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, txt, reply_markup=kb)
                else:
                    self.send_message(txt, reply_markup=kb, chat_id=cid)
            elif cdata == "reset_locks_prompt":
                self._answer_callback(cq["id"])
                self.send_message(
                    "⚠️ <b>ПОДТВЕРЖДЕНИЕ: СБРОС БЛОКИРОВОК ВХОДОВ</b>\n\n"
                    f"Будут сброшены: дневной стоп ({self._daily_limit_label()} UTC), паузы AC {self.executor.ac_pause_hours}ч, карантин Coin Probation, "
                    "все кулдауны и счётчик AntiSalvo.\n"
                    "<i>Нужно снять только дневной стоп? Используйте кнопку «📅 Снять только дневной стоп» — паузы после стопов останутся.</i>\n"
                    "<b>Открытые позиции и их SL/TP на бирже затронуты НЕ будут.</b>\n\n"
                    "Подтвердить сброс?",
                    reply_markup=self._reset_locks_confirm_keyboard(),
                    chat_id=cid,
                )
            elif cdata in ("ac_un:SHORT", "ac_un:LONG"):
                sd = cdata.split(":")[1]
                was = self.journal.clear_ac_pause(sd)
                side_ru = "шортов" if sd == "SHORT" else "лонгов"
                self._answer_callback(cq["id"], f"⏯ Пауза {side_ru} снята" if was else "Паузы не было")
                self.send_message(
                    (f"⏯ <b>Пауза {side_ru} снята.</b> Запрет на монету после стопа и карантин не тронуты."
                     if was else f"ℹ️ Паузы {side_ru} сейчас нет."),
                    chat_id=cid,
                )
                self.send_message(self.format_status(), reply_markup=self._status_inline_keyboard(), chat_id=cid)
            elif cdata == "show_settings":
                self._answer_callback(cq["id"])
                self.send_message(self.format_settings(), chat_id=cid)
            elif cdata.startswith("nf:") or cdata == "nf_no" or cdata.startswith("nf_un:"):
                self._handle_news_callback(cdata, cq, cid, msg_id)
            elif cdata == "reset_daily_prompt":
                self._answer_callback(cq["id"])
                self.send_message(
                    "⚠️ <b>СНЯТЬ ТОЛЬКО ДНЕВНОЙ СТОП</b>\n\n"
                    f"Дневной стоп ({self._daily_limit_label()} UTC) будет снят, отсчёт дня начнётся заново от текущего баланса.\n"
                    f"Паузы AC {self.executor.ac_pause_hours}ч, карантин Coin Probation и кулдауны <b>останутся</b>.\n"
                    "<b>Открытые позиции и их SL/TP не затрагиваются.</b>\n\n"
                    "Подтвердить?",
                    reply_markup={"inline_keyboard": [[
                        {"text": "✅ Да, снять дневной стоп", "callback_data": "reset_daily_confirm"},
                        {"text": "❌ Отмена", "callback_data": "reset_locks_cancel"},
                    ]]},
                    chat_id=cid,
                )
            elif cdata == "reset_daily_confirm":
                was = self.executor.reset_daily_stop_only()
                self._answer_callback(cq["id"], "📅 Дневной стоп снят" if was else "Дневной стоп не был активен")
                txt = (
                    "📅 <b>Дневной стоп снят.</b> Отсчёт дня начат заново от текущего баланса. Паузы после стопов не тронуты."
                    if was else "ℹ️ Дневной стоп сейчас не активен — ничего не изменено."
                )
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, txt, reply_markup={"inline_keyboard": []})
                else:
                    self.send_message(txt, chat_id=cid)
                self.send_message(self.format_status(), reply_markup=self._status_inline_keyboard(), chat_id=cid)
            elif cdata == "reset_locks_confirm":
                res = self.executor.reset_all_entry_locks()
                self._answer_callback(cq["id"], "🔓 Блокировки сброшены")
                report = self._format_reset_locks_report(res)
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, report, reply_markup={"inline_keyboard": []})
                else:
                    self.send_message(report, chat_id=cid)
                self.send_message(self.format_status(), reply_markup=self._status_inline_keyboard(), chat_id=cid)
            elif cdata == "reset_stats_prompt":
                self._answer_callback(cq["id"])
                self.send_message(
                    "⚠️ <b>СБРОС СТАТИСТИКИ</b>\n\n"
                    "Счётчики (итого, WR, стопы, BE) начнутся с нуля.\n"
                    "История сделок в журнале <b>сохраняется</b>. Паузы AC, кулдауны, карантин монет, "
                    "открытые позиции и их SL/TP <b>не затрагиваются</b>.\n\n"
                    "Подтвердить?",
                    reply_markup={"inline_keyboard": [[
                        {"text": "✅ Да, обнулить статистику", "callback_data": "reset_stats_confirm"},
                        {"text": "❌ Отмена", "callback_data": "reset_stats_cancel"},
                    ]]},
                    chat_id=cid,
                )
            elif cdata == "reset_stats_confirm":
                self.journal.reset_stats_baseline()
                self._answer_callback(cq["id"], "🧹 Статистика обнулена")
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, "🧹 Статистика обнулена. Блокировки и позиции не тронуты.", reply_markup={"inline_keyboard": []})
                else:
                    self.send_message("🧹 Статистика обнулена. Блокировки и позиции не тронуты.", chat_id=cid)
                self.send_message(self.format_status(), reply_markup=self._status_inline_keyboard(), chat_id=cid)
            elif cdata == "reset_stats_cancel":
                self._answer_callback(cq["id"], "Отменено")
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, "❌ Сброс статистики отменён.", reply_markup={"inline_keyboard": []})
                else:
                    self.send_message("❌ Сброс статистики отменён.", chat_id=cid)
            elif cdata == "reset_locks_cancel":
                self._answer_callback(cq["id"], "Отменено")
                cancel_txt = "❌ Сброс блокировок отменён."
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, cancel_txt, reply_markup={"inline_keyboard": []})
                else:
                    self.send_message(cancel_txt, chat_id=cid)
            elif cdata == "reset_ac_pauses":
                self.journal.clear_ac_pauses()
                self._answer_callback(cq["id"], f"🔓 Паузы AC {self.executor.ac_pause_hours}ч (LONG и SHORT) сброшены")
                kb = self._macro_inline_keyboard()
                txt = self.format_macro_and_pauses()
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, txt, reply_markup=kb)
                else:
                    self.send_message(txt, reply_markup=kb, chat_id=cid)
            elif cdata == "reset_ac_pauses_status":
                self.journal.clear_ac_pauses()
                self._answer_callback(cq["id"], f"🔓 Паузы AC {self.executor.ac_pause_hours}ч (LONG и SHORT) сброшены")
                kb = self._status_inline_keyboard()
                txt = self.format_status()
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, txt, reply_markup=kb)
                else:
                    self.send_message(txt, reply_markup=kb, chat_id=cid)
            else:
                self._answer_callback(cq["id"])
                self.send_message(
                    "🔄 Интерфейс обновлён до <b>Vika Hybrid</b>.\n\n" + self.format_status(),
                    reply_markup=self._status_inline_keyboard(),
                    chat_id=cid,
                )
            return

    def _handle_message(self, upd: Dict[str, Any]) -> None:
        msg = upd.get("message")
        if not msg:
            return
        chat = msg.get("chat", {}) or {}
        user = msg.get("from", {}) or {}
        if not self.is_authorized(chat, user):
            return
        cid = str(chat.get("id", ""))
        text = (msg.get("text") or "").strip()
        if not text:
            return
        cmd = text.split()[0].split("@")[0].lower()
        low = text.lower()


        if text == BTN_STATUS or cmd in ("/start", "/status", "/menu") or "статус" in low:
            self.send_message(self.format_status(), reply_markup=self._status_inline_keyboard(), chat_id=cid)
        elif text == BTN_POSITIONS or cmd == "/positions" or "позиции" in low:
            self.send_message(
                self.format_open_positions(),
                reply_markup=self._positions_inline_keyboard() or self.main_keyboard,
                chat_id=cid,
            )
        elif text == BTN_MACRO or cmd == "/macro" or "макро" in low or "паузы" in low:
            self.send_message(self.format_macro_and_pauses(), reply_markup=self._macro_inline_keyboard(), chat_id=cid)
        elif cmd == "/bumaga" and getattr(self, "main_paper", None) is not None:
            self.send_paper_report(self.main_paper.report(), cid)
        elif text == self.btn_portfolio or cmd == "/portfolio" or "портфель" in low:
            self.send_message(self.format_portfolio(), chat_id=cid)
        elif text == BTN_HISTORY or cmd == "/history" or "история" in low:
            arg = text.split()[-1]
            if cmd == "/history" and arg.isdecimal():
                for part in self.format_history_days(int(arg)):
                    self.send_message(part, chat_id=cid)
            else:
                self.send_message(self.format_history() + "\n\nЗа период: /history 7, /history 14, /history 30", chat_id=cid)
        elif text == BTN_SCAN_REPORT or cmd == "/scan" or "отчёт по скану" in low or "отчет по скану" in low:
            self.send_message(self.format_scan_report(), chat_id=cid)
        elif text == BTN_SKIPPED or cmd == "/skipped":
            self.send_message(self.format_skipped(text), chat_id=cid)
        elif text == BTN_BOT_ERRORS or cmd == "/errors" or "ошибки бота" in low:
            self.send_message(self.format_bot_errors(), chat_id=cid)
        elif text == BTN_TOGGLE_PAUSE or cmd in ("/pause", "/resume") or ("пауза" in low and "старт" in low):
            new_state = not self.journal.is_paused()
            self.journal.set_paused(new_state)
            if new_state:
                self.send_message(
                    "⏸ <b>Vika Hybrid ПОСТАВЛЕН НА ПАУЗУ</b>\nНовые входы отключены. Защитные SL/TP и BE на открытых позициях работают.",
                    chat_id=cid,
                )
            else:
                self.send_message("▶️ <b>Vika Hybrid ВОЗОБНОВИЛ РАБОТУ</b>\nПоиск входов активен.", chat_id=cid)
        elif text == BTN_PANIC or cmd == "/panic" or "panic" in low or "закрыть всё" in low:
            confirm_kb = {
                "inline_keyboard": [[
                    {"text": "✅ Да, закрыть всё и отменить ордера", "callback_data": "panic_confirm"},
                    {"text": "❌ Отмена", "callback_data": "panic_cancel"},
                ]]
            }
            self.send_message(
                "🛑 <b>ПОДТВЕРЖДЕНИЕ PANIC CLOSE | Vika Hybrid</b>\n"
                "Закрыть ВСЕ позиции по рынку, отменить все открытые ордера и поставить бота на паузу?",
                reply_markup=confirm_kb,
                chat_id=cid,
            )
