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

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from ai_trader_v2.executor import VikaExecutor
from ai_trader_v2.journal import VikaJournal
from ai_trader_v2.l2_market_data import BtcL2Regime
from ai_trader_v2.macro_calendar import MacroCalendarStatus, fmt_warsaw_ts_ms
from ai_trader_v2.vika_engine import CoinEvaluation, KEY_SHORT_NAMES
from ai_trader_v2_long.long_engine import LONG_KEY_SHORT_NAMES, LongCoinEvaluation

logger = logging.getLogger("vika.telegram")

BTN_STATUS = "📊 Статус Vika Hybrid"
BTN_POSITIONS = "📈 Позиции и DCA"
BTN_MACRO = "🌐 Макро и Паузы"
BTN_PORTFOLIO_PREFIX = "🪙 Портфель"
BTN_HISTORY = "📜 История сделок"
BTN_TOGGLE_PAUSE = "⏸ Пауза / ▶️ Старт"
BTN_PANIC = "🛑 Panic Close"


def _fmt_until(ts_ms: int, now_ms: int) -> str:
    if ts_ms <= now_ms:
        return "🟢 нет"
    rem_min = max(1, int((ts_ms - now_ms) // 60_000))
    hrs, mins = divmod(rem_min, 60)
    dt_s = fmt_warsaw_ts_ms(ts_ms, "%d.%m %H:%M %Z")
    return f"🧊 до {dt_s} ({hrs}ч {mins:02d}м)"


def _dca_status_badge(pos: Dict[str, Any]) -> str:
    st = str(pos.get("dca_status") or "NONE")
    px = float(pos.get("dca_price") or 0.0)
    qty = float(pos.get("dca_qty") or 0.0)
    if st == "PENDING":
        return f"⏳ 2-я нога Limit @ <code>{px}</code> (qty <code>{qty}</code>)"
    if st == "FILLED":
        return "✅ 2-я нога DCA залита (полный слот)"
    if st == "PARTIAL_FILLED":
        return "✅ 2-я нога DCA частично залита"
    if st == "CANCELLED_BE":
        return "🧹 2-я нога снята при BE +0.30%"
    if st.startswith("CANCELLED"):
        return f"⚪ 2-я нога отменена ({st})"
    return "⚪ без DCA"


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
    ) -> None:
        self.cfg = cfg
        self.executor = executor
        self.journal = journal
        self.get_latest_evals = get_latest_evals
        self.get_latest_long_evals = get_latest_long_evals or (lambda: {})
        self.get_btc_regime = get_btc_regime or (lambda: executor.last_btc_regime)
        self.get_macro_status = get_macro_status or (
            lambda: executor.macro_guard.evaluate() if executor.macro_guard else None
        )

        self.n_long = len(cfg.get("long_coins", []))
        self.n_short = len(cfg.get("short_coins", cfg.get("coins", [])))
        self.btn_portfolio = f"{BTN_PORTFOLIO_PREFIX} ({self.n_long}L+{self.n_short}S)"

        self.main_keyboard: Dict[str, Any] = {
            "keyboard": [
                [{"text": BTN_STATUS}, {"text": BTN_POSITIONS}],
                [{"text": BTN_MACRO}, {"text": self.btn_portfolio}],
                [{"text": BTN_HISTORY}, {"text": BTN_TOGGLE_PAUSE}],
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
            {"command": "positions", "description": "Открытые позиции, статус 2-й ноги DCA и BE +0.30%"},
            {"command": "macro", "description": "Макроокно FOMC/CPI/NFP, паузы AC 6ч и Probation"},
            {"command": "portfolio", "description": f"Пул All-Thick-18 ({self.n_long}L+{self.n_short}S) и Retail L/S"},
            {"command": "history", "description": "Последние 10 сделок (TP / BE+0.30% / Hard SL)"},
            {"command": "pause", "description": "Пауза / Возобновление торговли"},
            {"command": "panic", "description": "Panic Close — закрыть всё и отменить DCA/TP"},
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
        payload: Dict[str, Any] = {
            "chat_id": target_chat,
            "text": text[:4090],
            "parse_mode": parse_mode,
            "disable_web_page_preview": True,
            "reply_markup": reply_markup if reply_markup is not None else self.main_keyboard,
        }
        try:
            with self._send_lock:
                r = self._send_session.post(f"{self.api_base}/sendMessage", json=payload, timeout=15)
            data = r.json()
            if not data.get("ok"):
                logger.warning("Telegram sendMessage failed (chat=%s): %s", target_chat, data)
                if parse_mode == "HTML" and r.status_code == 400:
                    # Fallback to plain text if any dynamic string had unexpected HTML characters
                    plain_payload = dict(payload)
                    plain_payload.pop("parse_mode", None)
                    with self._send_lock:
                        r2 = self._send_session.post(f"{self.api_base}/sendMessage", json=plain_payload, timeout=15)
                    if r2.json().get("ok"):
                        return True
                return False
            return True
        except Exception as exc:
            logger.warning("Telegram sendMessage exception (chat=%s): %s", target_chat, exc)
            return False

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
        dca_mode = self.journal.get_dca_auto_mode()
        slot_mode = self.journal.get_slot_entry_mode()
        storm_slot_mode = self.journal.get_storm_slot_pct_mode()
        norm_lbl, _ = self._split_labels()
        dep_txt = f"💼 Депозит: {dep_mode}%"
        storm_txt = f"⚡ Шторм слот: {storm_slot_mode}%"
        slot_txt = "🎯 Вход в слот: 100%" if slot_mode == "100" else f"🎯 Вход в слот: {norm_lbl}"
        rows: List[List[Dict[str, str]]] = [
            [{"text": dep_txt, "callback_data": "toggle_deposit_pct"}],
            [{"text": storm_txt, "callback_data": "toggle_storm_slot_pct"}],
            [{"text": slot_txt, "callback_data": "toggle_slot_entry"}],
        ]
        if slot_mode != "100":
            dca_txt = "🪜 2-е колено: АВТО" if dca_mode == "AUTO" else "🪜 2-е колено: РУЧНОЕ (ВЫКЛ)"
            rows.append([{"text": dca_txt, "callback_data": "toggle_dca_auto"}])
        rows.append([{"text": "🔓 Сброс блокировок", "callback_data": "reset_locks_prompt"}])
        return {"inline_keyboard": rows}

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
        active = self.journal.get_active_positions()
        rows: List[List[Dict[str, str]]] = []
        for p in active:
            if p.get("status") != "OPEN":
                continue
            if p.get("dca_status") == "FILLED" or p.get("be_active"):
                continue
            raw_filters = p.get("filters_json")
            if raw_filters:
                try:
                    fmeta = json.loads(raw_filters) if isinstance(raw_filters, str) else dict(raw_filters)
                    if isinstance(fmeta, dict) and str(fmeta.get("slot_entry_mode", "")).upper() == "100":
                        continue
                except Exception:
                    pass
            sym_short = str(p["symbol"]).replace("USDT", "")
            side_icon = "🟢" if p["side"] == "LONG" else "🔴"
            rows.append([
                {
                    "text": f"➕ Добор 2-го колена: {side_icon} {sym_short} ({p['side']})",
                    "callback_data": f"manual_dca:{p['id']}",
                }
            ])
        return {"inline_keyboard": rows} if rows else None

    # ------------------------------------------------------------------
    # L2_news View Formatters
    # ------------------------------------------------------------------
    def format_status(self) -> str:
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
        btc_line = btc.mode_label if btc else "⏳ BTC 4H+1D сканируется..."
        macro_line = macro_st.short_label if macro_st else "⚪ календарь не подключён"

        ac_l = _fmt_until(self.journal.get_ac_pause_until_ms("LONG"), now_ms)
        ac_s = _fmt_until(self.journal.get_ac_pause_until_ms("SHORT"), now_ms)
        probs = self.journal.get_all_active_probations(now_ms)
        prob_txt = ", ".join(s.replace("USDT", "") for s, _ in probs) if probs else "нет"

        dep_mode = self.journal.get_deposit_pct_mode()
        dca_mode = self.journal.get_dca_auto_mode()
        slot_mode = self.journal.get_slot_entry_mode()
        storm_slot_mode = self.journal.get_storm_slot_pct_mode()
        eff_storm_mult = self.executor.get_effective_storm_size_mult()
        norm_lbl, storm_lbl = self._split_labels()
        limit_lbl = f"-{self.executor.daily_loss_limit_pct:.0f}%" if self.executor.daily_loss_limit_pct > 0 else "выкл"
        storm_mult_note = f" ×{eff_storm_mult:g}" if snap["in_storm"] else ""
        cap_tag = f"${snap['effective_cap_usd']:,.0f}" + (f" ⚡ШТОРМ{storm_mult_note}" if snap["in_storm"] else "")
        res_icon = "🔴" if snap["reserve_pct"] >= 78.0 else ("🟡" if snap["reserve_pct"] >= 60.0 else "🟢")

        norm_slot_pct = self.executor.margin_pct * 100.0
        storm_slot_pct = norm_slot_pct * eff_storm_mult
        fcfg = self.cfg.get("filters", {}) or {}
        min_adx15 = float(fcfg.get("min_adx15", 0.0) or 0.0)
        min_rvol_l = float(fcfg.get("min_rvol_long", 0.0) or 0.0)
        sl_n = self.executor.dca_sl_pct * 100.0
        tp_n = self.executor.dca_tp_pct * 100.0
        sl_s = self.executor.storm_sl_pct * 100.0
        tp_s = self.executor.storm_tp_pct * 100.0
        be_tr = self.executor.be_trigger_pct * 100.0
        be_lk = self.executor.be_lock_pct * 100.0

        q4_dir_note = ""
        if self.executor.q4_idle_enabled:
            if self.executor.q4_short_enabled and not self.executor.q4_long_enabled:
                q4_dir_note = "только SHORT, "
            elif self.executor.q4_long_enabled and not self.executor.q4_short_enabled:
                q4_dir_note = "только LONG, "
        q4_state = (
            f"🟢 вкл ({q4_dir_note}добор при ≤{self.executor.q4_max_open_for_entry} слотах)"
            if self.executor.q4_idle_enabled
            else "⚪ выкл"
        )
        lines = [
            f"📊 <b>СТАТУС Vika Hybrid (Вариант 5) | Bybit {self.executor.mode.upper()}</b>",
            f"Состояние: <b>{run_state}</b> | Плечо: <code>{self.executor.leverage}x {self.executor.margin_mode}</code>",
        ]
        if not self.executor.margin_mode_verified:
            safe_err = str(self.executor.margin_mode_error).replace("<", "&lt;").replace(">", "&gt;")
            lines.append(f"🚨 <b>ОШИБКА ИЗОЛИРОВАННОЙ МАРЖИ — ВХОДЫ ЗАБЛОКИРОВАНЫ:</b> <code>{safe_err}</code>")
        lines.extend([
            f"Режим BTC: {btc_line}",
            f"Макрокалендарь (Europe/Warsaw, [-60m..+45m)): {macro_line}",
            "",
            f"💰 Баланс: <b>${ds['current_equity']:,.2f}</b> (uPnL: <code>{snap['unr_open']:+,.2f}$</code>)",
            f"📅 День (UTC): <b>{ds['daily_pnl_usd']:+,.2f}$ ({ds['daily_pnl_pct']:+.2f}%)</b> | Лимит: <code>{limit_lbl}</code>",
            f"🏆 Итого: <b>{stats['pnl_usd']:+,.2f}$</b> | Сделок: <code>{stats['trades']}</code> (WR <code>{stats['wr']:.1f}%</code> | HardSL <code>{stats['sl']}</code> | BE <code>{stats['be']}</code>)",
            "",
        ])
        if slot_mode == "100":
            lines.extend([
                f"🎯 Вход: <b>100% одним ордером (без DCA)</b> | Депозит: <b>{dep_mode}%</b>",
                f"📐 Слот ({self.executor.max_same_dir}×{norm_slot_pct:g}%): <code>{norm_slot_pct:g}%</code> обычный / <code>{storm_slot_pct:g}%</code> шторм (⚡Шторм слот: <b>{storm_slot_mode}%</b>)",
                f"🧩 Позиции: 🟢L <b>{snap['open_long']}/{self.executor.max_same_dir}</b> | 🔴S <b>{snap['open_short']}/{self.executor.max_same_dir}</b> | Всего <b>{snap['open_total']}/{self.executor.max_open}</b>",
                f"🛡 SL/TP: <code>-{sl_n:g}% / +{tp_n:g}%</code> (шторм <code>-{sl_s:g}% / +{tp_s:g}%</code>) | BE: <code>+{be_tr:g}% → +{be_lk:.2f}%</code>",
            ])
        else:
            dca_mode_lbl = "АВТО" if dca_mode == "AUTO" else "РУЧНОЕ (ВЫКЛ)"
            dca_split = storm_lbl if snap["in_storm"] else norm_lbl
            lines.extend([
                f"🎯 Вход: <b>{norm_lbl} / {storm_lbl} (SPLIT DCA)</b> | Депозит: <b>{dep_mode}%</b>",
                f"📐 Слот ({self.executor.max_same_dir}×{norm_slot_pct:g}%): <code>{norm_slot_pct:g}%</code> обычный / <code>{storm_slot_pct:g}%</code> шторм (⚡Шторм слот: <b>{storm_slot_mode}%</b>)",
                f"🧩 Позиции: 🟢L <b>{snap['open_long']}/{self.executor.max_same_dir}</b> | 🔴S <b>{snap['open_short']}/{self.executor.max_same_dir}</b> | Всего <b>{snap['open_total']}/{self.executor.max_open}</b>",
                f"🛡 SL/TP: <code>-{sl_n:g}% / +{tp_n:g}%</code> (шторм <code>-{sl_s:g}% / +{tp_s:g}%</code>) | BE: <code>+{be_tr:g}% → +{be_lk:.2f}%</code>",
                f"🪜 DCA ({dca_split}, <b>{dca_mode_lbl}</b>): <code>{snap['dca_pending']}</code> в стакане | <code>{snap['dca_filled']}</code> залито",
            ])
        lines.extend([
            f"🔎 Фильтры V5: <code>ADX15 ≥ {min_adx15:g}</code> | <code>LONG RVOL ≥ {min_rvol_l:g}</code>",
            f"🎯 Добор Q4 (Swing Trap): {q4_state}",
            f"💼 Кап слота: <code>{cap_tag}</code> | {res_icon} Резерв Bybit: <b>{snap['reserve_pct']:.1f}% / {snap['limit_pct']:.0f}%</b> (<code>${snap['reserved_usd']:,.1f}</code>)",
            "",
            f"🧊 Паузы (только Hard SL):",
            f"  • AC {self.executor.ac_pause_hours}ч LONG: {ac_l}",
            f"  • AC {self.executor.ac_pause_hours}ч SHORT: {ac_s}",
            f"  • Probation ({self.executor.probation_pause_days}д): <code>{prob_txt}</code>",
        ])
        if self.executor.stale_warnings:
            lines.append("\n⚠️ <b>Внешние позиции/ордера на бирже:</b>")
            for w in self.executor.stale_warnings[:4]:
                lines.append(f"  • <code>{w}</code>")
        return "\n".join(lines)

    def format_open_positions(self) -> str:
        active = self.journal.get_active_positions()
        snap = self.executor.get_margin_reserve_snapshot()
        header = (
            f"📈 <b>ПОЗИЦИИ И DCA | Vika Hybrid</b>\n"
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

            res_m = float(p.get("reserved_margin_usd") or p["margin_usd"])
            lines.append(
                f"\n<b>{sym}</b> {badge} <code>{p['leverage']}x</code>{storm_tag}{q4_tag} | <code>{k_short}</code>\n"
                f"  Средняя: <code>{p['entry_price']}</code> | PnL: {upnl_txt}\n"
                f"  TP: <code>{p['tp_price']}</code> | SL: <code>{p['sl_price']}</code> | {be_txt}\n"
                f"  {_dca_status_badge(p)}\n"
                f"  Маржа живая/резерв: <code>${float(p['margin_usd']):,.1f} / ${res_m:,.1f}</code>"
            )
        return "\n".join(lines)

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
            lines.extend(l_rows)

        if self.n_short > 0:
            s_rows: List[str] = []
            allowed_s = 0
            for c in self.cfg.get("short_coins", self.cfg.get("coins", [])):
                sym = c["symbol"]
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
            lines.extend(s_rows)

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
            if reason in ("SL", "HARD_SL"):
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
            dca_s = "+DCA" if r.get("dca_status") == "FILLED" else ""
            kn = str(r.get("key_name") or "")
            k_lbl = KEY_SHORT_NAMES.get(kn, LONG_KEY_SHORT_NAMES.get(kn, kn.split("_")[0] if kn else ""))
            k_tag = f" {k_lbl}" if kn == "Q4_QUIET_SWING_TRAP" else ""
            lines.append(
                f"{icon} <code>{dt}</code> <b>{r['symbol'][:-4]}</b>({side_s}{dca_s}){k_tag} [{reason}] "
                f"<b>{pnl:+,.2f}$ ({pct:+.1f}%)</b>"
            )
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
        norm_lbl, storm_lbl = self._split_labels()
        dep_mode = self.journal.get_deposit_pct_mode()
        dca_mode = self.journal.get_dca_auto_mode()
        slot_mode = self.journal.get_slot_entry_mode()
        limit_lbl = f"-{self.executor.daily_loss_limit_pct:.0f}%" if self.executor.daily_loss_limit_pct > 0 else "выкл"
        sl_n = self.executor.dca_sl_pct * 100.0
        tp_n = self.executor.dca_tp_pct * 100.0
        sl_s = self.executor.storm_sl_pct * 100.0
        tp_s = self.executor.storm_tp_pct * 100.0
        be_tr = self.executor.be_trigger_pct * 100.0
        be_lk = self.executor.be_lock_pct * 100.0

        lines = [
            f"🤖 <b>ЗАПУСК: Vika Hybrid — Вариант 5 (All-Thick-18)</b>",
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
            f"Биржа: <code>Bybit {self.executor.mode.upper()} | {self.executor.leverage}x {self.executor.margin_mode} ({ok_cnt}/{n_uniq})</code>",
            f"Пул: <b>{self.n_long} LONG + {self.n_short} SHORT</b> | Добор <code>Q4 (Swing Trap)</code>: <b>{q4_txt}</b> | Retail L/S: <code>z &gt; +{ls_max_z:.1f}</code> (LONG), <code>z &lt; -{ls_max_z:.1f}</code> (SHORT)",
            f"Фильтры V5: <code>ADX15 ≥ {min_adx15:g}</code> | <code>LONG RVOL ≥ {min_rvol_l:g}</code>",
            f"Слот: <code>{norm_slot_pct:g}%</code> обычный / <code>{storm_slot_pct:g}%</code> шторм (⚡Шторм слот: <b>{storm_slot_mode}%</b>, ×{eff_storm_mult:g}) | Депозит: <b>{dep_mode}%</b>",
            f"Риск: кап <code>${self.executor.max_margin_usd:,.0f}</code> (шторм <code>${self.executor.storm_max_margin_usd:,.0f}</code>) | Резерв <code>≤{self.executor.max_total_margin_pct*100:.0f}%</code> | Дн.стоп: <code>{limit_lbl}</code>",
            f"SL/TP: <code>-{sl_n:g}% / +{tp_n:g}%</code> (шторм <code>-{sl_s:g}% / +{tp_s:g}%</code>) | BE: <code>+{be_tr:g}% → +{be_lk:.2f}%</code>",
        ])
        if slot_mode == "100":
            lines.append("Режим входа: <b>100% одним ордером (без DCA)</b> | AC 6ч &amp; Probation: <code>только Hard SL</code>")
        else:
            dca_mode_lbl = "АВТО" if dca_mode == "AUTO" else "РУЧНОЕ (ВЫКЛ)"
            lines.append(
                f"Режим входа: <b>SPLIT {norm_lbl} / {storm_lbl}</b> | 2-е колено: <b>{dca_mode_lbl}</b> "
                f"(шаг <code>-{self.executor.dca_step_pct*100:g}%</code> / шторм <code>-{self.executor.storm_step_pct*100:g}%</code>)"
            )
        lines.extend([
            f"Баланс: <b>${ds['current_equity']:,.2f}</b> | Резерв: <code>{snap['reserve_pct']:.1f}%</code>",
            f"BTC: {btc.mode_label if btc else '⏳ сканируется'}",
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

    def _handle_update(self, upd: Dict[str, Any]) -> None:
        if "callback_query" in upd:
            cq = upd["callback_query"]
            cq_msg = cq.get("message", {}) or {}
            chat = cq_msg.get("chat", {}) or {}
            user = cq.get("from", {}) or {}
            if not self.is_authorized(chat, user):
                return
            cid = str(chat.get("id", ""))
            msg_id = int(cq_msg.get("message_id") or 0)
            cdata = cq.get("data", "")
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
            elif cdata == "toggle_dca_auto":
                cur_dca = self.journal.get_dca_auto_mode()
                new_dca = self.journal.set_dca_auto_mode("MANUAL" if cur_dca == "AUTO" else "AUTO")
                lbl = "АВТО" if new_dca == "AUTO" else "РУЧНОЕ (ВЫКЛ)"
                self._answer_callback(cq["id"], f"🪜 2-е колено: {lbl}")
                kb = self._status_inline_keyboard()
                txt = self.format_status()
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, txt, reply_markup=kb)
                else:
                    self.send_message(txt, reply_markup=kb, chat_id=cid)
            elif cdata == "toggle_slot_entry":
                cur_slot = self.journal.get_slot_entry_mode()
                new_slot = self.journal.set_slot_entry_mode("SPLIT" if cur_slot == "100" else "100")
                norm_lbl, _ = self._split_labels()
                lbl = "100%" if new_slot == "100" else norm_lbl
                self._answer_callback(cq["id"], f"🎯 Вход в слот: {lbl}")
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
                    "Будут сброшены: дневной стоп (-8% UTC), паузы AC 6ч, карантин Coin Probation, "
                    "все кулдауны и счётчик AntiSalvo.\n"
                    "<b>Открытые позиции и их SL/TP на бирже затронуты НЕ будут.</b>\n\n"
                    "Подтвердить сброс?",
                    reply_markup=self._reset_locks_confirm_keyboard(),
                    chat_id=cid,
                )
            elif cdata == "reset_locks_confirm":
                res = self.executor.reset_all_entry_locks()
                self._answer_callback(cq["id"], "🔓 Блокировки сброшены")
                report = self._format_reset_locks_report(res)
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, report, reply_markup={"inline_keyboard": []})
                else:
                    self.send_message(report, chat_id=cid)
                self.send_message(self.format_status(), reply_markup=self._status_inline_keyboard(), chat_id=cid)
            elif cdata == "reset_locks_cancel":
                self._answer_callback(cq["id"], "Отменено")
                cancel_txt = "❌ Сброс блокировок отменён."
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, cancel_txt, reply_markup={"inline_keyboard": []})
                else:
                    self.send_message(cancel_txt, chat_id=cid)
            elif cdata == "reset_ac_pauses":
                self.journal.clear_ac_pauses()
                self._answer_callback(cq["id"], "🔓 Паузы AC 6ч (LONG и SHORT) сброшены")
                kb = self._macro_inline_keyboard()
                txt = self.format_macro_and_pauses()
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, txt, reply_markup=kb)
                else:
                    self.send_message(txt, reply_markup=kb, chat_id=cid)
            elif cdata == "reset_ac_pauses_status":
                self.journal.clear_ac_pauses()
                self._answer_callback(cq["id"], "🔓 Паузы AC 6ч (LONG и SHORT) сброшены")
                kb = self._status_inline_keyboard()
                txt = self.format_status()
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, txt, reply_markup=kb)
                else:
                    self.send_message(txt, reply_markup=kb, chat_id=cid)
            elif cdata.startswith("manual_dca:"):
                try:
                    pos_id = int(cdata.split(":", 1)[1])
                except ValueError:
                    self._answer_callback(cq["id"], "Некорректный ID позиции")
                    return
                ok, info_msg = self.executor.trigger_manual_dca(pos_id)
                self._answer_callback(cq["id"], info_msg[:180])
                kb = self._positions_inline_keyboard()
                txt = self.format_open_positions()
                if msg_id > 0:
                    self.edit_message_text(cid, msg_id, txt, reply_markup=kb if kb is not None else {"inline_keyboard": []})
                else:
                    self.send_message(txt, reply_markup=kb or self.main_keyboard, chat_id=cid)
                if not ok:
                    self.send_message(info_msg, chat_id=cid)
            else:
                self._answer_callback(cq["id"])
                self.send_message(
                    "🔄 Интерфейс обновлён до <b>Vika Hybrid</b>.\n\n" + self.format_status(),
                    reply_markup=self._status_inline_keyboard(),
                    chat_id=cid,
                )
            return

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
        elif text == self.btn_portfolio or cmd == "/portfolio" or "портфель" in low:
            self.send_message(self.format_portfolio(), chat_id=cid)
        elif text == BTN_HISTORY or cmd == "/history" or "история" in low:
            self.send_message(self.format_history(), chat_id=cid)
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
                    {"text": "✅ Да, закрыть всё и отменить DCA/TP", "callback_data": "panic_confirm"},
                    {"text": "❌ Отмена", "callback_data": "panic_cancel"},
                ]]
            }
            self.send_message(
                "🛑 <b>ПОДТВЕРЖДЕНИЕ PANIC CLOSE | Vika Hybrid</b>\n"
                "Закрыть ВСЕ позиции по рынку, отменить все DCA/TP ордера и поставить бота на паузу?",
                reply_markup=confirm_kb,
                chat_id=cid,
            )
