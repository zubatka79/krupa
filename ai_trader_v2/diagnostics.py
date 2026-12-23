"""
In-memory 24-hour Diagnostics for Vika Hybrid:
  - 15m scan history, top-5 closest candidates & 24h rejection statistics (🔍 Отчёт по скану)
  - 24h error/warning ring buffer via logging.Handler with category breakdown & auto-retry detection (🩺 Ошибки бота)
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple, Union

from ai_trader_v2.macro_calendar import fmt_warsaw_ts_ms
from ai_trader_v2.vika_engine import KEY_SHORT_NAMES
from ai_trader_v2_long.long_engine import LONG_KEY_SHORT_NAMES

DAY_MS = 86_400_000
_SYM_RE = re.compile(r"\b([0-9]*[A-Z]{2,10}USDT)\b")


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=False)


def _short_sym(sym: str) -> str:
    return sym[:-4] if sym.endswith("USDT") else sym


def _key_short(key_name: str) -> str:
    return KEY_SHORT_NAMES.get(key_name, LONG_KEY_SHORT_NAMES.get(key_name, key_name))


def format_uptime_ru(elapsed_sec: float) -> str:
    total_sec = max(0, int(elapsed_sec))
    days, rem = divmod(total_sec, 86400)
    hours, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    parts: List[str] = []
    if days > 0:
        parts.append(f"{days}д")
    if hours > 0 or days > 0:
        parts.append(f"{hours}ч")
    if mins > 0 or hours > 0 or days > 0:
        parts.append(f"{mins}м")
    if not parts:
        parts.append(f"{secs}с")
    return " ".join(parts)


# ----------------------------------------------------------------------
# Rejection reason classifier & Russian humanizer (with actual vs threshold)
# ----------------------------------------------------------------------
EXECUTOR_SKIP_LABELS: Dict[str, Tuple[str, str]] = {
    "MACRO_BLACKOUT": ("Макропауза", "макропауза (окно FOMC/CPI/NFP)"),
    "EQ_LEVEL": ("Полка EQH/EQL", "в пределах 1% стоит двойное дно или двойная вершина"),
    "BTC_SPIKE": ("Всплеск BTC", "резкий объём по BTC против сделки (данные Binance)"),
    "BOT_PAUSED": ("Пауза бота", "бот на паузе"),
    "DAILY_STOP": ("Дневной стоп", "активен дневной стоп UTC (новые входы до 00:00 UTC)"),
    "R3_BTC_RSI": ("R3: против BTC", "R3: биткоин идёт против сделки (RSI56 BTC 15m)"),
    "BTC_CHASE": ("Вход вдогонку", "BTC за час уже ушёл больше 0.7% в сторону сделки"),
    "BTC_OVERSOLD_LONG": ("BTC перепродан", "BTC на 15м перепродан (стохастик ≤ 26) — лонг не открываем"),
    "Q4_B15_CONTRA": ("Q4 против BTC 15m", "добор Q4 открывается только по направлению BTC 15m"),
    "DD_HALT": ("Стоп просадки −35%", "основной бот остановлен после просадки счёта; свои монеты торгуют"),
    "MAIN_HOURS_8_12": ("Часы 08-12 UTC", "основной бот не открывает новые входы с 08:00 до 12:00 UTC"),
    "V7_NIGHT_21_24": ("Ночь 21-24 UTC", "вариант 7: новые входы с 21:00 до 24:00 UTC не открываются"),
    "NEWS_FREEZE": ("Новостная заморозка", "монета заморожена по новости (подтверждено владельцем)"),
    "MARGIN_MODE_ERR": ("Ошибка маржи", "не подтверждена изолированная маржа"),
    "SETUP_FAILED": ("Ошибка плеча", "Bybit не подтвердил плечо по монете"),
    "AC_PAUSE": ("Паузы AC / Probation / Кулдаун", "пауза AC 6ч после Hard SL"),
    "PROBATION": ("Паузы AC / Probation / Кулдаун", "карантин Coin Probation"),
    "COOLDOWN": ("Паузы AC / Probation / Кулдаун", "кулдаун после закрытия"),
    "ANTISALVO": ("Лимит слотов / риска", "лимит AntiSalvo (≤2 за 15m бар)"),
    "Q4_SLOTS": ("Лимит слотов / риска", "Q4: открыто больше 2 слотов"),
    "SYMBOL_ACTIVE": ("Лимит слотов / риска", "позиция по монете уже открыта"),
    "MAX_SLOTS": ("Лимит слотов / риска", "достигнут лимит слотов (7/7)"),
    "MAX_SAME_DIR": ("Лимит слотов / риска", "лимит слотов в одну сторону (5/5)"),
    "MAX_SAME_KEY": ("Лимит слотов / риска", "лимит по одному ключу (2/2)"),
    "LOW_BALANCE": ("Лимит слотов / риска", "баланс ниже $50"),
    "MARGIN_LT_10": ("Лимит слотов / риска", "маржа слота меньше $10"),
    "RESERVE_LIMIT": ("Лимит слотов / риска", "лимит резерва маржи Bybit (85%)"),
    "DUP_BAR": ("Прочее", "сигнал на этой свече уже обработан"),
    "Q4_DISABLED": ("Откл. ключ / Q4", "добор Q4 отключён для этого направления"),
    "STORM_COIN_BLOCK": ("Шторм: монета откл.", "монета не торгуется во время шторма"),
}


def _split_reasons(raw: str) -> List[str]:
    """Split a reason string on commas that are not inside parentheses."""
    out: List[str] = []
    depth = 0
    cur = ""
    for ch in str(raw or ""):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            if cur.strip():
                out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def classify_and_humanize_reason(
    raw_token: str,
    *,
    ev: Any = None,
    side: str = "",
    cfg_filters: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Return (category_ru, detailed_reason_ru) for a single filter or executor block token."""
    tok = str(raw_token or "").strip()
    if not tok:
        return "Прочее", "отклонён фильтром"

    if tok in EXECUTOR_SKIP_LABELS:
        return EXECUTOR_SKIP_LABELS[tok]

    orig_tok = tok
    low = tok.lower()
    if low.startswith("direction mode"):
        return "Режим направления", "запрещено настройкой направления (Direction Mode)"
    if low.startswith("key disabled"):
        return "Откл. ключ / Q4", "ключ отключён в конфиге"
    if low.startswith("q4 short disabled"):
        return "Откл. ключ / Q4", "добор Q4 для шортов отключён"
    # engine writes e.g. "Low ADX15 (..)", "Retail L/S crowded (..)", "BTC 4H+1D Regime (..)", "4H STRONG ... Divergence"
    if low.startswith("retail l/s"):
        tok = "RETAIL_LS"
    elif low.startswith("btc 4h+1d regime") or "regime" in low:
        return "Режим BTC", "режим BTC не разрешает это направление"
    elif "strong" in low and "divergence" in low:
        tok = "DIV_4H"
    else:
        tok = tok.upper().replace(" ", "_") if not tok.isupper() else tok

    fcfg = cfg_filters or {}
    min_adx = float(fcfg.get("min_adx15", 18.0) or 18.0)
    min_rvol_l = float(fcfg.get("min_rvol_long", 1.1) or 1.1)
    ls_max_z = float(fcfg.get("retail_ls_max_abs_z", 1.0) or 1.0)

    if tok.startswith("LOW_ADX15"):
        adx_val = getattr(ev, "adx15", None)
        if adx_val is not None:
            return "ADX15 < 18", f"ADX15 {float(adx_val):.1f} &lt; {min_adx:g}"
        return "ADX15 < 18", f"низкий ADX15 ({_esc(tok)})"

    if tok.startswith("LOW_RVOL"):
        rvol_val = getattr(ev, "rvol", None)
        if rvol_val is not None:
            return "RVOL < 1.1", f"RVOL {float(rvol_val):.2f} &lt; {min_rvol_l:g}"
        return "RVOL < 1.1", f"низкий объём RVOL ({_esc(tok)})"

    if tok.startswith("RETAIL_LS"):
        z_val = getattr(ev, "retail_ls_z", None)
        if z_val is not None:
            if side == "LONG":
                return "Retail L/S", f"Retail L/S z={float(z_val):+.2f} &gt; +{ls_max_z:.1f}"
            return "Retail L/S", f"Retail L/S z={float(z_val):+.2f} &lt; -{ls_max_z:.1f}"
        return "Retail L/S", f"перекос толпы Retail L/S ({_esc(tok)})"

    if "BTC_4H" in tok or "BTC_1D" in tok or "BTC_1H" in tok or "BTC_REGIME" in tok:
        if "BTC_1D" in tok:
            return "Режим BTC", "режим BTC: дневка 1D против входа"
        if "BTC_4H" in tok:
            return "Режим BTC", "режим BTC: 4H тренд против входа"
        return "Режим BTC", "режим BTC не разрешает направление"

    if tok == "FUNDING_UNAVAILABLE":
        return "N7 Фандинг", "фандинг недоступен от API Bybit — вход пропущен"

    if tok.startswith("N7_FUNDING") or "FUNDING" in tok:
        fbps = getattr(ev, "funding_bps_8h", None)
        max_bps = float(fcfg.get("n7_max_pay_funding_bps", 1.5) or 1.5)
        if fbps is not None:
            return "N7 Фандинг", f"фандинг N7 {float(fbps):+.2f} bps (лимит {max_bps:g})"
        return "N7 Фандинг", "дорогой фандинг (N7)"

    if tok.startswith("N2") or "ATR15" in tok or "BBW15" in tok or "ADX15=" in tok:
        atr_v = getattr(ev, "atr15_pct", None)
        adx_v = getattr(ev, "adx15", None)
        if atr_v is not None and adx_v is not None:
            return "N2 Антиклимакс / ATR", f"антиклимакс N2 (ATR {float(atr_v):.2f}%, ADX {float(adx_v):.1f})"
        return "N2 Антиклимакс / ATR", f"антиклимакс N2 ({_esc(tok)})"

    if "STRETCH" in tok or "T4" in tok or "SLOPE" in tok:
        d4 = getattr(ev, "dist4h_ema50_pct", None)
        sl4 = getattr(ev, "slope4h_pct", None)
        if "STRETCH" in tok and d4 is not None:
            lim4 = float(fcfg.get("max_coin_dist4h_ema50_pct_short" if side == "SHORT" else "max_coin_dist4h_ema50_pct", 8.0))
            return "4H тренд / перегрев", f"перегрев 4H {float(d4):+.1f}% (лимит {lim4:g}%)"
        if sl4 is not None:
            return "4H тренд / перегрев", f"слабый наклон 4H EMA50 ({float(sl4):+.2f}%)"
        return "4H тренд / перегрев", "фильтр 4H тренда (T4/Stretch)"

    if "DIV_4H" in tok or "4H_STRONG" in tok:
        return "4H дивергенция", "сильная 4H дивергенция против входа"

    if tok.startswith("UTC_"):
        hr = getattr(ev, "utc_hour", None)
        if hr is not None:
            return "Часы UTC", f"пильные часы UTC ({int(hr):02d}:00, пропуск 08–11 UTC)"
        return "Часы UTC", "пильные часы UTC (08–11)"

    if tok.startswith("KEY_DISABLED") or tok.startswith("Q4_"):
        return "Откл. ключ / Q4", "ключ отключён в конфиге"

    return "Прочее", _esc(orig_tok)


@dataclass
class ScanCandidate:
    symbol: str
    side: str
    key: str
    rank: int  # 0=executor rejected, 1=1 TA block, 2=multi TA block, 3=no raw pattern
    rvol: float
    adx15: float
    retail_ls_z: Optional[float]
    reason_ru: str
    categories: List[str] = field(default_factory=list)


@dataclass
class ScanRecord:
    ts_ms: int
    bar_ts_ms: int
    total_evaluated: int
    raw_signals_count: int
    passed_count: int
    opened_count: int
    rejection_counts: Dict[str, int]
    candidates: List[ScanCandidate]


@dataclass
class ErrorEvent:
    ts_ms: int
    level: str
    logger_name: str
    category: str  # api_bybit, orders_sl, network, macro, other
    symbol: Optional[str]
    recovered: bool
    summary_ru: str
    raw_message: str


ERROR_CATEGORY_LABELS: Dict[str, str] = {
    "api_bybit": "API Bybit / retCode=10006",
    "orders_sl": "Выставление ордеров / стопов",
    "network": "Сеть / таймауты",
    "macro": "Макрокалендарь",
    "news": "Новости (на торговлю не влияет)",
    "other": "Прочее",
}


def classify_error_record(logger_name: str, level: str, message: str) -> Tuple[str, Optional[str], bool, str]:
    """Classify a log WARNING/ERROR into (category, symbol, recovered, summary_ru)."""
    msg = str(message or "").strip()
    low = msg.lower()
    sym_m = _SYM_RE.search(msg)
    symbol = sym_m.group(1) if sym_m else None

    # 1. Category detection
    if any(k in low for k in ("news source", "news watch", "news rating")):
        cat = "news"  # never trading-critical ("http 403" must not be read as "tp ")
    elif any(k in low for k in ("macro", "calendar", "fomc", "cpi", "nfp", "календар")):
        cat = "macro"
    elif any(
        k in low
        for k in (
            "10006",
            "10018",
            "http 429",
            "too many visits",
            "rate limit",
            "retcode=",
            "kline",
            "account-ratio",
            "get_closed_pnl",
            "get_positions",
            "get_open_orders",
            "tickers",
        )
    ):
        cat = "api_bybit"
    elif any(
        k in low
        for k in (
            "place_order",
            "set_trading_stop",
            "cancel_order",
            "stop loss",
            "stoploss",
            "sl ",
            "tp ",
            "leverage",
            "margin",
            "isolated",
            "dca",
            "open_signal",
            "sync_missing",
            "ордер",
            "стоп",
            "плеч",
            "марж",
        )
    ):
        cat = "orders_sl"
    elif any(
        k in low
        for k in (
            "timeout",
            "timed out",
            "connection",
            "remotedisconnected",
            "readtimeout",
            "connecttimeout",
            "socket",
            "ssl",
            "dns",
            "reset by peer",
            "chunkedencoding",
            "poll retry",
            "network",
        )
    ):
        cat = "network"
    else:
        cat = "other"

    # 2. Auto-recovery detection
    is_error_lvl = level.upper() in ("ERROR", "CRITICAL")
    recovered_hints = (
        "retrying in",
        "retry",
        "fallback",
        "keeping existing calendar",
        "auto-refresh skipped",
        "skipping cancel/reconcile",
        "not writable",
        "poll retry",
        "attempt 1/",
        "attempt 2/",
        "attempt 3/4",
    )
    unrecovered_hints = (
        "failed fetching",
        "failed opening",
        "all symbol evaluations failed",
        "заблокирован",
        "mismatch",
        "critical",
        "exhausted",
        "не удалось",
        "trading blocked",
        "margin_mode_verified=false",
    )
    recovered = (not is_error_lvl) and any(h in low for h in recovered_hints) and not any(h in low for h in unrecovered_hints)

    # 3. Human-readable Russian explanation
    if "10006" in low or "too many visits" in low or "http 429" in low or "10018" in low:
        if recovered:
            summary = "Лимит запросов Bybit (retCode=10006) — бот справился автоповтором"
        else:
            summary = "Лимит запросов Bybit (retCode=10006) — все попытки исчерпаны, требуется внимание"
    elif cat == "network":
        summary = "Сетевой таймаут / обрыв связи — выполнен повтор" if recovered else "Сетевая ошибка / таймаут — требуется внимание"
    elif cat == "news":
        summary = "Новости временно недоступны — торговля работает как обычно"
        recovered = True  # news never blocks trading: informational only
    elif cat == "macro":
        summary = "Предупреждение макрокалендаря — используется текущий файл" if recovered else "Ошибка макрокалендаря — требуется внимание"
    elif cat == "orders_sl":
        if "sync_missing" in low:
            summary = "Задержка closedPnl от Bybit — поставлено в досверку"
            recovered = True
        elif recovered:
            summary = "Временный сбой при работе с ордером/позицией — выполнен повтор"
        else:
            summary = "Ошибка выставления ордера / SL / плеча — требуется внимание"
    elif cat == "api_bybit":
        summary = "Временный сбой API Bybit — выполнен повтор" if recovered else "Ошибка API Bybit — требуется внимание"
    else:
        summary = "Предупреждение системы — обработано штатно" if recovered else "Системная ошибка — требуется внимание"

    return cat, symbol, recovered, summary


def is_ignored_informational_warning(message: str) -> bool:
    """Return True for neutral informational notices (e.g. user's manual external positions/orders)."""
    low = str(message or "").lower()
    return any(
        pat in low
        for pat in (
            "pre-existing untracked exchange items",
            "untracked exchange items",
            "внешние позиции",
            "внешние ордера",
            "preexisting untracked",
        )
    )


def short_raw_detail(raw_message: str, max_len: int = 120) -> str:
    """Sanitize and shorten raw log/API text for compact Telegram display."""
    txt = " ".join(str(raw_message or "").split())
    txt = re.sub(r"origin_string\[[^\]]*\]", "origin_string[...]", txt)
    if len(txt) > max_len:
        txt = txt[: max_len - 1].rstrip() + "…"
    return _esc(txt)


class DiagnosticsLogHandler(logging.Handler):
    """Lightweight logging.Handler capturing WARNING+ messages into BotDiagnostics."""

    def __init__(self, diagnostics: "BotDiagnostics") -> None:
        super().__init__(level=logging.WARNING)
        self._diag = diagnostics

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            self._diag.record_log_event(
                level=record.levelname,
                logger_name=record.name,
                message=msg,
                ts_ms=int(record.created * 1000),
            )
        except Exception:
            pass


class BotDiagnostics:
    """Thread-safe 24h store for scan diagnostics and bot errors/warnings with optional JSON persistence."""

    def __init__(
        self,
        started_at_ms: Optional[int] = None,
        state_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.started_at_ms: int = int(started_at_ms if started_at_ms is not None else time.time() * 1000)
        self.state_path: Optional[Path] = Path(state_path) if state_path is not None else None
        self._lock = threading.RLock()
        self._scans: Deque[ScanRecord] = deque(maxlen=200)  # ~50h at 15m intervals
        self._errors: Deque[ErrorEvent] = deque(maxlen=500)
        self._log_handler: Optional[DiagnosticsLogHandler] = None
        if self.state_path is not None:
            self._load_state()

    def attach_to_logger(self, target_logger: Optional[logging.Logger] = None) -> DiagnosticsLogHandler:
        log = target_logger if target_logger is not None else logging.getLogger()
        if self._log_handler is None:
            self._log_handler = DiagnosticsLogHandler(self)
        if self._log_handler not in log.handlers:
            log.addHandler(self._log_handler)
        return self._log_handler

    def uptime_sec(self, now_ms: Optional[int] = None) -> float:
        cur = int(now_ms if now_ms is not None else time.time() * 1000)
        return max(0.0, (cur - self.started_at_ms) / 1000.0)

    def _prune_locked(self, now_ms: int) -> None:
        cutoff = now_ms - DAY_MS
        while self._scans and self._scans[0].ts_ms < cutoff:
            self._scans.popleft()
        while self._errors and self._errors[0].ts_ms < cutoff:
            self._errors.popleft()

    def _load_state(self) -> None:
        if self.state_path is None or not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            now_ms = int(time.time() * 1000)
            cutoff = now_ms - DAY_MS
            with self._lock:
                for s in raw.get("scans", []):
                    ts_ms = int(s.get("ts_ms") or 0)
                    if ts_ms < cutoff:
                        continue
                    cands = [
                        ScanCandidate(
                            symbol=str(c.get("symbol", "")),
                            side=str(c.get("side", "")),
                            key=str(c.get("key", "")),
                            rank=int(c.get("rank", 3)),
                            rvol=float(c.get("rvol", 0.0)),
                            adx15=float(c.get("adx15", 0.0)),
                            retail_ls_z=float(c["retail_ls_z"]) if c.get("retail_ls_z") is not None else None,
                            reason_ru=str(c.get("reason_ru", "")),
                            categories=list(c.get("categories") or []),
                        )
                        for c in (s.get("candidates") or [])
                    ]
                    self._scans.append(
                        ScanRecord(
                            ts_ms=ts_ms,
                            bar_ts_ms=int(s.get("bar_ts_ms") or ts_ms),
                            total_evaluated=int(s.get("total_evaluated") or 0),
                            raw_signals_count=int(s.get("raw_signals_count") or 0),
                            passed_count=int(s.get("passed_count") or 0),
                            opened_count=int(s.get("opened_count") or 0),
                            rejection_counts={str(k): int(v) for k, v in (s.get("rejection_counts") or {}).items()},
                            candidates=cands,
                        )
                    )
                for e in raw.get("errors", []):
                    ts_ms = int(e.get("ts_ms") or 0)
                    raw_msg = str(e.get("raw_message") or "")
                    if ts_ms < cutoff or is_ignored_informational_warning(raw_msg):
                        continue
                    self._errors.append(
                        ErrorEvent(
                            ts_ms=ts_ms,
                            level=str(e.get("level", "WARNING")),
                            logger_name=str(e.get("logger_name", "")),
                            category=str(e.get("category", "other")),
                            symbol=str(e["symbol"]) if e.get("symbol") else None,
                            recovered=bool(e.get("recovered", False)),
                            summary_ru=str(e.get("summary_ru", "")),
                            raw_message=raw_msg,
                        )
                    )
                self._prune_locked(now_ms)
        except Exception:
            pass

    def _save_state_locked(self) -> None:
        if self.state_path is None:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "saved_at_ms": int(time.time() * 1000),
                "scans": [asdict(s) for s in self._scans],
                "errors": [asdict(e) for e in self._errors],
            }
            tmp_path = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, self.state_path)
        except Exception:
            pass

    def record_log_event(
        self,
        *,
        level: str,
        logger_name: str,
        message: str,
        ts_ms: Optional[int] = None,
    ) -> Optional[ErrorEvent]:
        if is_ignored_informational_warning(message):
            return None
        cur = int(ts_ms if ts_ms is not None else time.time() * 1000)
        cat, sym, recovered, summary_ru = classify_error_record(logger_name, level, message)
        ev = ErrorEvent(
            ts_ms=cur,
            level=level.upper(),
            logger_name=logger_name,
            category=cat,
            symbol=sym,
            recovered=recovered,
            summary_ru=summary_ru,
            raw_message=str(message)[:400],
        )
        with self._lock:
            self._errors.append(ev)
            self._prune_locked(cur)
            self._save_state_locked()
        return ev

    def record_scan(
        self,
        *,
        bar_ts_ms: int,
        long_evals: Dict[str, Any],
        short_evals: Dict[str, Any],
        q4_evals: Optional[Iterable[Any]] = None,
        executor_skips: Optional[Dict[Tuple[str, str], str]] = None,
        opened_pairs: Optional[Iterable[Tuple[str, str]]] = None,
        cfg_filters: Optional[Dict[str, Any]] = None,
        btc_allow_long: bool = True,
        btc_allow_short: bool = True,
        now_ms: Optional[int] = None,
        in_storm: bool = False,
        storm_hidden: Optional[Iterable[str]] = None,
    ) -> ScanRecord:
        cur = int(now_ms if now_ms is not None else time.time() * 1000)
        fcfg = cfg_filters or {}
        # Report only what can trade now: no storm-blocked coins, no disabled keys, no side the BTC regime forbids.
        hidden = {str(x).upper() for x in (storm_hidden or [])} if in_storm else set()
        dis_keys = {str(x) for x in (fcfg.get("disabled_keys") or [])}
        min_adx = float(fcfg.get("min_adx15", 18.0) or 18.0)
        min_rvol_l = float(fcfg.get("min_rvol_long", 1.1) or 1.1)
        ls_max_z = float(fcfg.get("retail_ls_max_abs_z", 1.0) or 1.0)
        exec_skips = executor_skips or {}
        opened_set = {(str(s), str(d)) for s, d in (opened_pairs or [])}

        rej_counter: Counter[str] = Counter()
        candidates: List[ScanCandidate] = []
        raw_signals_count = 0
        passed_count = 0

        items: List[Tuple[str, Any]] = []
        for ev in long_evals.values():
            items.append(("LONG", ev))
        for ev in short_evals.values():
            items.append(("SHORT", ev))
        for ev in (q4_evals or []):
            sig_hint = str(getattr(ev, "raw_signal", "") or "")
            if sig_hint in ("LONG", "SHORT"):
                items.append((sig_hint, ev))

        seen_pairs = set()
        for side, ev in items:
            sym = str(getattr(ev, "symbol", ""))
            key = str(getattr(ev, "key", ""))
            pair_id = (sym, side, key)
            if pair_id in seen_pairs:
                continue
            seen_pairs.add(pair_id)
            if sym.upper() in hidden or key in dis_keys:
                continue
            if (side == "LONG" and not btc_allow_long) or (side == "SHORT" and not btc_allow_short):
                continue

            raw_sig = getattr(ev, "raw_signal", None)
            final_sig = getattr(ev, "final_signal", None)
            rvol = float(getattr(ev, "rvol", 0.0) or 0.0)
            adx15 = float(getattr(ev, "adx15", 0.0) or 0.0)
            ls_avail = bool(getattr(ev, "retail_ls_available", False))
            ls_z = float(getattr(ev, "retail_ls_z", 0.0)) if ls_avail else None

            if raw_sig in ("LONG", "SHORT"):
                raw_signals_count += 1
                if final_sig in ("LONG", "SHORT"):
                    passed_count += 1
                    if (sym, side) in opened_set:
                        candidates.append(
                            ScanCandidate(
                                symbol=sym,
                                side=side,
                                key=key,
                                rank=0,
                                rvol=rvol,
                                adx15=adx15,
                                retail_ls_z=ls_z,
                                reason_ru="✅ сделка открыта",
                                categories=[],
                            )
                        )
                    elif (sym, side) in exec_skips:
                        sk_code = exec_skips[(sym, side)]
                        cat, detail = classify_and_humanize_reason(sk_code, ev=ev, side=side, cfg_filters=fcfg)
                        rej_counter[cat] += 1
                        candidates.append(
                            ScanCandidate(
                                symbol=sym,
                                side=side,
                                key=key,
                                rank=0,
                                rvol=rvol,
                                adx15=adx15,
                                retail_ls_z=ls_z,
                                reason_ru=detail,
                                categories=[cat],
                            )
                        )
                else:
                    raw_reason = str(getattr(ev, "block_reason", "") or "")
                    tokens = _split_reasons(raw_reason)
                    if not tokens:
                        tokens = ["FILTER_BLOCK"]
                    cats: List[str] = []
                    details: List[str] = []
                    for tok in tokens:
                        cat, det = classify_and_humanize_reason(tok, ev=ev, side=side, cfg_filters=fcfg)
                        rej_counter[cat] += 1
                        if cat not in cats:
                            cats.append(cat)
                        if det not in details:
                            details.append(det)
                    candidates.append(
                        ScanCandidate(
                            symbol=sym,
                            side=side,
                            key=key,
                            rank=1 if len(details) == 1 else 2,
                            rvol=rvol,
                            adx15=adx15,
                            retail_ls_z=ls_z,
                            reason_ru="; ".join(details[:2]),
                            categories=cats,
                        )
                    )
            else:
                # No raw pattern yet — keep as fallback "closest monitored" candidate
                dir_active = (side == "LONG" and btc_allow_long) or (side == "SHORT" and btc_allow_short)
                notes: List[str] = []
                if not dir_active:
                    notes.append("режим BTC против")
                elif adx15 > 0 and adx15 < min_adx:
                    notes.append(f"ADX15 {adx15:.1f} &lt; {min_adx:g}")
                elif side == "LONG" and rvol < min_rvol_l:
                    notes.append(f"RVOL {rvol:.2f} &lt; {min_rvol_l:g}")
                elif ls_z is not None and ((side == "LONG" and ls_z > ls_max_z) or (side == "SHORT" and ls_z < -ls_max_z)):
                    notes.append(f"Retail L/S z={ls_z:+.2f}")
                notes.append("нет сигнала (сетап не сложился)")
                candidates.append(
                    ScanCandidate(
                        symbol=sym,
                        side=side,
                        key=key,
                        rank=3 if dir_active else 4,
                        rvol=rvol,
                        adx15=adx15,
                        retail_ls_z=ls_z,
                        reason_ru="; ".join(notes[:2]),
                        categories=[],
                    )
                )

        # Sort closest-to-trade first: lowest rank, then highest RVOL, then highest ADX15
        candidates.sort(key=lambda c: (c.rank, -c.rvol, -c.adx15))

        rec = ScanRecord(
            ts_ms=cur,
            bar_ts_ms=int(bar_ts_ms),
            total_evaluated=len(long_evals) + len(short_evals),
            raw_signals_count=raw_signals_count,
            passed_count=passed_count,
            opened_count=len(opened_set),
            rejection_counts=dict(rej_counter),
            candidates=candidates[:20],
        )
        with self._lock:
            self._scans.append(rec)
            self._prune_locked(cur)
            self._save_state_locked()
        return rec

    def get_latest_scan(self) -> Optional[ScanRecord]:
        with self._lock:
            return self._scans[-1] if self._scans else None

    def get_24h_scan_summary(self, now_ms: Optional[int] = None) -> Dict[str, Any]:
        cur = int(now_ms if now_ms is not None else time.time() * 1000)
        with self._lock:
            self._prune_locked(cur)
            scans = list(self._scans)
        total_rej: Counter[str] = Counter()
        total_raw = 0
        total_passed = 0
        total_opened = 0
        for s in scans:
            total_raw += s.raw_signals_count
            total_passed += s.passed_count
            total_opened += s.opened_count
            total_rej.update(s.rejection_counts)
        return {
            "scans_count": len(scans),
            "raw_signals": total_raw,
            "passed_signals": total_passed,
            "opened_trades": total_opened,
            "rejections_by_category": dict(total_rej.most_common()),
        }

    def get_24h_error_summary(self, now_ms: Optional[int] = None) -> Dict[str, Any]:
        cur = int(now_ms if now_ms is not None else time.time() * 1000)
        with self._lock:
            self._prune_locked(cur)
            events = list(self._errors)
        by_cat: Counter[str] = Counter(e.category for e in events)
        unrecovered = [e for e in events if not e.recovered]
        recovered = [e for e in events if e.recovered]
        return {
            "total": len(events),
            "recovered_count": len(recovered),
            "unrecovered_count": len(unrecovered),
            "by_category": dict(by_cat),
            "recent_5": list(reversed(events[-5:])),
            "recent_unrecovered": list(reversed(unrecovered[-5:])),
            "uptime_sec": self.uptime_sec(cur),
        }
