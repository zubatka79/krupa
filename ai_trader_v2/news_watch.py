"""News watch: strong coin-specific news -> Telegram proposal -> owner-approved temporary entry freeze.

Flow (never opens trades, never closes trades):
  1. Fetch fresh headlines: CryptoPanic API (key from Telegram /newskey or env CRYPTOPANIC_API_KEY)
     and Bybit public announcements (no key).
  2. Keep only headlines about our pool coins that were not seen before.
  3. A cheap Claude model rates each headline: direction (bullish/bearish/neutral) and strength.
  4. For STRONG news the owner gets a Telegram message with buttons:
       bullish -> "do not SHORT <coin> 24h / 72h", bearish -> "do not LONG <coin> 24h / 72h", or "No".
  5. Only after the owner presses a freeze button is the (coin, side) frozen until expiry.
Fail-open everywhere: no key / network error / model error -> nothing is frozen, trading continues.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests

logger = logging.getLogger("vika.news")

KV_CP_KEY = "cryptopanic_api_key"
KV_AN_KEY = "anthropic_api_key"
KV_SEEN = "news_seen_ids"
KV_WARM = "news_warm_started"
FREEZE_PREFIX = "news_freeze_"
ALERT_PREFIX = "news_alerted_"

# Bybit symbol -> ticker used by news sources
SYMBOL_CODE_OVERRIDES = {"1000PEPEUSDT": "PEPE", "PUMPFUNUSDT": "PUMP"}

CP_URLS = (
    "https://cryptopanic.com/api/developer/v2/posts/",
    "https://cryptopanic.com/api/v1/posts/",
)
BYBIT_ANN_URL = "https://api.bybit.com/v5/announcements/index"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


@dataclass(frozen=True)
class NewsConfig:
    enabled: bool = True
    model: str = "claude-haiku-5-5"
    fallback_model: str = "claude-haiku-4-5"
    max_llm_calls_per_day: int = 120
    max_headlines_per_call: int = 25
    lookback_hours: float = 6.0
    realert_hours: float = 6.0
    freeze_hours: Tuple[int, ...] = (24, 72)
    use_bybit_announcements: bool = True
    poll_minutes: float = 5.0
    auto_freeze_hours: float = 2.0  # immediate temporary freeze until the owner decides (0 = off)

    @staticmethod
    def from_cfg(cfg: Optional[Dict[str, Any]]) -> "NewsConfig":
        c = dict(cfg or {})
        d = NewsConfig()
        fh = c.get("freeze_hours", list(d.freeze_hours))
        return NewsConfig(
            enabled=bool(c.get("enabled", d.enabled)),
            model=str(c.get("model") or os.getenv("ANTHROPIC_NEWS_MODEL", "") or d.model),
            fallback_model=str(c.get("fallback_model", d.fallback_model)),
            max_llm_calls_per_day=int(c.get("max_llm_calls_per_day", d.max_llm_calls_per_day)),
            max_headlines_per_call=int(c.get("max_headlines_per_call", d.max_headlines_per_call)),
            lookback_hours=float(c.get("lookback_hours", d.lookback_hours)),
            realert_hours=float(c.get("realert_hours", d.realert_hours)),
            freeze_hours=tuple(int(x) for x in fh),
            use_bybit_announcements=bool(c.get("use_bybit_announcements", d.use_bybit_announcements)),
            poll_minutes=float(c.get("poll_minutes", d.poll_minutes)),
            auto_freeze_hours=float(c.get("auto_freeze_hours", d.auto_freeze_hours)),
        )


def symbol_code(sym: str) -> str:
    s = str(sym).upper()
    return SYMBOL_CODE_OVERRIDES.get(s, s[:-4] if s.endswith("USDT") else s)


# ---------------------------------------------------------------- freezes (journal kv)
def _fkey(sym: str, side: str) -> str:
    return f"{FREEZE_PREFIX}{str(sym).upper()}_{str(side).upper()}"


def set_freeze(journal: Any, sym: str, side: str, until_ms: int) -> None:
    journal.set_kv(_fkey(sym, side), str(int(until_ms)))


def clear_freeze(journal: Any, sym: str, side: str) -> None:
    journal.set_kv(_fkey(sym, side), "0")


def is_frozen(journal: Any, sym: str, side: str, now_ms: Optional[int] = None) -> bool:
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    try:
        return int(journal.get_kv(_fkey(sym, side), "0") or "0") > now
    except Exception:
        return False  # fail-open


def active_freezes(journal: Any, symbols_by_side: Dict[str, Sequence[str]], now_ms: Optional[int] = None) -> List[Tuple[str, str, int]]:
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    out: List[Tuple[str, str, int]] = []
    for side, syms in symbols_by_side.items():
        for sym in syms:
            try:
                until = int(journal.get_kv(_fkey(sym, side), "0") or "0")
            except Exception:
                continue
            if until > now:
                out.append((str(sym), str(side), until))
    out.sort(key=lambda x: x[2])
    return out


# ---------------------------------------------------------------- sources
def _parse_iso_ms(s: Any) -> int:
    try:
        return int(datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp() * 1000)
    except Exception:
        return 0


def fetch_cryptopanic(api_key: str, codes: Sequence[str], session: Any = None, timeout: float = 12.0) -> List[Dict[str, Any]]:
    """Return [{id, title, ts_ms, codes:[..], source, url}] from CryptoPanic (tries v2 developer API, then v1)."""
    sess = session or requests
    params = {"auth_token": api_key, "currencies": ",".join(codes), "public": "true", "kind": "news"}
    last_err: Optional[str] = None
    for url in CP_URLS:
        try:
            r = sess.get(url, params=params, timeout=timeout)
            if getattr(r, "status_code", 200) != 200:
                last_err = f"HTTP {r.status_code} on {url}"
                continue
            data = r.json()
            rows = data.get("results") or []
            out = []
            for p in rows:
                cur = p.get("currencies") or p.get("instruments") or []
                cds = [str(c.get("code", "")).upper() for c in cur if isinstance(c, dict) and c.get("code")]
                src = p.get("source") or {}
                out.append({
                    "id": f"cp:{p.get('id') or p.get('slug') or p.get('title')}",
                    "title": str(p.get("title") or "").strip(),
                    "ts_ms": _parse_iso_ms(p.get("published_at") or p.get("created_at")),
                    "codes": cds,
                    "source": str(src.get("title") or src.get("domain") or "CryptoPanic"),
                    "url": str(p.get("url") or p.get("original_url") or ""),
                })
            return out
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
    raise RuntimeError(f"CryptoPanic unavailable: {last_err}")


def fetch_bybit_announcements(codes: Sequence[str], session: Any = None, timeout: float = 12.0) -> List[Dict[str, Any]]:
    """Bybit public announcements (listings/delistings/contract changes) mentioning our tickers."""
    sess = session or requests
    r = sess.get(BYBIT_ANN_URL, params={"locale": "en-US", "limit": 30}, timeout=timeout)
    data = r.json()
    rows = ((data.get("result") or {}).get("list")) or []
    pats = {c: re.compile(rf"(?<![A-Z0-9]){re.escape(c)}(?![A-Z0-9])") for c in codes}
    out = []
    for a in rows:
        title = str(a.get("title") or "").strip()
        text = f"{title} {a.get('description') or ''}".upper()
        cds = [c for c, rx in pats.items() if rx.search(text)]
        if not cds:
            continue
        ts = int(a.get("publishTime") or a.get("dateTimestamp") or 0)
        out.append({
            "id": f"bybit:{a.get('url') or title}",
            "title": title,
            "ts_ms": ts,
            "codes": cds,
            "source": "Bybit Announcements",
            "url": str(a.get("url") or ""),
        })
    return out


# ---------------------------------------------------------------- model
SYSTEM_PROMPT = (
    "You are a crypto news impact rater for a short-term futures bot. For each headline decide the likely "
    "price impact on the named coin over the next 1-3 days. Answer ONLY with a JSON array, one object per "
    'headline: {"i": <index>, "coin": "<TICKER>", "direction": "bullish"|"bearish"|"neutral", '
    '"strength": "weak"|"medium"|"strong", "summary_ru": "<one short sentence in Russian>"}. '
    "Use 'strong' ONLY for clearly market-moving, coin-specific events: major strategic investment or "
    "partnership with a top-tier company, exchange listing/delisting, hack/exploit, large token unlock, "
    "regulatory action, protocol failure, ETF decision. Price-recap articles, opinions, predictions, "
    "technical analysis and generic market news are 'weak' or 'neutral'."
)


def rate_headlines(items: Sequence[Dict[str, Any]], cfg: NewsConfig, api_key: str, session: Any = None, timeout: float = 40.0) -> List[Dict[str, Any]]:
    sess = session or requests
    lines = [f"{i}. [{','.join(it['codes'])}] {it['title']} ({it['source']})" for i, it in enumerate(items)]
    body = {
        "max_tokens": 900,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": "Headlines:\n" + "\n".join(lines)}],
    }
    last_err: Optional[str] = None
    for model in (cfg.model, cfg.fallback_model):
        if not model:
            continue
        r = sess.post(
            ANTHROPIC_URL,
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={**body, "model": model},
            timeout=timeout,
        )
        if getattr(r, "status_code", 200) != 200:
            last_err = f"HTTP {r.status_code} model={model}: {str(getattr(r, 'text', ''))[:200]}"
            continue
        data = r.json()
        txt = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        m = re.search(r"\[.*\]", txt, re.S)
        if not m:
            raise RuntimeError(f"model returned no JSON array: {txt[:200]}")
        return list(json.loads(m.group(0)))
    raise RuntimeError(f"Anthropic API failed: {last_err}")


# ---------------------------------------------------------------- watcher
class NewsWatch:
    def __init__(
        self,
        cfg: NewsConfig,
        journal: Any,
        send_fn: Callable[[str, Optional[Dict[str, Any]]], Any],
        long_syms: Sequence[str],
        short_syms: Sequence[str],
        session: Any = None,
    ) -> None:
        self.cfg = cfg
        self.journal = journal
        self.send_fn = send_fn
        self.long_syms = [str(s) for s in long_syms]
        self.short_syms = [str(s) for s in short_syms]
        self.session = session
        all_syms = sorted(set(self.long_syms) | set(self.short_syms))
        self.code_to_syms: Dict[str, List[str]] = {}
        for s in all_syms:
            self.code_to_syms.setdefault(symbol_code(s), []).append(s)
        self.codes = sorted(self.code_to_syms)
        self.last_status = "ещё не запускался"

    # keys
    def cryptopanic_key(self) -> str:
        try:
            k = str(self.journal.get_kv(KV_CP_KEY, "") or "").strip()
        except Exception:
            k = ""
        return k or os.getenv("CRYPTOPANIC_API_KEY", "").strip()

    def anthropic_key(self) -> str:
        try:
            k = str(self.journal.get_kv(KV_AN_KEY, "") or "").strip()
        except Exception:
            k = ""
        k = k or os.getenv("ANTHROPIC_API_KEY", "").strip()
        return "" if (not k or "your_anthropic" in k.lower()) else k

    def test_anthropic_key(self, key: str) -> Tuple[bool, str]:
        """Free check: list models (no tokens are billed)."""
        try:
            sess = self.session or requests
            r = sess.get(
                "https://api.anthropic.com/v1/models",
                params={"limit": 1},
                headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                timeout=15,
            )
            if getattr(r, "status_code", 200) != 200:
                return False, f"HTTP {r.status_code}"
            return True, "ключ принят"
        except Exception as exc:
            return False, str(exc)[:200]

    def test_cryptopanic_key(self, key: str) -> Tuple[bool, str]:
        try:
            rows = fetch_cryptopanic(key, self.codes[:5], session=self.session)
            return True, f"ответ получен ({len(rows)} новостей)"
        except Exception as exc:
            return False, str(exc)[:200]

    # seen ids
    def _load_seen(self) -> List[str]:
        try:
            return list(json.loads(self.journal.get_kv(KV_SEEN, "[]") or "[]"))
        except Exception:
            return []

    def _save_seen(self, seen: List[str]) -> None:
        self.journal.set_kv(KV_SEEN, json.dumps(seen[-800:]))

    def _llm_budget_ok(self, now_ms: int) -> bool:
        day = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc).strftime("%Y%m%d")
        k = f"news_llm_calls_{day}"
        n = int(self.journal.get_kv(k, "0") or "0")
        if n >= self.cfg.max_llm_calls_per_day:
            return False
        self.journal.set_kv(k, str(n + 1))
        return True

    def poll_once(self, now_ms: Optional[int] = None) -> int:
        """One polling cycle. Returns the number of Telegram proposals sent. Never raises."""
        now = int(now_ms if now_ms is not None else time.time() * 1000)
        if not self.cfg.enabled:
            self.last_status = "выключено в конфиге"
            return 0
        cp_key = self.cryptopanic_key()
        items: List[Dict[str, Any]] = []
        errs: List[str] = []
        if cp_key:
            try:
                items += fetch_cryptopanic(cp_key, self.codes, session=self.session)
            except Exception as exc:
                errs.append(f"CryptoPanic: {exc}")
        if self.cfg.use_bybit_announcements:
            try:
                items += fetch_bybit_announcements(self.codes, session=self.session)
            except Exception as exc:
                errs.append(f"Bybit: {exc}")
        for e in errs:
            logger.warning("News source error (no trading impact): %s", e)

        lookback = now - int(self.cfg.lookback_hours * 3_600_000)
        seen = self._load_seen()
        seen_set = set(seen)
        fresh = [
            it for it in items
            if it["id"] not in seen_set and it["title"] and (it["ts_ms"] == 0 or it["ts_ms"] >= lookback)
            and any(c in self.code_to_syms for c in it["codes"])
        ]
        # first run: remember what is already out there, do not spam old news
        if self.journal.get_kv(KV_WARM, "0") != "1":
            self._save_seen(seen + [it["id"] for it in fresh])
            self.journal.set_kv(KV_WARM, "1")
            self.last_status = f"старт: запомнено {len(fresh)} текущих новостей" + ("" if cp_key else " (нет ключа CryptoPanic — только анонсы Bybit)")
            return 0
        if not fresh:
            self.last_status = "новых новостей по нашим монетам нет" + ("" if cp_key else " (нет ключа CryptoPanic)")
            return 0
        an_key = self.anthropic_key()
        if not an_key:
            self._save_seen(seen)
            self.last_status = "нет ключа Anthropic — новости не оцениваются (/aikey)"
            return 0
        sent = 0
        batch = fresh[: self.cfg.max_headlines_per_call]  # the rest stays unseen and is rated next cycle
        seen = seen + [it["id"] for it in batch]
        if not self._llm_budget_ok(now):
            self._save_seen(seen)
            self.last_status = "дневной лимит вызовов модели исчерпан"
            return 0
        try:
            ratings = rate_headlines(batch, self.cfg, an_key, session=self.session)
        except Exception as exc:
            # not marked as seen: retried next cycle (the daily call cap bounds the cost)
            logger.warning("News rating failed (no trading impact): %s", exc)
            self.last_status = f"ошибка оценки: {str(exc)[:80]}"
            return 0
        self._save_seen(seen)
        for r in ratings:
            try:
                it = batch[int(r.get("i"))]
            except Exception:
                continue
            if str(r.get("strength", "")).lower() != "strong":
                continue
            direction = str(r.get("direction", "")).lower()
            if direction not in ("bullish", "bearish"):
                continue
            code = str(r.get("coin") or (it["codes"][0] if it["codes"] else "")).upper()
            for sym in self.code_to_syms.get(code, []):
                side = "SHORT" if direction == "bullish" else "LONG"
                pool = self.short_syms if side == "SHORT" else self.long_syms
                if sym not in pool or is_frozen(self.journal, sym, side, now):
                    continue
                ak = f"{ALERT_PREFIX}{sym}_{side}"
                if int(self.journal.get_kv(ak, "0") or "0") > now:
                    continue
                self.journal.set_kv(ak, str(now + int(self.cfg.realert_hours * 3_600_000)))
                auto_until = 0
                if self.cfg.auto_freeze_hours > 0:
                    auto_until = now + int(self.cfg.auto_freeze_hours * 3_600_000)
                    set_freeze(self.journal, sym, side, auto_until)
                self.send_fn(*self.format_proposal(sym, side, direction, it, str(r.get("summary_ru") or ""), auto_until))
                sent += 1
        self.last_status = f"оценено {len(batch)} новостей, предложений: {sent}"
        return sent

    def format_proposal(
        self, sym: str, side: str, direction: str, it: Dict[str, Any], summary: str, auto_until: int = 0
    ) -> Tuple[str, Dict[str, Any]]:
        coin = symbol_code(sym)
        esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        arrow = "🟢 позитивная → риск для ШОРТОВ" if direction == "bullish" else "🔴 негативная → риск для ЛОНГОВ"
        no_side = "шортить" if side == "SHORT" else "лонговать"
        link = f"\n<a href=\"{esc(it['url'])}\">Источник: {esc(it['source'])}</a>" if it.get("url") else f"\nИсточник: {esc(it['source'])}"
        text = (
            f"📰 <b>СИЛЬНАЯ НОВОСТЬ: {esc(coin)}</b>\n"
            f"{esc(it['title'])}\n"
            + (f"<i>{esc(summary)}</i>\n" if summary else "")
            + f"Оценка: {arrow}{link}\n\n"
        )
        if auto_until:
            hrs = self.cfg.auto_freeze_hours
            text += (
                f"🧊 <b>Уже заморожено на {hrs:g}ч</b>: бот не будет {no_side} {esc(coin)}, пока ты не решишь.\n"
                "Продлить или снять? Если не ответишь — заморозка снимется сама. Открытые сделки не трогаются."
            )
            kb = {"inline_keyboard": [
                [{"text": f"🧊 Продлить {h}ч", "callback_data": f"nf:{sym}:{side}:{h}"} for h in self.cfg.freeze_hours]
                + [{"text": "🔥 Снять", "callback_data": f"nf_un:{sym}:{side}"}]
            ]}
        else:
            text += f"Не {no_side} <b>{esc(coin)}</b>? Бот только пропустит новые входы в эту сторону; открытые сделки не трогаются."
            kb = {"inline_keyboard": [
                [{"text": f"🧊 Не {no_side} {h}ч", "callback_data": f"nf:{sym}:{side}:{h}"} for h in self.cfg.freeze_hours]
                + [{"text": "❌ Нет", "callback_data": "nf_no"}]
            ]}
        return text, kb
