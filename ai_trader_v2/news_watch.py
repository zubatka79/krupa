"""News watch: strong coin-specific news -> temporary entry freeze + Telegram decision.

Flow (never opens trades, never closes trades):
  1. Fetch fresh headlines from free RSS feeds of major crypto outlets (no keys) and Bybit public
     announcements (no key).
  2. Keep only headlines about our pool coins that were not seen before.
  3. A cheap Claude model rates each headline: direction (bullish/bearish/neutral) and strength.
  4. For STRONG news the owner gets a Telegram message with buttons:
       bullish -> "do not SHORT <coin> 24h / 72h", bearish -> "do not LONG <coin> 24h / 72h", or "No".
  5. The risky side is frozen for auto_freeze_hours at once; the owner extends it or removes it.
Fail-open everywhere: network error / model error / missing ANTHROPIC_API_KEY -> nothing new is frozen.
"""
from __future__ import annotations

import email.utils
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import xml.etree.ElementTree as ET

import requests

logger = logging.getLogger("vika.news")

KV_SEEN = "news_seen_ids"
KV_WARM = "news_warm_started"
FREEZE_PREFIX = "news_freeze_"
ALERT_PREFIX = "news_alerted_"

# Bybit symbol -> ticker used by news sources
SYMBOL_CODE_OVERRIDES = {"1000PEPEUSDT": "PEPE", "PUMPFUNUSDT": "PUMP", "PUMPUSDT": "PUMP"}

DEFAULT_FEEDS = (
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("The Block", "https://www.theblock.co/rss.xml"),
    ("Decrypt", "https://decrypt.co/feed"),
    ("CryptoSlate", "https://cryptoslate.com/feed/"),
    ("BeInCrypto", "https://beincrypto.com/feed/"),
)
MAX_FEED_BYTES = 2_000_000

# Headline keywords per ticker. Tickers are matched case-sensitively (as written in headlines);
# project names case-insensitively. Generic words are avoided (no "Binance" for BNB, etc.).
COIN_NAMES: Dict[str, Tuple[str, ...]] = {
    "ENA": ("Ethena", "USDe"), "ETH": ("Ethereum", "Ether"), "PEPE": ("Pepe",), "DOT": ("Polkadot",),
    "OP": ("Optimism", "OP Mainnet"), "HBAR": ("Hedera",), "XLM": ("Stellar",), "XRP": ("Ripple",),
    "SOL": ("Solana",), "ADA": ("Cardano",), "PENGU": ("Pudgy Penguins",), "SUI": ("Sui",),
    "WLD": ("Worldcoin", "World Network"), "DOGE": ("Dogecoin",), "APT": ("Aptos",), "BNB": ("BNB Chain",),
    "AAVE": ("Aave",), "LTC": ("Litecoin",), "FIL": ("Filecoin",), "ARB": ("Arbitrum",), "XMR": ("Monero",),
    "MNT": ("Mantle",), "TRX": ("Tron",), "PUMP": ("Pump.fun", "Pumpfun"), "TAO": ("Bittensor",),
    "NEAR": ("NEAR Protocol",), "UNI": ("Uniswap",), "LINK": ("Chainlink",), "AVAX": ("Avalanche",),
}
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
    feeds: Tuple[Tuple[str, str], ...] = DEFAULT_FEEDS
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
            feeds=tuple((str(f[0]), str(f[1])) for f in (c.get("feeds") or d.feeds)),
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


def coin_matchers(codes: Sequence[str]) -> Dict[str, List[re.Pattern]]:
    out: Dict[str, List[re.Pattern]] = {}
    for c in codes:
        pats = [
            re.compile(rf"(?<![A-Za-z0-9]){re.escape(c)}(?![A-Za-z0-9])"),  # ETH, $ETH
            re.compile(rf"(?<![A-Za-z0-9])(?:1000)?{re.escape(c)}USDT?(?![A-Za-z0-9])"),  # OPUSDT, 1000PEPEUSDT
        ]
        pats += [re.compile(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])", re.I) for n in COIN_NAMES.get(c, ())]
        out[c] = pats
    return out


def match_codes(text: str, matchers: Dict[str, List[re.Pattern]]) -> List[str]:
    return [c for c, pats in matchers.items() if any(p.search(text) for p in pats)]


def _feed_ts(txt: str) -> int:
    t = (txt or "").strip()
    if not t:
        return 0
    try:
        return int(email.utils.parsedate_to_datetime(t).timestamp() * 1000)  # RSS pubDate
    except Exception:
        return _parse_iso_ms(t)  # Atom updated/published


def fetch_rss(name: str, url: str, matchers: Dict[str, List[re.Pattern]], session: Any = None, timeout: float = 12.0) -> List[Dict[str, Any]]:
    """Parse an RSS 2.0 / Atom feed; keep items whose title mentions our coins."""
    sess = session or requests
    r = sess.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (VikaHybrid news watch)"})
    if getattr(r, "status_code", 200) != 200:
        raise RuntimeError(f"HTTP {r.status_code}")
    raw = r.content if isinstance(getattr(r, "content", None), (bytes, bytearray)) else str(r.text).encode()
    root = ET.fromstring(raw[:MAX_FEED_BYTES])
    out: List[Dict[str, Any]] = []
    atom = "{http://www.w3.org/2005/Atom}"
    items = root.findall(".//item") or root.findall(f".//{atom}entry")
    for it in items[:60]:
        title = (it.findtext("title") or it.findtext(f"{atom}title") or "").strip()
        if not title:
            continue
        link = (it.findtext("link") or "").strip()
        if not link:
            le = it.find(f"{atom}link")
            link = le.get("href", "") if le is not None else ""
        ts = _feed_ts(it.findtext("pubDate") or it.findtext(f"{atom}published") or it.findtext(f"{atom}updated") or "")
        cds = match_codes(title, matchers)
        if not cds:
            continue
        guid = (it.findtext("guid") or link or title).strip()
        out.append({"id": f"rss:{name}:{guid}", "title": title, "ts_ms": ts, "codes": cds, "source": name, "url": link})
    return out


def fetch_bybit_announcements(matchers: Dict[str, List[re.Pattern]], session: Any = None, timeout: float = 12.0) -> List[Dict[str, Any]]:
    """Bybit public announcements (listings/delistings/contract changes) mentioning our coins."""
    sess = session or requests
    r = sess.get(BYBIT_ANN_URL, params={"locale": "en-US", "limit": 30}, timeout=timeout)
    data = r.json()
    rows = ((data.get("result") or {}).get("list")) or []
    out = []
    for a in rows:
        title = str(a.get("title") or "").strip()
        text = f"{title} {a.get('description') or ''}"
        cds = match_codes(text, matchers)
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
        self.matchers = coin_matchers(self.codes)
        self.last_status = "ещё не запускался"
        self.sources_ok = 0

    @staticmethod
    def anthropic_key() -> str:
        k = os.getenv("ANTHROPIC_API_KEY", "").strip()
        return "" if (not k or "your_anthropic" in k.lower()) else k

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
        items: List[Dict[str, Any]] = []
        errs: List[str] = []
        for name, url in self.cfg.feeds:
            try:
                items += fetch_rss(name, url, self.matchers, session=self.session)
            except Exception as exc:
                errs.append(f"{name}: {str(exc)[:120]}")
        if self.cfg.use_bybit_announcements:
            try:
                items += fetch_bybit_announcements(self.matchers, session=self.session)
            except Exception as exc:
                errs.append(f"Bybit: {str(exc)[:120]}")
        self.sources_ok = (len(self.cfg.feeds) + (1 if self.cfg.use_bybit_announcements else 0)) - len(errs)
        for e in errs:
            logger.info("News source error (no trading impact): %s", e)
        if errs and self.sources_ok <= 0:
            logger.warning("News watch: all news sources failed this cycle (no trading impact): %s", "; ".join(errs)[:300])

        lookback = now - int(self.cfg.lookback_hours * 3_600_000)
        seen = self._load_seen()
        seen_set = set(seen)
        uniq: Dict[str, Dict[str, Any]] = {}
        for it in items:
            uniq.setdefault(it["id"], it)
        items = list(uniq.values())
        fresh = [
            it for it in items
            if it["id"] not in seen_set and it["title"] and (it["ts_ms"] == 0 or it["ts_ms"] >= lookback)
            and any(c in self.code_to_syms for c in it["codes"])
        ]
        # first run: remember what is already out there, do not spam old news
        if self.journal.get_kv(KV_WARM, "0") != "1":
            self._save_seen(seen + [it["id"] for it in fresh])
            self.journal.set_kv(KV_WARM, "1")
            self.last_status = f"старт: запомнено {len(fresh)} текущих новостей"
            return 0
        if not fresh:
            self.last_status = "новых новостей по нашим монетам нет"
            return 0
        an_key = self.anthropic_key()
        if not an_key:
            self._save_seen(seen)
            self.last_status = "нет ANTHROPIC_API_KEY — новости не оцениваются"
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
