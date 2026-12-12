"""News watch: RSS + Bybit sources, coin matching, rating, auto-freeze, Telegram flow, fail-open (network/model mocked)."""
import email.utils
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from ai_trader_v2 import news_watch as NW
from ai_trader_v2.journal import VikaJournal

NOW = int(time.time() * 1000)


def _rfc(minutes_ago):
    return email.utils.formatdate((NOW - minutes_ago * 60000) / 1000, usegmt=True)


def _rss(items):
    body = "".join(
        f"<item><title>{t}</title><link>https://n/{i}</link><guid>g{i}</guid><pubDate>{_rfc(m)}</pubDate></item>"
        for i, (t, m) in enumerate(items)
    )
    return f'<?xml version="1.0"?><rss version="2.0"><channel><title>x</title>{body}</channel></rss>'.encode()


class _Resp:
    def __init__(self, payload=None, status=200, content=b""):
        self._p, self.status_code, self.content = payload, status, content
        self.text = content.decode() if content else json.dumps(payload)

    def json(self):
        return self._p


class _Sess:
    def __init__(self, rss=None, bybit=None, ratings=None, rss_status=200, an_status=200):
        self.rss = rss or []
        self.bybit, self.ratings = bybit or [], ratings or []
        self.rss_status, self.an_status = rss_status, an_status
        self.posts, self.gets = [], []

    def get(self, url, params=None, timeout=None, headers=None):
        self.gets.append(url)
        if "bybit" in url:
            return _Resp({"result": {"list": self.bybit}})
        if "cointelegraph" in url:  # one outlet carries the test items, others are empty
            return _Resp(status=self.rss_status, content=_rss(self.rss))
        return _Resp(status=self.rss_status, content=_rss([]))

    def post(self, url, headers=None, json=None, timeout=None):
        self.posts.append(json)
        return _Resp({"content": [{"type": "text", "text": __import__("json").dumps(self.ratings)}]}, self.an_status)


def _watch(tmp, sess, monkeypatch, warm=True):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    j = VikaJournal(Path(tmp) / "n.db")
    if warm:
        j.set_kv(NW.KV_WARM, "1")
    sent = []
    w = NW.NewsWatch(NW.NewsConfig(), j, lambda t, kb: sent.append((t, kb)),
                     long_syms=["ENAUSDT", "ETHUSDT"], short_syms=["ETHUSDT", "1000PEPEUSDT", "OPUSDT"], session=sess)
    return w, j, sent


def test_symbol_codes_and_matching():
    assert NW.symbol_code("1000PEPEUSDT") == "PEPE" and NW.symbol_code("PUMPFUNUSDT") == "PUMP"
    m = NW.coin_matchers(["ENA", "ETH", "OP", "PEPE", "BNB"])
    assert NW.match_codes("Tether makes strategic investment in Ethena", m) == ["ENA"]
    assert NW.match_codes("Ethereum ETF inflows hit record", m) == ["ETH"]
    assert NW.match_codes("ETH breaks $4k", m) == ["ETH"]
    assert NW.match_codes("Binance lists new token", m) == []  # 'Binance' alone is not BNB
    assert NW.match_codes("Top 5 ops tools; PEPECOIN clone", m) == []  # no partial words
    assert NW.match_codes("$PEPE whales accumulate", m) == ["PEPE"]  # cashtags count
    assert NW.match_codes("Delisting of 1000PEPEUSDT and OPUSDT", m) == ["OP", "PEPE"]
    assert "OP" in NW.match_codes("Optimism announces OP Mainnet upgrade", m)


def test_strong_bullish_news_freezes_shorts_for_2h_and_asks(monkeypatch):
    sess = _Sess(rss=[("Tether makes strategic investment in Ethereum Foundation", 10)],
                 ratings=[{"i": 0, "coin": "ETH", "direction": "bullish", "strength": "strong", "summary_ru": "Крупная инвестиция"}])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch)
        assert w.poll_once(NOW) == 1
        text, kb = sent[0]
        assert "ETH" in text and "ШОРТОВ" in text and "Уже заморожено на 2ч" in text and "Cointelegraph" in text
        cbs = [b["callback_data"] for b in kb["inline_keyboard"][0]]
        assert cbs == ["nf:ETHUSDT:SHORT:24", "nf:ETHUSDT:SHORT:72", "nf_un:ETHUSDT:SHORT"]
        assert NW.is_frozen(j, "ETHUSDT", "SHORT", NOW)
        assert not NW.is_frozen(j, "ETHUSDT", "SHORT", NOW + 2 * 3_600_000 + 1)
        assert w.poll_once(NOW) == 0 and len(sess.posts) == 1  # same story is not rated twice
        assert len(sess.gets) == 2 * (len(NW.DEFAULT_FEEDS) + 1)  # 5 outlets + Bybit  # all outlets + Bybit each cycle


def test_long_only_coin_bullish_is_ignored(monkeypatch):
    sess = _Sess(rss=[("Ethena partners with Tether", 5)],
                 ratings=[{"i": 0, "coin": "ENA", "direction": "bullish", "strength": "strong"}])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch)
        assert w.poll_once(NOW) == 0 and sent == []


def test_weak_old_and_foreign_news(monkeypatch):
    sess = _Sess(rss=[("PEPE price prediction", 5), ("Old Ethereum news", 600), ("Bitcoin hits ATH", 5)],
                 ratings=[{"i": 0, "coin": "PEPE", "direction": "bullish", "strength": "weak"}])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch)
        assert w.poll_once(NOW) == 0 and sent == []
        lines = sess.posts[0]["messages"][0]["content"]
        assert "PEPE price prediction" in lines and "Old Ethereum" not in lines and "Bitcoin" not in lines


def test_first_run_only_remembers(monkeypatch):
    sess = _Sess(rss=[("Ethereum hack drains bridge", 5)],
                 ratings=[{"i": 0, "coin": "ETH", "direction": "bearish", "strength": "strong"}])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch, warm=False)
        assert w.poll_once(NOW) == 0 and sess.posts == []
        assert w.poll_once(NOW) == 0


def test_fail_open_and_retry_after_model_error(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, _Sess(rss_status=500), monkeypatch)
        assert w.poll_once(NOW) == 0 and w.sources_ok == 1  # only Bybit answered
        sess = _Sess(rss=[("Ethereum exploit drains $200M", 3)], an_status=500)
        w.session = sess
        assert w.poll_once(NOW) == 0 and "ошибка оценки" in w.last_status
        sess.an_status, sess.ratings = 200, [{"i": 0, "coin": "ETH", "direction": "bearish", "strength": "strong"}]
        assert w.poll_once(NOW) == 1 and "ЛОНГОВ" in sent[0][0]
        assert NW.is_frozen(j, "ETHUSDT", "LONG", NOW)


def test_broken_xml_does_not_break_cycle(monkeypatch):
    class Bad(_Sess):
        def get(self, url, params=None, timeout=None, headers=None):
            if "decrypt" in url:
                return _Resp(content=b"<rss><channel><item><title>broken")
            return super().get(url, params, timeout, headers)

    sess = Bad(rss=[("Aave governance approves fee switch", 4)], ratings=[])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch)
        w.code_to_syms.setdefault("AAVE", ["AAVEUSDT"])
        w.matchers = NW.coin_matchers(sorted(w.code_to_syms))
        assert w.poll_once(NOW) == 0 and len(sess.posts) == 1


def test_daily_call_cap_and_no_model_key(monkeypatch):
    sess = _Sess(rss=[("Ethereum news", 5)])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch)
        w.cfg = NW.NewsConfig(max_llm_calls_per_day=0)
        assert w.poll_once(NOW) == 0 and sess.posts == [] and "лимит" in w.last_status
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, _Sess(rss=[("Ethereum news 2", 5)]), monkeypatch)
        monkeypatch.delenv("ANTHROPIC_API_KEY")
        assert w.poll_once(NOW) == 0 and "ANTHROPIC_API_KEY" in w.last_status


def test_bybit_delisting_matches_by_ticker(monkeypatch):
    sess = _Sess(bybit=[{"title": "Delisting of OPUSDT perpetual contract", "description": "", "publishTime": NOW, "url": "u"}],
                 ratings=[{"i": 0, "coin": "OP", "direction": "bearish", "strength": "strong"}])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch)
        assert w.poll_once(NOW) == 0  # OP is short-only: bearish news has no LONG to protect
        assert "OPUSDT" in sess.posts[0]["messages"][0]["content"]


def test_no_auto_freeze_when_disabled(monkeypatch):
    sess = _Sess(rss=[("Ethereum Foundation sells 100k ETH", 3)],
                 ratings=[{"i": 0, "coin": "ETH", "direction": "bullish", "strength": "strong"}])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch)
        w.cfg = NW.NewsConfig(auto_freeze_hours=0)
        assert w.poll_once(NOW) == 1 and not NW.is_frozen(j, "ETHUSDT", "SHORT", NOW)
        assert [b["callback_data"] for b in sent[0][1]["inline_keyboard"][0]][-1] == "nf_no"


def test_freeze_helpers():
    with tempfile.TemporaryDirectory() as tmp:
        j = VikaJournal(Path(tmp) / "f.db")
        NW.set_freeze(j, "ETHUSDT", "SHORT", NOW + 3_600_000)
        assert NW.is_frozen(j, "ETHUSDT", "SHORT", NOW) and not NW.is_frozen(j, "ETHUSDT", "LONG", NOW)
        assert not NW.is_frozen(j, "ETHUSDT", "SHORT", NOW + 3_700_000)
        assert NW.active_freezes(j, {"SHORT": ["ETHUSDT"], "LONG": ["ETHUSDT"]}, NOW) == [("ETHUSDT", "SHORT", NOW + 3_600_000)]
        NW.clear_freeze(j, "ETHUSDT", "SHORT")
        assert not NW.is_frozen(j, "ETHUSDT", "SHORT", NOW)


def test_telegram_freeze_buttons(monkeypatch):
    from ai_trader_v2.telegram_ui import VikaTelegramUI

    with tempfile.TemporaryDirectory() as tmp:
        w, j, _ = _watch(tmp, _Sess(), monkeypatch)
        out = []
        ui = SimpleNamespace(journal=j, news=w, send_message=lambda t, **k: out.append(t), _answer_callback=lambda *a, **k: None)
        ui.edit_message_reply_markup_safe = lambda c, m, t: out.append(t)
        cq = {"id": "1"}
        VikaTelegramUI._handle_news_callback(ui, "nf:ETHUSDT:SHORT:72", cq, "1", 5)
        assert NW.is_frozen(j, "ETHUSDT", "SHORT") and "без шортов 72ч" in out[-1]
        VikaTelegramUI._handle_news_callback(ui, "nf_un:ETHUSDT:SHORT", cq, "1", 0)
        assert not NW.is_frozen(j, "ETHUSDT", "SHORT")
        VikaTelegramUI._handle_news_callback(ui, "nf:BTCUSDT:SHORT:24", cq, "1", 5)
        assert not NW.is_frozen(j, "BTCUSDT", "SHORT")
        lines = VikaTelegramUI._news_lines(SimpleNamespace(news=w, _news_freezes=lambda: []))
        assert lines == ["📰 Новости: вкл"]


def test_news_errors_are_not_order_errors_in_diagnostics():
    from ai_trader_v2.diagnostics import classify_error_record
    cat, sym, recovered, summary = classify_error_record(
        "vika.news", "WARNING", "News watch: all news sources failed this cycle (no trading impact): CoinDesk: HTTP 403")
    assert cat == "news" and recovered is True and "торговля" in summary
    assert "CoinDesk" not in [n for n, _ in NW.DEFAULT_FEEDS]
