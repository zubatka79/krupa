"""News watch: sources, rating, owner-approved freezes, Telegram flow, fail-open. Network and model are mocked."""
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from ai_trader_v2 import news_watch as NW
from ai_trader_v2.journal import VikaJournal

NOW = int(time.time() * 1000)


class _Resp:
    def __init__(self, payload, status=200):
        self._p, self.status_code, self.text = payload, status, json.dumps(payload)

    def json(self):
        return self._p


class _Sess:
    """Routes GET/POST by URL; records calls."""

    def __init__(self, cp_posts=None, bybit=None, ratings=None, cp_status=200, an_status=200):
        self.cp_posts, self.bybit, self.ratings = cp_posts or [], bybit or [], ratings or []
        self.cp_status, self.an_status = cp_status, an_status
        self.posts, self.gets = [], []

    def get(self, url, params=None, timeout=None, headers=None):
        self.gets.append((url, params))
        if "cryptopanic" in url:
            return _Resp({"results": self.cp_posts}, self.cp_status)
        return _Resp({"result": {"list": self.bybit}})

    def post(self, url, headers=None, json=None, timeout=None):
        self.posts.append(json)
        txt = __import__("json").dumps(self.ratings)
        return _Resp({"content": [{"type": "text", "text": txt}]}, self.an_status)


def _cp(pid, title, code, minutes_ago=10):
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime((NOW - minutes_ago * 60000) / 1000))
    return {"id": pid, "title": title, "published_at": ts, "currencies": [{"code": code}],
            "source": {"title": "TheBlock"}, "url": f"https://x/{pid}"}


def _watch(tmp, sess, monkeypatch, warm=True, cp_key="KEY1234567890"):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    j = VikaJournal(Path(tmp) / "n.db")
    if cp_key:
        j.set_kv(NW.KV_CP_KEY, cp_key)
    if warm:
        j.set_kv(NW.KV_WARM, "1")
    sent = []
    w = NW.NewsWatch(NW.NewsConfig(), j, lambda t, kb: sent.append((t, kb)),
                     long_syms=["ENAUSDT", "ETHUSDT"], short_syms=["ETHUSDT", "1000PEPEUSDT"], session=sess)
    return w, j, sent


def test_symbol_codes():
    assert NW.symbol_code("1000PEPEUSDT") == "PEPE" and NW.symbol_code("PUMPFUNUSDT") == "PUMP"
    assert NW.symbol_code("ENAUSDT") == "ENA"


def test_strong_bullish_news_proposes_no_short_freeze(monkeypatch):
    sess = _Sess(cp_posts=[_cp(1, "Tether makes strategic investment in Ethereum foundation", "ETH")],
                 ratings=[{"i": 0, "coin": "ETH", "direction": "bullish", "strength": "strong", "summary_ru": "Крупная инвестиция"}])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch)
        assert w.poll_once(NOW) == 1
        text, kb = sent[0]
        assert "ETH" in text and "ШОРТОВ" in text
        cbs = [b["callback_data"] for b in kb["inline_keyboard"][0]]
        assert cbs == ["nf:ETHUSDT:SHORT:24", "nf:ETHUSDT:SHORT:72", "nf_un:ETHUSDT:SHORT"]
        # immediate 2h auto-freeze until the owner decides; expires by itself
        assert NW.is_frozen(j, "ETHUSDT", "SHORT", NOW) and "Уже заморожено на 2ч" in text
        assert not NW.is_frozen(j, "ETHUSDT", "SHORT", NOW + 2 * 3_600_000 + 1)
        # same news is not rated / proposed twice
        assert w.poll_once(NOW) == 0 and len(sess.posts) == 1


def test_bullish_news_for_long_only_coin_is_ignored(monkeypatch):
    sess = _Sess(cp_posts=[_cp(2, "Ethena partners with Tether", "ENA")],
                 ratings=[{"i": 0, "coin": "ENA", "direction": "bullish", "strength": "strong"}])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch)
        assert w.poll_once(NOW) == 0 and sent == []  # ENA is not traded short: nothing to protect


def test_weak_news_is_not_proposed(monkeypatch):
    sess = _Sess(cp_posts=[_cp(3, "PEPE price prediction", "PEPE")],
                 ratings=[{"i": 0, "coin": "PEPE", "direction": "bullish", "strength": "weak"}])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch)
        assert w.poll_once(NOW) == 0 and sent == []


def test_first_run_only_remembers_existing_news(monkeypatch):
    sess = _Sess(cp_posts=[_cp(4, "Old big news", "ETH")],
                 ratings=[{"i": 0, "coin": "ETH", "direction": "bullish", "strength": "strong"}])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch, warm=False)
        assert w.poll_once(NOW) == 0 and sess.posts == []
        assert w.poll_once(NOW) == 0  # already seen


def test_old_and_foreign_news_filtered(monkeypatch):
    sess = _Sess(cp_posts=[_cp(5, "Old ETH news", "ETH", minutes_ago=600), _cp(6, "BTC news", "BTC")])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch)
        assert w.poll_once(NOW) == 0 and sess.posts == []


def test_fail_open_on_source_and_model_errors(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, _Sess(cp_status=500), monkeypatch)
        assert w.poll_once(NOW) == 0
        sess = _Sess(cp_posts=[_cp(7, "ETH hack", "ETH")], an_status=500)
        w.session = sess
        assert w.poll_once(NOW) == 0 and sent == []
        assert "ошибка оценки" in w.last_status
        # not marked as seen: retried once the model works again
        sess.an_status, sess.ratings = 200, [{"i": 0, "coin": "ETH", "direction": "bearish", "strength": "strong"}]
        assert w.poll_once(NOW) == 1 and "ЛОНГОВ" in sent[0][0]


def test_daily_call_cap(monkeypatch):
    sess = _Sess(cp_posts=[_cp(8, "ETH news", "ETH")], ratings=[])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch)
        w.cfg = NW.NewsConfig(max_llm_calls_per_day=0)
        assert w.poll_once(NOW) == 0 and sess.posts == [] and "лимит" in w.last_status


def test_no_cryptopanic_key_uses_bybit_announcements_only(monkeypatch):
    sess = _Sess(bybit=[{"title": "Delisting of 1000PEPEUSDT perpetual", "description": "", "publishTime": NOW, "url": "u"}],
                 ratings=[{"i": 0, "coin": "PEPE", "direction": "bearish", "strength": "strong"}])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch, cp_key="")
        assert w.poll_once(NOW) == 0  # PEPE is short-only here: bearish news has no LONG to protect
        assert all("cryptopanic" not in u for u, _ in sess.gets)


def test_freeze_helpers():
    with tempfile.TemporaryDirectory() as tmp:
        j = VikaJournal(Path(tmp) / "f.db")
        NW.set_freeze(j, "ETHUSDT", "SHORT", NOW + 3_600_000)
        assert NW.is_frozen(j, "ETHUSDT", "SHORT", NOW) and not NW.is_frozen(j, "ETHUSDT", "LONG", NOW)
        assert not NW.is_frozen(j, "ETHUSDT", "SHORT", NOW + 3_700_000)  # expires by itself
        assert NW.active_freezes(j, {"SHORT": ["ETHUSDT"], "LONG": ["ETHUSDT"]}, NOW) == [("ETHUSDT", "SHORT", NOW + 3_600_000)]
        NW.clear_freeze(j, "ETHUSDT", "SHORT")
        assert not NW.is_frozen(j, "ETHUSDT", "SHORT", NOW)


def test_telegram_freeze_buttons_and_newskey(monkeypatch):
    from ai_trader_v2.telegram_ui import VikaTelegramUI

    with tempfile.TemporaryDirectory() as tmp:
        w, j, _ = _watch(tmp, _Sess(cp_posts=[_cp(9, "x", "ETH")]), monkeypatch, cp_key="")
        out, deleted = [], []
        ui = SimpleNamespace(journal=j, news=w, send_message=lambda t, **k: out.append(t),
                             _answer_callback=lambda *a, **k: None, delete_message=lambda c, m: deleted.append(m))
        ui.edit_message_reply_markup_safe = lambda c, m, t: out.append(t)
        cq = {"id": "1"}
        VikaTelegramUI._handle_news_callback(ui, "nf:ETHUSDT:SHORT:72", cq, "1", 5)
        assert NW.is_frozen(j, "ETHUSDT", "SHORT") and "без шортов 72ч" in out[-1]
        VikaTelegramUI._handle_news_callback(ui, "nf_un:ETHUSDT:SHORT", cq, "1", 0)
        assert not NW.is_frozen(j, "ETHUSDT", "SHORT")
        VikaTelegramUI._handle_news_callback(ui, "nf:BTCUSDT:SHORT:24", cq, "1", 5)  # not in pool: ignored
        assert not NW.is_frozen(j, "BTCUSDT", "SHORT")
        # /newskey: message deleted, key tested and stored, never echoed in full
        VikaTelegramUI._handle_newskey(ui, "/newskey ABCDEFGHIJKLMNOP123", "1", 77)
        assert deleted == [77] and j.get_kv(NW.KV_CP_KEY) == "ABCDEFGHIJKLMNOP123"
        assert "ABCDEFGHIJKLMNOP123" not in out[-1] and "сохранён" in out[-1]
        VikaTelegramUI._handle_newskey(ui, "/newskey off", "1", 78)
        assert j.get_kv(NW.KV_CP_KEY) == ""
        VikaTelegramUI._handle_newskey(ui, "/newskey <script>", "1", 79)
        assert "не ключ" in out[-1]
        w.session = _Sess(cp_status=401)
        VikaTelegramUI._handle_newskey(ui, "/newskey BADKEY12345678", "1", 80)
        assert j.get_kv(NW.KV_CP_KEY) == "" and "не прошёл проверку" in out[-1]


def test_no_auto_freeze_when_disabled(monkeypatch):
    sess = _Sess(cp_posts=[_cp(11, "ETH exploit", "ETH")],
                 ratings=[{"i": 0, "coin": "ETH", "direction": "bullish", "strength": "strong"}])
    with tempfile.TemporaryDirectory() as tmp:
        w, j, sent = _watch(tmp, sess, monkeypatch)
        w.cfg = NW.NewsConfig(auto_freeze_hours=0)
        assert w.poll_once(NOW) == 1
        assert not NW.is_frozen(j, "ETHUSDT", "SHORT", NOW)
        assert [b["callback_data"] for b in sent[0][1]["inline_keyboard"][0]][-1] == "nf_no"


def test_anthropic_key_from_db_and_aikey(monkeypatch):
    from ai_trader_v2.telegram_ui import VikaTelegramUI

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with tempfile.TemporaryDirectory() as tmp:
        j = VikaJournal(Path(tmp) / "a.db")
        w = NW.NewsWatch(NW.NewsConfig(), j, lambda t, kb: None, ["ETHUSDT"], ["ETHUSDT"], session=_Sess())
        assert w.anthropic_key() == ""
        out, deleted = [], []
        ui = SimpleNamespace(journal=j, news=w, send_message=lambda t, **k: out.append(t), delete_message=lambda c, m: deleted.append(m))
        key = "sk-ant-api03-" + "A" * 40
        VikaTelegramUI._handle_aikey(ui, "/aikey " + key, "1", 9)
        assert deleted == [9] and w.anthropic_key() == key and key not in out[-1]
        VikaTelegramUI._handle_aikey(ui, "/aikey hello", "1", 10)
        assert "не ключ Anthropic" in out[-1] and w.anthropic_key() == key
        VikaTelegramUI._handle_aikey(ui, "/aikey off", "1", 11)
        assert w.anthropic_key() == ""
