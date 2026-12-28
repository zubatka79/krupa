"""Paper bot on per-coin keys (information only)."""
import threading

import numpy as np

from ai_trader_v2 import key_bot as KB
from ai_trader_v2 import telegram_ui as TG

M15 = KB.M15_MS
SLOT = 2_000_000 * M15


class Journal:
    def __init__(self):
        self.kv = {}

    def get_kv(self, k, d=None):
        return self.kv.get(k, d)

    def set_kv(self, k, v):
        self.kv[k] = str(v)


def candles(minutes, end_ms, n, seed=1):
    step = minutes * 60_000
    last = end_ms // step * step
    c = 100 + np.cumsum(np.random.default_rng(seed).normal(0, 0.2, n))
    o = np.r_[c[0], c[:-1]]
    t = last - step * np.arange(n, 0, -1)
    return np.c_[t, o, np.maximum(o, c) + 0.1, np.minimum(o, c) - 0.1, c, np.full(n, 10.0)]


class Api:
    def klines(self, symbol, minutes, end_ms, limit=200):
        n = 3200 if minutes == 15 else 300
        k = candles(minutes, SLOT + 100 * M15, n + 200)
        return k[k[:, 0] + minutes * 60_000 <= end_ms][-limit:]


def this_key():
    api = Api()
    btc = KB.btc_state(api.klines("BTCUSDT", 15, SLOT, 3100), api.klines("BTCUSDT", 240, SLOT, 300), SLOT)
    k = api.klines("AUSDT", 15, SLOT, 3100)
    return KB.situation(k, *[api.klines("AUSDT", m, SLOT, 300) for m in (60, 240, 1440)], btc), float(k[-1, 4])


def test_packs_file_is_complete_and_sorted():
    packs = KB.load_packs()
    assert len(packs) == 109 and sum(len(a) + len(b) for a, b in packs.values()) == 1093
    for long_keys, short_keys in packs.values():
        assert np.all(np.diff(long_keys) > 0) and np.all(np.diff(short_keys) > 0)


def test_side_needs_a_known_key_and_a_fired_signal():
    pack = (np.array([5, 9], np.int64), np.array([7], np.int64))
    assert KB.side_of((9, 7), (True, True), pack) == 1
    assert KB.side_of((9, 7), (False, True), pack) == -1
    assert KB.side_of((6, 8), (True, True), pack) == 0


def test_signal_is_sent_once_and_followed_on_paper(monkeypatch):
    (codes, fired), price = this_key()
    assert any(fired)
    side = 1 if fired[0] else -1
    pack = [np.array([], np.int64), np.array([], np.int64)]
    pack[0 if side > 0 else 1] = np.array([codes[0 if side > 0 else 1]], np.int64)
    real = KB.btc_state
    rsi = [50.0]
    monkeypatch.setattr(KB, "btc_state", lambda *a: dict(real(*a), rsi=rsi[0]))
    sent = []
    bot = KB.KeyBot(KB.KeyConfig(enabled=True, workers=1), Journal(), sent.append, api=Api(), packs={"AUSDT": tuple(pack)})
    assert bot.run(SLOT) == [] and "новых сделок нет" in bot.status()  # inside the corridor
    rsi[0] = 40.0 if side > 0 else 60.0
    assert bot.run(SLOT) == []  # Bitcoin is on the other side
    rsi[0] = 60.0 if side > 0 else 40.0
    found = bot.run(SLOT)
    assert [x["s"] for x in found] == ["AUSDT"] and found[0]["side"] == side
    assert found[0]["entry"] == price and found[0]["tp"] == 1.5 and found[0]["sl"] == 1.5
    assert len(sent) == 1 and "сигналов 1" in sent[0]
    assert bot.run(SLOT) == []  # the coin already has an open trade
    assert "открытых 1" in bot.stats()


def test_bitcoin_corridor():
    assert KB.btc_allows(56) == (True, False) and KB.btc_allows(44) == (False, True)
    assert KB.btc_allows(55) == KB.btc_allows(45) == (False, False)


def test_news_pause_and_stale_candle_send_nothing():
    sent = []
    bot = KB.KeyBot(KB.KeyConfig(enabled=True), Journal(), sent.append, news_pause=lambda t: True, api=Api(), packs={})
    assert bot.run(SLOT) == [] and not sent
    assert "пауза на новости" in bot.status()


def test_nothing_is_scanned_without_a_group():
    bot = KB.KeyBot(KB.KeyConfig(enabled=True), Journal(), lambda t: None, api=Api(), packs={}, linked=lambda: False)
    assert bot.tick(SLOT + 90_000) is False


def test_group_is_linked_by_the_owner_only():
    ui = TG.VikaTelegramUI.__new__(TG.VikaTelegramUI)
    ui.journal, ui.chat_id, ui.allowed_users, ui.enabled = Journal(), "1", {"1"}, False
    ui.key_bot = KB.KeyBot(KB.KeyConfig(enabled=True), ui.journal, lambda t: None, packs={})
    said = []
    ui.send_message = lambda text, **kw: said.append(text) or True
    msg = lambda uid: {"message": {"chat": {"id": -5, "type": "group"}, "from": {"id": uid}, "text": "/klyuchi"}}
    assert ui._handle_keys_chat(msg(2)) is True and ui.keys_chat() == ""
    assert ui._handle_keys_chat(msg(1)) is True and ui.keys_chat() == "-5"
    assert any("Готово" in x for x in said)


def test_second_bot_has_its_own_keys_group_and_paper_book():
    packs = KB.load_packs(KB.PACKS_ALL_FILE)
    assert len(packs) > 109 and sum(len(a) + len(b) for a, b in packs.values()) > 100_000
    ui = TG.VikaTelegramUI.__new__(TG.VikaTelegramUI)
    ui.journal, ui.chat_id, ui.allowed_users, ui.enabled = Journal(), "1", {"1"}, False
    ui.key_bot = KB.KeyBot(KB.KeyConfig(enabled=True), ui.journal, lambda t: None, packs={})
    ui.key_bot_all = KB.KeyBot(KB.KeyConfig(enabled=True), ui.journal, lambda t: None, packs={}, variant=KB.ALL)
    said = []
    ui.send_message = lambda text, **kw: said.append((text, kw.get("chat_id"))) or True
    msg = lambda chat, cmd: {"message": {"chat": {"id": chat, "type": "group"}, "from": {"id": 1}, "text": cmd}}
    assert ui._handle_keys_chat(msg(-5, "/klyuchi")) and ui._handle_keys_chat(msg(-7, "/klyuchi3"))
    assert ui.keys_chat() == "-5" and ui.keys_chat(TG.KV_KEYS3_CHAT) == "-7"
    assert ui._handle_keys_chat(msg(-5, "/klyuchi3")) and ui.keys_chat(TG.KV_KEYS3_CHAT) == "-7"  # the group is taken
    assert any("Все ключи" in t and c == "-7" for t, c in said)
    ui.key_bot_all.set_on(False)
    assert ui.key_bot.is_on() and not ui.key_bot_all.is_on()
    assert ui.key_bot_all.book.kv_open != ui.key_bot.book.kv_open


M5 = KB.M5_MS


class Api5(Api):
    def get(self, path, **params):
        at = params["endTime"]
        if "funding" in path:
            return {"list": [{"fundingRate": "0.0002", "fundingRateTimestamp": str(at)}]}
        if "account-ratio" in path:
            return {"list": [{"buyRatio": "0.7", "timestamp": str(at)}]}
        return {"list": [{"openInterest": str(103 if i == 0 else 100), "timestamp": str(at - i * 3_600_000)} for i in range(5)]}

    def klines(self, symbol, minutes, end_ms, limit=200):
        k = candles(minutes, SLOT + 100 * M15, (3400 if minutes in (5, 15) else 500))
        return k[k[:, 0] + minutes * 60_000 <= end_ms][-limit:]


def test_extra_bits_of_the_5m_keys():
    assert KB.extra_bits(0.0002, 0.7, 0.03) == (1 << 56) | (1 << 58) | (1 << 60)
    assert KB.extra_bits(-0.0001, 0.4, -0.03) == (1 << 57) | (1 << 59) | (1 << 61)
    assert KB.load_extras(Api5(), "AUSDT", SLOT) == (1 << 56) | (1 << 58) | (1 << 60)


def test_5m_packs_are_complete_and_sorted():
    for variant, coins, keys in ((KB.FIVE, 93, 2219), (KB.FIVE_ALL, 99, 598406)):
        packs = KB.load_packs(variant.packs_file)
        assert len(packs) == coins and sum(len(a) + len(b) for a, b in packs.values()) == keys
        assert all(np.all(np.diff(x) > 0) for pair in packs.values() for x in pair)


def test_5m_bot_sends_a_known_key_and_follows_it_on_5m_candles(monkeypatch):
    api = Api5()
    btc = KB.btc_state(api.klines("BTCUSDT", 5, SLOT, 3100), api.klines("BTCUSDT", 240, SLOT, 300), SLOT, M5)
    k = api.klines("AUSDT", 5, SLOT, 3100)
    codes, fired = KB.situation(k, *[api.klines("AUSDT", m, SLOT, 300) for m in (60, 240, 1440)], btc, M5)
    assert any(fired)
    s = 0 if fired[0] else 1
    pack = [np.array([], np.int64), np.array([], np.int64)]
    pack[s] = np.array([codes[s] | KB.load_extras(api, "AUSDT", SLOT)], np.int64)
    monkeypatch.setattr(KB, "_rsi", lambda c, n=14, real=KB._rsi: np.full(len(c), 60.0 if s == 0 else 40.0) if len(c) == 3100 else real(c, n))
    sent = []
    bot = KB.KeyBot(KB.KeyConfig(enabled=True, take_pct=1.0, stop_pct=1.0, workers=1), Journal(), sent.append, api=api,
                    packs={"AUSDT": tuple(pack)}, variant=KB.FIVE)
    found = bot.run(SLOT)
    assert [x["tf"] for x in found] == [5] and found[0]["tp"] == 1.0 and "5 минут" in sent[0]
    asked = []
    monkeypatch.setattr(api, "klines", lambda sym, m, end, limit=200: asked.append(m) or np.empty((0, 6)))
    bot.book.advance(api, SLOT + M5)
    assert asked == [5]
    assert "63 тейков" not in bot.stats()  # no closed trades yet


def test_removed_coins_are_not_in_lists_or_packs():
    class Book:
        def open(self):
            return [{"s": "NEARUSDT"}, {"s": "ETHUSDT"}]

        def done(self):
            return [{"s": "AKEUSDT"}, {"s": "XRPUSDT"}]

    bot = KB.KeyBot.__new__(KB.KeyBot)
    bot.book = Book()
    assert bot.paper() == ([{"s": "ETHUSDT"}], [{"s": "XRPUSDT"}])
    for variant in (KB.FIVE, KB.FIVE_ALL):
        assert not KB.REMOVED & set(KB.load_packs(variant.packs_file))
