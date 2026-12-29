"""Paper bot on per-coin keys (information only)."""
import json
import threading
from dataclasses import replace

import numpy as np

from ai_trader_v2 import key_bot as KB
from ai_trader_v2 import telegram_ui as TG

M15 = KB.M15_MS


def limited(v):
    """A bot with the corridor and the open-loss limit: none of the four has them since 2026-12-29, the code still does."""
    return replace(v, rsi_long=60.0, rsi_short=40.0, open_limit=1.5)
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
    assert len(packs) == 107 and sum(len(a) + len(b) for a, b in packs.values()) == 1084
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
    real = KB.btc_allows
    rsi = [50.0]
    monkeypatch.setattr(KB, "btc_allows", lambda *_: real(rsi[0]))
    sent = []
    bot = KB.KeyBot(KB.KeyConfig(enabled=True, workers=1), Journal(), sent.append, api=Api(), packs={"AUSDT": tuple(pack)},
                    variant=replace(KB.STRONG, book_filter=False))
    assert bot.run(SLOT) == [] and "новых сделок нет" in bot.status()  # inside the corridor
    rsi[0] = 40.0 if side > 0 else 60.0
    assert bot.run(SLOT) == []  # Bitcoin is on the other side
    rsi[0] = 60.0 if side > 0 else 40.0
    found = bot.run(SLOT)
    assert [x["s"] for x in found] == ["AUSDT"] and found[0]["side"] == side
    assert found[0]["entry"] == price and found[0]["tp"] == 1.5 and found[0]["sl"] == 1.5
    sent = [x for x in sent if "Биткоин 15 минут" not in x]  # the BTC messages have their own test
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
    assert len(packs) > 108 and sum(len(a) + len(b) for a, b in packs.values()) > 100_000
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
    for variant, coins, keys in ((KB.FIVE, 91, 2212), (KB.FIVE_ALL, 97, 592178)):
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
    monkeypatch.setattr(KB, "btc_allows", lambda *_: (s == 0, s == 1))
    sent = []
    bot = KB.KeyBot(KB.KeyConfig(enabled=True, take_pct=1.0, stop_pct=1.0, workers=1), Journal(), sent.append, api=api,
                    packs={"AUSDT": tuple(pack)}, variant=replace(KB.FIVE, book_filter=False))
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
    bot.book, bot.variant = Book(), KB.STRONG
    assert bot.paper() == ([{"s": "ETHUSDT"}], [{"s": "XRPUSDT"}])
    for variant in (KB.FIVE, KB.FIVE_ALL):
        assert not KB.REMOVED & set(KB.load_packs(variant.packs_file))


def test_5m_bot_takes_nothing_new_while_the_open_trades_are_down_to_the_limit():
    api = Api5()
    price = float(api.klines("AUSDT", 5, SLOT, 3)[-1, 4])

    def bot(variant, entry):
        journal = Journal()
        b = KB.KeyBot(KB.KeyConfig(enabled=True, workers=1), journal, lambda text: None, api=api, packs={}, variant=variant)
        trades = [KB.PB.trade(f"{c}USDT", 1, 5, "k", SLOT - M5, entry, entry * 2, entry / 2) for c in ("A", "B")]
        b.book.add(trades)
        b.book.advance = lambda *a: None
        return b

    down = bot(limited(KB.FIVE), price / 0.984)     # two longs, -1.6% each
    assert down.open_sum(api, SLOT) == -3.2
    assert down.run(SLOT) == [] and "новые не берутся" in down.status()
    small = bot(limited(KB.FIVE_ALL), price / 0.995)  # -0.5% each
    small.run(SLOT)
    assert "новые не берутся" not in small.status()
    assert KB.STRONG.open_limit == KB.ALL.open_limit == KB.FIVE.open_limit == KB.FIVE_ALL.open_limit == 0
    free = bot(KB.FIVE, price / 0.9)  # -20% and nothing stops it
    free.run(SLOT)
    assert not free.held() and "новые не берутся" not in free.status()


def test_a_coin_is_left_alone_for_a_while_after_its_stop():
    asked = []

    class Seen(Api5):
        def klines(self, symbol, minutes, end_ms, limit=200):
            asked.append(symbol)
            return super().klines(symbol, minutes, end_ms, limit)

    pack = (np.array([], np.int64), np.array([], np.int64))
    journal = Journal()
    bot = KB.KeyBot(KB.KeyConfig(enabled=True, workers=1), journal, lambda text: None, api=Seen(),
                    packs={"AUSDT": pack, "BUSDT": pack, "CUSDT": pack},
                    variant=replace(KB.FIVE, freeze_ms=2 * 3_600_000))
    journal.set_kv(KB.FIVE.done, json.dumps([{"side": 1, "tf": 5, "t": 0, "name": "k", **r} for r in [{"s": "AUSDT", "win": 0, "end": SLOT - 3_600_000}, {"s": "BUSDT", "win": 0, "end": SLOT - 2 * 3_600_000},
                                             {"s": "CUSDT", "win": 1, "end": SLOT - M5}]]))
    bot.run(SLOT)
    assert "AUSDT" not in asked and "BUSDT" in asked and "CUSDT" in asked
    assert {v.freeze_ms for v in (KB.STRONG, KB.ALL, KB.ALL_HALF, KB.FIVE, KB.FIVE_ALL, KB.FIVE_HALF, KB.STAKAN, KB.STAKAN2, KB.STAKAN15, KB.STAKAN152)} == {4 * 3_600_000}


def test_deposit_close_all_and_stop_buttons():
    class Prices(Api5):
        def prices(self):
            return {"AUSDT": 101.0, "BUSDT": 99.0}

    journal = Journal()
    bot = KB.KeyBot(KB.KeyConfig(enabled=True), journal, lambda t: None, api=Prices(), packs={}, variant=KB.FIVE)
    start = KB.PB.SINCE_MS + M5
    row = {"side": 1, "tf": 5, "name": "k", "entry": 100.0}
    journal.set_kv(KB.FIVE.done, json.dumps([{**row, "s": "AUSDT", "t": start, "end": start + M5, "win": 1, "tp": 1.0, "sl": 1.0}]))
    assert "Депозит: $401.63" in bot.money()      # 200 $ position, +1% less 0.186%
    bot.book.add([KB.PB.trade(f"{c}USDT", 1, 5, "k", start + 2 * M5, 100.0, 102.0, 98.0) for c in "ABC"])
    ui = TG.VikaTelegramUI.__new__(TG.VikaTelegramUI)
    ui.journal, ui.chat_id, ui.allowed_users, ui.enabled, ui.key_bot_5 = journal, "1", {"1"}, False, bot
    journal.set_kv("keys5_chat_id", "-9")
    sent = []
    ui.send_message = lambda text, **kw: sent.append(text) or True
    ui.edit_message_text = lambda cid, mid, text, **kw: sent.append(text) or True
    ui._answer_callback = lambda *a: None
    press = lambda data, uid=1: ui._handle_keys_chat({"callback_query": {"id": "1", "data": data, "from": {"id": uid},
                                                                          "message": {"chat": {"id": -9}, "message_id": 5}}})
    press("key_close_yes", uid=2)
    assert len(bot.book.open()) == 3                 # not the owner
    press("key_close")
    assert len(bot.book.open()) == 3 and "(3)" in sent[-1]
    press("key_close_yes")
    assert [t["s"] for t in bot.book.open()] == ["CUSDT"] and "Закрыто вручную: 2" in sent[-1]
    closed = bot.book.done()[1:]
    assert [(r["win"], r["manual"]) for r in closed] == [(1, True), (0, True)]
    assert "вручную: 2" in KB.PB.trades_text(bot.book.open(), bot.book.done(), {})[1]
    press("key_stop")
    assert not bot.is_on()


def test_every_bot_puts_10_dollars_at_leverage_20():
    assert {(v.stake, v.leverage) for v in (KB.FIVE, KB.FIVE_ALL, KB.STRONG, KB.ALL)} == {(10, 20)}


def test_open_result_is_shown_in_percent():
    bot = KB.KeyBot(KB.KeyConfig(enabled=True), Journal(), lambda t: None, packs={}, variant=limited(KB.FIVE))
    bot.book.add([KB.PB.trade(f"{c}USDT", 1, 5, "k", KB.PB.SINCE_MS + M5, 100.0, 102.0, 98.0) for c in "AB"])
    assert "По открытым сейчас: -1.50% (новые не берутся с −1.5%)" in bot.money({"AUSDT": 99.5, "BUSDT": 99.0})


def test_limit_holds_until_the_owner_lifts_it():
    sent = []

    class Prices:
        now = 96.0

        def prices(self):
            return {"AUSDT": self.now}

    journal, api = Journal(), Prices()
    bot = KB.KeyBot(KB.KeyConfig(enabled=True), journal, sent.append, packs={}, variant=limited(KB.FIVE), api=api)
    assert not bot._hold(-1.0) and "не включена" in bot.release()
    assert TG._hold_row(bot)[0]["text"].startswith("🟢")
    assert bot._hold(-3.2) and bot._hold(-0.5) and len(sent) == 1 and "красную кнопку" in sent[0]
    assert TG._hold_row(bot)[0]["text"].startswith("🔴")
    journal.set_kv(KB.FIVE.open, json.dumps([{"s": "AUSDT", "side": 1, "tf": 5, "t": SLOT, "name": "k", "entry": 100.0, "tp": 101.0, "sl": 99.0}]))
    assert "Пока не снимаю" in bot.release() and bot.held()
    api.now = 100.0
    assert "Защита снята" in bot.release() and not bot.held()
    free = KB.KeyBot(KB.KeyConfig(enabled=True), journal, sent.append, packs={}, variant=KB.FIVE, api=api)
    journal.set_kv(KB.FIVE.on + "_held", "1")  # left from the days of the limit
    assert not free.held() and TG._hold_row(free) == []


def test_5m_trade_list_says_it_looks_every_5_minutes():
    assert "каждые 5 минут" in KB.PB.trades_text([], [], {}, KB.FIVE.tf)[0]
    assert "каждые 15 минут" in KB.PB.trades_text([], [], {})[0]


def _btc15(closes):
    c = np.array(closes, float)
    return np.column_stack([np.arange(len(c)) * M15, c, c + 1, c - 1, c, np.ones(len(c))])


def test_btc_messages_on_side_change_and_once_per_candle():
    sent = []
    bot = KB.KeyBot(KB.KeyConfig(enabled=True), Journal(), sent.append, packs={})
    down = list(np.linspace(1000, 800, 100))
    bot._watch_btc(_btc15(down))
    bot._watch_btc(_btc15(down))
    assert len(sent) == 1 and "Включены шорты" in sent[0]
    bot._watch_btc(_btc15(down + [820]))
    assert len(sent) == 2 and "выше 30" in sent[1]
    bot._watch_btc(_btc15(down + [820, 1100]))
    assert "Включены лонги" in sent[2]


def test_bull_divergence_lower_bottom_higher_rsi():
    closes = list(np.linspace(1000, 990, 80)) + list(np.linspace(988, 880, 12)) + list(np.linspace(886, 920, 12)) \
        + list(np.linspace(915, 875, 16)) + [885, 895]
    k = _btc15(closes)
    assert KB.bull_divergence(k[:, 3], KB._rsi(k[:, 4]))
    assert not KB.bull_divergence(k[:-1, 3], KB._rsi(k[:-1, 4]))


def test_full_trade_list_has_every_closed_trade_in_parts_that_fit():
    done = [{"s": f"C{i}USDT", "side": -1, "tf": 5, "t": 0, "end": 1_798_400_000_000 + i * 60_000, "win": 1, "tp": 1.0, "sl": 1.0}
            for i in range(300)]
    texts = KB.PB.trades_text([], done, {}, 5, True)
    body = "\n".join(texts[1:])
    assert len(texts) > 2 and all(len(x) <= KB.PB.PART for x in texts[1:]) and "и ещё" not in body
    assert body.count("✅") == 300
    assert "и ещё 260" in KB.PB.trades_text([], done, {}, 5)[1]


def test_every_bot_takes_the_corridor_from_15m_bitcoin():
    asked = []

    class Seen(Api5):
        def klines(self, symbol, minutes, end_ms, limit=200):
            asked.append((symbol, minutes))
            return super().klines(symbol, minutes, end_ms, limit)

    for variant in (KB.STRONG, KB.ALL, KB.FIVE, KB.FIVE_ALL):
        asked.clear()
        journal, api = Journal(), Seen()
        bot = KB.KeyBot(KB.KeyConfig(enabled=True, workers=1), journal, lambda text: None, api=api, packs={}, variant=variant)
        bot.run(SLOT)
        k15 = api.klines("BTCUSDT", 15, SLOT, 3100)
        assert ("BTCUSDT", 15) in asked and ("BTCUSDT", 30) not in asked
        assert json.loads(journal.kv[variant.report])["rsi"] == float(KB._rsi(k15[:, 4])[-1])


def test_all_four_bots_have_no_corridor_but_keep_the_guard():
    for v in (KB.STRONG, KB.ALL, KB.FIVE, KB.FIVE_ALL):
        assert (v.rsi_tf, v.rsi_long, v.rsi_short, v.guard, v.ban_stopped) == (15, 0.0, 100.0, True, True)
        assert KB.btc_allows(50, v.rsi_long, v.rsi_short) == (True, True) and not KB.first_candle(62, 55, v)
    assert "лонги и шорты" in KB.btc_words(50, KB.FIVE_ALL)
    assert "только лонги" in KB.btc_words(30, KB.FIVE_ALL, (False, True))
    assert KB.btc_allows(58, 60, 40) == (False, False) and KB.btc_allows(39, 60, 40) == (False, True)
    fall = np.linspace(1000, 900, 100)
    assert KB.guard_blocks(fall) == (False, True) and KB.guard_blocks(fall[::-1]) == (True, False)
    assert KB.guard_blocks(np.r_[fall, 900 + np.tile([1.0, 0.0], 20)]) == (False, False)  # the bottom is long gone
    assert "шорты остановлены" in KB.btc_words(30, KB.FIVE_ALL, (False, True))
    assert "за 15 минут" in KB.btc_words(30, KB.FIVE_ALL)


def test_five_weak_trades_10_dollars_with_leverage_20():
    journal = Journal()
    bot = KB.KeyBot(KB.KeyConfig(enabled=True), journal, lambda t: None, packs={}, variant=KB.FIVE_ALL)
    assert bot.most_open() == 40 and bot.deposit() == 400 and "Сделка: $10, плечо 20" in bot.money()
    won = {"s": "AUSDT", "side": 1, "tf": 5, "t": SLOT, "end": SLOT + 1, "win": True, "tp": 1.0, "sl": 1.0,
           "name": "k", "entry": 100.0}
    journal.set_kv(KB.FIVE_ALL.done, json.dumps([won]))
    assert abs(bot.deposit() - (400 + 200 * (1 - 0.186) / 100)) < 1e-9


def test_state_line_says_working_or_paused():
    journal = Journal()
    bot = KB.KeyBot(KB.KeyConfig(enabled=True), journal, lambda t: None, packs={}, variant=limited(KB.FIVE_ALL))
    assert "ЖДЁТ" in bot.state_line()
    say = lambda rsi, stop=(False, False): journal.set_kv(KB.FIVE_ALL.report, json.dumps({"rsi": rsi, "stop": stop}))
    say(55)
    assert "ПАУЗА" in bot.state_line() and "выше 60" in bot.state_line()
    say(65)
    assert "РАБОТАЕТ" in bot.state_line() and "лонги" in bot.state_line()
    say(35, (False, True))
    assert "ПАУЗА" in bot.state_line() and "на дне" in bot.state_line()
    bot.set_on(False)
    assert "ВЫКЛЮЧЕН" in bot.state_line()


def test_divergence_says_its_direction_and_each_candle_once():
    closes = list(np.linspace(1000, 990, 80)) + list(np.linspace(988, 880, 12)) + list(np.linspace(886, 920, 12)) \
        + list(np.linspace(915, 875, 16)) + [885, 895]
    k = _btc15(closes)
    mirrored = k.copy()
    mirrored[:, 2], mirrored[:, 3], mirrored[:, 4] = 2000 - k[:, 3], 2000 - k[:, 2], 2000 - k[:, 4]
    assert ["ЛОНГ" in x for x in KB.divergences(k, "1 час")] == [True]
    assert ["ШОРТ" in x for x in KB.divergences(mirrored, "4 часа")] == [True]

    class Higher:
        def klines(self, symbol, minutes, end_ms, limit=200):
            out = k.copy()
            out[:, 0] = end_ms - minutes * 60_000 * np.arange(len(k), 0, -1)
            return out

    sent = []
    bot = KB.KeyBot(KB.KeyConfig(enabled=True), Journal(), sent.append, packs={}, variant=KB.FIVE_ALL)
    slot = 1_798_416_000_000
    flat = _btc15([900] * 120)
    bot._watch_btc(flat, api=Higher(), slot=slot)
    assert "1 час" in sent[-1] and "4 часа" in sent[-1]
    later = flat.copy()
    later[:, 0] += 900_000
    sent.clear()
    bot._watch_btc(later, api=Higher(), slot=slot)
    assert not any("Дивергенция" in x for x in sent)


def test_five_minute_bots_wait_for_the_second_candle(monkeypatch):
    assert [v.confirm for v in (KB.STRONG, KB.ALL, KB.FIVE, KB.FIVE_ALL)] == [1, 1, 2, 2]
    five = limited(KB.FIVE)
    assert KB.first_candle(62, 55, five) and not KB.first_candle(62, 61, five) and not KB.first_candle(38, 45, limited(KB.ALL))
    for line, waits in (([50.0, 55.0, 62.0], True), ([50.0, 61.0, 62.0], False), ([50.0, 45.0, 38.0], True)):
        journal, sent = Journal(), []
        bot = KB.KeyBot(KB.KeyConfig(enabled=True, workers=1), journal, sent.append, api=Api5(), packs={}, variant=five)
        real = KB._rsi
        monkeypatch.setattr(KB, "_rsi", lambda c, n=14: np.r_[real(c, n)[:-3], line] if n == 14 else real(c, n))
        bot.run(SLOT)
        monkeypatch.setattr(KB, "_rsi", real)
        assert ("ждёт вторую" in bot.state_line()) is waits and ("ждём вторую" in bot.status()) is waits


def test_dropped_trade_is_out_of_statistics_only_for_its_bot():
    rows = [{"s": "TAOUSDT", "side": 1, "end": 1798485300000, "win": 0},
            {"s": "TAOUSDT", "side": 1, "end": 1798486200000, "win": 0}]

    class Book:
        def open(self):
            return []

        def done(self):
            return list(rows)

    for variant, left in ((replace(KB.STRONG, done="key_bot_done_strong_v2"), rows[1:]), (KB.ALL, rows)):
        bot = KB.KeyBot.__new__(KB.KeyBot)
        bot.variant, bot.book = variant, Book()
        assert bot.paper()[1] == left


def test_5m_bot_tells_both_off_only_when_it_lasts_two_candles():
    sent = []
    bot = KB.KeyBot(KB.KeyConfig(enabled=True), Journal(), sent.append, packs={}, variant=KB.FIVE)
    down = list(np.linspace(1000, 800, 100))
    bot._watch_btc(_btc15(down), allow=(False, True))
    bot._watch_btc(_btc15(down + [801]), allow=(False, False))
    assert not any("бот ждёт" in x for x in sent)
    bot._watch_btc(_btc15(down + [801, 802]), allow=(False, False))
    assert "бот ждёт" in sent[-1]


def test_15m_weak_bot_statistics_count_from_the_restart_on():
    old = replace(KB.ALL, since=1_798_506_481_000)
    rows = [{"s": "AUSDT", "t": old.since - M15, "win": 0}, {"s": "BUSDT", "t": old.since, "win": 1}]

    class Book:
        def open(self):
            return list(rows)

        def done(self):
            return list(rows)

    for variant, done in ((old, rows[1:]), (KB.STRONG, rows)):
        bot = KB.KeyBot.__new__(KB.KeyBot)
        bot.variant, bot.book = variant, Book()
        assert bot.paper() == (rows, done)


def test_every_stop_since_the_launch_is_listed_with_its_entry_time():
    journal = Journal()
    row = {"s": "XMRUSDT", "side": 1, "tf": 5, "t": 1_798_503_300_000, "end": 1_798_511_100_000, "win": 0}
    journal.set_kv("key53_done", json.dumps([row, {**row, "s": "AUSDT", "win": 1}]))
    journal.set_kv("key53_done_v4", json.dumps([row, {**row, "s": "JUPUSDT", "manual": True}, {**row, "s": "HUSDT", "t": row["t"] + 300_000}]))
    bot = KB.KeyBot(KB.KeyConfig(enabled=True), journal, lambda t: None, packs={},
                    variant=replace(KB.FIVE_ALL, done="key53_done_v4", all_done=("key53_done", "key53_done_v4")))
    text = "\n".join(bot.stops_text())
    assert "С ЗАПУСКА: 3" in text and "по стопу: 2" in text and "❌ XMR лонг · вход 29.12 01:15 · стоп 29.12 03:25" in text
    assert "✅ A лонг" in text and "· тейк" in text and "JUP" not in text


def test_a_key_that_ended_in_a_stop_is_not_used_again_on_any_coin():
    journal = Journal()
    bot = KB.KeyBot(KB.KeyConfig(enabled=True), journal, [].append, variant=KB.FIVE_ALL)
    base = {"s": "AUSDT", "tf": 5, "t": SLOT, "end": SLOT + M5}
    journal.set_kv(KB.FIVE_ALL.done, KB.json.dumps([dict(base, side=1, win=0, key=5), dict(base, side=-1, win=1, key=6),
                                                    dict(base, side=1, win=0, key=7, manual=True), dict(base, side=1, win=0)]))
    assert bot.ban_stopped() == {(1, 5)}
    journal.set_kv(KB.FIVE_ALL.done, "[]")
    assert bot.ban_stopped() == {(1, 5)}
    assert KB.KeyBot(KB.KeyConfig(), journal, [].append, variant=KB.FIVE).ban_stopped() == set()


def test_15m_weak_bot_throws_out_the_key_and_tells_the_stop_apart():
    from dataclasses import replace

    assert not any(v.hide_stops for v in (KB.ALL, KB.ALL_HALF))  # owner, 2026-12-29 19:55
    journal = Journal()
    bot = KB.KeyBot(KB.KeyConfig(enabled=True), journal, [].append, variant=replace(KB.ALL, hide_stops=True))  # no bot hides stops now
    t = 1_798_506_481_000
    base = {"s": "AUSDT", "side": 1, "tf": 15, "t": t, "end": t + M15, "tp": 1.0, "sl": 1.0}
    journal.set_kv(KB.ALL.done, KB.json.dumps([dict(base, win=0, key=5), dict(base, s="BUSDT", win=1, key=6)]))
    assert bot.ban_stopped() == {(1, 5)}
    assert [r["s"] for r in bot.paper()[1]] == ["BUSDT"]
    text = bot.money()
    assert "Стопов убрано из статистики: 1, на −$2.50" in text and "С ними депозит: $399.13" in text
    told = "".join(bot.banned_text())
    assert "ВЫКИНУТО КЛЮЧЕЙ: 1" in told and "1) A лонг · стоп" in told and "RSI 20, стохастик 20" in told
    assert "A: стопов 1, тейков 0" in told and "B: стопов" not in told
    journal.set_kv(KB.ALL.done, "[]")  # the record stays when the statistics are cleared
    assert "A: стопов 1" in "".join(bot.banned_text())
    assert "1) A лонг" in "".join(bot.banned_text())


def test_the_short_take_bot_is_15_weak_with_its_own_group_and_records():
    a, h = KB.ALL, KB.ALL_HALF
    assert (h.packs_file, h.tf, h.stake, h.leverage, h.guard, h.ban_stopped, h.hide_stops, h.freeze_ms, h.open_limit, h.rsi_long) == \
           (a.packs_file, a.tf, a.stake, a.leverage, a.guard, a.ban_stopped, a.hide_stops, a.freeze_ms, a.open_limit, a.rsi_long)
    assert not {h.on, h.slot, h.open, h.done, h.report, h.error} & {a.on, a.slot, a.open, a.done, a.report, a.error} and h.since == 0
    assert ("/klyuchi05", "keys05_chat_id", "key_bot_half") in TG.KEY_GROUPS
    for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
        cfg = json.loads((KB.PACKS_FILE.with_name(name)).read_text())["key_bot_half"]
        assert (cfg["take_pct"], cfg["stop_pct"], cfg["enabled"]) == (0.5, 1.5, True)


def test_the_5m_short_take_bot_is_5_weak_with_its_own_group_and_records():
    a, h = KB.FIVE_ALL, KB.FIVE_HALF
    same = lambda v: (v.packs_file, v.tf, v.confirm, v.stake, v.leverage, v.guard, v.ban_stopped, v.hide_stops, v.freeze_ms, v.open_limit, v.rsi_long)
    assert same(h) == same(a)
    own = lambda v: {v.on, v.slot, v.open, v.done, v.report, v.error}
    assert not own(h) & (own(a) | own(KB.ALL_HALF)) and h.all_done == (h.done,)
    assert ("/klyuchi505", "keys505_chat_id", "key_bot_5_half") in TG.KEY_GROUPS
    for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
        cfg = json.loads((KB.PACKS_FILE.with_name(name)).read_text())["key_bot_5_half"]
        assert (cfg["take_pct"], cfg["stop_pct"], cfg["enabled"]) == (0.5, 1.0, True)


def test_the_order_book_leans_to_the_side_with_more_money_near_the_price():
    class Api:
        def __init__(self, buy, sell):
            self.got = {"b": [["99.9", str(buy)], ["90", "1000"]], "a": [["100.1", str(sell)], ["110", "1000"]]}

        def get(self, path, **params):
            assert path == "/v5/market/orderbook"
            return self.got

    assert KB.book_lean(Api(3, 1), "X")[0] > 0.4 and KB.book_lean(Api(1, 3), "X")[0] < -0.4   # far orders do not count
    assert KB.book_lean(Api(1, 1), "X")[1] == 100.0
    class Book:
        def get(self, path, **params):
            return {"b": [[str(99.9 - n * 0.01), "1"] for n in range(20)], "a": [[str(100.1 + n * 0.01), "30" if n == 5 else "1"] for n in range(20)]}

    over, under = KB.book_lean(Book(), "X")[2]   # one big sell order above the price: in the way of a long only
    assert over >= KB.WALL_TIMES > under
    assert KB.STAKAN.book_filter and KB.FIVE_HALF.book_filter and ("/stakan", "stakan_chat_id", "key_bot_stakan") in TG.KEY_GROUPS
    assert (KB.STAKAN.packs_file, KB.STAKAN.tf) == (KB.FIVE_ALL.packs_file, 5) and KB.STAKAN.open != KB.FIVE_HALF.open


def test_the_second_order_book_bot_differs_only_by_the_stop_and_its_records():
    a, b = KB.STAKAN, KB.STAKAN2
    assert (a.packs_file, a.tf, a.book_filter) == (b.packs_file, b.tf, b.book_filter) and a.open != b.open and a.done != b.done
    assert ("/stakan2", "stakan2_chat_id", "key_bot_stakan2") in TG.KEY_GROUPS
    for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
        cfg = json.loads((KB.PACKS_FILE.with_name(name)).read_text())["key_bot_stakan2"]
        assert (cfg["take_pct"], cfg["stop_pct"], cfg["enabled"]) == (0.5, 0.5, True)


def test_the_15m_order_book_bot_is_15_weak_with_the_book():
    a, b = KB.ALL_HALF, KB.STAKAN15
    assert (a.packs_file, a.tf, a.guard) == (b.packs_file, b.tf, b.guard) and b.book_filter and a.open != b.open and a.done != b.done
    assert ("/stakan15", "stakan15_chat_id", "key_bot_stakan15") in TG.KEY_GROUPS
    for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
        cfg = json.loads((KB.PACKS_FILE.with_name(name)).read_text())["key_bot_stakan15"]
        assert (cfg["take_pct"], cfg["stop_pct"], cfg["enabled"]) == (0.5, 1.0, True)


def test_the_second_15m_order_book_bot_differs_only_by_the_stop_and_its_records():
    a, b = KB.STAKAN15, KB.STAKAN152
    assert (a.packs_file, a.tf, a.book_filter) == (b.packs_file, b.tf, b.book_filter) and a.open != b.open and a.done != b.done
    assert ("/stakan152", "stakan152_chat_id", "key_bot_stakan152") in TG.KEY_GROUPS
    for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
        cfg = json.loads((KB.PACKS_FILE.with_name(name)).read_text())["key_bot_stakan152"]
        assert (cfg["take_pct"], cfg["stop_pct"], cfg["enabled"]) == (0.5, 0.5, True)


def test_the_book_totals_split_the_trades_by_the_size_of_the_wall():
    class Rows:
        def __init__(self, rows):
            self.rows = rows

        def done(self):
            return self.rows

        def open(self):
            return []

    bot = KB.KeyBot.__new__(KB.KeyBot)
    bot.book = Rows([{"wall": 1.5, "win": 1}])
    bot.skipped = Rows([{"wall": 2.0, "win": 0}, {"wall": 4.9, "win": 1}, {"wall": 12.0, "win": 0}])
    bot.queue = lambda: []
    text = bot.book_line()
    for line in ("меньше 2 раз: тейк 1, стоп 0", "от 2 до 3 раз: тейк 0, стоп 1", "от 3 до 5 раз: тейк 1, стоп 0", "5 раз и больше: тейк 0, стоп 1"):
        assert line in text


def test_a_signal_turned_down_by_the_book_waits_and_enters_when_the_way_is_clear():
    class Journal:
        def __init__(self):
            self.kv = {}

        def get_kv(self, k, d=None):
            return self.kv.get(k, d)

        def set_kv(self, k, v):
            self.kv[k] = v

    class Api:
        buy, price = 1, 100.0

        def get(self, path, **params):
            far = [[str(self.price * 0.9), "0.5"]] * 4   # small orders out of reach, so that the one below is a wall
            return {"b": [[str(self.price - 0.01), str(self.buy)]] + far, "a": [[str(self.price + 0.01), "1"]] + [[str(self.price * 1.1), "0.5"]] * 4}

    cfg = KB.KeyConfig.from_cfg({"enabled": True, "take_pct": 0.5, "stop_pct": 1.0})
    bot = KB.KeyBot(cfg, Journal(), send_fn=lambda t: None, variant=KB.STAKAN)
    wait = lambda sym: {**KB.PB.trade(sym, 1, 5, "k", 600_000, 100.0, 100.5, 99.0, key=7, ob=-0.1, wall=3.0, skip=True), "until": 600_000 + KB.QUEUE_MS}
    bot._queue_change(add=[wait("AUSDT")])
    api = Api()
    assert bot.look_queue(610_000, api) == [] and len(bot.queue()) == 1   # as much to buy as to sell: still waiting
    api.buy = 3   # the way is clear and a wall stands behind
    got = bot.look_queue(620_000, api)
    assert [t["s"] for t in got] == ["AUSDT"] and got[0]["waited"] == 20 and not bot.queue() and len(bot.book.open()) == 1
    bot._queue_change(add=[wait("BUSDT"), wait("CUSDT")])
    api.price = 101.1   # gone by more than 1%
    assert bot.look_queue(630_000, api) == [] and not bot.queue() and len(bot.skipped.open()) == 2
    bot._queue_change(add=[wait("EUSDT")])
    api.price = 99.2    # fell 0.8%: waits, and is not bought while it is at the bottom
    assert bot.look_queue(640_000, api) == [] and bot.queue()[0]["worst"] < 99.3
    api.price = 99.45   # back by more than 0.2% from the bottom
    got = bot.look_queue(650_000, api)
    assert [t["s"] for t in got] == ["EUSDT"] and abs(got[0]["entry"] - 99.45) < 1e-6 and "worst" not in got[0]
    bot._queue_change(add=[wait("DUSDT")])
    api.price = 100.0
    assert bot.look_queue(600_000 + KB.QUEUE_MS, api) == [] and not bot.queue() and len(bot.skipped.open()) == 3   # waited too long


def test_the_book_wants_a_clear_way_ahead_and_a_wall_behind():
    assert not KB.book_blocks(1, 0.2, (1.0, 3.0)) and not KB.book_blocks(-1, -0.2, (3.0, 1.0)) and KB.book_blocks(1, 0.2, (1.0, 1.9))
    assert KB.book_blocks(1, 0.2, (1.0, 1.5)) and KB.book_blocks(-1, -0.2, (1.5, 1.0))   # nothing to push off
    assert KB.book_blocks(1, 0.2, (3.0, 3.0)) and KB.book_blocks(1, -0.2, (1.0, 3.0))


def test_after_waiting_the_take_goes_to_the_next_wall_or_the_first_take_whichever_is_nearer():
    class Journal:
        def __init__(self):
            self.kv = {}

        def get_kv(self, k, d=None):
            return self.kv.get(k, d)

        def set_kv(self, k, v):
            self.kv[k] = v

    class Api:
        def __init__(self, wall):
            self.wall = wall   # the price of a big sell order further up

        def get(self, path, **params):
            bids = [["99.29", "9"]] + [["89", "0.5"]] * 4
            asks = [["99.31", "1"]] + [["109", "0.5"]] * 4 + ([[str(self.wall), "9"]] if self.wall else [])
            return {"b": bids, "a": asks}

    cfg = KB.KeyConfig.from_cfg({"enabled": True, "take_pct": 0.5, "stop_pct": 1.0})
    for wall, take in ((None, 1.208), (100.1, 0.806), (101.0, 1.208)):   # entry 99.30, the first take 100.50
        bot = KB.KeyBot(cfg, Journal(), send_fn=lambda t: None, variant=KB.STAKAN)
        row = {**KB.PB.trade("AUSDT", 1, 5, "k", 600_000, 100.0, 100.5, 99.0, key=7, ob=-0.1, wall=3.0, skip=True),
               "until": 600_000 + KB.QUEUE_MS, "worst": 99.0}
        bot._queue_change(add=[row])
        got = bot.look_queue(610_000, Api(wall))
        assert got and abs(got[0]["tp"] - take) < 0.002, (wall, got)


def test_the_15m_bots_wait_45_minutes_in_the_queue_and_the_5m_bots_25():
    for variant in (KB.STRONG, KB.ALL, KB.ALL_HALF, KB.FIVE, KB.FIVE_ALL, KB.FIVE_HALF, KB.STAKAN, KB.STAKAN2, KB.STAKAN15, KB.STAKAN152):
        bot = KB.KeyBot(KB.KeyConfig(), Journal(), [].append, variant=variant)
        assert bot.queue_ms() == (45 if variant.tf == 15 else 25) * 60_000 and variant.book_filter and variant.done.endswith("_done_r3")
