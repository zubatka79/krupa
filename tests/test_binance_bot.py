import json

import pytest

from ai_trader_v2 import binance_public as BP
from ai_trader_v2 import book_bot as BB
from ai_trader_v2 import key_bot as KB
from ai_trader_v2 import telegram_ui as TG
from tests.test_key_bot import Journal

NOW = 1_798_600_000_000


@pytest.fixture(autouse=True)
def all_trades(monkeypatch):
    monkeypatch.setattr(BB.BookBot, "out_since", 0)  # the trades here are old ones


class Reply:
    def __init__(self, body, code=200, headers=None):
        self.body, self.status_code, self.headers = body, code, headers or {}

    def json(self):
        return self.body


class Session:
    """Binance with one good coin, one thin, a share and a contract on its way out."""
    asked = ()

    def get(self, url, params=None, timeout=0):
        self.asked = (*self.asked, url)
        path = url.removeprefix(BP.BASE_URL)
        if path == "/fapi/v1/exchangeInfo":
            row = lambda s, **k: {"symbol": s + "USDT", "baseAsset": s, "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "TRADING", "underlyingType": "COIN", **k}
            return Reply({"symbols": [row("GOOD"), row("THIN"), row("BTC"), row("OUT", status="SETTLING"), row("TSLA", contractType="TRADIFI_PERPETUAL", underlyingType="EQUITY")]})
        if path == "/fapi/v1/ticker/24hr":
            return Reply([{"symbol": "GOODUSDT", "quoteVolume": "5000000", "priceChangePercent": "2"}, {"symbol": "THINUSDT", "quoteVolume": "10", "priceChangePercent": "0"}])
        if path == "/fapi/v1/depth":
            bids = [[str(99.99 - i * 0.05), "3"] for i in range(45)]
            bids[1][1] = "80"
            return Reply({"bids": bids, "asks": [[str(100.01 + i * 0.05), "1"] for i in range(45)]})
        if path == "/fapi/v1/klines":
            step = {"5m": 300_000, "15m": 900_000, "1m": 60_000}[params["interval"]]
            last = params["endTime"] // step * step
            return Reply([[last - step * i, "100", "100.2", "99.8", str(100 + i % 2 * 0.1), "1", 0] for i in range(params["limit"])][::-1])
        raise AssertionError(path)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(BP, "WEIGHT_MIN", 1e9)
    monkeypatch.setattr(BP.BinancePublic, "_next", 0.0)
    monkeypatch.setattr(BP.BinancePublic, "_blocked", 0.0)


def test_it_trades_the_coins_of_binance_by_the_rules_of_miks():
    sent, session = [], Session()
    bot = BB.BinanceBot(KB.KeyConfig(enabled=True, stop_pct=1.5), Journal(), sent.append, api=BP.BinancePublic(session))
    assert bot.run(NOW) == ["GOODUSDT"]
    t = bot.book.open()[0]
    assert t["side"] == 1 and (t["tp"], t["sl"]) == (1.5, 1.5)
    assert "binance.com/en/futures/GOODUSDT" in sent[0] and "bybit" not in sent[0]
    assert all(u.startswith("https://fapi.binance.com/") for u in session.asked)
    same = ("takes", "shelf", "wall", "more", "back", "max_move", "jumpy_too")
    assert all(getattr(BB.BinanceBot, a) == getattr(BB.BookBot, a) for a in same)
    assert "BINANCE" in bot.panel_head() and "Binance" in bot.panel_head() and "Сделка: $2, плечо 15" in bot.money() and bot.most_open() == 200


def test_the_guard_of_bitcoin_is_on_on_the_bots_of_the_book(monkeypatch):
    monkeypatch.setattr(KB, "guard_blocks", lambda close: (True, True))
    run = lambda cls: cls(KB.KeyConfig(enabled=True, stop_pct=1.5), Journal(), [].append, api=BP.BinancePublic(Session())).run(NOW)
    assert run(BB.BinanceBot) == run(BB.BookBot2) == run(BB.BookBot) == []


def test_only_closed_candles():
    k = BP.BinancePublic(Session()).klines("GOODUSDT", 5, NOW, 10)
    assert k[-1, 0] + 300_000 <= NOW and (k[1:, 0] > k[:-1, 0]).all()


def test_it_stops_at_once_when_binance_says_too_many():
    class Angry(Session):
        n = 0

        def get(self, *a, **k):
            self.n += 1
            return Reply({}, 429, {"Retry-After": "30"})

    angry = Angry()
    api = BP.BinancePublic(angry)
    for _ in range(3):
        with pytest.raises(RuntimeError):
            api.prices()
    assert angry.n == 1


def test_its_records_and_its_group_are_its_own():
    assert ("/binance", "binance_chat_id", "key_bot_binance") in TG.KEY_GROUPS
    assert len({v.open for v in (BB.MIKS, BB.MIKS2, BB.BINANCE)}) == 3
    for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
        got = json.loads(KB.PACKS_FILE.with_name(name).read_text())["key_bot_binance"]
        assert (got["take_pct"], got["stop_pct"]) == (1.5, 1.5)
    asked = Session()
    bot = BB.BinanceBot(KB.KeyConfig(enabled=True), Journal(), [].append, api=BP.BinancePublic(asked), linked=lambda: False)
    assert bot.tick(NOW) is False and asked.asked == ()  # nothing is asked before the group is linked


def test_the_record_of_a_coin_outlives_the_list_of_trades():
    j = Journal()
    bot = BB.BinanceBot(KB.KeyConfig(enabled=True, stop_pct=1.5), j, [].append, api=BP.BinancePublic(Session()))
    row = lambda i, s, side, win: {"s": s, "side": side, "tf": 5, "name": "x", "t": NOW + i, "at": NOW + i, "end": NOW + i + 7_200_000, "tp": 1.5, "sl": 1.5, "win": win, "leg": 1.5}
    j.set_kv(bot.book.kv_done, json.dumps([row(1, "AUSDT", 1, 1), row(2, "AUSDT", -1, 1), row(3, "BUSDT", 1, 0)]))
    before = bot.coins()
    assert (before["AUSDT"]["lt"], before["AUSDT"]["st"], before["BUSDT"]["ls"]) == (1, 1, 1)
    bot.settle()
    bot.settle()  # counted once
    assert bot.coins() == before
    assert abs(before["AUSDT"]["usd"] - 2 * 30 * (1.5 - KB.COST_TAKE) / 100) < 1e-3
    j.set_kv(bot.book.kv_done, "[]")  # the old trades fell off the list
    assert bot.coins() == before and abs(bot.deposit() - 400 - sum(c["usd"] for c in before.values())) < 1e-9
    j.set_kv(bot.book.kv_done, json.dumps([row(9, "BUSDT", -1, 1)]))
    assert bot.coins()["BUSDT"]["st"] == 1 and "Закрыто 4: тейк 3, стоп 1" in bot.stats()
    text = bot.coins_list()[1]
    assert text.index("<b>A</b>") < text.index("<b>B</b>") and "сделок 2: тейк 2, стоп 0" in text and "2.0 ч" in text


def test_hundreds_of_coins_come_in_parts_and_have_a_button():
    j = Journal()
    bot = BB.BinanceBot(KB.KeyConfig(enabled=True, stop_pct=1.5), j, [].append, api=BP.BinancePublic(Session()))
    j.set_kv(bot.book.kv_done, json.dumps([{"s": f"C{i}USDT", "side": 1, "tf": 5, "name": "x", "t": NOW, "end": NOW, "tp": 1.5, "sl": 1.5, "win": 1} for i in range(300)]))
    parts = bot.coins_list()
    assert len(parts) > 3 and all(len(p) < 4000 for p in parts) and sum(p.count("🟢") for p in parts) == 300
    ui = TG.VikaTelegramUI.__new__(TG.VikaTelegramUI)
    assert "key_coins" in str(ui._keys_kb(bot))
    assert "key_coins" in str(ui._keys_kb(BB.BookBot(KB.KeyConfig(enabled=True), Journal(), [].append)))


def test_the_top_is_the_coins_that_earned_most_and_not_one_lucky_take():
    j = Journal()
    bot = BB.BinanceBot(KB.KeyConfig(enabled=True, stop_pct=1.5), j, [].append, api=BP.BinancePublic(Session()))
    rows = lambda s, wins, stops: [{"s": s + "USDT", "side": 1, "tf": 5, "name": "x", "t": NOW + i, "end": NOW + i, "tp": 1.5, "sl": 1.5, "win": int(i < wins)} for i in range(wins + stops)]
    j.set_kv(bot.book.kv_done, json.dumps(rows("LUCKY", 1, 0) + rows("GOOD", 6, 1) + rows("BEST", 9, 1) + rows("BAD", 1, 6)))
    top = bot.coins_list()[0]
    assert top.index("BEST") < top.index("GOOD") and "LUCKY" not in top and "BAD" not in top and "в плюсе 9 из 10" in top
    j.set_kv(bot.book.kv_done, json.dumps(rows("LUCKY", 1, 0)))
    assert "Пока рано" in bot.coins_list()[0]


def test_all_the_statistics_since_the_bot_was_switched_on(monkeypatch):
    j, sent = Journal(), []
    bot = BB.BinanceBot(KB.KeyConfig(enabled=True, stop_pct=1.5), j, sent.append, api=BP.BinancePublic(Session()))
    row = lambda i, s, side, win, at: {"s": s, "side": side, "tf": 5, "name": "x", "t": at + i, "at": at + i, "end": at + i + 7_200_000, "tp": 1.5, "sl": 1.5, "win": win, "leg": 1.5}
    old, new = bot.out_since - 40_000_000, bot.out_since + 1000
    j.set_kv(bot.book.kv_done, json.dumps([{**row(1, "OLDUSDT", 1, 1, old), "counted": 1}, row(2, "AUSDT", -1, 0, old), row(3, "AUSDT", 1, 1, new)]))
    dep = bot.deposit()
    head = bot.all_list()[0]
    assert "Монет со сделками: 2" in head and "по тейку: 2" in head and "по стопу: 1" in head and "Шорты: тейк 0, стоп 1" in head
    assert set(bot.coins()) == {"AUSDT"} and bot.coins()["AUSDT"]["ss"] == 0  # the new record knows nothing of the old trades
    monkeypatch.setattr(BB.BookBot, "_look", lambda self, now, fresh=True: [])
    bot.run(NOW); n = len(sent); bot.run(NOW)
    assert sent[0] == head and n == len(sent) == len(bot.all_list())  # by itself once
    j.set_kv(bot.book.kv_done, "[]")
    assert bot.all_list()[0] == head and abs(bot.deposit() - dep) < 1e-9 and bot.thrown() == {}
    ui = TG.VikaTelegramUI.__new__(TG.VikaTelegramUI)
    assert "key_all" in str(ui._keys_kb(bot))
    assert "key_all" not in str(ui._keys_kb(BB.BookBot(KB.KeyConfig(enabled=True), Journal(), [].append)))


def test_the_coins_switched_off_on_bybit_are_free_on_binance():
    class More(Session):
        def get(self, url, params=None, timeout=0):
            got = super().get(url, params, timeout)
            if url.endswith("exchangeInfo"):
                got.body["symbols"] += [{**got.body["symbols"][0], "symbol": s, "baseAsset": s[:-4]} for s in ("FIGHTUSDT", "HAEDALUSDT")]
            if url.endswith("24hr"):
                got.body += [{"symbol": s, "quoteVolume": "5000000", "priceChangePercent": "0"} for s in ("FIGHTUSDT", "HAEDALUSDT")]
            return got
    bot = BB.BinanceBot(KB.KeyConfig(enabled=True, stop_pct=1.5), Journal(), [].append, api=BP.BinancePublic(More()))
    assert sorted(bot.run(NOW)) == ["FIGHTUSDT", "GOODUSDT", "HAEDALUSDT"]
    bot.purge()
    assert len(bot.paper()[0]) == 3
    assert "HAEDALUSDT" in BB.BookBot.banned and "FIGHTUSDT" in BB.BookBot.removed  # as they were on Микс


def test_it_enters_only_when_the_volume_is_not_below_the_usual(monkeypatch):
    class Volume(Session):
        last = 1.0

        def get(self, url, params=None, timeout=0):
            got = super().get(url, params, timeout)
            if url.endswith("klines") and params["interval"] == "1m":
                got.body = [[*x[:5], str(self.last), 0] for x in got.body]
            return got

    def run(cls, last):
        session = Volume()
        session.last = last
        bot = cls(KB.KeyConfig(enabled=True, stop_pct=1.5), Journal(), [].append, api=BP.BinancePublic(session))
        return bot.run(NOW), bot
    got, bot = run(BB.BinanceBot, 0.3)      # five minutes of 0.3 against 1 in an average five
    assert got == ["GOODUSDT"] and bot.book.open()[0]["vol"] == 1.5
    got, bot = run(BB.BinanceBot, 0.1)
    assert got == [] and bot._report()["quiet"] == 1
    assert run(BB.BookBot, 0.1)[0] == [] and run(BB.BookBot, 0.3)[0] == ["GOODUSDT"]
    assert run(BB.BookBot2, 0.1)[0] == ["GOODUSDT"] and "vol" not in run(BB.BookBot2, 0.1)[1].book.open()[0]
    monkeypatch.setattr(KB, "ALWAYS_KEPT", frozenset({"GOODUSDT"}))
    assert run(BB.BookBot, 0.1)[0] == ["GOODUSDT"]  # AXIS keeps its own rules
    assert (BB.BinanceBot.volume_from, BB.BookBot.volume_from, BB.BookBot2.volume_from, BB.BounceBot.volume_from) == (1.0, 1.0, 0.0, 0.0)
    assert "объём" in bot.panel_head() and BB.BookBot._volume(None, "X", NOW) is None
