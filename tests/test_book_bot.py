import json

import numpy as np

from ai_trader_v2 import book_bot as BB
from ai_trader_v2 import key_bot as KB
from ai_trader_v2 import telegram_ui as TG
from tests.test_key_bot import Journal

M15 = 900_000


def book(shelf=50.0, wall_at=None, depth=2.0):
    """Price 100; bids heavier than asks, one big bid just under the price."""
    bids = [(99.99 - i * 0.05, 2.0) for i in range(int(depth / 0.05) + 1)]
    asks = [(100.01 + i * 0.05, 1.0) for i in range(int(depth / 0.05) + 1)]
    bids[1] = (bids[1][0], shelf)
    if wall_at:
        asks.append((100.0 + wall_at, 50.0))
    return bids, asks


class Api:
    def symbols(self):
        return ["AUSDT", "BUSDT"]

    def turnovers(self):
        return {"AUSDT": 2e6, "BUSDT": 10.0}

    def day_changes(self):
        return {"AUSDT": 1.0}

    def get(self, path, **p):
        bids, asks = book()
        return {"b": bids, "a": asks}

    def klines(self, symbol, minutes, end, limit=200):
        t = end - 200 * M15
        if symbol != "BTCUSDT":  # a calm coin: short shadows
            return np.array([[t + i * M15, 100, 100.4, 99.6, 100, 1] for i in range(limit)], dtype=float)
        return np.array([[t + i * M15, 100, 101, 99, 100 + (i % 2), 1] for i in range(200)], dtype=float)


def test_each_take_needs_its_own_clear_way_and_a_shelf_behind():
    side, mid, lean = BB.judge(book(), 1.5)
    assert side == 1 and abs(mid - 100) < 0.01 and lean > 0
    mirrored = tuple([(200 - p, q) for p, q in rows] for rows in (book()[1], book()[0]))
    assert BB.judge(mirrored, 1.5)[0] == -1
    assert [BB.judge(book(wall_at=0.8), t) is not None for t in (0.5, 1.0, 1.5)] == [True, False, False]
    assert [BB.judge(book(wall_at=1.2), t) is not None for t in (0.5, 1.0, 1.5)] == [True, True, False]
    assert [BB.judge(book(depth=1.2), t) is not None for t in (0.5, 1.0, 1.5)] == [True, True, False]  # the way is not seen
    assert BB.judge(book(shelf=2.0), 0.5) is None     # no shelf behind


def test_miks_does_not_enter_when_the_way_to_one_and_a_half_is_walled():
    class Walled(Api):
        def get(self, path, **p):
            bids, asks = book(wall_at=1.2, depth=2.0)
            return {"b": bids, "a": asks}

    bot = BB.BookBot(KB.KeyConfig(enabled=True, stop_pct=1.5), Journal(), [].append, api=Walled())
    assert bot.takes == (1.5,) and bot.run(1_798_600_000_000) == [] and bot.book.open() == []


def test_miks_has_one_account_and_drops_the_removed_ones(monkeypatch):
    monkeypatch.setattr(BB.BookBot, "out_since", 0)  # the trades here are old ones
    journal, sent = Journal(), []
    cfg = KB.KeyConfig(enabled=True, stop_pct=1.5)
    bot = BB.BookBot(cfg, journal, sent.append, api=Api())
    now = 1_798_600_000_000
    assert bot.run(now) == ["AUSDT"] and "AUSDT" in sent[0]
    open_ = bot.book.open()
    assert [(t["tp"], t["sl"], t["leg"]) for t in open_] == [(1.5, 1.5, 1.5)]
    assert bot.run(now + 1000) == [] and bot.coins_open() == 1
    journal.set_kv(bot.variant.done, json.dumps([dict(open_[0], tp=0.5, leg=0.5, win=1, end=now + 1), dict(open_[0], win=0, end=now + 1)]))
    journal.set_kv(BB.ONE_TAKE, "")
    bot.drop_legs()
    assert [(take, len(rows)) for take, rows, _o, _d in bot._legs()] == [(1.5, 1)] and [t["leg"] for t in bot.book.done()] == [1.5]
    assert journal.get_kv(bot.variant.done + "_before_one_take")  # the old lists are kept
    assert "Тейк 1,5%" in bot.stats() and "стоп 1" in bot.stats() and "старт $400" in bot.money() and "10% депозита, плечо 15" in bot.money() and bot.most_open() > 1000
    assert "стаканов 1" in bot.status() and "МИКС" in bot.panel_head()
    assert ("/miks", "miks_chat_id", "key_bot_miks") in TG.KEY_GROUPS
    for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
        assert json.loads(KB.PACKS_FILE.with_name(name).read_text())["key_bot_miks"]["stop_pct"] == 1.5


def test_miks_leaves_banana_out_of_entries_and_statistics(monkeypatch):
    monkeypatch.setattr(BB.BookBot, "out_since", 0)  # the trades here are old ones
    class Banana(Api):
        def symbols(self):
            return ["AUSDT", "BANANAUSDT"]

        def turnovers(self):
            return {"AUSDT": 2e6, "BANANAUSDT": 2e6}

    journal = Journal()
    bot = BB.BookBot(KB.KeyConfig(enabled=True, stop_pct=1.5), journal, [].append, api=Banana())
    assert bot.run(1_798_600_000_000) == ["AUSDT"]
    row = dict(bot.book.open()[0], win=0, end=1_798_600_100_000)
    journal.set_kv(bot.variant.done, json.dumps([row, dict(row, s="BANANAUSDT")]))
    assert [t["s"] for t in bot.paper()[1]] == ["AUSDT"]
    bot.purge()
    assert [t["s"] for t in bot.book.done()] == ["AUSDT"] and [t["s"] for t in bot.book.open()] == ["AUSDT"]


def closed(sym, results, at, **k):
    """Closed trades of a coin, the oldest first: 1 is a take, 0 a stop."""
    return [{"s": sym, "side": 1, "tf": 5, "t": at + i, "name": "k", "win": w, "leg": 1.5, "tp": 1.5, "sl": 1.5, "next": 0,
             "entry": 100.0, "exit": 98.5, "take": 101.5, "stop": 98.5, "end": at + i, **k} for i, w in enumerate(results)]


def test_no_ban_after_a_stop_and_more_than_40_percent_of_stops_throw_the_coin_out():
    from ai_trader_v2 import binance_public as BP
    from tests.test_binance_bot import Session
    cfg, now, at = KB.KeyConfig(enabled=True, stop_pct=1.5), BB.BookBot.out_since + 9_000_000, BB.BookBot.out_since + 1

    class Coins(Api):
        def symbols(self):
            return ["AUSDT", "AXISUSDT"]

    def run(cls, rows):
        journal, sent = Journal(), []
        bot = cls(cfg, journal, sent.append, api=Coins())
        journal.set_kv(BB.RECOUNT_DONE, "1")
        journal.set_kv(bot.variant.done, json.dumps(rows))
        return "AUSDT" in bot.run(now), bot, sent

    for cls in (BB.BookBot,):
        stays = lambda results, start=at: run(cls, closed("AUSDT", results, start))[0]
        assert stays([0]) and stays([0] * 4)                       # at once after a stop; the first ones say nothing yet
        assert not stays([0] * 5)                                  # five are over 40% of ten whatever comes next
        assert stays([0] * 4 + [1] * 6) and not stays([0] * 5 + [1] * 6)   # exactly 40% stays, 45% goes
        assert stays([1] * 25 + [0] * 5)                           # a good coin with one bad day stays
        assert not stays([0] * 9 + [1] * 13) and stays([0] * 8 + [1] * 14)  # all the trades count, not the last ten
        assert stays([0] * 9, at - 1000)                           # trades of the old rules do not
        ok, bot, sent = run(cls, closed("AUSDT", [1, 0, 1, 1, 0, 1, 0, 0, 0, 1], at) + closed("AXISUSDT", [0] * 10, at))
        assert not ok and "AXISUSDT" in {t["s"] for t in bot.book.open()}
        assert "Выкинуты" in sent[0] and "стопов 5, сделок 10" in sent[0]
        assert "Выкинуты (стопов больше 40%): 1 (A)" in bot.status() and len(bot.book.done()) == 20      # the statistics stay
        sent.clear()
        assert list(bot.throw_out(now + 1)) == ["AUSDT"] and sent == []                                  # told once
    stays = lambda results: run(BB.BookBot2, closed("AUSDT", results, at))[0]
    assert stays([0] * 3) and stays([0] * 3 + [1] * 7) and stays([0] * 6 + [1] * 14)      # Микс 2, take 1%: 30% stays
    assert not stays([0] * 4) and not stays([0] * 4 + [1] * 8) and not stays([0] * 7 + [1] * 13)
    assert run(BB.BookBot2, closed("AXISUSDT", [0] * 10, at))[1].thrown() == {}
    for cls in (BB.BookBot, BB.BookBot2, BB.BinanceBot):                                     # just under the zero of its take and stop
        up, down = cls.takes[0] - KB.COST_TAKE, 1.5 + KB.COST_OTHER
        assert 0 < up / (up + down) - cls.OUT_SHARE < 0.05
    sent = []
    bot = BB.BinanceBot(cfg, Journal(), sent.append, api=BP.BinancePublic(Session()))
    bot.journal.set_kv(bot.variant.done, json.dumps(closed("GOODUSDT", [0] * 6, at)))
    assert "стопов больше 40%" in bot.panel_head()
    assert list(bot.throw_out(now)) == ["GOODUSDT"] and bot.coins()["GOODUSDT"]["ls"] == 6 and "binance.com" in sent[0]


def test_jumpy_coins_are_left_out_and_axis_is_kept():
    calm = [[0, 100, 100.4, 99.6, 100, 1]] * 96
    wild = [[0, 100, 102, 99.5, 100, 1]] * KB.JUMPY_COUNT + calm
    assert KB.jumpy(wild) and not KB.jumpy(calm) and not KB.jumpy(wild[1:])

    class Wild(Api):
        def symbols(self):
            return ["AUSDT", "WUSDT2", "AXISUSDT"]

        def turnovers(self):
            return {s: 2e6 for s in self.symbols()}

        def klines(self, symbol, minutes, end, limit=200):
            return super().klines(symbol, minutes, end, limit) if symbol in ("BTCUSDT", "AUSDT") else np.array(wild)

    class Careful(BB.BookBot):
        jumpy_too = False

    bot = Careful(KB.KeyConfig(enabled=True, stop_pct=1.5), Journal(), [].append, api=Wild())
    assert sorted(bot.run(1_798_600_000_000)) == ["AUSDT", "AXISUSDT"]
    assert "Дёрганые не берём: 1 (WUSDT2)" in bot.status()


def test_miks2_takes_one_only_behind_a_shelf_of_five():
    class Shelf(Api):
        def __init__(self, depth):
            self.depth = depth

        def get(self, path, **p):
            bids, asks = book(depth=self.depth)
            return {"b": bids, "a": asks}

    now = 1_798_600_000_000
    cfg = KB.KeyConfig(enabled=True, stop_pct=1.5)
    bot = BB.BookBot2(cfg, Journal(), [].append, api=Api())
    assert bot.takes == (1.0,) and (bot.shelf, bot.wall) == (5.0, 3.0) and bot.variant.open != BB.MIKS.open
    bot.run(now)
    assert all(t["tp"] == 1.0 and t["sl"] == 1.5 for t in bot.book.open())
    assert "МИКС 2" in bot.stats() and "Депозит" in bot.money() and "плечо 15" in bot.money() and "блокирует от 3" in bot.panel_head()
    won = {"win": 1, "tp": 1.5, "sl": 1.5, "end": now, "t": now, "s": "AUSDT", "side": 1, "leg": 1.5}
    assert round(bot._money_of([won]), 2) == round(400 * 0.1 * 15 * (1.5 - KB.COST_TAKE) / 100, 2) and bot.most_open() > 1000
    one = BB.pct(1.0)
    assert one == "1%" and ("/miks2", "miks2_chat_id", "key_bot_miks2") in TG.KEY_GROUPS
    for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
        assert json.loads(KB.PACKS_FILE.with_name(name).read_text())["key_bot_miks2"]["take_pct"] == 1.0


def test_miks2_has_no_limit_on_the_move_of_the_day():
    class Flew(Api):
        def day_changes(self):
            return {"AUSDT": 25.0}

    cfg = KB.KeyConfig(enabled=True, stop_pct=1.5)
    assert BB.BookBot.max_move == 0.0 and BB.BookBot2.max_move == 0.0
    assert BB.BookBot2(cfg, Journal(), [].append, api=Flew()).run(1_798_600_000_000) == ["AUSDT"]


def test_miks2_writes_the_price_of_the_take():
    sent = []
    bot = BB.BookBot2(KB.KeyConfig(enabled=True, stop_pct=1.5), Journal(), sent.append, api=Api())
    bot.run(1_798_600_000_000)
    assert "тейк 1% " + BB.RS._px(bot.book.open()[0]["take"]) + " · стоп" in sent[0]


def test_miks2_counts_its_old_trades_again_with_one_percent(monkeypatch):
    monkeypatch.setattr(BB.BookBot, "out_since", 0)  # the trades here are old ones
    import numpy as np
    start = 1_798_600_200_000
    old = lambda s, **more: {**BB.PB.trade(s, 1, 5, "тейк 1,5%", start, 100.0, 101.5, 98.5, leg=1.5, at=start), **more}

    class Candles(Api):
        def klines(self, sym, tf, end, limit):
            high = {"AUSDT": 101.2, "BUSDT": 100.5, "CUSDT": 101.2}[sym]
            low = 98.0 if sym == "CUSDT" else 99.8
            return np.array([[start, 100, 100.2, low, 100, 1], [start + 300_000, 100, high, 99.8, 100, 1]], float)

    bot = BB.BookBot2(KB.KeyConfig(enabled=True, stop_pct=1.5), Journal(), [].append, api=Candles())
    bot.journal.set_kv(bot.book.kv_done, __import__("json").dumps([old("CUSDT", win=0, end=start + 300_000)]))
    bot.journal.set_kv(bot.book.kv_open, __import__("json").dumps([old("AUSDT"), old("BUSDT")]))
    bot.recount_take(bot.api, start + 3_600_000)
    done = {t["s"]: t for t in bot.book.done()}
    assert done["AUSDT"]["win"] == 1 and done["AUSDT"]["tp"] == 1.0 and done["CUSDT"]["win"] == 0
    assert [(t["s"], t["take"], t["leg"]) for t in bot.book.open()] == [("BUSDT", 101.0, 1.0)]
    assert "Закрыто 2: тейк 1, стоп 1" in bot.stats() and "пересчитана на новый тейк" in BB.PB._row(done["AUSDT"])


def test_miks2_wants_twice_the_money_on_one_side():
    bids, asks = book()
    mid = 100.0
    even = ([(mid - 0.1, 30.0)] + [(mid - 0.2 - 0.1 * i, 1.0) for i in range(30)], [(mid + 0.1, 20.0)] + [(mid + 0.2 + 0.1 * i, 1.0) for i in range(30)])
    assert BB.judge(even, 1.0, 5.0, 5.0 * 10) is not None and BB.judge(even, 1.0, 5.0, 5.0 * 10, 2.0) is None
    assert BB.BookBot2.more == 2.0 and BB.BookBot.more == 2.0


def test_axis_has_no_turnover_limit_in_miks2():
    assert "AXISUSDT" in BB.BookBot2.free and "AXISUSDT" in BB.BookBot.free


def test_miks_looks_for_the_shelf_within_half_a_percent():
    bids = [(99.99, 30.0), (99.2, 50.0)] + [(99.0 - i / 100, 30.0) for i in range(100)]
    asks = [(100.01 + i / 100, 1.0) for i in range(200)]
    bids[0] = (99.99, 1.0)
    bids += [(99.9 - i / 100, 1.0) for i in range(30)]
    far = (bids, asks)  # the only big bid within a percent stands 0.8% under the price
    assert BB.judge(far, 1.0, 3.0, 30.0) is None
    assert BB.BookBot.back == 0.0 and BB.BookBot2.back == 0.0


def test_miks_wants_shelf_five_and_wall_three():
    assert (BB.BookBot.shelf, BB.BookBot.wall) == (5.0, 3.0) and BB.BookBot.takes == (1.5,) and BB.BookBot.max_move == 0.0


def test_miks2_takes_the_jumpy_coins_too():
    class Wild(Api):
        def klines(self, symbol, minutes, end, limit=200):
            if symbol == "AUSDT":
                return np.array([[0, 100, 102, 99.5, 100, 1]] * 96)
            return super().klines(symbol, minutes, end, limit)

    cfg = KB.KeyConfig(enabled=True, stop_pct=1.5)
    assert BB.BookBot(cfg, Journal(), [].append, api=Wild()).jumpy_too is True
    assert BB.BookBot2(cfg, Journal(), [].append, api=Wild()).run(1_798_600_000_000) == ["AUSDT"]


def test_miks_axis_needs_no_double_money():
    bot = BB.BookBot(KB.KeyConfig(enabled=True, stop_pct=1.5), Journal(), [].append, api=Api())
    bids, asks = Api().get("", symbol="AUSDT")["b"], Api().get("", symbol="AUSDT")["a"]
    book = ([(float(p), float(q)) for p, q in bids], [(float(p), float(q)) for p, q in asks])
    bot.more = 1000.0
    assert bot._judge("AUSDT", book, 1.5) is None and bot._judge("AXISUSDT", book, 1.5) is not None


def test_miks_has_the_statistics_of_binance_from_the_last_update_on():
    for cls, take in ((BB.BookBot, 1.5), (BB.BookBot2, 1.0)):
        since = cls.out_since
        bot = cls(KB.KeyConfig(enabled=True, stop_pct=1.5), Journal(), [].append, api=Api())
        bot.journal.set_kv(bot.variant.done, json.dumps(closed("AUSDT", [0] * 7, since - 1000) + closed("AUSDT", [1] * 6 + [0], since, tp=take)
                                                        + closed("BUSDT", [0], since)))
        before = bot.coins()
        assert (before["AUSDT"]["lt"], before["AUSDT"]["ls"], before["BUSDT"]["ls"]) == (6, 1, 1)  # the seven old stops are not counted
        dep = bot.deposit()
        bot.settle()
        bot.settle()
        assert bot.coins() == before and bot.deposit() == dep and len(bot.book.done()) == 15
        text = bot.stats()
        assert "Закрыто 8: тейк 6, стоп 2" in text and f"Депозит: ${dep:.2f}" in text and "Лонги: тейк 6, стоп 2" in text
        top, full = bot.coins_list()
        assert "в плюсе 6 из 7" in top and f"{cls.since_text}: 2" in full
    kv = {c.coins_kv for c in (BB.BookBot, BB.BookBot2, BB.BinanceBot)}
    assert len(kv) == 3 and BB.BinanceBot.out_since == BB.BookBot.out_since == BB.BookBot2.out_since


def test_miks_takes_one_percent_only_after_three_looks_with_the_long_way_closed():
    now, M = BB.BookBot.out_since + 9_000_000, 60_000

    class Way(Api):
        wall = 1.2  # % above the price: 1.5% is closed, 1% is clear

        def symbols(self):
            return ["AUSDT", "AXISUSDT"]

        def get(self, path, **p):
            bids, asks = book(wall_at=self.wall)
            return {"b": bids, "a": asks}

    def fresh(cls=BB.BookBot):
        api, sent = Way(), []
        return cls(KB.KeyConfig(enabled=True, stop_pct=1.5), Journal(), sent.append, api=api), api, sent

    bot, api, sent = fresh()
    assert bot.run(now) == [] and bot.run(now + M) == []
    assert sorted(bot.run(now + 2 * M)) == ["AUSDT", "AXISUSDT"]
    t = bot.book.open()[0]
    assert (t["tp"], t["sl"], t["leg"], t["spare"]) == (1.0, 1.5, 1.0, 1) and "запасной тейк 1%" in sent[0]

    bot, api, _ = fresh()                       # the long way opens at the third look: it comes first
    bot.run(now), bot.run(now + M)
    api.wall = None
    bot.run(now + 2 * M)
    assert {(x["tp"], x.get("spare")) for x in bot.book.open()} == {(1.5, None)}

    bot, api, _ = fresh()                       # a wall nearer than 1% breaks the row
    bot.run(now), bot.run(now + M)
    api.wall = 0.8
    assert bot.run(now + 2 * M) == []
    api.wall = 1.2
    assert bot.run(now + 3 * M) == [] and bot.run(now + 4 * M) == [] and len(bot.run(now + 5 * M)) == 2

    assert BB.BinanceBot.SPARE_TAKE == 1.0 and BB.BookBot2.SPARE_TAKE == 0.0 and "а до 1% чисто" in bot.panel_head()


def test_a_coin_of_spare_trades_is_judged_by_their_own_take():
    at, now = BB.BookBot.out_since + 1, BB.BookBot.out_since + 9_000_000

    def out(rows):
        bot = BB.BookBot(KB.KeyConfig(enabled=True, stop_pct=1.5), Journal(), [].append, api=Api())
        bot.journal.set_kv(bot.variant.done, json.dumps(rows))
        return bot, bool(bot.throw_out(now))
    four = [0] * 4 + [1] * 6
    assert not out(closed("AUSDT", four, at))[1]                    # 40% with the take of 1.5% stays
    bot, gone = out(closed("AUSDT", four, at, tp=1.0, leg=1.0, spare=1))
    assert gone and bot.coins()["AUSDT"]["spare"] == 10             # the same with the take of 1% goes
    assert "Из них запасных сделок с тейком 1%: 10" in bot.stats()
    assert bot.coins()["AUSDT"]["usd"] < 0


def test_the_new_record_counts_a_trade_that_the_old_one_had_already_counted():
    at = BB.BookBot.out_since + 1
    bot = BB.BookBot(KB.KeyConfig(enabled=True, stop_pct=1.5), Journal(), [].append, api=Api())
    bot.journal.set_kv(bot.variant.done, json.dumps(closed("AUSDT", [1], at, counted=1) + closed("BUSDT", [1], at - 1000, counted=1)))
    bot.settle(), bot.settle()
    assert {s: c["lt"] for s, c in bot.coins().items()} == {"AUSDT": 1}


def test_the_coins_thrown_out_before_are_back():
    for cls in (BB.BookBot, BB.BookBot2):
        bot = cls(KB.KeyConfig(enabled=True, stop_pct=1.5), Journal(), [].append, api=Api())
        for old in ("_out", "_out40"):
            bot.journal.set_kv(bot.variant.on + old, json.dumps({"AUSDT": [1, 9, 10]}))
        assert bot.thrown() == {} and bot.deposit() == KB.DEPOSIT


def test_the_open_trades_from_before_the_new_start_are_taken_out_once():
    since, cfg = BB.BookBot.out_since, KB.KeyConfig(enabled=True, stop_pct=1.5)
    row = lambda sym, at: {k: v for k, v in closed(sym, [1], at)[0].items() if k not in ("win", "end", "exit")}
    for cls, v in ((BB.BookBot, BB.MIKS), (BB.BookBot2, BB.MIKS2), (BB.BinanceBot, BB.BINANCE)):
        j = Journal()
        j.set_kv(v.open, json.dumps([row("OLDUSDT", since - 1), row("NEWUSDT", since)]))
        bot = cls(cfg, j, [].append, api=Api())
        assert [t["s"] for t in bot.book.open()] == ["NEWUSDT"] and bot.book.done() == []
        assert len(json.loads(j.get_kv(v.open + "_before_new_start"))) == 2
        j.set_kv(v.open, json.dumps([row("OLDUSDT", since - 1)]))
        assert len(cls(cfg, j, [].append, api=Api()).book.open()) == 1  # only once
