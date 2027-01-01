import json

import numpy as np

from ai_trader_v2 import key_bot as KB
from ai_trader_v2 import main_paper as MP

SLOT = 1_798_600_500_000 // KB.M15_MS * KB.M15_MS


class Journal:
    def __init__(self):
        self.kv = {}

    def get_kv(self, k, d=""):
        return self.kv.get(k, d)

    def set_kv(self, k, v):
        self.kv[k] = v


class Candles:
    def get(self, api, sym, tf, end, keep):
        return np.array([[SLOT - KB.M15_MS * (40 - i), 100, 101, 99, 100 + i % 2, 1] for i in range(40)], float)


RUSHED = MP.MainPaper.__dict__["_rushed"]  # the real one; the other tests have a price that stands still


def bot(monkeypatch, walls):
    monkeypatch.setattr(MP.MainPaper, "_rushed", staticmethod(lambda *a: False))
    monkeypatch.setattr(KB, "book_lean", lambda api, sym, *a: (0.4, 100.0, walls, (9.0, 9.0)))
    sent = []
    return MP.MainPaper(KB.KeyConfig(enabled=True), Journal(), sent.append, api=object(), candles=Candles()), sent


def test_takes_with_its_own_numbers_and_leaves_the_others_alone(monkeypatch):
    b, sent = bot(monkeypatch, (2.5, 7.5))  # a wall of 2.5 ahead passes: it blocks only from 3
    got = b.take([("BTCUSDT", 1, 15, "K1")], SLOT)
    assert [(round(t["take"], 6), round(t["stop"], 6)) for t in got] == [(101.5, 98.5)] and "на бумаге" in sent[0]
    assert b.take([("BTCUSDT", 1, 15, "K1")], SLOT + KB.M15_MS * 0) == []  # one trade of a coin


def test_a_wall_of_three_ahead_waits_in_the_queue(monkeypatch):
    b, sent = bot(monkeypatch, (3.0, 8.0))
    assert b.take([("BTCUSDT", 1, 15, "K1")], SLOT) == [] and len(b.queue()) == 1 and sent == []


def test_a_tenth_of_the_deposit_with_leverage_15(monkeypatch):
    b, _ = bot(monkeypatch, (0, 8.0))
    win = {"t": SLOT, "end": SLOT, "win": 1, "tp": 1.5, "sl": 1.5}
    first = 400 * 0.1 * 15 * (1.5 - KB.COST_TAKE) / 100
    assert abs(b._money_of([win]) - first) < 1e-9
    assert b._money_of([win, {**win, "end": SLOT + 1}]) > 2 * first


def test_the_buttons_and_the_texts_work(monkeypatch):
    from ai_trader_v2 import telegram_ui as TU
    b, _ = bot(monkeypatch, (0, 8.0))
    b.take([("BTCUSDT", 1, 15, "K1")], SLOT)
    b.api = type("A", (), {"prices": lambda self: {"BTCUSDT": 101.0}})()
    said = []
    ui = TU.VikaTelegramUI.__new__(TU.VikaTelegramUI)
    ui.main_paper = b
    ui._answer_callback = lambda *a: None
    ui.send_message = lambda text, **kw: said.append(text)
    for c in ("mp_panel", "mp_stats", "mp_trades", "mp_close", "mp_close_yes"):
        ui._handle_callback({"id": "1"}, "7", 0, c)
    assert "ОСНОВНОЙ БОТ НА БУМАГЕ" in said[0] and "Закрыто вручную: 1" in said[-1] and b.book.open() == []


def test_breakeven_moves_the_stop_into_profit():
    import numpy as np
    from ai_trader_v2 import paper_book as PB
    t = {"s": "A", "side": 1, "tf": 15, "entry": 100.0, "take": 101.5, "stop": 98.5, "be": [1.0, 0.3], "next": 0, "at": 0, "t": 0}
    k = np.array([[0, 100, 101.2, 99.5, 101, 1], [900_000, 101, 101.1, 100.0, 100.1, 1]], float)
    row = PB.follow(t, k, 900_000)
    assert row["be_out"] and row["win"] == 1 and row["tp"] == 0.3


def test_a_trade_out_of_the_queue_keeps_its_breakeven(monkeypatch):
    b, _ = bot(monkeypatch, (0, 1.0))  # no wall behind: it waits
    b.take([("BTCUSDT", 1, 60, "K1")], SLOT)
    assert b.book.open() == [] and len(b.queue()) == 1 and b.queue()[0]["wait_ms"] == 3_600_000
    bot(monkeypatch, (0, 8.0))  # the wall is there now
    now = b.queue()[0]["until"] - 60_000
    b.look_queue(now, None)
    assert b.book.open()[0]["be"] == [1.0, 0.3]


def test_axis_is_taken_on_the_book_alone(monkeypatch):
    from ai_trader_v2 import main_paper as MP
    b, _ = bot(monkeypatch, (0, 8.0))
    b.look_books(SLOT + 60_000)
    b.look_books(SLOT + 120_000)
    assert [(t["s"], t["key"]) for t in b.book.open()] == [("AXISUSDT", MP.BOOK_KEY)]


def test_a_jumpy_coin_is_not_taken(monkeypatch):
    b, _ = bot(monkeypatch, (0, 8.0))
    monkeypatch.setattr(KB, "jumpy_now", lambda api, sym: True)
    assert b.take([("BTCUSDT", 1, 15, "K1")], SLOT) == [] and b.queue() == []


def test_a_thin_coin_is_held_back_and_axis_is_not():
    api = type("A", (), {"turnovers": lambda self: {"THINUSDT": 40_000.0, "AXISUSDT": 10.0, "BIGUSDT": 2e6}})()
    KB._TURNOVER[:] = [0.0, {}]
    assert KB.jumpy_now(api, "THINUSDT") and not KB.jumpy_now(api, "AXISUSDT") and not KB.thin_now(api, "BIGUSDT")
    KB._TURNOVER[:] = [0.0, {}]


def test_an_open_axis_trade_is_closed_by_the_minute(monkeypatch):
    from ai_trader_v2 import paper_book as PB
    b, _ = bot(monkeypatch, (0, 8.0))
    b.book.add([PB.trade("AXISUSDT", 1, 15, "K", SLOT, 100.0, 101.5, 98.5, at=SLOT + 30_000)])
    rows = [[SLOT + 60_000 * i, 100, 100.4, 99.8, 100, 1] for i in range(3)]

    class Api:
        def klines(self, sym, tf, end, limit):
            return np.array([x for x in rows if x[0] + 60_000 <= end], float)

    b.api = Api()
    b.watch_open(SLOT + 3 * 60_000)
    assert len(b.book.open()) == 1 and b.book.open()[0]["next"] == SLOT
    rows.append([SLOT + 180_000, 100, 101.6, 100, 101.5, 1])
    b.watch_open(SLOT + 4 * 60_000)
    assert b.book.open() == [] and b.book.done()[-1]["win"] == 1


def test_the_keys_of_the_main_bot_come_with_none_of_its_filters():
    from types import SimpleNamespace as N
    got = MP.raw_signals([N(symbol="A", key="K1", raw_signal="LONG", final_signal=None), N(symbol="B", key="K2", raw_signal="SHORT", final_signal=None),
                          N(symbol="C", key="K3", raw_signal=None, final_signal=None)])
    assert got == [("A", 1, 15, "K1"), ("B", -1, 15, "K2")]


def test_the_shelf_behind_is_five_for_every_coin_but_axis():
    assert MP.MainPaper.shelf_of(None, "DOTUSDT") == 5.0 and MP.MainPaper.shelf_of(None, "AXISUSDT") == 4.0
    assert MP.MainPaper.wall_of(None, "DOTUSDT") == 3.0 and MP.MainPaper.wall_of(None, "AXISUSDT") == 3.0
    assert MP.MainPaper.back_of(None, "AXISUSDT") == 0.01 and MP.MainPaper.back_of(None, "DOTUSDT") == 0.0
    assert not KB.book_blocks(-1, -0.2, (5.0, 1.0), 3.0, 3.0)
    assert KB.book_blocks(-1, -0.2, (5.0, 1.0), 3.0, 7.0)
    assert not KB.book_blocks(-1, -0.2, (8.0, 1.0), 3.0, 7.0)


def test_a_removed_trade_leaves_the_lists(monkeypatch):
    from ai_trader_v2 import paper_book as PB
    b, _ = bot(monkeypatch, (0, 8.0))
    at = MP.REMOVED[0][1] + 3_600_000
    b.book.add([PB.trade("DOTUSDT", -1, 15, "K", at, 1.0, 0.985, 1.015), PB.trade("BTCUSDT", 1, 15, "K", at, 100.0, 101.5, 98.5)])
    b.drop_removed()
    assert [t["s"] for t in b.book.open()] == ["BTCUSDT"]


def test_axis_has_no_breakeven_the_others_keep_it(monkeypatch):
    from ai_trader_v2 import paper_book as PB
    b, _ = bot(monkeypatch, (0, 8.0))
    b.look_books(SLOT + 60_000)
    b.take([("BTCUSDT", 1, 15, "K1")], SLOT)
    assert {t["s"]: t["be"] for t in b.book.open()} == {"AXISUSDT": None, "BTCUSDT": [1.0, 0.3]}
    b.journal.set_kv(b.book.kv_open, "[]")
    b.book.add([PB.trade("AXISUSDT", 1, 15, "K", SLOT, 100.0, 101.5, 98.5, be=[1.0, 0.3], armed=True)])
    b.drop_breakeven()
    assert "be" not in b.book.open()[0] and "armed" not in b.book.open()[0]


def test_the_axis_trade_is_counted_again_by_the_candles(monkeypatch):
    import numpy as np
    from ai_trader_v2 import paper_book as PB
    b, _ = bot(monkeypatch, (0, 8.0))
    t = MP.RECOUNT[1] - 4 * KB.M15_MS
    row = PB.trade("AXISUSDT", 1, 15, "K", t, 100.0, 101.5, 98.5)
    row.pop("next")
    row.update(be=[1.0, 0.3], armed=True, win=1, tp=0.3, sl=0.0, be_out=True, end=MP.RECOUNT[1] + 60_000)
    b.journal.set_kv(b.book.kv_done, __import__("json").dumps([row]))
    high = [101.2, 100.9, 101.6]

    class Api:
        def klines(self, sym, tf, end, limit):
            return np.array([[t + KB.M15_MS * i, 100, h, 100.1, 100.5, 1] for i, h in enumerate(high)], float)

    b.api = Api()
    b.recount_without_breakeven(t + 10 * KB.M15_MS)
    got = b.book.done()[0]
    assert got["win"] == 1 and got["tp"] == 1.5 and got["recounted"] and "be_out" not in got
    assert got["end"] == t + 3 * KB.M15_MS and "пересчитана" in PB._row(got)


def test_a_wall_near_the_take_is_in_the_way():
    class Api:
        def get(self, path, **p):
            bids = [[99.9 - 0.01 * i, 1] for i in range(50)]
            asks = [[100.1 + 0.01 * i, 1] for i in range(50)] + [[101.2, 30], [102.5, 90]]
            return {"b": bids, "a": asks}

    near = KB.book_lean(Api(), "X")[2]
    up = KB.book_lean(Api(), "X", 0.015, 1)[2]
    down = KB.book_lean(Api(), "X", 0.015, -1)[2]
    assert near[0] < 2 and up[0] > 5 and up[1] == near[1] and down[0] == near[0]


def test_money_twice_and_shelf_within_half_a_percent():
    assert MP.MainPaper.more_of(None, "DOTUSDT") == 2.0 and MP.MainPaper.more_of(None, "AXISUSDT") == 0.0
    assert KB.book_blocks(1, 0.2, (1.0, 8.0), 5.0, 5.0, 2.0)        # 1.5 times: not enough
    assert not KB.book_blocks(1, 1 / 3, (1.0, 8.0), 5.0, 5.0, 2.0)  # exactly twice
    assert not KB.book_blocks(-1, -0.5, (8.0, 1.0), 5.0, 5.0, 2.0)
    assert not KB.book_blocks(1, 0.01, (1.0, 8.0), 5.0, 5.0)            # the key bots: any excess

    class Api:
        def get(self, *a, **k):  # the only big bid stands 0.8% under the price
            return {"b": [[99.99, 1], [99.2, 50]] + [[99.0 - i / 100, 1] for i in range(30)],
                    "a": [[100.01 + i / 100, 1] for i in range(200)]}

    cfg = KB.KeyConfig(enabled=True, take_pct=1.5, stop_pct=1.5)
    for b in (MP.MainPaper(cfg, Journal(), [].append, api=Api(), candles=Candles()), KB.KeyBot(cfg, Journal(), [].append, variant=KB.STRONG)):
        assert b.book_of(Api(), "X", 1)[2][1] < 1.0  # that far shelf does not count
    assert MP.BACK == KB.BOOK_BAND == 0.005


def test_the_guard_of_bitcoin_stops_axis_too(monkeypatch):
    b, _ = bot(monkeypatch, (0, 8.0))
    monkeypatch.setattr(KB, "guard_blocks", lambda close: (True, True))
    monkeypatch.setattr(KB, "jumpy_now", lambda api, sym: False)
    got = b.take([("BTCUSDT", 1, 15, "K1"), ("AXISUSDT", 1, 15, MP.BOOK_KEY)], SLOT)
    assert got == []


def test_axis_rests_from_five_to_half_past_six_in_warsaw(monkeypatch):
    from datetime import datetime
    from ai_trader_v2 import book_bot as BB
    from ai_trader_v2 import reversal_scanner as RS
    from tests.test_book_bot import Api
    from tests.test_key_bot import Journal as KeyJournal
    at = lambda h, m, month=12: int(datetime(2026, month, 31, h, m, tzinfo=RS.WARSAW).timestamp() * 1000)
    assert [KB.resting("AXISUSDT", at(*x)) for x in ((4, 59), (5, 0), (6, 29), (6, 30))] == [False, True, True, False]
    assert KB.resting("AXISUSDT", at(5, 0, 7)) and not KB.resting("DOTUSDT", at(5, 30))  # summer time too, other coins never

    b, _ = bot(monkeypatch, (0, 8.0))
    asked = []
    monkeypatch.setattr(b, "take", lambda signals, slot: asked.append(signals))
    b.look_books(at(5, 30))
    assert asked == []
    b.look_books(at(6, 31))
    assert len(asked) == 1

    class Axis(Api):
        def symbols(self):
            return ["AXISUSDT", "AUSDT"]
    for cls in (BB.BookBot, BB.BookBot2):
        run = lambda h, m: sorted(cls(KB.KeyConfig(enabled=True, stop_pct=1.5), KeyJournal(), [].append, api=Axis()).run(at(h, m)))
        assert run(5, 30) == ["AUSDT"] and run(6, 31) == ["AUSDT", "AXISUSDT"]


def test_axis_is_not_banned_after_its_stop(monkeypatch):
    import json
    now = SLOT + 60_000
    lost = lambda s: {"s": s, "side": 1, "tf": 15, "name": "x", "t": now - 7_200_000, "end": now - 600_000, "win": 0, "tp": 1.5, "sl": 1.5}
    monkeypatch.setattr(KB, "resting", lambda sym, at: False)
    b, _ = bot(monkeypatch, (0, 8.0))
    b.journal.set_kv(b.book.kv_done, json.dumps([lost("AXISUSDT")]))
    asked = []
    monkeypatch.setattr(b, "take", lambda signals, slot: asked.append(signals))
    b.look_books(now)
    assert len(asked) == 1


def test_axis_takes_one_percent_only_after_three_looks_with_the_long_way_closed(monkeypatch):
    M = 60_000
    way = {"far": 4.0, "near": 1.0, "lean": 0.4, "shelf": 8.0}

    def lean(api, sym, ahead=0.0, side=0, back=0.0):
        ahead_wall, up = way["far"] if ahead > 0.0101 else way["near"], (side or (1 if way["lean"] > 0 else -1)) > 0
        return way["lean"], 100.0, ((ahead_wall, way["shelf"]) if up else (way["shelf"], ahead_wall)), (9.0, 9.0)

    def fresh():
        way.update(far=7.0, near=1.0, lean=0.4, shelf=8.0)
        sent = []
        b = MP.MainPaper(KB.KeyConfig(enabled=True, take_pct=1.5, stop_pct=1.5), Journal(), sent.append, api=object(), candles=Candles())
        return b, sent
    monkeypatch.setattr(KB, "book_lean", lean)
    monkeypatch.setattr(KB, "resting", lambda sym, at: False)
    monkeypatch.setattr(MP.MainPaper, "_rushed", staticmethod(lambda *a: False))

    b, sent = fresh()
    b.look_books(SLOT); b.look_books(SLOT + M)
    assert b.book.open() == []                          # two looks are not enough
    b.look_books(SLOT + 2 * M)
    t = b.book.open()[0]
    assert (t["s"], t["side"], round(t["take"], 6), round(t["stop"], 6), t["tp"], t["sl"]) == ("AXISUSDT", 1, 101.0, 98.5, 1.0, 1.5)
    assert "запасной вход, тейк 1%" in sent[0] and b.queue() == []

    b, _ = fresh()                                      # 1.5% opens at the third look: it comes first
    b.look_books(SLOT); b.look_books(SLOT + M)
    way["far"] = 1.0
    b.look_books(SLOT + 2 * M)
    assert b.book.open()[0]["tp"] == 1.5

    for change in ({"near": 7.0}, {"lean": -0.4}, {"shelf": 1.0}):  # the row is broken: the count starts again
        b, _ = fresh()
        b.look_books(SLOT); b.look_books(SLOT + M)
        way.update(change)
        b.look_books(SLOT + 2 * M)
        assert b.book.open() == []
        way.update(far=7.0, near=1.0, lean=0.4, shelf=8.0)
        b.look_books(SLOT + 3 * M); b.look_books(SLOT + 4 * M)
        assert b.book.open() == []
        b.look_books(SLOT + 5 * M)
        assert len(b.book.open()) == 1
    b, _ = fresh()                                      # and by a long gap between the looks
    b.look_books(SLOT); b.look_books(SLOT + M); b.look_books(SLOT + 9 * M)
    assert b.book.open() == []
    assert "3 проверки подряд до 1.5% мешает стенка, а до 1% чисто" in b.panel()


def test_a_spare_entry_never_waits_in_the_queue_and_only_axis_has_it(monkeypatch):
    b, _ = bot(monkeypatch, (7.0, 8.0))
    assert b.take([("AXISUSDT", 1, 15, MP.BOOK_KEY)], SLOT, 1.0) == [] and b.queue() == []
    assert MP.BOOK_COINS == ("AXISUSDT",) or set(MP.BOOK_COINS) == {"AXISUSDT"}


def test_the_shelf_of_axis_is_seen_up_to_one_percent_and_its_wall_blocks_from_three():
    def book(shelf_at, wall):
        bids = [[100 - 0.01 * (i + 1), 1.0] for i in range(200)]
        asks = [[100 + 0.01 * (i + 1), 0.9] for i in range(200)]
        bids[shelf_at][1], asks[90][1] = 4.0, wall
        return type("A", (), {"get": lambda self, path, **kw: {"b": bids, "a": asks}})()
    b = MP.MainPaper(KB.KeyConfig(enabled=True, take_pct=1.5, stop_pct=1.5), Journal(), lambda t: None, api=object(), candles=Candles())

    def blocked(sym, api):
        lean, _p, walls, _r = b.book_of(api, sym)
        return KB.book_blocks(1, lean, walls, b.wall_of(sym), b.shelf_of(sym), b.more_of(sym))
    assert not blocked("AXISUSDT", book(79, 2.0))  # shelf 0.8% behind, wall of about two ahead
    assert blocked("AXISUSDT", book(109, 2.0))     # 1.1% behind is too far
    assert blocked("AXISUSDT", book(79, 7.0))      # the wall is too big


def test_velvet_goes_beside_axis_on_the_book_of_binance_by_the_rules_of_the_binance_bot(monkeypatch):
    M, V = 60_000, "VELVETUSDT"
    state = {"wall": 1.0, "wall_at": 25, "bid": 3.0, "shelf": 40.0}
    monkeypatch.setattr(MP, "BINANCE_COINS", (V,))

    class Market:
        def __init__(self, name):
            self.name, self.asked = name, []

        def get(self, path, **kw):
            self.asked.append(kw["symbol"])
            bids = [[100 - 0.05 * (i + 0.5), state["bid"]] for i in range(60)]
            asks = [[100 + 0.05 * (i + 0.5), 1.0] for i in range(60)]
            bids[4][1], asks[state["wall_at"]][1] = state["shelf"], state["wall"]
            return {"b": bids, "a": asks}

        def prices(self):
            return {V: 100.0, "BTCUSDT": 5.0} if self.name == "binance" else {V: 7.0, "AXISUSDT": 1.0}

    def fresh():
        state.update(wall=1.0, wall_at=25, bid=3.0, shelf=40.0)
        by, bi, sent = Market("bybit"), Market("binance"), []
        api = MP.TwoMarkets(by, bi)
        return MP.MainPaper(KB.KeyConfig(enabled=True, take_pct=1.5, stop_pct=1.5), Journal(), sent.append, api=api, candles=Candles()), by, bi, sent

    b, by, bi, sent = fresh()
    b.look_binance(SLOT)
    t = b.book.open()[0]
    assert (t["s"], t["side"], t["tp"], t["sl"], t["be"], t["key"]) == (V, 1, 1.5, 1.5, None, MP.BOOK_KEY)
    assert set(bi.asked) == {V} and by.asked == [] and "binance.com/en/futures/VELVETUSDT" in sent[0]
    b.look_binance(SLOT + M)
    assert len(b.book.open()) == 1                                    # one at a time
    assert b.api.prices() == {V: 100.0, "AXISUSDT": 1.0}              # its price is the one of Binance

    b, *_ = fresh()
    state.update(bid=1.0, shelf=7.0)                                  # not twice the money
    b.look_binance(SLOT)
    assert b.book.open() == [] and b.queue() == []
    b, *_ = fresh()
    state["wall"] = 30.0                                              # a wall at 1.3%: the spare take at the third look
    for i in range(2):
        b.look_binance(SLOT + i * M)
    assert b.book.open() == []
    b.look_binance(SLOT + 2 * M)
    assert b.book.open()[0]["tp"] == 1.0 and b.queue() == []
    b, *_ = fresh()
    state.update(wall=30.0, wall_at=10)                               # a wall before 1%: nothing at all
    for i in range(4):
        b.look_binance(SLOT + i * M)
    assert b.book.open() == [] and b.queue() == []
    assert b.take([(V, 1, 15, "K1")], SLOT) == []                     # only by its book
    monkeypatch.setattr(KB, "guard_blocks", lambda close: (True, False))
    b, *_ = fresh()
    b.look_binance(SLOT)
    assert b.book.open() == []                                        # Bitcoin's RSI holds it too
    assert "VELVET, IO и GMX" in b.panel() and MP.BOOK_COINS == ("AXISUSDT",)
    assert isinstance(MP.MainPaper(KB.KeyConfig(enabled=True), Journal(), sent.append).api, MP.TwoMarkets)


def test_the_coins_of_binance_in_the_main_paper():
    assert MP.BINANCE_COINS == ("VELVETUSDT", "IOUSDT", "GMXUSDT") and MP.NO_KEYS == ("AXISUSDT", *MP.BINANCE_COINS, "USELESSUSDT")
    two = MP.TwoMarkets("bybit", "binance")
    assert two._of("USELESSUSDT") == "binance" and two._of("AXISUSDT") == "bybit"  # an open trade of a coin taken out is still followed there


class NoMarket:
    def prices(self):
        return {}


def test_a_coin_taken_out_leaves_the_statistics_and_the_deposit():
    j = Journal()
    b = MP.MainPaper(KB.KeyConfig(enabled=True, take_pct=1.5, stop_pct=1.5), j, [].append, api=NoMarket())
    row = {"side": 1, "tf": 15, "name": "k", "entry": 1.0, "tp": 1.5, "sl": 1.5, "key": "K1", "t": SLOT, "end": SLOT + 60_000, "win": 1}
    j.set_kv(b.book.kv_done, json.dumps([{**row, "s": "AXISUSDT"}]))
    alone = b.deposit()
    j.set_kv(b.book.kv_done, json.dumps([{**row, "s": "AXISUSDT"}, {**row, "s": "USELESSUSDT", "win": 0}]))
    assert b.deposit() == alone > KB.DEPOSIT and [t["s"] for t in b.paper()[1]] == ["AXISUSDT"]
    assert "USELESS" not in "".join(b.report())


def test_the_last_two_stops_of_axis_leave_the_statistics_once(monkeypatch):
    from ai_trader_v2 import paper_book as PB
    b, _ = bot(monkeypatch, (0, 8.0))
    until = MP.STOPS_OUT[1]

    def row(sym, before, win):
        t = PB.trade(sym, 1, 15, MP.BOOK_KEY, until - before * KB.M15_MS, 100.0, 101.5, 98.5, at=until - before * KB.M15_MS + 1)
        return {**t, "win": win, "end": until - before * KB.M15_MS + 60_000}
    rows = [row("AXISUSDT", 9, 0), row("AXISUSDT", 5, 0), row("AXISUSDT", 4, 1), row("AXISUSDT", 2, 0), row("IOUSDT", 1, 0), row("AXISUSDT", -3, 0)]
    b.journal.set_kv(b.book.kv_done, json.dumps(rows))
    b.journal.set_kv(b.book.kv_open, json.dumps([row("AXISUSDT", 1, 0)]))
    b.drop_last_stops()
    assert b.book.done() == rows  # the trade still open may be the last stop
    b.journal.set_kv(b.book.kv_open, "[]")
    b.drop_last_stops()
    assert b.book.done() == [rows[0], rows[2], rows[4], rows[5]] and json.loads(b.journal.get_kv(MP.KV_STOPS, "")) == [rows[1], rows[3]]
    b.drop_last_stops()
    assert len(b.book.done()) == 4  # once


def test_axis_does_not_chase_a_jump_of_more_than_one_percent(monkeypatch):
    class Api:
        was = 100.0

        def klines(self, sym, tf, end, limit):
            assert tf == 1 and limit == 1 and end % 60_000 == 0
            return np.array([[end - 60_000, self.was, self.was, self.was, self.was, 1]], float)

    api = Api()
    rushed = RUSHED.__func__
    api.was = 97.9  # up 2.1% in 15 minutes
    assert rushed(api, "AXISUSDT", 1, 100.0, SLOT) and not rushed(api, "AXISUSDT", -1, 100.0, SLOT)
    api.was = 102.1  # down 2.06%
    assert rushed(api, "AXISUSDT", -1, 100.0, SLOT) and not rushed(api, "AXISUSDT", 1, 100.0, SLOT)
    api.was = 99.2  # up 0.8%: not a jump
    assert not rushed(api, "AXISUSDT", 1, 100.0, SLOT)
    b, _ = bot(monkeypatch, (0, 8.0))
    monkeypatch.setattr(MP.MainPaper, "_rushed", RUSHED)
    b.api, api.was = api, 97.0  # the book leans up after a jump up of 3%
    b.look_books(SLOT + 60_000)
    assert b.book.open() == []
