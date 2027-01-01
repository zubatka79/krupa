import json

import numpy as np
import pytest

from ai_trader_v2 import binance_public as BP
from ai_trader_v2 import book_bot as BB
from ai_trader_v2 import key_bot as KB
from ai_trader_v2 import paper_book as PB
from ai_trader_v2 import telegram_ui as TG
from tests.test_binance_bot import NOW, Session, fast  # noqa: F401
from tests.test_key_bot import Journal

M5 = 300_000
SLOT = NOW // M5 * M5
STEPS = [1.0, 0.5, 1.5, 0.5]


class Surge(Session):
    """An average 5 minutes of GOODUSDT is about 17 thousand; the last candle: open 100, close, volume."""
    close, volume, gap = 102.0, 32_000.0, 0.02

    def get(self, url, params=None, timeout=0):
        got = super().get(url, params, timeout)
        if url.endswith("klines") and params["interval"] == "5m":
            got.body[-1] = [got.body[-1][0], "100", str(max(self.close, 100.0)), str(min(self.close, 100.0)), str(self.close), str(self.volume), 0]
        if url.endswith("depth"):
            got.body = {"bids": [[str(self.close), "5"]], "asks": [[str(self.close + self.gap), "5"]]}
        return got


def bot(sent=None, news=None, **kw):
    s = Surge()
    for a, b in kw.items():
        setattr(s, a, b)
    return BB.SurgeBot(KB.KeyConfig(enabled=True, take_pct=1.5, stop_pct=2.0), Journal(), (sent if sent is not None else []).append, api=BP.BinancePublic(s), news_pause=news)


def test_a_long_on_the_surge_of_the_volume():
    sent = []
    b = bot(sent)
    assert b.run(SLOT + 20_000) == ["GOODUSDT"]
    t = b.book.open()[0]
    assert (t["side"], t["sl"], t["steps"]) == (1, 2.0, [5.0, 5.0]) and t["vol"] > 400 and t["entry"] == 102.02
    assert "binance.com/en/futures/GOODUSDT" in sent[0] and "объём" in sent[0]
    assert b.run(SLOT + 80_000) == [] and len(b.book.open()) == 1


def test_what_it_leaves_alone():
    at = SLOT + 20_000
    assert bot(volume=26_000.0).run(at) == []    # about 300 times: the volume is not enough
    assert bot(close=100.5).run(at) == []        # the price has not moved
    assert bot(close=104.0).run(at) == []        # it has flown away
    assert bot(close=98.0).run(at) == []         # no shorts
    assert bot(gap=0.5).run(at) == []            # a wide gap between bid and ask
    assert bot(news=lambda t: True).run(at) == []
    assert bot().run(SLOT + 250_000) == []       # the candle closed too long ago


def book(side=1, times=1_000_000, near=0.001, both=False):
    """Two sides of 200 small orders and a big one."""
    bids, asks = [(99.99 - i * 0.01, 1.0) for i in range(200)], [(100.01 + i * 0.01, 1.0) for i in range(200)]
    big = lambda rows, sd: rows.insert(1, (round(100 * (1 - sd * near), 4), times * 1.8))
    big(bids if side > 0 else asks, side)
    if both:
        big(asks if side > 0 else bids, -side)
    return bids, asks


class Books(Surge):
    book, close = None, 100.0

    def get(self, url, params=None, timeout=0):
        got = super().get(url, params, timeout)
        if url.endswith("depth") and self.book:
            got.body = {"bids": [[str(p), str(q)] for p, q in self.book[0]], "asks": [[str(p), str(q)] for p, q in self.book[1]]}
        return got


@pytest.fixture(autouse=True)
def nothing_seen():
    BB.BinanceBot.big.clear()


def test_a_big_order_is_one_four_hundred_times_the_usual_close_to_the_price():
    assert BB.big_order(book(1))[0] == 1 and BB.big_order(book(-1))[0] == -1 and BB.big_order(book(1))[1] >= 400
    assert BB.big_order(book(1, near=0.0025)) is None and BB.big_order(book(1, times=60)) is None and BB.big_order(None) is None


def orders(rows, news=None, sent=None):
    s = Books()
    s.book = rows
    return BB.SurgeBot(KB.KeyConfig(enabled=True, take_pct=1.5, stop_pct=2.0), Journal(), (sent if sent is not None else []).append, api=BP.BinancePublic(s), news_pause=news)


def test_the_trade_goes_the_way_of_the_big_order():
    for side, word in ((1, "лонг"), (-1, "шорт")):
        sent = []
        b = orders(book(side), sent=sent)
        BB.BinanceBot._one(b.api, "GOODUSDT")  # as the bot of /binance reads the book
        assert "GOODUSDT" in BB.BinanceBot.big
        assert b.run(SLOT + 250_000) == ["GOODUSDT"] and not BB.BinanceBot.big
        t = b.book.open()[0]
        assert (t["side"], t["sl"], t["steps"]) == (side, 2.0, [5.0, 5.0]) and t["big"] >= 400
        assert word in sent[0] and "заявка ×" in sent[0]
        BB.BinanceBot._one(b.api, "GOODUSDT")
        assert b.run(SLOT + 260_000) == [] and len(b.book.open()) == 1  # one trade a coin


def test_no_trade_when_the_order_is_gone_old_or_the_news_are_near():
    b = orders(book(1))
    BB.BinanceBot.big["GOODUSDT"] = BB.time.time()
    b.api._session.book = book(1, times=5)
    assert b.run(SLOT + 250_000) == []
    b = orders(book(1))
    BB.BinanceBot.big["GOODUSDT"] = BB.time.time() - 100
    assert b.run(SLOT + 250_000) == []
    b = orders(book(1), news=lambda t: True)
    BB.BinanceBot.big["GOODUSDT"] = BB.time.time()
    assert b.run(SLOT + 250_000) == [] and not BB.BinanceBot.big


def test_a_short_trails_the_lowest_price():
    t = PB.trade("X", -1, 5, "x", SLOT, 100.0, 1.0, 102.0, leg=0, at=SLOT, steps=[5.0, 5.0])
    done = PB.follow(t, candles((100, 101.9, 90, 90.5), (90.5, 96, 90.2, 95.9)), M5)
    assert (done["win"], done["tp"]) == (1, 4.5)
    lost = PB.follow(PB.trade("X", -1, 5, "x", SLOT, 100.0, 1.0, 102.0, at=SLOT, steps=[5.0, 5.0]), candles((100, 103, 99, 102)), M5)
    assert (lost["win"], lost["sl"]) == (0, 2.0)


def candles(*rows):
    return np.array([[SLOT + i * M5, o, h, l, c, 1.0] for i, (o, h, l, c) in enumerate(rows)], dtype=float)


def test_the_steps_are_his():
    at = {0.99: None, 1.0: 0.5, 1.5: 0.5, 2.49: 0.5, 2.5: 2.0, 3.49: 2.0, 3.5: 2.5, 4.5: 3.0, 5.5: 3.5, 21.5: 11.5}
    assert {k: PB.step_level(k, STEPS) for k in at} == at


def long(**kw):
    return PB.trade("X", 1, 5, "x", SLOT, 100.0, 1100.0, 98.0, leg=0, at=kw.pop("at", SLOT), steps=STEPS)


def test_the_way_out_goes_up_by_the_steps_and_never_back():
    t = long()
    assert PB.follow(t, candles((100, 100.9, 99, 100.5)), M5) is None and t["stop"] == 98.0
    more = lambda *r: candles(*[(0, 0, 0, 0)] * ((t["next"] - SLOT) // M5), *r)
    assert PB.follow(t, more((100.5, 101.2, 100.4, 101)), M5) is None and abs(t["stop"] - 100.5) < 1e-9
    assert PB.follow(t, more((101, 103.6, 100.9, 103.5), (103.5, 103.6, 102.6, 103)), M5) is None and abs(t["stop"] - 102.5) < 1e-9
    done = PB.follow(t, more((103, 103.1, 101, 101)), M5)
    assert (done["win"], done["tp"], done["sl"]) == (1, 2.5, 0.0)
    lost = PB.follow(long(), candles((100, 100.5, 97, 98)), M5)
    assert (lost["win"], lost["tp"], lost["sl"]) == (0, 0.0, 2.0)
    back = PB.follow(long(), candles((100, 101.1, 99, 100.2)), M5)  # up to +1.1% and back: out at +0.5%
    assert (back["win"], back["tp"]) == (1, 0.5)


def test_minutes_what_was_before_the_entry_and_the_moved_one_is_kept():
    class Api:
        def klines(self, symbol, minutes, end, limit):
            if minutes == 1:
                first = end <= SLOT + M5
                return np.array([[(SLOT if first else SLOT + M5) + i * 60_000, 100, (115 if i == 0 else 100.8) if first else 102.6, 99.5 if first else 102.1 if i else 99.9, 100.2 if first else 102.4, 1]
                                 for i in range(5)], dtype=float)
            k = candles((100, 115, 99.5, 100.2), (100.2, 102.6, 99.9, 102.4))
            return k[k[:, 0] + M5 <= end]

    book = PB.PaperBook(Journal(), "o", "d")
    t = long(at=SLOT + 100_000)
    t["next"] = SLOT
    book.add([t])
    book.advance(Api(), SLOT + M5)
    assert book.open()[0]["stop"] == 98.0
    book.advance(Api(), SLOT + 2 * M5)
    assert abs(book.open()[0]["stop"] - 102.0) < 1e-9 and book.open()[0]["trailed"]


def test_the_wide_trail_lets_the_price_breathe():
    w = [5.0, 5.0]
    assert [PB.step_level(x, w) for x in (1.0, 4.9, 5.0)] == [None, None, 0.0]
    assert [round(PB.step_level(x, w), 2) for x in (10.0, 20.0, 50.0)] == [4.5, 14.0, 42.5]
    t = {**long(), "steps": w}
    assert PB.follow(t, candles((100, 104.9, 98.5, 99)), M5) is None and t["stop"] == 98.0
    k = candles((0, 0, 0, 0), (99, 110, 99, 109.5), (109.5, 110, 104, 104.2))
    done = PB.follow(t, k, M5)
    assert (done["win"], done["tp"]) == (1, 4.5)


def test_the_open_trades_go_by_the_present_trail_and_keep_their_stop():
    b = bot()
    b.run(SLOT + 20_000)
    row = b.book.open()[0]
    b.journal.set_kv(b.book.kv_open, json.dumps([{**row, "steps": STEPS, "stop": 102.53, "trailed": True}]))
    again = BB.SurgeBot(b.cfg, b.journal, print, api=b.api).book.open()[0]
    assert again["steps"] == [5.0, 5.0] and again["stop"] == 102.53 and again["trailed"]


def test_its_group_money_and_texts():
    b = bot()
    b.run(SLOT + 20_000)
    row = {"s": "AUSDT", "side": 1, "tf": 5, "name": "объём ×50", "leg": 0, "t": NOW, "at": NOW, "end": NOW + M5, "steps": STEPS}
    b.journal.set_kv(b.book.kv_done, json.dumps([{**row, "win": 1, "tp": 20.0, "sl": 0.0}] + [{**row, "t": NOW + i, "win": 0, "tp": 0.0, "sl": 2.0} for i in range(1, 9)]))
    b.settle()
    text = b.stats()
    assert "в плюс 1, в минус 8" in text and "+20.0%" in text and "По большой заявке: в плюс 0, в минус 0" in text and b.thrown() == b.throw_out(NOW) == {}
    assert "10% депозита, плечо 15" in b.money() and "на 5% ниже самой высокой" in b.panel_head() and "в 400 раз" in b.panel_head() and "монет" in b.status()
    assert ("/obem", "obem_chat_id", "key_bot_surge") in TG.KEY_GROUPS
    for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
        assert json.loads(KB.PACKS_FILE.with_name(name).read_text())["key_bot_surge"]["stop_pct"] == 2.0
    vs = (BB.MIKS, BB.MIKS2, BB.BINANCE, BB.BOUNCE, BB.SURGE)
    assert len({v.open for v in vs}) == len({v.done for v in vs}) == 5
    assert "key_all" not in str(TG.VikaTelegramUI.__new__(TG.VikaTelegramUI)._keys_kb(b))
