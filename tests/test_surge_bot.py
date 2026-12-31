import json

import numpy as np

from ai_trader_v2 import binance_public as BP
from ai_trader_v2 import book_bot as BB
from ai_trader_v2 import key_bot as KB
from ai_trader_v2 import paper_book as PB
from ai_trader_v2 import telegram_ui as TG
from tests.test_binance_bot import NOW, Session, fast  # noqa: F401
from tests.test_key_bot import Journal

M5 = 300_000
SLOT = NOW // M5 * M5


class Surge(Session):
    """An average 5 minutes of GOODUSDT is about 17 thousand; the last candle: open 100, close, volume."""
    close, volume, gap = 102.0, 9_000.0, 0.02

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
    assert (t["side"], t["sl"], t["trail"]) == (1, 2.0, [8.0, 4.0]) and t["vol"] > 40 and t["entry"] == 102.02
    assert "binance.com/en/futures/GOODUSDT" in sent[0] and "объём" in sent[0]
    assert b.run(SLOT + 80_000) == [] and len(b.book.open()) == 1


def test_what_it_leaves_alone():
    at = SLOT + 20_000
    assert bot(volume=3_000.0).run(at) == []     # the volume is not enough
    assert bot(close=100.5).run(at) == []        # the price has not moved
    assert bot(close=104.0).run(at) == []        # it has flown away
    assert bot(close=98.0).run(at) == []         # no shorts
    assert bot(gap=0.5).run(at) == []            # a wide gap between bid and ask
    assert bot(news=lambda t: True).run(at) == []
    assert bot().run(SLOT + 250_000) == []       # the candle closed too long ago


def candles(*rows):
    return np.array([[SLOT + i * M5, o, h, l, c, 1.0] for i, (o, h, l, c) in enumerate(rows)], dtype=float)


def test_the_stop_goes_after_the_price_from_eight_percent_and_never_back():
    t = PB.trade("X", 1, 5, "x", SLOT, 100.0, 1100.0, 98.0, leg=0, at=SLOT, trail=[8.0, 4.0])
    assert PB.follow(t, candles((100, 107.9, 99, 107)), M5) is None and t["stop"] == 98.0
    assert PB.follow(t, np.vstack([candles((0, 0, 0, 0), (107, 110, 106, 109))[1:]]), M5) is None
    assert abs(t["stop"] - 105.6) < 1e-9 and t["trailed"]
    k = candles((0, 0, 0, 0), (0, 0, 0, 0), (109, 109.5, 106, 107), (107, 120, 107, 119), (119, 119, 115, 115))
    done = PB.follow(t, k, M5)
    assert done["win"] == 1 and abs(done["tp"] - 15.2) < 1e-6 and done["sl"] == 0.0  # 120 less four percent
    lost = PB.follow(PB.trade("X", 1, 5, "x", SLOT, 100.0, 1100.0, 98.0, at=SLOT, trail=[8.0, 4.0]), candles((100, 101, 97, 98)), M5)
    assert (lost["win"], lost["sl"]) == (0, 2.0)
    plain = PB.trade("X", 1, 5, "x", SLOT, 100.0, 110.0, 98.0, at=SLOT)
    assert PB.follow(plain, candles((100, 109, 99, 108)), M5) is None and "peak" not in plain and plain["stop"] == 98.0


def test_what_was_before_the_entry_does_not_move_the_stop_and_the_moved_one_is_kept():
    class Api:
        def klines(self, symbol, minutes, end, limit):
            if minutes == 1:
                return np.array([[SLOT + i * 60_000, 100, 115 if i == 0 else 101, 99.5, 100, 1] for i in range(5)], dtype=float)
            k = candles((100, 115, 99.5, 100), (100, 112, 99.5, 111))
            return k[k[:, 0] + M5 <= end]

    j = Journal()
    book = PB.PaperBook(j, "o", "d")
    t = PB.trade("X", 1, 5, "x", SLOT + 100_000, 100.0, 1100.0, 98.0, leg=0, at=SLOT + 100_000, trail=[8.0, 4.0])
    t["next"] = SLOT
    book.add([t])
    book.advance(Api(), SLOT + M5)
    assert book.open()[0]["stop"] == 98.0 and book.open()[0]["peak"] == 101
    book.advance(Api(), SLOT + 2 * M5)
    assert abs(book.open()[0]["stop"] - 107.52) < 1e-9 and book.open()[0]["trailed"]


def test_its_group_money_and_texts():
    b = bot()
    b.run(SLOT + 20_000)
    row = {"s": "AUSDT", "side": 1, "tf": 5, "name": "объём ×50", "leg": 0, "t": NOW, "at": NOW, "end": NOW + M5, "trail": [8.0, 4.0]}
    b.journal.set_kv(b.book.kv_done, json.dumps([{**row, "win": 1, "tp": 20.0, "sl": 0.0}] + [{**row, "t": NOW + i, "win": 0, "tp": 0.0, "sl": 2.0} for i in range(1, 9)]))
    b.settle()
    text = b.stats()
    assert "в плюс 1, в минус 8" in text and "+20.0%" in text and b.thrown() == b.throw_out(NOW) == {}
    assert "10% депозита, плечо 15" in b.money() and "Шортов нет" in b.panel_head() and "монет" in b.status()
    assert ("/obem", "obem_chat_id", "key_bot_surge") in TG.KEY_GROUPS
    for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
        assert json.loads(KB.PACKS_FILE.with_name(name).read_text())["key_bot_surge"]["stop_pct"] == 2.0
    vs = (BB.MIKS, BB.MIKS2, BB.BINANCE, BB.BOUNCE, BB.SURGE)
    assert len({v.open for v in vs}) == len({v.done for v in vs}) == 5
    assert "key_all" not in str(TG.VikaTelegramUI.__new__(TG.VikaTelegramUI)._keys_kb(b))
