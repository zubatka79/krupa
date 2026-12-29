import json

import numpy as np

from ai_trader_v2 import book_bot as BB
from ai_trader_v2 import key_bot as KB
from ai_trader_v2 import telegram_ui as TG
from tests.test_key_bot import Journal

M15 = 900_000


def book(shelf=50.0, wall_at=None, depth=1.5):
    """Price 100; bids heavier than asks, one big bid just under the price."""
    bids = [(99.99 - i * 0.05, 2.0) for i in range(int(depth / 0.05))]
    asks = [(100.01 + i * 0.05, 1.0) for i in range(int(depth / 0.05))]
    bids[1] = (bids[1][0], shelf)
    if wall_at:
        asks.append((100.0 + wall_at, 50.0))
    return bids, asks


class Api:
    def symbols(self):
        return ["AUSDT", "BUSDT"]

    def turnovers(self):
        return {"AUSDT": 2e6, "BUSDT": 10.0}

    def get(self, path, **p):
        bids, asks = book()
        return {"b": bids, "a": asks}

    def klines(self, symbol, minutes, end, limit=200):
        t = end - 200 * M15
        return np.array([[t + i * M15, 100, 101, 99, 100 + (i % 2), 1] for i in range(200)], dtype=float)


def test_the_book_alone_decides_the_side_and_needs_a_clear_way_and_a_shelf():
    side, mid, lean = BB.judge(book())
    assert side == 1 and abs(mid - 100) < 0.01 and lean > 0
    mirrored = tuple([(200 - p, q) for p, q in rows] for rows in (book()[1], book()[0]))
    assert BB.judge(mirrored)[0] == -1
    assert BB.judge(book(wall_at=0.3)) is None and BB.judge(book(wall_at=0.8)) is not None
    assert BB.judge(book(shelf=2.0)) is None          # no shelf behind


def test_miks_counts_one_entry_with_three_takes_each_on_its_own_deposit():
    journal, sent = Journal(), []
    cfg = KB.KeyConfig(enabled=True, stop_pct=1.5)
    bot = BB.BookBot(cfg, journal, sent.append, api=Api())
    now = 1_798_600_000_000
    assert bot.run(now) == ["AUSDT"] and "AUSDT" in sent[0]
    open_ = bot.book.open()
    assert [(t["tp"], t["sl"]) for t in open_] == [(0.5, 1.5), (1.0, 1.5), (1.5, 1.5)] and len({t["entry"] for t in open_}) == 1
    assert bot.run(now + 1000) == [] and bot.coins_open() == 1
    journal.set_kv(bot.variant.done, json.dumps([dict(open_[0], win=1, end=now + 1), dict(open_[2], win=0, end=now + 1)]))
    assert [(take, len(rows)) for take, rows, _o, _d in bot._legs()] == [(0.5, 1), (1.0, 0), (1.5, 1)]
    assert "Тейк 1,5%" in bot.stats() and "стоп 1" in bot.stats() and "Три счёта" in bot.money()
    assert "стаканов 1" in bot.status() and "МИКС" in bot.panel_head()
    assert ("/miks", "miks_chat_id", "key_bot_miks") in TG.KEY_GROUPS
    for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
        assert json.loads(KB.PACKS_FILE.with_name(name).read_text())["key_bot_miks"]["stop_pct"] == 1.5
