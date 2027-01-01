import json

import pytest

from ai_trader_v2 import binance_public as BP
from ai_trader_v2 import book_bot as BB
from ai_trader_v2 import key_bot as KB
from ai_trader_v2 import telegram_ui as TG
from tests.test_binance_bot import NOW, Session, fast  # noqa: F401
from tests.test_key_bot import Journal

COIN = "ARXUSDT"


def bot(sent=None, api=None):
    return BB.BounceBot(KB.KeyConfig(enabled=True, take_pct=1.5, stop_pct=1.5), Journal(), (sent if sent is not None else []).append, api=api or BP.BinancePublic(Session()))


def book(mid, shelf=0.0, side=1, wall=0.0, size=8.0):
    """0.05 a level; the shelf of `size` usual orders at its price, on the side of the trade; that side has more money."""
    row = lambda s: [(round(mid + s * (0.01 + 0.05 * i), 2), 1.2 if s == -side else 1.0) for i in range(60)]
    bids, asks = row(-1), row(1)
    back, way = (bids, asks) if side > 0 else (asks, bids)
    if shelf:
        back[:] = [(p, q) for p, q in back if p != shelf] + [(shelf, size)]
    if wall:
        way[20] = (way[20][0], wall)
    return bids, asks


def test_it_enters_when_the_price_has_come_to_the_shelf_that_still_stands():
    b = bot()
    assert b._judge(COIN, book(100.0, 99.6), 1.5) is None and b._wait[COIN][:2] == (1, 99.6)  # seen, waited for
    assert b._judge(COIN, book(99.9, 99.6), 1.5) is None
    side, price, _lean = b._judge(COIN, book(99.7, 99.6), 1.5)
    assert side == 1 and round(price, 2) == 99.7
    b = bot()
    b._judge(COIN, book(100.0, 100.4, side=-1), 1.5)
    assert b._judge(COIN, book(100.3, 100.4, side=-1), 1.5)[0] == -1


def test_no_entry_without_the_shelf_behind_a_wall_or_too_late(monkeypatch):
    b = bot()
    b._judge(COIN, book(100.0, 99.6), 1.5)
    assert b._judge(COIN, book(99.7), 1.5) is None and COIN not in b._wait          # taken away
    b._judge(COIN, book(100.0, 99.6), 1.5)
    assert b._judge(COIN, book(99.5, 99.45), 1.5) is None                            # the price went through it
    b = bot()
    b._judge(COIN, book(100.0, 99.6), 1.5)
    assert b._judge(COIN, book(99.7, 99.6, wall=8.0), 1.5) is None                   # a wall in the way
    b._wait[COIN] = (1, 99.6, b._wait[COIN][2] - b.WAIT_MS - 1)
    assert b._judge(COIN, book(99.7, 99.6), 1.5) is None                             # half an hour has passed
    b = bot()
    assert b._judge(COIN, book(100.0, 99.6, size=2.0), 1.5) is None and not b._wait  # smaller than three
    assert b._judge(COIN, book(99.7, 99.6), 1.5) is None and not b._wait             # it stood at the price from the start
    assert b._judge(COIN, book(100.0, 99.6, size=3.5), 1.5) is None and not b._wait  # smaller than four


class Moving(Session):
    mid = 100.0
    turnover = "5000000"

    def get(self, url, params=None, timeout=0):
        path = url.removeprefix(BP.BASE_URL)
        if path == "/fapi/v1/exchangeInfo":
            row = lambda s: {"symbol": s, "baseAsset": s[:-4], "quoteAsset": "USDT", "contractType": "PERPETUAL", "status": "TRADING", "underlyingType": "COIN"}
            got = super().get(url, params, timeout)
            got.body["symbols"] += [row(COIN), row("MORPHOUSDT")]
            return got
        if path == "/fapi/v1/ticker/24hr" and (params or {}).get("symbol"):
            got = super().get(url, params, timeout)
            got.body = {"symbol": params["symbol"], "quoteVolume": self.turnover}
            return got
        if path == "/fapi/v1/depth":
            self.asked = (*self.asked, params["symbol"])
            bids, asks = book(self.mid, 99.6)
            got = super().get(url, params, timeout)
            got.body = {"bids": [[str(p), str(q)] for p, q in bids], "asks": [[str(p), str(q)] for p, q in asks]}
            return got
        return super().get(url, params, timeout)


def test_a_whole_look_takes_only_the_chosen_coins_and_one_trade_a_shelf():
    sent, session = [], Moving()
    b = bot(sent, BP.BinancePublic(session))
    assert b.run(NOW) == []
    session.mid = 99.7
    assert sorted(b.run(NOW + 60_000)) == [COIN, "MORPHOUSDT"] and not b._wait
    assert {t["s"] for t in b.paper()[0]} == {COIN, "MORPHOUSDT"}  # the coins banned on the other bots live here
    b.purge()
    assert len(b.book.open()) == 2 and "GOODUSDT" not in session.asked
    t = b.book.open()[0]
    assert (t["side"], t["tp"], t["sl"]) == (1, 1.5, 1.5) and "binance.com/en/futures/" in sent[0]


def test_no_entry_while_the_coin_trades_less_than_a_million_a_day():
    sent, session = [], Moving()
    b = bot(sent, BP.BinancePublic(session))
    assert b.run(NOW) == []
    session.mid, session.turnover = 99.7, "999999"
    assert b.run(NOW + 60_000) == [] and not b.book.open()
    session.turnover = "1000000"  # asked anew at the next look
    assert sorted(b.run(NOW + 120_000)) == [COIN, "MORPHOUSDT"]


def test_its_coins_records_and_group():
    assert len(BB.BOUNCE_COINS) == len(set(BB.BOUNCE_COINS)) == 50
    vs = (BB.MIKS, BB.MIKS2, BB.BINANCE, BB.BOUNCE)
    assert len({v.open for v in vs}) == len({v.done for v in vs}) == len({v.on for v in vs}) == 4
    bots = (BB.BookBot, BB.BookBot2, BB.BinanceBot, BB.BounceBot)
    assert len({c.coins_kv for c in bots}) == 4 and BB.BinanceBot.ALL_KV != BB.BounceBot.ALL_KV
    assert BB.BinanceBot.own is BB.BINANCE and "MORPHOUSDT" in BB.BookBot.banned and "MORPHOUSDT" in BB.BookBot2.banned and BB.BinanceBot.shelf == 5.0
    assert ("/otskok", "otskok_chat_id", "key_bot_bounce") in TG.KEY_GROUPS
    for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
        got = json.loads(KB.PACKS_FILE.with_name(name).read_text())["key_bot_bounce"]
        assert (got["take_pct"], got["stop_pct"]) == (1.5, 1.5)
    b = bot()
    ui = TG.VikaTelegramUI.__new__(TG.VikaTelegramUI)
    kb = str(ui._keys_kb(b))
    assert "key_coins" in kb and "key_all" not in kb and "50 монет" in b.panel_head() and "10% депозита, плечо 10" in b.money() and "без ограничения" in b.money()


def test_a_tenth_of_the_deposit_goes_into_a_trade_and_no_limit():
    b = bot()
    row = lambda i, win: {"s": COIN, "side": 1, "tf": 5, "name": "x", "t": NOW + i, "at": NOW + i, "end": NOW + i + 1, "tp": 1.5, "sl": 1.5, "win": win, "leg": 1.5, "counted": 2}
    b.journal.set_kv(b.book.kv_done, json.dumps([row(1, 1), row(2, 1)]))
    one = 1 + 0.1 * 10 * (1.5 - KB.COST_TAKE) / 100
    assert abs(b.deposit() - 400 * one * one) < 1e-6 and b.most_open() > 10_000
    assert b.coins()[COIN]["lt"] == 2 and "$400" in b.money()
    b.settle()
    assert b.coins()[COIN]["lt"] == 2 and "Депозит: $" in b.stats()


def test_a_coin_stays_in_the_work_after_a_stop_and_the_coins_add_up_to_the_deposit():
    sent, session = [], Moving()
    b = bot(sent, BP.BinancePublic(session))
    b.journal.set_kv(b.ALL_SENT, "1")
    b.journal.set_kv("otsk_removed", '["ARXUSDT"]')  # thrown out under the old rule: back in the work
    row = lambda s, i, win: {"s": s, "side": 1, "tf": 5, "name": "x", "t": NOW - 90_000_000 + i, "at": NOW - 90_000_000 + i, "end": NOW - 80_000_000 + i, "tp": 1.5, "sl": 1.5, "win": win, "leg": 1.5, "counted": 2}
    b.journal.set_kv(b.book.kv_done, json.dumps([row(COIN, 1, 1), row(COIN, 2, 0), row("MORPHOUSDT", 3, 1)]))
    b.run(NOW)
    session.mid = 99.7
    assert sorted(b.run(NOW + 60_000)) == [COIN, "MORPHOUSDT"]
    assert not any("убраны" in x for x in sent)
    assert abs(sum(c["usd"] for c in b.coins().values()) - (b.deposit() - 400)) < 0.01
    assert "убраны" not in b.panel_head() and "2 часа не берётся" in b.panel_head() and "10% депозита" in b.coins_list()[1]


def test_a_coin_waits_two_hours_after_its_stop():
    sent, session = [], Moving()
    b = bot(sent, BP.BinancePublic(session))
    b.journal.set_kv(b.ALL_SENT, "1")
    stop = {"s": COIN, "side": 1, "tf": 5, "name": "x", "t": NOW - 7_000_000, "at": NOW - 7_000_000, "end": NOW - 3_600_000, "tp": 1.5, "sl": 1.5, "win": 0, "leg": 1.5, "counted": 2}
    b.journal.set_kv(b.book.kv_done, json.dumps([stop]))
    b.run(NOW)
    session.mid = 99.7
    assert b.run(NOW + 60_000) == ["MORPHOUSDT"]
    assert not b._paused(COIN, stop["end"] + b.STOP_PAUSE_MS) and b._paused(COIN, stop["end"] + b.STOP_PAUSE_MS - 1)


def test_no_new_longs_while_bitcoin_has_fallen_more_than_one_percent_in_15_minutes():
    class Falling(Moving):
        last = 98.9

        def get(self, url, params=None, timeout=0):
            got = super().get(url, params, timeout)
            if url.endswith("klines") and params["interval"] == "1m" and params["symbol"] == KB.BTC:
                got.body = [[*x[:4], "100", *x[5:]] for x in got.body[:-1]] + [[*got.body[-1][:4], str(self.last), *got.body[-1][5:]]]
            return got

    for last, entered in ((98.9, []), (99.1, [COIN, "MORPHOUSDT"])):
        session = Falling()
        session.last = last
        b = bot(api=BP.BinancePublic(session))
        b.run(NOW)
        session.mid = 99.7
        assert sorted(b.run(NOW + 60_000)) == entered
        assert ("лонги не открываем" in b.status()) == (not entered)


def test_the_way_ahead_has_to_be_clear_up_to_two_percent():
    def far(mid, at):
        bids, asks = book(mid, 99.6)
        return bids, [(p, 8.0 if p == at else q) for p, q in asks]

    for at, entered in ((101.46, False), (102.16, True)):  # 1.8% and 2.5% above the price of the entry
        b = bot()
        b._judge(COIN, far(100.0, at), 1.5)
        assert (b._judge(COIN, far(99.7, at), 1.5) is not None) == entered


def test_it_asks_for_a_thousand_levels_so_as_to_see_two_percent():
    b = BB.BounceBot(KB.KeyConfig(enabled=True, take_pct=1.5, stop_pct=1.5), Journal(), [].append)
    assert b.api.depth == 1000 and BP.BinancePublic().depth == 500


def test_the_bot_of_the_85_coins_keeps_the_rules_they_worked_by():
    c = BB.Bounce85Bot
    assert len(set(BB.BOUNCE85_COINS)) == 85 and (c.shelf, c.wall, c.CLEAR, c.BTC_DROP, c.depth) == (3.0, 3.0, 2.0, 0.0, 1000)
    assert c.own.leverage == 10 and c.own.done != BB.BOUNCE.done and c.coins_kv != BB.BounceBot.coins_kv
    assert ("/otskok85", "otskok85_chat_id", "key_bot_bounce85") in TG.KEY_GROUPS
    sent, session = [], Moving()
    session.turnover = "10"  # no look at the turnover here
    b = c(KB.KeyConfig(enabled=True, take_pct=1.5, stop_pct=1.5), Journal(), sent.append, api=BP.BinancePublic(session))
    b.coin_list = (COIN,)
    b.journal.set_kv(b.ALL_SENT, "1")
    stop = {"s": COIN, "side": 1, "tf": 5, "name": "x", "t": NOW - 7_000_000, "at": NOW - 7_000_000, "end": NOW - 600_000, "tp": 1.5, "sl": 1.5, "win": 0, "leg": 1.5, "counted": 2}
    b.journal.set_kv(b.book.kv_done, json.dumps([stop]))
    b.run(NOW)
    session.mid = 99.7
    assert b.run(NOW + 60_000) == [COIN]  # nor any rest after a stop
    t = b.book.open()[0]
    assert t["entry"] > session.mid and abs(t["take"] / t["entry"] - 1.015) < 1e-9  # the seller's price, not the middle
    assert "ОТСКОК 85" in b.panel_head() and "10% депозита, плечо 10" in b.money() and "$400" in b.money()
