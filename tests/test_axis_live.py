from types import SimpleNamespace

from ai_trader_v2 import axis_live as AXL


class Journal(dict):
    paused = False

    def get_kv(self, k, d=None):
        return self.get(k, d)

    def set_kv(self, k, v):
        self[k] = v

    def is_paused(self):
        return self.paused


class Client:
    equity, free, held, ret, paid = 75.0, 75.0, [], 0, 0.0

    def __init__(self):
        self.orders, self.moved = [], []

    def get_wallet_balance(self):
        return {"total_equity": self.equity, "available": self.free}

    def get_positions(self, sym):
        if self.orders and self.paid:
            return [{"size": "1", "avgPrice": str(self.paid)}]
        return self.held

    def get_instrument_specs_for_symbols(self, syms):
        return {AXL.SYMBOL: SimpleNamespace(qty_step=1.0, min_order_qty=1.0, min_notional=5.0, tick_size=0.00001)}

    def ensure_isolated_margin_and_leverage(self, sym, lev):
        assert lev == 10

    def _require_private(self):
        def place_order(**kw):
            self.orders.append(kw)
            return {"retCode": self.ret, "retMsg": "no"}

        def set_trading_stop(**kw):
            self.moved.append(kw)
            return {"retCode": 0}
        return SimpleNamespace(place_order=place_order, set_trading_stop=set_trading_stop)


class Api:
    """A quiet book around 0.072; `wall` puts a big order that many % above the middle."""
    wall = 0.0

    def get(self, path, **kw):
        bids = [[0.072 * (1 - 0.0001 * i), 1000] for i in range(1, 101)]
        asks = [[0.072 * (1 + 0.0001 * i), 1000] for i in range(1, 301)]
        if self.wall:
            asks[int(self.wall * 100) - 1][1] = 20000
        return {"b": bids, "a": asks}


TRADE = {"s": "AXISUSDT", "side": -1, "entry": 0.072, "take": 0.07092, "stop": 0.07308}


def make():
    sent = []
    return AXL.AxisLive(Client(), Journal(), sent.append, Api()), sent


def test_nothing_is_sent_until_it_is_switched_on():
    live, _ = make()
    assert not live.is_on() and not live.enter(TRADE) and live.client.orders == []


def test_the_order_takes_the_free_money_with_take_and_stop_on_the_exchange():
    live, sent = make()
    live.turn_on()
    assert live.enter(TRADE)
    o = live.client.orders[0]
    assert (o["side"], o["orderType"], o["takeProfit"], o["stopLoss"]) == ("Sell", "Market", "0.07092", "0.07308")
    assert float(o["qty"]) == int(75 * 0.92 * 10 / 0.072) and "шорт" in sent[-1]


def test_one_position_only_and_the_pause_of_the_main_bot_does_not_stop_axis():
    live, _ = make()
    live.turn_on()
    live.client.held = [{"size": "1"}]
    assert not live.enter(TRADE)
    live.client.held = []
    assert not live.enter({**TRADE, "s": "IOUSDT"}) and live.client.orders == []
    live.journal.paused = True
    assert live.enter(TRADE)


def test_minus_thirty_percent_switches_it_off():
    live, sent = make()
    live.turn_on()
    live.client.equity = 53.0
    assert live.check_limit() and live.is_on()
    live.client.equity = 52.0
    live.client.held = [{"size": "1"}]
    assert live.check_limit() and live.is_on()  # an open trade is not judged yet
    live.client.held = []
    assert not live.enter(TRADE) and not live.is_on() and "остановлен" in sent[-1] and live.client.orders == []


def test_a_refused_order_is_told_and_not_repeated():
    live, sent = make()
    live.turn_on()
    live.client.ret = 10001
    assert not live.enter(TRADE) and len(live.client.orders) == 1 and "не получился" in sent[-1]


def test_main_bot_is_paused_and_daily_stop_lifted_once():
    from ai_trader_v2 import run_ai_trader as R

    j, calls, sent = Journal(), [], []
    j.set_paused = lambda v: setattr(j, "paused", v)
    ex = SimpleNamespace(reset_daily_stop_only=lambda: calls.append(1))
    R.main_off_once(j, ex, sent.append)
    assert j.paused and calls == [1] and len(sent) == 1
    j.paused = False
    R.main_off_once(j, ex, sent.append)
    assert not j.paused and calls == [1]


def test_not_enough_money_is_tried_again_with_a_smaller_order():
    live, sent = make()
    live.turn_on()
    seen = []

    def place_order(**kw):
        seen.append(float(kw["qty"]))
        if len(seen) == 1:
            raise RuntimeError("ab not enough for new order (ErrCode: 110007)")
        return {"retCode": 0}

    live.client._require_private = lambda: SimpleNamespace(place_order=place_order)
    live.client.paid = 0.072
    assert live.enter(TRADE) and len(seen) == 2 and seen[1] < seen[0] and "шорт" in sent[-1]


LONG = {"s": "AXISUSDT", "side": 1, "entry": 0.07, "take": 0.07105, "stop": 0.06895}


def test_take_and_stop_stand_from_the_price_paid():
    live, sent = make()
    live.turn_on()
    live.client.paid = 0.0703
    assert live.enter(LONG)
    m = live.client.moved[0]
    assert (m["takeProfit"], m["stopLoss"]) == ("0.07135", "0.06925") and "0.0703" in sent[-1]


def test_a_wall_within_two_percent_keeps_it_out():
    live, sent = make()
    live.turn_on()
    live.api.wall = 1.8
    assert not live.enter(LONG) and live.client.orders == [] and "стенка" in sent[-1]
    live.api.wall = 2.5
    assert live.enter(LONG)


def test_the_unlock_button_switches_axis_on_again():
    from ai_trader_v2.telegram_ui import VikaTelegramUI

    sent, called = [], []
    live = type("L", (), {"turn_on": lambda self: called.append(1) or "on", "is_on": lambda self: False, "status": lambda self: "st"})()
    ui = type("U", (), {"main_paper": type("B", (), {"live": live})(), "_answer_callback": lambda self, i: None,
                        "is_owner": lambda self, u: True, "send_message": lambda self, text, **kw: sent.append((text, kw))})()
    VikaTelegramUI._handle_paper(ui, {"id": 1, "from": {}}, "c", "mp_live")
    assert "mp_live_unlock" in str(sent[-1][1]["reply_markup"])
    VikaTelegramUI._handle_paper(ui, {"id": 2, "from": {}}, "c", "mp_live_unlock")
    assert called == [1] and sent[-1][0] == "on"
