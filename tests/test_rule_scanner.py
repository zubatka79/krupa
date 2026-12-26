"""11 fixed rules (information only, no trading)."""
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np

from ai_trader_v2 import reversal_scanner as RS
from ai_trader_v2 import rule_scanner as Q
from tests.test_scanner_group import _msg, _press, _ui

T0 = 1_790_000_100_000 // 86_400_000 * 86_400_000


class _Journal:
    def __init__(self):
        self.kv = {}

    def get_kv(self, k, default=None):
        return self.kv.get(k, default)

    def set_kv(self, k, v):
        self.kv[k] = str(v)


def _flat(n=60, tf=15, price=100.0):
    k = np.zeros((n, 6))
    k[:, 0] = T0 + np.arange(n) * tf * 60_000
    k[:, 1], k[:, 2], k[:, 3], k[:, 4], k[:, 5] = price, price + 1, price - 1, price + 0.5, 10
    return k


def _market(**kw):
    d = dict(btc={1: 0.0, 4: 0.0, 24: 0.0, 72: 0.0, 168: 0.0, 720: 0.0}, rsi={60: 50.0, 240: 50.0, 1440: 50.0}, btc_above_ema200d=False, med4=0.0, med24=0.0)
    d.update(kw)
    return Q.Market(**d)


def _doji_d2():
    k = _flat(60, 1440)
    k[-1, 1:5] = 100.0, 104.0, 99.9, 103.9  # not a doji yet
    k[-1, 1:5] = 100.9, 104.0, 97.9, 101.0
    return k


class ShapeTest(unittest.TestCase):
    def test_doji_and_hammer_need_a_tip_beyond_the_left(self):
        k = _flat()
        k[-1, 1:5] = 100.0, 103.0, 99.5, 100.1
        self.assertEqual(Q.shape(k, 59, 15), ("doji", -1))
        k[-10, 2] = 104.0
        self.assertEqual(Q.shape(k, 59, 15)[0], "")
        k = _flat()
        k[-1, 1:5] = 100.0, 100.6, 95.0, 100.6
        self.assertEqual(Q.shape(k, 59, 15), ("hammer", 1))

    def test_engulfing(self):
        k = _flat()
        k[-2, 1:5] = 100.0, 102.5, 99.8, 102.0
        k[-1, 1:5] = 102.0, 102.2, 98.0, 98.5
        self.assertEqual(Q.shape(k, 59, 60), ("engulf", -1))
        k[-5, 2] = 105.0  # no longer a fresh top
        self.assertEqual(Q.shape(k, 59, 60)[0], "")

    def test_hourly_candles_from_15m(self):
        h = Q.hourly_from_15m(_flat(43)[2:])
        self.assertEqual(len(h), 9)
        self.assertEqual(h[0, 0] % RS.H1_MS, 0)
        self.assertEqual(h[0, 5], 40)


class RuleTest(unittest.TestCase):
    def _coin(self, day):
        return Q.Coin("AAAUSDT", {15: self.k15, 1440: day}, lambda s, tf: None, lambda s, h: float("nan"))

    def test_d2_and_its_ban(self):
        self.k15 = _flat(300)
        self.k15[-1, 4] = 103.5   # +3% in three days
        day = _doji_d2()
        day[-20:-1, 3] = 80.0; day[-20:-1, 2] = 101.5; day[-14:-1, 3] = 60.0  # the close is high in the range
        self.assertEqual([x[0] for x in Q.match(self._coin(day), 1440, _market())], ["Д2"])
        self.k15[-1, 4] = 101.0   # only +0.5%: do not enter
        self.assertEqual(Q.match(self._coin(day), 1440, _market()), [])
        self.k15[-1, 4] = 103.5
        self.assertEqual(Q.match(self._coin(day), 1440, _market(rsi={60: 50.0, 240: 75.0, 1440: 50.0})), [])

    def test_no_data_is_no_signal(self):
        self.k15 = _flat(300)
        self.k15[-1, 1:5] = 100.0, 100.6, 90.0, 100.1
        m = _market(btc={1: -1.0, 4: 0.0, 24: 0.0, 72: 0.0, 168: 0.0, 720: 0.0}, med24=-8.0)
        c = Q.Coin("AAAUSDT", {15: self.k15}, lambda s, tf: None, lambda s, h: float("nan"))
        self.assertEqual(Q.match(c, 15, m), [])
        c = Q.Coin("AAAUSDT", {15: self.k15}, lambda s, tf: None, lambda s, h: -6.0)
        self.assertEqual([x[0] for x in Q.match(c, 15, m)], ["Д3"])


    def test_d4_is_silent_while_btc_crashes(self):
        self.k15 = _flat(300)
        self.k15[-1, 1:5] = 95.0, 95.5, 90.0, 95.1
        coin = lambda: Q.Coin("AAAUSDT", {15: self.k15, 240: _falling()}, lambda s, tf: None, lambda s, h: float("nan"))
        btc = {1: 0.0, 4: -2.0, 24: 0.0, 72: 0.0, 168: -9.0, 720: 0.0}
        for rsi, want in ((29.9, []), (30.0, ["Д4"])):
            m = _market(btc=btc, med24=-3.0, rsi={60: 50.0, 240: 50.0, 1440: rsi})
            self.assertEqual([x[0] for x in Q.match(coin(), 15, m)], want)


def _falling():
    k = _flat(60, 240)
    k[:, 4] = 200 - np.arange(60)
    return k


class PaperTest(unittest.TestCase):
    def _trade(self, side=1):
        return {"s": "AAAUSDT", "side": side, "rule": "Д3", "tf": 15, "t": T0, "next": T0, "coins": 1, "n": 1, "entry": 100.0}

    def test_take_stop_and_both_in_one_candle(self):
        cfg = Q.RuleConfig()
        k = _flat(5)
        self.assertIsNone(Q.follow(self._trade(), k, cfg))
        k[3, 2] = 102.0
        self.assertEqual(Q.follow(self._trade(), k, cfg)["win"], 1)
        k[3, 3] = 95.0
        self.assertEqual(Q.follow(self._trade(), k, cfg)["win"], 0)
        self.assertEqual(Q.follow(self._trade(-1), _set(_flat(5), 2, 3, 98.0), cfg)["win"], 1)


def _set(k, i, j, v):
    k[i, j] = v
    return k


def _sig(sym="AAAUSDT", side=1, coins=1):
    return Q.RuleSignal(sym, side, "Д3", 15, 100.0, T0, ((15, ("RSI", "стох")), (240, ("MACD",))), coins)


class ColorTest(unittest.TestCase):
    def test_colors(self):
        c = lambda coins=1, funding=0.01, r3=False, div=False, back=False: Q.color(coins, funding, r3, div, back)
        self.assertEqual([c(5), c(2, 0.004), c(4)], [Q.GREEN, Q.GREEN, Q.WHITE])
        self.assertEqual([c(1, -0.02), c(r3=True), c(div=True), c(back=True)], [Q.WHITE] * 4)
        self.assertEqual([c(), c(1, None)], [Q.RED, Q.WHITE])

    def test_funding_per_8_hours(self):
        rows = [{"fundingRateTimestamp": str(T0), "fundingRate": "0.0001"}, {"fundingRateTimestamp": str(T0 - 4 * RS.H1_MS), "fundingRate": "0.0009"}]
        self.assertAlmostEqual(Q.last_funding(mock.Mock(get=lambda *a, **k: {"list": rows}), "AAAUSDT", T0), 0.02)
        self.assertIsNone(Q.last_funding(mock.Mock(get=mock.Mock(side_effect=RuntimeError("x"))), "AAAUSDT", T0))

    def test_trades_saved_before_the_colors(self):
        old = {"s": "AAAUSDT", "side": 1, "rule": "Д3", "tf": 15, "t": T0, "next": T0, "coins": 4, "n": 1, "entry": 100.0}
        k = _flat(5)
        k[2, 2] = 103
        done = Q.follow(old, k, Q.RuleConfig())
        self.assertEqual((done["win"], done["color"]), (1, None))
        j = _Journal()
        j.set_kv(Q.KV_DONE, json.dumps([{"win": 1, "coins": 4, "n": 1, "rule": "П1"}, dict(done, color=Q.GREEN, win=0)]))
        text = Q.RuleScanner(Q.RuleConfig(enabled=True), j, lambda t: None).stats()
        self.assertIn("🟢 Лучше обычного: 0.0 из 10, сделок 1", text)
        self.assertIn("⚪ Обычные: пока нет", text)


class BtcDirectionTest(unittest.TestCase):
    def test_only_with_btc(self):
        slot = T0 + 86_400_000 * 50 + Q.M15_MS  # only the 15m candle closes here

        def klines(sym, tf, end, limit=200):
            n = min(limit, 1000)
            k = _flat(n, tf)
            k[:, 0] = RS.last_close(end, tf) - (n - np.arange(n)) * tf * 60_000
            if sym == "BTCUSDT" and tf == 15:
                k[-1, 4] = self.btc
            return k

        api = mock.Mock(klines=klines, retry_wait=0)
        api.symbols.return_value, api.turnovers.return_value = ["AAAUSDT"], {"AAAUSDT": 1e7}
        with mock.patch.object(Q, "match", return_value=[("Д4", 1, 1), ("М2", -1, 1)]):
            for self.btc, want in ((102.0, [1]), (99.0, [-1]), (100.5, [])):
                self.assertEqual([x.side for x in Q.scan(api, slot, Q.RuleConfig())["signals"]], want)
            self.assertEqual(len(Q.scan(api, slot, Q.RuleConfig(btc_hour=False))["signals"]), 2)


class OwnerChangesTest(unittest.TestCase):
    """2026-12-26: the coin's own divergence is on every card, engulfing included."""

    def _scan(self, hits, tf_slot=16):
        slot = T0 + tf_slot * Q.M15_MS
        slot -= slot % (240 * 60_000)
        def klines(sym, tf, end, limit=200):
            k = _flat(1000, tf)
            k[:, 0] = [Q.RS.last_close(end, tf) - (len(k) - i) * tf * 60_000 for i in range(len(k))]
            if sym == "BTCUSDT":
                k[-4:, 4] = 102.0
            return k[-limit:]
        api = mock.Mock(klines=klines, retry_wait=0)
        api.symbols.return_value, api.turnovers.return_value = ["AAAUSDT"], {"AAAUSDT": 1e7}
        with mock.patch.object(Q, "match", return_value=hits), mock.patch.object(Q, "last_funding", return_value=None), \
                mock.patch.object(Q.RS, "find_divergence", side_effect=lambda z, sd, since, *a: self.seen.append((z[1, 0] - z[0, 0], since <= z[-1, 0])) or (("RSI",), 5)):
            return Q.scan(api, slot, Q.RuleConfig())["signals"]

    def test_engulfing_comes_with_the_divergence_of_every_timeframe(self):
        self.seen = []
        x = self._scan([("П4", 1, 1)])[0]
        self.assertEqual((x.rule, [tf for tf, _ in x.div]), ("П4", [15, 60, 240]))
        self.assertIn("поглощение (П4)", Q.card(x, 1, Q.RuleConfig(), {1: [], -1: []}))
        self.assertEqual(Q.DIV_FRAMES[1440], (15, 60, 240, 1440))

    def test_all_three_timeframes_are_checked_with_a_usable_candle(self):
        self.seen = []
        x = self._scan([("Д4", 1, 1)])[0]
        self.assertEqual([tf for tf, _ in x.div], [15, 60, 240])
        self.assertTrue(all(ok for _, ok in self.seen))
        self.assertEqual({Q.DIV_FRAMES[tf] for tf in (15, 60, 240)}, {(15, 60, 240)})

    def test_card_line(self):
        self.assertEqual(Q.coin_div_line(((15, ("RSI", "MACD")), (240, ("стох",)))),
                         "✅ <b>Дивергенция монеты</b>\n15 минут: RSI, MACD\n4 часа: стохастик")
        self.assertEqual(Q.coin_div_line(()), "➖ Дивергенция монеты: нет")


class RunTest(unittest.TestCase):
    def _run(self, sc, slot, signals):
        res = {"slot": slot, "signals": signals, "checked": 5, "errors": [], "k15": {x.symbol: _flat(5) for x in signals}, "btc_div": {1: [], -1: ["15м"]}}
        with mock.patch.object(Q, "scan", return_value=res):
            return sc.run(slot)

    def _scanner(self, pause=None):
        self.sent, self.j = [], _Journal()
        api = mock.Mock(klines=lambda *a: _flat(5))
        return Q.RuleScanner(Q.RuleConfig(enabled=True), self.j, self.sent.append, pause, api)

    def test_one_open_trade_per_coin_and_day_counter(self):
        sc = self._scanner()
        slot = T0 + 40 * Q.M15_MS
        self.assertEqual(len(self._run(sc, slot, [_sig(), _sig("BBBUSDT")])), 2)
        self.assertEqual([x.symbol for x in self._run(sc, slot + Q.M15_MS, [_sig(), _sig("CCCUSDT")])], ["CCCUSDT"])
        self.assertIn("за день: 3", self.sent[-1])
        self.assertEqual(len(json.loads(self.j.kv[Q.KV_OPEN])), 3)

    def test_news_pause_sends_nothing(self):
        sc = self._scanner(lambda t: t.tzinfo is timezone.utc)
        self.assertEqual(self._run(sc, T0, [_sig()]), [])
        self.assertEqual(self.sent, [])
        self.assertIn("пауза на новости", sc.status())

    def test_tick_does_not_repeat_or_send_old_candles(self):
        sc = self._scanner()
        with mock.patch.object(sc, "_work") as work:
            self.assertFalse(sc.tick(T0 + 2_000))          # candle closed two seconds ago
            self.assertFalse(sc.tick(T0 + 9 * 60_000))     # the bot was down
            self.assertFalse(sc.tick(T0 + 6_000))          # already marked
            self.assertTrue(sc.tick(T0 + Q.M15_MS + 6_000))
            work.assert_called_once()

    def test_text(self):
        t = Q.card(_sig(coins=6), 6, Q.RuleConfig(), {1: ["15м"], -1: []})
        self.assertEqual(Q.card(_sig(), 1, Q.RuleConfig(), {1: [], -1: []}).split("\n")[0], Q.COLOR_TEXT[Q.WHITE])
        for part in ("ЛОНГ", "102", "95", "на 6 монетах", "больше 5 в день", "⬆️ вверх (15м)"):
            self.assertIn(part, t)
        self.assertTrue(t.rstrip().split("\n")[-1].startswith("₿"))
        self.assertEqual(Q._coins(21), "21 монете")
        self.assertIn("пока нет", self._scanner().stats())


class ConfigAndButtonsTest(unittest.TestCase):
    def test_config(self):
        for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
            c = Q.RuleConfig.from_cfg(json.loads((Path(Q.__file__).parent / name).read_text())["rule_scanner"])
            self.assertTrue(c.enabled)
            self.assertEqual((c.take_pct, c.stop_pct, len(c.skip_coins)), (2.0, 5.0, 4))

    def _linked(self):
        ui = _ui()
        ui.register_rules_commands = lambda: None
        ui.rule_scanner = Q.RuleScanner(Q.RuleConfig(enabled=True), ui.journal, lambda t: None, linked=lambda: bool(ui.rules_chat()))
        ui._handle_update(_msg("/skaner"))
        return ui

    def test_own_group(self):
        ui = self._linked()
        now = T0 + 6_000
        ui.send_rules("early")
        self.assertNotIn("early", [x[1] for x in ui.sent])     # no group yet: silence, no scan
        with mock.patch.object(ui.rule_scanner, "_work") as work:
            self.assertFalse(ui.rule_scanner.tick(now))
            ui._handle_update(_msg("/pravila", chat="-100"))     # the old scanner group is refused
            self.assertEqual(ui.rules_chat(), "")
            ui._handle_update(_msg("/pravila", chat="-200", user="8"))  # a stranger
            self.assertEqual(ui.rules_chat(), "")
            ui._handle_update(_msg("/pravila@vika_bot", chat="-200"))
            self.assertEqual((ui.rules_chat(), ui.scanner_chat()), ("-200", "-100"))
            self.assertTrue(ui.rule_scanner.tick(now))
            work.assert_called_once()
        ui.send_rules("signal")
        self.assertEqual(ui.sent[-1][:2], ("-200", "signal"))
        ui.send_scanner("old")
        self.assertEqual(ui.sent[-1][:2], ("-100", "old"))

    def test_buttons_and_no_trading_commands_there(self):
        ui = self._linked()
        ui._handle_update(_msg("/pravila", chat="-200"))
        ui._handle_update(_press("rule_toggle", chat="-200", user="8"))
        self.assertTrue(ui.rule_scanner.is_on())
        ui._handle_update(_press("rule_toggle", chat="-200"))
        self.assertFalse(ui.rule_scanner.is_on())
        ui._handle_update(_press("rule_stats", chat="-200"))
        self.assertIn("ИТОГИ", ui.sent[-1][1])
        n = len(ui.sent)
        for x in (_msg("/panic", chat="-200"), _msg("/skaner", chat="-200"), _press("panic_confirm", chat="-200")):
            ui._handle_update(x)
        self.assertEqual((len(ui.sent), ui.scanner_chat()), (n, "-100"))


if __name__ == "__main__":
    unittest.main()
