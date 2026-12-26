"""Tests for 4h/1d pattern scanner (/signaly) and its dedicated Telegram group."""
import unittest
from unittest import mock
from datetime import datetime, timezone

import numpy as np

from ai_trader_v2 import pattern_scanner as P
from ai_trader_v2.telegram_ui import KV_PATTERNS_CHAT, KV_RULES_CHAT, KV_SCANNER_CHAT
from tests.test_scanner_group import _msg, _press, _ui

T0 = 1_790_000_000_000 // P.DAY_MS * P.DAY_MS


class _Journal:
    def __init__(self):
        self.kv = {}

    def get_kv(self, k, default=None):
        return self.kv.get(k, default)

    def set_kv(self, k, v):
        self.kv[k] = str(v)


def _bars(n=60, tf_ms=P.H4_MS, price=100.0):
    k = np.zeros((n, 6))
    k[:, 0] = T0 + np.arange(n) * tf_ms
    wobble = np.where(np.arange(n) % 2 == 0, -0.4, 0.4)
    k[:, 1] = price + wobble
    k[:, 2] = price + wobble + 0.8
    k[:, 3] = price + wobble - 0.8
    k[:, 4] = price + wobble + 0.1
    k[:, 5] = 100.0
    return k


class PatternRulesTest(unittest.TestCase):
    def test_doji_4h_long_and_short(self):
        # Short doji: tip above 5 left candles, pierces upper BB(20, 1.5), closes back inside, vol >= 1.2x
        k = _bars(60, P.H4_MS, 100.0)
        k[-1, 1:6] = [100.0, 104.0, 99.8, 100.1, 150.0]
        sig = P.find_doji("ARBUSDT", k, btc=-1)
        self.assertIsNotNone(sig)
        self.assertEqual(sig.side, -1)
        self.assertEqual(sig.pattern, P.DOJI)
        self.assertEqual(sig.left, 5)
        self.assertAlmostEqual(sig.take_pct, 0.75 * sig.stop_pct, places=4)
        # Still returned when BTC is up, tagged as counter-trend
        sig_ct = P.find_doji("ARBUSDT", k, btc=1)
        self.assertIsNotNone(sig_ct)
        self.assertEqual(sig_ct.btc_side, 1)
        self.assertIn("Против тренда BTC", P.card(sig_ct))
        self.assertIn("55.6%", P.card(sig_ct))
        # Blocked if a candle within 5 left is higher
        k[-4, 2] = 104.5
        self.assertIsNone(P.find_doji("ARBUSDT", k, btc=-1))

        # Long doji
        k2 = _bars(60, P.H4_MS, 100.0)
        k2[-1, 1:6] = [100.0, 100.2, 96.0, 99.9, 150.0]
        sig2 = P.find_doji("ARBUSDT", k2, btc=1)
        self.assertIsNotNone(sig2)
        self.assertEqual(sig2.side, 1)

    def test_hammer_4h_long_and_short(self):
        # Long hammer: body 10-30%, lower tail >= 2x body, upper <= 15%, below 10 left candles, BB(20, 2.0), vol >= 1.5x
        k = _bars(60, P.H4_MS, 100.0)
        k[-1, 1:6] = [99.6, 100.4, 96.0, 100.3, 180.0]  # rng=4.4, body=0.7 (15.9%), lo=3.6, up=0.1
        sig = P.find_hammer("INJUSDT", k, btc=1)
        self.assertIsNotNone(sig)
        self.assertEqual(sig.side, 1)
        self.assertEqual(sig.pattern, P.HAMMER)
        self.assertEqual(sig.left, 10)
        self.assertAlmostEqual(sig.take_pct / sig.stop_pct, 1.0 / 1.25, places=4)
        # Blocked if volume < 1.5x
        k_lowvol = k.copy()
        k_lowvol[-1, 5] = 130.0
        self.assertIsNone(P.find_hammer("INJUSDT", k_lowvol, btc=1))
        # Blocked if candle 9 to the left has lower low
        k[-9, 3] = 95.5
        self.assertIsNone(P.find_hammer("INJUSDT", k, btc=1))

    def test_engulf_1d_long_and_short(self):
        k = _bars(50, P.DAY_MS, 100.0)
        k[-2, 1:5] = [100.2, 100.4, 98.5, 98.8]  # red candle at 5-day low
        k[-1, 1:5] = [98.8, 102.0, 98.4, 101.6]  # green candle engulfing body, body=2.8 >= 0.6*ATR
        sig = P.find_engulf("SUIUSDT", k, btc=1)
        self.assertIsNotNone(sig)
        self.assertEqual(sig.side, 1)
        self.assertEqual(sig.pattern, P.ENGULF)
        self.assertEqual(sig.tf, P.D_MIN)
        self.assertAlmostEqual(sig.take_pct / sig.stop_pct, 1.2 / 1.5, places=4)
        # Still returned when BTC 1d is below EMA20, tagged as counter-trend
        sig_ct = P.find_engulf("SUIUSDT", k, btc=-1)
        self.assertIsNotNone(sig_ct)
        self.assertIn("Против тренда BTC", P.card(sig_ct))
        self.assertIn("58.1%", P.card(sig_ct))

    def test_card_format(self):
        k = _bars(60, P.H4_MS, 100.0)
        k[-1, 1:6] = [100.0, 104.0, 99.8, 100.1, 160.0]
        sig = P.find_doji("ARBUSDT", k, btc=-1)
        txt = P.card(sig)
        self.assertIn("ШОРТ", txt)
        self.assertIn("Доджи", txt)
        self.assertIn("Новостей CPI/NFP/FOMC рядом нет", txt)
        self.assertIn("По тренду BTC", txt)
        self.assertIn("62.6%", txt)


class _FakeApi:
    retry_wait = 0.0

    def __init__(self, k4, btc4):
        self.k4, self.btc4 = k4, btc4

    def symbols(self):
        return ["ARBUSDT"]

    def turnovers(self):
        return {"ARBUSDT": 5_000_000.0}

    def klines(self, sym, tf, end_ms, limit=200):
        return self.btc4 if sym == "BTCUSDT" else self.k4


def _day_end(end):
    k = _bars(60, P.H4_MS)
    k[:, 0] = [end - (60 - i) * P.H4_MS for i in range(60)]
    return k


class DivergenceTest(unittest.TestCase):
    """2026-12-26: doji and hammer cards show the coin's own divergence on 15m, 1h and 4h."""

    def _scan(self, find, klines=None):
        k = _bars(60, P.H4_MS)
        k[-1, 1:6] = [100.0, 104.0, 99.8, 100.1, 150.0]
        slot = int(k[-1, 0]) + P.H4_MS
        api = mock.Mock(klines=klines or (lambda sym, tf, end, limit=200: k if tf == P.H4_MIN else self._short(tf, end)), retry_wait=0)
        api.symbols.return_value, api.turnovers.return_value = ["AAAUSDT"], {"AAAUSDT": 1e7}
        with mock.patch.object(P, "due_frames", return_value=[P.H4_MIN]), mock.patch.object(P.RS, "find_divergence", side_effect=find):
            return P.scan(api, slot, P.PatternConfig())["signals"]

    @staticmethod
    def _short(tf, end):
        k = _bars(200, tf * 60_000)
        k[:, 0] = [end - (200 - i) * tf * 60_000 for i in range(200)]
        return k

    def test_three_timeframes_on_the_card(self):
        sig = self._scan(lambda z, sd, since, *a: (("RSI",), 5) if z[1, 0] - z[0, 0] != 3_600_000 else ((), 0))[0]
        self.assertEqual(sig.div, ((15, ("RSI",)), (240, ("RSI",))))
        self.assertIn("✅ <b>Дивергенция монеты</b>\n15 минут: RSI\n4 часа: RSI\n✅ <b>Дивергенция BTC</b>\n15 минут: RSI\n4 часа: RSI", P.card(sig))

    def test_none_and_failure_keep_the_signal(self):
        self.assertIn("➖ Дивергенция BTC: нет", P.card(self._scan(lambda *a: ((), 0))[0]))
        self.assertIn("➖ Дивергенция монеты: нет", P.card(self._scan(lambda *a: ((), 0))[0]))
        k = _bars(60, P.H4_MS)
        k[-1, 1:6] = [100.0, 104.0, 99.8, 100.1, 150.0]
        sig = self._scan(lambda *a: ((), 0), lambda sym, tf, end, limit=200: k if tf == P.H4_MIN else None)
        self.assertEqual(len(sig), 1)
        self.assertIn("не проверена", P.card(sig[0]))

    def test_engulfing_is_only_in_the_rules_group(self):
        """2026-12-26: no engulfing in /signaly and /skaner, all of it stays in /pravila."""
        import json
        import os
        from ai_trader_v2 import reversal_scanner as RS, rule_scanner as Q
        from tests.test_reversal_scanner import _engulf_k4
        base = os.path.dirname(P.__file__)
        for name in ("config_ai_trader.json", "config_ai_trader_binance.json"):
            with open(os.path.join(base, name), encoding="utf-8") as f:
                c = json.load(f)
            own = [k for k in c if k.startswith("reversal_scanner")]
            self.assertEqual(len(own), 5)
            for k in own:
                cfg = RS.ScanConfig.from_cfg(c[k])
                self.assertFalse(cfg.engulfing)
            self.assertIsNone(RS.find_pattern(_engulf_k4(), RS.ScanConfig.from_cfg(c["reversal_scanner"])))
            self.assertFalse(P.PatternConfig.from_cfg(c["pattern_scanner"]).engulfing)
            self.assertEqual(Q.RuleConfig.from_cfg(c["rule_scanner"]).skip_rules, ())
        k = _bars(60, P.DAY_MS)
        k[-2, 1:5] = [101.0, 101.2, 98.5, 98.8]
        k[-1, 1:5] = [98.8, 102.0, 98.4, 101.6]
        api = mock.Mock(klines=lambda sym, tf, end, limit=200: k if tf == P.D_MIN else _day_end(end), retry_wait=0)
        api.symbols.return_value, api.turnovers.return_value = ["AAAUSDT"], {"AAAUSDT": 1e7}
        slot = int(k[-1, 0]) + P.DAY_MS
        self.assertEqual(P.scan(api, slot, P.PatternConfig(daily=False))["signals"], [])
        self.assertEqual([x.pattern for x in P.scan(api, slot, P.PatternConfig(engulfing=True, daily=False))["signals"]], [P.ENGULF])

    def test_daily_doji_and_hammer_with_ticks(self):
        """2026-12-26: doji and hammer on day candles too, with the divergence of the coin and of Bitcoin."""
        for bar, pat in (([100.0, 104.0, 99.8, 100.1, 150.0], P.DOJI), ([100.0, 104.0, 99.7, 100.7, 200.0], P.HAMMER)):
            k = _bars(60, P.DAY_MS)
            k[-1, 1:6] = bar
            slot = int(k[-1, 0]) + P.DAY_MS
            api = mock.Mock(klines=lambda sym, tf, end, limit=200: k if tf == P.D_MIN else self._short(tf, end), retry_wait=0)
            api.symbols.return_value, api.turnovers.return_value = ["AAAUSDT"], {"AAAUSDT": 1e7}
            seen = []
            with mock.patch.object(P.RS, "find_divergence", side_effect=lambda z, sd, since, *a: (seen.append(since <= z[-1, 0]) or ("RSI",), 5)):
                got = [x for x in P.scan(api, slot, P.PatternConfig())["signals"] if x.tf == P.D_MIN]
                self.assertEqual([x.pattern for x in P.scan(api, slot - 0, P.PatternConfig(daily=False))["signals"] if x.tf == P.D_MIN], [])
            self.assertEqual([x.pattern for x in got], [pat])
            self.assertTrue(all(seen))
            self.assertEqual([tf for tf, _ in got[0].div], [15, 60, 240, 1440])
            text = P.card(got[0])
            for part in ("1 день", "✅ <b>Дивергенция монеты</b>", "✅ <b>Дивергенция BTC</b>", "дневных свечей слева", "Новостей"):
                self.assertIn(part, text)
            self.assertNotIn("История", text)

    def test_no_line_on_engulfing(self):
        self.assertNotIn("Дивергенция", P.card(P._levels("AAAUSDT", 1, P.ENGULF, P.D_MIN, 100.0, 5.0, 6.0, 5)))


class PatternScannerAndGroupTest(unittest.TestCase):
    def test_news_pause_blocks_signals(self):
        btc4 = _bars(59, P.H4_MS, 100.0)
        btc4[-1, 4] = 95.0  # BTC below EMA20 -> short
        k4 = _bars(59, P.H4_MS, 100.0)
        k4[-1, 1:6] = [100.0, 104.0, 99.8, 100.1, 160.0]
        slot = int(k4[-1, 0]) + P.H4_MS
        sent = []
        j = _Journal()
        sc = P.PatternScanner(P.PatternConfig(enabled=True), j, send_fn=sent.append,
                              news_pause=lambda _dt: True, api=_FakeApi(k4, btc4), linked=lambda: True)
        fresh = sc.run(slot)
        self.assertEqual(fresh, [])
        self.assertEqual(sent, [])
        self.assertIn("пауза на новости", sc.status())

    def test_signaly_group_linking_and_isolation(self):
        ui = _ui()
        j = ui.journal
        sc = P.PatternScanner(P.PatternConfig(enabled=True), j, send_fn=lambda _: None, linked=lambda: bool(ui.patterns_chat()))
        ui.pattern_scanner = sc
        ui.register_patterns_commands = lambda: None
        ui.journal.set_kv(KV_SCANNER_CHAT, "-100")
        ui.journal.set_kv(KV_RULES_CHAT, "-200")

        # Cannot link in existing scanner or rules groups
        ui._handle_update(_msg("/signaly", chat="-100"))
        self.assertNotIn(KV_PATTERNS_CHAT, j.kv)
        ui._handle_update(_msg("/signaly", chat="-200"))
        self.assertNotIn(KV_PATTERNS_CHAT, j.kv)

        # Stranger cannot link
        ui._handle_update(_msg("/signaly", chat="-300", user="8"))
        self.assertNotIn(KV_PATTERNS_CHAT, j.kv)

        # Owner links in new group -300
        ui._handle_update(_msg("/signaly@vika_bot", chat="-300", user="7"))
        self.assertEqual(j.kv[KV_PATTERNS_CHAT], "-300")

        # Toggle button works for owner, blocked for stranger
        ui._handle_update(_press("pat_toggle", chat="-300", user="8"))
        self.assertTrue(sc.is_on())
        ui._handle_update(_press("pat_toggle", chat="-300", user="7"))
        self.assertFalse(sc.is_on())

        # Signals route to -300
        ui.send_patterns("test card")
        self.assertEqual(ui.sent[-1][:2], ("-300", "test card"))

    def test_manual_run_sends_cards_or_empty_summary(self):
        btc4 = _bars(59, P.H4_MS, 100.0)
        btc4[-1, 4] = 95.0  # BTC below EMA20 -> short
        k4 = _bars(59, P.H4_MS, 100.0)
        k4[-1, 1:6] = [100.0, 104.0, 99.8, 100.1, 160.0]
        slot = int(k4[-1, 0]) + P.H4_MS
        sent = []
        sc = P.PatternScanner(P.PatternConfig(enabled=True), _Journal(), send_fn=sent.append,
                              news_pause=lambda _dt: False, api=_FakeApi(k4, btc4), linked=lambda: True)
        fresh = sc.run_manual(slot)
        self.assertEqual(len(fresh), 1)
        self.assertEqual(len(sent), 1)
        self.assertIn("ARBUSDT", sent[0])

        # When 0 signals, manual check still sends a summary message
        sent.clear()
        k4_flat = _bars(59, P.H4_MS, 100.0)
        sc2 = P.PatternScanner(P.PatternConfig(enabled=True), _Journal(), send_fn=sent.append,
                               news_pause=lambda _dt: False, api=_FakeApi(k4_flat, btc4), linked=lambda: True)
        self.assertEqual(sc2.run_manual(slot), [])
        self.assertEqual(len(sent), 1)
        self.assertIn("Сигналов по правилам на этой свече нет", sent[0])

    def test_pat_now_button_triggers_run_now(self):
        ui = _ui()
        called = []
        sc = P.PatternScanner(P.PatternConfig(enabled=True), ui.journal, send_fn=lambda _: None, linked=lambda: True)
        sc.run_now = lambda: (called.append(True), True)[1]
        ui.pattern_scanner = sc
        ui.journal.set_kv(KV_PATTERNS_CHAT, "-300")
        ui._handle_update(_press("pat_now", chat="-300", user="7"))
        self.assertEqual(called, [True])


if __name__ == "__main__":
    unittest.main()
