import time
import unittest
from unittest import mock

import pandas as pd

import ai_trader_v2.run_ai_trader as rt


def _df(n=3):
    return pd.DataFrame({c: [1.0] * n for c in ("open", "high", "low", "close", "volume", "turnover")} | {"timestamp": list(range(n))})


class _Client:
    public_base_url = "http://x"


class TestKlineBucketCache(unittest.TestCase):
    def setUp(self):
        rt._kline_cache.clear()
        self.calls = 0

        def fake(client, symbol, interval, limit=600):
            self.calls += 1
            return _df()

        self.p = mock.patch.object(rt, "_fetch_recent_klines_uncached", fake)
        self.p.start()

    def tearDown(self):
        self.p.stop()

    def _at(self, ms):
        return mock.patch.object(rt.time, "time", lambda: ms / 1000.0)

    def test_1h_reused_within_bucket_after_settle(self):
        c = _Client()
        base = 1_800_000_000_000 // 3_600_000 * 3_600_000
        with self._at(base + 900_000):
            rt.fetch_recent_klines(c, "ADAUSDT", "60", 240)
        with self._at(base + 1_800_000):
            rt.fetch_recent_klines(c, "ADAUSDT", "60", 240)
        self.assertEqual(self.calls, 1)

    def test_fetch_right_after_boundary_is_not_cached(self):
        c = _Client()
        base = 1_800_000_000_000 // 3_600_000 * 3_600_000
        with self._at(base + 3_000):
            rt.fetch_recent_klines(c, "ADAUSDT", "60", 240)
        with self._at(base + 900_000):
            rt.fetch_recent_klines(c, "ADAUSDT", "60", 240)
        self.assertEqual(self.calls, 2)

    def test_refetch_in_next_bucket(self):
        c = _Client()
        base = 1_800_000_000_000 // 3_600_000 * 3_600_000
        with self._at(base + 900_000):
            rt.fetch_recent_klines(c, "ADAUSDT", "60", 240)
        with self._at(base + 3_600_000 + 900_000):
            rt.fetch_recent_klines(c, "ADAUSDT", "60", 240)
        self.assertEqual(self.calls, 2)

    def test_15m_never_cached_and_symbols_separate(self):
        c = _Client()
        base = 1_800_000_000_000 // 3_600_000 * 3_600_000
        with self._at(base + 900_000):
            rt.fetch_recent_klines(c, "ADAUSDT", "15", 600)
            rt.fetch_recent_klines(c, "ADAUSDT", "15", 600)
            rt.fetch_recent_klines(c, "ADAUSDT", "240", 600)
            rt.fetch_recent_klines(c, "DOTUSDT", "240", 600)
        self.assertEqual(self.calls, 4)

    def test_returned_frame_is_a_copy(self):
        c = _Client()
        base = 1_800_000_000_000 // 3_600_000 * 3_600_000
        with self._at(base + 900_000):
            a = rt.fetch_recent_klines(c, "ADAUSDT", "240", 600)
            a.loc[0, "close"] = 999.0
            b = rt.fetch_recent_klines(c, "ADAUSDT", "240", 600)
        self.assertNotEqual(float(b.loc[0, "close"]), 999.0)


if __name__ == "__main__":
    unittest.main()


class TestPacing(unittest.TestCase):
    def test_requests_are_spaced(self):
        rt._pace_next_ts = 0.0
        t0 = time.monotonic()
        for _ in range(6):
            rt._pace_wait()
        self.assertGreaterEqual(time.monotonic() - t0, 5 * rt.KLINE_MIN_INTERVAL_SEC * 0.8)

    def test_backoff_delays_everyone(self):
        rt._pace_next_ts = 0.0
        rt._pace_backoff(0.3)
        t0 = time.monotonic()
        rt._pace_wait()
        self.assertGreaterEqual(time.monotonic() - t0, 0.25)


class TestSecondRound(unittest.TestCase):
    def test_second_round_recovers(self):
        rt._kline_cache.clear()
        calls = {"n": 0}

        def flaky(client, symbol, interval, limit=600):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("Bybit kline retCode=10006")
            return _df()

        with mock.patch.object(rt, "_fetch_recent_klines_uncached", flaky), mock.patch.object(rt, "KLINE_SECOND_ROUND_PAUSE_SEC", 0.05):
            out = rt.fetch_recent_klines(_Client(), "WLDUSDT", "60", 240)
        self.assertEqual(calls["n"], 2)
        self.assertFalse(out.empty)

    def test_second_round_failure_still_raises(self):
        rt._kline_cache.clear()

        def bad(client, symbol, interval, limit=600):
            raise RuntimeError("down")

        with mock.patch.object(rt, "_fetch_recent_klines_uncached", bad), mock.patch.object(rt, "KLINE_SECOND_ROUND_PAUSE_SEC", 0.05):
            with self.assertRaises(RuntimeError):
                rt.fetch_recent_klines(_Client(), "WLDUSDT", "15", 600)
