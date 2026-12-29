import json

import numpy as np

from ai_trader_v2 import paper_book as PB

STEP = 300_000


def candle(t, high, low):
    return [t, 100.0, high, low, 100.0, 1.0]


def run(side, take, stop, coarse, fine, at=None):
    t = PB.trade("AUSDT", side, 5, "k", STEP, 100.0, take, stop, **({"at": at} if at else {}))
    got = PB.follow(t, np.array([coarse]), STEP, lambda a, b: np.array(fine) if fine else None)
    return got and got["win"]


def test_the_first_touch_counts():
    both = candle(STEP, 100.6, 99.4)
    up, down = candle(STEP, 100.6, 100.0), candle(STEP + 60_000, 100.0, 99.4)
    assert run(1, 100.5, 99.5, both, [up, down]) == 1
    assert run(1, 100.5, 99.5, both, [candle(STEP, 100.0, 99.4), candle(STEP + 60_000, 100.6, 100.0)]) == 0
    assert run(-1, 99.5, 100.5, both, [candle(STEP, 100.0, 99.4), candle(STEP + 60_000, 100.6, 100.0)]) == 1
    assert run(1, 100.5, 99.5, both, [candle(STEP, 100.6, 99.4)]) == 0   # both in one minute
    assert run(1, 100.5, 99.5, both, []) == 0                            # no minutes to be had


def test_what_happened_before_the_entry_is_not_counted():
    stop_then_take = [candle(STEP, 100.0, 99.4), candle(STEP + 180_000, 100.6, 100.0)]
    assert run(1, 100.5, 99.5, candle(STEP, 100.6, 99.4), stop_then_take, at=STEP + 150_000) == 1
    assert run(1, 100.5, 99.5, candle(STEP, 100.0, 99.4), stop_then_take[:1], at=STEP + 150_000) is None


def test_old_trades_are_counted_again(monkeypatch):
    monkeypatch.setattr(PB, "RECOUNT_BEFORE_MS", 10 * STEP)
    class Journal(dict):
        def get_kv(self, k, d=None):
            return self.get(k, d)

        def set_kv(self, k, v):
            self[k] = v

    class Api:
        def klines(self, sym, minutes, end_ms, limit):
            if sym == "CUSDT":
                return np.array([candle(STEP, 100.1, 99.9)])   # neither level was touched
            if minutes == 1:
                return np.array([candle(STEP, 100.6, 100.0), candle(STEP + 60_000, 100.0, 99.4)])
            return np.array([candle(STEP, 100.6, 99.4)])

    row = lambda s: {**PB.trade(s, 1, 5, "k", STEP, 100.0, 100.5, 99.5), "win": 0, "end": 2 * STEP}
    j = Journal(done=json.dumps([row("AUSDT"), row("CUSDT")]))
    changed = PB.recount(j, Api(), "done", "open")
    assert [new.get("win") for _old, new in changed] == [1, None]
    assert [t["s"] for t in json.loads(j["done"])] == ["AUSDT"] and json.loads(j["open"])[0]["next"] == 2 * STEP
    assert len(json.loads(j["done_before_touch"])) == 2 and PB.recount(j, Api(), "done", "open") == []
