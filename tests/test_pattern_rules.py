import numpy as np

from ai_trader_v2 import pattern_rules as PR
from ai_trader_v2 import pattern_scanner as PS

H4 = 4 * 3_600_000
SLOT = 1_798_502_400_000


def candles(tf, n=200, seed=1):
    rng = np.random.default_rng(seed + tf)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[c[0], c[:-1]]
    t = SLOT - tf * 60_000 * np.arange(n, 0, -1)
    return np.c_[t, o, np.maximum(o, c) * 1.005, np.minimum(o, c) * 0.995, c, np.full(n, 1000.0)]


class Api:
    def klines(self, symbol, tf, slot, limit=200):
        return candles(tf)

    def turnovers(self):
        return {"AAAUSDT": 5_000_000.0}


class Journal(dict):
    def get_kv(self, key, default=""):
        return self.get(key, default)

    def set_kv(self, key, value):
        self[key] = value


class Fake:
    def __init__(self, answer):
        self.answer, self.seen = answer, []

    def passes(self, f):
        assert set(f) == set(PR.NAMES) and all(np.isfinite(v) for v in f.values())
        self.seen.append(f)
        return self.answer

    def __len__(self):
        return 1


def signal(div):
    return PS.PatSignal("AAAUSDT", 1, PS.DOJI, 240, 100.0, 101.2, 95.0, 1.2, 5.0, 5, 1.5, 0, div, {1: (), -1: ()})


def test_the_rules_file_loads_and_judges():
    rules = PR.Rules()
    assert len(rules) > 4000
    assert rules.passes({n: 0.0 for n in PR.NAMES}) in (True, False)


def test_only_signals_that_pass_a_rule_and_have_a_divergence_are_sent():
    bot = PS.PatternScanner(PS.PatternConfig(enabled=True, rules=True), Journal(), lambda text: None, api=Api())
    for answer, div, sent in ((True, ((240, ("RSI",)),), 1), (False, ((240, ("RSI",)),), 0), (True, (), 0)):
        bot.rules = Fake(answer)
        res = {"signals": [signal(div)]}
        bot._keep_rules(res, Api(), SLOT)
        assert (len(res["signals"]), len(res["norules"])) == (sent, 1 - sent)


def test_statistics_of_the_rules_start_anew_with_the_paper_deposit():
    bot = PS.PatternScanner(PS.PatternConfig(enabled=True, rules=True, take_pct=1.2), Journal(), lambda text: None)
    old = {"s": "AUSDT", "t": PS.RULES_SINCE_MS - H4, "tp": 1.2, "sl": 3.0, "win": 1, "pat": PS.DOJI, "tf": 240, "side": 1}
    bot.book.open, bot.book.done = lambda: [], lambda: [old]
    assert bot.paper()[1] == []
    bot.book.done = lambda: [old, {**old, "s": "BUSDT", "t": PS.RULES_SINCE_MS}]
    assert [r["s"] for r in bot.paper()[1]] == ["BUSDT"] and "Депозит: $402.03" in bot.stats()
