"""COWUSDT, 26 December 2026: day doji with a 17% shadow, one small candle after the big one, close above the Bollinger band."""
from dataclasses import replace

import numpy as np

from ai_trader_v2 import pattern_scanner as P
from ai_trader_v2 import reversal_scanner as RS

DAY = 86_400_000
CFG = RS.ScanConfig(enabled=True, tf_min=1440, big_body_atr=0.5, min_body_pct=2.0, max_gap=2, engulfing=False)
TAIL = [(0.09821, 0.10408, 0.09527, 0.09768, 3.0), (0.09768, 0.1017, 0.09651, 0.10055, 2.0), (0.10055, 0.10842, 0.09851, 0.10641, 2.1),
        (0.10641, 0.10689, 0.09943, 0.10299, 1.0), (0.10299, 0.11415, 0.10281, 0.11186, 2.3), (0.11186, 0.11392, 0.1082, 0.11264, 0.6),
        (0.11264, 0.13103, 0.11089, 0.11231, 37.0)]


def _k(tail=TAIL):
    calm = [(0.08, 0.083, 0.077, 0.0801, 2.0)] * 70
    rows = calm + list(tail)
    return np.array([[i * DAY, *r] for i, r in enumerate(rows)], float)


def _mirror(k):
    m = k.copy()
    m[:, 1], m[:, 4], m[:, 2], m[:, 3] = 0.2 - k[:, 1], 0.2 - k[:, 4], 0.2 - k[:, 3], 0.2 - k[:, 2]
    return m


def test_skaner_finds_the_big_candle_behind_a_small_one():
    k = _k()
    assert RS.figures(k, CFG) == (-1, ["доджи"]) and RS.big_back(k, CFG) == 2
    assert RS.figures(k, replace(CFG, max_gap=0)) is None
    x = RS.build_signal("COWUSDT", k, None, 0.0, 4e6, -1, "доджи", replace(CFG, min_confirmations=0))
    assert abs(x.take - (0.10299 + 0.11186) / 2) < 1e-9 and x.stop > 0.13103
    assert RS.figures(_mirror(k), CFG)[0] == 1


def test_skaner_big_candle_too_far_or_wrong_way():
    small = (0.11186, 0.11392, 0.1082, 0.11264, 0.6)
    assert RS.figures(_k(TAIL[:-1] + [small, TAIL[-1]]), CFG) is not None
    assert RS.figures(_k(TAIL[:-1] + [small, small, TAIL[-1]]), CFG) is None
    red = (0.1218, 0.1225, 0.1100, 0.11186, 2.3)
    assert RS.figures(_k(TAIL[:4] + [red] + TAIL[5:]), CFG) is None


def test_only_the_day_rules_text_changes():
    s = lambda c: RS.ReversalScanner(c, None, None)._rules()
    assert s(CFG).endswith("|gap 2") and "gap" not in s(replace(CFG, max_gap=0))


def test_signaly_day_doji_above_the_band():
    k = _k()
    x = P.find_doji("COWUSDT", k, 0, P.D_MIN)
    assert x is not None and x.side == -1 and 16 < x.stop_pct < 18
    assert P.find_doji("COWUSDT", _mirror(k), 0, P.D_MIN) is None or P.find_doji("COWUSDT", _mirror(k), 0, P.D_MIN).side == 1
    assert P.find_doji("COWUSDT", k, 0) is None  # the 4h rule is unchanged
    k[-1, 2] = 0.11231 * 1.195
    assert P.find_doji("COWUSDT", k, 0, P.D_MIN) is not None
    k[-1, 2] = 0.11231 * 1.21
    assert P.find_doji("COWUSDT", k, 0, P.D_MIN) is None
