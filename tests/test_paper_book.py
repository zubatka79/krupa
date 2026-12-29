"""2026-12-27: take 1.2% in the three signal groups and a button with the paper trades: closed and still open."""
import json
import tempfile
import threading
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from ai_trader_v2 import paper_book as PB
from ai_trader_v2 import pattern_scanner as P
from ai_trader_v2 import reversal_scanner as RS
from ai_trader_v2 import rule_scanner as Q
from ai_trader_v2.telegram_ui import KV_PATTERNS_CHAT, KV_RULES_CHAT, KV_SCANNER_CHAT
from tests.test_scanner_group import _Journal, _press, _ui

T0 = 1_798_329_600_000
M = PB.M15_MS
CFG = json.loads((Path(P.__file__).parent / "config_ai_trader.json").read_text())


@pytest.fixture(autouse=True)
def _count_old_scanner_trades(monkeypatch):
    monkeypatch.setattr(RS, "STATS_SINCE_MS", 0)  # these trades are older than the restart of the /skaner statistics


def _k(rows, start=T0):
    return np.array([[start + i * M, 100.0, h, l, 100.0, 1.0] for i, (h, l) in enumerate(rows)], float)


class _Api:
    def __init__(self, k):
        self.k, self.asked = k, []

    def klines(self, s, tf, end, limit=200):
        self.asked.append((s, tf, limit))
        if s not in self.k:
            raise RuntimeError("no data")
        k = self.k[s]
        return k[k[:, 0] + tf * 60_000 <= end][-limit:]

    def prices(self):
        return {"AAAUSDT": 100.5}


def _book():
    return PB.PaperBook(_Journal(), "o", "d")


def _t(s, side=1, t=T0, stop=5.0):
    return PB.trade(s, side, 60, "доджи", t, 100.0, 100.0 * (1 + side * 0.012), 100.0 * (1 - side * stop / 100))


def test_take_stop_both_open_and_not_loaded():
    b = _book()
    b.add([_t("AAAUSDT"), _t("BBBUSDT"), _t("CCCUSDT", -1), _t("DDDUSDT"), _t("EEEUSDT")])
    b.add([_t("AAAUSDT")])  # the same candle checked by hand
    assert len(b.open()) == 5
    api = _Api({"AAAUSDT": _k([(101.0, 99.5), (101.3, 99.9)]), "BBBUSDT": _k([(100.5, 94.9), (102.0, 99.0)]),
                "CCCUSDT": _k([(105.1, 98.7)] * 2), "DDDUSDT": _k([(101.1, 99.0)] * 2)})
    b.advance(api, T0)
    assert not api.asked  # nothing has closed since the entry
    b.advance(api, T0 + 2 * M)
    done = {r["s"]: (r["win"], r["end"]) for r in b.done()}
    assert done == {"AAAUSDT": (1, T0 + 2 * M), "BBBUSDT": (0, T0 + M), "CCCUSDT": (0, T0 + M)}  # both in one candle = stop
    assert {t["s"]: t["next"] for t in b.open()} == {"DDDUSDT": T0 + 2 * M, "EEEUSDT": T0}
    b.add([_t("AAAUSDT")])
    assert len(b.open()) == 2  # a finished one is not opened again
    assert abs(PB.net(b.done()) - ((1.2 - 5 - 5) / 3 - 0.25)) < 1e-6


def test_candles_before_the_entry_do_not_count_and_long_gaps():
    b = _book()
    b.add([_t("AAAUSDT", t=T0 + M)])
    b.advance(_Api({"AAAUSDT": _k([(110.0, 90.0), (100.1, 99.9)])}), T0 + 2 * M)
    assert len(b.open()) == 1 and not b.done()
    api = _Api({"AAAUSDT": _k([(100.1, 99.9)] * 3)})
    b.advance(api, T0 + 3000 * M)
    assert api.asked == [("AAAUSDT", 60, 1000)]
    b.advance(_Api({}), T0 + 91 * PB.DAY_MS)
    assert not b.open()


def test_tick_once_per_15_minutes_after_the_scans():
    b = _book()
    with mock.patch.object(PB.PaperBook, "advance") as adv:
        b.tick(T0 + 100_000, lambda: None)
        assert not adv.called  # no open trades
        b.add([_t("AAAUSDT")])
        b.tick(T0 + M + 5_000, lambda: None)
        assert not adv.called
        for x in (95_000, 97_000, 200_000):
            b.tick(T0 + M + x, lambda: None)
        for th in threading.enumerate():
            if th.name == "paper-trades":
                th.join()
        assert [c.args[1] for c in adv.call_args_list] == [T0 + M]


def test_text_is_plain_and_fits_telegram():
    b = _book()
    b.add([_t(f"COIN{i}LONGNAMEUSDT", t=T0 + i) for i in range(300)])
    done = [{**_t("AAAUSDT"), "win": 1, "end": T0}, {**_t("BBBUSDT", -1), "win": 0, "end": T0 + M}]
    a, c = PB.trades_text(b.open(), done, {"COIN299LONGNAMEUSDT": 100.5})
    assert len(a) < 4090 and "ЕЩЁ ОТКРЫТЫ: 300" in a and "и ещё 260" in a and "сейчас +0.5%" in a
    assert "По тейку: 1, по стопу: 1" in c and "✅ лонг <b>AAA</b>" in c and "+1.2%" in c and "❌ шорт <b>BBB</b>" in c and "−5.0%" in c


def test_take_is_1_2_everywhere():
    own = [k for k in CFG if k.startswith("reversal_scanner")] + ["rule_scanner", "pattern_scanner"]
    assert len(own) == 7 and all(CFG[k]["take_pct"] == 1.2 for k in own)


def test_signaly_take_and_paper():
    from tests.test_pattern_scanner import _FakeApi, _bars
    k4, btc = _bars(59, P.H4_MS, 100.0), _bars(59, P.H4_MS, 100.0)
    k4[-1, 1:6] = [100.0, 104.0, 99.8, 100.1, 160.0]
    slot, sent = int(k4[-1, 0]) + P.H4_MS, []
    sc = P.PatternScanner(P.PatternConfig(enabled=True, take_pct=1.2), _Journal(), sent.append, None, _FakeApi(k4, btc))
    x = sc.run(slot)[0]
    assert abs(x.take - x.entry * 0.988) < 1e-9 and "+1.2%" in sent[0] and "История" not in sent[0] and x.stop > 104
    t = sc.paper()[0][0]
    assert (t["s"], t["side"], t["tp"], t["next"]) == ("ARBUSDT", -1, 1.2, slot)
    sc.journal.kv[P.KV_DONE] = json.dumps([{"s": "A", "side": 1, "pat": "doji", "tf": 240, "t": 1, "win": 1, "tp": 4.0, "sl": 5.0, "end": 2},
                                           {**t, "win": 0, "end": 3}])
    assert "Все: <b>0.0 из 10, сделок 1" in sc.stats() and "Раньше, с другим тейком: 10.0 из 10, сделок 1" in sc.stats()


def test_skaner_take_and_paper():
    from tests.test_reversal_scanner import SLOT, VikaJournal, _Api as Api, _k4, _wait
    cfg = RS.ScanConfig(enabled=True, take_pct=1.2)
    res = RS.scan(Api(_k4()), SLOT, cfg)
    assert res["signals"] and all(abs(abs(x.take / x.entry - 1) - 0.012) < 1e-9 and x.take_pct == 1.2 for x in res["signals"])
    assert all((x.take > x.entry) == (x.side == "LONG") for x in res["signals"])
    with tempfile.TemporaryDirectory() as d:
        sc = RS.ReversalScanner(cfg, VikaJournal(Path(d) / "j.db"), lambda t: None, api=Api(_k4()))
        sc._start(SLOT, manual=True); _wait(sc)
        assert not sc.paper()[0]  # an old candle is not a trade
        with mock.patch.object(RS.time, "time", return_value=SLOT / 1000 + 60):
            sc._start(SLOT, manual=False); _wait(sc)
            sc._start(SLOT, manual=True); _wait(sc)
        assert len(sc.paper()[0]) == len(res["signals"])
        assert "открытых" in RS.paper_stats([sc])


def test_rules_keep_the_take_of_the_message():
    old = {"s": "AAAUSDT", "side": 1, "rule": "Д2", "tf": 60, "t": T0, "next": T0, "coins": 1, "n": 1, "entry": 100.0}
    k = _k([(101.5, 99.9)])
    cfg = Q.RuleConfig(take_pct=1.2)
    assert Q.follow(dict(old), k, cfg) is None  # sent with 2%
    assert Q.follow({**old, "tp": 1.2, "sl": 5.0}, k, cfg)["win"] == 1
    j = _Journal()
    j.kv[Q.KV_DONE] = json.dumps([{**old, "win": 1, "end": T0}, {**old, "tp": 1.2, "sl": 5.0, "win": 0, "end": T0}])
    text = Q.RuleScanner(cfg, j, lambda t: None).stats()
    assert "сделок 1" in text and "с тейком 2%: 10.0 из 10" in text and "при 8.4 из 10" in text


def test_buttons_in_all_three_groups():
    ui = _ui()
    api = _Api({})
    ui.rule_scanner = Q.RuleScanner(Q.RuleConfig(enabled=True), ui.journal, lambda t: None, api=api)
    ui.pattern_scanner = P.PatternScanner(P.PatternConfig(enabled=True), ui.journal, lambda t: None, api=api)
    ui.rev_scanner, ui.rev_scanner_1h = (RS.ReversalScanner(RS.ScanConfig(enabled=True, tf_min=m), ui.journal, lambda t: None, api=api) for m in (240, 60))
    ui.rev_big = {}
    ui.pattern_scanner.book.add([_t("AAAUSDT")]); ui.rev_scanner.book.add([_t("AAAUSDT")]); ui.rev_scanner_1h.book.add([_t("BBBUSDT")])
    ui.journal.set_kv(Q.KV_OPEN, json.dumps([{"s": "AAAUSDT", "side": 1, "rule": "Д2", "tf": 60, "t": T0, "next": T0, "coins": 1, "n": 1, "entry": 100.0}]))
    for key, chat in ((KV_SCANNER_CHAT, "-100"), (KV_RULES_CHAT, "-200"), (KV_PATTERNS_CHAT, "-300")):
        ui.journal.set_kv(key, chat)
    for data, chat, n in (("rev_trades", "-100", 2), ("rule_trades", "-200", 1), ("pat_trades", "-300", 1)):
        ui.sent.clear()
        ui._handle_update(_press(data, chat=chat, user="8"))
        assert not ui.sent
        ui._handle_update(_press(data, chat=chat))
        for th in threading.enumerate():
            if th.name == "paper-list":
                th.join()
        assert [x[0] for x in ui.sent] == [chat, chat]
        assert f"ОТКРЫТЫ: {n}" in ui.sent[0][1] and "сейчас +0.5%" in ui.sent[0][1] and "ЗАКРЫЛИСЬ: 0" in ui.sent[1][1]
    ui._handle_update(_press("rev_stats"))
    assert "ИТОГИ" in ui.sent[-1][1]


def test_scanner_money_is_counted_like_on_the_key_bots():
    text = PB.money_text([{"win": 1, "tp": 1.2, "sl": 3.0}, {"win": 0, "tp": 1.2, "sl": 3.0}])
    assert "$395.53" in text and "старт $400" in text and "$10, плечо 20" in text


def test_rule_signals_do_not_pay_the_worse_entry_twice():
    rows = [{"win": 1, "tp": 2.0, "sl": 5.0}]
    assert "$403.63" in PB.money_text(rows) and "$403.73" in PB.money_text(rows, 0.05)
