"""2026-12-27: the three signal groups send only signals with a divergence tick; a button in each group brings all of them back."""
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pytest

from ai_trader_v2 import pattern_scanner as P
from ai_trader_v2 import reversal_scanner as RS
from ai_trader_v2 import rule_scanner as Q
from ai_trader_v2.telegram_ui import KV_PATTERNS_CHAT, KV_RULES_CHAT, KV_SCANNER_CHAT
from tests.test_rule_scanner import _flat
from tests.test_scanner_group import _Journal, _press, _ui

DIV = ((60, ("RSI",)),)
NAMES = ["COINUSDT", "BTCDUSDT", "NONEUSDT", "WRONGUSDT"]  # own divergence, only Bitcoin's, none, Bitcoin against


def _rules():
    x = Q.RuleSignal("COINUSDT", -1, "Д2", 1440, 100.0, 0, DIV)
    sig = [x, replace(x, symbol="BTCDUSDT", div=()), replace(x, symbol="NONEUSDT", div=(), side=1)]
    res = {"slot": 0, "signals": sig, "checked": 3, "errors": [], "k15": {n: _flat(5) for n in NAMES}, "btc_div": {1: (), -1: DIV}}
    sent, j = [], _Journal()
    return Q.RuleScanner(Q.RuleConfig(enabled=True, only_div=True), j, sent.append, None, mock.Mock(klines=lambda *a: _flat(5))), Q, res, sent, ["NONEUSDT"]


def _patterns():
    x = P.PatSignal("COINUSDT", -1, P.DOJI, 240, 100.0, 97.0, 104.0, 3.0, 4.0, 5, 2.0, -1, DIV, {1: (), -1: ()})
    sig = [x, replace(x, symbol="BTCDUSDT", div=(), btc_div={1: (), -1: DIV}), replace(x, symbol="NONEUSDT", div=None, btc_div=None),
           replace(x, symbol="WRONGUSDT", div=(), btc_div={1: DIV, -1: ()})]
    res = {"slot": 0, "signals": sig, "checked": 4, "errors": [], "btc": {}}
    sent, j = [], _Journal()
    return P.PatternScanner(P.PatternConfig(enabled=True, only_div=True), j, sent.append, None, mock.Mock()), P, res, sent, ["NONEUSDT", "WRONGUSDT"]


@pytest.mark.parametrize("make", [_rules, _patterns])
def test_only_signals_with_a_tick_and_back(make):
    sc, mod, res, sent, dropped = make()
    everything = list(res["signals"])
    with mock.patch.object(mod, "scan", side_effect=lambda *a: dict(res)):
        assert [x.symbol for x in sc.run(0)] == ["COINUSDT", "BTCDUSDT"]
        assert not any(n[:-4] in t for n in dropped for t in sent)
        assert "нет дивергенции, не отправлены: " + RS._names(dropped) in sc.status()
        assert {t["s"] for t in json.loads(sc.journal.kv[mod.KV_OPEN])} == {"COINUSDT", "BTCDUSDT"}
        sc.journal.kv[mod.KV_OPEN] = "[]"
        sc.set_only_div(False)
        assert len(sc.run(900_000)) == len(everything)


def test_skaner_filter_and_back():
    from tests.test_reversal_scanner import CFG1, _Api, _k4, SLOT, _wait, VikaJournal
    with tempfile.TemporaryDirectory() as d:
        j, sent = VikaJournal(Path(d) / "j.db"), []
        x = RS.scan(_Api(_k4()), SLOT, RS.ScanConfig(enabled=True))["signals"][0]
        x = replace(x, ok_div=False, ok_btc=False)
        res = lambda *a, **k: {"slot": SLOT, "checked": 4, "failed": 0, "btc_pct": 0.0, "errors": [], "no_taker": [], "no_oi": [], "rejected": {},
                               "weak": [replace(x, symbol="WEAKUSDT")],
                               "signals": [replace(x, symbol="COINUSDT", ok_div=True, div=((60, ("RSI",), 5),)),
                                           replace(x, symbol="BTCDUSDT", ok_btc=True, btc_div=((60, ("RSI",), 0),)), replace(x, symbol="NONEUSDT")]}
        sc = RS.ReversalScanner(CFG1, j, sent.append, api=_Api(_k4()))
        rules = sc._rules()
        with mock.patch.object(RS, "scan", side_effect=res):
            assert sc.run_now(); _wait(sc)
            text = "\n".join(sent)
            assert "COIN" in text and "BTCD" in text and "NONE" not in text and "WEAK" not in text
            assert "нет дивергенции: NONE, WEAK" in RS.status_report([sc], [], SLOT)
            sent.clear(); sc.set_only_div(False)
            assert sc.run_now(); _wait(sc)
            assert "NONE" in "\n".join(sent) and "WEAK" in "\n".join(sent)
        assert sc._rules() == rules  # pressing the button does not send the last candle again


def test_buttons_in_all_three_groups():
    ui = _ui()
    ui.rule_scanner = Q.RuleScanner(Q.RuleConfig(enabled=True, only_div=True), ui.journal, lambda t: None)
    ui.pattern_scanner = P.PatternScanner(P.PatternConfig(enabled=True, only_div=True), ui.journal, lambda t: None)
    ui.rev_scanner = RS.ReversalScanner(RS.ScanConfig(enabled=True, only_div=True), ui.journal, lambda t: None)
    ui.rev_big = {"1d": RS.ReversalScanner(RS.ScanConfig(enabled=True, tf_min=1440, only_div=True), ui.journal, lambda t: None)}
    for key, chat in ((KV_SCANNER_CHAT, "-100"), (KV_RULES_CHAT, "-200"), (KV_PATTERNS_CHAT, "-300")):
        ui.journal.set_kv(key, chat)
    for data, chat, sc in (("rev_div", "-100", ui.rev_scanner), ("rule_div", "-200", ui.rule_scanner), ("pat_div", "-300", ui.pattern_scanner)):
        ui._handle_update(_press(data, chat=chat, user="8"))
        assert sc.only_div()  # a stranger changes nothing
        ui._handle_update(_press(data, chat=chat))
        assert not sc.only_div() and "Только с дивергенцией: ВЫКЛ" in str(ui.edited[-1][2])
        assert ui.edited[-1][0] == chat
    assert not ui.rev_big["1d"].only_div()  # one switch for every timeframe of /skaner
    ui._handle_update(_press("rule_div", chat="-200"))
    assert ui.rule_scanner.only_div() and not ui.pattern_scanner.only_div()


def test_live_config_has_it_on_everywhere():
    c = json.loads((Path(P.__file__).parent / "config_ai_trader.json").read_text())
    own = [k for k in c if k.startswith("reversal_scanner")] + ["rule_scanner", "pattern_scanner"]
    assert len(own) == 7 and all(c[k]["only_div"] is True for k in own)
