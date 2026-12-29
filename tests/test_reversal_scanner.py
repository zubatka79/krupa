import tempfile
import time
from pathlib import Path

import numpy as np

from ai_trader_v2 import reversal_scanner as RS
from ai_trader_v2.journal import VikaJournal
from tests.test_v2_clean_and_audit_hardening import _load_cfg

H4 = RS.H4_MS
SLOT = 1_798_000_000_000 // H4 * H4
CFG = RS.ScanConfig(enabled=True)


def _k4(up=False, last=(90.0, 90.6, 88.0, 90.1, 40.0)):
    """flat market, one big red candle, then a doji; up=True mirrors it"""
    n = 100
    k = np.zeros((n, 6))
    k[:, 0] = SLOT - H4 * np.arange(n, 0, -1)
    k[:, 1] = k[:, 4] = 100.0
    k[:, 2], k[:, 3], k[:, 5] = 100.5, 99.5, 50.0
    k[-2, 1:] = [100.0, 100.2, 89.5, 90.0, 100.0]
    k[-1, 1:] = last
    if up:
        o, h, l, c = (200 - k[:, i] for i in (1, 3, 2, 4))
        k[:, 1], k[:, 2], k[:, 3], k[:, 4] = o, h, l, c
    return k


class _Api:
    def __init__(self, k4, fail=()):
        self.k4, self.fail = k4, fail

    def klines(self, s, minutes, end, limit=200):
        if s in self.fail:
            raise RuntimeError("timeout")
        if s == "BTCUSDT":
            st = minutes * 60_000
            return np.array([[end - i * st, 1, 1, 1, 99.9 if i == 1 else 100.0, 1] for i in range(limit, 0, -1)])
        if minutes == 60:
            k = np.zeros((100, 6)); k[:, 0] = SLOT - RS.H1_MS * np.arange(100, 0, -1); k[:, 1:5] = 100.0
            return k
        return self.k4

    def symbols(self):
        return ["AAAUSDT", "BBBUSDT", "CCCUSDT", "SMALLUSDT", "NODATAUSDT"]

    def turnovers(self):
        return {"AAAUSDT": 9e6, "BBBUSDT": 6e6, "CCCUSDT": 5e6, "SMALLUSDT": 4.9e6}


def test_patterns_both_sides():
    assert RS.find_pattern(_k4(), CFG) == (1, "доджи")
    assert RS.find_pattern(_k4(up=True), CFG) == (-1, "доджи")
    assert RS.find_pattern(_k4(last=(90.0, 90.7, 87.0, 90.6, 40.0)), CFG) == (1, "молот")
    assert RS.find_pattern(_k4(up=True, last=(90.0, 90.7, 87.0, 90.6, 40.0)), CFG) == (-1, "перевёрнутый молот")
    assert RS.find_pattern(_k4(last=(90.0, 93.0, 89.8, 92.8, 40.0)), CFG) is None
    small = _k4(); small[-2, 4] = 99.8
    assert RS.find_pattern(small, CFG) is None


def test_scan_levels_and_message():
    res = RS.scan(_Api(_k4(), fail=("CCCUSDT",)), SLOT, CFG)
    assert res["checked"] == 2 and res["failed"] == 1 and [x.symbol for x in res["signals"]] == ["AAAUSDT", "BBBUSDT"]
    x = res["signals"][0]
    assert x.side == "LONG" and x.take == 95.0 and abs(x.stop - 88.0 * 0.999) < 1e-9
    assert (x.ok_vol, x.ok_rsi, x.ok_btc, x.ok_div) == (True, True, False, False) and x.confirmations == 2
    txt = "\n".join(RS.format_messages(res, CFG))
    assert "ЛОНГ" in txt and "сила <b>2/10</b>" in txt and txt.count("нет данных") == 2 and "SMALL" not in txt and "не торгует" in txt
    assert not RS.scan(_Api(_k4()), SLOT, RS.ScanConfig(enabled=True, min_confirmations=4))["signals"]


def test_long_list_is_split_and_empty_is_short():
    s = RS.scan(_Api(_k4()), SLOT, CFG)["signals"][0]
    parts = RS.format_messages({"slot": SLOT, "checked": 400, "failed": 0, "btc_pct": 0.0, "signals": [s] * 50}, CFG)
    assert len(parts) == 1 + 10 + 1 and all(len(p) <= 3800 for p in parts)      # summary, ten cards, the other ten in one list
    assert "Сигналов: <b>50</b>" in parts[0] and "ЛОНГ" not in parts[0] and all(p.count("ЛОНГ") == 1 and len(p) < 500 for p in parts[1:11])
    assert parts[11].count("ЛОНГ") == 10 and "Ещё сигналы" in parts[11] and "ликвидац" not in "".join(parts)
    assert "Сигналов нет" in RS.format_messages({"slot": SLOT, "checked": 400, "failed": 0, "btc_pct": 0.0, "signals": []}, CFG)[0]


def test_only_crypto_usdt_perps():
    ok = {"baseCoin": "SOL", "quoteCoin": "USDT", "contractType": "LinearPerpetual", "status": "Trading", "symbolType": ""}
    assert RS.is_altcoin_perp(ok) and RS.is_altcoin_perp({**ok, "symbolType": "innovation"})
    for bad in ({"symbolType": "stock"}, {"symbolType": "commodity"}, {"symbolType": "etf"}, {"symbolType": "forex"}, {"baseCoin": "BTC"},
                {"baseCoin": "XAUT"}, {"quoteCoin": "USDC"}, {"contractType": "LinearFutures"}, {"status": "PreLaunch"}):
        assert not RS.is_altcoin_perp({**ok, **bad})


def _wait(sc):
    for _ in range(200):
        if not sc._running:
            return
        time.sleep(0.01)


def test_schedule_once_per_candle_and_switch():
    with tempfile.TemporaryDirectory() as d:
        j = VikaJournal(Path(d) / "j.db"); sent = []
        sc = RS.ReversalScanner(CFG, j, sent.append, api=_Api(_k4()))
        assert not sc.tick(SLOT + 60_000)  # too early after the close
        assert sc.tick(SLOT + 300_000); _wait(sc)
        assert sent and not sc.tick(SLOT + 330_000)  # once per candle
        assert sc.due_slot(SLOT + H4 + 300_000) == SLOT + H4
        assert sc.due_slot(SLOT + 2 * H4 + 2 * 3_600_000) is None  # stale candle after a long downtime is skipped
        sc.set_on(False)
        assert not sc.is_on() and not sc.tick(SLOT + 3 * H4 + 300_000)


def test_failure_is_reported_once_and_does_not_raise():
    class Bad(_Api):
        def symbols(self):
            raise RuntimeError("HTTP 403")

    with tempfile.TemporaryDirectory() as d:
        j = VikaJournal(Path(d) / "j.db"); sent = []
        sc = RS.ReversalScanner(CFG, j, sent.append, api=Bad(_k4()))
        for _ in range(3):
            sc._next_try_ms = 0
            sc.tick(SLOT + 300_000); _wait(sc)
        sc._next_try_ms = 0
        assert len(sent) == 1 and "403" in sent[0] and not sc.tick(SLOT + 300_000)


def test_config_on_for_bybit():
    c = RS.ScanConfig.from_cfg(_load_cfg()["reversal_scanner"])
    assert c.enabled and c.min_confirmations == 2 and c.min_turnover_usd == 1e6 and c.big_body_atr == 0.5 and c.tail_rejection and not RS.ScanConfig.from_cfg(None).enabled


def test_status_buttons():
    from types import SimpleNamespace
    from ai_trader_v2.telegram_ui import VikaTelegramUI
    with tempfile.TemporaryDirectory() as d:
        j = VikaJournal(Path(d) / "j.db")
        sc = RS.ReversalScanner(CFG, j, lambda t: None, api=_Api(_k4()))
        said = []
        ui = SimpleNamespace(journal=j, rev_scanner=sc, _news_freezes=lambda: [], cfg={}, executor=None,
                             is_authorized=lambda *a: True, _answer_callback=lambda i, t="": said.append(t), format_status=lambda: "s",
                             edit_message_text=lambda *a, **k: None, send_message=lambda *a, **k: None)
        ui._status_inline_keyboard = lambda: VikaTelegramUI._status_inline_keyboard(ui)
        for _n in ("scanner_chat", "_scanner_rows", "_handle_scanner_chat", "_handle_callback", "_handle_message", "_scanner_panel_reply"):
            setattr(ui, _n, getattr(VikaTelegramUI, _n).__get__(ui))
        btn = lambda: [b for r in ui._status_inline_keyboard()["inline_keyboard"] for b in r if b["callback_data"].startswith("rev_")]
        press = lambda c: VikaTelegramUI._handle_update(ui, {"callback_query": {"id": "c", "data": c, "from": {"id": 1}, "message": {"chat": {"id": 1}, "message_id": 5}}})
        assert [b["callback_data"] for b in btn()] == ["rev_toggle", "rev_now", "rev_test", "rev_div", "rev_trades", "rev_stats"] and btn()[0]["text"].endswith(": ВКЛ")
        press("rev_toggle")
        assert not sc.is_on() and btn()[0]["text"].endswith("ВЫКЛ")
        press("rev_now"); _wait(sc)
        assert "пару минут" in said[-1]


def test_test_run_shows_only_the_last_candle_and_names():
    k = _k4()
    k[-4, 1:] = [100.0, 100.2, 89.5, 90.0, 100.0]   # an older pattern must not be shown
    k[-3, 1:] = [90.0, 90.6, 88.0, 90.1, 40.0]
    res = RS.scan(_Api(k), SLOT, RS.ScanConfig(enabled=True, big_body_atr=0.5, min_confirmations=1), test=True)
    assert len(res["signals"]) == 3 and {x.entry for x in res["signals"]} == {90.1}
    txt = "\n".join(RS.format_messages(res, CFG))
    assert "ТЕСТ СКАНЕРА | свеча закрылась" in txt and "не для входа" in txt and txt.count("https://www.bybit.com/trade/usdt/AAAUSDT") == 2 and "Доджи: <a href" in txt
    assert "Доджи: <a" not in RS.format_messages(RS.scan(_Api(k), SLOT, CFG), CFG)[0]
    with tempfile.TemporaryDirectory() as d:
        j = VikaJournal(Path(d) / "j.db"); sent = []
        sc = RS.ReversalScanner(CFG, j, sent.append)
        real = _Api(k)
        now = int(time.time() * 1000) // H4 * H4
        sc.api = type("A", (), {"klines": lambda self, s, m, e, limit=200: (lambda q: np.c_[q[:, 0] + now - SLOT, q[:, 1:]])(real.klines(s, m, SLOT, limit)),
                                "symbols": lambda self: real.symbols(), "turnovers": lambda self: real.turnovers()})()
        assert sc.run_now(test=True); _wait(sc)
        assert "ТЕСТ" in sent[0] and j.get_kv(RS.KV_SLOT, "") in ("", None)


def test_changed_rules_rescan_the_last_candle_once():
    with tempfile.TemporaryDirectory() as d:
        j = VikaJournal(Path(d) / "j.db"); sent = []
        j.set_kv(RS.KV_SLOT, str(SLOT))  # already scanned with the old rules, no rules stored yet
        sc = RS.ReversalScanner(CFG, j, sent.append, api=_Api(_k4()))
        late = SLOT + 2 * 3_600_000
        assert sc.tick(late); _wait(sc)
        assert sent and not sc.tick(late + 60_000)
        assert not RS.ReversalScanner(CFG, j, sent.append, api=_Api(_k4())).tick(late + 60_000)  # a restart does not repeat it
        assert RS.ReversalScanner(RS.ScanConfig(enabled=True, big_body_atr=1.4), j, sent.append).due_slot(late + 60_000) == SLOT


def test_star_goes_first():
    from dataclasses import replace
    a = RS.scan(_Api(_k4()), SLOT, CFG)["signals"][0]
    assert "⭐" not in RS.format_messages({"slot": SLOT, "checked": 3, "failed": 0, "btc_pct": 0.0, "signals": [a]}, CFG)[0]

    class Div(_Api):  # 1h divergence only for BBB
        def klines(self, s, minutes, end, limit=200):
            k = super().klines(s, minutes, end, limit)
            if minutes == 60 and s == "BBBUSDT":  # two bottoms: the price goes lower, the indicators do not
                t = _two_tops()
                o, h, l, c = (200 - t[:, i] for i in (1, 3, 2, 4))
                t[:, 1], t[:, 2], t[:, 3], t[:, 4] = o, h, l, c
                t[:, 0] = SLOT - RS.H1_MS * np.arange(len(t), 0, -1)
                return t
            return k
    res = RS.scan(Div(_k4()), SLOT, CFG)
    assert res["signals"][0].symbol == "BBBUSDT" and res["signals"][0].ok_div and res["signals"][0].confirmations == 3
    cards = RS.format_messages(res, CFG)[1:]
    assert "BBB" in cards[0] and "⭐" in cards[0] and "дивер на монете: 1ч RSI+MACD" in cards[0] and not any("⭐" in c for c in cards[1:])


H1 = RS.H1_MS
CFG1 = RS.ScanConfig.from_cfg(_load_cfg()["reversal_scanner_1h"])


class _Api1(_Api):
    """1h candles; asks for the 15m divergence are counted"""
    asked = 0

    def klines(self, s, minutes, end, limit=200):
        if s == "BTCUSDT":
            return super().klines(s, minutes, end, limit)
        if minutes == 60:
            k = self.k4.copy(); k[:, 0] = end - H1 * np.arange(len(k), 0, -1)
            return k
        assert minutes in (15, 240)
        if minutes == 240:  # one more chart for the divergence; a failure there does not cost the signal
            raise RuntimeError("timeout")
        type(self).asked += 1
        k = np.zeros((100, 6)); k[:, 0] = end - 900_000 * np.arange(100, 0, -1); k[:, 1:5] = 100.0
        return k


def test_hourly_scan_is_separate_and_reports_empty():
    assert CFG1.enabled and CFG1.tf_min == 60 and CFG1.div_tf_min == 15 and CFG1.big_body_atr == 0.5 and CFG1.send_empty
    with tempfile.TemporaryDirectory() as d:
        j = VikaJournal(Path(d) / "j.db"); sent = []
        h1 = RS.ReversalScanner(CFG1, j, sent.append, api=_Api1(_k4()))
        assert h1.only_div()
        h1.set_only_div(False)  # these candles have no divergence
        t = SLOT + H1
        assert not h1.tick(t + 2_000) and h1.tick(t + 130_000); _wait(h1)
        assert "РАЗВОРОТЫ 1 ЧАС" in sent[0] and "· <b>1 ЧАС</b>" in sent[1] and "RSI" in sent[1] and _Api1.asked == 4  # turnover from 1M: the 4.9M coin is scanned too
        assert not h1.tick(t + 200_000) and h1.due_slot(t + H1 + 130_000) == t + H1 and h1.due_slot(t + 2 * H1 + 40 * 60_000) is None
        flat = _k4(); flat[-2, 1:] = [100.0, 100.5, 99.5, 100.0, 50.0]
        n = len(sent); h1.api = _Api1(flat)
        assert h1.tick(t + 3 * H1 + 130_000); _wait(h1)
        assert len(sent) == n + 1 and "Сигналов нет" in sent[-1] and int(j.get_kv(h1.kv_slot)) == t + 3 * H1
        assert not h1.tick(t + 3 * H1 + 200_000)  # once per candle
        h1.set_on(False)
        h4 = RS.ReversalScanner(CFG, j, sent.append, api=_Api(_k4()))
        assert h4.is_on() and not h1.is_on() and h4.due_slot(SLOT + 300_000) == SLOT


def test_only_candles_with_one_percent_net():
    for name in ("reversal_scanner", "reversal_scanner_1h"):
        c = RS.ScanConfig.from_cfg(_load_cfg()[name])
        assert c.min_body_pct == 2.0 and c.min_take_pct == 1.0 and c.min_turnover_usd == 1e6
    c = RS.ScanConfig(enabled=True, min_body_pct=2.5, min_take_pct=1.2)
    calm = _k4()
    calm[:-2, 2], calm[:-2, 3] = 100.1, 99.9                      # a calm coin: 2% is big for it, but too small for us
    calm[-2, 1:] = [100.0, 100.1, 97.9, 98.0, 100.0]; calm[-1, 1:] = [98.0, 98.2, 97.6, 98.01, 40.0]
    assert RS.find_pattern(calm, RS.ScanConfig(enabled=True)) and RS.find_pattern(calm, c) is None
    calm[-2, 1:] = [100.0, 100.1, 97.2, 97.4, 100.0]; calm[-1, 1:] = [97.4, 97.6, 97.0, 97.41, 40.0]
    assert RS.find_pattern(calm, c) == (1, "доджи")
    assert all(x.take_pct >= 1.2 for x in RS.scan(_Api(calm), SLOT, c)["signals"]) and RS.scan(_Api(calm), SLOT, c)["signals"]


def test_long_tail_on_heavy_volume_counts_like_bsb():
    c = RS.ScanConfig.from_cfg(_load_cfg()["reversal_scanner"])
    k = np.zeros((100, 6)); k[:, 0] = SLOT - H4 * np.arange(100, 0, -1)
    p = 0.05 * 1.003 ** np.arange(100)                            # steady growth, RSI high
    k[:, 1], k[:, 4], k[:, 2], k[:, 3], k[:, 5] = p, p * 1.003, p * 1.028, p * 0.98, 4.0
    o = p[98]
    k[98, 1:] = [o, o * 1.036, o * 0.98, o * 1.032, 10.0]         # +3.2%, about 0.65 of the usual range
    e = o * 1.032
    k[99, 1:] = [e, e * 1.08, e * 0.973, e * 1.0002, 30.0]        # doji, long upper tail, three times the volume
    assert RS.find_pattern(k, RS.ScanConfig(enabled=True, big_body_atr=0.8)) is None
    assert RS.find_pattern(k, c) == (-1, "доджи")
    x = RS.build_signal("BSBUSDT", k, None, 0.87, 3e6, -1, "доджи", c)
    assert x is not None and x.side == "SHORT" and x.rejected and (x.ok_vol, x.ok_rsi, x.ok_btc) == (True, True, False)
    assert "✅ объём, длинный хвост" in RS.format_messages({"slot": SLOT, "checked": 1, "failed": 0, "btc_pct": 0.87, "signals": [x]}, c)[1]
    k[99, 2], k[99, 3] = e * 1.02, e * 0.96                       # no long upper tail: heavy volume is a minus again
    y = RS.build_signal("BSBUSDT", k, None, 0.87, 3e6, -1, "доджи", c)
    assert y.confirmations == 1 and not y.ok_vol and not y.rejected
    assert CFG1.tail_rejection


def test_weak_signals_go_below():
    from dataclasses import replace
    c = RS.ScanConfig.from_cfg(_load_cfg()["reversal_scanner"])
    assert c.max_weak == 5 and CFG1.max_weak == 5
    good = RS.scan(_Api(_k4()), SLOT, c)["signals"][0]
    weak = [replace(good, symbol=f"W{i}USDT", ok_rsi=False, ok_btc=False, turnover=float(i)) for i in range(7)]
    base = {"slot": SLOT, "checked": 99, "failed": 0, "btc_pct": 0.0}
    txt = "\n".join(RS.format_messages({**base, "signals": [good], "weak": weak}, c))
    assert txt.index("AAA") < txt.index("Слабые") < txt.index("W0") and "слабых: 7" in txt and "W4" in txt and "W5" not in txt and "🟢 ЛОНГ" in txt
    only = RS.format_messages({**base, "signals": [], "weak": weak[:1]}, c)
    assert "Сигналов: <b>0</b>, слабых: 1" in only[0] and "Слабые" in only[1] and "✅" not in only[1] and "объём 40%" in only[1]
    assert "Сигналов нет." in RS.format_messages({**base, "signals": [], "weak": []}, c)[0]
    # DNA: one confirmation (volume) goes to the weak list, nothing is lost and nothing is shown twice
    k = _k4(last=(90.0, 90.6, 88.0, 90.1, 40.0)); k[:-2, 1:5] *= 0.6
    res = RS.scan(_Api(k), SLOT, replace(c, min_confirmations=4))
    assert not res["signals"] and all(x.confirmations == 3 for x in res["weak"])


def test_day_week_month_candle_times():
    from datetime import datetime, timezone
    ms = lambda *a: int(datetime(*a, tzinfo=timezone.utc).timestamp() * 1000)
    now = ms(2026, 12, 24, 17, 30)
    assert RS.last_close(now, RS.D_MIN) == ms(2026, 12, 24)
    assert RS.last_close(now, RS.W_MIN) == ms(2026, 12, 21)  # Monday
    assert RS.last_close(now, RS.MONTH_MIN) == ms(2026, 12, 1)
    assert RS.close_time(ms(2026, 12, 1), RS.MONTH_MIN) == ms(2027, 1, 1)
    assert RS.close_time(ms(2026, 11, 1), RS.MONTH_MIN) == ms(2026, 12, 1)


def test_day_week_month_scan_and_text():
    from datetime import datetime, timezone
    now = int(datetime(2026, 12, 24, 17, 30, tzinfo=timezone.utc).timestamp() * 1000)

    def rows(end, minutes, data):
        ends, t = [], end
        for _ in data:
            o = RS.last_close(t - 1, minutes)
            ends.append(o); t = o
        k = data.copy(); k[:, 0] = ends[::-1]
        return k

    class Api(_Api):
        def klines(self, s, minutes, end, limit=200):
            end = RS.last_close(end, minutes)
            if s == "BTCUSDT":
                return rows(end, minutes, np.tile([0, 100.0, 100, 100, 100, 1], (limit, 1)))
            if minutes == self.tf:
                return rows(end, minutes, self.k4)
            return rows(end, minutes, np.tile([0, 100.0, 100, 100, 100, 1], (100, 1)))

    for name, label in (("1d", "1 ДЕНЬ"), ("1w", "1 НЕДЕЛЯ"), ("1mo", "1 МЕСЯЦ")):
        c = RS.ScanConfig.from_cfg(_load_cfg()[f"reversal_scanner_{name}"])
        assert c.enabled and c.send_empty
        api = Api(_k4()[-c.min_bars:]); api.tf = c.tf_min
        res = RS.scan(api, RS.last_close(now, c.tf_min), c)
        assert res["signals"], name
        assert f"· <b>{label}</b>" in "".join(RS.format_messages(res, c))
        with tempfile.TemporaryDirectory() as d:
            j = VikaJournal(Path(d) / "j.db"); sent = []
            sc = RS.ReversalScanner(c, j, sent.append, api=api)
            assert sc.tick(now); _wait(sc)
            assert sent and not sc.tick(now + 60_000)


def test_day_week_month_buttons():
    from types import SimpleNamespace
    from ai_trader_v2.telegram_ui import VikaTelegramUI
    with tempfile.TemporaryDirectory() as d:
        j = VikaJournal(Path(d) / "j.db")
        big = {k: RS.ReversalScanner(RS.ScanConfig.from_cfg(_load_cfg()[f"reversal_scanner_{k}"]), j, lambda t: None) for k in ("1d", "1w", "1mo")}
        ui = SimpleNamespace(journal=j, rev_big=big, _news_freezes=lambda: [], cfg={}, executor=None,
                             is_authorized=lambda *a: True, _answer_callback=lambda *a: None, format_status=lambda: "s",
                             edit_message_text=lambda *a, **k: None, send_message=lambda *a, **k: None)
        ui._status_inline_keyboard = lambda: VikaTelegramUI._status_inline_keyboard(ui)
        for _n in ("scanner_chat", "_scanner_rows", "_handle_scanner_chat", "_handle_callback", "_handle_message", "_scanner_panel_reply"):
            setattr(ui, _n, getattr(VikaTelegramUI, _n).__get__(ui))
        btn = lambda: [b for r in ui._status_inline_keyboard()["inline_keyboard"] for b in r if b["callback_data"].startswith("revb_")]
        assert [b["callback_data"] for b in btn()] == ["revb_toggle", "revb_1d", "revb_1w", "revb_1mo"]
        VikaTelegramUI._handle_update(ui, {"callback_query": {"id": "c", "data": "revb_toggle", "from": {"id": 1}, "message": {"chat": {"id": 1}, "message_id": 5}}})
        assert not any(x.is_on() for x in big.values()) and btn()[0]["text"].endswith("ВЫКЛ")


def test_two_and_three_figures_in_a_row():
    from dataclasses import replace
    two = _k4()
    two[-3, 1:] = [100.0, 100.2, 89.5, 90.0, 100.0]   # big red, doji, doji
    two[-2, 1:] = [90.0, 90.6, 86.0, 90.1, 40.0]
    assert RS.find_pattern(two, CFG) == (1, "2 доджи подряд")
    x = RS.build_signal("AAAUSDT", two, None, 0.0, 9e6, 1, "2 доджи подряд", CFG)
    assert x.take == 95.0 and abs(x.stop - 86.0 * 0.999) < 1e-9  # the lowest tail of the two
    three = _k4()
    three[-4, 1:] = [100.0, 100.2, 89.5, 90.0, 100.0]
    three[-3, 1:] = [90.0, 90.7, 87.0, 90.6, 40.0]
    three[-2, 1:] = [90.0, 90.7, 87.0, 90.6, 40.0]
    assert RS.find_pattern(three, CFG) == (1, "молот + молот + доджи")
    assert RS.find_pattern(three, replace(CFG, max_figures=2)) is None
    hammers = three.copy(); hammers[-1, 1:] = [90.0, 90.7, 87.0, 90.6, 40.0]
    assert RS.find_pattern(hammers, CFG) == (1, "3 молота подряд")
    broken = two.copy(); broken[-2, 1:] = [90.0, 93.0, 89.8, 92.8, 40.0]  # an ordinary candle in between
    assert RS.find_pattern(broken, CFG) is None       # it is itself a big candle, but the doji's shadow is not above it
    broken[-1, 1:] = [92.8, 95.0, 92.0, 92.85, 40.0]
    assert RS.find_pattern(broken, CFG) == (-1, "доджи")  # a new single pattern


def test_report_shows_delay_and_why_not_sent():
    from dataclasses import replace
    with tempfile.TemporaryDirectory() as d:
        j = VikaJournal(Path(d) / "j.db"); sent = []
        cfg = replace(CFG, min_take_pct=50.0)
        sc = RS.ReversalScanner(cfg, j, sent.append, api=_Api(_k4(), fail=("CCCUSDT",)))
        assert "ещё не проверял" in RS.status_report([sc], [], SLOT + 10_000)
        assert sc.tick(SLOT + 300_000); _wait(sc)
        txt = RS.status_report([sc], ["24.12 20:00 тест"], SLOT + 300_000)
        assert "цель меньше 50%: AAA, BBB" in txt and "не загрузились: CCC" in txt and "24.12 20:00 тест" in txt and "после закрытия" in txt
        class Bad(_Api):
            def symbols(self):
                raise RuntimeError("HTTP 403")
        sc.api = Bad(_k4())
        assert sc.tick(SLOT + H4 + 300_000); _wait(sc)
        assert "ошибка проверки" in RS.status_report([sc], [], SLOT + H4 + 300_000)


def test_fast_after_close():
    for name in ("", "_1h", "_1d", "_1w", "_1mo"):
        assert RS.ScanConfig.from_cfg(_load_cfg()["reversal_scanner" + name]).delay_sec <= 10


def _two_tops(bulge=False):
    """A rise to 100, a pullback to 90, then a slower second rise to 102: price higher, momentum lower."""
    c = np.r_[80.0 + np.tile([0.3, -0.3], 25), np.linspace(80, 100, 8), np.linspace(98, 90, 6), np.linspace(91, 102, 14), [100.0, 99.0]]
    if bulge:
        c[68] = 109.0  # a candle sticking out above the line between the two tops
    k = np.zeros((len(c), 6))
    k[:, 0] = RS.H1_MS * np.arange(len(c))
    k[:, 1] = k[:, 4] = c
    k[:, 2], k[:, 3] = c + 0.2, c - 0.2
    return k


def _since(k, back=4):
    return k[-back, 0]  # the pattern started `back` candles ago


def test_divergence_two_tops_and_mirrored_bottoms():
    k = _two_tops()
    names, gap = RS.find_divergence(k, -1, _since(k))
    assert "RSI" in names and gap >= 4
    low = _two_tops()
    o, h, l, c = (200 - low[:, i] for i in (1, 3, 2, 4))
    low[:, 1], low[:, 2], low[:, 3], low[:, 4] = o, h, l, c
    assert "RSI" in RS.find_divergence(low, 1, _since(low))[0]
    assert not RS.find_divergence(k[-40:], -1, _since(k))[0]  # too little history


def test_divergence_line_must_not_be_crossed():
    k, bulge = _two_tops(), _two_tops(bulge=True)
    assert RS.find_divergence(bulge, -1, _since(bulge))[1] != RS.find_divergence(k, -1, _since(k))[1]


def test_divergence_that_already_played_out_is_not_counted():
    k = _two_tops()
    tail = np.tile(k[-1], (12, 1))  # the price fell from the second top, then the pattern came later
    tail[:, 0] = k[-1, 0] + RS.H1_MS * np.arange(1, 13)
    tail[:, 1] = tail[:, 4] = np.linspace(97, 88, 12)
    tail[:, 2], tail[:, 3] = tail[:, 4] + 0.2, tail[:, 4] - 0.2
    old = np.vstack([k, tail])
    assert not RS.find_divergence(old, -1, _since(old))[0]


def test_four_hour_scan_looks_at_three_timeframes():
    k4 = _k4()
    low = {m: np.array([[SLOT - m * 60_000 * i, 100, 100, 100, 100, 1] for i in range(100, 0, -1)], float) for m in (15, 60)}
    x = RS.build_signal("AAAUSDT", k4, low[60], 0.0, 1e7, 1, "доджи", CFG, low[15])
    assert [tf for tf, _, _ in x.div] == [15, 60, 240]


def test_shadow_must_go_beyond_the_big_candle():
    doji, hammer = (90.0, 90.6, 89.6, 90.05, 40.0), (90.0, 90.12, 89.55, 90.1, 40.0)  # the big candle's low is 89.5
    for last, name, mirrored in ((doji, "доджи", "доджи"), (hammer, "молот", "перевёрнутый молот")):
        for up, side, shape in ((False, 1, name), (True, -1, mirrored)):
            k = _k4(up=up, last=last)
            assert RS.candle_shape(k[-1]) == shape
            assert RS.find_pattern(k, CFG) is None and RS.figures(k, CFG, any_shadow=True) == (side, [shape])
    res = RS.scan(_Api(_k4(last=doji)), SLOT, CFG)
    assert not res["signals"] and not res["weak"]
    deep = _k4(last=doji)                                  # an earlier figure reaching beyond is not enough
    deep[-3, 1:] = [100.0, 100.2, 89.5, 90.0, 100.0]; deep[-2, 1:] = [90.0, 90.6, 88.0, 90.1, 40.0]
    assert RS.find_pattern(deep, CFG) is None
    deep[-2, 1:], deep[-1, 1:] = doji, (90.0, 90.6, 88.0, 90.1, 40.0)   # the last one reaches beyond
    assert RS.find_pattern(deep, CFG) == (1, "2 доджи подряд")


def test_bitcoin_divergence_is_the_fourth_confirmation(monkeypatch):
    monkeypatch.setattr(RS, "BTC_DIV_CANDLES", {})   # about the count, not the window: the marker's bottom is 3 candles old
    class Btc(_Api):  # Bitcoin makes two bottoms on 1h candles, the indicators do not go lower
        def klines(self, s, minutes, end, limit=200):
            if s == "BTCUSDT" and minutes == 60:
                t = _two_tops()
                o, h, l, c = (200 - t[:, i] for i in (1, 3, 2, 4))
                t[:, 1], t[:, 2], t[:, 3], t[:, 4] = o, h, l, c
                t[:, 0] = SLOT - RS.H1_MS * np.arange(len(t), 0, -1)
                return t
            return super().klines(s, minutes, end, limit)
    res = RS.scan(Btc(_k4()), SLOT, CFG)
    x = res["signals"][0]
    assert x.ok_btc and not x.ok_div and x.confirmations == 3
    txt = RS.format_messages(res, CFG)[1]
    assert "✅ дивер на BTC: 1ч RSI+MACD" in txt and "дивер на монете, " in txt.split("❌")[1] and "не против" not in txt and "⭐" not in txt
    short = RS.scan(Btc(_k4(up=True)), SLOT, CFG)["signals"][0]
    assert short.side == "SHORT" and not short.ok_btc    # bottoms on Bitcoin say nothing for a short


def test_no_bitcoin_candles_is_an_error_not_a_missing_divergence():
    class NoBtc(_Api):
        retry_wait = 0.0
        def klines(self, s, minutes, end, limit=200):
            if s == "BTCUSDT" and minutes == 15:
                return np.empty((0, 6))
            return super().klines(s, minutes, end, limit)
    try:
        RS.scan(NoBtc(_k4()), SLOT, CFG)
    except RuntimeError as exc:
        assert "BTC" in str(exc)
    else:
        raise AssertionError("must fail")


def _shelf_k4(up=True):
    """two equal highs at 104, a big green candle under them, a doji that pierces 104 and closes back"""
    k = _k4()
    k[:, 1:5] = [100.0, 100.5, 99.5, 100.0]
    k[80, 2], k[88, 2] = 104.0, 104.1
    k[-2, 1:] = [100.0, 103.8, 99.9, 103.5, 100.0]
    k[-1, 1:] = [103.5, 105.5, 103.2, 103.55, 40.0]
    if not up:
        o, h, l, c = (200 - k[:, i] for i in (1, 3, 2, 4))
        k[:, 1], k[:, 2], k[:, 3], k[:, 4] = o, h, l, c
    return k


def test_level_pierced_by_the_shadow():
    level, equal = RS.level_sweep(_shelf_k4(), 1, -1)
    assert abs(level - 104.1) < 1e-9 and equal
    level, equal = RS.level_sweep(_shelf_k4(up=False), 1, 1)
    assert abs(level - 95.9) < 1e-9 and equal
    closed_above = _shelf_k4(); closed_above[-1, 4] = 104.6
    not_reached = _shelf_k4(); not_reached[-1, 2] = 104.0
    already_broken = _shelf_k4(); already_broken[93, 2] = 106.0
    for k in (closed_above, not_reached, already_broken):
        assert RS.level_sweep(k, 1, -1) == (None, False)


def test_one_earlier_top_is_a_level_too():
    k = _shelf_k4(); k[88, 2] = 100.5                       # only one top left, at 104
    assert RS.level_sweep(k, 1, -1) == (104.0, False)
    x = RS.build_signal("AAAUSDT", k, None, 0.0, 9e6, -1, "доджи", CFG)
    assert x.ok_shelf and "✅ прокол: прошлая вершина" in RS.format_messages({"slot": SLOT, "checked": 1, "failed": 0, "btc_pct": 0.0, "signals": [x]}, CFG)[1]
    low = _shelf_k4(up=False); low[88, 3] = 99.5
    assert RS.level_sweep(low, 1, 1) == (96.0, False)
    near = k.copy(); near[93, 2], near[80, 2] = 104.0, 100.5  # a top with fewer than 5 candles after it is not a level yet
    assert RS.level_sweep(near, 1, -1) == (None, False)


def test_exhaustion_signs_in_the_signal():
    class Flow(_Api):
        def taker_buy_share(self, s, minutes, start, n, price):
            assert minutes == 240 and n == 1 and start == SLOT - H4
            return {"AAAUSDT": 0.44, "BBBUSDT": 0.6}.get(s)
        def open_interest_at(self, s, moments):
            assert moments == [SLOT - 2 * H4, SLOT - H4, SLOT]
            if s == "CCCUSDT":
                raise RuntimeError("timeout")
            return {"AAAUSDT": [100.0, 96.0, 93.75], "BBBUSDT": [100.0, 98.0, 98.98]}[s]
        funding = {"AAAUSDT": 0.03, "BBBUSDT": 0.01}
    res = RS.scan(Flow(_shelf_k4()), SLOT, CFG)
    x, y, z = (next(q for q in res["signals"] + res["weak"] if q.symbol == n) for n in ("AAAUSDT", "BBBUSDT", "CCCUSDT"))
    assert x.side == "SHORT" and (x.ok_vol, x.ok_shelf, x.ok_taker, x.ok_oi) == (True,) * 4 and x.ok_flush and x.ok_funding and x.tired == 6
    assert y.ok_shelf and not y.ok_taker and not y.ok_oi and not y.ok_flush and not y.ok_funding and y.tired == 2  # more buys, new positions
    assert z.taker_buy is None and z.oi_pct is None and z.tired == 2           # no data is not a confirmation, the signal stays
    assert res["no_taker"] == ["CCCUSDT"] and res["no_oi"] == ["CCCUSDT"]
    txt = "\n".join(RS.format_messages(res, CFG))
    for part in ("✅ прокол: равные вершины", "✅ продаж 56%", "✅ интерес -2.3%", "✅ выбило шорты -4.0%", "✅ фандинг +0.030%"):
        assert part in txt
    assert "➖ нет данных: продажи, интерес, выбило шорты, фандинг" in txt


class _Resp:
    def __init__(self, data, code=200):
        self.data, self.status_code = data, code

    def json(self):
        return self.data


class _Session:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        return self.answer(url, params)


def test_binance_buyers_and_sellers():
    row = lambda t, close, vol, buy: [t, "1", "1", "1", str(close), str(vol), t + 1, "0", 5, str(buy), "0", "0"]
    ask = lambda api, sym="AAAUSDT", price=10.0: api.taker_buy_share(sym, 240, SLOT - 2 * H4, 2, price)
    good = [row(SLOT - 2 * H4, 10, 100, 30), row(SLOT - H4, 10, 300, 130)]
    se = _Session(lambda u, p: _Resp(good)); api = RS.BybitPublic(1000, se)
    assert ask(api) == 0.4 and se.calls[0][0] == RS.BINANCE_KLINES and se.calls[0][1]["interval"] == "4h"
    ask(api, "SHIB1000USDT"); ask(api, "PUMPFUNUSDT"); ask(api, "1000PEPEUSDT")
    assert [c[1]["symbol"] for c in se.calls[1:]] == ["1000SHIBUSDT", "PUMPUSDT", "1000PEPEUSDT"]
    assert ask(api, price=20.0) is None                                          # another coin under the same name
    assert ask(RS.BybitPublic(1000, _Session(lambda u, p: _Resp(good[:1])))) is None
    assert ask(RS.BybitPublic(1000, _Session(lambda u, p: _Resp({"code": -1121}, 400)))) is None

    def down(u, p):
        raise OSError("no route")
    se = _Session(down); api = RS.BybitPublic(1000, se)
    assert [ask(api) for _ in range(10)] == [None] * 10 and len(se.calls) == 3   # it gives up, the scan is not slowed down


def test_open_interest_change():
    m5 = 300_000
    def answer(u, p):
        assert u.endswith("/v5/market/open-interest") and p["intervalTime"] == "5min" and p["limit"] == 200
        rows = [{"timestamp": str(SLOT - i * m5), "openInterest": str(90 if i <= 1 else 100)} for i in range(1, 60)]  # the last point is not there yet
        return _Resp({"retCode": 0, "result": {"list": [r for r in rows if p["startTime"] <= int(r["timestamp"]) <= p["endTime"]]}})
    api = RS.BybitPublic(1000, _Session(answer))
    assert api.open_interest_at("AAAUSDT", [SLOT - H4, SLOT - RS.H1_MS, SLOT]) == [100.0, 100.0, 90.0]
    empty = RS.BybitPublic(1000, _Session(lambda u, p: _Resp({"retCode": 0, "result": {"list": []}})))
    assert empty.open_interest_at("AAAUSDT", [SLOT - H4, SLOT]) == [None, None]


def test_strength_from_one_to_ten():
    from dataclasses import replace
    x = RS.scan(_Api(_k4()), SLOT, CFG)["signals"][0]
    none = replace(x, ok_vol=False, ok_rsi=False, ok_btc=False, ok_div=False, shelf=None)
    steps = [dict(ok_vol=True), dict(ok_rsi=True), dict(ok_div=True), dict(ok_btc=True), dict(shelf=88.5), dict(taker_buy=0.6), dict(oi_pct=-1.0),
             dict(oi_big_pct=-5.0, big_volume=3.0), dict(funding=-0.02), dict(confirmed=True)]
    y, seen = none, []
    for st in steps:
        y = replace(y, **st); seen.append((y.confirmations, y.strength))
    assert seen == [(i, i) for i in range(1, 11)]
    top, low = RS.format_messages({"slot": SLOT, "checked": 1, "failed": 0, "btc_pct": 0.0, "signals": [y, x]}, CFG)[1:]
    assert "сила <b>10/10</b> ⭐" in top and "❌" not in top and "сила <b>2/10</b>" in low and "❌" in low


def _engulf_k4(short=True):
    """a rise, a green candle at the top, then a red one whose body covers it"""
    k = _k4()
    k[:, 1:5] = [100.0, 100.5, 99.5, 100.0]
    k[-2, 1:] = [100.0, 102.6, 99.8, 102.0, 50.0]
    k[-1, 1:] = [102.0, 102.4, 97.5, 98.0, 90.0]
    if not short:
        o, h, l, c = (200 - k[:, i] for i in (1, 3, 2, 4))
        k[:, 1], k[:, 2], k[:, 3], k[:, 4] = o, h, l, c
    return k


def test_engulfing_both_sides():
    assert RS.find_pattern(_engulf_k4(), CFG) == (-1, "поглощение")
    assert RS.find_pattern(_engulf_k4(short=False), CFG) == (1, "поглощение")
    not_covered = _engulf_k4(); not_covered[-1, 4] = 100.4
    same_colour = _engulf_k4(); same_colour[-2, 1:5] = [102.6, 103.0, 101.5, 102.0]
    after_doji = _engulf_k4(); after_doji[-2, 1:5] = [101.9, 102.6, 99.8, 102.0]
    not_at_the_top = _engulf_k4(); not_at_the_top[-6, 2] = 104.0
    small = _engulf_k4(); small[-2, 1:5], small[-1, 1:5] = [100.0, 100.8, 99.8, 100.7], [100.7, 100.9, 99.4, 99.6]
    for k in (not_covered, same_colour, after_doji, not_at_the_top):
        assert RS.find_pattern(k, CFG) is None
    assert RS.find_pattern(small, RS.ScanConfig(enabled=True, min_body_pct=2.0, big_body_atr=0.5)) is None


def test_engulfing_signal_and_message():
    class Flow(_Api):
        def taker_buy_share(self, s, minutes, start, n, price):
            assert n == 1 and start == SLOT - H4
            return 0.4
        def open_interest_at(self, s, moments):
            return [100.0, 100.0, 99.0]
    res = RS.scan(Flow(_engulf_k4()), SLOT, CFG)
    x = res["signals"][0]
    assert x.pattern == "поглощение" and x.side == "SHORT" and x.entry == 98.0 and x.take == 96.0  # half of its body more
    assert abs(x.stop - 102.6 * 1.001) < 1e-9 and x.ok_vol and not x.rejected                      # above both candles
    txt = RS.format_messages(res, CFG)[1]
    assert "\nпоглощение\n" in txt and "✅ объём 180%" in txt and "свеча подтверждения" not in txt
    quiet = _engulf_k4(); quiet[-1, 5] = 40.0
    assert not RS.build_signal("AAAUSDT", quiet, None, 0.0, 9e6, -1, "поглощение", CFG).ok_vol      # no force behind it
    level = _engulf_k4(); level[80, 2] = level[88, 2] = 102.5; level[-1, 2] = 102.3              # pierced by the first candle of the pair
    y = RS.build_signal("AAAUSDT", level, None, 0.0, 9e6, -1, "поглощение", CFG)
    assert y.shelf == 102.5 and y.shelf_equal


def _confirm_k4(last, short=True):
    """the pattern of _k4 one candle earlier (mirrored for a short), then `last`"""
    k = _k4(up=short)
    k[:-1, 1:] = k[1:, 1:].copy()
    k[-1, 1:] = last
    return k


def test_confirmation_candle_gives_a_second_signal():
    good = _confirm_k4((109.9, 110.5, 107.5, 108.0, 60.0))        # big green 100 -> 110, doji to 112, then red inside the big one
    assert RS.find_pattern(good, CFG) is None and RS.confirmed_before(good, CFG) == (-1, "доджи", 1)

    class Flow(_Api):
        def taker_buy_share(self, s, minutes, start, n, price):
            assert start == SLOT - 2 * H4 and price == 109.9        # the doji, not the confirmation candle
            return 0.4
        def open_interest_at(self, s, moments):
            assert moments == [SLOT - 3 * H4, SLOT - 2 * H4, SLOT - H4]
            return [100.0, 95.0, 94.0]
    res = RS.scan(Flow(good), SLOT, CFG)
    x = res["signals"][0]
    assert x.confirmed and x.side == "SHORT" and x.entry == 108.0 and x.take == 105.0 and abs(x.stop - 112.0 * 1.001) < 1e-9
    assert abs(x.take_pct - (1 - 105.0 / 108.0) * 100) < 1e-9 and x.stop_pct > 0
    txt = RS.format_messages(res, CFG)[1]
    assert "доджи, второй сигнал" in txt and "✅ свеча подтверждения" in txt
    assert "свеча подтверждения" in RS.format_messages(RS.scan(_Api(_k4()), SLOT, CFG), CFG)[1].split("❌")[1]
    lng = _confirm_k4((90.1, 92.5, 89.5, 92.0, 60.0), short=False)
    assert RS.confirmed_before(lng, CFG) == (1, "доджи", 1)
    for last in ((109.9, 111.0, 109.0, 110.4, 60.0),               # green
                 (110.4, 110.6, 109.9, 110.1, 60.0),               # red, but not below the close of the big one
                 (109.9, 112.5, 107.5, 108.0, 60.0),               # the stop was already hit
                 (109.9, 110.5, 104.5, 108.0, 60.0)):              # the target was already reached
        assert RS.confirmed_before(_confirm_k4(last), CFG) is None
    close_to_target = _confirm_k4((109.9, 110.2, 105.4, 105.5, 60.0))
    assert not RS.scan(_Api(close_to_target), SLOT, CFG)["signals"]


def test_funding_is_read_with_the_turnovers():
    rows = [{"symbol": "AAAUSDT", "turnover24h": "5", "fundingRate": "0.0002", "fundingIntervalHour": "4"},
            {"symbol": "BBBUSDT", "turnover24h": "6", "fundingRate": "-0.0001"}, {"symbol": "CCCUSDT", "turnover24h": "7", "fundingRate": ""}]
    api = RS.BybitPublic(1000, _Session(lambda u, p: _Resp({"retCode": 0, "result": {"list": rows}})))
    assert api.turnovers() == {"AAAUSDT": 5.0, "BBBUSDT": 6.0, "CCCUSDT": 7.0}
    assert abs(api.funding["AAAUSDT"] - 0.04) < 1e-9 and abs(api.funding["BBBUSDT"] + 0.01) < 1e-9 and "CCCUSDT" not in api.funding


def test_engulfing_against_the_higher_trend_is_not_sent():
    def line(step, minutes, n=60):
        k = np.zeros((n, 6)); st = minutes * 60_000
        end = RS.last_close(SLOT, minutes)
        k[:, 0] = end - st * np.arange(n, 0, -1); k[:, 4] = 100 + step * np.arange(n)
        return k
    assert RS.trend(line(1, 1440)) == 1 and RS.trend(line(-1, 1440)) == -1 and RS.trend(line(0, 1440)) == 0
    assert RS.trend(None) == 0 and RS.trend(line(1, 1440, 4)) == 0      # a new coin: no filter
    assert RS.TREND_TF == {60: 240, 240: RS.D_MIN, RS.D_MIN: RS.W_MIN, RS.W_MIN: RS.MONTH_MIN}

    class Api(_Api):
        step, asked = 1, 0
        def klines(self, s, minutes, end, limit=200):
            if minutes == RS.D_MIN:
                type(self).asked += 1
                return line(self.step, minutes)
            return super().klines(s, minutes, end, limit)
    up = Api(_engulf_k4())                                               # short against a daily rise
    res = RS.scan(up, SLOT, CFG)
    assert not res["signals"] and not res["weak"] and res["rejected"]["trend"] == ["AAAUSDT", "BBBUSDT", "CCCUSDT"]
    assert RS.scan(Api(_engulf_k4(short=False)), SLOT, CFG)["signals"]    # a long with it
    down = Api(_engulf_k4()); down.step = -1
    assert RS.scan(down, SLOT, CFG)["signals"]
    Api.asked = 0
    assert RS.scan(Api(_k4(up=True)), SLOT, CFG)["signals"] and Api.asked == 0  # dojis and hammers are not filtered


def test_hammer_with_a_big_body_is_not_a_hammer():
    shape = lambda o, h, l, c: RS.candle_shape(np.array([0, o, h, l, c, 1.0]))
    assert shape(0.0452, 0.05204, 0.0450, 0.04718) == ""                # AT on 25.12: the body is 28% of the candle
    assert shape(100, 110, 99.5, 101.9) == "перевёрнутый молот" and shape(100, 100.5, 90, 98.1) == "молот"
    assert shape(100, 110, 99.5, 102.3) == "" and shape(100, 110, 99.5, 100.5) == "доджи"


def test_the_last_doji_must_reach_beyond_the_big_candle():
    """A series: the hammer pokes above the big candle but the closed doji fell below it: no short (SKYAI1 case)."""
    for side in (-1, 1):
        k = _k4(up=side < 0)
        assert RS.figures(k, CFG) is not None
        big, last = k[-2], k[-1].copy()
        doji = k[-1].copy()
        doji[0] = last[0] + CFG.tf_min * 60_000
        mid = (big[2] + big[3]) / 2
        doji[1:5] = [mid, mid + 0.3, mid - 0.3, mid]
        assert RS.figures(np.vstack([k, doji]), CFG) is None


def test_bitcoin_divergence_window_depends_only_on_the_bitcoin_chart(monkeypatch):
    """The newer peak within the last 5 (15m), 4 (1h), 4 (4h) closed candles closed candles. The coin's pattern does not matter."""
    seen = []
    real = RS.find_divergence
    monkeypatch.setattr(RS, "find_divergence", lambda k, side, since, retrace=0.0: (seen.append((len(k), since)), real(k, side, since, retrace))[1])
    marker = _two_tops()
    long_k = _k4()
    long_k[-3, 1:] = [100.0, 100.2, 89.5, 90.0, 100.0]
    long_k[-2, 1:] = [90.0, 90.6, 89.6, 90.05, 40.0]
    for k in (_k4(), long_k):
        for tf, n in ((15, 5), (60, 4), (240, 4)):
            seen.clear()
            RS.build_signal("A", k, None, 0.0, 1.0, 1, "доджи", CFG, btc=[(tf, marker)])
            assert [since for size, since in seen if size == len(marker)] == [marker[-n, 0]] * 2  # both directions


def test_bitcoin_divergence_is_over_after_part_of_the_move_is_won_back():
    top = np.array([100.0, 98.0, 96.0, 96.5])
    assert not RS._played_out(top[:1], np.array([99.0]), 0, 0.25)          # nothing after the peak yet
    assert not RS._played_out(top[:3], np.array([99.0, 97.0, 94.0]), 0, 0.25)   # still falling
    assert not RS._played_out(top, np.array([99.0, 97.0, 92.0, 93.9]), 0, 0.25)  # won back 1.9 of 8
    assert RS._played_out(top, np.array([99.0, 97.0, 92.0, 94.1]), 0, 0.25)      # won back 2.1 of 8
    assert RS._played_out(np.array([100.0, 101.0]), np.array([99.0, 99.0]), 0, 0.25)  # above the peak


def test_every_signal_checks_the_coin_and_bitcoin_on_15m_1h_4h():
    """Owner, 2026-12-26: a tick for the coin's and for Bitcoin's divergence on all charts, in every scanner."""
    k = _k4(); tops = _two_tops()
    for cfg in (CFG, CFG1):
        own = [RS.EXTRA_DIV[cfg.tf_min]] if cfg.tf_min in RS.EXTRA_DIV else []
        own += [cfg.div_tf_min, cfg.tf_min]
        more = [(m, tops) for m in RS.ALL_DIV if m not in own]
        x = RS.build_signal("A", k, tops, 0.0, 1.0, 1, "доджи", RS.replace(cfg, min_confirmations=0, min_take_pct=-1e9),
                            tops if own[0] != cfg.div_tf_min else None, [(m, tops) for m in RS.ALL_DIV], more)
        assert [tf for tf, _, _ in x.div] == [15, 60, 240]
    names = {1: ((60, ("RSI", "стох")),), -1: ((240, ("MACD",)),)}
    assert RS.btc_block(1, names) == "✅ <b>Дивергенция BTC</b>\nЧас: RSI, стохастик\n⚠️ Дивергенция BTC против сделки: 4 часа"
    assert RS.btc_block(1, {1: (), -1: names[-1]}) == "⚠️ Дивергенция BTC против сделки: 4 часа"
    assert RS.btc_block(-1, {}) == "➖ Дивергенция BTC: нет" and "не проверена" in RS.btc_block(1, None)


def test_signal_with_a_stop_farther_than_the_limit_is_not_taken():
    """Owner, 2026-12-29: no signals with long shadows."""
    found = RS.scan(_Api(_k4()), SLOT, CFG)["signals"]
    assert found and len({x.stop_pct for x in found}) == 1
    res = RS.scan(_Api(_k4()), SLOT, RS.replace(CFG, max_stop_pct=found[0].stop_pct - 0.01))
    assert not res["signals"] and found[0].symbol in res["rejected"]["wide"]
    assert RS.scan(_Api(_k4()), SLOT, RS.replace(CFG, max_stop_pct=found[0].stop_pct + 0.01))["signals"]


def test_skaner_statistics_start_anew_with_the_stop_limit():
    old = {"t": RS.STATS_SINCE_MS - 1, "s": "AUSDT"}
    new = {"t": RS.STATS_SINCE_MS, "s": "BUSDT"}
    x = RS.ReversalScanner.__new__(RS.ReversalScanner)
    x.book = type("Book", (), {"open": lambda self: [old, new], "done": lambda self: [old, new]})()
    assert x.paper() == ([new], [new])
