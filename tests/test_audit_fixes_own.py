"""Own-coins fixes: per-coin isolation, no false time exit, stop-move market fallback, own close does not set main-bot cooldown."""
import tempfile
from pathlib import Path
from types import SimpleNamespace

from ai_trader_v2 import run_ai_trader as RT
from ai_trader_v2.executor import VikaExecutor as Executor
from ai_trader_v2.journal import VikaJournal as Journal


class _Client:
    has_credentials = True

    def __init__(self, size=1.0, mark=100.0, reject=True):
        self.size, self.mark, self.reject = size, mark, reject
        self.closed = []
        self.stops = []

    def set_trading_stop(self, sym, px):
        if self.reject:
            raise RuntimeError("retCode 10001 base_price: should be less than")
        self.stops.append(px)

    def get_positions(self, sym):
        return [{"size": self.size, "markPrice": self.mark}] if self.size else []

    def close_position_market(self, sym, side, qty):
        self.closed.append((sym, side, qty))


def _fake_exec(client):
    return SimpleNamespace(client=client, notify=lambda *a, **k: None)


def test_stop_move_rejected_closes_at_market():
    c = _Client(size=2.0, mark=100.0)
    res = Executor._stop_move_or_market_close(_fake_exec(c), {"side": "LONG"}, "XLMUSDT", True, 101.0)
    assert res == "closed" and c.closed == [("XLMUSDT", "Sell", 2.0)]


def test_stop_move_ok_and_failed_without_breach():
    c = _Client(reject=False)
    assert Executor._stop_move_or_market_close(_fake_exec(c), {"side": "LONG"}, "XLMUSDT", True, 99.0) == "moved" and c.stops == [99.0]

    class _Odd(_Client):
        def set_trading_stop(self, sym, px):
            raise RuntimeError("timeout")

    c2 = _Odd(size=1.0, mark=100.0)
    assert Executor._stop_move_or_market_close(_fake_exec(c2), {"side": "LONG"}, "XLMUSDT", True, 99.0) == "failed" and not c2.closed


def test_own_time_exit_skipped_when_position_already_closed():
    with tempfile.TemporaryDirectory() as d:
        j = Journal(Path(d) / "j.db")
        st = SimpleNamespace(max_hold_h=72.0, tf_min=15, be_trig=0.0)
        notes = []
        fake = SimpleNamespace(
            own=SimpleNamespace(by_key=lambda k: st, max_hold_hours=72.0), journal=j, dry_run=False,
            client=_Client(size=0.0), notify=lambda m: notes.append(m),
        )
        pos = {"id": 7, "key_name": "OWN_X", "entry_bar_ts": 0, "side": "LONG"}
        assert Executor._own_manage(fake, pos, "XLMUSDT", True, 0.0001, 73 * 3_600_000, 1.0) is False
        assert j.get_kv("own_timeexit_7", "") == "" and not notes  # sync will record the real reason


def test_check_own_coins_one_coin_error_does_not_skip_others(monkeypatch):
    seen = []

    def fake_fetch(client, sym, iv):
        if sym == "BAD":
            raise RuntimeError("api timeout")
        seen.append(sym)
        return None

    monkeypatch.setattr(RT, "fetch_history", fake_fetch)
    monkeypatch.setattr(RT.OWN, "enabled", lambda oc, j, st=None: True)
    monkeypatch.setattr(RT.OWN, "last_closed_signal", lambda *a, **k: None)
    strategies = [SimpleNamespace(symbol=s, side="LONG", tf_min=15, cool_h=0, key=f"OWN_{s}") for s in ("BAD", "GOOD1", "GOOD2")]
    fake = SimpleNamespace(
        executor=SimpleNamespace(own=SimpleNamespace(enabled=True, strategies=strategies)), journal=None, client=None,
    )
    RT.VikaRunner._check_own_coins(fake, 15 * 60_000 * 100)
    assert seen[-2:] == ["GOOD1", "GOOD2"] or ("GOOD1" in seen and "GOOD2" in seen)


def test_own_close_does_not_write_main_bot_cooldown():
    with tempfile.TemporaryDirectory() as d:
        j = Journal(Path(d) / "j.db")
        now = 1_800_000_000_000
        pid = _open(j, "ALGOUSDT")
        j.record_position_exit_atomic(pos_id=pid, symbol="ALGOUSDT", side="SHORT", now_ms=now, exit_price=1.0, exit_reason="OWN_SL",
                                      pnl_usd=-1.0, pnl_pct=-1.0, cooldown_until_ms=now + 1_800_000, write_cooldown=False)
        assert j.get_cooldown_until_ms("ALGOUSDT", "SHORT") == 0
        pid2 = _open(j, "DOTUSDT")
        j.record_position_exit_atomic(pos_id=pid2, symbol="DOTUSDT", side="SHORT", now_ms=now, exit_price=1.0, exit_reason="TP",
                                      pnl_usd=1.0, pnl_pct=1.0, cooldown_until_ms=now + 1_800_000)
        assert j.get_cooldown_until_ms("DOTUSDT", "SHORT") == now + 1_800_000


def _open(j, sym):
    return j.add_position(
        symbol=sym, side="SHORT", key_name="K1_EMA_TREND_PB", status="OPEN", order_id="",
        entry_price=100.0, qty=10.0, margin_usd=80.0, leverage=10, tp_price=98.5, sl_price=104.0,
        be_trigger_price=99.0, be_lock_price=99.7, entry_bar_ts=1_795_000_000_000, expire_ts=0, filters={},
    )
