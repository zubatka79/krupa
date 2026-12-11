"""Switching to Bybit mainnet: mode resolution, key checks, entry block on failed leverage, SL fallback."""

from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_audit_fixes import _AuditMockClient, _attach_specs, _load_cfg, _regime, _short_ev

from ai_trader_v2.executor import VikaExecutor
from ai_trader_v2.journal import VikaJournal
from ai_trader_v2.macro_calendar import MacroCalendarGuard
from ai_trader_v2.run_ai_trader import VikaRunner, apply_mode


def _args(**flags: bool) -> argparse.Namespace:
    base = {"demo": False, "testnet": False, "paper": False, "live": False}
    base.update(flags)
    return argparse.Namespace(**base)


def _cfg() -> Dict[str, Any]:
    return {"mode": "demo", "dry_run": False, "db_path": "data/ai_trader_v2/vika_trades.db"}


class TestApplyMode(unittest.TestCase):
    def test_env_live_switches_to_mainnet_with_separate_journal(self) -> None:
        cfg = apply_mode(_cfg(), _args(), "live")
        self.assertEqual(cfg["mode"], "live")
        self.assertFalse(cfg["dry_run"])
        self.assertEqual(cfg["db_path"], "data/ai_trader_v2/vika_trades_live.db")

    def test_quoted_and_alias_values(self) -> None:
        self.assertEqual(apply_mode(_cfg(), _args(), '"live"')["mode"], "live")
        self.assertEqual(apply_mode(_cfg(), _args(), "Mainnet")["mode"], "live")

    def test_no_env_keeps_config_mode_and_journal(self) -> None:
        cfg = apply_mode(_cfg(), _args(), "")
        self.assertEqual(cfg["mode"], "demo")
        self.assertEqual(cfg["db_path"], "data/ai_trader_v2/vika_trades.db")

    def test_cli_flag_beats_env(self) -> None:
        self.assertEqual(apply_mode(_cfg(), _args(demo=True), "live")["mode"], "demo")
        self.assertEqual(apply_mode(_cfg(), _args(live=True), "demo")["mode"], "live")

    def test_paper_from_env_is_dry_run(self) -> None:
        self.assertTrue(apply_mode(_cfg(), _args(), "paper")["dry_run"])

    def test_unknown_mode_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            apply_mode(_cfg(), _args(), "prod")


class _KeyClient:
    has_credentials = True

    def __init__(self, info: Dict[str, Any] | None = None, wallet_exc: Exception | None = None) -> None:
        self.info = info or {}
        self.wallet_exc = wallet_exc
        self.info_calls = 0

    def get_wallet_balance(self, coin: str = "USDT") -> Dict[str, float]:
        if self.wallet_exc:
            raise self.wallet_exc
        return {"wallet_balance": 100.0}

    def get_api_key_info(self) -> Dict[str, Any]:
        self.info_calls += 1
        return self.info


def _access(mode: str, client: Any, dry_run: bool = False) -> Any:
    fake = SimpleNamespace(mode=mode, client=client, executor=SimpleNamespace(dry_run=dry_run))
    return VikaRunner.check_account_access(fake)


TRADE_PERMS = {"ContractTrade": ["Order", "Position"]}


class TestAccountAccess(unittest.TestCase):
    def test_read_only_key_is_refused_on_live(self) -> None:
        problem = _access("live", _KeyClient({"readOnly": 1, "permissions": TRADE_PERMS}))
        self.assertIn("Read-Only", problem)

    def test_key_without_contract_rights_is_refused(self) -> None:
        problem = _access("live", _KeyClient({"readOnly": 0, "permissions": {"ContractTrade": []}}))
        self.assertIn("Orders", problem)

    def test_trading_key_passes(self) -> None:
        self.assertIsNone(_access("live", _KeyClient({"readOnly": 0, "permissions": TRADE_PERMS})))

    def test_rejected_key_hides_signature_payload(self) -> None:
        exc = RuntimeError("Error sign: origin_string[1796412311885KEYKEY10000] (ErrCode: 10004)\nRequest -> GET")
        problem = _access("demo", _KeyClient(wallet_exc=exc))
        self.assertIn("10004", problem)
        self.assertNotIn("KEYKEY", problem)
        self.assertNotIn("Request", problem)

    def test_demo_does_not_query_key_permissions(self) -> None:
        client = _KeyClient({"readOnly": 1})
        self.assertIsNone(_access("demo", client))
        self.assertEqual(client.info_calls, 0)

    def test_live_without_keys_is_refused(self) -> None:
        client = _KeyClient()
        client.has_credentials = False
        self.assertIn("BYBIT_API_KEY", _access("live", client))


def _executor(tmp: str, client: Any, notes: List[str]) -> VikaExecutor:
    cfg = _load_cfg()
    ex = VikaExecutor(
        cfg, client, VikaJournal(Path(tmp) / "live.db"),
        notifier=notes.append,
        macro_guard=MacroCalendarGuard(ROOT / "config" / "macro_events_utc.json"),
    )
    _attach_specs(ex)
    ex.last_btc_regime = _regime(in_storm=False)
    return ex


class TestLeverageGate(unittest.TestCase):
    def test_failed_leverage_blocks_entries_until_retry_succeeds(self) -> None:
        client = _AuditMockClient()
        state = {"fail": True}

        def set_leverage(symbol: str, leverage: int) -> None:
            if state["fail"] and symbol == "DOTUSDT":
                raise RuntimeError("Permission denied (ErrCode: 10005)")

        client.set_leverage = set_leverage
        notes: List[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            ex = _executor(tmp, client, notes)
            res = ex.ensure_margin_and_leverage()
            self.assertTrue(res["DOTUSDT"].startswith("ERR"))
            self.assertEqual(list(ex.setup_failed), ["DOTUSDT"])
            self.assertTrue(any("Входы заблокированы" in n for n in notes))

            # retry window not yet passed: no order goes out
            ex._setup_retry_ts["DOTUSDT"] = 10**12
            self.assertIsNone(ex.open_signal(_short_ev("DOTUSDT", "K1_EMA_TREND_PB")))
            self.assertEqual(client.place_calls, [])

            state["fail"] = False
            ex._setup_retry_ts.pop("DOTUSDT", None)  # "never tried": independent of host uptime (monotonic clock)
            pid = ex.open_signal(_short_ev("DOTUSDT", "K1_EMA_TREND_PB", bar_ts=1_795_000_900_000))
            self.assertIsNotNone(pid)
            self.assertNotIn("DOTUSDT", ex.setup_failed)

    def test_other_symbols_trade_normally(self) -> None:
        client = _AuditMockClient()
        client.set_leverage = lambda s, l: (_ for _ in ()).throw(RuntimeError("10005")) if s == "DOTUSDT" else None
        with tempfile.TemporaryDirectory() as tmp:
            ex = _executor(tmp, client, [])
            ex.ensure_margin_and_leverage()
            self.assertIsNotNone(ex.open_signal(_short_ev("LTCUSDT", "K6_VWAP_RECLAIM")))


class TestStopRestoreFallback(unittest.TestCase):
    def _pos(self) -> Dict[str, Any]:
        return {"id": 1, "symbol": "SOLUSDT", "side": "SHORT", "sl_price": 68.47, "qty": 6.9, "tp_price": 67.58}

    def test_crossed_stop_closes_position_at_market(self) -> None:
        client = _AuditMockClient()
        closed: List[tuple] = []
        client.close_position_market = lambda s, side, q: closed.append((s, side, q))
        notes: List[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            ex = _executor(tmp, client, notes)
            ep = {"markPrice": "68.69", "size": "6.9"}
            done = ex._handle_sl_restore_failure("SOLUSDT", self._pos(), ep, RuntimeError("should greater base_price"))
            self.assertTrue(done)
            self.assertEqual(closed, [("SOLUSDT", "Buy", 6.9)])
            self.assertIn("закрыл по рынку", notes[0])

    def test_uncrossed_stop_only_alerts_and_throttles(self) -> None:
        client = _AuditMockClient()
        closed: List[tuple] = []
        client.close_position_market = lambda s, side, q: closed.append((s, side, q))
        notes: List[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            ex = _executor(tmp, client, notes)
            ep = {"markPrice": "68.30", "size": "6.9"}
            for _ in range(3):
                self.assertFalse(ex._handle_sl_restore_failure("SOLUSDT", self._pos(), ep, RuntimeError("<timeout>")))
            self.assertEqual(closed, [])
            self.assertEqual(len(notes), 1)
            self.assertIn("без стопа", notes[0])
            self.assertIn("&lt;timeout&gt;", notes[0])

    def test_sync_path_uses_fallback(self) -> None:
        client = _AuditMockClient()

        def refuse(symbol: str, stop_loss: float, position_idx: int = 0) -> None:
            raise RuntimeError("StopLoss set for Sell position should greater base_price")

        client.set_trading_stop = refuse
        closed: List[tuple] = []
        client.close_position_market = lambda s, side, q: closed.append((s, side, q))
        with tempfile.TemporaryDirectory() as tmp:
            ex = _executor(tmp, client, [])
            ep = {"markPrice": "68.69", "size": "6.9", "stopLoss": "0", "takeProfit": "0"}
            ex._ensure_server_tpsl("SOLUSDT", self._pos(), ep, ex_ord_list=[])
            self.assertEqual(closed, [("SOLUSDT", "Buy", 6.9)])
            self.assertEqual(client.limit_tp_calls, [])


if __name__ == "__main__":
    unittest.main()
