"""BinanceClient against an in-memory fake of Binance USDⓈ-M REST (no network)."""

import time
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from bot.binance_client import BinanceAPIError, BinanceClient, make_client
from bot.bybit_client import BybitClient
from ai_trader_v2.executor import _is_entry_limit_order, _is_reduce_only_limit_tp


class FakeBinance:
    def __init__(self):
        self.calls = []          # (method, path, params)
        self.pos = {}            # symbol -> positionAmt
        self.entry = {}          # symbol -> entry price
        self.orders = {}         # orderId -> dict
        self.algo = {}           # algoId -> dict
        self.trades = []
        self.next_id = 1000
        self.refuse_algo = 0     # how many next algo placements to refuse
        self.refuse_second_close = False
        self.mark = {"SOLUSDT": 100.0}
        self.margin_type = {}

    def _id(self):
        self.next_id += 1
        return self.next_id

    def __call__(self, method, url, headers=None):
        u = urlparse(url)
        p = {k: v[0] for k, v in parse_qs(u.query).items()}
        path = u.path
        self.calls.append((method, path, p))
        if "/sapi/" not in path and path.startswith(("/fapi/v1/order", "/fapi/v2", "/fapi/v1/algo", "/fapi/v1/open", "/fapi/v1/userTrades", "/fapi/v1/all", "/fapi/v1/margin", "/fapi/v1/positionSide", "/fapi/v1/leverage")):
            assert "signature" in p and headers.get("X-MBX-APIKEY") == "k"
        if path == "/fapi/v1/time":
            return {"serverTime": int(time.time() * 1000)}
        if path == "/fapi/v1/exchangeInfo":
            return {"symbols": [
                {"symbol": "SOLUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "status": "TRADING", "baseAsset": "SOL",
                 "underlyingType": "COIN", "filters": [
                     {"filterType": "PRICE_FILTER", "tickSize": "0.0100"},
                     {"filterType": "LOT_SIZE", "stepSize": "0.01", "minQty": "0.01"},
                     {"filterType": "MIN_NOTIONAL", "notional": "5"}]},
                {"symbol": "BTCUSDT_260327", "contractType": "CURRENT_QUARTER", "quoteAsset": "USDT", "status": "TRADING", "filters": []},
            ]}
        if path == "/fapi/v1/fundingInfo":
            return [{"symbol": "SOLUSDT", "fundingIntervalHours": 4}]
        if path == "/fapi/v1/order" and method == "POST":
            sym, side, qty = p["symbol"], p["side"], float(p["quantity"])
            oid = self._id()
            if p["type"] == "MARKET":
                px = self.mark.get(sym, 100.0)
                sign = 1 if side == "BUY" else -1
                if p.get("reduceOnly") == "true":
                    self.pos[sym] = 0.0
                else:
                    self.pos[sym] = self.pos.get(sym, 0.0) + sign * qty
                    self.entry[sym] = px
                return {"orderId": oid, "clientOrderId": p.get("newClientOrderId", "x"), "executedQty": str(qty), "avgPrice": str(px), "status": "FILLED"}
            o = {"orderId": oid, "symbol": sym, "side": side, "type": "LIMIT", "price": p["price"], "origQty": p["quantity"],
                 "executedQty": "0", "reduceOnly": p.get("reduceOnly") == "true", "status": "NEW",
                 "clientOrderId": p.get("newClientOrderId", "c"), "time": 1, "updateTime": 1}
            self.orders[oid] = o
            return dict(o)
        if path == "/fapi/v1/order" and method == "DELETE":
            oid = int(p["orderId"])
            if oid not in self.orders:
                raise BinanceAPIError(-2011, "Unknown order sent.")
            return self.orders.pop(oid)
        if path == "/fapi/v1/order" and method == "GET":
            oid = int(p["orderId"])
            if oid not in self.orders:
                raise BinanceAPIError(-2013, "Order does not exist.")
            return self.orders[oid]
        if path == "/fapi/v1/openOrders":
            return [o for o in self.orders.values() if "symbol" not in p or o["symbol"] == p["symbol"]]
        if path == "/fapi/v1/algoOrder" and method == "POST":
            if self.refuse_algo > 0:
                self.refuse_algo -= 1
                raise BinanceAPIError(-2021, "Order would immediately trigger.")
            if self.refuse_second_close and any(a["symbol"] == p["symbol"] and a["orderType"] == p["type"] for a in self.algo.values()):
                raise BinanceAPIError(-4130, "An open stop or take profit order with GTE and closePosition in the direction is existing.")
            aid = self._id()
            self.algo[aid] = {"algoId": aid, "symbol": p["symbol"], "side": p["side"], "orderType": p["type"],
                              "triggerPrice": p["triggerPrice"], "closePosition": p.get("closePosition") == "true",
                              "workingType": p.get("workingType"), "algoStatus": "NEW", "createTime": int(time.time() * 1000)}
            return dict(self.algo[aid])
        if path == "/fapi/v1/algoOrder" and method == "DELETE":
            aid = int(p["algoId"])
            if aid not in self.algo:
                raise BinanceAPIError(-2011, "Unknown order sent.")
            self.algo.pop(aid)
            return {"algoId": aid, "code": "200"}
        if path == "/fapi/v1/openAlgoOrders":
            return [a for a in self.algo.values() if "symbol" not in p or a["symbol"] == p["symbol"]]
        if path == "/fapi/v2/positionRisk":
            syms = [p["symbol"]] if "symbol" in p else list(self.pos)
            return [{"symbol": s, "positionAmt": str(self.pos.get(s, 0.0)), "entryPrice": str(self.entry.get(s, 0.0)),
                     "markPrice": str(self.mark.get(s, 0.0)), "unRealizedProfit": "0", "leverage": "10",
                     "liquidationPrice": "50", "isolatedWallet": "15", "marginType": self.margin_type.get(s, "isolated"),
                     "positionSide": "BOTH", "notional": "-150", "updateTime": 5} for s in syms]
        if path == "/fapi/v1/userTrades":
            return [t for t in self.trades if t["time"] >= int(p.get("startTime", 0)) and t["time"] <= int(p.get("endTime", 10**15))]
        if path == "/fapi/v1/marginType":
            if self.margin_type.get(p["symbol"]) == p["marginType"].lower().replace("crossed", "cross"):
                raise BinanceAPIError(-4046, "No need to change margin type.")
            self.margin_type[p["symbol"]] = p["marginType"].lower().replace("crossed", "cross")
            return {"code": 200}
        if path == "/fapi/v1/positionSide/dual":
            raise BinanceAPIError(-4059, "No need to change position side.")
        if path in ("/fapi/v1/multiAssetsMargin", "/fapi/v1/leverage"):
            return {"code": 200}
        if path == "/fapi/v1/allOpenOrders":
            for k in [k for k, o in self.orders.items() if o["symbol"] == p["symbol"]]:
                self.orders.pop(k)
            return {"code": 200}
        if path == "/fapi/v1/algoOpenOrders":
            for k in [k for k, a in self.algo.items() if a["symbol"] == p["symbol"]]:
                self.algo.pop(k)
            return {"code": 200}
        if path == "/futures/data/globalLongShortAccountRatio":
            base = 1_700_000_000_000
            return [{"symbol": p["symbol"], "longAccount": str(0.55 + 0.001 * i), "shortAccount": str(0.45 - 0.001 * i),
                     "longShortRatio": "1.2", "timestamp": base + i * 3_600_000} for i in range(int(p["limit"]))]
        if path == "/fapi/v1/klines":
            return [[1_700_000_000_000 + i * 900_000, "1", "2", "0.5", "1.5", "10", 0, "15", 1, "5", "7", "0"] for i in range(int(p["limit"]))]
        raise AssertionError(f"unexpected call {method} {path} {p}")


@pytest.fixture()
def fx(tmp_path, monkeypatch):
    fake = FakeBinance()
    cli = BinanceClient(mode="demo", cache_dir=tmp_path, api_key="k", api_secret="s")
    monkeypatch.setattr(cli, "_http", fake)
    return cli, fake


def test_factory_and_urls(tmp_path):
    b = make_client("binance", mode="live", cache_dir=tmp_path, api_key="k", api_secret="s")
    assert isinstance(b, BinanceClient) and b.exchange == "binance"
    assert b.private_base_url == "https://fapi.binance.com" and b.public_base_url == "https://fapi.binance.com"
    d = make_client("binance", mode="demo", cache_dir=tmp_path, api_key="k", api_secret="s")
    assert d.private_base_url == "https://demo-fapi.binance.com" and d.public_base_url == "https://fapi.binance.com"
    assert type(make_client("bybit", mode="demo", cache_dir=tmp_path, api_key="", api_secret="")) is BybitClient


def test_instruments_parsed(fx):
    cli, _ = fx
    specs = cli.get_linear_instruments()
    assert list(specs) == ["SOLUSDT"]
    s = specs["SOLUSDT"]
    assert (s.tick_size, s.qty_step, s.min_order_qty, s.min_notional, s.funding_interval_hours) == (0.01, 0.01, 0.01, 5.0, 4.0)
    assert s.is_pure_crypto


def test_market_entry_places_mark_price_close_all_stop(fx):
    cli, fake = fx
    resp = cli._require_private().place_order(category="linear", symbol="SOLUSDT", side="Sell", orderType="Market",
                                              qty="1.5", stopLoss="104", slTriggerBy="MarkPrice", timeInForce="IOC", positionIdx=0)
    assert resp["retCode"] == 0 and resp["result"]["orderId"]
    assert fake.pos["SOLUSDT"] == -1.5
    (stop,) = fake.algo.values()
    assert stop["orderType"] == "STOP_MARKET" and stop["side"] == "BUY" and stop["closePosition"]
    assert stop["workingType"] == "MARK_PRICE" and float(stop["triggerPrice"]) == 104.0
    pos = cli.get_positions("SOLUSDT")[0]
    assert pos["side"] == "Sell" and float(pos["size"]) == 1.5 and float(pos["stopLoss"]) == 104.0 and pos["positionIdx"] == 0


def test_refused_stop_closes_fresh_position(fx):
    cli, fake = fx
    fake.refuse_algo = 1
    resp = cli._require_private().place_order(category="linear", symbol="SOLUSDT", side="Buy", orderType="Market",
                                              qty="2", stopLoss="96", timeInForce="IOC", positionIdx=0)
    assert resp["retCode"] != 0
    assert fake.pos["SOLUSDT"] == 0.0  # closed again: never left without a stop
    closes = [c for c in fake.calls if c[1] == "/fapi/v1/order" and c[2].get("reduceOnly") == "true"]
    assert closes and closes[0][2]["side"] == "SELL"


def test_move_stop_new_first_then_cancel_old(fx):
    cli, fake = fx
    cli.place_market_order_with_sl("SOLUSDT", "Sell", 1.0, 104.0)
    old_id = next(iter(fake.algo))
    cli.set_trading_stop("SOLUSDT", 99.7)  # breakeven lock for a short
    stops = list(fake.algo.values())
    assert len(stops) == 1 and float(stops[0]["triggerPrice"]) == 99.7 and old_id not in fake.algo
    seq = [(m, pth) for m, pth, _ in fake.calls if pth == "/fapi/v1/algoOrder"]
    assert seq[-2:] == [("POST", "/fapi/v1/algoOrder"), ("DELETE", "/fapi/v1/algoOrder")]
    n = len(fake.calls)
    cli.set_trading_stop("SOLUSDT", 99.7)  # same price -> nothing placed or cancelled
    assert not [c for c in fake.calls[n:] if c[1] == "/fapi/v1/algoOrder"]


def test_move_stop_when_exchange_allows_only_one(fx):
    cli, fake = fx
    cli.place_market_order_with_sl("SOLUSDT", "Buy", 1.0, 96.0)
    fake.refuse_second_close = True
    cli.set_trading_stop("SOLUSDT", 100.3)
    stops = list(fake.algo.values())
    assert len(stops) == 1 and float(stops[0]["triggerPrice"]) == 100.3


def test_stop_without_position_is_reported(fx):
    cli, fake = fx
    with pytest.raises(RuntimeError):
        cli.set_trading_stop("SOLUSDT", 99.0)
    assert cli._require_private().set_trading_stop(symbol="SOLUSDT", stopLoss="99")["retCode"] == 10001


def test_orphan_stop_cancelled_only_when_old(fx):
    cli, fake = fx
    cli.place_market_order_with_sl("SOLUSDT", "Sell", 1.0, 104.0)
    fake.pos["SOLUSDT"] = 0.0  # closed by the limit TP
    cli.get_positions()
    assert len(fake.algo) == 1  # too fresh to touch
    for a in fake.algo.values():
        a["createTime"] -= 120_000
    assert cli.get_positions() == []
    assert fake.algo == {}


def test_open_orders_shape_matches_executor_helpers(fx):
    cli, fake = fx
    cli.place_limit_tp_order("SOLUSDT", "Buy", 1.0, 96.0)
    cli._require_private().place_order(category="linear", symbol="SOLUSDT", side="Sell", orderType="Limit", qty="1",
                                       price="103", timeInForce="GTC", reduceOnly=False, positionIdx=0, orderLinkId="vika-dca-7-1")
    orders = cli.get_open_orders("SOLUSDT")
    tp = [o for o in orders if o["reduceOnly"]][0]
    dca = [o for o in orders if not o["reduceOnly"]][0]
    assert _is_reduce_only_limit_tp(tp, "SOLUSDT", "Buy") and not _is_entry_limit_order(tp)
    assert _is_entry_limit_order(dca) and dca["orderLinkId"] == "vika-dca-7-1" and float(dca["leavesQty"]) == 1.0


def test_cancel_unknown_order_returns_false(fx):
    cli, _ = fx
    assert cli.cancel_order("SOLUSDT", "424242") is False
    assert cli.get_order_status("SOLUSDT", "424242") is None


def test_closed_pnl_net_of_fees(fx):
    cli, fake = fx
    t0 = 1_765_000_000_000
    fake.trades = [
        {"id": 1, "orderId": 11, "symbol": "SOLUSDT", "side": "SELL", "price": "100", "qty": "2", "realizedPnl": "0",
         "commission": "0.2", "commissionAsset": "USDT", "time": t0},
        {"id": 2, "orderId": 12, "symbol": "SOLUSDT", "side": "BUY", "price": "96", "qty": "1.5", "realizedPnl": "6",
         "commission": "0.0288", "commissionAsset": "USDT", "time": t0 + 3_600_000},
        {"id": 3, "orderId": 12, "symbol": "SOLUSDT", "side": "BUY", "price": "96", "qty": "0.5", "realizedPnl": "2",
         "commission": "0.0096", "commissionAsset": "USDT", "time": t0 + 3_600_500},
    ]
    rows = cli.get_closed_pnl("SOLUSDT", start_ms=t0 - 60_000)
    assert len(rows) == 1
    r = rows[0]
    assert float(r["closedSize"]) == 2.0 and float(r["avgExitPrice"]) == 96.0 and float(r["avgEntryPrice"]) == 100.0
    assert float(r["closedPnl"]) == pytest.approx(8 - 0.0384 - 0.2)
    assert int(r["updatedTime"]) == t0 + 3_600_500


def test_margin_and_position_mode_shim(fx):
    cli, fake = fx
    shim = cli._require_private()
    assert shim.switch_position_mode(category="linear", coin="USDT", mode=0)["retCode"] == 0
    assert shim.switch_margin_mode(category="linear", symbol="SOLUSDT", tradeMode=1, buyLeverage="10", sellLeverage="10")["retCode"] == 0
    assert shim.switch_margin_mode(category="linear", symbol="SOLUSDT", tradeMode=1)["retCode"] == 0  # -4046 = already isolated
    assert getattr(shim, "set_margin_mode", None) is None  # Bybit UTA-only path stays skipped


def test_cancel_all_also_removes_stop(fx):
    cli, fake = fx
    cli.place_market_order_with_sl("SOLUSDT", "Sell", 1.0, 104.0)
    cli.place_limit_tp_order("SOLUSDT", "Buy", 1.0, 96.0)
    cli.cancel_all_orders("SOLUSDT")
    assert fake.orders == {} and fake.algo == {}


def test_crowd_ratio_and_retail_ls_snapshot(fx):
    cli, _ = fx
    rows = cli.fetch_account_ratio_rows("SOLUSDT", 100)
    assert len(rows) == 100 and rows[0]["buyRatio"] == pytest.approx(0.55)
    from ai_trader_v2 import l2_market_data as l2

    l2._ls_cache.clear()
    snap = l2.fetch_retail_ls_snapshot(cli, "SOLUSDT", now_ms=1_700_000_000_000 + 101 * 3_600_000)
    assert snap.available and 0.5 < snap.buy_ratio < 0.7


def test_runner_kline_fetch_uses_binance_path(fx):
    cli, _ = fx
    from ai_trader_v2.run_ai_trader import _fetch_recent_klines_uncached

    df = _fetch_recent_klines_uncached(cli, "SOLUSDT", "15", 50)
    assert isinstance(df, pd.DataFrame) and len(df) == 50
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume", "turnover"]
    assert df["turnover"].iloc[0] == 15.0 and df["timestamp"].is_monotonic_increasing


def test_binance_config_is_complete():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "ai_trader_v2"
    bz = json.load(open(root / "config_ai_trader.json", encoding="utf-8"))
    bn = json.load(open(root / "config_ai_trader_binance.json", encoding="utf-8"))
    assert bz.get("exchange", "bybit") == "bybit" and bn["exchange"] == "binance" and bn["mode"] == "live"
    syms = {c["symbol"] for b in ("long_coins", "short_coins", "coins") for c in bn[b]}
    assert "MNTUSDT" not in syms and "PUMPFUNUSDT" not in syms and "PUMPUSDT" in syms
    assert bn["db_path"] != bz["db_path"] and bn["cache_dir"] != bz["cache_dir"]
    # Binance tuning (keys re-checked on Binance candles, stop audit) differs on purpose; everything else is the same
    tuned = ("long_coins", "short_coins", "filters", "q4_idle_fill", "own_coins", "btc_oversold_long", "main_hours_block")
    strip = lambda c: {k: v for k, v in c.items() if k not in ("exchange", "mode", "db_path", "cache_dir", "log_path", "news_watch") + tuned}
    assert strip(bn) == strip(bz)
    fb = {k: v for k, v in bn["filters"].items() if k != "disabled_keys"}
    assert fb == {k: v for k, v in bz["filters"].items() if k != "disabled_keys"}
    L = {c["symbol"]: c["key"] for c in bn["long_coins"]}; S = {c["symbol"]: c["key"] for c in bn["short_coins"]}
    assert "BNBUSDT" not in L and L["TRXUSDT"] == "T11_HL_PIVOT_BREAK" and L["1000PEPEUSDT"] == "T14_DONCHIAN_BO" and L["LTCUSDT"] == "T4_STOCH_CROSS_LOW"
    assert S["SUIUSDT"] == "S3_RSI7_OVERBOUGHT" and S["WLDUSDT"] == "S3_RSI7_OVERBOUGHT"
    assert bn["q4_idle_fill"]["enabled"] is False and "Q4_QUIET_SWING_TRAP" in bn["filters"]["disabled_keys"]
    assert bn["btc_oversold_long"]["enabled"] is True
    own = bn["own_coins"]
    assert own["margin_pct"] == 15.0 and len(own["strategies"]) == 20
    norm = lambda L: [dict({k: v for k, v in x.items() if k != "max_atr_pct"}, symbol=x["symbol"].replace("1000SHIBUSDT", "SHIB1000USDT")) for x in L]  # max_atr_pct: tested on Bybit only
    assert norm([x for x in own["strategies"] if x.get("only") != "binance"]) == norm([x for x in bz["own_coins"]["strategies"] if x.get("only") != "bybit"])  # same own rules on both exchanges (except Bybit-only keys)
    assert not any(s_["symbol"] == "GALAUSDT" and not s_["trig"].startswith("conf:") for s_ in own["strategies"])  # old GALA rules out


def test_closed_pnl_zero_pnl_close_and_bnb_fee(fx, monkeypatch):
    cli, fake = fx
    t0 = 1_765_000_000_000
    # close exactly at the entry price (realizedPnl == 0) must still count as a close, not as an entry
    fake.trades = [
        {"id": 1, "orderId": 11, "symbol": "SOLUSDT", "side": "SELL", "price": "100", "qty": "2", "realizedPnl": "0",
         "commission": "0.001", "commissionAsset": "BNB", "time": t0},
        {"id": 2, "orderId": 12, "symbol": "SOLUSDT", "side": "BUY", "price": "100", "qty": "2", "realizedPnl": "0",
         "commission": "0.001", "commissionAsset": "BNB", "time": t0 + 3_600_000},
    ]
    monkeypatch.setattr(cli, "_public_get", lambda path, params=None, retries=4: {"symbol": "BNBUSDT", "price": "600"})
    rows = cli.get_closed_pnl("SOLUSDT", start_ms=t0 - 60_000)
    assert len(rows) == 1 and float(rows[0]["closedSize"]) == 2.0
    assert float(rows[0]["closedPnl"]) == pytest.approx(-(0.001 * 600) * 2)  # both fees in USDT


def test_stop_move_minus_2021_keeps_old_stop(fx, monkeypatch):
    cli, fake = fx
    cli.place_market_order_with_sl("SOLUSDT", "Sell", 1.0, 104.0)
    before = dict(fake.algo)
    assert before

    def boom(symbol, kind, side, trigger):
        raise BinanceAPIError(-2021, "Order would immediately trigger.", "/fapi/v1/algoOrder")

    monkeypatch.setattr(cli, "_place_close_order", boom)
    with pytest.raises(BinanceAPIError):
        cli.set_trading_stop("SOLUSDT", 101.0)
    assert fake.algo == before  # old stop was not cancelled
