"""Binance USDⓈ-M Futures client with the same interface as BybitClient.

The bot (executor / runner) was written against Bybit v5. This client speaks Binance REST
underneath but returns data in the exact Bybit shapes the bot reads (side "Buy"/"Sell",
size, avgPrice, stopLoss, closedPnl, retCode ...), so the strategy and executor stay unchanged.

Key differences handled here:
  * Stop-loss: Bybit keeps the SL on the position. Binance has no position SL, so the SL is a
    separate conditional order (Algo Service, POST /fapi/v1/algoOrder, STOP_MARKET,
    closePosition=true, workingType=MARK_PRICE). Moving the SL (breakeven / trail) places the
    new stop FIRST and only then cancels the old one, so the position is never left naked.
  * Market entry + SL: the entry is sent, then the stop. If the stop is refused, the fresh
    position is closed at market immediately (fail-closed) and an error is returned.
  * Closed PnL: rebuilt from /fapi/v1/userTrades (realizedPnl minus close and pro-rata open fees).
  * Public market data always comes from mainnet (like Bybit's public_mainnet=True); orders go to
    mainnet (live) or Binance Futures demo trading (demo / testnet).
Keys: BINANCE_API_KEY / BINANCE_API_SECRET (live) and BINANCE_DEMO_API_KEY / BINANCE_DEMO_API_SECRET.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import pandas as pd
import requests
from dotenv import load_dotenv

from bot.bybit_client import (
    KLINE_COLUMNS,
    STABLECOIN_BASE_COINS,
    BybitClient,
    InstrumentSpec,
    fmt_num,
)

logger = logging.getLogger(__name__)

BINANCE_INTERVAL: Dict[str, str] = {
    "1": "1m", "3": "3m", "5": "5m", "15": "15m", "30": "30m", "60": "1h", "120": "2h",
    "240": "4h", "360": "6h", "720": "12h", "D": "1d",
}
_OI_PERIOD = {"5min": "5m", "15min": "15m", "30min": "30m", "1h": "1h", "4h": "4h", "1d": "1d"}
_ORDER_STATUS = {
    "NEW": "New", "PARTIALLY_FILLED": "PartiallyFilled", "FILLED": "Filled", "CANCELED": "Cancelled",
    "EXPIRED": "Cancelled", "EXPIRED_IN_MATCH": "Cancelled", "REJECTED": "Rejected",
}
ALGO_PREFIX = "algo:"
SEVEN_DAYS_MS = 7 * 86_400_000


class BinanceAPIError(RuntimeError):
    def __init__(self, code: int, msg: str, path: str = "") -> None:
        super().__init__(f"Binance API error {code}: {msg} ({path})")
        self.code = int(code)
        self.msg = str(msg)


def _side_to_binance(side: str) -> str:
    return "BUY" if str(side).strip().lower() in ("buy", "long") else "SELL"


def _side_to_bybit(side: str) -> str:
    return "Buy" if str(side).upper() == "BUY" else "Sell"


def _f(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _truthy(x: Any) -> bool:
    return x is True or str(x).strip().lower() == "true"


class _PrivateShim:
    """pybit-HTTP look-alike: the few pybit calls the executor makes directly, translated to Binance."""

    def __init__(self, owner: "BinanceClient") -> None:
        self._c = owner

    @staticmethod
    def _ok(result: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {"retCode": 0, "retMsg": "OK", "result": result or {}}

    @staticmethod
    def _err(exc: Exception) -> Dict[str, Any]:
        code = exc.code if isinstance(exc, BinanceAPIError) else -1
        return {"retCode": code, "retMsg": str(exc), "result": {}}

    def place_order(self, **kw: Any) -> Dict[str, Any]:
        try:
            return self._ok(self._c._place_order_bybit_style(**kw))
        except Exception as exc:
            return self._err(exc)

    def set_trading_stop(self, **kw: Any) -> Dict[str, Any]:
        symbol = kw["symbol"]
        try:
            if kw.get("stopLoss") not in (None, "", "0"):
                code = self._c._replace_close_order(symbol, "STOP_MARKET", _f(kw["stopLoss"]))
                if code:
                    return {"retCode": code, "retMsg": "not modified" if code == 34040 else "zero position", "result": {}}
            if kw.get("takeProfit") not in (None, "", "0"):
                code = self._c._replace_close_order(symbol, "TAKE_PROFIT_MARKET", _f(kw["takeProfit"]))
                if code and code != 34040:
                    return {"retCode": code, "retMsg": "zero position", "result": {}}
            return self._ok()
        except Exception as exc:
            return self._err(exc)

    def switch_position_mode(self, **kw: Any) -> Dict[str, Any]:
        """Bybit mode=0 (one-way) -> Binance dualSidePosition=false; also turn off Multi-Assets mode."""
        try:
            self._c._signed("POST", "/fapi/v1/positionSide/dual", {"dualSidePosition": "false"})
        except BinanceAPIError as exc:
            if exc.code != -4059:  # -4059: no need to change position side
                return self._err(exc)
        try:
            self._c._signed("POST", "/fapi/v1/multiAssetsMargin", {"multiAssetsMargin": "false"})
        except BinanceAPIError as exc:
            logger.debug("multiAssetsMargin=false note: %s", exc)
        return self._ok()

    def switch_margin_mode(self, **kw: Any) -> Dict[str, Any]:
        """Bybit tradeMode=1 (isolated) / 0 (cross) -> Binance marginType per symbol."""
        symbol = kw["symbol"]
        want = "ISOLATED" if int(kw.get("tradeMode", 1)) == 1 else "CROSSED"
        try:
            self._c._signed("POST", "/fapi/v1/marginType", {"symbol": symbol, "marginType": want})
            return self._ok()
        except BinanceAPIError as exc:
            if exc.code == -4046:  # no need to change margin type
                return self._ok()
            if exc.code == -4048:  # cannot change with open position/orders: accept only if already right
                try:
                    rows = self._c._signed("GET", "/fapi/v2/positionRisk", {"symbol": symbol})
                    cur = str((rows[0] if rows else {}).get("marginType", "")).upper()
                    if (want == "ISOLATED" and cur == "ISOLATED") or (want == "CROSSED" and cur == "CROSS"):
                        return self._ok()
                except Exception:
                    pass
            return self._err(exc)


class BinanceClient(BybitClient):
    """Binance USDⓈ-M Futures client exposing the BybitClient interface."""

    exchange = "binance"
    MAINNET_URL = "https://fapi.binance.com"
    DEMO_URL = "https://demo-fapi.binance.com"
    TESTNET_URL = "https://demo-fapi.binance.com"
    SPOT_URL = "https://api.binance.com"

    def __init__(
        self,
        mode: str = "demo",
        cache_dir: str | Path = "data/cache_binance",
        public_mainnet: bool = True,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        timeout: int = 15,
    ) -> None:
        load_dotenv()
        self.mode = mode.lower().strip()
        self.is_demo = self.mode in ("demo", "testnet", "paper")
        self.testnet = self.mode == "testnet"
        self.private_base_url = os.getenv("BINANCE_DEMO_URL", self.DEMO_URL) if self.is_demo else self.MAINNET_URL
        self.public_base_url = self.MAINNET_URL if public_mainnet else self.private_base_url
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = max(10, min(int(timeout), 15))

        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "vika-binance/1.0"})
        self._owner_tid = threading.get_ident()
        self._session_lock = threading.RLock()
        self._thread_public_sessions: Dict[int, requests.Session] = {}
        self._thread_private_clients: Dict[int, Any] = {}
        self._auto_private_client = False
        self._time_offset_ms = 0
        self._time_synced = False

        if api_key is not None:
            self.api_key = api_key
        elif self.is_demo:
            self.api_key = os.getenv("BINANCE_DEMO_API_KEY", "").strip()
        else:
            self.api_key = os.getenv("BINANCE_API_KEY", "").strip()
        if api_secret is not None:
            self.api_secret = api_secret
        elif self.is_demo:
            self.api_secret = os.getenv("BINANCE_DEMO_API_SECRET", "").strip()
        else:
            self.api_secret = os.getenv("BINANCE_API_SECRET", "").strip()

        self._shim = _PrivateShim(self)
        self._private_client: Any = self._shim if self.has_credentials else None

    # ------------------------------------------------------------------
    # HTTP layer
    # ------------------------------------------------------------------
    @property
    def has_credentials(self) -> bool:
        return bool(self.api_key and self.api_secret and "your_binance" not in self.api_key.lower())

    def _http(self, method: str, url: str, headers: Optional[Dict[str, str]] = None) -> Any:
        sess = self._get_public_session()
        resp = sess.request(method, url, headers=headers or {}, timeout=(10, self.timeout))
        try:
            payload = resp.json()
        except ValueError:
            payload = {"code": -resp.status_code, "msg": resp.text[:200]}
        if resp.status_code >= 400 or (isinstance(payload, dict) and int(payload.get("code", 0) or 0) < 0):
            code = int(payload.get("code", -resp.status_code) or -resp.status_code) if isinstance(payload, dict) else -resp.status_code
            msg = payload.get("msg", "") if isinstance(payload, dict) else str(payload)
            raise BinanceAPIError(code, msg, url.split("?")[0])
        return payload

    def _public_get(self, path: str, params: Optional[Dict[str, Any]] = None, retries: int = 4) -> Any:
        url = f"{self.public_base_url}{path}"
        if params:
            url += "?" + urlencode({k: v for k, v in params.items() if v is not None})
        backoff = 0.5
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                return self._http("GET", url)
            except BinanceAPIError as exc:
                last_err = exc
                if exc.code not in (-429, -418, -1003, -1001, -1007, -500, -502, -503, -504):
                    raise
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
            if attempt < retries - 1:
                time.sleep(backoff)
                backoff = min(backoff * 2, 6.0)
        raise RuntimeError(f"Failed public GET {path} after {retries} retries: {last_err}")

    def _sync_time(self) -> None:
        try:
            srv = self._http("GET", f"{self.private_base_url}/fapi/v1/time")
            self._time_offset_ms = int(srv["serverTime"]) - int(time.time() * 1000)
            self._time_synced = True
        except Exception as exc:
            logger.debug("Binance time sync failed: %s", exc)

    def _signed(self, method: str, path: str, params: Optional[Dict[str, Any]] = None, base: Optional[str] = None) -> Any:
        if not self.has_credentials:
            raise RuntimeError("Private Binance client unavailable. Configure BINANCE_API_KEY / BINANCE_API_SECRET in .env.")
        if not self._time_synced:
            self._sync_time()
        root = base or self.private_base_url
        for attempt in range(3):
            p = {k: v for k, v in (params or {}).items() if v is not None}
            p["timestamp"] = int(time.time() * 1000) + self._time_offset_ms
            p["recvWindow"] = 10000
            qs = urlencode(p)
            sig = hmac.new(self.api_secret.encode(), qs.encode(), hashlib.sha256).hexdigest()
            url = f"{root}{path}?{qs}&signature={sig}"
            try:
                return self._http(method, url, headers={"X-MBX-APIKEY": self.api_key})
            except BinanceAPIError as exc:
                if exc.code == -1021 and attempt < 2:  # timestamp outside recvWindow
                    self._sync_time()
                    continue
                if exc.code in (-1001, -1007) and method == "GET" and attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise
            except requests.RequestException:
                if method == "GET" and attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Binance signed {method} {path} failed")

    def _require_private(self) -> Any:
        if not self.has_credentials:
            raise RuntimeError("Private Binance client unavailable. Configure BINANCE_API_KEY and BINANCE_API_SECRET in .env.")
        return self._shim

    def ensure_thread_private_client(self) -> Any:
        return self._require_private()

    def reset_sessions(self) -> None:
        with self._session_lock:
            for sess in [self._session] + list(self._thread_public_sessions.values()):
                try:
                    sess.close()
                except Exception:
                    pass
            self._thread_public_sessions.clear()
            self._session = requests.Session()
            self._session.headers.update({"User-Agent": "vika-binance/1.0"})

    # ------------------------------------------------------------------
    # Public market data
    # ------------------------------------------------------------------
    def get_linear_instruments(self) -> Dict[str, InstrumentSpec]:
        info = self._public_get("/fapi/v1/exchangeInfo")
        fi_hours: Dict[str, float] = {}
        try:
            for row in self._public_get("/fapi/v1/fundingInfo", retries=2) or []:
                fi_hours[row["symbol"]] = _f(row.get("fundingIntervalHours"), 8.0)
        except Exception:
            pass
        specs: Dict[str, InstrumentSpec] = {}
        for s in info.get("symbols", []):
            if s.get("contractType") != "PERPETUAL" or s.get("quoteAsset") != "USDT" or s.get("status") != "TRADING":
                continue
            flt = {f["filterType"]: f for f in s.get("filters", [])}
            lot = flt.get("LOT_SIZE", {})
            pf = flt.get("PRICE_FILTER", {})
            mn = flt.get("MIN_NOTIONAL", {})
            sym = s["symbol"]
            specs[sym] = InstrumentSpec(
                symbol=sym,
                base_coin=s.get("baseAsset", ""),
                quote_coin="USDT",
                status="Trading",
                min_order_qty=_f(lot.get("minQty")),
                qty_step=_f(lot.get("stepSize"), 0.001),
                min_notional=_f(mn.get("notional"), 5.0),
                tick_size=_f(pf.get("tickSize"), 0.0001),
                min_leverage=1.0,
                max_leverage=50.0,
                symbol_type=str(s.get("underlyingType", "") or "").lower().replace("coin", ""),
                funding_interval_hours=fi_hours.get(sym, 8.0),
            )
        return specs

    def get_tickers(self) -> Dict[str, Dict[str, Any]]:
        t24 = self._public_get("/fapi/v1/ticker/24hr")
        prem = {}
        try:
            prem = {p["symbol"]: p for p in self._public_get("/fapi/v1/premiumIndex", retries=2)}
        except Exception:
            pass
        out: Dict[str, Dict[str, Any]] = {}
        for t in t24:
            sym = t.get("symbol", "")
            if not sym:
                continue
            p = prem.get(sym, {})
            fr_raw = p.get("lastFundingRate")
            fr = _f(fr_raw, float("nan")) if fr_raw not in (None, "") else float("nan")
            fr_val = fr if math.isfinite(fr) else None
            out[sym] = {
                "last_price": _f(t.get("lastPrice")),
                "price_24h_pcnt": _f(t.get("priceChangePercent")) / 100.0,
                "turnover_24h": _f(t.get("quoteVolume")),
                "volume_24h": _f(t.get("volume")),
                "funding_rate": fr_val,
                "funding_rate_available": fr_val is not None,
                "open_interest": 0.0,
                "open_interest_value": 0.0,
                "funding_interval_hours": 0.0,
            }
        return out

    def _klines_raw(self, symbol: str, interval: str, start_ms: Optional[int] = None,
                    end_ms: Optional[int] = None, limit: int = 1500) -> List[List[Any]]:
        params: Dict[str, Any] = {"symbol": symbol, "interval": BINANCE_INTERVAL[str(interval)], "limit": min(int(limit), 1500)}
        if start_ms is not None:
            params["startTime"] = int(start_ms)
        if end_ms is not None:
            params["endTime"] = int(end_ms)
        rows = self._public_get("/fapi/v1/klines", params=params) or []
        # Binance: [openTime, open, high, low, close, volume, closeTime, quoteVolume, ...] oldest first
        return [[int(r[0]), r[1], r[2], r[3], r[4], r[5], r[7]] for r in rows]

    @staticmethod
    def _to_df(rows: List[List[Any]]) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame(columns=KLINE_COLUMNS)
        df = pd.DataFrame(rows, columns=KLINE_COLUMNS)
        df["timestamp"] = df["timestamp"].astype("int64")
        for col in ("open", "high", "low", "close", "volume", "turnover"):
            df[col] = df[col].astype("float64")
        return df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    def _fetch_kline_range(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        from bot.bybit_client import INTERVAL_TO_MS

        step = INTERVAL_TO_MS[str(interval)]
        rows: List[List[Any]] = []
        cur = int(start_ms)
        for _ in range(int((end_ms - start_ms) / (step * 1490)) + 5):
            if cur > end_ms:
                break
            batch = self._klines_raw(symbol, interval, start_ms=cur, end_ms=end_ms, limit=1500)
            if not batch:
                break
            rows.extend(batch)
            last = int(batch[-1][0])
            if len(batch) < 1500 or last >= end_ms:
                break
            cur = last + step
        return self._to_df(rows)

    def fetch_recent_klines_df(self, symbol: str, interval: str, limit: int = 600) -> pd.DataFrame:
        """Latest `limit` klines (forming bar included; the runner strips it), single request."""
        return self._to_df(self._klines_raw(symbol, interval, limit=limit))

    def get_open_interest(self, symbol: str, interval_time: str = "15min", limit: int = 30) -> Optional[pd.DataFrame]:
        try:
            rows = self._public_get(
                "/futures/data/openInterestHist",
                params={"symbol": symbol, "period": _OI_PERIOD.get(interval_time, "15m"), "limit": min(limit, 500)},
                retries=2,
            )
            if not rows:
                return None
            df = pd.DataFrame(rows)
            df["timestamp"] = df["timestamp"].astype("int64")
            df["openInterest"] = df["sumOpenInterest"].astype("float64")
            return df[["timestamp", "openInterest"]].sort_values("timestamp").reset_index(drop=True)
        except Exception:
            return None

    def get_funding_history(self, symbol: str, start_ms: Optional[int] = None, end_ms: Optional[int] = None,
                            limit: int = 200) -> Optional[pd.DataFrame]:
        try:
            rows = self._public_get(
                "/fapi/v1/fundingRate",
                params={"symbol": symbol, "startTime": start_ms, "endTime": end_ms, "limit": min(limit, 1000)},
                retries=2,
            )
            if not rows:
                return None
            df = pd.DataFrame(rows)
            df["timestamp"] = df["fundingTime"].astype("int64")
            df["fundingRate"] = df["fundingRate"].astype("float64")
            return df[["timestamp", "fundingRate"]].sort_values("timestamp").reset_index(drop=True)
        except Exception:
            return None

    def fetch_account_ratio_rows(self, symbol: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Crowd long share per hour, in Bybit account-ratio shape: [{timestamp, buyRatio, sellRatio}]."""
        rows = self._public_get(
            "/futures/data/globalLongShortAccountRatio",
            params={"symbol": symbol, "period": "1h", "limit": min(int(limit), 500)},
            retries=3,
        ) or []
        return [
            {"timestamp": int(r["timestamp"]), "buyRatio": _f(r.get("longAccount")), "sellRatio": _f(r.get("shortAccount"))}
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Account
    # ------------------------------------------------------------------
    def get_api_key_info(self) -> Dict[str, Any]:
        r = self._signed("GET", "/sapi/v1/account/apiRestrictions", base=self.SPOT_URL)
        fut = _truthy(r.get("enableFutures"))
        return {
            "readOnly": 0 if fut else 1,
            "permissions": {"ContractTrade": ["Order", "Position"] if fut else []},
            "withdrawEnabled": _truthy(r.get("enableWithdrawals")),
            "ipRestrict": _truthy(r.get("ipRestrict")),
        }

    def get_wallet_balance(self, coin: str = "USDT") -> Dict[str, float]:
        acct = self._signed("GET", "/fapi/v2/account")
        wallet = _f(acct.get("totalWalletBalance"))
        equity = _f(acct.get("totalMarginBalance"), wallet)
        avail = _f(acct.get("availableBalance"))
        for a in acct.get("assets", []):
            if a.get("asset") == coin:
                wallet = _f(a.get("walletBalance"), wallet)
                equity = _f(a.get("marginBalance"), equity)
                avail = _f(a.get("availableBalance"), avail)
                break
        return {"wallet_balance": wallet, "total_equity": equity, "equity": equity, "available": avail}

    def set_leverage(self, symbol: str, leverage: int) -> None:
        self._signed("POST", "/fapi/v1/leverage", {"symbol": symbol, "leverage": int(leverage)})

    def ensure_isolated_margin_and_leverage(self, symbol: str, leverage: int = 10) -> None:
        resp = self._shim.switch_margin_mode(symbol=symbol, tradeMode=1)
        if resp.get("retCode") != 0:
            raise RuntimeError(f"Failed activating ISOLATED margin for {symbol}: {resp}")
        self.set_leverage(symbol, leverage)

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------
    def _new_order(self, symbol: str, side: str, order_type: str, qty: float, price: Optional[float] = None,
                   reduce_only: bool = False, tif: Optional[str] = None, client_id: Optional[str] = None) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "symbol": symbol,
            "side": _side_to_binance(side),
            "type": order_type,
            "quantity": fmt_num(qty),
            "newOrderRespType": "RESULT",
        }
        if order_type == "LIMIT":
            params["price"] = fmt_num(price or 0.0)
            params["timeInForce"] = tif or "GTC"
        if reduce_only:
            params["reduceOnly"] = "true"
        if client_id:
            params["newClientOrderId"] = client_id[:36]
        return self._signed("POST", "/fapi/v1/order", params)

    def _open_algo_orders(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        rows = self._signed("GET", "/fapi/v1/openAlgoOrders", {"symbol": symbol} if symbol else {})
        if isinstance(rows, dict):
            rows = rows.get("orders") or rows.get("rows") or []
        return list(rows or [])

    def _close_orders(self, symbol: str, kind: str, algo_rows: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        rows = algo_rows if algo_rows is not None else self._open_algo_orders(symbol)
        return [
            r for r in rows
            if r.get("symbol") == symbol and str(r.get("orderType") or r.get("type")) == kind and _truthy(r.get("closePosition"))
        ]

    def _place_close_order(self, symbol: str, kind: str, close_side: str, trigger: float) -> Dict[str, Any]:
        return self._signed("POST", "/fapi/v1/algoOrder", {
            "algoType": "CONDITIONAL",
            "symbol": symbol,
            "side": close_side,
            "type": kind,
            "triggerPrice": fmt_num(trigger),
            "workingType": "MARK_PRICE",
            "closePosition": "true",
        })

    def _cancel_algo(self, algo_id: Any) -> bool:
        try:
            self._signed("DELETE", "/fapi/v1/algoOrder", {"algoId": int(algo_id)})
            return True
        except BinanceAPIError as exc:
            if exc.code in (-2011, -2013):  # unknown / already gone
                return False
            raise

    def _position_row(self, symbol: str) -> Optional[Dict[str, Any]]:
        for p in self._signed("GET", "/fapi/v2/positionRisk", {"symbol": symbol}) or []:
            if _f(p.get("positionAmt")) != 0.0:
                return p
        return None

    def _replace_close_order(self, symbol: str, kind: str, trigger: float) -> int:
        """Move the position's stop (STOP_MARKET) or TP (TAKE_PROFIT_MARKET). Returns 0, 34040 (unchanged) or 10001 (no position)."""
        pos = self._position_row(symbol)
        if pos is None:
            return 10001
        close_side = "SELL" if _f(pos.get("positionAmt")) > 0 else "BUY"
        old = self._close_orders(symbol, kind)
        if any(abs(_f(o.get("triggerPrice")) - trigger) <= abs(trigger) * 1e-9 and o.get("side") == close_side for o in old):
            for o in old:  # keep exactly one stop at the requested price
                if not (abs(_f(o.get("triggerPrice")) - trigger) <= abs(trigger) * 1e-9 and o.get("side") == close_side):
                    self._cancel_algo(o.get("algoId"))
            return 34040
        try:
            self._place_close_order(symbol, kind, close_side, trigger)
        except BinanceAPIError as exc:
            if not old or exc.code == -2021:
                # -2021 "would immediately trigger": price is already past the new stop - keep the old stop in place and
                # let the caller close at market; swapping would leave the position unprotected.
                raise
            # Exchange refused a second close-all order: swap them (old one out, new one in), restore on failure.
            logger.warning("Binance refused new %s for %s while old exists (%s); swapping", kind, symbol, exc)
            for o in old:
                self._cancel_algo(o.get("algoId"))
            try:
                self._place_close_order(symbol, kind, close_side, trigger)
            except Exception:
                restore = _f(old[0].get("triggerPrice"))
                if restore > 0:
                    self._place_close_order(symbol, kind, close_side, restore)
                raise
            return 0
        for o in old:
            self._cancel_algo(o.get("algoId"))
        return 0

    def _place_order_bybit_style(self, **kw: Any) -> Dict[str, Any]:
        symbol = kw["symbol"]
        side = kw["side"]
        otype = str(kw.get("orderType", "Market")).upper()
        qty = _f(kw.get("qty"))
        reduce_only = _truthy(kw.get("reduceOnly"))
        tif = str(kw.get("timeInForce") or "GTC").upper()
        if tif not in ("GTC", "IOC", "FOK", "GTX"):
            tif = "GTC"
        res = self._new_order(
            symbol, side, "LIMIT" if otype == "LIMIT" else "MARKET", qty,
            price=_f(kw.get("price")) if otype == "LIMIT" else None,
            reduce_only=reduce_only, tif=tif, client_id=kw.get("orderLinkId"),
        )
        oid = str(res.get("orderId", ""))
        sl = kw.get("stopLoss")
        if sl not in (None, "", "0") and not reduce_only:
            close_side = "SELL" if _side_to_binance(side) == "BUY" else "BUY"
            try:
                self._place_close_order(symbol, "STOP_MARKET", close_side, _f(sl))
            except Exception as exc:
                filled = _f(res.get("executedQty"))
                if otype == "MARKET" and filled > 0:
                    logger.error("Stop refused for fresh %s position (%s): closing it at market", symbol, exc)
                    try:
                        self._new_order(symbol, close_side, "MARKET", filled, reduce_only=True)
                    except Exception as exc2:
                        logger.critical("FAILED to close unprotected %s position: %s", symbol, exc2)
                elif otype == "LIMIT":
                    try:
                        self._signed("DELETE", "/fapi/v1/order", {"symbol": symbol, "orderId": int(oid)})
                    except Exception:
                        pass
                raise BinanceAPIError(getattr(exc, "code", -1), f"stop-loss refused, entry undone: {exc}", "/fapi/v1/algoOrder")
        return {"orderId": oid, "orderLinkId": str(res.get("clientOrderId", ""))}

    def place_limit_entry_with_sl(self, symbol: str, side: str, qty: float, price: float, stop_loss: float) -> Dict[str, Any]:
        return self._place_order_bybit_style(symbol=symbol, side=side, orderType="Limit", qty=qty, price=price, stopLoss=stop_loss)

    def place_market_order_with_sl(self, symbol: str, side: str, qty: float, stop_loss: float) -> Dict[str, Any]:
        return self._place_order_bybit_style(symbol=symbol, side=side, orderType="Market", qty=qty, stopLoss=stop_loss)

    def place_limit_tp_order(self, symbol: str, side: str, qty: float, price: float) -> Dict[str, Any]:
        res = self._new_order(symbol, side, "LIMIT", qty, price=price, reduce_only=True, tif="GTC")
        return {"orderId": str(res.get("orderId", "")), "orderLinkId": str(res.get("clientOrderId", ""))}

    def close_position_market(self, symbol: str, side: str, qty: float) -> Dict[str, Any]:
        res = self._new_order(symbol, side, "MARKET", qty, reduce_only=True)
        return {"orderId": str(res.get("orderId", ""))}

    def set_trading_stop(self, symbol: str, stop_loss: float, position_idx: int = 0) -> Dict[str, Any]:
        code = self._replace_close_order(symbol, "STOP_MARKET", float(stop_loss))
        if code == 10001:
            raise RuntimeError(f"set_trading_stop error: no open position for {symbol}")
        return {}

    # ------------------------------------------------------------------
    # Queries (returned in Bybit shapes)
    # ------------------------------------------------------------------
    def get_positions(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        rows = self._signed("GET", "/fapi/v2/positionRisk", {"symbol": symbol} if symbol else {}) or []
        algo = self._open_algo_orders(symbol)
        out: List[Dict[str, Any]] = []
        for p in rows:
            amt = _f(p.get("positionAmt"))
            if amt == 0.0:
                continue
            sym = p["symbol"]
            stops = self._close_orders(sym, "STOP_MARKET", algo)
            tps = self._close_orders(sym, "TAKE_PROFIT_MARKET", algo)
            ps = str(p.get("positionSide", "BOTH")).upper()
            out.append({
                "symbol": sym,
                "side": "Buy" if amt > 0 else "Sell",
                "size": str(abs(amt)),
                "avgPrice": str(p.get("entryPrice", "0")),
                "markPrice": str(p.get("markPrice", "0")),
                "unrealisedPnl": str(p.get("unRealizedProfit", "0")),
                "leverage": str(p.get("leverage", "")),
                "liqPrice": str(p.get("liquidationPrice", "")),
                "positionIM": str(p.get("isolatedWallet") or p.get("isolatedMargin") or "0"),
                "positionValue": str(abs(_f(p.get("notional")))),
                "stopLoss": str(stops[0].get("triggerPrice")) if stops else "",
                "takeProfit": str(tps[0].get("triggerPrice")) if tps else "",
                "positionIdx": 0 if ps == "BOTH" else (1 if ps == "LONG" else 2),
                "tradeMode": 1 if str(p.get("marginType", "")).lower() == "isolated" else 0,
                "updatedTime": str(p.get("updateTime", "0")),
                "createdTime": str(p.get("updateTime", "0")),
            })
        if symbol is None:
            self._cancel_orphan_close_orders({p["symbol"] for p in out}, algo)
        return out

    def _cancel_orphan_close_orders(self, open_syms: set, algo_rows: List[Dict[str, Any]], min_age_ms: int = 60_000) -> None:
        """Close-all stops left behind after a position is gone (e.g. closed by the limit TP)."""
        now_ms = int(time.time() * 1000) + self._time_offset_ms
        for r in algo_rows:
            if not _truthy(r.get("closePosition")) or r.get("symbol") in open_syms:
                continue
            if now_ms - int(_f(r.get("createTime"), now_ms)) < min_age_ms:
                continue
            try:
                self._cancel_algo(r.get("algoId"))
                logger.info("Cancelled orphan %s close order for %s (no position)", r.get("orderType"), r.get("symbol"))
            except Exception as exc:
                logger.debug("orphan cancel failed for %s: %s", r.get("symbol"), exc)

    @staticmethod
    def _map_order(o: Dict[str, Any]) -> Dict[str, Any]:
        otype = str(o.get("type") or o.get("origType") or "").upper()
        qty = _f(o.get("origQty"))
        done = _f(o.get("executedQty"))
        stop_type = {"STOP_MARKET": "StopLoss", "STOP": "StopLoss", "TAKE_PROFIT_MARKET": "TakeProfit",
                     "TAKE_PROFIT": "TakeProfit", "TRAILING_STOP_MARKET": "TrailingStop"}.get(otype, "")
        return {
            "orderId": str(o.get("orderId", "")),
            "orderLinkId": str(o.get("clientOrderId", "")),
            "symbol": o.get("symbol", ""),
            "side": _side_to_bybit(o.get("side", "")),
            "orderType": "Limit" if otype in ("LIMIT", "STOP", "TAKE_PROFIT") else "Market",
            "price": str(o.get("price", "0")),
            "qty": str(qty),
            "cumExecQty": str(done),
            "leavesQty": str(max(0.0, qty - done)),
            "avgPrice": str(o.get("avgPrice", "0")),
            "reduceOnly": _truthy(o.get("reduceOnly")),
            "stopOrderType": stop_type,
            "orderFilter": "StopOrder" if stop_type else "Order",
            "orderStatus": _ORDER_STATUS.get(str(o.get("status", "")).upper(), str(o.get("status", ""))),
            "createdTime": str(o.get("time", o.get("updateTime", "0"))),
            "updatedTime": str(o.get("updateTime", "0")),
        }

    def get_open_orders(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        """Regular resting orders only (limit TP, DCA). The SL lives in the algo service, like Bybit's position SL."""
        rows = self._signed("GET", "/fapi/v1/openOrders", {"symbol": symbol} if symbol else {}) or []
        return [self._map_order(o) for o in rows]

    def get_order_status(self, symbol: str, order_id: str) -> Optional[Dict[str, Any]]:
        oid = str(order_id)
        try:
            if oid.startswith(ALGO_PREFIX):
                r = self._signed("GET", "/fapi/v1/algoOrder", {"algoId": int(oid[len(ALGO_PREFIX):])})
                return {"orderId": oid, "symbol": symbol, "orderStatus": str(r.get("algoStatus", "")).title()}
            return self._map_order(self._signed("GET", "/fapi/v1/order", {"symbol": symbol, "orderId": int(oid)}))
        except BinanceAPIError as exc:
            if exc.code == -2013:  # order does not exist
                return None
            raise
        except ValueError:
            return None

    def get_closed_pnl(self, symbol: str, start_ms: int, limit: int = 50) -> List[Dict[str, Any]]:
        """Closing fills grouped per order, net of close fee and pro-rata open fee (Bybit closedPnl semantics)."""
        now_ms = int(time.time() * 1000) + self._time_offset_ms
        trades: List[Dict[str, Any]] = []
        cur = int(start_ms)
        while cur < now_ms:
            end = min(cur + SEVEN_DAYS_MS - 1, now_ms)
            from_id: Optional[int] = None
            for _ in range(20):
                params: Dict[str, Any] = {"symbol": symbol, "limit": 1000}
                if from_id is None:
                    params.update({"startTime": cur, "endTime": end})
                else:
                    params["fromId"] = from_id
                batch = self._signed("GET", "/fapi/v1/userTrades", params) or []
                batch = [t for t in batch if int(t.get("time", 0)) <= end]
                trades.extend(batch)
                if len(batch) < 1000:
                    break
                from_id = int(batch[-1]["id"]) + 1
            cur = end + 1
        seen: set = set()
        uniq = []
        for t in sorted(trades, key=lambda t: (int(t.get("time", 0)), int(t.get("id", 0)))):
            if t.get("id") in seen:
                continue
            seen.add(t.get("id"))
            uniq.append(t)

        asset_px: Dict[str, float] = {"USDT": 1.0, "USDC": 1.0, "BUSD": 1.0}

        def fee_usdt(t: Dict[str, Any]) -> float:
            asset = str(t.get("commissionAsset", "USDT")).upper()
            if asset not in asset_px:  # e.g. BNB fee discount: convert at the current asset price
                try:
                    asset_px[asset] = _f((self._public_get("/fapi/v1/ticker/price", {"symbol": asset + "USDT"}, retries=2) or {}).get("price"))
                except Exception:
                    asset_px[asset] = 0.0
            return _f(t.get("commission")) * asset_px[asset]

        # The first fill after the position was opened is the entry; fills on the opposite side are closes.
        # (A close at exactly the entry price has realizedPnl == 0 and must not be mistaken for an entry.)
        entry_side = str(uniq[0].get("side", "")).upper() if uniq else ""
        closes = [t for t in uniq if str(t.get("side", "")).upper() != entry_side] if entry_side else []
        opens = [t for t in uniq if str(t.get("side", "")).upper() == entry_side]
        open_qty = sum(_f(t.get("qty")) for t in opens)
        open_fee = sum(fee_usdt(t) for t in opens)
        open_px = (sum(_f(t.get("qty")) * _f(t.get("price")) for t in opens) / open_qty) if open_qty > 0 else 0.0

        by_order: Dict[str, List[Dict[str, Any]]] = {}
        for t in closes:
            by_order.setdefault(str(t.get("orderId")), []).append(t)
        out: List[Dict[str, Any]] = []
        for oid, ts in by_order.items():
            q = sum(_f(t.get("qty")) for t in ts)
            if q <= 0:
                continue
            px = sum(_f(t.get("qty")) * _f(t.get("price")) for t in ts) / q
            share = min(1.0, q / open_qty) if open_qty > 0 else 0.0
            pnl = sum(_f(t.get("realizedPnl")) for t in ts) - sum(fee_usdt(t) for t in ts) - open_fee * share
            last_t = max(int(t.get("time", 0)) for t in ts)
            out.append({
                "symbol": symbol,
                "orderId": oid,
                "side": _side_to_bybit(ts[0].get("side", "")),
                "qty": str(q),
                "closedSize": str(q),
                "avgEntryPrice": str(open_px),
                "avgExitPrice": str(px),
                "closedPnl": str(round(pnl, 8)),
                "createdTime": str(last_t),
                "updatedTime": str(last_t),
            })
        out.sort(key=lambda r: int(r["updatedTime"]), reverse=True)
        return out[: max(1, int(limit))]

    def cancel_order(self, symbol: str, order_id: str) -> bool:
        oid = str(order_id)
        if oid.startswith(ALGO_PREFIX):
            return self._cancel_algo(oid[len(ALGO_PREFIX):])
        try:
            self._signed("DELETE", "/fapi/v1/order", {"symbol": symbol, "orderId": int(oid)})
            return True
        except BinanceAPIError as exc:
            if exc.code in (-2011, -2013):  # unknown order: already filled or cancelled
                logger.warning("cancel_order %s (already filled/cancelled) for %s (%s)", exc.code, symbol, oid)
                return False
            raise

    def cancel_all_orders(self, symbol: str) -> None:
        """Cancels resting orders AND the stop/TP of `symbol` (used before a panic market close)."""
        self._signed("DELETE", "/fapi/v1/allOpenOrders", {"symbol": symbol})
        try:
            self._signed("DELETE", "/fapi/v1/algoOpenOrders", {"symbol": symbol})
        except BinanceAPIError as exc:
            logger.debug("algoOpenOrders cancel note for %s: %s", symbol, exc)

    def get_top_usdt_perpetuals(self, top_n: int = 100, max_min_order_usdt: float = 20.0,
                                exclude_stablecoins: bool = True, crypto_only: bool = True) -> List[InstrumentSpec]:
        specs = self.get_linear_instruments()
        tickers = self.get_tickers()
        eligible: List[InstrumentSpec] = []
        for sym, spec in specs.items():
            t = tickers.get(sym)
            if not t or t["last_price"] <= 0 or t["turnover_24h"] <= 0:
                continue
            if exclude_stablecoins and spec.base_coin.upper() in STABLECOIN_BASE_COINS:
                continue
            if crypto_only and not spec.is_pure_crypto:
                continue
            spec.last_price, spec.turnover_24h, spec.volume_24h = t["last_price"], t["turnover_24h"], t["volume_24h"]
            spec.funding_rate = t.get("funding_rate")
            if spec.min_order_usdt <= max_min_order_usdt:
                eligible.append(spec)
        eligible.sort(key=lambda s: s.turnover_24h, reverse=True)
        return eligible[:top_n]


def make_client(exchange: str, **kwargs: Any) -> BybitClient:
    """Factory: 'binance' -> BinanceClient, anything else -> BybitClient."""
    if str(exchange or "bybit").strip().lower() == "binance":
        kwargs.setdefault("cache_dir", "data/cache_binance")
        return BinanceClient(**kwargs)
    return BybitClient(**kwargs)
