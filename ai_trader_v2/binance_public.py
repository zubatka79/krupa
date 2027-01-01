"""Public data of Binance USDT futures in the shape of reversal_scanner.BybitPublic, for the paper bots (owner, 30.12 21:39).
No keys, nothing is ever opened. The request limit of Binance counts by address and is shared with everything else on the
server, so this reader takes at most WEIGHT_MIN of its 2400 a minute and stands still when the address has used a lot."""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, List

import numpy as np
import requests

from ai_trader_v2 import reversal_scanner as RS

BASE_URL = "https://fapi.binance.com"
WEIGHT_MIN = 1700.0   # 1100 until the second bot came, 31.12; of 2400 a minute
USED_HIGH = 2100      # the whole address has used this much of the minute: wait for the next one
DEPTH = 500           # levels of one side: weight 10, against 20 for 1000


class BinancePublic:
    _lock = threading.Lock()  # class-wide: one limit for all readers
    _next = 0.0
    _blocked = 0.0            # Binance asked to stop until then (monotonic)

    def __init__(self, session: Any = None, depth: int = DEPTH) -> None:
        self._session, self.depth = session, depth
        self._local = threading.local()

    @property
    def s(self) -> Any:
        if self._session is not None:
            return self._session
        if not hasattr(self._local, "s"):
            self._local.s = requests.Session()
        return self._local.s

    @staticmethod
    def _wait_turn(weight: float) -> None:
        with BinancePublic._lock:
            if time.monotonic() < BinancePublic._blocked:
                raise RuntimeError("Binance просит подождать")
            at = max(time.monotonic(), BinancePublic._next)
            BinancePublic._next = at + weight * 60.0 / WEIGHT_MIN
        if at > time.monotonic():
            time.sleep(at - time.monotonic())

    def _ask(self, path: str, weight: float, **params: Any) -> Any:
        err: Any = None
        for _attempt in range(2):
            self._wait_turn(weight)
            try:
                r = self.s.get(BASE_URL + path, params=params, timeout=10)
            except Exception as exc:
                err = str(exc)[:150]
                continue
            if r.status_code in (418, 429):  # over the limit: everybody here stops, no second try
                try:
                    pause = float(r.headers.get("Retry-After") or 120)
                except ValueError:
                    pause = 120.0
                with BinancePublic._lock:
                    BinancePublic._blocked = time.monotonic() + max(pause, 60.0)
                raise RuntimeError(f"Binance {path}: HTTP {r.status_code}, лимит запросов")
            try:
                used = int(r.headers.get("x-mbx-used-weight-1m") or 0)
            except ValueError:
                used = 0
            if used > USED_HIGH:
                with BinancePublic._lock:
                    BinancePublic._next = max(BinancePublic._next, time.monotonic() + 61.0 - time.time() % 60)
            if r.status_code == 200:
                return r.json()
            err = f"HTTP {r.status_code}"
            if r.status_code == 400:
                break
        raise RuntimeError(f"Binance {path}: {err}")

    def get(self, path: str, **params: Any) -> Dict[str, Any]:
        """The one Bybit path the paper bots ask directly: the order book, nearest prices first."""
        if path != "/v5/market/orderbook":
            raise ValueError(path)
        d = self._ask("/fapi/v1/depth", 20 if self.depth > 500 else 10, symbol=params["symbol"], limit=self.depth)
        return {"b": d["bids"], "a": d["asks"]}

    def symbols(self) -> List[str]:
        """Coins only: no shares, metals or indexes, no contracts on their way out."""
        rows = self._ask("/fapi/v1/exchangeInfo", 1)["symbols"]
        return sorted(x["symbol"] for x in rows if x.get("contractType") == "PERPETUAL" and x.get("status") == "TRADING"
                      and x.get("quoteAsset") == "USDT" and x.get("underlyingType") == "COIN" and str(x.get("baseAsset")).upper() not in RS.SKIP_BASES)

    def _day(self) -> List[Dict[str, Any]]:
        return self._ask("/fapi/v1/ticker/24hr", 40)

    def turnovers(self) -> Dict[str, float]:
        return {str(x["symbol"]): float(x.get("quoteVolume") or 0) for x in self._day()}

    def turnover(self, symbol: str) -> float:
        """The money traded in one coin in the last 24 hours, asked now."""
        return float(self._ask("/fapi/v1/ticker/24hr", 1, symbol=symbol).get("quoteVolume") or 0)

    def day_changes(self) -> Dict[str, float]:
        return {str(x["symbol"]): float(x.get("priceChangePercent") or 0) for x in self._day()}

    def prices(self) -> Dict[str, float]:
        return {str(x["symbol"]): float(x.get("price") or 0) for x in self._ask("/fapi/v2/ticker/price", 2)}

    def klines(self, symbol: str, minutes: int, end_ms: int, limit: int = 200) -> np.ndarray:
        """Closed candles only, oldest first: every candle closes at or before end_ms."""
        name = f"{minutes}m" if minutes < 60 else RS.BINANCE_INTERVAL[minutes]
        weight = 1 if limit < 100 else 2 if limit < 500 else 5
        rows = self._ask("/fapi/v1/klines", weight, symbol=symbol, interval=name, endTime=int(end_ms) - 1, limit=max(int(limit), 1))
        rows = [[float(v) for v in x[:6]] for x in rows]
        rows = [x for x in rows if RS.close_time(x[0], minutes) <= end_ms]
        return np.array(rows, dtype=float) if rows else np.empty((0, 6))
