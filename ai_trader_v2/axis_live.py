"""AXIS on real money (owner, 01.01.2027 05:28): the entries of AXIS of the main paper bot are repeated on the Bybit account,
all the free money with leverage 10, take and stop stay on the exchange. Off until the owner switches it on in /bumaga.
When the money of the account is LOSS_PCT % below what it was at the switch-on, it switches itself off."""
from __future__ import annotations

import html
import logging
import threading
import time
from typing import Any, Callable, Dict

from ai_trader_v2 import key_bot as KB
from ai_trader_v2 import rule_scanner as RS
from ai_trader_v2.main_paper import BOOK_BACK, BOOK_WALL
from bot.bybit_client import fmt_num, round_step_down, round_tick

logger = logging.getLogger(__name__)
SYMBOL = "AXISUSDT"
LEVERAGE = 10
# of the free money, tried in turn: Bybit also holds the fees of both sides and a price reserve of a market order, and at
# x10 0.98 was refused (110007, 01.01.2027 06:37). A refused order does not exist, so a smaller one is safe to send.
SHARES = (0.92, 0.85, 0.75)
NOT_ENOUGH = "110007"
LOSS_PCT = 30.0     # owner, 05:29: "put 30" (about two stops in a row)
# owner, 01.01.2027 17:07: on real money the way ahead has to be free of a wall up to 2% (the paper looks up to its take),
# and take and stop are counted from the price really paid, not from the paper's price
CLEAR = 0.02
KV_ON, KV_BASE = "axis_live_on", "axis_live_base"


class AxisLive:
    def __init__(self, client: Any, journal: Any, send_fn: Callable[[str], None], api: Any = None) -> None:
        self.client, self.journal, self.send_fn, self.api = client, journal, send_fn, api
        self._lock = threading.Lock()

    def is_on(self) -> bool:
        return self.journal.get_kv(KV_ON, "") == "1"

    def _equity(self) -> float:
        return float(self.client.get_wallet_balance()["total_equity"])

    def turn_on(self) -> str:
        with self._lock:
            base = self._equity()
            if base <= 0:
                return "⚠️ На счёте нет денег, AXIS не включён."
            self.journal.set_kv(KV_BASE, str(base))
            self.journal.set_kv(KV_ON, "1")
        return (f"🔴 <b>AXIS на живых деньгах ВКЛЮЧЁН</b>. Сейчас на счёте ${base:.2f}. Сделка: все свободные деньги, плечо {LEVERAGE}. "
                f"Остановится сам, если на счёте станет ${base * (1 - LOSS_PCT / 100):.2f} (минус {LOSS_PCT:g}%). Входит вместе с бумажным AXIS.")

    def turn_off(self) -> str:
        self.journal.set_kv(KV_ON, "")
        return "AXIS на живых деньгах выключен. Открытая сделка, если есть, останется со своими тейком и стопом на Bybit."

    def status(self) -> str:
        state = "ВКЛЮЧЁН" if self.is_on() else "выключен"
        return (f"🔴 <b>AXIS на живых деньгах: {state}</b>\nВсе свободные деньги счёта, плечо {LEVERAGE}, тейк и стоп стоят на Bybit "
                f"и считаются от цены покупки. Не входит, если стенка ближе {CLEAR * 100:g}%. "
                f"Стоп торговли AXIS: минус {LOSS_PCT:g}% от денег на счёте при включении.")

    def check_limit(self) -> bool:
        """True: still on. Off by itself once the loss limit is reached. Never raises."""
        try:
            if not self.is_on():
                return False
            if self.client.get_positions(SYMBOL):
                return True  # judged when the trade is closed, not on its unrealised swings
            base = float(self.journal.get_kv(KV_BASE, "0") or 0)
            equity = self._equity()
            if base > 0 and equity <= base * (1 - LOSS_PCT / 100):
                self.journal.set_kv(KV_ON, "")
                self.send_fn(f"⛔ <b>AXIS на живых деньгах остановлен</b>: на счёте ${equity:.2f}, это минус {LOSS_PCT:g}% от ${base:.2f}.")
                return False
            return True
        except Exception as exc:
            logger.warning("AXIS live: balance check failed: %s", exc)
            return False  # unknown money: no new trade

    def _order(self, side: int, qty: float, take: float, stop: float) -> None:
        resp = self.client._require_private().place_order(
            category="linear", symbol=SYMBOL, side="Buy" if side > 0 else "Sell", orderType="Market", qty=fmt_num(qty),
            timeInForce="IOC", positionIdx=0, tpslMode="Full", takeProfit=fmt_num(take), stopLoss=fmt_num(stop), slTriggerBy="MarkPrice")
        if resp.get("retCode") != 0:
            raise RuntimeError(f"{resp.get('retMsg')} (ErrCode: {resp.get('retCode')})")

    def _wall(self, side: int) -> float:
        """The biggest order in the way within CLEAR, in usual orders."""
        api = self.api or RS.BybitPublic(5)
        walls = KB.book_lean(api, SYMBOL, CLEAR, side, BOOK_BACK)[2]
        return walls[0 if side > 0 else 1]

    def _from_fill(self, side: int, take_part: float, stop_part: float, tick: float) -> Any:
        """Moves take and stop to stand from the price of the open position: (price, take, stop), or None if that failed."""
        try:
            for _ in range(5):
                held = self.client.get_positions(SYMBOL)
                paid = float(held[0].get("avgPrice") or 0) if held else 0.0
                if paid > 0:
                    break
                time.sleep(0.5)
            else:
                return None
            take = round_tick(paid * (1 + side * take_part), tick)
            stop = round_tick(paid * (1 - side * stop_part), tick)
            resp = self.client._require_private().set_trading_stop(
                category="linear", symbol=SYMBOL, positionIdx=0, tpslMode="Full", takeProfit=fmt_num(take),
                stopLoss=fmt_num(stop), slTriggerBy="MarkPrice")
            if resp.get("retCode") not in (0, 34040):  # 34040 = not modified
                raise RuntimeError(f"{resp.get('retMsg')} (ErrCode: {resp.get('retCode')})")
            return paid, take, stop
        except Exception as exc:
            if "34040" in str(exc):
                return paid, take, stop
            logger.error("AXIS live: take and stop not moved: %s", exc)
            return None

    def enter(self, trade: Dict[str, Any]) -> bool:
        """A market order to the side of the paper trade, with its take and stop on the exchange. Never raises; only a refusal for lack of money is sent again, smaller."""
        with self._lock:
            try:
                # the pause of the main bot does not stop AXIS (owner, 01.01.2027 05:33: main bot off, AXIS only)
                if trade.get("s") != SYMBOL or not self.check_limit():
                    return False
                if self.client.get_positions(SYMBOL):
                    return False  # one AXIS trade at a time
                side = int(trade["side"])
                wall = self._wall(side)  # unknown book: it raises, and no order is sent
                if wall >= BOOK_WALL:
                    self.send_fn(f"⚠️ AXIS живой: не вошёл, впереди в пределах {CLEAR * 100:g}% стенка.")
                    return False
                spec = self.client.get_instrument_specs_for_symbols([SYMBOL])[SYMBOL]
                price = float(trade["entry"])
                free = float(self.client.get_wallet_balance()["available"])
                self.client.ensure_isolated_margin_and_leverage(SYMBOL, LEVERAGE)
                take, stop = round_tick(float(trade["take"]), spec.tick_size), round_tick(float(trade["stop"]), spec.tick_size)
                for share in SHARES:
                    qty = round_step_down(free * share * LEVERAGE / price, spec.qty_step)
                    if qty < spec.min_order_qty or qty * price < spec.min_notional:
                        self.send_fn(f"⚠️ AXIS живой: не вошёл, свободных денег ${free:.2f} не хватает на сделку.")
                        return False
                    try:
                        self._order(side, qty, take, stop)
                        break
                    except Exception as exc:
                        if NOT_ENOUGH not in str(exc) or share == SHARES[-1]:
                            raise
                        logger.warning("AXIS live: %.0f%% of $%.2f refused, trying less", share * 100, free)
                moved = self._from_fill(side, abs(float(trade["take"]) / price - 1), abs(float(trade["stop"]) / price - 1), spec.tick_size)
                paid, take, stop = moved or (price, take, stop)
                self.send_fn(f"🔴 <b>AXIS живой: {'лонг' if side > 0 else 'шорт'}</b> на ${qty * paid:.0f}, плечо {LEVERAGE}. "
                             f"Вход {'' if moved else 'около '}{paid:.4f}, тейк {take:.4f}, стоп {stop:.4f}."
                             + ("" if moved else " ⚠️ Тейк и стоп остались от цены бота, а не от покупки."))
                return True
            except Exception as exc:
                logger.error("AXIS live entry failed: %s", exc)
                self.send_fn(f"⚠️ AXIS живой: вход не получился. {html.escape(str(exc)[:200])}")
                return False
