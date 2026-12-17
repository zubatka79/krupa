"""
Telegram alerts when the trading mode switches (display only, never touches trading).

Checked after every closed-15m scan:
  * BTC regime: SHORT / LONG / neutral (BTC 4H + 1D)
  * storm on / off (BTC 1D ATR vs threshold)
  * R3 (BTC RSI 15m): shorts allowed / blocked, longs allowed / blocked
One message per scan with every change, plus a line saying what the bot can open right now.
The last state is kept in kv_state ("mode_alert_state"), so a restart does not resend anything.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

from ai_trader_v2.btc_rsi_filter import R3Config, r3_blocks

logger = logging.getLogger(__name__)
KV_KEY = "mode_alert_state"

_REGIME_TXT = {"SHORT": "🔴 SHORT-режим", "LONG": "🟢 LONG-режим", "NEUTRAL": "⚪ нейтрально (ни лонг, ни шорт)"}


def state_of(regime: Any, rsi: Optional[float], r3: R3Config) -> Dict[str, Any]:
    allow_l, allow_s = bool(regime.allow_long), bool(regime.allow_short)
    st: Dict[str, Any] = {
        "regime": "LONG" if allow_l and not allow_s else ("SHORT" if allow_s and not allow_l else "NEUTRAL"),
        "storm": bool(regime.in_storm),
    }
    if r3.enabled and rsi is not None:
        st["r3_long"] = not r3_blocks("LONG", rsi, r3)
        st["r3_short"] = not r3_blocks("SHORT", rsi, r3)
    return st


def build_message(old: Dict[str, Any], new: Dict[str, Any], regime: Any, rsi: Optional[float], r3: R3Config) -> Optional[str]:
    lines = []
    if old.get("regime") != new.get("regime"):
        lines.append(f"🧭 BTC: {_REGIME_TXT.get(old.get('regime'), '?')} → <b>{_REGIME_TXT[new['regime']]}</b>")
    if old.get("storm") != new.get("storm"):
        atr = float(getattr(regime, "atr1d_pct", 0.0) or 0.0)
        thr = float(getattr(regime, "storm_thr", 0.0) or 0.0)
        lines.append(
            f"⚡ Шторм <b>ВКЛЮЧЁН</b> (1D ATR {atr:.2f}% &gt; {thr:g}%)" if new["storm"]
            else f"🌤 Шторм <b>ВЫКЛЮЧЕН</b> (1D ATR {atr:.2f}% ≤ {thr:g}%)"
        )
    if "r3_short" in new and "r3_short" in old:
        rs = f"RSI BTC {rsi:.1f}" if rsi is not None else "RSI ?"
        if old["r3_short"] != new["r3_short"]:
            lines.append(
                f"🎯 R3: шорты <b>{'РАЗРЕШЕНЫ' if new['r3_short'] else 'ЗАПРЕЩЕНЫ'}</b> ({rs}, шорт при &lt;{100.0 - r3.threshold:.0f})"
            )
        if old["r3_long"] != new["r3_long"]:
            lines.append(
                f"🎯 R3: лонги <b>{'РАЗРЕШЕНЫ' if new['r3_long'] else 'ЗАПРЕЩЕНЫ'}</b> ({rs}, лонг при &gt;{r3.threshold:.0f})"
            )
    if not lines:
        return None
    can_s = new["regime"] == "SHORT" and new.get("r3_short", True)
    can_l = new["regime"] == "LONG" and new.get("r3_long", True)
    lines.append(f"➡️ Сейчас бот может открыть: шорт {'✅' if can_s else '⛔'} | лонг {'✅' if can_l else '⛔'}"
                 + (" | ⚡ шторм" if new["storm"] else ""))
    return "🔔 <b>ПЕРЕКЛЮЧЕНИЕ РЕЖИМА</b>\n" + "\n".join(lines)


def check_and_notify(journal: Any, notify: Any, regime: Any, rsi: Optional[float], r3: R3Config,
                     *, include_r3: bool = True) -> Optional[str]:
    """Compare with the stored state; send one message on any change. First run only stores the state."""
    try:
        new = state_of(regime, rsi, r3)
        if not include_r3:
            new.pop("r3_long", None)
            new.pop("r3_short", None)
        raw = journal.get_kv(KV_KEY, None)
        old = json.loads(raw) if raw else None
        msg = None
        if old is not None:
            # keep the last known R3 state when RSI is unavailable this scan (no false switch)
            if include_r3 and "r3_short" not in new and "r3_short" in old:
                new["r3_short"], new["r3_long"] = old["r3_short"], old["r3_long"]
            msg = build_message(old, new, regime, rsi, r3)
            if msg:
                notify(msg)
        journal.set_kv(KV_KEY, json.dumps(new))
        return msg
    except Exception as exc:
        logger.warning("Mode alert check failed (ignored): %s", exc)
        return None
