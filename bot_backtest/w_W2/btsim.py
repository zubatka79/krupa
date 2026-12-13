"""Portfolio simulator replicating the live H2.3 executor rules (single 100% order mode, DCA off)."""
from __future__ import annotations

import copy
import pickle
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from btdata import M15, load_15m, load_funding, load_macro, REPO
import json

START_MS = 1701388800000
N_BARS = 35136  # 2025-12-01 00:00 .. 2026-12-01 23:45
CFG = json.load(open(f"{REPO}/ai_trader_v2/config_ai_trader.json"))
DCA = CFG["dca"]


def base_params() -> Dict[str, Any]:
    return dict(
        start_balance=500.0,
        leverage=int(CFG["leverage"]),
        margin_pct=float(CFG["margin_pct_per_trade"]) / 100.0,
        cap_on=True,
        max_margin_usd=float(CFG["max_margin_usd"]),
        storm_max_margin_usd=float(CFG["storm_max_margin_usd"]),
        storm_size_mult=float(DCA["storm_size_mult"]),
        storm_slot_100=False,  # journal default storm_slot_pct_mode == 50 -> storm_size_mult applies
        max_open=int(CFG["max_open_positions"]),
        max_same_dir=int(CFG["max_same_direction"]),
        max_same_key=int(CFG["max_same_key"]),
        max_entries_per_bar=2,
        max_total_margin=float(CFG["max_total_margin_pct"]) / 100.0,
        fee_reserve=float(CFG["margin_fee_reserve_mult"]),
        daily_loss_limit_pct=float(CFG["daily_loss_limit_pct"]),
        cooldown_bars=2,
        ac_pause_hours=int(CFG["ac_pause_hours"]),
        coin_sl_cooldown_hours=int(CFG["coin_sl_cooldown_hours"]),
        prob_count=int(CFG["probation_sl_count"]),
        prob_window_days=int(CFG["probation_window_days"]),
        prob_pause_days=int(CFG["probation_pause_days"]),
        b15_adaptive=bool(CFG["btc15_adaptive_sizing"]["enabled"]),
        b15_contra_mult=float(CFG["btc15_adaptive_sizing"]["contra_mult"]),
        taper=[float(x) for x in CFG["same_dir_taper"]],
        sl_pct=float(DCA["sl_pct"]) / 100.0,
        tp_pct=float(DCA["tp_pct"]) / 100.0,
        storm_sl_pct=float(DCA["storm_sl_pct"]) / 100.0,
        storm_tp_pct=float(DCA["storm_tp_pct"]) / 100.0,
        be_trigger=float(DCA["be_trigger_pct"]) / 100.0,
        be_lock=float(DCA["be_lock_pct"]) / 100.0,
        trail_trigger=float(DCA["trail_trigger_pct"]) / 100.0,
        trail_dist=float(DCA["trail_distance_pct"]) / 100.0,
        q4_max_open=int(CFG["q4_idle_fill"]["max_open_for_entry"]),
        macro_pre_min=int(CFG["macro_pre_minutes"]),
        macro_post_min=int(CFG["macro_post_minutes"]),
        taker=0.00055,
        maker=0.0002,
        slip=0.0,  # adverse slippage fraction on market fills (entry / stop exits)
        use_macro=True,
        use_funding=True,
        min_wallet=50.0,
        min_margin=10.0,
    )


class Market:
    """Aligned arrays on the global 15m timeline + funding + macro + BTC regime."""

    def __init__(self):
        raw = load_15m()
        self.syms = sorted(raw)
        self.op, self.hi, self.lo, self.cl = {}, {}, {}, {}
        for s, df in raw.items():
            ts = df["timestamp"].to_numpy(np.int64)
            m = (ts >= START_MS) & (ts < START_MS + N_BARS * M15)
            gi = ((ts[m] - START_MS) // M15).astype(int)
            def _al(col):
                a = np.full(N_BARS, np.nan); a[gi] = df[col].to_numpy(float)[m]; return a
            self.op[s] = _al("open"); self.hi[s] = _al("high"); self.lo[s] = _al("low"); self.cl[s] = _al("close")
        fund = load_funding()
        self.fund_at: Dict[str, Dict[int, float]] = {}
        for s, (ts, fr, _) in fund.items():
            m = {}
            for t, r in zip(ts, fr):
                if t >= START_MS and (t - START_MS) % M15 == 0:
                    g = int((t - START_MS) // M15)
                    if g < N_BARS:
                        m[g] = float(r)
            self.fund_at[s] = m
        ev = load_macro()
        self.macro_events = ev
        self.reg = pickle.load(open("/home/claude/w_W2/btc_regime.pkl", "rb")).reset_index(drop=True)
        assert len(self.reg) == N_BARS
        self.reg_allow_long = self.reg["allow_long"].to_numpy(bool)
        self.reg_allow_short = self.reg["allow_short"].to_numpy(bool)
        self.reg_storm = self.reg["in_storm"].to_numpy(bool)
        self.reg_atr = self.reg["atr1d"].to_numpy(float)
        # macro blackout per bar (evaluated at bar close, window [-pre, +post) like the live guard)
        self.macro_flag: Dict[Tuple[int, int], np.ndarray] = {}

    def macro_blackout(self, pre_min: int, post_min: int) -> np.ndarray:
        key = (pre_min, post_min)
        if key not in self.macro_flag:
            t = START_MS + (np.arange(N_BARS) + 1) * M15
            flag = np.zeros(N_BARS, dtype=bool)
            for e in self.macro_events:
                flag |= (t >= e - pre_min * 60_000) & (t < e + post_min * 60_000)
            self.macro_flag[key] = flag
        return self.macro_flag[key]


def load_candidates(path: str = "/home/claude/w_W2/candidates.pkl") -> pd.DataFrame:
    d = pickle.load(open(path, "rb"))["rows"]
    d = d[d["final"].notna()].copy()
    d["g"] = ((d["bar_ts"] - START_MS) // M15).astype(int)
    return d


def group_candidates(df: pd.DataFrame) -> Dict[int, List[dict]]:
    """bar index -> ordered candidate list (Tier-1 by RVOL desc, then Tier-2/Q4 not duplicating a Tier-1 (sym,side))."""
    out: Dict[int, List[dict]] = {}
    for g, grp in df.groupby("g"):
        recs = grp.to_dict("records")
        t1 = [r for r in recs if r["tier"] == 1]
        t1.sort(key=lambda r: -float(r["rvol"]))
        pairs = {(r["symbol"], r["final"]) for r in t1}
        t2 = [r for r in recs if r["tier"] == 2 and (r["symbol"], r["final"]) not in pairs]
        t2.sort(key=lambda r: -float(r["rvol"]))
        out[int(g)] = t1 + t2
    return out


@dataclass
class Pos:
    sym: str
    side: str  # LONG | SHORT
    key: str
    tier: int
    entry_g: int
    entry: float
    qty: float
    margin: float
    sl: float
    tp: float
    be_trig: float
    be_lock: float
    in_storm: bool
    best: float
    be_active: bool = False
    trail_active: bool = False
    fees: float = 0.0
    funding: float = 0.0
    leg2_px: float = 0.0
    leg2_margin: float = 0.0
    leg2_pending: bool = False
    leg2_filled: bool = False


def run(mkt: Market, cands: Dict[int, List[dict]], p: Dict[str, Any], g0: int = 0, g1: int = N_BARS, params_note: str = "") -> Dict[str, Any]:
    wallet = float(p["start_balance"])
    lev = p["leverage"]
    taker, maker, slip = p["taker"], p["maker"], p["slip"]
    macro = mkt.macro_blackout(p["macro_pre_min"], p["macro_post_min"]) if p["use_macro"] else np.zeros(N_BARS, bool)
    open_pos: List[Pos] = []
    trades: List[Dict[str, Any]] = []
    eq_curve = np.full(g1 - g0, np.nan)
    wallet_curve = np.full(g1 - g0, np.nan)

    ac_until = {"LONG": 0, "SHORT": 0}
    prob_until: Dict[str, int] = {}
    sl_hist: Dict[str, List[int]] = {}
    coin_cd: Dict[str, int] = {}
    cd_until: Dict[Tuple[str, str], int] = {}
    last_sig_bar: Dict[Tuple[str, str], int] = {}
    day_start_eq: Optional[float] = None
    cur_day = -1
    halted = False
    skip_reasons: Dict[str, int] = {}
    halt_days = set()
    roll_hist: Dict[Tuple[str, str], List[float]] = {}
    roll_until: Dict[Tuple[str, str], int] = {}
    fund_total = 0.0
    fee_total = 0.0

    def bump(r: str):
        skip_reasons[r] = skip_reasons.get(r, 0) + 1

    def close_pos(pos: Pos, g: int, px: float, reason: str, maker_exit: bool):
        nonlocal wallet, fee_total
        gross = (px - pos.entry) * pos.qty if pos.side == "LONG" else (pos.entry - px) * pos.qty
        fee_x = pos.qty * px * (maker if maker_exit else taker)
        pos.fees += fee_x
        fee_total += fee_x
        net = gross - pos.fees + pos.funding
        wallet += gross - fee_x  # entry fee was already deducted when the position was opened; funding paid on the fly
        t_ms = START_MS + (g + 1) * M15
        trades.append(
            dict(sym=pos.sym, side=pos.side, key=pos.key, tier=pos.tier, entry_g=pos.entry_g, exit_g=g, entry=pos.entry, exit=px,
                 margin=pos.margin, qty=pos.qty, gross=gross, fees=pos.fees, funding=pos.funding, net=net, reason=reason,
                 in_storm=pos.in_storm, be=pos.be_active, trail=pos.trail_active, leg2=pos.leg2_filled)
        )
        open_pos.remove(pos)
        rx = p.get("roll_pause")
        if rx and reason != "END_OF_TEST":
            hk = (pos.sym, pos.side); lst_ = roll_hist.setdefault(hk, []); lst_.append(net)
            if len(lst_) >= rx["n"] and sum(lst_[-rx["n"]:]) < 0:
                roll_until[hk] = t_ms + int(rx["days"] * 86_400_000); roll_hist[hk] = []
        hard = reason == "HARD_SL"
        cd_until[(pos.sym, pos.side)] = t_ms + p["cooldown_bars"] * M15
        if hard:
            ac_until[pos.side] = max(ac_until[pos.side], t_ms + p["ac_pause_hours"] * 3_600_000)
            if p["coin_sl_cooldown_hours"] > 0:
                coin_cd[pos.sym] = max(coin_cd.get(pos.sym, 0), t_ms + p["coin_sl_cooldown_hours"] * 3_600_000)
            win = p["prob_window_days"] * 86_400_000
            h = [x for x in sl_hist.get(pos.sym, []) if (t_ms - x) <= win]
            h.append(t_ms)
            if len(h) >= p["prob_count"]:
                prob_until[pos.sym] = max(prob_until.get(pos.sym, 0), t_ms + p["prob_pause_days"] * 86_400_000)
                sl_hist[pos.sym] = []
            else:
                sl_hist[pos.sym] = h

    for g in range(g0, g1):
        t_open = START_MS + g * M15
        t_close = t_open + M15
        # 1) funding settled at the start of this bar (positions entered in earlier bars)
        if p["use_funding"]:
            for pos in open_pos:
                if pos.entry_g < g:
                    r = mkt.fund_at.get(pos.sym, {}).get(g)
                    if r is not None:
                        amt = pos.qty * mkt.op[pos.sym][g] * r
                        amt = -amt if pos.side == "LONG" else amt  # long pays positive funding, short receives
                        pos.funding += amt
                        wallet += amt
                        fund_total += amt
        # 2) intrabar exits (position open at start of bar, or entered at this bar's open)
        for pos in list(open_pos):
            if pos.entry_g > g:
                continue
            o, h, l = mkt.op[pos.sym][g], mkt.hi[pos.sym][g], mkt.lo[pos.sym][g]
            if pos.leg2_pending:
                touched = (l <= pos.leg2_px) if pos.side == "LONG" else (h >= pos.leg2_px)
                if touched:
                    # resting limit (maker) fills at its price; gap through the level fills at the open
                    fpx = min(o, pos.leg2_px) if pos.side == "LONG" else max(o, pos.leg2_px)
                    q2 = pos.leg2_margin * lev / fpx
                    fee2 = q2 * fpx * maker
                    wallet -= fee2
                    fee_total += fee2
                    pos.fees += fee2
                    new_qty = pos.qty + q2
                    pos.entry = (pos.entry * pos.qty + fpx * q2) / new_qty
                    pos.qty = new_qty
                    pos.margin += pos.leg2_margin
                    pos.leg2_pending = False
                    pos.leg2_filled = True
                    if pos.side == "LONG":
                        pos.be_trig, pos.be_lock = pos.entry * (1 + p["be_trigger"]), pos.entry * (1 + p["be_lock"])
                    else:
                        pos.be_trig, pos.be_lock = pos.entry * (1 - p["be_trigger"]), pos.entry * (1 - p["be_lock"])
            if pos.side == "LONG":
                sl_hit, tp_hit = l <= pos.sl, h > pos.tp
            else:
                sl_hit, tp_hit = h >= pos.sl, l < pos.tp
            if sl_hit:  # conservative: if both levels are inside one bar the stop is assumed first
                if pos.side == "LONG":
                    px = o if o <= pos.sl else pos.sl
                    px *= (1 - slip)
                else:
                    px = o if o >= pos.sl else pos.sl
                    px *= (1 + slip)
                if pos.trail_active:
                    reason = "TRAIL"
                elif pos.be_active:
                    reason = "BE"
                else:
                    reason = "HARD_SL"
                # live _exit_reason_for: a profitable stop-out through the lock/trail is TP-like only if closer to TP
                close_pos(pos, g, px, reason, maker_exit=False)
            elif tp_hit:
                close_pos(pos, g, pos.tp, "TP", maker_exit=True)
        # 2b) optional time stop: exit at bar close if BE not reached within N bars
        tsb = p.get("time_stop_bars")
        if tsb:
            for pos in list(open_pos):
                if pos.entry_g <= g and (not pos.be_active) and (g - pos.entry_g) >= int(tsb):
                    cpx = mkt.cl[pos.sym][g] * ((1 - slip) if pos.side == "LONG" else (1 + slip))
                    close_pos(pos, g, cpx, "TIME", maker_exit=False)
        # 2c) optional R3 on open positions: BTC RSI turned against the trade at bar close
        r3x = p.get("r3_exit")
        if r3x:
            rv = float(r3x["rsi"][g])
            for pos in list(open_pos):
                if pos.entry_g > g:
                    continue
                sd = rv if pos.side == "LONG" else 100.0 - rv
                if sd > r3x["thr"]:
                    continue
                c = mkt.cl[pos.sym][g]
                in_loss = (c < pos.entry) if pos.side == "LONG" else (c > pos.entry)
                mode = r3x["mode"]
                if mode == "close" or (mode == "close_loss" and in_loss):
                    cpx = c * ((1 - slip) if pos.side == "LONG" else (1 + slip))
                    close_pos(pos, g, cpx, "R3X", maker_exit=False)
                elif mode == "be" and not in_loss and not pos.be_active:
                    pos.sl = pos.entry
                    pos.be_active = True
        # 3) closed-bar BE / trailing on surviving positions (bar g closed)
        wick_closed = []
        for pos in open_pos:
            c = mkt.cl[pos.sym][g]
            is_l = pos.side == "LONG"
            wk = mkt.hi[pos.sym][g] if is_l else mkt.lo[pos.sym][g]
            if not pos.be_active:
                bpx = wk if p.get("be_mode") == "wick" else c
                hit = (bpx >= pos.be_trig) if is_l else (bpx <= pos.be_trig)
                if hit:
                    pos.be_active = True
                    pos.sl = pos.be_lock
                    pos.leg2_pending = False
            # trailing (also runs on the same bar as BE activation, and updates best price every bar)
            if p["trail_trigger"] > 0 and p["trail_dist"] > 0:
                cur_best = pos.best if pos.best > 0 else pos.entry
                tpx = wk if p.get("trail_mode") == "wick" else c
                new_best = max(cur_best, tpx) if is_l else min(cur_best, tpx)
                fav = (new_best / pos.entry - 1.0) if is_l else (1.0 - new_best / pos.entry)
                if fav >= p["trail_trigger"] and pos.be_active:
                    cand = new_best * (1 - p["trail_dist"]) if is_l else new_best * (1 + p["trail_dist"])
                    if (cand > pos.sl) if is_l else (cand < pos.sl):
                        pos.sl = cand
                        pos.trail_active = True
                pos.best = new_best
            # touch mode: the close comes after the wick, so a close beyond the new stop means it was hit in this bar
            if (p.get("trail_mode") == "wick" or p.get("be_mode") == "wick") and pos.be_active:
                if (c <= pos.sl) if is_l else (c >= pos.sl):
                    wick_closed.append(pos)
        for pos in wick_closed:
            px = pos.sl * ((1 - slip) if pos.side == "LONG" else (1 + slip))
            close_pos(pos, g, px, "TRAIL" if pos.trail_active else "BE", maker_exit=False)
        # 4) equity bookkeeping (mark-to-market at bar close)
        unreal = 0.0
        for pos in open_pos:
            c = mkt.cl[pos.sym][g]
            unreal += (c - pos.entry) * pos.qty if pos.side == "LONG" else (pos.entry - c) * pos.qty
        equity = wallet + unreal
        eq_curve[g - g0] = equity
        wallet_curve[g - g0] = wallet
        day = int(t_open // 86_400_000)
        if p.get("daily_mode") == "closed":
            dl_val = wallet
        elif p.get("daily_mode") == "intrabar":
            uw = 0.0
            for pos in open_pos:
                wpx = mkt.lo[pos.sym][g] if pos.side == "LONG" else mkt.hi[pos.sym][g]
                uw += (wpx - pos.entry) * pos.qty if pos.side == "LONG" else (pos.entry - wpx) * pos.qty
            dl_val = wallet + min(uw, unreal)
        else:
            dl_val = equity
        if day != cur_day:
            cur_day = day
            day_start_eq = dl_val
            halted = False
        if p["daily_loss_limit_pct"] > 0 and (not halted) and day_start_eq and day_start_eq > 0:
            if (dl_val - day_start_eq) / day_start_eq * 100.0 <= -p["daily_loss_limit_pct"]:
                halted = True
                halt_days.add(day)
        # 5) entries decided at this bar's close, filled at next bar's open
        if g + 1 >= g1 or g + 1 >= N_BARS:
            continue
        lst = cands.get(g)
        if not lst:
            continue
        used_bar = {"LONG": 0, "SHORT": 0}
        for r in lst:
            sym, side, key, tier = r["symbol"], r["final"], r["key"], int(r["tier"])
            is_l = side == "LONG"
            if not p.get("ignore_regime"):
                if is_l and not mkt.reg_allow_long[g] and not p.get("ignore_regime_long"):
                    bump("BTC_REGIME"); continue
                if (not is_l) and not mkt.reg_allow_short[g]:
                    bump("BTC_REGIME"); continue
            if macro[g]:
                bump("MACRO"); continue
            if last_sig_bar.get((sym, side), -1) >= g:
                bump("DUP_BAR"); continue
            if halted:
                bump("DAILY_STOP"); continue
            if t_close < ac_until[side]:
                bump("AC_PAUSE"); continue
            if t_close < prob_until.get(sym, 0):
                bump("PROBATION"); continue
            if p["coin_sl_cooldown_hours"] > 0 and t_close < coin_cd.get(sym, 0):
                bump("COIN_SL_CD"); continue
            if t_close < roll_until.get((sym, side), 0):
                bump("ROLL_PAUSE"); continue
            if t_close < cd_until.get((sym, side), 0):
                bump("COOLDOWN"); continue
            if p["max_entries_per_bar"] > 0 and used_bar[side] >= p["max_entries_per_bar"]:
                bump("ANTISALVO"); continue
            if tier >= 2 and len(open_pos) > p["q4_max_open"]:
                bump("Q4_SLOTS"); continue
            if any(x.sym == sym for x in open_pos):
                bump("SYMBOL_ACTIVE"); continue
            if len(open_pos) >= p["max_open"]:
                bump("MAX_SLOTS"); continue
            same_dir = sum(1 for x in open_pos if x.side == side)
            _msd = p["max_same_dir"]
            if p.get("dyn_same_dir") and ((not is_l and not mkt.reg_allow_long[g]) or (is_l and not mkt.reg_allow_short[g])):
                _msd = p["max_open"]
            if same_dir >= _msd:
                bump("MAX_SAME_DIR"); continue
            if sum(1 for x in open_pos if x.side == side and x.key == key) >= p["max_same_key"]:
                bump("MAX_SAME_KEY"); continue
            if wallet < p["min_wallet"] or equity < p["min_wallet"]:
                bump("LOW_BALANCE"); continue
            storm = bool(mkt.reg_storm[g]) if p.get("storm_atr") is None else bool(mkt.reg_atr[g] > p["storm_atr"])
            if storm and p.get("storm_block"):
                bump("STORM_BLOCK"); continue
            s_mult = 1.0 if (not storm or p["storm_slot_100"]) else p["storm_size_mult"]
            b15 = r.get("b15al")
            c_mult = p["b15_contra_mult"] if (p["b15_adaptive"] and b15 is False) else 1.0
            if b15 is False and (p.get("b15_block") or (p.get("b15_block_q4") and key.startswith("Q4"))):
                bump("B15_BLOCK"); continue
            taper = p["taper"][min(same_dir, len(p["taper"]) - 1)]
            cap = (p["storm_max_margin_usd"] if storm else p["max_margin_usd"]) if p["cap_on"] else 1e18
            margin = min(wallet * p["margin_pct"] * s_mult * c_mult * taper * float((p.get("key_mult") or {}).get(key, 1.0)) * float(r.get("size_mult", 1.0) if r.get("size_mult", 1.0) == r.get("size_mult", 1.0) else 1.0), cap)
            if margin < p["min_margin"]:
                bump("MARGIN_LT_10"); continue
            unreal_neg = min(0.0, unreal)
            free_base = max(0.0, wallet + unreal_neg)
            reserved = sum(x.margin + (x.leg2_margin if x.leg2_pending else 0.0) for x in open_pos)
            if (reserved + margin) * p["fee_reserve"] > free_base * p["max_total_margin"]:
                bump("RESERVE_LIMIT"); continue
            # fill at next bar open
            o_next = mkt.op[sym][g + 1]
            entry = o_next * (1 + slip) if is_l else o_next * (1 - slip)
            l2 = p.get("leg2")
            margin_total = margin
            if l2:
                margin = margin_total * float(l2.get("leg1_frac", 0.5))
            notional = margin * lev
            qty = notional / entry
            fee_e = qty * entry * taker
            wallet -= fee_e
            fee_total += fee_e
            sl_pct = p["storm_sl_pct"] if storm else p["sl_pct"]
            tp_pct = p["storm_tp_pct"] if storm else p["tp_pct"]
            _sa = r.get("sl_abs")
            if _sa is not None and _sa == _sa:
                sl_pct = float(_sa); tp_pct = float(r["tp_abs"])
            else:
                sl_pct = sl_pct * float(r.get("sl_mult", 1.0) or 1.0)
            tp_pct = tp_pct * float(r.get("tp_mult", 1.0) or 1.0)
            sl_pct = min(sl_pct, max(0.005, 1.0 / lev - 0.015))
            if is_l:
                sl, tp = entry * (1 - sl_pct), entry * (1 + tp_pct)
                be_t, be_l = entry * (1 + p["be_trigger"]), entry * (1 + p["be_lock"])
            else:
                sl, tp = entry * (1 + sl_pct), entry * (1 - tp_pct)
                be_t, be_l = entry * (1 - p["be_trigger"]), entry * (1 - p["be_lock"])
            if r.get("no_be"):
                be_t = 1e18 if is_l else -1e18
            npos = Pos(sym, side, key, tier, g + 1, entry, qty, margin, sl, tp, be_t, be_l, storm, entry, fees=fee_e)
            if l2:
                npos.leg2_margin = margin_total - margin
                dist = sl_pct * float(l2.get("add_at_frac_of_sl", 0.5))
                npos.leg2_px = entry * (1 - dist) if is_l else entry * (1 + dist)
                npos.leg2_pending = True
            open_pos.append(npos)
            last_sig_bar[(sym, side)] = g
            used_bar[side] += 1
            bump("OPENED")
    # force-close anything still open at the end of the window (mark at last close, taker fee)
    last = g1 - 1
    for pos in list(open_pos):
        c = mkt.cl[pos.sym][last]
        close_pos(pos, last, c, "END_OF_TEST", maker_exit=False)
        # do not let the artificial end-of-test close trigger pauses (harmless: window is over)
    return dict(halt_days=len(halt_days), trades=pd.DataFrame(trades), eq=eq_curve, wallet=wallet_curve, skips=skip_reasons, fund_total=fund_total, fee_total=fee_total, final=wallet, g0=g0, g1=g1)


def metrics(res: Dict[str, Any], p: Dict[str, Any]) -> Dict[str, Any]:
    tr = res["trades"]
    start = p["start_balance"]
    final = res["final"]
    eq = res["eq"]
    eq = eq[~np.isnan(eq)]
    peak = np.maximum.accumulate(np.concatenate([[start], eq]))
    dd_series = (np.concatenate([[start], eq]) - peak) / peak
    max_dd = float(dd_series.min()) * 100.0 if len(dd_series) else 0.0
    n = len(tr)
    if n == 0:
        return dict(trades=0, final=final, ret_pct=(final / start - 1) * 100, max_dd_pct=max_dd)
    wins = tr[tr["net"] > 0]
    losses = tr[tr["net"] <= 0]
    gp, gl = wins["net"].sum(), -losses["net"].sum()
    reasons = tr["reason"].value_counts().to_dict()
    # same-day-close daily stats
    return dict(
        trades=n,
        final=float(final),
        ret_pct=float((final / start - 1) * 100),
        max_dd_pct=max_dd,
        winrate_pct=float(len(wins) / n * 100),
        profit_factor=float(gp / gl) if gl > 0 else float("inf"),
        hard_sl=int(reasons.get("HARD_SL", 0)),
        tp=int(reasons.get("TP", 0)),
        be=int(reasons.get("BE", 0)),
        trail=int(reasons.get("TRAIL", 0)),
        end=int(reasons.get("END_OF_TEST", 0)),
        avg_net=float(tr["net"].mean()),
        avg_win=float(wins["net"].mean()) if len(wins) else 0.0,
        avg_loss=float(losses["net"].mean()) if len(losses) else 0.0,
        fees=float(res["fee_total"]),
        funding=float(res["fund_total"]),
        longs=int((tr["side"] == "LONG").sum()),
        shorts=int((tr["side"] == "SHORT").sum()),
    )


if __name__ == "__main__":
    import time

    t0 = time.time()
    mkt = Market()
    cand = group_candidates(load_candidates())
    print("setup", round(time.time() - t0, 1), "s; bars with candidates:", len(cand), "total cands:", sum(len(v) for v in cand.values()))
    p = base_params()
    t0 = time.time()
    res = run(mkt, cand, p)
    print("run", round(time.time() - t0, 1), "s")
    m = metrics(res, p)
    for k, v in m.items():
        print(f"{k:14s} {v}")
    print(res["skips"])
