"""Signal generation for the live H2.3 bot.

Step 1 (cheap, vectorised): a SUPERSET prefilter that flags 15m bars where a key's raw condition might hold.
Step 2 (authoritative): every flagged bar is passed to the LIVE functions evaluate_coin / evaluate_long_coin with
exactly the live window sizes (15m x600, 1h x240, 4h x600), live filter config and the live BTC regime.
Step 3 (audit): random NON-flagged bars are also sent to the live function to prove the prefilter misses nothing.
"""
from __future__ import annotations
import sys; sys.path.insert(0,"/home/claude/w_W0")

import json
import os
import multiprocessing as mp
import pickle
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from btdata import DAY, H1, H4, M15, REPO, load_15m, load_funding, resample

from ai_trader_v2 import vika_engine as VE  # noqa: E402
from ai_trader_v2_long import long_engine as LE  # noqa: E402

N_BARS_W = 23424
START_MS = 1648771200000  # 2025-12-01 00:00 UTC
CFG = json.load(open(f"{REPO}/ai_trader_v2/config_ai_trader.json"))
FILT = CFG["filters"]
Q4 = CFG["q4_idle_fill"]
LONG_MAP = {c["symbol"]: c["key"] for c in CFG["long_coins"]}
SHORT_MAP = {c["symbol"]: c["key"] for c in CFG["short_coins"]}
FILT = dict(FILT); FILT["disabled_keys"] = []
if os.environ.get("LSZ"): FILT["retail_ls_max_abs_z"] = float(os.environ["LSZ"])
DISABLED = set()
import json as _j
_ov = os.environ.get("OVR")
if _ov:
    _o = _j.loads(_ov)
    for _s, _k in (_o.get("short") or {}).items(): SHORT_MAP[_s] = _k
    for _s, _k in (_o.get("long") or {}).items(): LONG_MAP[_s] = _k


def build_filter_cfgs(filt: Dict[str, Any], q4: Dict[str, Any]):
    long_filters = {
        "btc_4h_up_switch": bool(filt.get("btc_4h_v1_switch", True)),
        "btc_1d_ema20_lock": bool(filt.get("btc_1d_ema20_lock", True)),
        "retail_ls_enabled": bool(os.environ.get("LS")),
        "retail_ls_max_abs_z": float(filt.get("retail_ls_max_abs_z", 1.0)),
        "skip_utc_hours": filt.get("skip_utc_hours_long", [8, 9, 10, 11]),
        "max_coin_dist4h_ema50_pct": float(filt.get("max_coin_dist4h_ema50_pct", 10.0)),
        "min_atr15_pct": float(filt.get("min_atr15_pct_long", 0.10)),
        "max_atr15_pct": float(filt.get("max_atr15_pct_long", 0.85)),
        "min_adx15": float(filt.get("min_adx15", 0.0)),
        "min_rvol_long": float(filt.get("min_rvol_long", 0.0)),
        "n7_enabled_long": bool(filt.get("n7_enabled_long", True)),
        "n7_max_pay_funding_bps": float(filt.get("n7_max_pay_funding_bps", 1.5)),
        "funding_interval_hours_map": filt.get("funding_interval_hours_map"),
        "disabled_keys": list(filt.get("disabled_keys") or []),
        "btc15_aligned_relax": filt.get("btc15_aligned_relax") or {},
        "q4_idle_fill": q4,
    }
    short_filters = dict(filt)
    short_filters["retail_ls_enabled"] = bool(os.environ.get("LS"))
    short_filters["allowed_directions"] = "only_short"
    short_filters["q4_idle_fill"] = q4
    vika_long_filters = dict(filt)
    vika_long_filters["retail_ls_enabled"] = bool(os.environ.get("LS"))
    vika_long_filters["allowed_directions"] = "only_long"
    vika_long_filters["q4_idle_fill"] = q4
    if os.environ.get("NOREG"):
        long_filters["btc_4h_up_switch"] = False
        long_filters["btc_1d_ema20_lock"] = False
    return long_filters, short_filters, vika_long_filters


def S(a: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.full(len(a), np.nan)
    out[k:] = a[:-k]
    return out


def rolling_shift(a: np.ndarray, w: int, fn: str, fill: float) -> np.ndarray:
    s = pd.Series(a).shift(1).rolling(w, min_periods=w)
    r = s.max() if fn == "max" else s.min()
    return r.fillna(fill).to_numpy(float)


class SymData:
    def __init__(self, sym: str, df15: pd.DataFrame):
        self.sym = sym
        self.df15 = df15.reset_index(drop=True)
        self.df1h = resample(df15, H1)
        self.df4h = resample(df15, H4)
        self.ts = self.df15["timestamp"].to_numpy(np.int64)
        self.op = self.df15["open"].to_numpy(float)
        self.hi = self.df15["high"].to_numpy(float)
        self.lo = self.df15["low"].to_numpy(float)
        self.cl = self.df15["close"].to_numpy(float)
        self.vol = self.df15["volume"].to_numpy(float)
        close_ts = self.ts + M15
        self.n1 = np.searchsorted(self.df1h["timestamp"].to_numpy(np.int64) + H1, close_ts, side="right")
        self.n4 = np.searchsorted(self.df4h["timestamp"].to_numpy(np.int64) + H4, close_ts, side="right")

    # ---------- trend flags aligned to 15m bars (causal) ----------
    def trends(self):
        c1 = self.df1h["close"].to_numpy(float)
        e20, e50 = VE.ema_arr(c1, 20), VE.ema_arr(c1, 50)
        up1, dn1 = (c1 > e50) & (e20 > e50), (c1 < e50) & (e20 < e50)
        c4 = self.df4h["close"].to_numpy(float)
        f20, f50 = VE.ema_arr(c4, 20), VE.ema_arr(c4, 50)
        up4, dn4 = (c4 > f50) & (f20 > f50), (c4 < f50) & (f20 < f50)

        def al(flag, n):
            idx = n - 1
            ok = idx >= 50
            return np.where(ok, flag[np.clip(idx, 0, len(flag) - 1)], False)

        return al(up1, self.n1), al(dn1, self.n1), al(up4, self.n4), al(dn4, self.n4)

    def prefilters(self) -> Dict[Tuple[str, str], np.ndarray]:
        """(side, key) -> bool array. Superset of the live raw signal."""
        op, hi, lo, cl, vol, ts = self.op, self.hi, self.lo, self.cl, self.vol, self.ts
        h1_up, h1_dn, h4_up, h4_dn = self.trends()
        n = len(cl)
        green, red = cl > op, cl < op
        span = hi - lo
        safe = np.where(span > 1e-12, span, 1.0)
        u_wick = np.where(span > 1e-12, (hi - np.maximum(op, cl)) / safe, 0.0)
        l_wick = np.where(span > 1e-12, (np.minimum(op, cl) - lo) / safe, 0.0)
        body = (cl - op) / np.maximum(span, 1e-12)
        rvol = (pd.Series(vol) / pd.Series(vol).rolling(20, min_periods=10).mean().replace(0.0, np.nan)).fillna(0.0).to_numpy(float)
        out: Dict[Tuple[str, str], np.ndarray] = {}
        want_s = SHORT_MAP.get(self.sym)
        want_l = LONG_MAP.get(self.sym)

        # ------------------- SHORT engine (vika_engine) -------------------
        need_vika = (want_s is not None) or (want_l is not None and want_l.startswith("K") and want_l.endswith("_L")) or (self.sym in SHORT_MAP) or (self.sym in LONG_MAP)
        if need_vika:
            e9, e20, e21, e50 = (VE.ema_arr(cl, k) for k in (9, 20, 21, 50))
            atr = VE.atr_arr(hi, lo, cl, 14)
            atr_pct = np.where(cl > 0, atr / np.maximum(cl, 1e-12) * 100.0, 99.0)
            rsi, rsi7 = VE.rsi_arr(cl, 14), VE.rsi_arr(cl, 7)
            _, _, mh = VE.macd_arr(cl)
            st_k, st_d = VE.stoch_arr(hi, lo, cl, 14, 3, 3)
            sma20 = pd.Series(cl).rolling(20, min_periods=20).mean().fillna(cl[0]).to_numpy(float)
            sd20 = pd.Series(cl).rolling(20, min_periods=20).std().fillna(0.0).to_numpy(float)
            bbw = 4.0 * sd20 / np.maximum(cl, 1e-12) * 100.0
            bb_hi = sma20 + 2.0 * sd20
            vwap, pdh, pdl, asia_hi, asia_lo = VE.compute_session_levels(ts, hi, lo, cl, vol)
            hi20 = rolling_shift(hi, 20, "max", 0.0)
            lo20 = rolling_shift(lo, 20, "min", 0.0)
            hi16 = rolling_shift(hi, 16, "max", 0.0)
            lo16 = rolling_shift(lo, 16, "min", 0.0)
            ok_vol = (atr_pct > 0.05) & (atr_pct <= 2.2)
            cl_p = S(cl)
            with np.errstate(invalid="ignore"):
                if want_s and want_s not in DISABLED:
                    k = want_s
                    if k == "K1_EMA_TREND_PB":
                        f = h1_dn & h4_dn & ok_vol & ((hi >= e21 * 0.998) | (hi >= e50 * 0.998)) & (cl < e21) & red & (S(rsi) >= 52.0) & (rsi < S(rsi))
                    elif k == "K6_VWAP_RECLAIM":
                        f = h1_dn & ok_vol & ((hi > vwap) | (cl_p > vwap)) & (cl < vwap) & (e9 < e21) & (rvol >= 1.2) & red
                    elif k == "K7_SFP_LIQ_SWEEP":
                        sw = ((hi20 > 0) & (hi > hi20) & (cl < hi20)) | (np.isfinite(pdh) & (hi > pdh) & (cl < pdh)) | (np.isfinite(asia_hi) & (hi > asia_hi) & (cl < asia_hi))
                        f = h4_dn & ok_vol & sw & (u_wick >= 0.30) & (rvol >= 1.25) & red
                    elif k == "K8_SUPERTREND_BO":
                        # supertrend direction is path dependent -> dropped from the prefilter (live function decides)
                        f = h1_dn & h4_dn & ok_vol & (rvol >= 1.25) & red
                    elif k == "N1_EMA20_RECLAIM_S":
                        f = h1_dn & h4_dn & ok_vol & (S(cl) > S(e20)) & (S(cl) < S(e50) * 1.015) & (cl < e20) & (cl < S(lo)) & red & ((-body) >= 0.45) & (rvol >= 1.15) & (rsi > 35.0)
                    elif k == "N2_BB_SQZ_REJECT_S":
                        mid_p1 = 0.5 * (S(op) + S(cl))
                        f = h4_dn & ok_vol & ((S(cl) >= S(bb_hi)) | (S(hi) > S(bb_hi))) & (S(bbw) < 4.5) & (cl < bb_hi) & (cl < mid_p1) & red & ((-body) >= 0.35) & (rvol >= 1.05) & (rsi > 42.0)
                    elif k == "K3_MACD_STOCH":
                        f = h4_dn & ok_vol & (mh < S(mh)) & (S(mh) >= S(mh, 2)) & (st_k < st_d) & (st_k >= 35.0) & (rvol >= 1.0) & red
                    elif k == "S3_RSI7_OVERBOUGHT":
                        f = h1_dn & h4_dn & ok_vol & (S(rsi7) >= 68.0) & red & (cl < cl_p) & (cl < e50 * 1.008)
                    else:
                        raise ValueError(f"unsupported short key {k}")
                    out[("SHORT", k)] = np.nan_to_num(f, nan=False).astype(bool)
                if want_l and want_l.startswith("K") and want_l.endswith("_L") and want_l not in DISABLED:
                    f = h4_up & ok_vol & (mh > S(mh)) & (S(mh) <= S(mh, 2)) & (st_k > st_d) & (st_k <= 65.0) & (rvol >= 1.1) & green
                    out[("LONG", want_l)] = np.nan_to_num(f, nan=False).astype(bool)
                # Q4 short
                if self.sym in SHORT_MAP and Q4.get("enabled") and Q4.get("short_enabled", True):
                    sw_n = max(1, int(Q4.get("swing_bars", 12)))
                    hi_sw = pd.Series(hi).shift(1).rolling(sw_n, min_periods=sw_n).max().fillna(cl[0]).to_numpy(float)
                    f = (np.arange(n) >= sw_n) & h1_dn & h4_dn & (atr_pct >= float(Q4.get("atr_min_short", 0.2))) & (atr_pct <= float(Q4.get("atr_max_short", 0.48))) & (hi > hi_sw) & (cl < hi_sw) & (u_wick >= float(Q4.get("wick_min", 0.35))) & red
                    out[("SHORT", "Q4_QUIET_SWING_TRAP")] = f

        # ------------------- LONG engine (long_engine) -------------------
        if want_l and not (want_l.startswith("K") and want_l.endswith("_L")) and want_l not in DISABLED:
            e10, e20, e50 = (LE.ema_arr(cl, k) for k in (10, 20, 50))
            a14 = LE.atr_arr(hi, lo, cl, 14)
            atr_pct = a14 / np.maximum(cl, 1e-12) * 100.0
            r14, r7 = LE.rsi_arr(cl, 14), LE.rsi_arr(cl, 7)
            st_k, st_d = LE.stoch_arr(hi, lo, cl, 14, 3)
            sma20 = pd.Series(cl).rolling(20, min_periods=20).mean().fillna(cl[0]).to_numpy(float)
            sd20 = pd.Series(cl).rolling(20, min_periods=20).std().fillna(0.0).to_numpy(float)
            bbw = 4.0 * sd20 / np.maximum(cl, 1e-12) * 100.0
            bb_lo = sma20 - 2.0 * sd20
            _ml = LE.ema_arr(cl, 12) - LE.ema_arr(cl, 26)
            mh = _ml - LE.ema_arr(_ml, 9)
            lo12 = rolling_shift(lo, 12, "min", cl[0])
            lo16 = rolling_shift(lo, 16, "min", cl[0])
            hi20 = rolling_shift(hi, 20, "max", cl[0])
            # superset volatility bound (live: 0.10..0.85, relaxed 0.90 when BTC 15m aligned)
            ok_v = (atr_pct >= 0.10) & (atr_pct <= 0.90)
            up_both, up_4h = h1_up & h4_up & ok_v, h4_up & ok_v
            red_p1, red_p2 = S(cl) < S(op), S(cl, 2) < S(op, 2)
            with np.errstate(invalid="ignore"):
                k = want_l
                if k == "T1_BB_BOUNCE":
                    f = up_both & ((lo <= bb_lo) | (S(lo) <= S(bb_lo))) & green & (cl > bb_lo) & (cl > S(cl))
                elif k == "T3_RSI7_OVERSOLD":
                    f = up_both & (S(r7) <= 32.0) & green & (cl > S(cl)) & (cl > e50 * 0.992)
                elif k == "T4_STOCH_CROSS_LOW":
                    f = up_4h & (st_k > st_d) & (S(st_k) <= S(st_d)) & (st_k <= 38.0) & green
                elif k == "T9_LIQ_SWEEP_HAMMER":
                    f = up_4h & (lo < lo16) & (cl > lo16) & (l_wick >= 0.35) & green & (rvol >= 1.1)
                elif k == "T10_2RED_ENGULF":
                    f = up_both & red_p1 & red_p2 & green & (cl > S(op)) & (cl > e20) & (rvol >= 0.9)
                elif k == "T11_HL_PIVOT_BREAK":
                    f = up_both & red_p1 & green & (lo > lo12) & (cl > S(hi)) & (r7 < 62.0) & (rvol >= 1.0)
                elif k == "T13_MACD_HIST_TURN":
                    f = up_4h & (S(mh) < 0.0) & (mh > S(mh)) & (S(mh) <= S(mh, 2)) & (cl > e50) & green & (rvol >= 0.9)
                elif k == "T14_DONCHIAN_BO":
                    f = up_both & (cl > hi20) & (S(cl) <= hi20) & green & (r14 < 70.0) & (rvol >= 1.3)
                elif k == "N2_BB_SQZ_REJECT_L":
                    mid_p1 = 0.5 * (S(op) + S(cl))
                    f = up_4h & ((S(cl) <= S(bb_lo)) | (S(lo) < S(bb_lo))) & (S(bbw) < 4.5) & (cl > bb_lo) & (cl > mid_p1) & green & (body >= 0.35) & (rvol >= 1.05) & (r14 < 58.0)
                else:
                    raise ValueError(f"unsupported long key {k}")
                out[("LONG", k)] = np.nan_to_num(f, nan=False).astype(bool)
            # Q4 long
            if Q4.get("enabled") and Q4.get("long_enabled", True):
                sw_n = max(1, int(Q4.get("swing_bars", 12)))
                lo_sw = pd.Series(lo).shift(1).rolling(sw_n, min_periods=sw_n).min().fillna(cl[0]).to_numpy(float)
                f = (np.arange(n) >= sw_n) & h1_up & h4_up & (atr_pct >= float(Q4.get("atr_min_long", 0.1))) & (atr_pct <= float(Q4.get("atr_max_long", 0.36))) & (lo < lo_sw) & (cl > lo_sw) & (l_wick >= float(Q4.get("wick_min", 0.35))) & green
                out[("LONG", "Q4_QUIET_SWING_TRAP")] = f
        return out


# ---------------------------------------------------------------------------------------------
_G: Dict[str, Any] = {}


def _init_worker():
    _G["data"] = {s: SymData(s, df) for s, df in load_15m().items()}
    _G["fund"] = load_funding()
    _G["reg"] = pickle.load(open("/home/claude/w_W0/btc_regime.pkl", "rb"))
    _G["filters"] = build_filter_cfgs(FILT, Q4)
    _G["ls"] = {}
    if os.environ.get("LS"):
        import glob
        for f in glob.glob("/home/claude/full/ls_history/*.csv", recursive=True):
            d = pd.read_csv(f).drop_duplicates("timestamp_ms").sort_values("timestamp_ms").reset_index(drop=True)
            v = d["buyRatio"].astype(float)
            mu = v.rolling(72, min_periods=24).mean()
            sd_ = v.rolling(72, min_periods=24).std().replace(0.0, np.nan)
            tt = d["timestamp_ms"].to_numpy(np.int64)
            seg = np.concatenate([[0], np.cumsum(np.diff(tt) > 3 * H1)])
            z = np.zeros(len(d)); n_ok = np.zeros(len(d), bool)
            for sg in np.unique(seg):
                m_ = seg == sg
                vv = v[m_].reset_index(drop=True)
                mu_ = vv.rolling(72, min_periods=24).mean(); sd2 = vv.rolling(72, min_periods=24).std().replace(0.0, np.nan)
                z[m_] = ((vv - mu_) / sd2).fillna(0.0).to_numpy()
                n_ok[m_] = np.arange(m_.sum()) >= 23  # live needs >=24 closed points
            _G["ls"][os.path.basename(f)[:-4]] = (d["timestamp_ms"].to_numpy(np.int64) + H1, z, n_ok)


def ls_z_at(sym: str, now_ms: int):
    t = _G.get("ls", {}).get(sym)
    if t is None:
        return None
    ts_end, z, ok = t
    j = int(np.searchsorted(ts_end, now_ms, side="right")) - 1
    if j < 0 or not ok[j] or now_ms - int(ts_end[j]) > 3 * H1:
        return None
    return float(round(z[j], 3))


def eval_live(sd: SymData, side: str, key: str, tier: int, i: int):
    """Call the LIVE evaluation function for symbol/side/key on 15m bar index i."""
    long_filters, short_filters, vika_long_filters = _G["filters"]
    reg = _G["reg"]
    ri = int((sd.ts[i] - START_MS) // M15)
    r = reg.iloc[ri]
    assert int(r["ts"]) == int(sd.ts[i]), "regime/bar misalignment"
    now_ms = int(sd.ts[i]) + M15
    df15 = sd.df15.iloc[max(0, i - 599) : i + 1]
    df1h = sd.df1h.iloc[max(0, sd.n1[i] - 240) : sd.n1[i]]
    df4h = sd.df4h.iloc[max(0, sd.n4[i] - 600) : sd.n4[i]]
    fts, ffr, fgap = _G["fund"].get(sd.sym, (np.array([], dtype=np.int64), np.array([]), 8.0))
    j = int(np.searchsorted(fts, now_ms, side="right")) - 1  # last SETTLED funding rate (causal)
    fr = float(ffr[j]) if j >= 0 else None
    b15 = r["btc_15m_up"]
    b15 = None if (b15 is None or (isinstance(b15, float) and np.isnan(b15))) else bool(b15)
    common = dict(symbol=sd.sym, key=key, df15_raw=df15, df1h_raw=df1h, df4h_raw=df4h, funding_rate=fr, now_ms=now_ms, funding_interval_hours=float(fgap), tier=tier)
    if side == "SHORT":
        return VE.evaluate_coin(**common, filters_cfg=short_filters, retail_ls_z=ls_z_at(sd.sym, now_ms), btc_allow_short=bool(r["allow_short"]), btc_allow_long=False, q4_cfg=(Q4 if key.startswith("Q4") else None), btc_15m_up=b15)
    if key.startswith("K") and key.endswith("_L"):
        return VE.evaluate_coin(**common, filters_cfg=vika_long_filters, retail_ls_z=ls_z_at(sd.sym, now_ms), btc_allow_long=(True if os.environ.get("NOREG") else bool(r["allow_long"])), btc_allow_short=False, btc_15m_up=b15)
    btc_state = LE.BtcRegimeState(bar_ts_4h=0, close_4h=0.0, ema20_4h=0.0, ema50_4h=0.0, is_4h_up=bool(r["v1_long"]), dist_ema50_pct=0.0)
    return LE.evaluate_long_coin(**common, btc_regime=btc_state, filters_cfg=long_filters, retail_ls_z=ls_z_at(sd.sym, now_ms), btc_1d_up=(int(r["d1_dir"]) == 1), btc_1h_up=bool(r["btc_1h_up"]), q4_cfg=(Q4 if key.startswith("Q4") else None), btc_15m_up=b15)


def ev_row(sd: SymData, side: str, key: str, tier: int, i: int, ev) -> Dict[str, Any]:
    d = {
        "i": i,
        "bar_ts": int(sd.ts[i]),
        "symbol": sd.sym,
        "side": side,
        "key": key,
        "tier": tier,
        "raw": ev.raw_signal,
        "final": ev.final_signal,
        "block": ev.block_reason,
        "rvol": float(ev.rvol),
        "adx15": float(ev.adx15),
        "atr15": float(ev.atr15_pct),
        "bbw15": float(ev.bbw15),
        "fund8h": float(ev.funding_bps_8h),
        "b15al": ev.btc_15m_aligned,
        "close": float(ev.close_price),
    }
    for a in ("slope4h_pct", "dist4h_ema50_pct", "div4h_bear_strong", "div4h_bull_strong", "utc_hour"):
        if hasattr(ev, a):
            d[a] = getattr(ev, a)
    return d


def work(args):
    sym, audit_n, seed = args
    sd = _G["data"][sym]
    pf = sd.prefilters()
    rows, audit_miss, audit_n_done, flagged_total = [], [], 0, 0
    rng = random.Random(seed)
    lo_i = int(np.searchsorted(sd.ts, START_MS))
    for (side, key), flag in pf.items():
        if os.environ.get("SIDE") and side != os.environ["SIDE"]:
            continue
        tier = 2 if key.startswith("Q4") else 1
        idx = np.where(flag)[0]
        idx = idx[(idx >= max(lo_i, 700)) & (sd.ts[idx] < START_MS + N_BARS_W * M15)]
        flagged_total += len(idx)
        for i in idx:
            try:
                ev = eval_live(sd, side, key, tier, int(i))
            except ValueError:
                continue
            rows.append(ev_row(sd, side, key, tier, int(i), ev))
        # audit: random non-flagged bars must have raw_signal None
        cand = np.where(~flag)[0]
        cand = cand[cand >= lo_i]
        for i in rng.sample(list(cand), min(audit_n, len(cand))):
            try:
                ev = eval_live(sd, side, key, tier, int(i))
            except ValueError:
                continue
            audit_n_done += 1
            if ev.raw_signal == side:  # opposite-side raw signals are blocked by Direction Mode in live, so they never trade
                audit_miss.append((sym, side, key, int(sd.ts[i])))
    return sym, rows, audit_miss, audit_n_done, flagged_total


if __name__ == "__main__":
    audit_n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    syms = sorted(set(LONG_MAP) | set(SHORT_MAP))
    if only:
        syms = [s for s in syms if s in only]
    t0 = time.time()
    with mp.Pool(2, initializer=_init_worker) as pool:
        res = pool.map(work, [(s, audit_n, 1234 + k) for k, s in enumerate(syms)], chunksize=1)
    rows = [r for _, rr, _, _, _ in res for r in rr]
    miss = [m for _, _, mm, _, _ in res for m in mm]
    n_audit = sum(a for _, _, _, a, _ in res)
    n_flag = sum(f for _, _, _, _, f in res)
    df = pd.DataFrame(rows)
    pickle.dump({"rows": df, "audit_miss": miss, "audit_n": n_audit, "flagged": n_flag}, open(os.environ.get("OUT","/home/claude/w_W0/cand_keys.pkl"), "wb"))
    print(f"done in {time.time()-t0:.0f}s | flagged={n_flag} rows={len(df)} | audit sampled={n_audit} MISSED_by_prefilter={len(miss)}")
    if len(df):
        print("raw confirmed by live:", int(df["raw"].notna().sum()), "| final signals:", int(df["final"].notna().sum()))
    for m in miss[:20]:
        print("MISS", m)
