"""Own-rules "confluence" strategies (2026-12-18): entry = trigger A fired within the last 3 bars AND trigger B fires now,
plus a filter. Indicator code is copied verbatim from the research (coin_own/search.py + search_tv.py), so live signals
match the backtest; the only change: VWAP/pivot days come from bar timestamps (UTC), not from the array position.
Checked on Bybit 2022-2026 and Binance 2022-2026."""
from __future__ import annotations

import warnings
from typing import Dict, Optional

import numpy as np
import pandas as pd

EXTRA = True
NEWONLY = False
NEWKEYS = set()
TFK = 1
_TS = None
W = 3

def ema(x, n): return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()
def rsi(c, n):
    d = np.diff(c, prepend=c[0]); up = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    dn = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).to_numpy()
def lag(a, k=1): return np.r_[np.full(k, np.nan), a[:-k]]


def features(B, btc_c):
    o, h, l, c, v = (B[k] for k in ("open", "high", "low", "close", "volume"))
    S = pd.Series(c)
    F = {}
    F["rsi7"], F["rsi14"] = rsi(c, 7), rsi(c, 14)
    lo14 = pd.Series(l).rolling(14).min().to_numpy(); hi14 = pd.Series(h).rolling(14).max().to_numpy()
    k = 100 * (c - lo14) / (hi14 - lo14); F["stk"] = pd.Series(k).rolling(3).mean().to_numpy(); F["std"] = pd.Series(F["stk"]).rolling(3).mean().to_numpy()
    m20, s20 = S.rolling(20).mean().to_numpy(), S.rolling(20).std().to_numpy()
    F["bbz"] = (c - m20) / s20
    tr = np.maximum(h - l, np.maximum(abs(h - lag(c)), abs(l - lag(c))))
    F["atr"] = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy(); F["atrp"] = F["atr"] / c
    F["e20"], F["e50"], F["e200"], F["e800"] = ema(c, 20), ema(c, 50), ema(c, 200), ema(c, 800)
    mac = ema(c, 12) - ema(c, 26); F["mh"] = mac - ema(mac, 9)
    rng = (h - l); F["uw"] = np.where(rng > 0, (h - np.maximum(o, c)) / rng, 0); F["lw"] = np.where(rng > 0, (np.minimum(o, c) - l) / rng, 0)
    F["rngA"] = rng / F["atr"]
    F["vz"] = v / pd.Series(v).rolling(96).mean().to_numpy()
    for N in (20, 48, 96):
        F[f"hh{N}"] = lag(pd.Series(h).rolling(N).max().to_numpy()); F[f"ll{N}"] = lag(pd.Series(l).rolling(N).min().to_numpy())
    for k_ in (4, 16, 96): F[f"r{k_}"] = c / lag(c, k_) - 1
    up = (c > o).astype(int); dn = (c < o).astype(int)
    F["gup"] = pd.Series(up).groupby((up == 0).cumsum()).cumsum().to_numpy(); F["gdn"] = pd.Series(dn).groupby((dn == 0).cumsum()).cumsum().to_numpy()
    F["dz50"] = (c - F["e50"]) / F["atr"]
    F["btc_tr"] = np.sign(btc_c - ema(btc_c, 800)); F["btc_r4"] = btc_c / lag(btc_c, 4) - 1
    med = pd.Series(F["atrp"]).rolling(96 * 30, min_periods=96 * 5).median().to_numpy(); F["volreg"] = F["atrp"] > med
    if EXTRA:
        tp_ = (h + l + c) / 3; sma = pd.Series(tp_).rolling(20).mean(); mdv = pd.Series(tp_).rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
        F["cci"] = ((tp_ - sma) / (0.015 * mdv)).to_numpy()
        hh14 = pd.Series(h).rolling(14).max().to_numpy(); ll14 = pd.Series(l).rolling(14).min().to_numpy()
        F["wr"] = -100 * (hh14 - c) / (hh14 - ll14)
        F["kz"] = (c - F["e20"]) / F["atr"]
        up_m = h - lag(h); dn_m = lag(l) - l
        pdm = np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0); ndm = np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0)
        atr_s = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean()
        pdi = 100 * pd.Series(pdm).ewm(alpha=1 / 14, adjust=False).mean() / atr_s; ndi = 100 * pd.Series(ndm).ewm(alpha=1 / 14, adjust=False).mean() / atr_s
        F["pdi"], F["ndi"] = pdi.to_numpy(), ndi.to_numpy()
        F["adx"] = (100 * (pdi - ndi).abs() / (pdi + ndi)).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
        F["kij"] = ((pd.Series(h).rolling(26).max() + pd.Series(l).rolling(26).min()) / 2).to_numpy()
        F["dmid"] = ((pd.Series(h).rolling(48).max() + pd.Series(l).rolling(48).min()) / 2).to_numpy()
        F["hh20c"] = lag(pd.Series(c).rolling(20).max().to_numpy()); F["ll20c"] = lag(pd.Series(c).rolling(20).min().to_numpy())
        F["rsi14_hh"] = lag(pd.Series(F["rsi14"]).rolling(20).max().to_numpy()); F["rsi14_ll"] = lag(pd.Series(F["rsi14"]).rolling(20).min().to_numpy())
    return F


def triggers(F, c, o, h, l, side):
    """signal at closed bar; side +1 long / -1 short. Long rules are mirrors of short rules."""
    T = {}
    s = side
    def X(a, b): return (lag(a) - lag(b) >= 0) & (a - b < 0) if s < 0 else (lag(a) - lag(b) <= 0) & (a - b > 0)
    r7, r14 = F["rsi7"], F["rsi14"]
    for t in (70, 75, 80, 85):
        lv = t if s < 0 else 100 - t
        T[f"rsi7_x{t}"] = (lag(r7) >= lv) & (r7 < lv) if s < 0 else (lag(r7) <= lv) & (r7 > lv)
        T[f"rsi7_ext{t}_c"] = ((r7 >= lv) & (c < o)) if s < 0 else ((r7 <= lv) & (c > o))
    for t in (65, 70, 75):
        lv = t if s < 0 else 100 - t
        T[f"rsi14_x{t}"] = (lag(r14) >= lv) & (r14 < lv) if s < 0 else (lag(r14) <= lv) & (r14 > lv)
    for t in (80, 90):
        lv = t if s < 0 else 100 - t
        ok = (lag(F["stk"]) >= lv) if s < 0 else (lag(F["stk"]) <= lv)
        T[f"stoch_x{t}"] = ok & X(F["stk"], F["std"])
    for z in (2.0, 2.5, 3.0):
        T[f"bb_back{z}"] = ((lag(F["bbz"]) >= z) & (F["bbz"] < z)) if s < 0 else ((lag(F["bbz"]) <= -z) & (F["bbz"] > -z))
        T[f"bb_ext{z}"] = (F["bbz"] >= z) if s < 0 else (F["bbz"] <= -z)
    for w in (0.5, 0.65):
        for ra in (1.0, 1.5):
            T[f"wick{w}_{ra}"] = ((F["uw"] >= w) if s < 0 else (F["lw"] >= w)) & (F["rngA"] >= ra)
    for N in (20, 48, 96):
        T[f"sfp{N}"] = ((h > F[f"hh{N}"]) & (c < F[f"hh{N}"])) if s < 0 else ((l < F[f"ll{N}"]) & (c > F[f"ll{N}"]))
        T[f"bo{N}"] = (c < F[f"ll{N}"]) if s < 0 else (c > F[f"hh{N}"])
    T["ema20_x"] = X(c, F["e20"]); T["ema50_x"] = X(c, F["e50"]); T["e20_50_x"] = X(F["e20"], F["e50"])
    T["macd_turn"] = (lag(F["mh"]) >= 0) & (F["mh"] < 0) if s < 0 else (lag(F["mh"]) <= 0) & (F["mh"] > 0)
    for k_ in (3, 4, 5, 6):
        T[f"run{k_}"] = (F["gup"] >= k_) if s < 0 else (F["gdn"] >= k_)
    for k_, xs in ((4, (0.015, 0.025, 0.04)), (16, (0.03, 0.05, 0.08)), (96, (0.08, 0.12))):
        for x in xs:
            T[f"pump{k_}_{x}"] = (F[f"r{k_}"] >= x) if s < 0 else (F[f"r{k_}"] <= -x)
    for z in (2.0, 3.0, 4.0):
        T[f"dz{z}"] = (F["dz50"] >= z) if s < 0 else (F["dz50"] <= -z)
    for vz in (3.0, 5.0):
        T[f"vspike{vz}"] = (F["vz"] >= vz) & ((c < o) if s < 0 else (c > o))
    if EXTRA:
        for lv in (100, 150, 200):
            T[f"cci_x{lv}"] = ((lag(F["cci"]) >= lv) & (F["cci"] < lv)) if s < 0 else ((lag(F["cci"]) <= -lv) & (F["cci"] > -lv))
        for lv in (10, 20):
            T[f"wr_x{lv}"] = ((lag(F["wr"]) >= -lv) & (F["wr"] < -lv)) if s < 0 else ((lag(F["wr"]) <= -100 + lv) & (F["wr"] > -100 + lv))
        for kk in (2.0, 2.5, 3.0):
            T[f"kelt_back{kk}"] = ((lag(F["kz"]) >= kk) & (F["kz"] < kk)) if s < 0 else ((lag(F["kz"]) <= -kk) & (F["kz"] > -kk))
        pc, po = lag(c), lag(o)
        T["engulf"] = ((pc > po) & (c < o) & (o >= pc) & (c <= po)) if s < 0 else ((pc < po) & (c > o) & (o <= pc) & (c >= po))
        ins = (lag(h) <= lag(h, 2)) & (lag(l) >= lag(l, 2))
        T["inside_bo"] = (ins & (c < lag(l))) if s < 0 else (ins & (c > lag(h)))
        for ad in (20, 30):
            T[f"di_x{ad}"] = (X(F["pdi"] - F["ndi"], np.zeros(len(c))) if s < 0 else X(F["pdi"] - F["ndi"], np.zeros(len(c)))) & (F["adx"] >= ad)
        T["kijun_x"] = X(c, F["kij"]); T["donmid_x"] = X(c, F["dmid"])
        T["rsi_div"] = ((c > F["hh20c"]) & (F["rsi14"] < F["rsi14_hh"] - 5)) if s < 0 else ((c < F["ll20c"]) & (F["rsi14"] > F["rsi14_ll"] + 5))
        T["pin"] = ((F["uw"] >= 0.6) & (F["rngA"] >= 1.2) & (c < o)) if s < 0 else ((F["lw"] >= 0.6) & (F["rngA"] >= 1.2) & (c > o))
        if NEWONLY:
            T = {k: v for k, v in T.items() if k in NEWKEYS or True}
    return {k: np.nan_to_num(v.astype(float)) > 0 for k, v in T.items()}


def filters(F, c, side):
    base = _filters(F, c, side)
    out = dict(base); ks = [k for k in base if k != "none"]
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            out[ks[i] + "+" + ks[j]] = base[ks[i]] & base[ks[j]]
    return out


def _filters(F, c, side):
    s = side
    return {
        "none": np.ones(len(c), bool),
        "trend_with": (F["e200"] < F["e800"]) if s < 0 else (F["e200"] > F["e800"]),
        "trend_against": (F["e200"] > F["e800"]) if s < 0 else (F["e200"] < F["e800"]),
        "below800": (c < F["e800"]) if s < 0 else (c > F["e800"]),
        "btc_with": (F["btc_tr"] < 0) if s < 0 else (F["btc_tr"] > 0),
        "btc_calm": np.abs(np.nan_to_num(F["btc_r4"])) < 0.007,
        "vol_hi": F["volreg"].astype(bool),
        "vol_lo": ~F["volreg"].astype(bool),
    }



def tv_features(F, B):
    o, h, l, c, v = (B[k] for k in ("open", "high", "low", "close", "volume"))
    S = pd.Series(c)
    # StochRSI
    r = pd.Series(F["rsi14"]); rk = 100 * (r - r.rolling(14).min()) / (r.rolling(14).max() - r.rolling(14).min())
    F["srk"] = rk.rolling(3).mean().to_numpy(); F["srd"] = pd.Series(F["srk"]).rolling(3).mean().to_numpy()
    # MFI
    tp_ = (h + l + c) / 3; mf = tp_ * v; pos = np.where(tp_ > lag(tp_), mf, 0.0); neg = np.where(tp_ < lag(tp_), mf, 0.0)
    F["mfi"] = (100 - 100 / (1 + pd.Series(pos).rolling(14).sum() / pd.Series(neg).rolling(14).sum().replace(0, np.nan))).to_numpy()
    # Ultimate oscillator
    bp = c - np.minimum(l, lag(c)); trr = np.maximum(h, lag(c)) - np.minimum(l, lag(c))
    a7 = pd.Series(bp).rolling(7).sum() / pd.Series(trr).rolling(7).sum(); a14 = pd.Series(bp).rolling(14).sum() / pd.Series(trr).rolling(14).sum()
    a28 = pd.Series(bp).rolling(28).sum() / pd.Series(trr).rolling(28).sum()
    F["uo"] = (100 * (4 * a7 + 2 * a14 + a28) / 7).to_numpy()
    # TSI
    m = np.diff(c, prepend=c[0]); ds = ema(ema(m, 25), 13); da = ema(ema(np.abs(m), 25), 13)
    F["tsi"] = 100 * ds / np.where(da == 0, np.nan, da); F["tsis"] = ema(np.nan_to_num(F["tsi"]), 7)
    # Aroon 25
    F["aru"] = pd.Series(h).rolling(26).apply(lambda x: 100 * (np.argmax(x)) / 25, raw=True).to_numpy()
    F["ard"] = pd.Series(l).rolling(26).apply(lambda x: 100 * (np.argmin(x)) / 25, raw=True).to_numpy()
    # Vortex 14
    vmp = pd.Series(np.abs(h - lag(l))).rolling(14).sum(); vmm = pd.Series(np.abs(l - lag(h))).rolling(14).sum()
    trs = pd.Series(np.maximum(h - l, np.maximum(abs(h - lag(c)), abs(l - lag(c))))).rolling(14).sum()
    F["vip"], F["vim"] = (vmp / trs).to_numpy(), (vmm / trs).to_numpy()
    # Supertrend 10,3
    atr10 = pd.Series(np.maximum(h - l, np.maximum(abs(h - lag(c)), abs(l - lag(c))))).ewm(alpha=1 / 10, adjust=False).mean().to_numpy()
    hl2 = (h + l) / 2; ub = hl2 + 3 * atr10; lb = hl2 - 3 * atr10
    n = len(c); fu = np.full(n, np.nan); fl = np.full(n, np.nan); d = np.ones(n)
    for i in range(1, n):
        if np.isnan(ub[i]) or np.isnan(c[i]): fu[i] = fu[i - 1]; fl[i] = fl[i - 1]; d[i] = d[i - 1]; continue
        fu[i] = ub[i] if (np.isnan(fu[i - 1]) or ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (np.isnan(fl[i - 1]) or lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        d[i] = 1 if c[i] > (fu[i - 1] if not np.isnan(fu[i - 1]) else c[i]) else (-1 if c[i] < (fl[i - 1] if not np.isnan(fl[i - 1]) else c[i]) else d[i - 1])
    F["st"] = d
    # Parabolic SAR (0.02, 0.2)
    ps = np.full(n, np.nan); up = True; af = 0.02; ep = h[0] if not np.isnan(h[0]) else 0; sar = l[0] if not np.isnan(l[0]) else 0
    for i in range(1, n):
        if np.isnan(h[i]): ps[i] = ps[i - 1]; continue
        sar = sar + af * (ep - sar)
        if up:
            if l[i] < sar: up = False; sar = ep; ep = l[i]; af = 0.02
            elif h[i] > ep: ep = h[i]; af = min(af + 0.02, 0.2)
        else:
            if h[i] > sar: up = True; sar = ep; ep = h[i]; af = 0.02
            elif l[i] < ep: ep = l[i]; af = min(af + 0.02, 0.2)
        ps[i] = 1 if up else -1
    F["psar"] = ps
    # Ichimoku
    ten = ((pd.Series(h).rolling(9).max() + pd.Series(l).rolling(9).min()) / 2).to_numpy()
    F["ten"] = ten
    spa = lag((ten + F["kij"]) / 2, 26); spb = lag(((pd.Series(h).rolling(52).max() + pd.Series(l).rolling(52).min()) / 2).to_numpy(), 26)
    F["ctop"], F["cbot"] = np.fmax(spa, spb), np.fmin(spa, spb)
    # Heikin Ashi
    hac = (o + h + l + c) / 4; hao = np.empty(n); hao[0] = o[0]
    for i in range(1, n): hao[i] = (hao[i - 1] + hac[i - 1]) / 2 if not np.isnan(hac[i - 1]) else o[i]
    F["ha"] = np.sign(hac - hao)
    # OBV / CMF / AO / ROC / CMO
    obv = np.cumsum(np.nan_to_num(np.sign(np.diff(c, prepend=c[0])) * v)); F["obv"], F["obve"] = obv, ema(obv, 20)
    mfm = np.where(h > l, ((c - l) - (h - c)) / (h - l), 0) * v
    F["cmf"] = (pd.Series(mfm).rolling(20).sum() / pd.Series(v).rolling(20).sum()).to_numpy()
    F["ao"] = (pd.Series(hl2).rolling(5).mean() - pd.Series(hl2).rolling(34).mean()).to_numpy()
    F["roc"] = 100 * (c / lag(c, 9) - 1)
    su = pd.Series(np.clip(m, 0, None)).rolling(14).sum(); sd = pd.Series(np.clip(-m, 0, None)).rolling(14).sum()
    F["cmo"] = (100 * (su - sd) / (su + sd)).to_numpy()
    mac = ema(c, 12) - ema(c, 26); F["macd"], F["macds"] = mac, ema(mac, 9)
    # daily VWAP (anchored at 00:00 UTC) and daily pivots (previous day H/L/C)
    day = (np.asarray(_TS, dtype="int64") // 86_400_000) if _TS is not None else (np.arange(n) // int(96 / TFK))
    pv = pd.Series(np.nan_to_num(tp_ * v)).groupby(day).cumsum().to_numpy(); vv = pd.Series(np.nan_to_num(v)).groupby(day).cumsum().to_numpy()
    F["vwap"] = pv / np.where(vv == 0, np.nan, vv)
    dfd = pd.DataFrame({"h": h, "l": l, "c": c, "d": day}).groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
    P = (dfd.h + dfd.l + dfd.c) / 3; R1 = 2 * P - dfd.l; S1 = 2 * P - dfd.h
    F["pp"] = P.shift(1).reindex(day).to_numpy(); F["r1"] = R1.shift(1).reindex(day).to_numpy(); F["s1"] = S1.shift(1).reindex(day).to_numpy()
    return F


def tv_triggers(F, c, o, h, l, s):
    T = {}
    z = np.zeros(len(c))
    def X(a, b): return (lag(a) - lag(b) >= 0) & (a - b < 0) if s < 0 else (lag(a) - lag(b) <= 0) & (a - b > 0)
    def lvl(a, t): return ((lag(a) >= t) & (a < t)) if s < 0 else ((lag(a) <= 100 - t) & (a > 100 - t))
    T["srsi_x80"] = lvl(F["srk"], 80) ; T["srsi_kd80"] = X(F["srk"], F["srd"]) & ((F["srk"] > 80) if s < 0 else (F["srk"] < 20))
    T["mfi_x80"] = lvl(F["mfi"], 80); T["mfi_x70"] = lvl(F["mfi"], 70)
    T["uo_x70"] = lvl(F["uo"], 70); T["uo_x65"] = lvl(F["uo"], 65)
    T["tsi_x"] = X(np.nan_to_num(F["tsi"]), F["tsis"]) & ((F["tsi"] > 10) if s < 0 else (F["tsi"] < -10))
    T["aroon_x"] = X(F["aru"], F["ard"])
    T["vortex_x"] = X(F["vip"], F["vim"])
    T["st_flip"] = (lag(F["st"]) > 0) & (F["st"] < 0) if s < 0 else (lag(F["st"]) < 0) & (F["st"] > 0)
    T["psar_flip"] = (lag(F["psar"]) > 0) & (F["psar"] < 0) if s < 0 else (lag(F["psar"]) < 0) & (F["psar"] > 0)
    T["tk_x"] = X(F["ten"], F["kij"])
    T["cloud_rej"] = ((h >= F["cbot"]) & (c < F["cbot"]) & (c < o)) if s < 0 else ((l <= F["ctop"]) & (c > F["ctop"]) & (c > o))
    T["ha_flip"] = (lag(F["ha"]) > 0) & (F["ha"] < 0) if s < 0 else (lag(F["ha"]) < 0) & (F["ha"] > 0)
    T["obv_x"] = X(F["obv"], F["obve"])
    T["cmf_x"] = X(np.nan_to_num(F["cmf"]), z)
    T["ao_x"] = X(np.nan_to_num(F["ao"]), z)
    T["ao_saucer"] = ((F["ao"] > 0) & (lag(F["ao"]) > lag(F["ao"], 2)) & (F["ao"] < lag(F["ao"]))) if s < 0 else ((F["ao"] < 0) & (lag(F["ao"]) < lag(F["ao"], 2)) & (F["ao"] > lag(F["ao"])))
    T["roc_x"] = X(np.nan_to_num(F["roc"]), z)
    T["cmo_x50"] = ((lag(F["cmo"]) >= 50) & (F["cmo"] < 50)) if s < 0 else ((lag(F["cmo"]) <= -50) & (F["cmo"] > -50))
    T["macd_sig_x"] = X(F["macd"], F["macds"]) & ((F["macd"] > 0) if s < 0 else (F["macd"] < 0))
    T["vwap_x"] = X(c, F["vwap"])
    T["vwap_rej"] = ((h >= F["vwap"]) & (c < F["vwap"]) & (c < o)) if s < 0 else ((l <= F["vwap"]) & (c > F["vwap"]) & (c > o))
    T["pivot_rej"] = ((h >= F["r1"]) & (c < F["r1"])) if s < 0 else ((l <= F["s1"]) & (c > F["s1"]))
    T["pp_rej"] = ((h >= F["pp"]) & (c < F["pp"]) & (c < o)) if s < 0 else ((l <= F["pp"]) & (c > F["pp"]) & (c > o))
    pc, po = lag(c), lag(o)
    T["3crows"] = ((c < o) & (pc < po) & (lag(c, 2) < lag(o, 2)) & (c < pc) & (pc < lag(c, 2))) if s < 0 else ((c > o) & (pc > po) & (lag(c, 2) > lag(o, 2)) & (c > pc) & (pc > lag(c, 2)))
    T["star"] = ((lag(c, 2) > lag(o, 2)) & (np.abs(pc - po) < 0.3 * np.abs(lag(c, 2) - lag(o, 2))) & (c < o) & (c < (lag(c, 2) + lag(o, 2)) / 2)) if s < 0 else \
                ((lag(c, 2) < lag(o, 2)) & (np.abs(pc - po) < 0.3 * np.abs(lag(c, 2) - lag(o, 2))) & (c > o) & (c > (lag(c, 2) + lag(o, 2)) / 2))
    return T


_base_features = features
def features(B, btc_c):
    F = _base_features(B, btc_c)
    return tv_features(F, B)

_base_triggers = triggers
def triggers(F, c, o, h, l, side):
    T = _base_triggers(F, c, o, h, l, side)
    T.update({k: np.nan_to_num(v.astype(float)) > 0 for k, v in tv_triggers(F, c, o, h, l, side).items()})
    return T

_base_filters = _filters
def filters(F, c, side):
    s = side
    b = _base_filters(F, c, side)
    b["st_with"] = (F["st"] < 0) if s < 0 else (F["st"] > 0)
    b["cloud_with"] = (c < F["cbot"]) if s < 0 else (c > F["ctop"])
    b["adx_lo"] = np.nan_to_num(F["adx"]) < 25
    b["adx_hi"] = np.nan_to_num(F["adx"]) >= 25
    b["rsi_side"] = (F["rsi14"] < 50) if s < 0 else (F["rsi14"] > 50)
    out = dict(b)
    for a_, b_ in (("trend_with", "btc_with"), ("trend_with", "btc_calm"), ("below800", "btc_with"), ("st_with", "btc_with"),
                   ("cloud_with", "btc_with"), ("trend_with", "adx_lo"), ("btc_with", "vol_hi"), ("btc_with", "vol_lo"), ("trend_against", "btc_calm")):
        out[a_ + "+" + b_] = b[a_] & b[b_]
    return out
def get_filt(F, c, side): return filters(F, c, side)


def signal(trig: str, filt: str, side: str, B: Dict[str, np.ndarray], btc_c: np.ndarray, ts: np.ndarray, tf_min: int) -> np.ndarray:
    """trig = "A~B": A within the last W bars and B now; filt = a name from filters()."""
    global TFK, _TS
    TFK = max(1, int(tf_min) // 15)
    _TS = np.asarray(ts, dtype="int64")
    s = 1 if side == "LONG" else -1
    a, b = trig.split("~")
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        B = {k: np.asarray(B[k], dtype=float) for k in ("open", "high", "low", "close", "volume")}
        F = features(B, np.asarray(btc_c, dtype=float))
        c, o, h, l = B["close"], B["open"], B["high"], B["low"]
        T = triggers(F, c, o, h, l, s)
        ta = pd.Series(T[a].astype(float)).rolling(W, min_periods=1).max().to_numpy() > 0
        return ta & T[b] & get_filt(F, c, s)[filt]
