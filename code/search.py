"""Own rules per coin, from scratch. Pick on 2022-2024, check blind on 2025 and 2026 once.
Account: $500, margin 15%, 10x (notional 1.5 x equity), compounding, one position at a time,
entry at signal-bar close, price 0.05% worse, taker 0.1% (entry/stop/time exits), maker 0.036% (TP)."""
import sys, ctypes, json, time
import numpy as np, pandas as pd

L = ctypes.CDLL("/home/claude/coin_own/ex.so")
D = ctypes.POINTER(ctypes.c_double); I = ctypes.POINTER(ctypes.c_int)
L.exits.argtypes = [ctypes.c_int, D, D, D, D, ctypes.c_int] + [ctypes.c_double] * 6 + [ctypes.c_int] + [ctypes.c_double] * 3 + [D, I, D]
L.run.argtypes = [ctypes.c_int, I, D, I, D, ctypes.c_int, ctypes.c_int, ctypes.c_double, D]
dp = lambda a: a.ctypes.data_as(D); ip = lambda a: a.ctypes.data_as(I)

SLIP, TK, MK, NOT = 0.0005, 0.001, 0.00036, 1.5
M15 = 900_000
YEARS = {2022: "2022-01-01", 2023: "2023-01-01", 2024: "2024-01-01", 2025: "2025-01-01", 2026: "2026-01-01"}
END = "2026-12-01"
TRAIN, BLIND = tuple(int(x) for x in __import__("os").environ.get("TRAIN", "2022,2023,2024").split(",")), (2025, 2026)
C = dict(min_tr=15, wr=0.85, dd=-0.20)


TFK = 1
def load(sym):
    t0, n, out = _load(sym)
    if TFK == 1: return t0, n, out
    k = TFK; m = n // k
    r = {}
    for key, f in (("open", lambda a: a[:, 0]), ("high", lambda a: np.nanmax(a, 1)), ("low", lambda a: np.nanmin(a, 1)),
                   ("close", lambda a: a[:, -1]), ("volume", lambda a: np.nansum(a, 1))):
        r[key] = np.ascontiguousarray(f(out[key][:m * k].reshape(m, k)), dtype=float)
    return t0, m, r


def _load(sym):
    z = np.load(f"{__import__('os').environ.get('DATA', '/home/claude/full')}/c/data_12m/{sym}_15m.npz")
    ts = z["timestamp"].astype("int64")
    t0 = int(pd.Timestamp("2022-01-01", tz="UTC").value // 10**6); t1 = int(pd.Timestamp(END, tz="UTC").value // 10**6)
    n = (t1 - t0) // M15
    out = {k: np.full(n, np.nan) for k in ("open", "high", "low", "close", "volume")}
    m = (ts >= t0) & (ts < t1); gi = ((ts[m] - t0) // M15).astype(int)
    for k in out: out[k][gi] = z[k][m].astype(float)
    return t0, n, out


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


MODE = "single"
EXTRA = __import__("os").environ.get("EXTRA", "") == "1"
NEWONLY = False
NEWKEYS = set()
ALLC = []
COLLECT = False
def get_trig(F, c, o, h, l, side):
    T = triggers(F, c, o, h, l, side)
    if MODE == "single": return T
    ks = list(T); out = {}
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            v = T[ks[i]] & T[ks[j]]
            if v.sum() >= 60: out[ks[i] + "&" + ks[j]] = v
    return out
def get_filt(F, c, side):
    FL = filters(F, c, side)
    if MODE == "single": return FL
    return {k: v for k, v in FL.items() if "+" not in k}

EXITS = []
for sl in (0.02, 0.03, 0.04, 0.05, 0.06):
    for tp in (0.006, 0.008, 0.01, 0.015, 0.02, 0.03, 0.04):
        for be in ((0, 0), (0.006, 0.0015), (0.01, 0.003)):
            if be[0] and be[0] >= tp: continue
            for tr in ((0, 0), (0.02, 0.006)):
                if tr[0] and tr[0] >= tp: continue
                EXITS.append((sl, tp, be[0], be[1], tr[0], tr[1]))
MAXH = 96 * 3


def main(sym):
    t_start = time.time()
    t0, n, B = load(sym)
    _, _, BT = load("BTCUSDT")
    c = B["close"]
    first = np.argmax(~np.isnan(c))
    yb = {y: int((pd.Timestamp(d, tz="UTC").value // 10**6 - t0) // (M15 * TFK)) for y, d in YEARS.items()}
    yb_end = {y: (yb[y + 1] if y + 1 in yb else n) for y in yb}
    if first > yb[TRAIN[0]] + 96 * 60 // TFK:  # need training data from early 2022
        print(json.dumps({"sym": sym, "skip": "no 2022 data"})); return
    F = features(B, BT["close"])
    o, h, l = B["open"], B["high"], B["low"]
    bests = {}
    for side in (-1, 1):
        best = None
        TR = get_trig(F, c, o, h, l, side); FL = get_filt(F, c, side)
        sigs = {}
        for tn, tv in TR.items():
            for fn, fv in FL.items():
                idx = np.nonzero(tv & fv)[0].astype(np.int32)
                if len(idx) >= 60: sigs[(tn, fn)] = idx
        for ex in EXITS:
            ret = np.empty(n); exi = np.empty(n, np.int32); mae = np.empty(n)
            L.exits(n, dp(o), dp(h), dp(l), dp(c), side, *ex, MAXH // TFK, SLIP, TK, MK, dp(ret), ip(exi), dp(mae))
            out = np.zeros(5)
            for key, idx in sigs.items():
                ok = True; rets = []
                for y in TRAIN:
                    L.run(len(idx), ip(idx), dp(ret), ip(exi), dp(mae), yb[y], yb_end[y], NOT, dp(out))
                    nt, nw, ns_, fe, dd = out
                    if nt < C["min_tr"] or nw / nt < C["wr"] or fe <= 500 or dd < C["dd"]: ok = False; break
                    rets.append(fe / 500 - 1)
                if not ok: continue
                score = min(rets)
                if best is None or score > best[0]:
                    best = (score, side, key, ex)
                ALLC.append((score, side, key, ex))
        if best is not None: bests[side] = best
    if not bests:
        print(json.dumps({"sym": sym, "found": False, "sec": round(time.time() - t_start)})); return
    if COLLECT:
        seen = {}; out = []
        for sc, sd, key, ex in sorted(ALLC, key=lambda z: -z[0]):
            kk = (sd, key[0])
            if seen.get(kk, 0) >= 2: continue
            seen[kk] = seen.get(kk, 0) + 1
            out.append(dict(sym=sym, tf=f"{15 * TFK}m", mode=MODE, side="LONG" if sd > 0 else "SHORT", trig=key[0], filt=key[1],
                            sl=ex[0], tp=ex[1], be=[ex[2], ex[3]], trail=[ex[4], ex[5]], score=round(sc, 4)))
            if len(out) >= 25: break
        for o_ in out: print(json.dumps(o_))
        return
    for side, best in bests.items():
        report(sym, best, F, B, n, yb, yb_end, t_start)


def report(sym, best, F, B, n, yb, yb_end, t_start):
    c, o, h, l = B["close"], B["open"], B["high"], B["low"]
    res = {"sym": sym, "tf": f"{15 * TFK}m", "mode": MODE, "sec": round(time.time() - t_start)}
    score, side, key, ex = best
    TR = get_trig(F, c, o, h, l, side); FL = get_filt(F, c, side)
    idx = np.nonzero(TR[key[0]] & FL[key[1]])[0].astype(np.int32)
    ret = np.empty(n); exi = np.empty(n, np.int32); mae = np.empty(n)
    L.exits(n, dp(o), dp(h), dp(l), dp(c), side, *ex, MAXH // TFK, SLIP, TK, MK, dp(ret), ip(exi), dp(mae))
    yrs = {}; passed = True; out = np.zeros(5)
    for y in yb:
        L.run(len(idx), ip(idx), dp(ret), ip(exi), dp(mae), yb[y], yb_end[y], NOT, dp(out))
        nt, nw, ns_, fe, dd = out
        yrs[y] = dict(n=int(nt), wr=round(100 * nw / nt, 1) if nt else 0, stops=int(ns_), usd=round(fe), dd=round(100 * dd, 1))
        if y in BLIND and (nt < C["min_tr"] or (nt and nw / nt < C["wr"]) or fe <= 500 or dd < C["dd"]): passed = False
    res.update(found=True, passed=passed, side="LONG" if side > 0 else "SHORT", trig=key[0], filt=key[1],
               sl=ex[0], tp=ex[1], be=[ex[2], ex[3]], trail=[ex[4], ex[5]], years=yrs)
    print(json.dumps(res))


if __name__ == "__main__":
    if len(sys.argv) > 2: MODE = sys.argv[2]
    if len(sys.argv) > 3: TFK = int(sys.argv[3])
    COLLECT = len(sys.argv) > 4
    main(sys.argv[1])
