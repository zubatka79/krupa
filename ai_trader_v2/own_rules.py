"""
"Own-rules" coins: each strategy has its own entry, take profit, stop, optional break-even and a 72h time exit.
None of the bot's filters (BTC regime, R3, chase, storm, AC pauses, variant 7) apply to them.

Rules were found per coin from scratch: chosen on 2022-2024, checked blind on 2025 and 2026 (Bybit 15m data).
Features below are a 1:1 copy of the research code; signals are evaluated on the LAST CLOSED bar of the
strategy timeframe (15m or 1h). Needs ~4000 bars of history so the slow EMA800 / 30-day median are settled.

Bybit set (2026-12-18, "Замена + FIL"): 9 strategies - XLM L 15m, XLM S 1h, AAVE L 1h, AVAX S 1h, ETC S 1h, LTC S 15m
+ Antigravity rules (own_ag.py): XMR L 15m MACD divergence, XLM S 4h SSL channel, FIL S 1h BB+StochRSI. SHIB S 15m and GALA S out.
Backtest 2026 bot + own at 15%: 7m $63,449 / 32 stops / DD -18.1% | blind 5m $22,415 / 25 stops | year $224,705 / 57 stops.
Previous 8-set:
Backtest 2026, bot + own at 15% (price 0.05% worse, Bybit fees): 7m $62,345 / 32 stops / DD -17.2% | blind 5m $18,094 / 27 stops |
year $216,701 / 59 stops / DD -17.2% (with GALA set: $65,791 / $16,573 / $217,688, DD -19.7%).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HIST_BARS = 4000


@dataclass(frozen=True)
class OwnStrategy:
    name: str
    symbol: str
    side: str           # LONG / SHORT
    tf_min: int         # 15 or 60
    trig: str
    filt: str
    sl: float           # fractions
    tp: float
    be_trig: float
    be_lock: float
    trail_trig: float = 0.0  # after the best close is this far in profit, the stop follows best close at trail_dist
    trail_dist: float = 0.0
    tag: str = ""            # tells apart two strategies on the same coin and side (e.g. "15" for the 15m one)
    cool_h: float = 0.0      # no new entry for this many hours after this strategy's stop
    max_hold_h: float = 0.0  # own time exit (0 = the common max_hold_hours)
    max_atr_pct: float = 0.0  # skip when ATR14 of the signal bar is above this % of price (0 = off)
    off: bool = False        # no new entries (an already open position is still managed by these rules)
    show_tf: int = 0         # timeframe shown in Telegram when the rule builds 1h/4h bars from 15m (trig "ag:...")

    @property
    def key(self) -> str:
        return f"OWN_{self.symbol.replace('USDT', '')}_{'L' if self.side == 'LONG' else 'S'}{self.tag}"


@dataclass(frozen=True)
class OwnConfig:
    enabled: bool
    margin_pct: float
    max_hold_hours: float
    strategies: Tuple[OwnStrategy, ...]

    @staticmethod
    def from_cfg(cfg: Optional[Dict[str, Any]]) -> "OwnConfig":
        cfg = cfg or {}
        st = []
        for s in cfg.get("strategies") or []:
            be = s.get("be_pct") or [0, 0]
            tr = s.get("trail_pct") or [0, 0]
            st.append(OwnStrategy(
                name=str(s.get("name") or f"{s['symbol']} {s['side']}"), symbol=str(s["symbol"]), side=str(s["side"]).upper(),
                tf_min=int(s.get("tf_min", 60)), trig=str(s["trig"]), filt=str(s["filt"]),
                sl=float(s["sl_pct"]) / 100.0, tp=float(s["tp_pct"]) / 100.0,
                be_trig=float(be[0]) / 100.0, be_lock=float(be[1]) / 100.0,
                trail_trig=float(tr[0]) / 100.0, trail_dist=float(tr[1]) / 100.0, tag=str(s.get("tag") or ""),
                cool_h=float(s.get("cool_h", 0) or 0), max_hold_h=float(s.get("max_hold_h", 0) or 0), show_tf=int(s.get("show_tf", 0) or 0),
                max_atr_pct=float(s.get("max_atr_pct", 0) or 0), off=bool(s.get("off", False)),
            ))
        return OwnConfig(bool(cfg.get("enabled", False)), float(cfg.get("margin_pct", 10.0)) / 100.0,
                         float(cfg.get("max_hold_hours", 72.0)), tuple(st))

    def by_key(self, key: str) -> Optional[OwnStrategy]:
        for s in self.strategies:
            if s.key == key:
                return s
        return None


def is_own_key(key: Any) -> bool:
    return str(key or "").startswith("OWN_")


# ---------------------------------------------------------------- switches (Telegram)
def enabled(cfg: OwnConfig, journal: Any, strat: Optional[OwnStrategy] = None) -> bool:
    if not cfg.enabled or (strat is not None and strat.off):
        return False
    try:
        if str(journal.get_kv("own_all", "1") or "1") != "1":
            return False
        if strat is not None and str(journal.get_kv(f"own_{strat.key}", "1") or "1") != "1":
            return False
    except Exception:
        pass
    return True


# ---------------------------------------------------------------- features (copy of research code)
def _ema(x, n): return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def _rsi(c, n):
    d = np.diff(c, prepend=c[0]); up = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    dn = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).to_numpy()


def _lag(a, k=1): return np.r_[np.full(k, np.nan), a[:-k]]


def features(B: Dict[str, np.ndarray], btc_c: np.ndarray) -> Dict[str, np.ndarray]:
    o, h, l, c, v = (B[k] for k in ("open", "high", "low", "close", "volume"))
    S = pd.Series(c)
    F: Dict[str, Any] = {}
    F["rsi7"], F["rsi14"] = _rsi(c, 7), _rsi(c, 14)
    lo14 = pd.Series(l).rolling(14).min().to_numpy(); hi14 = pd.Series(h).rolling(14).max().to_numpy()
    k = 100 * (c - lo14) / (hi14 - lo14); F["stk"] = pd.Series(k).rolling(3).mean().to_numpy(); F["std"] = pd.Series(F["stk"]).rolling(3).mean().to_numpy()
    m20, s20 = S.rolling(20).mean().to_numpy(), S.rolling(20).std().to_numpy()
    F["bbz"] = (c - m20) / s20
    tr = np.maximum(h - l, np.maximum(abs(h - _lag(c)), abs(l - _lag(c))))
    F["atr"] = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy(); F["atrp"] = F["atr"] / c
    F["e20"], F["e50"], F["e200"], F["e800"] = _ema(c, 20), _ema(c, 50), _ema(c, 200), _ema(c, 800)
    mac = _ema(c, 12) - _ema(c, 26); F["mh"] = mac - _ema(mac, 9)
    rng = (h - l); F["uw"] = np.where(rng > 0, (h - np.maximum(o, c)) / rng, 0); F["lw"] = np.where(rng > 0, (np.minimum(o, c) - l) / rng, 0)
    F["rngA"] = rng / F["atr"]
    F["vz"] = v / pd.Series(v).rolling(96).mean().to_numpy()
    for N in (20, 48, 96):
        F[f"hh{N}"] = _lag(pd.Series(h).rolling(N).max().to_numpy()); F[f"ll{N}"] = _lag(pd.Series(l).rolling(N).min().to_numpy())
    for k_ in (4, 16, 96): F[f"r{k_}"] = c / _lag(c, k_) - 1
    up = (c > o).astype(int); dn = (c < o).astype(int)
    F["gup"] = pd.Series(up).groupby((up == 0).cumsum()).cumsum().to_numpy(); F["gdn"] = pd.Series(dn).groupby((dn == 0).cumsum()).cumsum().to_numpy()
    F["dz50"] = (c - F["e50"]) / F["atr"]
    F["btc_tr"] = np.sign(btc_c - _ema(btc_c, 800)); F["btc_r4"] = btc_c / _lag(btc_c, 4) - 1
    med = pd.Series(F["atrp"]).rolling(96 * 30, min_periods=96 * 5).median().to_numpy(); F["volreg"] = F["atrp"] > med
    # extra families (research EXTRA=1)
    tp_ = (h + l + c) / 3; sma = pd.Series(tp_).rolling(20).mean()
    mdv = pd.Series(tp_).rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    F["cci"] = ((tp_ - sma) / (0.015 * mdv)).to_numpy()
    hh14 = pd.Series(h).rolling(14).max().to_numpy(); ll14 = pd.Series(l).rolling(14).min().to_numpy()
    F["wr"] = -100 * (hh14 - c) / (hh14 - ll14)
    F["kz"] = (c - F["e20"]) / F["atr"]
    # calm/storm gauge for filters: simple ATR14 vs its 96-bar median
    atr_s = pd.Series(np.where(np.isfinite(tr), tr, h - l)).rolling(14).mean()
    F["atrm"] = (atr_s / atr_s.rolling(96).median()).to_numpy()
    return F


def _one_trigger(name: str, F, c, o, h, l, s: int) -> np.ndarray:
    def X(a, b): return (_lag(a) - _lag(b) >= 0) & (a - b < 0) if s < 0 else (_lag(a) - _lag(b) <= 0) & (a - b > 0)
    r7, r14 = F["rsi7"], F["rsi14"]
    p = name.split("_")
    if name.startswith("rsi7_x"):
        t = float(name[6:]); lv = t if s < 0 else 100 - t
        return (_lag(r7) >= lv) & (r7 < lv) if s < 0 else (_lag(r7) <= lv) & (r7 > lv)
    if name.startswith("rsi7_ext"):
        t = float(name[8:].split("_")[0]); lv = t if s < 0 else 100 - t
        return ((r7 >= lv) & (c < o)) if s < 0 else ((r7 <= lv) & (c > o))
    if name.startswith("rsi14_x"):
        t = float(name[7:]); lv = t if s < 0 else 100 - t
        return (_lag(r14) >= lv) & (r14 < lv) if s < 0 else (_lag(r14) <= lv) & (r14 > lv)
    if name.startswith("stoch_x"):
        t = float(name[7:]); lv = t if s < 0 else 100 - t
        ok = (_lag(F["stk"]) >= lv) if s < 0 else (_lag(F["stk"]) <= lv)
        return ok & X(F["stk"], F["std"])
    if name.startswith("bb_back"):
        z = float(name[7:])
        return ((_lag(F["bbz"]) >= z) & (F["bbz"] < z)) if s < 0 else ((_lag(F["bbz"]) <= -z) & (F["bbz"] > -z))
    if name.startswith("bb_ext"):
        z = float(name[6:]); return (F["bbz"] >= z) if s < 0 else (F["bbz"] <= -z)
    if name.startswith("wick"):
        w, ra = float(p[0][4:]), float(p[1])
        return ((F["uw"] >= w) if s < 0 else (F["lw"] >= w)) & (F["rngA"] >= ra)
    if name.startswith("sfp"):
        N = int(name[3:]); return ((h > F[f"hh{N}"]) & (c < F[f"hh{N}"])) if s < 0 else ((l < F[f"ll{N}"]) & (c > F[f"ll{N}"]))
    if name.startswith("bo"):
        N = int(name[2:]); return (c < F[f"ll{N}"]) if s < 0 else (c > F[f"hh{N}"])
    if name == "ema20_x": return X(c, F["e20"])
    if name == "ema50_x": return X(c, F["e50"])
    if name == "e20_50_x": return X(F["e20"], F["e50"])
    if name == "macd_turn": return (_lag(F["mh"]) >= 0) & (F["mh"] < 0) if s < 0 else (_lag(F["mh"]) <= 0) & (F["mh"] > 0)
    if name.startswith("run"):
        k_ = int(name[3:]); return (F["gup"] >= k_) if s < 0 else (F["gdn"] >= k_)
    if name.startswith("pump"):
        k_, x = int(p[0][4:]), float(p[1]); return (F[f"r{k_}"] >= x) if s < 0 else (F[f"r{k_}"] <= -x)
    if name.startswith("dz"):
        z = float(name[2:]); return (F["dz50"] >= z) if s < 0 else (F["dz50"] <= -z)
    if name.startswith("vspike"):
        vz = float(name[6:]); return (F["vz"] >= vz) & ((c < o) if s < 0 else (c > o))
    if name.startswith("cci_x"):
        lv = float(name[5:]); cc = F["cci"]
        return ((_lag(cc) >= lv) & (cc < lv)) if s < 0 else ((_lag(cc) <= -lv) & (cc > -lv))
    if name.startswith("wr_x"):
        lv = float(name[4:]); w = F["wr"]
        return ((_lag(w) >= -lv) & (w < -lv)) if s < 0 else ((_lag(w) <= -100 + lv) & (w > -100 + lv))
    if name.startswith("kelt_back"):
        kk = float(name[9:]); kz = F["kz"]
        return ((_lag(kz) >= kk) & (kz < kk)) if s < 0 else ((_lag(kz) <= -kk) & (kz > -kk))
    if name == "engulf":
        pc, po = _lag(c), _lag(o)
        return ((pc > po) & (c < o) & (o >= pc) & (c <= po)) if s < 0 else ((pc < po) & (c > o) & (o <= pc) & (c >= po))
    raise ValueError(f"unknown trigger {name}")


def _one_filter(name: str, F, c, s: int) -> np.ndarray:
    if name == "none": return np.ones(len(c), bool)
    if name == "trend_with": return (F["e200"] < F["e800"]) if s < 0 else (F["e200"] > F["e800"])
    if name == "trend_against": return (F["e200"] > F["e800"]) if s < 0 else (F["e200"] < F["e800"])
    if name == "below800": return (c < F["e800"]) if s < 0 else (c > F["e800"])
    if name == "btc_with": return (F["btc_tr"] < 0) if s < 0 else (F["btc_tr"] > 0)
    if name == "btc_calm": return np.abs(np.nan_to_num(F["btc_r4"])) < 0.007
    if name == "vol_hi": return F["volreg"].astype(bool)
    if name == "vol_lo": return ~F["volreg"].astype(bool)
    if name.startswith("vz_min"): return np.nan_to_num(F["vz"], nan=0.0) >= float(name[6:])        # no entry in dead volume
    if name.startswith("atrm_max"): return np.nan_to_num(F["atrm"], nan=99.0) < float(name[8:])   # no entry in a volatility burst
    raise ValueError(f"unknown filter {name}")


def atr_pct(B: Dict[str, np.ndarray]) -> np.ndarray:
    """Wilder ATR14 as % of the close (same arithmetic as the backtest)."""
    h, l, c = (np.asarray(B[k], dtype=float) for k in ("high", "low", "close"))
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy() / c * 100.0


def signal_series(strat: OwnStrategy, B: Dict[str, np.ndarray], btc_c: np.ndarray, ts: Optional[np.ndarray] = None) -> np.ndarray:
    """Boolean signal for every bar of B (closed bars only)."""
    sig = _rule_series(strat, B, btc_c, ts)
    if strat.max_atr_pct > 0:
        sig = sig & (atr_pct(B) <= strat.max_atr_pct)
    return sig


def _rule_series(strat: OwnStrategy, B: Dict[str, np.ndarray], btc_c: np.ndarray, ts: Optional[np.ndarray] = None) -> np.ndarray:
    if strat.trig.startswith("conf:"):
        from ai_trader_v2 import own_conf
        if ts is None:
            ts = np.arange(len(B["close"]), dtype="int64") * strat.tf_min * 60_000
        return own_conf.signal(strat.trig[5:], strat.filt, strat.side, B, btc_c, ts, strat.tf_min)
    if strat.trig.startswith("ag:"):
        from ai_trader_v2 import own_ag
        if ts is None:
            ts = np.arange(len(B["close"]), dtype="int64") * strat.tf_min * 60_000
        return own_ag.signal(strat.trig[3:], B, btc_c, ts)
    s = 1 if strat.side == "LONG" else -1
    F = features(B, btc_c)
    c, o, h, l = B["close"], B["open"], B["high"], B["low"]
    t = np.ones(len(c), bool)
    for part in strat.trig.split("&"):
        t &= np.nan_to_num(_one_trigger(part, F, c, o, h, l, s).astype(float)) > 0
    f = np.ones(len(c), bool)
    for part in strat.filt.split("+"):
        f &= _one_filter(part, F, c, s)
    return t & f


def to_arrays(df: pd.DataFrame, btc_df: pd.DataFrame) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Closed bars of coin + BTC close aligned on the coin timestamps."""
    d = df.sort_values("timestamp").drop_duplicates("timestamp")
    ts = d["timestamp"].astype("int64").to_numpy()
    B = {k: d[k].astype(float).to_numpy() for k in ("open", "high", "low", "close", "volume")}
    b = btc_df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"].astype(float)
    btc_c = b.reindex(ts).ffill().to_numpy()
    return B, btc_c, ts


def last_closed_signal(strat: OwnStrategy, df: pd.DataFrame, btc_df: pd.DataFrame, now_ms: int) -> Optional[Tuple[int, float]]:
    """(bar open ts, close) of the last CLOSED bar if it has a signal, else None."""
    tf_ms = strat.tf_min * 60_000
    d = df[df["timestamp"].astype("int64") + tf_ms <= int(now_ms)]
    bd = btc_df[btc_df["timestamp"].astype("int64") + tf_ms <= int(now_ms)]
    if len(d) < 1000 or len(bd) < 1000:
        return None
    B, btc_c, ts = to_arrays(d, bd)
    sig = signal_series(strat, B, btc_c, ts)
    if bool(sig[-1]):
        return int(ts[-1]), float(B["close"][-1])
    return None


def time_exit_on(journal: Any) -> bool:
    """Time exit (max_hold_hours) of the own coins; Telegram switch, on by default and on any journal error."""
    try:
        return str(journal.get_kv("own_time_exit", "1") or "1") != "0"
    except Exception:
        return True


# ---------------------------------------------------------------- Telegram
_TF_TXT = {15: "15м", 60: "1ч", 240: "4ч"}


def label(st: OwnStrategy) -> str:
    tf = st.show_tf or st.tf_min
    two = " (2 инд.)" if st.trig.startswith("conf:") else ""
    return f"{st.symbol.replace('USDT', '')} {'лонг' if st.side == 'LONG' else 'шорт'} {_TF_TXT.get(tf, tf)}{two}"


def status_rows(cfg: OwnConfig, journal: Any) -> List[List[Dict[str, str]]]:
    if not cfg.enabled or not cfg.strategies:
        return []
    on = enabled(cfg, journal)
    return [[{"text": f"🧩 Монеты ({len(cfg.strategies)}): {'ВКЛ' if on else 'ВЫКЛ'}", "callback_data": "own_all"},
             {"text": "⚙️ По монетам", "callback_data": "own_list"}],
            [{"text": f"⏱ Свои монеты, выход через {cfg.max_hold_hours:g}ч: {'ВКЛ' if time_exit_on(journal) else 'ВЫКЛ'}",
              "callback_data": "own_time_exit"}]]


def list_rows(cfg: OwnConfig, journal: Any) -> List[List[Dict[str, str]]]:
    rows = []
    for st in cfg.strategies:
        on = not st.off and str(journal.get_kv(f"own_{st.key}", "1") or "1") == "1"
        rows.append([{"text": f"{'✅' if on else '⛔'} {label(st)}", "callback_data": f"own_t:{st.key}"}])
    return rows


def info_line(cfg: OwnConfig, journal: Any) -> Optional[str]:
    if not cfg.enabled or not cfg.strategies:
        return None
    on = enabled(cfg, journal)
    parts = []
    for st in cfg.strategies:
        mk = "✅" if (on and enabled(cfg, journal, st)) else "⛔"
        be = f", BE +{st.be_trig * 100:g}%→+{st.be_lock * 100:.2f}%" if st.be_trig > 0 else ""
        if st.trail_trig > 0:
            be += f", трейл с +{st.trail_trig * 100:g}% на {st.trail_dist * 100:g}%"
        if st.cool_h > 0:
            be += f", пауза {st.cool_h:g}ч после стопа"
        if st.max_hold_h > 0 and time_exit_on(journal):
            be += f", выход через {st.max_hold_h:g}ч"
        parts.append(f"{mk} {label(st)} (тейк +{st.tp * 100:g}% / стоп −{st.sl * 100:g}%{be})")
    return (f"🧩 Свои монеты ({'ВКЛ' if on else 'ВЫКЛ'}, {cfg.margin_pct * 100:g}% депозита, "
            f"{f'выход через {cfg.max_hold_hours:g}ч' if time_exit_on(journal) else 'выход по времени ВЫКЛ'}, "
            f"фильтры бота не действуют): " + "; ".join(parts))
