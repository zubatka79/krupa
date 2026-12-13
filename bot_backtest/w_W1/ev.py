import sys; sys.path.insert(0,"/home/claude/w_W1")
from btsim import *
import pandas as pd, numpy as np
CUT=212*96; MID=106*96
TRAIN=[("T1",0,MID),("T2",MID,CUT),("T7",0,CUT)]
FULL=[("7 мес (обучение)",0,CUT),("5 мес (слепой)",CUT,N_BARS),("весь год",0,N_BARS)]
_mkt=None
import json as _json
LIVE_STORM=float(_json.load(open("/home/claude/krupa_main/ai_trader_v2/config_ai_trader.json"))["storm_atr1d_threshold_pct"])
def mkt():
    global _mkt
    if _mkt is None: _mkt=Market()
    return _mkt
def ev(df,wins=TRAIN,**ov):
    c=group_candidates(df); o={}
    for wn,a,b in wins:
        p=base_params(); p["start_balance"]=5000.0; p["margin_pct"]=0.15; p["slip"]=0.0005; p["storm_atr"]=LIVE_STORM; p.update(ov)
        r=run(mkt(),c,p,a,b); m=metrics(r,p); m["pnl"]=5000*m["ret_pct"]/100; m["res"]=r; o[wn]=m
    return o
def line(nm,o):
    return f'{nm:34s}'+" | ".join(f'{w}: {o[w]["pnl"]:>7,.0f} ст{o[w]["hard_sl"]:>3} dd{o[w]["max_dd_pct"]:>6.1f} pf{o[w]["profit_factor"]:.2f}' for w in o)
