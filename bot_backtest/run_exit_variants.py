import sys,json,pickle
D=sys.argv[1]; sys.path.insert(0,D)
import pandas as pd,numpy as np
from ev import *
rows=pd.read_pickle(f'{D}/BASE_LIVE.pkl'); rows=rows.copy(); rows['g']=((rows.bar_ts.astype('int64')-START_MS)//M15).astype(int)
V={'как в боте сейчас':{},
 'без безубытка и трейла (SL4/TP4)':dict(be_trigger=1.0,trail_trigger=0.0),
 'безубыток позже (+2%→+0.3%), трейл +2.5%/-1%':dict(be_trigger=0.02,be_lock=0.003,trail_trigger=0.025,trail_dist=0.01),
 'трейл шире (-1.0%)':dict(trail_dist=0.01),
 'тейк 2.5% без безубытка и трейла':dict(be_trigger=1.0,trail_trigger=0.0,tp_pct=0.025,storm_tp_pct=0.025),
 'тейк 3% без безубытка и трейла':dict(be_trigger=1.0,trail_trigger=0.0,tp_pct=0.03,storm_tp_pct=0.03)}
out={}
for nm,ov in V.items():
    o=ev(rows,wins=[('w',0,N_BARS)],start_balance=500.0,**ov)['w']
    r=o['res']
    out[nm]={k:o[k] for k in('trades','final','max_dd_pct','winrate_pct','profit_factor','hard_sl','tp','be','trail')}
print('JSON'+json.dumps(out,ensure_ascii=False,default=float))
