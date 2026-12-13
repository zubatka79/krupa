import numpy as np,pandas as pd,pickle,json,os,csv
import lab
from lab import T0,NG,M15,WL
H1=3600000
def shared():
    p='/home/claude/new2/gates_shared.npy'
    if os.path.exists(p): return np.load(p)
    # 1) режим BTC (разрешён лонг/шорт)
    rl=[];rs=[]
    for w in WL:
        d=pickle.load(open(f'/home/claude/w_{w}/btc_regime.pkl','rb')); rl.append(d.allow_long.to_numpy(bool)); rs.append(d.allow_short.to_numpy(bool))
    rl=np.concatenate(rl);rs=np.concatenate(rs); assert len(rl)==NG
    storm=np.concatenate([pickle.load(open(f'/home/claude/w_{w}/btc_regime.pkl','rb')).atr1d.to_numpy(float) for w in WL])>6.0
    # 2) R3: Wilder RSI(56) на закрытиях 15м BTC, порог 48.98
    z=np.load('/home/claude/full/c/data_12m/BTCUSDT_15m.npz'); t=z['timestamp']; c=z['close'].astype(float)
    dlt=np.diff(c,prepend=c[0]); S=pd.Series
    up=S(np.where(dlt>0,dlt,0)).ewm(alpha=1/56,adjust=False).mean(); dn=S(np.where(dlt<0,-dlt,0)).ewm(alpha=1/56,adjust=False).mean()
    v=(100-100/(1+up/(dn+1e-12))).to_numpy(); i0=int(np.searchsorted(t,T0)); v=v[i0:i0+NG]; assert len(v)==NG and t[i0]==T0
    thr=48.98; r3l=~(v<=thr); r3s=~((100-v)<=thr)
    # 3) новости: блок [-60,+45) мин вокруг NFP/CPI/FOMC, оценка на закрытии бара
    ev=json.load(open('/home/claude/full/e/macro_events_history_2025_2026.json'))['events']
    from datetime import datetime,timezone
    tt=T0+(np.arange(NG)+1)*M15; mac=np.zeros(NG,bool)
    for e in ev:
        ms=int(datetime.fromisoformat(e['utc'].replace('Z','+00:00')).timestamp()*1000)
        mac|=(tt>=ms-60*60000)&(tt<ms+45*60000)
    gb=(((rl&r3l&~mac).astype(np.int8))|((rs&r3s&~mac).astype(np.int8)<<1)|(storm.astype(np.int8)<<2)).astype(np.int8)
    np.save(p,gb); return gb
def ls_gate(sym,zmax=1.5):
    p=f'/home/claude/full/ls_history/{sym}.csv'
    if not os.path.exists(p): return None
    d=pd.read_csv(p).drop_duplicates('timestamp_ms').sort_values('timestamp_ms').reset_index(drop=True)
    tt=d.timestamp_ms.to_numpy(np.int64); v=d.buyRatio.astype(float)
    seg=np.concatenate([[0],np.cumsum(np.diff(tt)>3*H1)]); z=np.zeros(len(d)); ok=np.zeros(len(d),bool)
    for sg in np.unique(seg):
        m=seg==sg; vv=v[m].reset_index(drop=True)
        mu=vv.rolling(72,min_periods=24).mean(); sd=vv.rolling(72,min_periods=24).std().replace(0.0,np.nan)
        z[m]=((vv-mu)/sd).fillna(0.0).to_numpy(); ok[m]=np.arange(m.sum())>=23
    ts_end=tt+H1; now=T0+(np.arange(NG)+1)*M15
    j=np.searchsorted(ts_end,now,side='right')-1; jj=np.clip(j,0,len(d)-1)
    avail=(j>=0)&ok[jj]&((now-ts_end[jj])<=3*H1); zz=np.where(avail,z[jj],0.0)
    longok=~(avail&(zz>zmax)); shortok=~(avail&(zz<-zmax))
    return (longok.astype(np.int8)|(shortok.astype(np.int8)<<1)|np.int8(4)).astype(np.int8)
def setup(sym):
    lab.GB[0]=shared(); lab.CUR[0]=sym
    g=ls_gate(sym)
    if g is not None: lab.LSG[sym]=g
    lab._gc.clear()
    return g is not None
if __name__=='__main__':
    gb=shared(); print('bars',len(gb),'лонг разрешён %.1f%%, шорт разрешён %.1f%%'%(100*(gb&1).mean(),100*((gb>>1)&1).mean()))
    print(setup('SOLUSDT'))
