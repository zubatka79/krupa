import sys;sys.path.insert(0,'/home/claude/naked');sys.path.insert(0,'/home/claude/new2')
import numpy as np,pandas as pd,itertools,pickle,time
from common import *
import lab,lab2,lab10,lab9,lab4
SYM=sys.argv[1] if len(sys.argv)>1 else 'ETHUSDT'
df=load(SYM); n=len(df); o,h,l,c=[df[k].values.astype(float) for k in('open','high','low','close')]
arr=(o,h,l,c); ts=df.timestamp.values
T_SPLIT=int(np.searchsorted(ts,pd.Timestamp('2024-07-01').value//10**6))
base={}
for (nm,fl,sd),m in lab.signals(df).items():
    if fl=='без фильтра': base[(nm,sd)]=m.astype(bool)
for (nm,fl,sd),m in lab2.signals2(df).items():
    if fl=='без фильтра': base[(nm,sd)]=m.astype(bool)
for (nm,sd),m in lab10.theories(df).items(): base[(nm,sd)]=np.nan_to_num(m,nan=0).astype(bool)
for tfh,tf in((0.25,'15м'),(1,'1ч'),(4,'4ч')):
    if tfh==0.25: hh,ll,cc,oo=h,l,c,o; pos=None
    else:
        b=lab4.resample(df,tfh); ms=int(tfh*3600000); idx15=pd.Series(np.arange(n),index=ts); p=idx15.reindex(b.timestamp.values+ms-900000).to_numpy(); ok=~np.isnan(p); p=p[ok].astype(int); b=b[ok]
        hh,ll,cc,oo=[b[k].values for k in('high','low','close','open')]; pos=p
    Ms=(96,192,384,768) if tfh==0.25 else ((48,96,192) if tfh==1 else (30,60,120))
    S=lab9.touch_sigs(hh,ll,cc,oo,tf,Ms=Ms,tols=(0.002,0.004),Ns=(0,1,2))
    for (nm,sd),s in S.items():
        if pos is None: s15=s
        else: s15=np.zeros(n,np.int8); s15[pos]=s[ok]
        base[(nm,sd)]=(s15!=0)
print(len(base),'базовых сигналов',flush=True)
# фильтры (только прошлые данные)
e200=lab.ema(c,200);e800=lab.ema(c,800); S_=pd.Series
tr=np.maximum(h-l,np.maximum(abs(h-np.r_[c[0],c[:-1]]),abs(l-np.r_[c[0],c[:-1]]))); atr=S_(tr).ewm(alpha=1/14,adjust=False).mean().to_numpy()
up=S_(np.maximum(np.diff(h,prepend=h[0]),0)); dn=S_(np.maximum(-np.diff(l,prepend=l[0]),0))
pdm=np.where(up>dn,up,0);mdm=np.where(dn>up,dn,0)
pdi=100*S_(pdm).ewm(alpha=1/14,adjust=False).mean()/(atr+1e-12); mdi=100*S_(mdm).ewm(alpha=1/14,adjust=False).mean()/(atr+1e-12)
adx=(100*abs(pdi-mdi)/(pdi+mdi+1e-12)).ewm(alpha=1/14,adjust=False).mean().to_numpy()
atrp=S_(atr/c).rolling(96*30,min_periods=500).rank(pct=True).to_numpy()
hour=pd.to_datetime(ts,unit='ms').hour.values
btc=load('BTCUSDT'); bc=pd.Series(btc.close.values,index=btc.timestamp.values).reindex(ts).ffill().bfill().values
be200=lab.ema(bc,200*4); 
FL={'без фильтра':(np.ones(n,bool),np.ones(n,bool)),
 'по тренду EMA200':(c>e200,c<e200),'против тренда EMA200':(c<e200,c>e200),
 'по тренду EMA800':(c>e800,c<e800),'против тренда EMA800':(c<e800,c>e800),
 'ADX>20 (тренд)':(adx>20,adx>20),'ADX<20 (боковик)':(adx<20,adx<20),
 'волатильность высокая':(atrp>0.66,atrp>0.66),'волатильность низкая':(atrp<0.4,atrp<0.4),
 'BTC выше средней':(bc>be200,bc>be200),'BTC ниже средней':(bc<be200,bc<be200),
 'часы 12-22 UTC':((hour>=12)&(hour<22),)*2,'часы 22-12 UTC':(~((hour>=12)&(hour<22)),)*2}
