import numpy as np,pandas as pd,sys,pickle,itertools
import lab,lab3
from lab import simw,YEARS,WL
def load2(sym,y,warm=4000):
    d,s,e=YEARS[y];z=np.load(lab._path(sym));ts=z["timestamp"];m=ts>=s-warm*900000
    if e:m&=ts<e
    df=pd.DataFrame({k:z[k][m] for k in("timestamp","open","high","low","close","volume")}).reset_index(drop=True)
    return df,int(np.searchsorted(df.timestamp.values,s))
def resample(df,hrs):
    ms=hrs*3600000;g=df.timestamp.values//ms*ms
    d=df.assign(g=g).groupby("g").agg(timestamp=("g","first"),open=("open","first"),high=("high","max"),low=("low","min"),close=("close","last"),volume=("volume","sum"),n=("open","size"))
    return d[d.n==ms//900000].drop(columns="n").reset_index(drop=True)
def grid4(sym,hrs):
    R={}
    for y in WL:
        df,a=load2(sym,y)
        if len(df)-a<2000: continue
        h=resample(df,hrs);B=lab3.base_sigs(h);M=lab3.masks(h)
        ms=hrs*3600000;idx15=pd.Series(np.arange(len(df)),index=df.timestamp.values)
        pos=idx15.reindex(h.timestamp.values+ms-900000).to_numpy()   # 15m bar index of last 15m bar of each HTF bar
        ok=~np.isnan(pos);pos=pos[ok].astype(int)
        for (sn,sd),arr in B.items():
            for fn,(ml,ms_) in M.items():
                m=ml if sd=="LONG" else ms_
                s=np.where(m&(arr!=0),arr,0).astype(np.int8)[ok]
                if (np.abs(s)>0).sum()<12: continue
                s15=np.zeros(len(df),np.int8);s15[pos]=s;s15[:a]=0
                if (s15!=0).sum()<12: continue
                for sl,tp in itertools.product(lab3.SL3,lab3.TP3): _kk=(y,sn,fn,sd,sl,tp);R[_kk]=simw(y,df,a,s15,sl,tp,key=_kk)
    return R
if __name__=="__main__":
    sym,hrs=sys.argv[1],int(sys.argv[2]);R=grid4(sym,hrs);pickle.dump(R,open(f"/home/claude/new2/g4_{hrs}h_{sym}.pkl","wb"));print(sym,hrs,len(R),flush=True)
