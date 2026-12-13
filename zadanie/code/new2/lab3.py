import numpy as np,pandas as pd,sys,pickle,itertools
from lab import *
import lab2
SL3=[2.0,3.0,4.0];TP3=[1.5,2.0,-2.0]
def base_sigs(df):
    d=lab2.signals2(df);d.update(signals(df));B={}
    for (sn,fn,sd),a in d.items():
        if fn=="без фильтра": B[(sn,sd)]=a
    return B
def masks(df):
    c=df.close.values;h=df.high.values;l=df.low.values;n=len(c)
    e2=ema(c,200);e8=ema(c,800);r=rsi(c,14)
    def pos(w):
        hh=pd.Series(h).rolling(w).max().to_numpy();ll=pd.Series(l).rolling(w).min().to_numpy();return (c-ll)/(hh-ll+1e-12)
    p96,p288=pos(96),pos(288);one=np.ones(n,bool)
    # (mask_long, mask_short)
    M={"без фильтра":(one,one),"по тренду EMA200":(c>e2,c<e2),"против EMA200":(c<e2,c>e2),"по тренду EMA800":(c>e8,c<e8),
       "вход в верхней/нижней половине 96":(p96<=.5,p96>=.5),"вход в крайней трети 96":(p96<=.33,p96>=.67),
       "вход в верхней/нижней половине 288":(p288<=.5,p288>=.5),"вход в крайней трети 288":(p288<=.33,p288>=.67),
       "RSI не крайний":(r<55,r>45),"RSI не перепродан/перекуплен 40/60":(r>40,r<60)}
    M["половина96 + по тренду EMA200"]=(M["вход в верхней/нижней половине 96"][0]&M["по тренду EMA200"][0],M["вход в верхней/нижней половине 96"][1]&M["по тренду EMA200"][1])
    M["половина96 + по тренду EMA800"]=(M["вход в верхней/нижней половине 96"][0]&M["по тренду EMA800"][0],M["вход в верхней/нижней половине 96"][1]&M["по тренду EMA800"][1])
    M["половина96 + RSI не крайний"]=(M["вход в верхней/нижней половине 96"][0]&M["RSI не крайний"][0],M["вход в верхней/нижней половине 96"][1]&M["RSI не крайний"][1])
    return M
def grid3(sym):
    R={}
    for y in WL:
        df,a=load(sym,y)
        if len(df)-a<2000: continue
        B=base_sigs(df);M=masks(df)
        for (sn,sd),arr in B.items():
            for fn,(ml,ms) in M.items():
                s=np.where(((arr==1)&ml)|((arr==-1)&ms),arr,0).astype(np.int8) if False else None
                m=ml if sd=="LONG" else ms
                s=np.where(arr!=0,arr,0).astype(np.int8);s=np.where(m,s,0).astype(np.int8)
                if sd=="LONG": s=np.where(s==1,s,0).astype(np.int8)
                else: s=np.where(s==-1,s,0).astype(np.int8)
                if (s[a:]!=0).sum()<40: continue
                for sl,tp in itertools.product(SL3,TP3): _kk=(y,sn,fn,sd,sl,tp);R[_kk]=simw(y,df,a,s,sl,tp,key=_kk)
    return R
if __name__=="__main__":
    sym=sys.argv[1];R=grid3(sym);pickle.dump(R,open(f"/home/claude/new2/g3_{sym}.pkl","wb"));print(sym,len(R),flush=True)
