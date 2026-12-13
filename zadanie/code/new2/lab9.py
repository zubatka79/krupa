import numpy as np,pandas as pd,ctypes,itertools,sys,pickle
import lab,lab4
from lab import simw,ema,WL,lib,P
lib.touches.argtypes=[ctypes.c_int,P(ctypes.c_double),P(ctypes.c_double),ctypes.c_int,ctypes.c_double,ctypes.c_int,P(ctypes.c_double),P(ctypes.c_double),P(ctypes.c_int),P(ctypes.c_int)]
SL9=[2.0,3.0,4.0]; TP9=[1.5,2.0,-2.0]   # -2.0 = трейл: активация +2%, замок +1.5%
_btc=None
def btc():
    global _btc
    if _btc is None:
        z=np.load('/home/claude/full/c/data_12m/BTCUSDT_15m.npz'); t=z['timestamp']; c=z['close'].astype(float)
        e768=ema(c,768); r3=np.r_[np.full(288,np.nan),c[288:]/c[:-288]-1]
        ret=np.r_[0,np.diff(np.log(c))]; sd=pd.Series(ret).rolling(96).std().to_numpy(); med=pd.Series(sd).rolling(2880,min_periods=500).median().to_numpy()
        _btc=(t,dict(up=c>e768,down=c<e768,fall3=r3<-0.03,rise3=r3>0.03,flat3=np.abs(r3)<=0.03,calm=sd<med,wild=sd>=med))
    return _btc
def regime_masks(ts):
    t,M=btc(); idx=np.clip(np.searchsorted(t,ts),0,len(t)-1)
    ok=(t[idx]==ts); out={'без режима':np.ones(len(ts),bool)}
    for k,nm in [('up','BTC выше 8д-средней'),('down','BTC ниже 8д-средней'),('fall3','BTC 3д падает >3%'),('rise3','BTC 3д растёт >3%'),('flat3','BTC 3д флэт'),('calm','спокойный рынок'),('wild','бурный рынок')]:
        out[nm]=M[k][idx]&ok
    return out
def touch_sigs(h,l,c,o,tfm,Ms=(96,192,384,768),tols=(0.001,0.002,0.003,0.005),Ns=(1,2,3,4)):
    n=len(c); out={}
    D=lambda x:np.ascontiguousarray(x,dtype=np.float64)
    hh,ll=D(h),D(l)
    for M in Ms:
        for tol in tols:
            rmax=np.zeros(n);rmin=np.zeros(n);cr=np.zeros(n,np.int32);cs=np.zeros(n,np.int32)
            lib.touches(n,hh.ctypes.data_as(P(ctypes.c_double)),ll.ctypes.data_as(P(ctypes.c_double)),M,tol,8,rmax.ctypes.data_as(P(ctypes.c_double)),rmin.ctypes.data_as(P(ctypes.c_double)),cr.ctypes.data_as(P(ctypes.c_int)),cs.ctypes.data_as(P(ctypes.c_int)))
            zs=(rmax>0)&(h>=rmax*(1-tol))&(h<=rmax*(1+tol))&(c<rmax*(1-tol))&(c<o)
            zl=(rmin>0)&(l<=rmin*(1+tol))&(l>=rmin*(1-tol))&(c>rmin*(1+tol))&(c>o)
            for N in Ns:
                out[(f'{tfm}: касание №{N+1} уровня {M} баров ±{tol*100:.1f}%','SHORT')]=np.where(zs&(cr>=N),-1,0).astype(np.int8)
                out[(f'{tfm}: касание №{N+1} уровня {M} баров ±{tol*100:.1f}%','LONG')]=np.where(zl&(cs>=N),1,0).astype(np.int8)
    return out
def grid9(sym):
    R={}
    for y in WL:
        df,a=lab4.load2(sym,y)
        if len(df)-a<2000: continue
        reg=regime_masks(df.timestamp.values)
        for hrs in (0.25,1,4):
            if hrs==0.25: h=df; pos=None
            else:
                h=lab4.resample(df,hrs); ms=int(hrs*3600000)
                idx15=pd.Series(np.arange(len(df)),index=df.timestamp.values); pos=idx15.reindex(h.timestamp.values+ms-900000).to_numpy(); ok=~np.isnan(pos); pos=pos[ok].astype(int)
            tf={0.25:'15м',1:'1ч',4:'4ч'}[hrs]
            Ms=(96,192,384,768) if hrs==0.25 else ((48,96,192,384) if hrs==1 else (30,60,120,240))
            S=touch_sigs(h.high.values,h.low.values,h.close.values,h.open.values,tf,Ms=Ms)
            for (nm,sd),arr in S.items():
                if pos is None: s15=arr.copy()
                else:
                    s15=np.zeros(len(df),np.int8); s15[pos]=arr[ok]
                s15[:a]=0
                if (s15!=0).sum()<12: continue
                for rn,rm in reg.items():
                    s=np.where(rm,s15,0).astype(np.int8)
                    if (s[a:]!=0).sum()<12: continue
                    for sl,tp in itertools.product(SL9,TP9):
                        _kk=(y,nm,rn,sd,sl,tp); R[_kk]=simw(y,df,a,s,sl,tp,key=_kk)
    return R
if __name__=='__main__':
    import gates,time; sym=sys.argv[1]; gates.setup(sym); t=time.time(); R=grid9(sym)
    pickle.dump(R,open(f'/home/claude/new2/res9/g9_{sym}.pkl','wb')); print(sym,len(R),'за %.0f c'%(time.time()-t))
