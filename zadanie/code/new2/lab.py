import numpy as np,pandas as pd,ctypes,itertools,sys,pickle
import os
lib=ctypes.CDLL("/home/claude/new1/sim2.so")
P=ctypes.POINTER
lib.run2.argtypes=[ctypes.c_int]+[P(ctypes.c_double)]*4+[P(ctypes.c_longlong),P(ctypes.c_byte),P(ctypes.c_byte),ctypes.c_int,ctypes.c_int]+[ctypes.c_double]*6+[ctypes.c_int]*4+[ctypes.c_double]+[P(ctypes.c_double)]
M15=900000
WINS={"W0":(1648771200000,23424),"W1":(1669852800000,35040),"W2":(1701388800000,35136),"A":(1733011200000,35040),"B":(1764547200000,35136)}
WL=["W0","W1","W2","A","B"]
T0=1648771200000; NG=sum(v[1] for v in WINS.values())
YEARS={w:("/home/claude/full",s0,s0+n*M15) for w,(s0,n) in WINS.items()}
CUR=[None]; GB=[None]; LSG={}
def _path(sym):
    for d in ("/home/claude/full/c/data_12m","/home/claude/full/c_extra"):
        p=f"{d}/{sym}_15m.npz"
        if os.path.exists(p): return p
    raise FileNotFoundError(sym)
def load(sym,y,warm=700):
    d,s,e=YEARS[y]; z=np.load(_path(sym)); ts=z["timestamp"]
    m=(ts>=s-warm*900000)&(ts<e)
    df=pd.DataFrame({k:z[k][m] for k in("timestamp","open","high","low","close","volume")}).reset_index(drop=True)
    return df,int(np.searchsorted(df.timestamp.values,s))
def ema(x,n): return pd.Series(x).ewm(span=n,adjust=False).mean().to_numpy()
def rsi(c,n):
    d=np.diff(c,prepend=c[0]);u=pd.Series(np.maximum(d,0)).ewm(alpha=1/n,adjust=False).mean();v=pd.Series(np.maximum(-d,0)).ewm(alpha=1/n,adjust=False).mean()
    return (100-100/(1+u/(v+1e-12))).to_numpy()
def crossup(a,b): return (a>b)&(np.roll(a,1)<=np.roll(b,1))
def crossdn(a,b): return (a<b)&(np.roll(a,1)>=np.roll(b,1))
def signals(df):
    c=df.close.values;h=df.high.values;l=df.low.values;v=df.volume.values;o=df.open.values
    S={}  # name -> (long_bool, short_bool)
    for f,s in((9,21),(12,26),(20,50),(50,200)):
        a,b=ema(c,f),ema(c,s); S[f"EMAкрест {f}/{s}"]=(crossup(a,b),crossdn(a,b))
    m=ema(c,12)-ema(c,26);sg=ema(m,9)
    S["MACD кросс"]=(crossup(m,sg),crossdn(m,sg))
    S["MACD кросс у нуля"]=(crossup(m,sg)&(m<0),crossdn(m,sg)&(m>0))
    for n,lo,hi in((14,30,70),(14,25,75),(7,20,80),(7,15,85)):
        r=rsi(c,n);S[f"RSI{n} возврат {lo}/{hi}"]=(crossup(r,np.full_like(r,lo)),crossdn(r,np.full_like(r,hi)))
    for n in(14,9):
        hh=pd.Series(h).rolling(n).max().to_numpy();ll=pd.Series(l).rolling(n).min().to_numpy()
        k=100*(c-ll)/(hh-ll+1e-12);d=pd.Series(k).rolling(3).mean().to_numpy()
        S[f"Стох{n} кросс в зонах"]=(crossup(k,d)&(k<25),crossdn(k,d)&(k>75))
    for n,w in((20,2.0),(20,2.5)):
        mid=pd.Series(c).rolling(n).mean().to_numpy();sd=pd.Series(c).rolling(n).std().to_numpy();up,lo=mid+w*sd,mid-w*sd
        S[f"BB{w} отскок"]=(crossup(c,lo),crossdn(c,up));S[f"BB{w} пробой"]=(crossup(c,up),crossdn(c,lo))
    for n in(20,55,96):
        hh=pd.Series(h).rolling(n).max().shift(1).to_numpy();ll=pd.Series(l).rolling(n).min().shift(1).to_numpy()
        S[f"Дончиан{n} пробой"]=(c>hh,c<ll);S[f"Дончиан{n} ложный пробой"]=((l<ll)&(c>ll),(h>hh)&(c<hh))
    rv=v/(pd.Series(v).rolling(48).mean().to_numpy()+1e-12)
    for t in(2.0,3.0):
        S[f"Объём×{t} по свече"]=((rv>t)&(c>o),(rv>t)&(c<o));S[f"Объём×{t} против свечи"]=((rv>t)&(c<o),(rv>t)&(c>o))
    pc=pd.Series(c).pct_change(4).to_numpy()
    S["Импульс 1ч вверх/вниз"]=(pc>0.01,pc<-0.01);S["Откат после импульса"]=(pc<-0.015,pc>0.015)
    # filters
    e200=ema(c,200);e800=ema(c,800)
    F={"без фильтра":(np.ones(len(c),bool),np.ones(len(c),bool)),
       "по тренду EMA200":(c>e200,c<e200),"против тренда EMA200":(c<e200,c>e200),
       "по тренду 4ч (EMA800)":(c>e800,c<e800)}
    out={}
    for sn,(L,Sh) in S.items():
        for fn,(fl,fs) in F.items():
            out[(sn,fn,"LONG")]=np.where(L&fl,1,0).astype(np.int8);out[(sn,fn,"SHORT")]=np.where(Sh&fs,-1,0).astype(np.int8)
    return out
SLS=[2.0,3.0,4.0];TPS=[1.5,2.0,-2.0]
_gc={}
def gate_for(sym,y,df):
    key=(sym,y,int(df.timestamp.values[0]),len(df))
    if key not in _gc:
        g0=(int(df.timestamp.values[0])-T0)//M15; idx=g0+np.arange(len(df))
        ok=(idx>=0)&(idx<NG); gb=np.full(len(df),3,np.int8)
        base=GB[0]; ls=LSG.get(sym)
        v=base[np.clip(idx,0,NG-1)].copy()
        if ls is not None: v=v&ls[np.clip(idx,0,NG-1)]  # бит шторма (4) есть в обеих масках
        gb[ok]=v[ok]; _gc[key]=np.ascontiguousarray(gb)
    return _gc[key]
CAP=[None]; CAPD={}; PLACEBO=[False]
import zlib
def simw(y,df,a,sig,sl,tp,cool=288,key=None):
    if CAP[0] is not None and key is not None and key[1:] in CAP[0]: CAPD[(key[1:],y)]=(np.array(sig,dtype=np.int8).copy(),df.timestamp.values.copy(),a)
    if PLACEBO[0] and key is not None:
        sig=np.roll(np.asarray(sig),(zlib.crc32(str(key[1:4]).encode())+WL.index(y)*104729)%len(df))
    o=np.zeros(8)
    arr=[np.ascontiguousarray(df[k].values,dtype=np.float64) for k in("open","high","low","close")]
    ts=np.ascontiguousarray(df.timestamp.values,dtype=np.int64); gate=gate_for(CUR[0],y,df); sg=np.ascontiguousarray(sig,dtype=np.int8)
    lib.run2(len(df),*[x.ctypes.data_as(P(ctypes.c_double)) for x in arr],ts.ctypes.data_as(P(ctypes.c_longlong)),sg.ctypes.data_as(P(ctypes.c_byte)),gate.ctypes.data_as(P(ctypes.c_byte)),a,len(df),sl/100,tp/100,5000.0,0.15,10.0,5000.0,cool,2,21*96,14*96,8.0,o.ctypes.data_as(P(ctypes.c_double)))
    return dict(n=int(o[0]),wr=100*o[1]/max(o[0],1),sl=int(o[2]),pnl=o[3],dd=o[4],pf=o[5]/max(o[6],1e-9))
def grid(sym):
    R={}
    for y in WL:
        df,a=load(sym,y)
        if len(df)-a<2000: continue
        sg=signals(df)
        for k,s in sg.items():
            for sl,tp in itertools.product(SLS,TPS): _kk=(y,)+k+(sl,tp);R[_kk]=simw(y,df,a,s,sl,tp,key=_kk)
    return R
if __name__=="__main__":
    sym=sys.argv[1];R=grid(sym);pickle.dump(R,open(f"/home/claude/new2/g_{sym}.pkl","wb"));print(sym,len(R))
