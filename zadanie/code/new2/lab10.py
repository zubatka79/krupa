import sys;sys.path.insert(0,'/home/claude/new2')
import numpy as np,pandas as pd,itertools,pickle
import lab,gates
from lab import simw,ema,rsi,WL
SL10=[2.0,3.0];TP10=[1.5,2.0]
def roll(x,n,f): return getattr(pd.Series(x).rolling(n),f)().to_numpy()
def feats(df):
    o,h,l,c,v=[df[k].values.astype(float) for k in('open','high','low','close','volume')]
    F=dict(o=o,h=h,l=l,c=c,v=v); n=len(c)
    F['rng']=h-l+1e-12; F['red']=c<o; F['grn']=c>o
    F['uw']=(h-np.maximum(o,c))/F['rng']; F['lw']=(np.minimum(o,c)-l)/F['rng']
    F['e20']=ema(c,20); F['rv']=v/(roll(v,48,'mean')+1e-9)
    tr=np.maximum(h-l,np.maximum(abs(h-np.r_[c[0],c[:-1]]),abs(l-np.r_[c[0],c[:-1]]))); F['atr']=pd.Series(tr).ewm(span=96,adjust=False).mean().to_numpy()
    F['r14']=rsi(c,14); F['ret1d']=pd.Series(c).pct_change(96).to_numpy()*100
    return F
def theories(df):
    F=feats(df); o,h,l,c=F['o'],F['h'],F['l'],F['c']; n=len(c); S={}
    def add(nm,sh,lg): S[(nm,'SHORT')]=sh; S[(nm,'LONG')]=lg
    # 1 тень-отвержение у экстремума
    for N in(48,96,192):
        H=roll(h,N,'max'); Lo=roll(l,N,'min')
        for w in(0.4,0.55):
            for tol in(0.002,0.004):
                add(f'тень-отвержение у экстремума {N} баров (тень≥{w}, ±{tol*100:.1f}%)',(h>=np.roll(H,1)*(1-tol))&(F['uw']>=w)&F['red'],(l<=np.roll(Lo,1)*(1+tol))&(F['lw']>=w)&F['grn'])
    # 2 откат от растяжки (дневное движение + удаление от EMA20)
    for r in(1.0,1.5,2.5):
        for k in(0.5,1.0,1.5):
            ext=(c-F['e20'])/F['atr']
            add(f'откат от растяжки (сутки ±{r}%, {k} ATR от EMA20)',(F['ret1d']>r)&(ext>k)&F['red'],(F['ret1d']<-r)&(ext<-k)&F['grn'])
    # 3 RSI-дивергенция на новом экстремуме
    r14=F['r14']
    for N in(24,48):
        Hh=roll(h,N,'max'); Ll=roll(l,N,'min')
        newh=h>=np.roll(Hh,1); newl=l<=np.roll(Ll,1)
        # RSI на предыдущем экстремуме: макс RSI за окно сдвинутое
        rmx=np.roll(roll(r14,N,'max'),1); rmn=np.roll(roll(r14,N,'min'),1)
        add(f'RSI-дивергенция на новом экстремуме {N} баров',newh&(r14<rmx-3)&F['red'],newl&(r14>rmn+3)&F['grn'])
    # 4 двойная вершина/дно
    for N in(48,96):
        Hh=np.roll(roll(h,N,'max'),3); Ll=np.roll(roll(l,N,'min'),3)
        for tol in(0.002,0.004):
            add(f'двойная вершина/дно {N} баров ±{tol*100:.1f}%',(abs(h-Hh)/Hh<tol)&(c<Hh*(1-tol))&F['red'],(abs(l-Ll)/Ll<tol)&(c>Ll*(1+tol))&F['grn'])
    # 5 z-оценка от скользящей средней
    for N in(48,96):
        m=roll(c,N,'mean'); sd=roll(c,N,'std'); z=(c-m)/(sd+1e-12)
        for zt in(1.8,2.2,2.6):
            add(f'растяжка z≥{zt} от средней {N} баров, разворотная свеча',(z>zt)&F['red'],(z<-zt)&F['grn'])
    # 6 дневные пивоты R1/S1/R2/S2
    ts=pd.to_datetime(df.timestamp.values,unit='ms'); day=pd.Series(ts.floor('D'))
    dd=pd.DataFrame({'d':day,'h':h,'l':l,'c':c}).groupby('d').agg(H=('h','max'),L=('l','min'),C=('c','last'))
    P=(dd.H+dd.L+dd.C)/3; R1=2*P-dd.L; S1=2*P-dd.H; R2=P+(dd.H-dd.L); S2=P-(dd.H-dd.L)
    pv={k:day.map(v.shift(1)).to_numpy() for k,v in dict(R1=R1,S1=S1,R2=R2,S2=S2,P=P).items()}
    for lv_s,lv_l in(('R1','S1'),('R2','S2')):
        for tol in(0.002,0.004):
            add(f'отбой от дневного пивота {lv_s}/{lv_l} ±{tol*100:.1f}%',(h>=pv[lv_s]*(1-tol))&(c<pv[lv_s])&F['red'],(l<=pv[lv_l]*(1+tol))&(c>pv[lv_l])&F['grn'])
    # 7 кульминация объёма с тенью
    for rvt in(2.0,3.0):
        for w in(0.3,0.5):
            Hh=np.roll(roll(h,96,'max'),1); Ll=np.roll(roll(l,96,'min'),1)
            add(f'кульминация объёма ×{rvt} с тенью≥{w} у экстремума суток',(F['rv']>rvt)&(F['uw']>=w)&(h>=Hh*0.997),(F['rv']>rvt)&(F['lw']>=w)&(l<=Ll*1.003))
    # 8 серия свечей одного цвета + разворот
    for k in(3,5):
        gs=pd.Series(F['grn'].astype(int)).rolling(k).sum().shift(1).to_numpy()==k; rs=pd.Series(F['red'].astype(int)).rolling(k).sum().shift(1).to_numpy()==k
        add(f'{k} свечи подряд и разворотная',gs&F['red'],rs&F['grn'])
    # 9 вчерашние хай/лой + тень
    return S
def sigs(df,a):
    S=theories(df); out={}
    for (nm,sd),m in S.items():
        s=np.where(np.nan_to_num(m,nan=0).astype(bool),-1 if sd=='SHORT' else 1,0).astype(np.int8); s[:a+1]=0; out[(nm,sd)]=s
    return out
def grid10(sym):
    R={}
    for y in WL:
        df,a=lab.load(sym,y)
        if len(df)-a<2000: continue
        for (nm,sd),s in sigs(df,a).items():
            if (s!=0).sum()<30: continue
            for flt,fm in(('без фильтра',None),):
                for sl,tp in itertools.product(SL10,TP10):
                    _kk=(y,nm,flt,sd,sl,tp); R[_kk]=simw(y,df,a,s,sl,tp,key=_kk)
    return R
if __name__=='__main__':
    sym=sys.argv[1]; gates.setup(sym); R=grid10(sym); import os; os.makedirs(f'/home/claude/new2/t10_{sym}',exist_ok=True)
    pickle.dump(R,open(f'/home/claude/new2/t10_{sym}/g10_{sym}.pkl','wb')); print(len(R))
