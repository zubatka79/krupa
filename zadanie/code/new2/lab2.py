import numpy as np,pandas as pd,os,sys,pickle,glob,itertools
import lab
from lab import *
def wilder(x,n): return pd.Series(x).ewm(alpha=1/n,adjust=False).mean().to_numpy()
def atr_(h,l,c,n):
    pc=np.roll(c,1);tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc)));return wilder(tr,n)
def signals2(df):
    c=df.close.values;h=df.high.values;l=df.low.values;o=df.open.values;v=df.volume.values;n=len(c)
    S={};z=np.zeros(n,bool)
    atr=atr_(h,l,c,14)
    # ADX/DI
    up=np.diff(h,prepend=h[0]);dn=-np.diff(l,prepend=l[0]);pdm=np.where((up>dn)&(up>0),up,0);mdm=np.where((dn>up)&(dn>0),dn,0)
    pdi=100*wilder(pdm,14)/(atr+1e-12);mdi=100*wilder(mdm,14)/(atr+1e-12);dx=100*abs(pdi-mdi)/(pdi+mdi+1e-12);adx=wilder(dx,14)
    S["DI кросс (ADX>20)"]=(crossup(pdi,mdi)&(adx>20),crossdn(pdi,mdi)&(adx>20))
    # supertrend
    hl2=(h+l)/2;ub=hl2+3*atr;lb=hl2-3*atr;st=np.ones(n);fu=ub.copy();fl=lb.copy()
    for i in range(1,n):
        fu[i]=ub[i] if (ub[i]<fu[i-1] or c[i-1]>fu[i-1]) else fu[i-1]
        fl[i]=lb[i] if (lb[i]>fl[i-1] or c[i-1]<fl[i-1]) else fl[i-1]
        st[i]=1 if (st[i-1]==-1 and c[i]>fu[i-1]) else (-1 if (st[i-1]==1 and c[i]<fl[i-1]) else st[i-1])
    S["Супертренд разворот"]=((st==1)&(np.roll(st,1)==-1),(st==-1)&(np.roll(st,1)==1))
    # PSAR
    ps=np.zeros(n);tr_=1;af=.02;ep=h[0];ps[0]=l[0];flip_up=z.copy();flip_dn=z.copy()
    for i in range(1,n):
        ps[i]=ps[i-1]+af*(ep-ps[i-1])
        if tr_==1:
            ps[i]=min(ps[i],l[i-1],l[max(i-2,0)])
            if l[i]<ps[i]: tr_=-1;ps[i]=ep;ep=l[i];af=.02;flip_dn[i]=True
            elif h[i]>ep: ep=h[i];af=min(af+.02,.2)
        else:
            ps[i]=max(ps[i],h[i-1],h[max(i-2,0)])
            if h[i]>ps[i]: tr_=1;ps[i]=ep;ep=h[i];af=.02;flip_up[i]=True
            elif l[i]<ep: ep=l[i];af=min(af+.02,.2)
    S["Parabolic SAR разворот"]=(flip_up,flip_dn)
    # Heikin Ashi
    hac=(o+h+l+c)/4;hao=np.zeros(n);hao[0]=(o[0]+c[0])/2
    for i in range(1,n): hao[i]=(hao[i-1]+hac[i-1])/2
    g=(hac>hao);r3=pd.Series(~g).rolling(3).sum().to_numpy()==3;g3=pd.Series(g).rolling(3).sum().to_numpy()==3
    S["Heikin-Ashi разворот после 3"]=(g&np.roll(r3,1),(~g)&np.roll(g3,1))
    # CCI
    tp=(h+l+c)/3;sm=pd.Series(tp).rolling(20).mean();md=pd.Series(tp).rolling(20).apply(lambda x:np.abs(x-x.mean()).mean(),raw=True);cci=((pd.Series(tp)-sm)/(0.015*md)).to_numpy()
    S["CCI возврат из ±100"]=(crossup(cci,np.full(n,-100.)),crossdn(cci,np.full(n,100.)));S["CCI пробой ±100"]=(crossup(cci,np.full(n,100.)),crossdn(cci,np.full(n,-100.)))
    # MFI
    mf=tp*v;pos=np.where(tp>np.roll(tp,1),mf,0);neg=np.where(tp<np.roll(tp,1),mf,0)
    mfi=100-100/(1+pd.Series(pos).rolling(14).sum().to_numpy()/(pd.Series(neg).rolling(14).sum().to_numpy()+1e-9))
    S["MFI возврат 20/80"]=(crossup(mfi,np.full(n,20.)),crossdn(mfi,np.full(n,80.)))
    # Keltner
    em=ema(c,20);ku,kl=em+2*atr,em-2*atr
    S["Кельтнер возврат"]=(crossup(c,kl),crossdn(c,ku));S["Кельтнер пробой"]=(crossup(c,ku),crossdn(c,kl))
    # daily VWAP & yesterday H/L
    d=(df.timestamp.values//86400000);cum=pd.Series(tp*v).groupby(d).cumsum().to_numpy();cv=pd.Series(v).groupby(d).cumsum().to_numpy();vw=cum/(cv+1e-9)
    S["VWAP кросс"]=(crossup(c,vw),crossdn(c,vw))
    dh=pd.Series(h).groupby(d).transform("max");dl=pd.Series(l).groupby(d).transform("min")
    yh=pd.Series(dh.groupby(d).first()).shift(1).reindex(d).to_numpy();yl=pd.Series(dl.groupby(d).first()).shift(1).reindex(d).to_numpy()
    S["Вчерашний хай/лой пробой"]=(c>yh,c<yl);S["Вчерашний хай/лой ложный пробой"]=((l<yl)&(c>yl),(h>yh)&(c<yh))
    # candles
    body=abs(c-o);rng=h-l+1e-12
    bull_eng=(c>o)&(np.roll(c,1)<np.roll(o,1))&(c>=np.roll(o,1))&(o<=np.roll(c,1));bear_eng=(c<o)&(np.roll(c,1)>np.roll(o,1))&(c<=np.roll(o,1))&(o>=np.roll(c,1))
    S["Поглощение"]=(bull_eng,bear_eng)
    pin_l=((np.minimum(o,c)-l)>2*body)&((np.minimum(o,c)-l)/rng>.6);pin_s=((h-np.maximum(o,c))>2*body)&((h-np.maximum(o,c))/rng>.6)
    S["Пин-бар"]=(pin_l,pin_s)
    ib=(h<np.roll(h,1))&(l>np.roll(l,1));S["Внутренний бар пробой"]=(np.roll(ib,1)&(c>np.roll(h,1)),np.roll(ib,1)&(c<np.roll(l,1)))
    gr=c>o;S["3 свечи подряд — разворот"]=(np.roll(~gr,1)&np.roll(~gr,2)&np.roll(~gr,3)&gr,np.roll(gr,1)&np.roll(gr,2)&np.roll(gr,3)&~gr)
    # Ichimoku TK cross
    tk=(pd.Series(h).rolling(9).max()+pd.Series(l).rolling(9).min()).to_numpy()/2;kj=(pd.Series(h).rolling(26).max()+pd.Series(l).rolling(26).min()).to_numpy()/2
    S["Ишимоку TK кросс"]=(crossup(tk,kj),crossdn(tk,kj))
    # Fibonacci 0.618
    hh=pd.Series(h).rolling(96).max().to_numpy();ll=pd.Series(l).rolling(96).min().to_numpy();fl_=hh-.618*(hh-ll);fs_=ll+.618*(hh-ll)
    e200=ema(c,200)
    S["Фибо 0.618 отскок"]=((l<=fl_)&(c>fl_)&(c>o)&(c>e200),(h>=fs_)&(c<fs_)&(c<o)&(c<e200))
    # RSI divergence
    r=rsi(c,14);l30=pd.Series(l).rolling(30).min().to_numpy();h30=pd.Series(h).rolling(30).max().to_numpy()
    rl=pd.Series(r).rolling(30).min().to_numpy();rh=pd.Series(r).rolling(30).max().to_numpy()
    S["RSI дивергенция"]=((l<=l30)&(r>rl+4)&(r<40)&(c>o),(h>=h30)&(r<rh-4)&(r>60)&(c<o))
    # stoch RSI
    rs=pd.Series(r);k=((rs-rs.rolling(14).min())/(rs.rolling(14).max()-rs.rolling(14).min()+1e-9)*100).to_numpy()
    S["StochRSI зоны"]=(crossup(k,np.full(n,20.)),crossdn(k,np.full(n,80.)))
    e800=ema(c,800)
    F={"без фильтра":(np.ones(n,bool),)*2,"по тренду EMA200":(c>e200,c<e200),"против тренда EMA200":(c<e200,c>e200),"по тренду 4ч (EMA800)":(c>e800,c<e800)}
    out={}
    for sn,(L,Sh) in S.items():
        for fn,(fl,fs) in F.items():
            out[(sn,fn,"LONG")]=np.where(L&fl,1,0).astype(np.int8);out[(sn,fn,"SHORT")]=np.where(Sh&fs,-1,0).astype(np.int8)
    return out
SL2=[2.0,3.0,4.0];TP2=[1.5,2.0,-2.0]
def grid2(sym):
    R={}
    for y in WL:
        df,a=load(sym,y)
        if len(df)-a<2000: continue
        sg=signals2(df);sg.update(signals(df))
        for k,s in sg.items():
            if (s[a:]!=0).sum()<40: continue
            for sl,tp in itertools.product(SL2,TP2): _kk=(y,)+k+(sl,tp);R[_kk]=simw(y,df,a,s,sl,tp,key=_kk)
    return R
if __name__=="__main__":
    sym=sys.argv[1];R=grid2(sym);pickle.dump(R,open(f"/home/claude/new2/g2_{sym}.pkl","wb"));print(sym,len(R),flush=True)
