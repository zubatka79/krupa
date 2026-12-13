import numpy as np,pandas as pd
S_=pd.Series
def ema(x,n): return S_(x).ewm(span=n,adjust=False).mean().to_numpy()
def rma(x,n): return S_(x).ewm(alpha=1/n,adjust=False).mean().to_numpy()
def sma(x,n): return S_(x).rolling(n).mean().to_numpy()
def wma(x,n):
    w=np.arange(1,n+1); return S_(x).rolling(n).apply(lambda a:(a*w).sum()/w.sum(),raw=True).to_numpy()
def sh(x,k=1): return np.r_[np.full(k,np.nan),x[:-k]]
def cu(a,b): return (a>b)&(sh(a)<=sh(b))
def cd(a,b): return (a<b)&(sh(a)>=sh(b))
def new3(o,h,l,c,v,ts):
    n=len(c); S={}
    def add(nm,lg,sm): S[(nm,'LONG')]=np.nan_to_num(lg).astype(bool); S[(nm,'SHORT')]=np.nan_to_num(sm).astype(bool)
    pc=sh(c); tr=np.nanmax(np.vstack([h-l,abs(h-pc),abs(l-pc)]),0); atr=rma(tr,14)
    # 1 Parabolic SAR
    af0,afm=0.02,0.2; sar=np.zeros(n); up=True; ep=h[0]; af=af0; sar[0]=l[0]; flip=np.zeros(n,int)
    for i in range(1,n):
        s=sar[i-1]+af*(ep-sar[i-1])
        if up:
            s=min(s,l[i-1],l[i-2] if i>1 else l[i-1])
            if l[i]<s: up=False; s=ep; ep=l[i]; af=af0; flip[i]=-1
            elif h[i]>ep: ep=h[i]; af=min(af+af0,afm)
        else:
            s=max(s,h[i-1],h[i-2] if i>1 else h[i-1])
            if h[i]>s: up=True; s=ep; ep=h[i]; af=af0; flip[i]=1
            elif l[i]<ep: ep=l[i]; af=min(af+af0,afm)
        sar[i]=s
    add('Parabolic SAR переворот',flip==1,flip==-1)
    e200=ema(c,200)
    add('Parabolic SAR по тренду EMA200',(flip==1)&(c>e200),(flip==-1)&(c<e200))
    # 2 Aroon
    for p in(25,):
        au=S_(h).rolling(p+1).apply(lambda a:100*np.argmax(a)/p,raw=True).to_numpy(); ad=S_(l).rolling(p+1).apply(lambda a:100*np.argmin(a)/p,raw=True).to_numpy()
        add('Aroon кросс',cu(au,ad)&(au>70),cd(au,ad)&(ad>70))
    # 3 Vortex
    vp=S_(abs(h-sh(l))).rolling(14).sum().to_numpy(); vm=S_(abs(l-sh(h))).rolling(14).sum().to_numpy(); trs=S_(tr).rolling(14).sum().to_numpy()
    add('Vortex кросс',cu(vp/trs,vm/trs),cd(vp/trs,vm/trs))
    # 4 TRIX
    tx=ema(ema(ema(np.log(c),15),15),15); trx=np.diff(tx,prepend=np.nan)*1e4; sg=ema(np.nan_to_num(trx),9)
    add('TRIX кросс сигнала',cu(trx,sg),cd(trx,sg))
    # 5 Awesome Oscillator / Alligator
    md=(h+l)/2; ao=sma(md,5)-sma(md,34)
    add('Awesome Oscillator через ноль',cu(ao,0*ao),cd(ao,0*ao))
    add('AO блюдце',(ao>0)&(sh(ao,2)>sh(ao))&(ao>sh(ao)),(ao<0)&(sh(ao,2)<sh(ao))&(ao<sh(ao)))
    jaw=sh(rma(md,13),8); teeth=sh(rma(md,8),5); lips=sh(rma(md,5),3)
    al_up=(lips>teeth)&(teeth>jaw); al_dn=(lips<teeth)&(teeth<jaw)
    add('Аллигатор просыпается',al_up&~sh(al_up.astype(float)).astype(bool),al_dn&~sh(al_dn.astype(float)).astype(bool))
    # фракталы Билла Вильямса — пробой последнего фрактала
    fu=(h==S_(h).rolling(5,center=True).max().to_numpy()); fdn=(l==S_(l).rolling(5,center=True).min().to_numpy())
    lastfu=S_(np.where(sh(fu.astype(float),2)==1,sh(h,2),np.nan)).ffill().to_numpy(); lastfd=S_(np.where(sh(fdn.astype(float),2)==1,sh(l,2),np.nan)).ffill().to_numpy()
    add('Фрактал пробой + Аллигатор',(c>lastfu)&(pc<=sh(lastfu))&al_up,(c<lastfd)&(pc>=sh(lastfd))&al_dn)
    # 6 Hull MA разворот
    hl=2*wma(c,24)-wma(c,48); hull=wma(hl,7); hs=np.sign(np.diff(hull,prepend=np.nan))
    add('Hull MA разворот',(hs>0)&(sh(hs)<0),(hs<0)&(sh(hs)>0))
    # 7 Fisher Transform
    mx=S_(h).rolling(10).max().to_numpy(); mn=S_(l).rolling(10).min().to_numpy(); val=np.zeros(n); fi=np.zeros(n)
    x=2*((md-mn)/(mx-mn+1e-12)-0.5)
    for i in range(1,n):
        vv=0.66*(x[i] if not np.isnan(x[i]) else 0)+0.67*val[i-1]; vv=max(min(vv,0.999),-0.999); val[i]=vv
        fi[i]=0.5*np.log((1+vv)/(1-vv))+0.5*fi[i-1]
    add('Fisher разворот у краёв',cu(fi,sh(fi))&(sh(fi)<-1.5),cd(fi,sh(fi))&(sh(fi)>1.5))
    # 8 Chaikin Money Flow + тренд
    mfm=((c-l)-(h-c))/(h-l+1e-12); cmf=S_(mfm*v).rolling(20).sum().to_numpy()/(S_(v).rolling(20).sum().to_numpy()+1e-12)
    add('CMF через ноль по тренду',cu(cmf,0*cmf)&(c>e200),cd(cmf,0*cmf)&(c<e200))
    # 9 Elder: импульс (EMA13 и MACD-гист в одну сторону) после противоположного
    e13=ema(c,13); m=ema(c,12)-ema(c,26); mh=m-ema(m,9)
    gi=(e13>sh(e13))&(mh>sh(mh)); ri=(e13<sh(e13))&(mh<sh(mh))
    add('Elder Impulse смена цвета',gi&sh(ri.astype(float)).astype(bool),ri&sh(gi.astype(float)).astype(bool))
    # Elder triple screen: недельный тренд ~ EMA(26*24) на 1ч, откат стохастиком
    big=ema(c,26*5*24//5); st=100*(c-S_(l).rolling(14).min().to_numpy())/(S_(h).rolling(14).max().to_numpy()-S_(l).rolling(14).min().to_numpy()+1e-12)
    add('Elder Triple Screen',(big>sh(big,24))&cu(st,30+0*st),(big<sh(big,24))&cd(st,70+0*st))
    # 10 MTF: тренд 4ч (EMA50 на 4ч ≈ EMA200 на 1ч) + откат к EMA20 на 1ч
    e20=ema(c,20); e50=ema(c,50)
    add('MTF: откат к EMA20 по тренду 4ч',(c>e200)&(e50>e200)&(l<=e20)&(c>e20)&(c>o),(c<e200)&(e50<e200)&(h>=e20)&(c<e20)&(c<o))
    add('MTF: откат к EMA50 по тренду',(c>e200)&(e20>e50)&(l<=e50)&(c>e50),(c<e200)&(e20<e50)&(h>=e50)&(c<e50))
    # 11 Фибоначчи: откат 0.5-0.618 последнего свинга (48 баров)
    for W in(48,96):
        H=S_(h).rolling(W).max().to_numpy(); L=S_(l).rolling(W).min().to_numpy()
        ih=S_(h).rolling(W).apply(np.argmax,raw=True).to_numpy(); il=S_(l).rolling(W).apply(np.argmin,raw=True).to_numpy()
        upsw=il<ih; rng=H-L
        f5=H-0.5*rng; f6=H-0.618*rng; f5d=L+0.5*rng; f6d=L+0.618*rng
        add(f'Фибо 0.5–0.618 откат ({W}ч)',upsw&(l<=f5)&(l>=f6-0.1*rng)&(c>f6)&(c>o)&(rng/c>0.04),~upsw&(h>=f5d)&(h<=f6d+0.1*rng)&(c<f6d)&(c<o)&(rng/c>0.04))
    # 12 Азиатская сессия: пробой диапазона 0-7 UTC в Лондон/НЙ
    hr=pd.to_datetime(ts,unit='ms').hour.values; day=ts//86400000
    asia=(hr<7); ah=S_(np.where(asia,h,np.nan)).groupby(day).cummax().to_numpy(); al=S_(np.where(asia,l,np.nan)).groupby(day).cummin().to_numpy()
    ahh=S_(ah).groupby(day).ffill().to_numpy(); all_=S_(al).groupby(day).ffill().to_numpy()
    win=(hr>=7)&(hr<16)
    add('Пробой азиатского диапазона',win&(c>ahh)&(pc<=ahh),win&(c<all_)&(pc>=all_))
    add('Ложный пробой азиатского диапазона',win&(h>ahh)&(c<ahh)&(c<o) ,win&(l<all_)&(c>all_)&(c>o))
    add('Ложный пробой азиатского (зеркально)',win&(l<all_)&(c>all_)&(c>o),win&(h>ahh)&(c<ahh)&(c<o))
    # 13 Дневное открытие: возврат к открытию дня после ухода
    dop=S_(np.where(hr==0,o,np.nan)).ffill().to_numpy()
    add('Возврат к открытию дня',(pc<dop*0.985)&(c>pc)&(c>o)&(l<sh(l)),(pc>dop*1.015)&(c<pc)&(c<o)&(h>sh(h)))
    # 14 Inside bar / NR7 пробой
    ib=(h<sh(h))&(l>sh(l)); rg=h-l; nr7=rg==S_(rg).rolling(7).min().to_numpy()
    add('Пробой inside bar',sh(ib.astype(float)).astype(bool)&(c>sh(h)),sh(ib.astype(float)).astype(bool)&(c<sh(l)))
    add('Пробой NR7 по тренду',sh(nr7.astype(float)).astype(bool)&(c>sh(h))&(c>e200),sh(nr7.astype(float)).astype(bool)&(c<sh(l))&(c<e200))
    # 15 Три солдата / три вороны
    g3=(c>o)&(sh(c)>sh(o))&(sh(c,2)>sh(o,2))&(c>pc)&(pc>sh(c,2))
    r3=(c<o)&(sh(c)<sh(o))&(sh(c,2)<sh(o,2))&(c<pc)&(pc<sh(c,2))
    add('Три солдата / три вороны',g3,r3)
    add('Три вороны в аптренде → лонг / солдаты в даунтренде → шорт',r3&(c>e200),g3&(c<e200))
    # 16 Squeeze (TTM) направлением тренда 4ч
    bbw=S_(c).rolling(20).std().to_numpy()*2; kc=1.5*sma(tr,20); sq=bbw<kc; rel=sh(sq.astype(float)).astype(bool)&~sq
    add('TTM Squeeze выход по тренду',rel&(c>e50)&(e50>e200),rel&(c<e50)&(e50<e200))
    # 17 Z-score возврат с подтверждением RSI2 (Коннорс)
    d=np.diff(c,prepend=c[0]); g=rma(np.maximum(d,0),2); ls=rma(np.maximum(-d,0),2); rsi2=100-100/(1+g/(ls+1e-12))
    add('Коннорс RSI2 по тренду',(c>e200)&(rsi2<5),(c<e200)&(rsi2>95))
    add('Коннорс RSI2 против тренда',(c<e200)&(rsi2<3),(c>e200)&(rsi2>97))
    # 18 Chandelier exit переворот
    chl=S_(h).rolling(22).max().to_numpy()-3*atr; chs=S_(l).rolling(22).min().to_numpy()+3*atr
    dirc=np.zeros(n)
    for i in range(1,n):
        dirc[i]=1 if c[i]>sh(chs)[i] else (-1 if c[i]<sh(chl)[i] else dirc[i-1])
    add('Chandelier переворот',(dirc==1)&(sh(dirc)==-1),(dirc==-1)&(sh(dirc)==1))
    # 19 Pivot Points (классика) — отбой от S1/R1 с тенью
    dH=S_(h).groupby(day).max(); dL=S_(l).groupby(day).min(); dC=S_(c).groupby(day).last()
    P=(dH+dL+dC)/3; R1=(2*P-dL); S1=(2*P-dH)
    mp=lambda X:pd.Series(day).map(X.shift(1)).to_numpy()
    p_,r1,s1=mp(P),mp(R1),mp(S1)
    add('Отбой от дневного S1/R1',(l<=s1)&(c>s1)&(c>o),(h>=r1)&(c<r1)&(c<o))
    add('Пересечение дневного пивота P',cu(c,p_),cd(c,p_))
    # 20 Объём: OBV пробой своего максимума раньше цены
    obv=np.cumsum(np.sign(d)*v); oh=S_(obv).rolling(48).max().shift(1).to_numpy(); ol=S_(obv).rolling(48).min().shift(1).to_numpy()
    ch_=S_(c).rolling(48).max().shift(1).to_numpy(); cl_=S_(c).rolling(48).min().shift(1).to_numpy()
    add('OBV ведёт цену',(obv>oh)&(c<ch_),(obv<ol)&(c>cl_))
    return S
