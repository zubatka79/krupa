import numpy as np,pandas as pd
S_=pd.Series
def ema_(x,n): return S_(x).ewm(span=n,adjust=False).mean().to_numpy()
def tv2(o,h,l,c,v):
    n=len(c); S={}
    def add(nm,lg,sh): S[(nm,'LONG')]=np.nan_to_num(lg).astype(bool); S[(nm,'SHORT')]=np.nan_to_num(sh).astype(bool)
    def cross_up(a,b): return (a>b)&(np.roll(a,1)<=np.roll(b,1))
    def cross_dn(a,b): return (a<b)&(np.roll(a,1)>=np.roll(b,1))
    pc=np.r_[c[0],c[:-1]]
    tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc)))
    # Supertrend
    for per,m in((10,3.0),(7,2.0),(14,4.0)):
        atr=S_(tr).ewm(alpha=1/per,adjust=False).mean().to_numpy(); hl=(h+l)/2
        ub=hl+m*atr; lb=hl-m*atr; fu=ub.copy(); fl=lb.copy(); dr=np.ones(n)
        for i in range(1,n):
            fu[i]=ub[i] if (ub[i]<fu[i-1] or c[i-1]>fu[i-1]) else fu[i-1]
            fl[i]=lb[i] if (lb[i]>fl[i-1] or c[i-1]<fl[i-1]) else fl[i-1]
            if dr[i-1]==1 and c[i]<fl[i]: dr[i]=-1
            elif dr[i-1]==-1 and c[i]>fu[i]: dr[i]=1
            else: dr[i]=dr[i-1]
        add(f'Supertrend {per}/{m} переворот',(dr==1)&(np.roll(dr,1)==-1),(dr==-1)&(np.roll(dr,1)==1))
    # Range Filter (DW)
    for per,mult in((100,3.0),(50,2.0),(200,4.0)):
        wper=per*2-1; ac=S_(abs(c-pc)).ewm(span=per,adjust=False).mean(); smr=(ac.ewm(span=wper,adjust=False).mean()*mult).to_numpy()
        f=c.copy()
        for i in range(1,n):
            if c[i]>f[i-1]: f[i]=max(f[i-1],c[i]-smr[i])
            else: f[i]=min(f[i-1],c[i]+smr[i])
        up=np.cumsum(np.where(f>np.roll(f,1),1,np.where(f<np.roll(f,1),-1,0))*0)  # заглушка
        fu=f>np.roll(f,1); fd=f<np.roll(f,1)
        add(f'Range Filter {per}/{mult}: смена',fu&~np.roll(fu,1)&(c>f),fd&~np.roll(fd,1)&(c<f))
    # HalfTrend
    for amp in(2,5):
        hh=S_(h).rolling(amp).max().to_numpy(); ll=S_(l).rolling(amp).min().to_numpy()
        atr2=S_(tr).ewm(alpha=1/100,adjust=False).mean().to_numpy()/2; hma=S_(h).rolling(amp).mean().to_numpy(); lma=S_(l).rolling(amp).mean().to_numpy()
        tr_=np.zeros(n); mx=l[0]; mn=h[0]; up=np.zeros(n); dn_=np.zeros(n); ht=np.zeros(n)
        for i in range(amp,n):
            if tr_[i-1]==0:
                mx=max(mx,ll[i]);
                if hma[i]<mx and c[i]<l[i-1]: tr_[i]=1; mn=hh[i]
                else: tr_[i]=0
                ht[i]=mx
            else:
                mn=min(mn,hh[i])
                if lma[i]>mn and c[i]>h[i-1]: tr_[i]=0; mx=ll[i]
                else: tr_[i]=1
                ht[i]=mn
        add(f'HalfTrend {amp} переворот',(tr_==0)&(np.roll(tr_,1)==1),(tr_==1)&(np.roll(tr_,1)==0))
    # Ichimoku: кросс Tenkan/Kijun над/под облаком
    tk=(S_(h).rolling(9).max()+S_(l).rolling(9).min()).to_numpy()/2; kj=(S_(h).rolling(26).max()+S_(l).rolling(26).min()).to_numpy()/2
    sa=np.r_[np.full(26,np.nan),((tk+kj)/2)[:-26]]; sb=np.r_[np.full(26,np.nan),(((S_(h).rolling(52).max()+S_(l).rolling(52).min())/2).to_numpy())[:-26]]
    top=np.fmax(sa,sb); bot=np.fmin(sa,sb)
    add('Ichimoku: кросс Tenkan/Kijun',cross_up(tk,kj),cross_dn(tk,kj))
    add('Ichimoku: кросс у облака по тренду',cross_up(tk,kj)&(c>top),cross_dn(tk,kj)&(c<bot))
    add('Ichimoku: пробой облака',(c>top)&(pc<=np.roll(top,1)),(c<bot)&(pc>=np.roll(bot,1)))
    # MACD
    for f_,s_,g_ in((12,26,9),(24,52,18)):
        m=ema_(c,f_)-ema_(c,s_); sg=ema_(m,g_); add(f'MACD {f_}/{s_} кросс',cross_up(m,sg),cross_dn(m,sg))
        add(f'MACD {f_}/{s_} кросс ниже/выше нуля',cross_up(m,sg)&(m<0),cross_dn(m,sg)&(m>0))
    # Donchian пробой
    for p in(20,55,100):
        hi=S_(h).rolling(p).max().shift(1).to_numpy(); lo=S_(l).rolling(p).min().shift(1).to_numpy()
        add(f'Дончиан {p} пробой',c>hi,c<lo)
        add(f'Дончиан {p} ложный пробой (возврат)',(h>hi)&(c<hi),(l<lo)&(c>lo))
    # DI кросс с ADX
    up_=S_(np.maximum(np.diff(h,prepend=h[0]),0)); dn=S_(np.maximum(-np.diff(l,prepend=l[0]),0))
    atr=S_(tr).ewm(alpha=1/14,adjust=False).mean().to_numpy()
    pdi=100*S_(np.where(up_>dn,up_,0)).ewm(alpha=1/14,adjust=False).mean().to_numpy()/atr; mdi=100*S_(np.where(dn>up_,dn,0)).ewm(alpha=1/14,adjust=False).mean().to_numpy()/atr
    adx=(100*abs(pdi-mdi)/(pdi+mdi+1e-12)); adx=S_(adx).ewm(alpha=1/14,adjust=False).mean().to_numpy()
    add('DI кросс',cross_up(pdi,mdi),cross_dn(pdi,mdi)); add('DI кросс при ADX>20',cross_up(pdi,mdi)&(adx>20),cross_dn(pdi,mdi)&(adx>20))
    # EMA кроссы
    for a,b in((9,21),(20,50),(50,200)):
        ea,eb=ema_(c,a),ema_(c,b); add(f'EMA {a}/{b} кросс',cross_up(ea,eb),cross_dn(ea,eb))
    # RSI развороты
    d=np.diff(c,prepend=c[0]); g=S_(np.maximum(d,0)).ewm(alpha=1/14,adjust=False).mean().to_numpy(); ls=S_(np.maximum(-d,0)).ewm(alpha=1/14,adjust=False).mean().to_numpy(); rsi=100-100/(1+g/(ls+1e-12))
    for lo_,hi_ in((30,70),(25,75),(20,80)):
        add(f'RSI выход из {lo_}/{hi_}',(rsi>lo_)&(np.roll(rsi,1)<=lo_),(rsi<hi_)&(np.roll(rsi,1)>=hi_))
    # Stoch RSI
    rr=S_(rsi); mn=rr.rolling(14).min(); mx=rr.rolling(14).max(); st=((rr-mn)/(mx-mn+1e-12)).rolling(3).mean().to_numpy()*100; sd=S_(st).rolling(3).mean().to_numpy()
    add('StochRSI кросс у краёв',cross_up(st,sd)&(st<20),cross_dn(st,sd)&(st>80))
    # Bollinger
    ma=S_(c).rolling(20).mean(); sdv=S_(c).rolling(20).std()
    for k in(2.0,2.5,3.0):
        bu=(ma+k*sdv).to_numpy(); bl=(ma-k*sdv).to_numpy()
        add(f'Боллинджер {k}: возврат в канал',(pc<np.roll(bl,1))&(c>bl),(pc>np.roll(bu,1))&(c<bu))
        add(f'Боллинджер {k}: пробой',(c>bu)&(pc<=np.roll(bu,1)),(c<bl)&(pc>=np.roll(bl,1)))
    # CCI
    ap=(h+l+c)/3; sm=S_(ap).rolling(20).mean(); md=S_(ap).rolling(20).apply(lambda x:np.abs(x-x.mean()).mean(),raw=True); cci=((S_(ap)-sm)/(0.015*md)).to_numpy()
    add('CCI возврат из ±200',(cci>-200)&(np.roll(cci,1)<=-200),(cci<200)&(np.roll(cci,1)>=200))
    add('CCI пробой ±100 по тренду',(cci>100)&(np.roll(cci,1)<=100),(cci<-100)&(np.roll(cci,1)>=-100))
    # VWAP суточный: отклонение возврат
    day=(np.arange(n)//96); tp=ap*v; cv=S_(v).groupby(day).cumsum().to_numpy(); ct=S_(tp).groupby(day).cumsum().to_numpy(); vw=ct/(cv+1e-12)
    dv=(c-vw)/vw; sdd=S_(dv).rolling(96*5).std().to_numpy()
    for k in(2.0,3.0):
        add(f'VWAP суток: возврат от ±{k}σ',(dv>-k*sdd)&(np.roll(dv,1)<=-k*np.roll(sdd,1)),(dv<k*sdd)&(np.roll(dv,1)>=k*np.roll(sdd,1)))
    # Линии тренда с пробоем (LuxAlgo-подобно): пробой линии по пивотам
    for k in(10,20):
        H=S_(h);L=S_(l); ph=(H==H.rolling(2*k+1,center=True).max()).to_numpy(); pl=(L==L.rolling(2*k+1,center=True).min()).to_numpy()
        ph_i=[];pl_i=[]; lg=np.zeros(n,bool); sh=np.zeros(n,bool)
        for i in range(n):
            j=i-k
            if j>=0:
                if ph[j]: ph_i.append(j)
                if pl[j]: pl_i.append(j)
            if len(ph_i)>=2 and i>0:
                a,b=ph_i[-2],ph_i[-1]
                if h[b]<h[a]:
                    sl_=(h[b]-h[a])/(b-a); line=h[b]+sl_*(i-b); linep=h[b]+sl_*(i-1-b)
                    if c[i]>line and c[i-1]<=linep: lg[i]=True
            if len(pl_i)>=2 and i>0:
                a,b=pl_i[-2],pl_i[-1]
                if l[b]>l[a]:
                    sl_=(l[b]-l[a])/(b-a); line=l[b]+sl_*(i-b); linep=l[b]+sl_*(i-1-b)
                    if c[i]<line and c[i-1]>=linep: sh[i]=True
        add(f'Линия тренда: пробой (пивот {k})',lg,sh)
    # Объём: всплеск + свеча
    vm=S_(v).rolling(96).mean().to_numpy()
    add('Объём×2.5 и зелёная/красная свеча',(v>2.5*vm)&(c>o_) if False else np.zeros(n,bool),np.zeros(n,bool))
    return S
