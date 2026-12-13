import numpy as np,pandas as pd
S_=pd.Series
def ema_(x,n): return S_(x).ewm(span=n,adjust=False).mean().to_numpy()
def piv(x,k,kind):
    s=S_(x); r=s.rolling(2*k+1,center=True); return ((s==r.max()) if kind=='h' else (s==r.min())).to_numpy()
def divs(o,h,l,c,v,k=5):
    n=len(c); S={}
    def add(nm,lg,sh): S[(nm,'LONG')]=np.nan_to_num(lg).astype(bool); S[(nm,'SHORT')]=np.nan_to_num(sh).astype(bool)
    d=np.diff(c,prepend=c[0]); g=S_(np.maximum(d,0)).ewm(alpha=1/14,adjust=False).mean().to_numpy(); ls=S_(np.maximum(-d,0)).ewm(alpha=1/14,adjust=False).mean().to_numpy(); rsi=100-100/(1+g/(ls+1e-12))
    m=ema_(c,12)-ema_(c,26); mh=m-ema_(m,9)
    rr=S_(rsi); st=((rr-rr.rolling(14).min())/(rr.rolling(14).max()-rr.rolling(14).min()+1e-12)).rolling(3).mean().to_numpy()*100
    ap=(h+l+c)/3; sm=S_(ap).rolling(20).mean(); md=S_(ap).rolling(20).apply(lambda x:np.abs(x-x.mean()).mean(),raw=True); cci=((S_(ap)-sm)/(0.015*md+1e-12)).to_numpy()
    obv=np.cumsum(np.sign(d)*v)
    for iname,ind in(('RSI',rsi),('MACD-гистограмма',mh),('Стохастик',st),('CCI',cci),('OBV',obv)):
        ph=piv(h,k,'h'); pl=piv(l,k,'l'); ind=np.nan_to_num(ind)
        lg=np.zeros(n,bool); sh=np.zeros(n,bool); lg_h=np.zeros(n,bool); sh_h=np.zeros(n,bool)
        lows=[];highs=[]
        for i in range(n):
            j=i-k
            if j>=0 and pl[j]:
                if lows:
                    a=lows[-1]
                    if 5<=j-a<=80:
                        if l[j]<l[a] and ind[j]>ind[a]: lg[i]=True      # обычная бычья: цена ниже, индикатор выше
                        if l[j]>l[a] and ind[j]<ind[a]: lg_h[i]=True    # скрытая бычья
                lows.append(j)
            if j>=0 and ph[j]:
                if highs:
                    a=highs[-1]
                    if 5<=j-a<=80:
                        if h[j]>h[a] and ind[j]<ind[a]: sh[i]=True
                        if h[j]<h[a] and ind[j]>ind[a]: sh_h[i]=True
                highs.append(j)
        add(f'Дивергенция {iname} (обычная)',lg,sh); add(f'Дивергенция {iname} (скрытая)',lg_h,sh_h)
    # свечные разворотные
    rng=h-l+1e-12; body=abs(c-o); up=h-np.maximum(o,c); lo=np.minimum(o,c)-l; po,pcl=np.roll(o,1),np.roll(c,1)
    add('Поглощение',(c>o)&(pcl<po)&(c>=po)&(o<=pcl),(c<o)&(pcl>po)&(c<=po)&(o>=pcl))
    add('Пин-бар / молот',(lo>2*body)&(up<body+0.2*rng)&(lo>0.6*rng),(up>2*body)&(lo<body+0.2*rng)&(up>0.6*rng))
    p2o,p2c=np.roll(o,2),np.roll(c,2)
    add('Утренняя/вечерняя звезда',(p2c<p2o)&(abs(pcl-po)<0.3*abs(p2c-p2o))&(c>o)&(c>(p2o+p2c)/2),(p2c>p2o)&(abs(pcl-po)<0.3*abs(p2c-p2o))&(c<o)&(c<(p2o+p2c)/2))
    ll=S_(l).rolling(20).min().shift(1).to_numpy(); hh=S_(h).rolling(20).max().shift(1).to_numpy()
    add('Свеча-разворот после сметания 20-бар. экстремума',(l<ll)&(c>ll)&(c>o),(h>hh)&(c<hh)&(c<o))
    return S
