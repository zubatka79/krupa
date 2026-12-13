import numpy as np,pandas as pd
S_=pd.Series
def piv(x,k,kind):
    s=S_(x); r=s.rolling(2*k+1,center=True); return ((s==r.max()) if kind=='h' else (s==r.min())).to_numpy()
def patterns(o,h,l,c,ks=(6,12)):
    n=len(c); S={}
    def put(nm,lg,sh): S[(nm,'LONG')]=lg; S[(nm,'SHORT')]=sh
    for k in ks:
        ph=piv(h,k,'h'); pl=piv(l,k,'l'); H=[];L=[]
        dt=np.zeros(n,bool);db=np.zeros(n,bool);hs=np.zeros(n,bool);ihs=np.zeros(n,bool)
        tri_u=np.zeros(n,bool);tri_d=np.zeros(n,bool);wd=np.zeros(n,bool);wu=np.zeros(n,bool);asc_u=np.zeros(n,bool);des_d=np.zeros(n,bool)
        trig_dt=trig_db=trig_hs=trig_ihs=-1
        for i in range(1,n):
            j=i-k
            if j>=0:
                if ph[j]: H.append(j)
                if pl[j]: L.append(j)
            # двойная вершина
            if len(H)>=2:
                a,b=H[-2],H[-1]
                if 6<=b-a<=150 and abs(h[b]-h[a])/h[a]<0.004 and i-b<=80 and trig_dt!=b:
                    tr=l[a:b+1].min()
                    if c[i]<tr and c[i-1]>=tr: dt[i]=True; trig_dt=b
            if len(L)>=2:
                a,b=L[-2],L[-1]
                if 6<=b-a<=150 and abs(l[b]-l[a])/l[a]<0.004 and i-b<=80 and trig_db!=b:
                    pk=h[a:b+1].max()
                    if c[i]>pk and c[i-1]<=pk: db[i]=True; trig_db=b
            # голова и плечи
            if len(H)>=3:
                a,b,d=H[-3],H[-2],H[-1]
                if h[b]>h[a]*1.003 and h[b]>h[d]*1.003 and abs(h[a]-h[d])/h[a]<0.012 and d-a<=250 and i-d<=80 and trig_hs!=d:
                    nk=min(l[a:b+1].min(),l[b:d+1].min())
                    if c[i]<nk and c[i-1]>=nk: hs[i]=True; trig_hs=d
            if len(L)>=3:
                a,b,d=L[-3],L[-2],L[-1]
                if l[b]<l[a]*0.997 and l[b]<l[d]*0.997 and abs(l[a]-l[d])/l[a]<0.012 and d-a<=250 and i-d<=80 and trig_ihs!=d:
                    nk=max(h[a:b+1].max(),h[b:d+1].max())
                    if c[i]>nk and c[i-1]<=nk: ihs[i]=True; trig_ihs=d
            # треугольники / клинья по 3 пивотам
            if len(H)>=3 and len(L)>=3:
                H3=H[-3:];L3=L[-3:]
                if H3[-1]-H3[0]<=250 and L3[-1]-L3[0]<=250:
                    hh=h[H3];ll=l[L3]
                    dn=hh[0]>hh[1]>hh[2]; upH=hh[0]<hh[1]<hh[2]; flatH=abs(hh[0]-hh[2])/hh[0]<0.004
                    up=ll[0]<ll[1]<ll[2]; dnL=ll[0]>ll[1]>ll[2]; flatL=abs(ll[0]-ll[2])/ll[0]<0.004
                    def line(P,v,i_): 
                        sl=(v[2]-v[0])/(P[2]-P[0]); return v[2]+sl*(i_-P[2])
                    if i-max(H3[-1],L3[-1])<=60:
                        up_l=line(H3,hh,i); up_lp=line(H3,hh,i-1); lo_l=line(L3,ll,i); lo_lp=line(L3,ll,i-1)
                        if dn and up: # симметричный
                            if c[i]>up_l and c[i-1]<=up_lp: tri_u[i]=True
                            if c[i]<lo_l and c[i-1]>=lo_lp: tri_d[i]=True
                        if flatH and up and c[i]>hh[2] and c[i-1]<=hh[2]: asc_u[i]=True
                        if flatL and dn and c[i]<ll[2] and c[i-1]>=ll[2]: des_d[i]=True
                        if upH and up and hh[2]-hh[0]<ll[2]-ll[0] and c[i]<lo_l and c[i-1]>=lo_lp: wd[i]=True   # растущий клин вниз
                        if dn and dnL and hh[0]-hh[2]>ll[0]-ll[2] and c[i]>up_l and c[i-1]<=up_lp: wu[i]=True # падающий клин вверх
        put(f'Двойная вершина/дно (пивот {k})',db,dt); put(f'Голова-плечи / перевёрнутые (пивот {k})',ihs,hs)
        put(f'Треугольник: пробой (пивот {k})',tri_u,tri_d); put(f'Восходящий/нисходящий треугольник (пивот {k})',asc_u,des_d); put(f'Клин: растущий вниз / падающий вверх (пивот {k})',wu,wd)
    # флаги
    for imp,L_ in((0.015,10),(0.02,16),(0.03,24)):
        W=16; fl=np.zeros(n,bool); fs=np.zeros(n,bool)
        hi=S_(h).rolling(L_).max().shift(1).to_numpy(); lo=S_(l).rolling(L_).min().shift(1).to_numpy()
        cw=np.r_[np.full(L_,np.nan),c[:-L_]]; cw2=np.r_[np.full(L_+W,np.nan),c[:-(L_+W)]]
        move=(cw-cw2)/cw2; rng=(hi-lo)/cw
        okc=(rng<0.45*abs(move))
        fl=(move>imp)&okc&(c>hi)&(np.roll(c,1)<=np.roll(hi,1)); fs=(move<-imp)&okc&(c<lo)&(np.roll(c,1)>=np.roll(lo,1))
        put(f'Флаг после импульса {imp*100:.1f}%/{L_} баров',np.nan_to_num(fl).astype(bool),np.nan_to_num(fs).astype(bool))
    return S
