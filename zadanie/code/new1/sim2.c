#include <math.h>
// Одна монета по правилам бота: реинвестирование (маржа % от баланса, плечо), пауза после стопа, испытательный срок, дневной стоп.
// sig: +1 лонг, -1 шорт на баре i (вход по open i+1). out: n,wins,stops,pnl,maxdd%,grossw,grossl,final_eq
void run2(int n,const double*o,const double*h,const double*l,const double*c,const long long*ts,const signed char*sig,const signed char*gate,int a,int b,
 double sl,double tp,double start,double mpct,double lev,double cap,int coolb,int probn,int probwin,int probpause,double dlim,double*out){
  double eq=start,peak=start,mdd=0,gw=0,gl=0;int nt=0,wins=0,stops=0;
  const double fe=0.00055+0.0005, fxs=0.00055+0.0005, fxt=0.0002;
  long long curday=-1; double dayeq=start; int halted=0;
  int cool_until=-1,prob_until=-1,cd_until=-1; int hist[8]; int nh=0; if(probn>8)probn=8;
  int i=a;
  while(i<b-1){
    long long dd_=ts[i]/86400000LL; if(dd_!=curday){curday=dd_;dayeq=eq;halted=0;}
    if(sig[i]==0){i++;continue;}
    if((sig[i]>0&&!(gate[i]&1))||(sig[i]<0&&!(gate[i]&2))){i++;continue;}
    if(halted||i<cool_until||i<prob_until||i<cd_until){i++;continue;}
    if(eq<50){break;}
    double margin=eq*mpct; double capx=cap; if(gate[i]&4){margin*=0.55;capx=2500.0;} if(margin>capx)margin=capx; if(margin<10){i++;continue;}
    double notional=margin*lev;
    int side=sig[i]; double e=o[i+1]; double slp,tpp;
    if(side>0){slp=e*(1-sl);tpp=e*(1+tp);}else{slp=e*(1+sl);tpp=e*(1-tp);}
    int j=i+1,res=0; double px=0;
    if(tp>=0){
    for(;j<b;j++){
      long long dj=ts[j]/86400000LL; if(dj!=curday){curday=dj;dayeq=eq;halted=0;}
      int sh,th;
      if(side>0){sh=l[j]<=slp;th=h[j]>=tpp;}else{sh=h[j]>=slp;th=l[j]<=tpp;}
      if(sh){res=-1;px=slp; if(side>0&&o[j]<slp)px=o[j]; if(side<0&&o[j]>slp)px=o[j]; break;}
      if(th){res=1;px=tpp;break;}
    }
    } else {
      double act=-tp, dd2=0.005, stp=slp, best=e; int trg=0;
      for(;j<b;j++){
        long long dj=ts[j]/86400000LL; if(dj!=curday){curday=dj;dayeq=eq;halted=0;}
        int sh=side>0?(l[j]<=stp):(h[j]>=stp);
        if(sh){px=stp; if(side>0&&o[j]<stp)px=o[j]; if(side<0&&o[j]>stp)px=o[j]; res=trg?3:-1; break;}
        if(side>0){
          if(h[j]>best)best=h[j];
          if(!trg&&h[j]>=e*(1+act))trg=1;
          if(trg){double ns=best*(1-dd2),lk=e*(1+act-dd2); if(ns<lk)ns=lk; if(ns>stp)stp=ns; }
        } else {
          if(l[j]<best)best=l[j];
          if(!trg&&l[j]<=e*(1-act))trg=1;
          if(trg){double ns=best*(1+dd2),lk=e*(1-act+dd2); if(ns>lk)ns=lk; if(ns<stp)stp=ns; }
        }
      }
    }
    if(res==0){j=b-1;px=c[j];res=(side>0?px>e:px<e)?2:-2;}
    double r=side>0?(px-e)/e:(e-px)/e;
    double cost=fe+(res==1?fxt:fxs);
    double pnl=notional*(r-cost);
    nt++; if(pnl>0){wins++;gw+=pnl;}else{gl+=-pnl;} if(res==-1)stops++;
    eq+=pnl; if(eq>peak)peak=eq; double dd=(peak-eq)/peak; if(dd>mdd)mdd=dd;
    cd_until=j+2;
    if(res==-1){
      cool_until=j+coolb;
      int k=0; for(int q=0;q<nh;q++) if(j-hist[q]<=probwin) hist[k++]=hist[q]; nh=k;
      hist[nh++]=j; if(nh>=probn){prob_until=j+probpause;nh=0;}
    }
    if(dlim>0 && dayeq>0 && (eq-dayeq)/dayeq*100.0<=-dlim) halted=1;
    i=j+1;
  }
  out[0]=nt;out[1]=wins;out[2]=stops;out[3]=eq-start;out[4]=mdd*100;out[5]=gw;out[6]=gl;out[7]=eq;
}

// касания уровня: для каждого бара i — экстремум за окно [i-M, i-9], число различных касаний (расстояние между касаниями >= gap баров)
void touches(int n,const double*h,const double*l,int M,double tol,int gap,double*rmax,double*rmin,int*cr,int*cs){
  for(int i=0;i<n;i++){
    rmax[i]=0;rmin[i]=0;cr[i]=0;cs[i]=0;
    if(i<M+9)continue;
    double mx=-1e300,mn=1e300;
    for(int j=i-M;j<=i-9;j++){if(h[j]>mx)mx=h[j]; if(l[j]<mn)mn=l[j];}
    int c1=0,c2=0,l1=-1000000,l2=-1000000;
    for(int j=i-M;j<=i-9;j++){
      if(h[j]>=mx*(1-tol)&&j-l1>=gap){c1++;l1=j;}
      if(l[j]<=mn*(1+tol)&&j-l2>=gap){c2++;l2=j;}
    }
    rmax[i]=mx;rmin[i]=mn;cr[i]=c1;cs[i]=c2;
  }
}
