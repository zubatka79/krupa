#include <math.h>
// v2: вход лимиткой (off: откат от закрытия сигнальной свечи, wait: сколько баров ждать) или по рынку (off<0); безубыток be_t/be_l; трейл tp<0.
int run4(int n,const double*o,const double*h,const double*l,const double*c,const signed char*sig,int a,int b,double sl,double tp,double trd,int maxhold,int cool,
        double off,int wait,double be_t,double be_l,double pen,double tpen,
        int*ei,int*xi,signed char*sd,double*pr,signed char*kind,int maxt){
  int nt=0,i=a; const double fe=0.00055+0.0005,fem=0.0002,fxs=0.00055+0.0005,fxt=0.0002;
  while(i<b-2&&nt<maxt){
    if(sig[i]==0){i++;continue;}
    int side=sig[i]; double e; int j0; double ecost;
    if(off<0){ e=o[i+1]; j0=i+1; ecost=fe; }
    else { double lim=c[i]*(1-off*side); int f=-1; int e1=i+1+wait<b?i+1+wait:b;
      for(int t=i+1;t<e1;t++){ if(side>0?l[t]<=lim*(1-pen):h[t]>=lim*(1+pen)){f=t;break;} }
      if(f<0){i++;continue;}
      e=lim; if(side>0&&o[f]<lim)e=o[f]; if(side<0&&o[f]>lim)e=o[f]; j0=f; ecost=fem; }
    double slp=e*(1-sl*side); int j=j0,res=0; double px=c[j0]; int end=j+maxhold<b?j+maxhold:b; int be=0;
    double act=(tp<0)?-tp:0, stp=slp,best=e; int trg=0; double tpp=(tp>0)?e*(1+tp*side):0;
    for(;j<end;j++){
      int s=side>0?l[j]<=stp:h[j]>=stp;
      if(s){px=stp;if(side>0&&o[j]<stp)px=o[j];if(side<0&&o[j]>stp)px=o[j];res=trg?3:(be?4:-1);break;}
      if(tp>0&&!(j==j0&&off>=0)){ int t=side>0?h[j]>=tpp*(1+tpen):l[j]<=tpp*(1-tpen); if(t){px=tpp;res=1;break;} }
      if(side>0){ if(h[j]>best)best=h[j]; if(be_t>0&&!be&&h[j]>=e*(1+be_t)){be=1; double ns=e*(1+be_l); if(ns>stp)stp=ns;}
        if(tp<0){ if(!trg&&h[j]>=e*(1+act))trg=1; if(trg){double ns=best*(1-trd),lk=e*(1+act-trd);if(ns<lk)ns=lk;if(ns>stp)stp=ns;} } }
      else { if(l[j]<best)best=l[j]; if(be_t>0&&!be&&l[j]<=e*(1-be_t)){be=1; double ns=e*(1-be_l); if(ns<stp)stp=ns;}
        if(tp<0){ if(!trg&&l[j]<=e*(1-act))trg=1; if(trg){double ns=best*(1+trd),lk=e*(1-act+trd);if(ns>lk)ns=lk;if(ns<stp)stp=ns;} } }
    }
    if(res==0){ j=end-1; px=c[j]; res=2; }
    double r=side>0?(px-e)/e:(e-px)/e; double cost=ecost+((res==1)?fxt:fxs);
    ei[nt]=j0;xi[nt]=j;sd[nt]=side;pr[nt]=(r-cost)*100.0;kind[nt]=res;nt++;
    i=j+1+cool; }
  return nt; }
