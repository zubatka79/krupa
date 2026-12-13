#include <math.h>
// Голый симулятор: один сигнал -> одна позиция, вход по open следующей свечи, без фильтров бота.
// sig[i]: +1 лонг, -1 шорт. sl,tp в долях; tp<0 => трейл: активация |tp|, дистанция trd. maxhold баров. 
// Издержки: вход taker 0.055%+проскальзывание 0.05%; тейк maker 0.02%; стоп taker 0.055%+0.05%; трейл как стоп. Возврат: список сделок.
int run(int n,const double*o,const double*h,const double*l,const double*c,const signed char*sig,int a,int b,double sl,double tp,double trd,int maxhold,int cool,
        int*ei,int*xi,signed char*sd,double*pr,signed char*kind,int maxt){
  int nt=0,i=a; const double fe=0.00055+0.0005,fxs=0.00055+0.0005,fxt=0.0002;
  while(i<b-1&&nt<maxt){
    if(sig[i]==0){i++;continue;}
    int side=sig[i]; double e=o[i+1]; double slp=e*(1-sl*side); int j=i+1,res=0; double px=c[i+1];
    int end=j+maxhold<b?j+maxhold:b;
    if(tp>0){ double tpp=e*(1+tp*side);
      for(;j<end;j++){ int s=side>0?l[j]<=slp:h[j]>=slp; int t=side>0?h[j]>=tpp:l[j]<=tpp;
        if(s){px=slp;if(side>0&&o[j]<slp)px=o[j];if(side<0&&o[j]>slp)px=o[j];res=-1;break;}
        if(t){px=tpp;res=1;break;} } }
    else { double act=-tp,stp=slp,best=e;int trg=0;
      for(;j<end;j++){ int s=side>0?l[j]<=stp:h[j]>=stp;
        if(s){px=stp;if(side>0&&o[j]<stp)px=o[j];if(side<0&&o[j]>stp)px=o[j];res=trg?3:-1;break;}
        if(side>0){ if(h[j]>best)best=h[j]; if(!trg&&h[j]>=e*(1+act))trg=1; if(trg){double ns=best*(1-trd),lk=e*(1+act-trd);if(ns<lk)ns=lk;if(ns>stp)stp=ns;} }
        else { if(l[j]<best)best=l[j]; if(!trg&&l[j]<=e*(1-act))trg=1; if(trg){double ns=best*(1+trd),lk=e*(1-act+trd);if(ns>lk)ns=lk;if(ns<stp)stp=ns;} } } }
    if(res==0){ j=end-1; px=c[j]; res=2; }
    double r=side>0?(px-e)/e:(e-px)/e; double cost=fe+((res==1)?fxt:fxs);
    ei[nt]=i+1;xi[nt]=j;sd[nt]=side;pr[nt]=(r-cost)*100.0;kind[nt]=res;nt++;
    i=j+1+cool; }
  return nt; }
