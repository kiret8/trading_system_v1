#property strict

// V33.20 FULL NATIVE STRATEGY/LIFECYCLE ENGINE
//
// This file is the native counterpart of the Python V33.20 orchestrator for
// the three enabled EA strategies:
//   1) David Paul reverse divergence
//   2) Price Action
//   3) Trendline Break
//
// The engine is stateful. It never asks "what is the latest setup?"; it keeps
// every causal origin alive until its exact confirmation/trigger window expires.
//
// Python feature layers used by these strategies are reproduced here from their
// source rules: OHLC price-action flags, 3/3 confirmed structure, 3-touch
// trendlines with 0.15% tolerance, H1 supply/demand zones, SMC event primitives,
// stochastic 14/3/3 and EMA89. Fundamentals remain soft context; scheduled
// USD high-impact news is the hard entry/exit gate.

struct V33PendingSetup
{
   string   strategy;
   string   direction;
   string   setup_tf;
   datetime origin_time;
   datetime confirmation_time;
   double   stop_price;
   int      touches;
   int      stage;          // 0 origin, 1 confirmed / waiting M5
   int      confirmation_bars;
   int      trigger_bars;
};

struct V33XZone
{
   datetime created_at;
   string   zone_type;
   double   proximal;
   double   distal;
};

struct V33XLine
{
   bool     valid;
   datetime start_time;
   datetime end_time;
   double   slope;
   double   intercept;
   int      touches;
   double   strength;
};

struct V33XTFState
{
   datetime active_high_time;
   double   active_high_price;
   bool     broken_high;
   datetime active_low_time;
   double   active_low_price;
   bool     broken_low;
   string   trend;

   datetime sweep_high_time;
   double   sweep_high_price;
   datetime sweep_low_time;
   double   sweep_low_price;

   V33XLine resistance_line;
   V33XLine support_line;
   datetime prev_res_start;
   datetime prev_res_end;
   datetime prev_sup_start;
   datetime prev_sup_end;
   double   prev_res_value;
   double   prev_sup_value;
   bool     prev_res_valid;
   bool     prev_sup_valid;

   datetime last_bar_time;
};

V33PendingSetup g_v33_pending[];
V33XZone        g_v33_zones_h1[];
V33XTFState     g_v33_state_m15;
V33XTFState     g_v33_state_m5;
V33XTFState     g_v33_state_h1;
V33XTFState     g_v33_state_h4;

datetime g_v33_last_d1=0;
datetime g_v33_last_h4=0;
datetime g_v33_last_h1=0;
datetime g_v33_last_m15=0;
datetime g_v33_last_m5=0;
bool     g_v33_engine_initialized=false;

datetime g_v33_pa_last_bull_rejection=0;
datetime g_v33_pa_last_bear_rejection=0;
datetime g_v33_pa_last_bull_outside=0;
datetime g_v33_pa_last_bear_outside=0;
datetime g_v33_pa_last_bull_engulf=0;
datetime g_v33_pa_last_bear_engulf=0;
datetime g_v33_pa_last_bull_pinbar=0;
datetime g_v33_pa_last_bear_pinbar=0;
datetime g_v33_pa_last_bull_inside_break=0;
datetime g_v33_pa_last_bear_inside_break=0;
datetime g_v33_pa_last_bull_break_retest=0;
datetime g_v33_pa_last_bear_break_retest=0;

// ---------- Generic array/time helpers ----------

int V33XFindIndexByTime(const MqlRates &rates[],int count,datetime ts)
{
   for(int i=0;i<count;i++)
   {
      if(rates[i].time==ts)
         return i;
   }
   return -1;
}

bool V33XIsUniquePivotHigh(const MqlRates &rates[],int count,int i,int left=3,int right=3)
{
   if(i<left || i+right>=count)
      return false;
   double v=rates[i].high;
   int equal_count=0;
   for(int k=-left;k<=right;k++)
   {
      if(rates[i+k].high>v)
         return false;
      if(rates[i+k].high==v)
         equal_count++;
   }
   return equal_count==1;
}

bool V33XIsUniquePivotLow(const MqlRates &rates[],int count,int i,int left=3,int right=3)
{
   if(i<left || i+right>=count)
      return false;
   double v=rates[i].low;
   int equal_count=0;
   for(int k=-left;k<=right;k++)
   {
      if(rates[i+k].low<v)
         return false;
      if(rates[i+k].low==v)
         equal_count++;
   }
   return equal_count==1;
}

bool V33XIsDPHigh(const MqlRates &rates[],int count,int i)
{
   return V33IsPivotHigh(rates,count,i,2,2);
}

bool V33XIsDPLow(const MqlRates &rates[],int count,int i)
{
   return V33IsPivotLow(rates,count,i,2,2);
}

void V33XResetLine(V33XLine &line)
{
   line.valid=false;
   line.start_time=0;
   line.end_time=0;
   line.slope=0.0;
   line.intercept=0.0;
   line.touches=0;
   line.strength=0.0;
}

void V33XResetTFState(V33XTFState &s)
{
   s.active_high_time=0;
   s.active_high_price=0.0;
   s.broken_high=false;
   s.active_low_time=0;
   s.active_low_price=0.0;
   s.broken_low=false;
   s.trend="";
   s.sweep_high_time=0;
   s.sweep_high_price=0.0;
   s.sweep_low_time=0;
   s.sweep_low_price=0.0;
   V33XResetLine(s.resistance_line);
   V33XResetLine(s.support_line);
   s.prev_res_start=0;
   s.prev_res_end=0;
   s.prev_sup_start=0;
   s.prev_sup_end=0;
   s.prev_res_value=0.0;
   s.prev_sup_value=0.0;
   s.prev_res_valid=false;
   s.prev_sup_valid=false;
   s.last_bar_time=0;
}

void V33XAddPivot(datetime &times[],double &prices[],int &n,datetime t,double price)
{
   if(t<=0)
      return;
   for(int i=0;i<n;i++)
      if(times[i]==t)
         return;

   if(n>=30)
   {
      for(int i=1;i<n;i++)
      {
         times[i-1]=times[i];
         prices[i-1]=prices[i];
      }
      n=29;
   }
   ArrayResize(times,n+1);
   ArrayResize(prices,n+1);
   times[n]=t;
   prices[n]=price;
   n++;
}

void V33XPushRecentPivot(datetime &times[],double &prices[],int &n,datetime t,double price)
{
   V33XAddPivot(times,prices,n,t,price);
}

// ---------- Exact Python trendline selector ----------

bool V33XBestLine(
   const MqlRates &rates[],int count,int current_i,
   const datetime &pivot_times[],const double &pivot_prices[],int n,
   V33XLine &out
)
{
   V33XResetLine(out);
   if(n<2 || current_i<0 || current_i>=count)
      return false;

   double best_strength=-DBL_MAX;
   datetime best_start=0,best_end=0;
   double best_slope=0.0,best_intercept=0.0;
   int best_touches=0;

   for(int a=0;a<n-1;a++)
   {
      int p1=V33XFindIndexByTime(rates,count,pivot_times[a]);
      if(p1<0)
         continue;
      for(int b=a+1;b<n;b++)
      {
         int p2=V33XFindIndexByTime(rates,count,pivot_times[b]);
         if(p2<=p1)
            continue;

         double y1=pivot_prices[a],y2=pivot_prices[b];
         double slope=(y2-y1)/(double)(p2-p1);
         double intercept=y1-slope*p1;
         int touch_count=0;

         for(int q=0;q<n;q++)
         {
            int pq=V33XFindIndexByTime(rates,count,pivot_times[q]);
            if(pq<p1)
               continue;
            double predicted=slope*pq+intercept;
            double tol=MathMax(MathAbs(pivot_prices[q])*0.0015,1e-6);
            if(MathAbs(pivot_prices[q]-predicted)<=tol)
               touch_count++;
         }

         if(touch_count<3)
            continue;

         double line_now=slope*current_i+intercept;
         double distance=MathAbs(line_now-rates[current_i].close);
         double denom=MathMax(MathAbs(rates[current_i].close),1e-9);
         double strength=MathMin(
            100.0,
            50.0+15.0*(touch_count-3)+35.0/(1.0+100.0*distance/denom)
         );

         if(strength>best_strength)
         {
            best_strength=strength;
            best_start=pivot_times[a];
            best_end=pivot_times[b];
            best_slope=slope;
            best_intercept=intercept;
            best_touches=touch_count;
         }
      }
   }

   if(best_strength<=-DBL_MAX/2.0)
      return false;

   out.valid=true;
   out.start_time=best_start;
   out.end_time=best_end;
   out.slope=best_slope;
   out.intercept=best_intercept;
   out.touches=best_touches;
   out.strength=best_strength;
   return true;
}

// ---------- Stateful structure + SMC state ----------

void V33XUpdateStructureAndSweep(
   MqlRates &rates[],int count,V33XTFState &s
)
{
   int i=count-1;
   if(i<0)
      return;

   // A 3/3 swing becomes confirmed on the current bar.
   int p=i-3;
   if(p>=3)
   {
      if(V33XIsUniquePivotHigh(rates,count,p,3,3))
      {
         s.active_high_time=rates[p].time;
         s.active_high_price=rates[p].high;
         s.broken_high=false;

         s.sweep_high_time=rates[p].time;
         s.sweep_high_price=rates[p].high;
      }

      if(V33XIsUniquePivotLow(rates,count,p,3,3))
      {
         s.active_low_time=rates[p].time;
         s.active_low_price=rates[p].low;
         s.broken_low=false;

         s.sweep_low_time=rates[p].time;
         s.sweep_low_price=rates[p].low;
      }
   }

   // Structure detector: latest active swing only, each source swing breaks once.
   if(s.active_high_time>0 && !s.broken_high && rates[i].close>s.active_high_price)
   {
      s.trend=(s.trend=="bearish" ? "bullish" : "bullish");
      s.broken_high=true;
   }

   if(s.active_low_time>0 && !s.broken_low && rates[i].close<s.active_low_price)
   {
      s.trend=(s.trend=="bullish" ? "bearish" : "bearish");
      s.broken_low=true;
   }

   // Separate liquidity-sweep active levels, matching analysis.smc.
   if(s.sweep_high_time>0 &&
      rates[i].time>s.sweep_high_time &&
      rates[i].high>s.sweep_high_price &&
      rates[i].close<s.sweep_high_price)
   {
      s.sweep_high_time=0;
      s.sweep_high_price=0.0;
   }

   if(s.sweep_low_time>0 &&
      rates[i].time>s.sweep_low_time &&
      rates[i].low<s.sweep_low_price &&
      rates[i].close>s.sweep_low_price)
   {
      s.sweep_low_time=0;
      s.sweep_low_price=0.0;
   }
}

bool V33XStructureBullishEvent(
   const MqlRates &rates[],int count,V33XTFState &s
)
{
   int i=count-1;
   if(i<7)
      return false;

   // Reconstruct event at the current bar without consuming the state twice:
   // active source is already stored; broken=false means this bar can be first break.
   return s.active_high_time>0 &&
          !s.broken_high &&
          rates[i].close>s.active_high_price;
}

bool V33XStructureBearishEvent(
   const MqlRates &rates[],int count,V33XTFState &s
)
{
   int i=count-1;
   if(i<7)
      return false;
   return s.active_low_time>0 &&
          !s.broken_low &&
          rates[i].close<s.active_low_price;
}

bool V33XLiquiditySweepBullish(
   const MqlRates &rates[],int count,V33XTFState &s
)
{
   int i=count-1;
   if(i<7)
      return false;
   return s.sweep_low_time>0 &&
          rates[i].time>s.sweep_low_time &&
          rates[i].low<s.sweep_low_price &&
          rates[i].close>s.sweep_low_price;
}

bool V33XLiquiditySweepBearish(
   const MqlRates &rates[],int count,V33XTFState &s
)
{
   int i=count-1;
   if(i<7)
      return false;
   return s.sweep_high_time>0 &&
          rates[i].time>s.sweep_high_time &&
          rates[i].high>s.sweep_high_price &&
          rates[i].close<s.sweep_high_price;
}

double V33XMedianPriorRanges(
   const MqlRates &rates[],int count,int i,int lookback=20
)
{
   if(i<lookback || i>=count)
      return EMPTY_VALUE;

   double v[];
   ArrayResize(v,lookback);
   for(int j=0;j<lookback;j++)
      v[j]=MathMax(
         rates[i-lookback+j].high-rates[i-lookback+j].low,0.0
      );

   for(int a=1;a<lookback;a++)
   {
      double key=v[a];
      int b=a-1;
      while(b>=0 && v[b]>key)
      {
         v[b+1]=v[b];
         b--;
      }
      v[b+1]=key;
   }

   return ((lookback%2)!=0)
      ? v[lookback/2]
      : 0.5*(v[lookback/2-1]+v[lookback/2]);
}

bool V33XDisplacement(
   const MqlRates &rates[],int count,int i,bool bullish
)
{
   if(i<20 || i>=count)
      return false;

   double med=V33XMedianPriorRanges(rates,count,i,20);
   if(med==EMPTY_VALUE || med<=0.0)
      return false;

   double range=rates[i].high-rates[i].low;
   double body=MathAbs(rates[i].close-rates[i].open);
   if(range<=0.0)
      return false;

   bool dir=bullish
      ? rates[i].close>rates[i].open
      : rates[i].close<rates[i].open;

   return dir && range>=1.50*med && body/range>=0.60;
}

bool V33XFVG(
   const MqlRates &rates[],int count,int i,bool bullish
)
{
   if(i<2 || i>=count)
      return false;
   return bullish
      ? rates[i].low>rates[i-2].high
      : rates[i].high<rates[i-2].low;
}

bool V33XOrderBlock(
   const MqlRates &rates[],int count,int i,bool bullish
)
{
   if(i<=0 || !V33XDisplacement(rates,count,i,bullish))
      return false;

   return bullish
      ? rates[i-1].close<rates[i-1].open
      : rates[i-1].close>rates[i-1].open;
}

// ---------- Exact price-action feature semantics ----------

bool V33XBullishPinbar(const MqlRates &r)
{
   double range=r.high-r.low;
   if(range<=0.0)
      return false;
   double body=MathAbs(r.close-r.open);
   double upper=r.high-MathMax(r.open,r.close);
   double lower=MathMin(r.open,r.close)-r.low;
   double close_pos=(r.close-r.low)/range;

   return body/range<=0.40 &&
          lower>=MathMax(2.0*body,0.50*range) &&
          close_pos>=0.65 &&
          upper<=MathMax(body,0.20*range);
}

bool V33XBearishPinbar(const MqlRates &r)
{
   double range=r.high-r.low;
   if(range<=0.0)
      return false;
   double body=MathAbs(r.close-r.open);
   double upper=r.high-MathMax(r.open,r.close);
   double lower=MathMin(r.open,r.close)-r.low;
   double close_pos=(r.close-r.low)/range;

   return body/range<=0.40 &&
          upper>=MathMax(2.0*body,0.50*range) &&
          close_pos<=0.35 &&
          lower<=MathMax(body,0.20*range);
}

bool V33XBullishRejection(const MqlRates &r)
{
   double range=r.high-r.low;
   if(range<=0.0)
      return false;
   double lower=MathMin(r.open,r.close)-r.low;
   double close_pos=(r.close-r.low)/range;
   return lower/range>=0.55 && close_pos>=0.60;
}

bool V33XBearishRejection(const MqlRates &r)
{
   double range=r.high-r.low;
   if(range<=0.0)
      return false;
   double upper=r.high-MathMax(r.open,r.close);
   double close_pos=(r.close-r.low)/range;
   return upper/range>=0.55 && close_pos<=0.40;
}

bool V33XBullishEngulfing(const MqlRates &prev,const MqlRates &r)
{
   return r.close>r.open &&
          r.open<=prev.close &&
          r.close>=prev.open &&
          prev.close<prev.open;
}

bool V33XBearishEngulfing(const MqlRates &prev,const MqlRates &r)
{
   return r.close<r.open &&
          r.open>=prev.close &&
          r.close<=prev.open &&
          prev.close>prev.open;
}

bool V33XOutsideBar(const MqlRates &prev,const MqlRates &r)
{
   return r.high>prev.high && r.low<prev.low;
}

bool V33XInsideBreak(
   const MqlRates &mother,const MqlRates &inside,const MqlRates &r,bool bullish
)
{
   if(inside.high>mother.high || inside.low<mother.low)
      return false;
   return bullish ? r.close>mother.high : r.close<mother.low;
}

bool V33XBreakRetest(
   const MqlRates &rates[],int count,int i,bool bullish
)
{
   if(i<2)
      return false;

   int from=MathMax(0,i-22);
   int to=i-2;
   if(from>to)
      return false;

   double hi=V33Highest(rates,from,to);
   double lo=V33Lowest(rates,from,to);
   double prev_close=rates[i-1].close;

   if(bullish)
      return prev_close>hi && rates[i].low<=hi && rates[i].close>hi;
   return prev_close<lo && rates[i].high>=lo && rates[i].close<lo;
}

int V33XPatternCount(const MqlRates &rates[],int count,int i,string &dirs[],string &pats[])
{
   ArrayResize(dirs,0);
   ArrayResize(pats,0);
   if(i<0 || i>=count)
      return 0;

   // First reproduce analysis.price_action feature layer. If it has any named
   // pattern, strategy_v33 uses those and does NOT fall back to raw patterns.
   if(i>0)
   {
      if(V33XBullishRejection(rates[i]))
      {
         int n=ArraySize(dirs); ArrayResize(dirs,n+1); ArrayResize(pats,n+1);
         dirs[n]="bullish"; pats[n]="REJECTION";
      }
      if(V33XBearishRejection(rates[i]))
      {
         int n=ArraySize(dirs); ArrayResize(dirs,n+1); ArrayResize(pats,n+1);
         dirs[n]="bearish"; pats[n]="REJECTION";
      }
      if(V33XOutsideBar(rates[i-1],rates[i]))
      {
         string d=(rates[i].close>rates[i].open ? "bullish" :
                   rates[i].close<rates[i].open ? "bearish" : "neutral");
         if(d!="neutral")
         {
            int n=ArraySize(dirs); ArrayResize(dirs,n+1); ArrayResize(pats,n+1);
            dirs[n]=d; pats[n]="OUTSIDE";
         }
      }
      if(V33XBullishEngulfing(rates[i-1],rates[i]))
      {
         int n=ArraySize(dirs); ArrayResize(dirs,n+1); ArrayResize(pats,n+1);
         dirs[n]="bullish"; pats[n]="ENGULF";
      }
      if(V33XBearishEngulfing(rates[i-1],rates[i]))
      {
         int n=ArraySize(dirs); ArrayResize(dirs,n+1); ArrayResize(pats,n+1);
         dirs[n]="bearish"; pats[n]="ENGULF";
      }
   }

   if(ArraySize(pats)>0)
      return ArraySize(pats);

   // Raw fallback used by build_pa_origins when no upstream named feature exists.
   if(V33XBullishPinbar(rates[i]))
   {
      int n=ArraySize(dirs); ArrayResize(dirs,n+1); ArrayResize(pats,n+1);
      dirs[n]="bullish"; pats[n]="PINBAR";
   }
   if(V33XBearishPinbar(rates[i]))
   {
      int n=ArraySize(dirs); ArrayResize(dirs,n+1); ArrayResize(pats,n+1);
      dirs[n]="bearish"; pats[n]="PINBAR";
   }
   if(i>0 && V33XBullishEngulfing(rates[i-1],rates[i]))
   {
      int n=ArraySize(dirs); ArrayResize(dirs,n+1); ArrayResize(pats,n+1);
      dirs[n]="bullish"; pats[n]="ENGULF";
   }
   if(i>0 && V33XBearishEngulfing(rates[i-1],rates[i]))
   {
      int n=ArraySize(dirs); ArrayResize(dirs,n+1); ArrayResize(pats,n+1);
      dirs[n]="bearish"; pats[n]="ENGULF";
   }
   if(i>=2 && V33XInsideBreak(rates[i-2],rates[i-1],rates[i],true))
   {
      int n=ArraySize(dirs); ArrayResize(dirs,n+1); ArrayResize(pats,n+1);
      dirs[n]="bullish"; pats[n]="INSIDE_BREAK";
   }
   if(i>=2 && V33XInsideBreak(rates[i-2],rates[i-1],rates[i],false))
   {
      int n=ArraySize(dirs); ArrayResize(dirs,n+1); ArrayResize(pats,n+1);
      dirs[n]="bearish"; pats[n]="INSIDE_BREAK";
   }
   if(i>=2 && V33XBreakRetest(rates,count,i,true))
   {
      int n=ArraySize(dirs); ArrayResize(dirs,n+1); ArrayResize(pats,n+1);
      dirs[n]="bullish"; pats[n]="BREAK_RETEST";
   }
   if(i>=2 && V33XBreakRetest(rates,count,i,false))
   {
      int n=ArraySize(dirs); ArrayResize(dirs,n+1); ArrayResize(pats,n+1);
      dirs[n]="bearish"; pats[n]="BREAK_RETEST";
   }

   return ArraySize(pats);
}

bool V33XPatternEvent(
   const MqlRates &rates[],int count,int i,bool bullish
)
{
   string dirs[],pats[];
   int n=V33XPatternCount(rates,count,i,dirs,pats);
   string want=bullish ? "bullish" : "bearish";
   for(int k=0;k<n;k++)
      if(dirs[k]==want &&
         (pats[k]=="ENGULF" || pats[k]=="REJECTION" ||
          pats[k]=="PINBAR" || pats[k]=="OUTSIDE"))
         return true;
   return false;
}

// ---------- H1 supply/demand zone engine used by PA level confluence ----------

bool V33XZoneOverlap(
   const V33XZone &a,const V33XZone &b
)
{
   double al=MathMin(a.proximal,a.distal), ah=MathMax(a.proximal,a.distal);
   double bl=MathMin(b.proximal,b.distal), bh=MathMax(b.proximal,b.distal);
   double overlap=MathMax(0.0,MathMin(ah,bh)-MathMax(al,bl));
   double smaller=MathMin(MathMax(ah-al,1e-12),MathMax(bh-bl,1e-12));
   return overlap/smaller>=0.80;
}

void V33XAddZoneIfSelected(const V33XZone &z)
{
   for(int i=0;i<ArraySize(g_v33_zones_h1);i++)
      if(g_v33_zones_h1[i].zone_type==z.zone_type &&
         V33XZoneOverlap(g_v33_zones_h1[i],z))
         return;

   int n=ArraySize(g_v33_zones_h1);
   ArrayResize(g_v33_zones_h1,n+1);
   g_v33_zones_h1[n]=z;
}

void V33XDetectNewH1Zone(const MqlRates &h1[],int count)
{
   int i=count-1;
   if(i<5)
      return;

   double med=V33XMedianPriorRanges(h1,count,i,20);
   if(med==EMPTY_VALUE || med<=0.0)
      return;

   double range=h1[i].high-h1[i].low;
   double body=MathAbs(h1[i].close-h1[i].open);
   if(range<=0.0 || range<1.50*med || body/range<0.60)
      return;

   double base_sum=0.0;
   for(int j=i-4;j<i;j++)
      base_sum+=MathMax(h1[j].high-h1[j].low,0.0);
   if(base_sum/4.0>1.25*med)
      return;

   bool bullish=h1[i].close>h1[i].open;
   bool bearish=h1[i].close<h1[i].open;
   if(!bullish && !bearish)
      return;

   int origin=-1;
   for(int j=i-1;j>=i-4;j--)
   {
      bool cbear=h1[j].close<h1[j].open;
      bool cbull=h1[j].close>h1[j].open;
      if(bullish && cbear){origin=j;break;}
      if(bearish && cbull){origin=j;break;}
   }
   if(origin<0)
      return;

   V33XZone z;
   z.created_at=h1[i].time;
   z.zone_type=bullish ? "demand" : "supply";
   z.proximal=bullish ? MathMax(h1[origin].open,h1[origin].close)
                      : MathMin(h1[origin].open,h1[origin].close);
   z.distal=bullish ? h1[origin].low : h1[origin].high;

   if(z.proximal==z.distal)
      z.proximal=bullish ? h1[origin].high : h1[origin].low;

   V33XAddZoneIfSelected(z);
}

// ---------- Price-action key-level logic ----------

bool V33XNearKeyLevel(
   const MqlRates &d1[],int nd1,
   const MqlRates &h4[],int n4,
   const MqlRates &h1[],int n1,int i,
   const V33XLine &h1_support,const V33XLine &h1_resistance,
   const string &direction
)
{
   double atr=V33ATRAt(h1,n1,i,14);
   if(atr==EMPTY_VALUE)
      return false;

   double tol=MathMax(0.25*atr,0.50*MathMax(h1[i].high-h1[i].low,0.01));
   if(tol<=0.0)
      return false;

   double anchor=direction=="bullish" ? h1[i].low : h1[i].high;

   // Python _levels_at uses recent 20/30/50 bars, inclusive of ts.
   double best=DBL_MAX;
   bool found=false;

   int d_from=MathMax(0,V33LastIndexAtOrBefore(d1,nd1,h1[i].time)-19);
   int d_to=V33LastIndexAtOrBefore(d1,nd1,h1[i].time);
   for(int p=d_from;p<=d_to && p>=0;p++)
   {
      double levels[2]={d1[p].low,d1[p].high};
      for(int z=0;z<2;z++)
      {
         double dist=MathAbs(anchor-levels[z]);
         if(direction=="bullish" && z!=0) continue;
         if(direction=="bearish" && z!=1) continue;
         if(dist<best){best=dist;found=true;}
      }
   }

   int h4_to=V33LastIndexAtOrBefore(h4,n4,h1[i].time);
   int h4_from=MathMax(0,h4_to-29);
   for(int p=h4_from;p<=h4_to && p>=0;p++)
   {
      double lv=(direction=="bullish" ? h4[p].low : h4[p].high);
      double dist=MathAbs(anchor-lv);
      if(dist<best){best=dist;found=true;}
   }

   int h1_to=i;
   int h1_from=MathMax(0,i-49);
   for(int p=h1_from;p<=h1_to;p++)
   {
      double lv=(direction=="bullish" ? h1[p].low : h1[p].high);
      double dist=MathAbs(anchor-lv);
      if(dist<best){best=dist;found=true;}
   }

   if(direction=="bullish" && h1_support.valid && h1_support.touches>=3)
   {
      int idx=V33XFindIndexByTime(h1,n1,h1_support.start_time);
      if(idx>=0)
      {
         double lv=h1_support.slope*i+h1_support.intercept;
         best=MathMin(best,MathAbs(anchor-lv));
         found=true;
      }
   }
   if(direction=="bearish" && h1_resistance.valid && h1_resistance.touches>=3)
   {
      double lv=h1_resistance.slope*i+h1_resistance.intercept;
      best=MathMin(best,MathAbs(anchor-lv));
      found=true;
   }

   // H1 zone table: Python uses the last 10 zones regardless of active/fresh flags.
   int zn=ArraySize(g_v33_zones_h1);
   int zfrom=MathMax(0,zn-10);
   for(int z=zfrom;z<zn;z++)
   {
      double dist1=MathAbs(anchor-g_v33_zones_h1[z].proximal);
      double dist2=MathAbs(anchor-g_v33_zones_h1[z].distal);
      best=MathMin(best,MathMin(dist1,dist2));
      found=true;
   }

   return found && best<=tol;
}

datetime &V33XLastPatternTimestamp(string direction,string pattern)
{
   // MQL5 cannot return a reference to a local selected by string cleanly,
   // so this helper is intentionally not used by the hot path.
   if(direction=="bullish" && pattern=="REJECTION") return g_v33_pa_last_bull_rejection;
   if(direction=="bearish" && pattern=="REJECTION") return g_v33_pa_last_bear_rejection;
   if(direction=="bullish" && pattern=="OUTSIDE") return g_v33_pa_last_bull_outside;
   if(direction=="bearish" && pattern=="OUTSIDE") return g_v33_pa_last_bear_outside;
   if(direction=="bullish" && pattern=="ENGULF") return g_v33_pa_last_bull_engulf;
   if(direction=="bearish" && pattern=="ENGULF") return g_v33_pa_last_bear_engulf;
   if(direction=="bullish" && pattern=="PINBAR") return g_v33_pa_last_bull_pinbar;
   if(direction=="bearish" && pattern=="PINBAR") return g_v33_pa_last_bear_pinbar;
   if(direction=="bullish" && pattern=="INSIDE_BREAK") return g_v33_pa_last_bull_inside_break;
   if(direction=="bearish" && pattern=="INSIDE_BREAK") return g_v33_pa_last_bear_inside_break;
   if(direction=="bullish" && pattern=="BREAK_RETEST") return g_v33_pa_last_bull_break_retest;
   return g_v33_pa_last_bear_break_retest;
}

bool V33XCooldownOK(string direction,string pattern,datetime ts)
{
   datetime last=V33XLastPatternTimestamp(direction,pattern);
   if(last<=0)
      return true;
   return (ts-last)>=6*60*60;
}

void V33XMarkPattern(string direction,string pattern,datetime ts)
{
   if(direction=="bullish" && pattern=="REJECTION") g_v33_pa_last_bull_rejection=ts;
   else if(direction=="bearish" && pattern=="REJECTION") g_v33_pa_last_bear_rejection=ts;
   else if(direction=="bullish" && pattern=="OUTSIDE") g_v33_pa_last_bull_outside=ts;
   else if(direction=="bearish" && pattern=="OUTSIDE") g_v33_pa_last_bear_outside=ts;
   else if(direction=="bullish" && pattern=="ENGULF") g_v33_pa_last_bull_engulf=ts;
   else if(direction=="bearish" && pattern=="ENGULF") g_v33_pa_last_bear_engulf=ts;
   else if(direction=="bullish" && pattern=="PINBAR") g_v33_pa_last_bull_pinbar=ts;
   else if(direction=="bearish" && pattern=="PINBAR") g_v33_pa_last_bear_pinbar=ts;
   else if(direction=="bullish" && pattern=="INSIDE_BREAK") g_v33_pa_last_bull_inside_break=ts;
   else if(direction=="bearish" && pattern=="INSIDE_BREAK") g_v33_pa_last_bear_inside_break=ts;
   else if(direction=="bullish" && pattern=="BREAK_RETEST") g_v33_pa_last_bull_break_retest=ts;
   else if(direction=="bearish" && pattern=="BREAK_RETEST") g_v33_pa_last_bear_break_retest=ts;
}

// ---------- David Paul ----------

bool V33XFindPreviousDPHigh(const MqlRates &rates[],int count,int b,int &a)
{
   a=-1;
   for(int p=b-1;p>=2;p--)
      if(V33XIsDPHigh(rates,count,p)){a=p;return true;}
   return false;
}

bool V33XFindPreviousDPLow(const MqlRates &rates[],int count,int b,int &a)
{
   a=-1;
   for(int p=b-1;p>=2;p--)
      if(V33XIsDPLow(rates,count,p)){a=p;return true;}
   return false;
}

bool V33XNewDPOrigin(
   const MqlRates &rates[],int count,
   string &direction,datetime &origin,double &stop,string &reason
)
{
   direction="";
   origin=0;
   stop=0.0;
   reason="";

   int b=count-3;
   if(b<4)
      return false;

   int a=-1;
   if(V33XIsDPLow(rates,count,b) && V33XFindPreviousDPLow(rates,count,b,a) && b-a<=24)
   {
      double k1,d1,k2,d2;
      if(V33StochKDAt(rates,count,a,14,3,3,k1,d1) &&
         V33StochKDAt(rates,count,b,14,3,3,k2,d2))
      {
         double ema=V33EMAAt(rates,count,b,89);
         double prev_ema=V33EMAAt(rates,count,b-3,89);
         if(ema!=EMPTY_VALUE && prev_ema!=EMPTY_VALUE &&
            rates[b].low>rates[a].low &&
            k2<k1 &&
            rates[b].close>ema &&
            ema>prev_ema)
         {
            direction="bullish";
            origin=rates[b].time;
            stop=rates[b].low;
            reason="david_paul_reverse_bullish";
            return true;
         }
      }
   }

   if(V33XIsDPHigh(rates,count,b) && V33XFindPreviousDPHigh(rates,count,b,a) && b-a<=24)
   {
      double k1,d1,k2,d2;
      if(V33StochKDAt(rates,count,a,14,3,3,k1,d1) &&
         V33StochKDAt(rates,count,b,14,3,3,k2,d2))
      {
         double ema=V33EMAAt(rates,count,b,89);
         double prev_ema=V33EMAAt(rates,count,b-3,89);
         if(ema!=EMPTY_VALUE && prev_ema!=EMPTY_VALUE &&
            rates[b].high<rates[a].high &&
            k2>k1 &&
            rates[b].close<ema &&
            ema<prev_ema)
         {
            direction="bearish";
            origin=rates[b].time;
            stop=rates[b].high;
            reason="david_paul_reverse_bearish";
            return true;
         }
      }
   }

   return false;
}

// ---------- Pending lifecycle ----------

void V33AddPending(
   string strategy,string direction,string setup_tf,
   datetime origin_time,double stop_price,int touches=0
)
{
   if(origin_time<=0)
      return;

   string why="";
   if(!V33IsEntryTimeAllowed(origin_time))
      return;

   for(int i=0;i<ArraySize(g_v33_pending);i++)
      if(g_v33_pending[i].strategy==strategy &&
         g_v33_pending[i].direction==direction &&
         g_v33_pending[i].setup_tf==setup_tf &&
         g_v33_pending[i].origin_time==origin_time)
         return;

   int n=ArraySize(g_v33_pending);
   ArrayResize(g_v33_pending,n+1);
   g_v33_pending[n].strategy=strategy;
   g_v33_pending[n].direction=direction;
   g_v33_pending[n].setup_tf=setup_tf;
   g_v33_pending[n].origin_time=origin_time;
   g_v33_pending[n].confirmation_time=0;
   g_v33_pending[n].stop_price=stop_price;
   g_v33_pending[n].touches=touches;
   g_v33_pending[n].stage=0;
   g_v33_pending[n].confirmation_bars=0;
   g_v33_pending[n].trigger_bars=0;
}

void V33RemovePending(int idx)
{
   int n=ArraySize(g_v33_pending);
   if(idx<0 || idx>=n)
      return;
   for(int j=idx+1;j<n;j++)
      g_v33_pending[j-1]=g_v33_pending[j];
   ArrayResize(g_v33_pending,n-1);
}

// ---------- Current strategy origin generation ----------

void V33XProcessDPOrigin(
   const MqlRates &rates[],int count,string setup_tf
)
{
   string d,why;
   datetime ot;
   double sl;
   if(V33XNewDPOrigin(rates,count,d,ot,sl,why))
      V33AddPending("david_paul_reverse_divergence",d,setup_tf,ot,sl,0);
}

void V33XProcessPAOrigin(
   const MqlRates &d1[],int nd1,
   const MqlRates &h4[],int n4,
   const MqlRates &h1[],int n1
)
{
   int i=n1-1;
   if(i<60)
      return;

   string dirs[],pats[];
   int n=V33XPatternCount(h1,n1,i,dirs,pats);
   if(n<=0)
      return;

   for(int k=0;k<n;k++)
   {
      string d=dirs[k], pat=pats[k];
      if(d!="bullish" && d!="bearish")
         continue;

      // _cooldown_dedup is applied after chronological sorting.
      if(!V33XCooldownOK(d,pat,h1[i].time))
         continue;

      if(!V33XNearKeyLevel(d1,nd1,h4,n4,h1,n1,i,
                           g_v33_state_h1.support_line,g_v33_state_h1.resistance_line,d))
         continue;

      double stop=(d=="bullish" ? h1[i].low : h1[i].high);
      V33AddPending("price_action",d,"H1",h1[i].time,stop,0);
      V33XMarkPattern(d,pat,h1[i].time);
   }
}

void V33XProcessTrendlineOriginAt(
   const MqlRates &rates[],int count,string tf,V33XTFState &s
)
{
   int i=count-1;
   if(i<10)
      return;

   bool res_break=false,sup_break=false;
   if(s.resistance_line.valid &&
      s.prev_res_valid &&
      s.resistance_line.start_time==s.prev_res_start &&
      s.resistance_line.end_time==s.prev_res_end)
   {
      double prev_line=s.prev_res_value;
      double cur_line=s.resistance_line.slope*i+s.resistance_line.intercept;
      if(rates[i-1].close<=prev_line && rates[i].close>cur_line)
         res_break=true;
   }

   if(s.support_line.valid &&
      s.prev_sup_valid &&
      s.support_line.start_time==s.prev_sup_start &&
      s.support_line.end_time==s.prev_sup_end)
   {
      double prev_line=s.prev_sup_value;
      double cur_line=s.support_line.slope*i+s.support_line.intercept;
      if(rates[i-1].close>=prev_line && rates[i].close<cur_line)
         sup_break=true;
   }

   if(res_break)
      V33AddPending("trendline_break","bullish",tf,rates[i].time,0.0,s.resistance_line.touches);
   if(sup_break)
      V33AddPending("trendline_break","bearish",tf,rates[i].time,0.0,s.support_line.touches);
}

void V33XUpdateTrendlineState(
   MqlRates &rates[],int count,V33XTFState &s,string tf,bool emit_origin
)
{
   int i=count-1;
   if(i<0)
      return;

   s.prev_res_start=s.resistance_line.start_time;
   s.prev_res_end=s.resistance_line.end_time;
   s.prev_res_value=s.resistance_line.valid
      ? s.resistance_line.slope*(i-1)+s.resistance_line.intercept : 0.0;
   s.prev_res_valid=s.resistance_line.valid && i>=1;

   s.prev_sup_start=s.support_line.start_time;
   s.prev_sup_end=s.support_line.end_time;
   s.prev_sup_value=s.support_line.valid
      ? s.support_line.slope*(i-1)+s.support_line.intercept : 0.0;
   s.prev_sup_valid=s.support_line.valid && i>=1;

   static datetime h1_res_times[],h1_sup_times[],m15_res_times[],m15_sup_times[];
   static double h1_res_prices[],h1_sup_prices[],m15_res_prices[],m15_sup_prices[];
   static int h1_nr=0,h1_ns=0,m15_nr=0,m15_ns=0;

   datetime ptime=0;
   double pprice=0.0;
   int p=i-3;
   if(p>=3)
   {
      if(V33XIsUniquePivotHigh(rates,count,p,3,3))
      {
         if(tf=="H1")
            V33XPushRecentPivot(h1_res_times,h1_res_prices,h1_nr,rates[p].time,rates[p].high);
         else if(tf=="M15")
            V33XPushRecentPivot(m15_res_times,m15_res_prices,m15_nr,rates[p].time,rates[p].high);
      }
      if(V33XIsUniquePivotLow(rates,count,p,3,3))
      {
         if(tf=="H1")
            V33XPushRecentPivot(h1_sup_times,h1_sup_prices,h1_ns,rates[p].time,rates[p].low);
         else if(tf=="M15")
            V33XPushRecentPivot(m15_sup_times,m15_sup_prices,m15_ns,rates[p].time,rates[p].low);
      }
   }

   if(&s==&g_v33_state_h1)
   {
      V33XBestLine(rates,count,i,h1_res_times,h1_res_prices,h1_nr,s.resistance_line);
      V33XBestLine(rates,count,i,h1_sup_times,h1_sup_prices,h1_ns,s.support_line);
   }
   else if(&s==&g_v33_state_m15)
   {
      V33XBestLine(rates,count,i,m15_res_times,m15_res_prices,m15_nr,s.resistance_line);
      V33XBestLine(rates,count,i,m15_sup_times,m15_sup_prices,m15_ns,s.support_line);
   }

   if(emit_origin)
      V33XProcessTrendlineOriginAt(rates,count,tf,s);
}

// ---------- Exact confirmation ----------

bool V33XDPConfirmation(
   const MqlRates &m15[],int n15,int i,bool bullish,string &reason
)
{
   reason="";
   if(i<=0)
      return false;

   double k,d;
   if(V33StochKDAt(m15,n15,i,14,3,3,k,d))
   {
      if((bullish && k>d) || (!bullish && k<d))
      {
         reason="m15_stochastic_confirmation";
         return true;
      }
   }

   if(i>=3)
   {
      double prior=bullish ? V33Highest(m15,i-3,i-1)
                           : V33Lowest(m15,i-3,i-1);
      if((bullish && m15[i].close>prior) ||
         (!bullish && m15[i].close<prior))
      {
         reason="m15_short_term_swing_break";
         return true;
      }
   }

   if(i>=4)
   {
      int p=i-2;
      if(bullish)
      {
         bool pivot=m15[p].low<
            MathMin(MathMin(m15[p-2].low,m15[p-1].low),
                    MathMin(m15[p+1].low,m15[i].low));
         if(pivot && m15[i].close>m15[i-1].high)
         {
            reason="m15_four_bar_fractal_reversal";
            return true;
         }
      }
      else
      {
         bool pivot=m15[p].high>
            MathMax(MathMax(m15[p-2].high,m15[p-1].high),
                    MathMax(m15[p+1].high,m15[i].high));
         if(pivot && m15[i].close<m15[i-1].low)
         {
            reason="m15_four_bar_fractal_reversal";
            return true;
         }
      }
   }

   return false;
}

bool V33XGenericConfirmation(
   const MqlRates &m15[],int n15,int i,bool bullish,string &reason
)
{
   if(V33XPatternEvent(m15,n15,i,bullish))
   {
      reason="m15_price_action";
      return true;
   }

   if(V33XLiquiditySweepBullish(m15,n15,g_v33_state_m15) && bullish)
   {
      reason="m15_smc_event";
      return true;
   }
   if(V33XLiquiditySweepBearish(m15,n15,g_v33_state_m15) && !bullish)
   {
      reason="m15_smc_event";
      return true;
   }

   if(V33XDisplacement(m15,n15,i,bullish))
   {
      reason="m15_smc_event";
      return true;
   }
   if(V33XFVG(m15,n15,i,bullish))
   {
      reason="m15_smc_event";
      return true;
   }
   if(V33XOrderBlock(m15,n15,i,bullish))
   {
      reason="m15_smc_event";
      return true;
   }

   if(V33XStructureBullishEvent(m15,n15,g_v33_state_m15) && bullish)
   {
      reason="m15_structure_event";
      return true;
   }
   if(V33XStructureBearishEvent(m15,n15,g_v33_state_m15) && !bullish)
   {
      reason="m15_structure_event";
      return true;
   }

   return false;
}

bool V33XTriggerDP(
   const MqlRates &m5[],int n5,int i,bool bullish,string &reason
)
{
   reason="";
   if(i<=0)
      return false;

   if(i>=3)
   {
      double prior=bullish ? V33Highest(m5,i-3,i-1)
                           : V33Lowest(m5,i-3,i-1);
      if((bullish && m5[i].close>prior) ||
         (!bullish && m5[i].close<prior))
      {
         reason="m5_short_term_swing_break";
         return true;
      }
   }

   if(i>=4)
   {
      int p=i-2;
      if(bullish)
      {
         bool pivot=m5[p].low<
            MathMin(MathMin(m5[p-2].low,m5[p-1].low),
                    MathMin(m5[p+1].low,m5[i].low));
         if(pivot && m5[i].close>m5[i-1].high)
         {
            reason="m5_four_bar_fractal_reversal";
            return true;
         }
      }
      else
      {
         bool pivot=m5[p].high>
            MathMax(MathMax(m5[p-2].high,m5[p-1].high),
                    MathMax(m5[p+1].high,m5[i].high));
         if(pivot && m5[i].close<m5[i-1].low)
         {
            reason="m5_four_bar_fractal_reversal";
            return true;
         }
      }
   }

   return false;
}

bool V33XGenericTrigger(
   const MqlRates &m5[],int n5,int i,bool bullish,string &reason
)
{
   if(V33XPatternEvent(m5,n5,i,bullish))
   {
      reason="m5_price_action";
      return true;
   }

   if(bullish && V33XLiquiditySweepBullish(m5,n5,g_v33_state_m5))
   {
      reason="m5_smc_event";
      return true;
   }
   if(!bullish && V33XLiquiditySweepBearish(m5,n5,g_v33_state_m5))
   {
      reason="m5_smc_event";
      return true;
   }
   if(V33XDisplacement(m5,n5,i,bullish))
   {
      reason="m5_smc_event";
      return true;
   }
   if(V33XFVG(m5,n5,i,bullish))
   {
      reason="m5_smc_event";
      return true;
   }
   if(V33XOrderBlock(m5,n5,i,bullish))
   {
      reason="m5_smc_event";
      return true;
   }
   if(bullish && V33XStructureBullishEvent(m5,n5,g_v33_state_m5))
   {
      reason="m5_structure_event";
      return true;
   }
   if(!bullish && V33XStructureBearishEvent(m5,n5,g_v33_state_m5))
   {
      reason="m5_structure_event";
      return true;
   }

   return false;
}

bool V33XConfirmForPending(
   V33PendingSetup &p,
   const MqlRates &m15[],int n15,int i,string &reason
)
{
   if(p.strategy=="david_paul_reverse_divergence")
      return V33XDPConfirmation(m15,n15,i,p.direction=="bullish",reason);

   if(p.strategy=="price_action")
      return V33XPatternEvent(m15,n15,i,p.direction=="bullish")
             ? (reason="m15_price_action",true)
             : false;

   return V33XGenericConfirmation(m15,n15,i,p.direction=="bullish",reason);
}

bool V33XTriggerForPending(
   V33PendingSetup &p,
   const MqlRates &m5[],int n5,int i,string &reason
)
{
   if(p.strategy=="david_paul_reverse_divergence")
      return V33XTriggerDP(m5,n5,i,p.direction=="bullish",reason);
   return V33XGenericTrigger(m5,n5,i,p.direction=="bullish",reason);
}

double V33XPendingStop(
   V33PendingSetup &p,
   const MqlRates &m15[],int n15,
   const MqlRates &m5[],int n5,int i
)
{
   if(p.strategy=="david_paul_reverse_divergence")
      return p.stop_price;

   if(p.strategy=="price_action")
   {
      int c=V33LastIndexAtOrBefore(m15,n15,p.confirmation_time);
      if(c>=0)
         return p.direction=="bullish" ? m15[c].low : m15[c].high;
   }

   int from=MathMax(0,i-11);
   return p.direction=="bullish"
      ? V33Lowest(m5,from,i)
      : V33Highest(m5,from,i);
}

bool V33XBuildSignal(
   V33PendingSetup &p,
   const MqlRates &m15[],int n15,
   const MqlRates &m5[],int n5,int i,string trigger_reason,
   V33Signal &out
)
{
   double entry=m5[i].close;
   double stop=V33XPendingStop(p,m15,n15,m5,n5,i);
   if(entry<=0.0 || stop<=0.0)
      return false;

   double risk=MathAbs(entry-stop);
   if(risk<=0.0)
      return false;

   if(p.direction=="bullish" && stop>=entry)
      return false;
   if(p.direction=="bearish" && stop<=entry)
      return false;

   double target=(p.direction=="bullish")
      ? entry+2.0*risk
      : entry-2.0*risk;

   V33SetSignal(
      out,p.strategy,p.direction,p.origin_time,p.confirmation_time,
      m5[i].time,entry,stop,target,trigger_reason,p.setup_tf,p.touches
   );
   return true;
}

// ---------- Entry/session/execution + protection ----------

bool V33IsEntryTimeAllowed(datetime server_time)
{
   V33SessionState state=V33GetSessionStateSkopje(
      server_time,
      InpSessionStartHour,InpSessionStartMinute,
      InpSessionEndHour,InpSessionEndMinute,
      InpRolloverStartHour,InpRolloverStartMinute,
      InpRolloverRestoreHour,InpRolloverRestoreMinute
   );
   if(!V33CanReadSetups(state))
      return false;

   string why="";
   return !V33NewsLockActive(server_time,InpNewsPreMinutes,InpNewsPostMinutes,why);
}

string V33GVName(ulong ticket)
{
   return StringFormat("V33.20.SL.%I64u",ticket);
}

void V33StoreInitialSL(ulong ticket,double sl)
{
   if(ticket>0 && sl>0.0)
      GlobalVariableSet(V33GVName(ticket),sl);
}

double V33LoadInitialSL(ulong ticket,double fallback)
{
   string name=V33GVName(ticket);
   if(GlobalVariableCheck(name))
      return GlobalVariableGet(name);
   return fallback;
}

int V33CountPositions()
{
   int n=0;
   for(int i=0;i<PositionsTotal();i++)
   {
      ulong ticket=PositionGetTicket(i);
      if(ticket==0 || !PositionSelectByTicket(ticket))
         continue;
      if(PositionGetString(POSITION_SYMBOL)==_Symbol &&
         (long)PositionGetInteger(POSITION_MAGIC)==InpMagic)
         n++;
   }
   return n;
}

bool V33MarginSufficient(ENUM_ORDER_TYPE order_type,double volume,double price)
{
   double margin=0.0;
   if(!OrderCalcMargin(order_type,_Symbol,volume,price,margin))
      return true;
   return AccountInfoDouble(ACCOUNT_MARGIN_FREE)>margin;
}

bool V33ExecuteSignal(const V33Signal &signal)
{
   if(!InpEnableTrading || V33CountPositions()>=InpMaxPositions)
      return false;

   if(!V33IsEntryTimeAllowed(TimeCurrent()))
      return false;

   MqlTick tick={};
   if(!SymbolInfoTick(_Symbol,tick))
      return false;

   bool bull=(signal.direction=="bullish");
   double entry=bull ? tick.ask : tick.bid;
   double stop=signal.stop_price;

   if(entry<=0.0 || stop<=0.0)
      return false;
   if(bull && stop>=entry)
      return false;
   if(!bull && stop<=entry)
      return false;

   double risk_distance=MathAbs(entry-stop);
   double target=bull ? entry+2.0*risk_distance : entry-2.0*risk_distance;

   int digits=(int)SymbolInfoInteger(_Symbol,SYMBOL_DIGITS);
   stop=NormalizeDouble(stop,digits);
   target=NormalizeDouble(target,digits);

   double volume=V33VolumeForRisk(entry,stop,InpRiskFraction);
   if(volume<=0.0)
      return false;
   if(!V33RiskWithinHardCap(entry,stop,volume))
      return false;

   ENUM_ORDER_TYPE type=bull ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
   if(!V33MarginSufficient(type,volume,entry))
      return false;

   Trade.SetExpertMagicNumber(InpMagic);
   Trade.SetDeviationInPoints(InpSlippagePoints);

   string comment=StringFormat("V33.20|%s|%s",signal.strategy,signal.setup_tf);
   bool sent=bull
      ? Trade.Buy(volume,_Symbol,0.0,stop,target,comment)
      : Trade.Sell(volume,_Symbol,0.0,stop,target,comment);

   if(!sent)
   {
      PrintFormat("V33.20 ORDER FAILED | strategy=%s | direction=%s | retcode=%u",
                  signal.strategy,signal.direction,Trade.ResultRetcode());
      return false;
   }

   ulong ticket=0;
   long best_time_msc=-1;
   for(int i=0;i<PositionsTotal();i++)
   {
      ulong candidate=PositionGetTicket(i);
      if(candidate==0 || !PositionSelectByTicket(candidate))
         continue;
      if(PositionGetString(POSITION_SYMBOL)!=_Symbol ||
         (long)PositionGetInteger(POSITION_MAGIC)!=InpMagic)
         continue;
      long t=PositionGetInteger(POSITION_TIME_MSC);
      if(t>best_time_msc)
      {
         best_time_msc=t;
         ticket=candidate;
      }
   }
   if(ticket>0)
      V33StoreInitialSL(ticket,stop);

   PrintFormat("V33.20 ORDER OPEN | strategy=%s | direction=%s | ticket=%I64u | volume=%.8f | entry=%.3f | sl=%.3f | tp=%.3f",
               signal.strategy,signal.direction,ticket,volume,entry,stop,target);
   return true;
}

bool V33ModifySL(ulong ticket,double sl,double tp)
{
   if(!PositionSelectByTicket(ticket))
      return false;

   if(Trade.PositionModify(ticket,sl,tp))
      return true;

   PrintFormat("V33.20 POSITION MODIFY FAILED | ticket=%I64u | retcode=%u",
               ticket,Trade.ResultRetcode());
   return false;
}

void V33ManageOpenPositions()
{
   datetime server_now=TimeCurrent();
   datetime skopje=V33ServerToSkopje(server_now);

   MqlDateTime dt={};
   TimeToStruct(skopje,dt);
   int day_key=dt.year*10000+dt.mon*100+dt.day;
   int minute=dt.hour*60+dt.min;

   // Mandatory USD high-impact T-3 force close.
   if(V33NewsForceCloseDue(server_now,InpNewsExitMinutes))
   {
      for(int i=PositionsTotal()-1;i>=0;i--)
      {
         ulong ticket=PositionGetTicket(i);
         if(ticket==0 || !PositionSelectByTicket(ticket))
            continue;
         if(PositionGetString(POSITION_SYMBOL)!=_Symbol ||
            (long)PositionGetInteger(POSITION_MAGIC)!=InpMagic)
            continue;
         if(Trade.PositionClose(ticket))
            PrintFormat("V33.20 NEWS FORCE CLOSE | ticket=%I64u",ticket);
         else
            PrintFormat("V33.20 NEWS FORCE CLOSE FAILED | ticket=%I64u | retcode=%u",
                        ticket,Trade.ResultRetcode());
      }
   }

   // 22:45 Skopje: remove SL but keep TP.
   static int rollover_key=-1;
   if(minute>=InpRolloverStartHour*60+InpRolloverStartMinute &&
      rollover_key!=day_key)
   {
      rollover_key=day_key;
      for(int i=PositionsTotal()-1;i>=0;i--)
      {
         ulong ticket=PositionGetTicket(i);
         if(ticket==0 || !PositionSelectByTicket(ticket))
            continue;
         if(PositionGetString(POSITION_SYMBOL)!=_Symbol ||
            (long)PositionGetInteger(POSITION_MAGIC)!=InpMagic)
            continue;

         double sl=PositionGetDouble(POSITION_SL);
         double tp=PositionGetDouble(POSITION_TP);
         if(sl>0.0)
            V33StoreInitialSL(ticket,sl);

         if(V33ModifySL(ticket,0.0,tp))
            PrintFormat("V33.20 ROLLOVER | SL REMOVED | ticket=%I64u",ticket);
      }
   }

   // 00:15 Skopje: restore the original SL on surviving positions.
   static int restore_key=-1;
   if(minute>=InpRolloverRestoreHour*60+InpRolloverRestoreMinute &&
      minute<InpRolloverStartHour*60+InpRolloverStartMinute &&
      restore_key!=day_key)
   {
      restore_key=day_key;

      for(int i=PositionsTotal()-1;i>=0;i--)
      {
         ulong ticket=PositionGetTicket(i);
         if(ticket==0 || !PositionSelectByTicket(ticket))
            continue;
         if(PositionGetString(POSITION_SYMBOL)!=_Symbol ||
            (long)PositionGetInteger(POSITION_MAGIC)!=InpMagic)
            continue;

         if(PositionGetDouble(POSITION_SL)>0.0)
            continue;

         double entry=PositionGetDouble(POSITION_PRICE_OPEN);
         double tp=PositionGetDouble(POSITION_TP);
         ENUM_POSITION_TYPE type=(ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);

         double fallback=0.0;
         if(entry>0.0 && tp>0.0)
         {
            double risk=MathAbs(tp-entry)/2.0;
            fallback=(type==POSITION_TYPE_BUY ? entry-risk : entry+risk);
         }

         double desired=V33LoadInitialSL(ticket,fallback);
         if(desired<=0.0)
            continue;

         MqlTick tick={};
         if(!SymbolInfoTick(_Symbol,tick))
            continue;

         bool breached=(type==POSITION_TYPE_BUY && desired>=tick.bid) ||
                       (type==POSITION_TYPE_SELL && desired<=tick.ask);
         if(breached)
         {
            Trade.PositionClose(ticket);
            continue;
         }

         if(V33ModifySL(ticket,desired,tp))
            PrintFormat("V33.20 ROLLOVER | SL RESTORED | ticket=%I64u | sl=%.3f",ticket,desired);
      }
   }
}

// ---------- Lifecycle processing ----------

void V33XProcessM15Bar(const MqlRates &m15[],int n15)
{
   int i=n15-1;
   if(i<20)
      return;

   datetime ts=m15[i].time;
   if(ts==g_v33_last_m15)
      return;

   // Generate confirmation events using state from the previous bar BEFORE
   // consuming the current bar's new structure/sweep event.
   for(int p=ArraySize(g_v33_pending)-1;p>=0;p--)
   {
      if(g_v33_pending[p].stage!=0 || ts<=g_v33_pending[p].origin_time)
         continue;

      g_v33_pending[p].confirmation_bars++;

      int maxbars=(g_v33_pending[p].strategy=="price_action" ? 32 : 16);
      if(g_v33_pending[p].confirmation_bars>maxbars)
      {
         V33RemovePending(p);
         continue;
      }

      string reason="";
      if(V33XConfirmForPending(g_v33_pending[p],m15,n15,i,reason))
      {
         g_v33_pending[p].stage=1;
         g_v33_pending[p].confirmation_time=ts;
         g_v33_pending[p].trigger_bars=0;
         PrintFormat("V33.20 LIFECYCLE | CONFIRMED | strategy=%s | direction=%s | origin=%s | confirmation=%s | reason=%s",
                     g_v33_pending[p].strategy,g_v33_pending[p].direction,
                     TimeToString(g_v33_pending[p].origin_time,TIME_DATE|TIME_MINUTES),
                     TimeToString(ts,TIME_DATE|TIME_MINUTES),reason);
      }
   }

   // Now advance structure/sweep state so this bar's event is available to future bars.
   V33XUpdateStructureAndSweep((MqlRates&)m15,n15,g_v33_state_m15);
}

void V33XProcessM5Bar(
   const MqlRates &m15[],int n15,
   const MqlRates &m5[],int n5
)
{
   int i=n5-1;
   if(i<24)
      return;

   datetime ts=m5[i].time;
   if(ts==g_v33_last_m5)
      return;

   for(int p=ArraySize(g_v33_pending)-1;p>=0;p--)
   {
      if(g_v33_pending[p].stage!=1)
         continue;

      bool dp=(g_v33_pending[p].strategy=="david_paul_reverse_divergence");
      if(dp ? (ts<=g_v33_pending[p].confirmation_time)
            : (ts<g_v33_pending[p].confirmation_time))
         continue;

      g_v33_pending[p].trigger_bars++;

      int maxbars=(dp ? 24 : 16);
      if(g_v33_pending[p].trigger_bars>maxbars)
      {
         V33RemovePending(p);
         continue;
      }

      string reason="";
      if(!V33XTriggerForPending(g_v33_pending[p],m5,n5,i,reason))
         continue;

      V33Signal signal;
      if(!V33XBuildSignal(g_v33_pending[p],m15,n15,m5,n5,i,reason,signal))
      {
         V33RemovePending(p);
         continue;
      }

      if(!V33IsEntryTimeAllowed(signal.trigger_time) ||
         !V33IsEntryTimeAllowed(TimeCurrent()))
      {
         V33ParityRecord(signal);
         V33RemovePending(p);
         continue;
      }

      V33ParityRecord(signal);

      if(InpEnableTrading)
      {
         if(V33ExecuteSignal(signal))
            V33RemovePending(p);
         else
            V33RemovePending(p);
      }
      else
      {
         PrintFormat("V33.20 SIGNAL | trading=OFF | strategy=%s | direction=%s | origin=%s | confirm=%s | trigger=%s | entry=%.3f | sl=%.3f | tp=%.3f | reason=%s | touches=%d",
                     signal.strategy,signal.direction,
                     TimeToString(signal.origin_time,TIME_DATE|TIME_MINUTES),
                     TimeToString(signal.confirmation_time,TIME_DATE|TIME_MINUTES),
                     TimeToString(signal.trigger_time,TIME_DATE|TIME_MINUTES),
                     signal.entry_price,signal.stop_price,signal.target_price,
                     signal.reason,signal.touches);
         V33RemovePending(p);
      }
   }

   // Advance M5 event state after all pending setups inspected.
   V33XUpdateStructureAndSweep((MqlRates&)m5,n5,g_v33_state_m5);
}

// ---------- State initialization ----------

void V33XBootstrapTF(
   MqlRates &rates[],int count,V33XTFState &s,string tf
)
{
   V33XResetTFState(s);
   if(count<10)
      return;

   // Rebuild only the recent causal state needed by the live engine. The
   // strategy windows are bounded (30 pivots / 120 bars), so older history
   // cannot affect the currently active trendline/structure state.
   int from=MathMax(0,count-220);
   for(int i=from;i<count;i++)
   {
      int n=i+1;
      // Reuse the full array and temporarily treat i as the current bar by
      // updating a one-bar view through local static references is not safe;
      // therefore use a bounded temporary prefix. 220 bars keeps startup cheap.
      MqlRates tmp[];
      ArrayResize(tmp,n-from);
      for(int k=from;k<=i;k++)
         tmp[k-from]=rates[k];
      V33XUpdateStructureAndSweep(tmp,n-from,s);
   }

   // Reconstruct current trendline candidates from recent confirmed pivots.
   // They will be updated causally on the next new bar.
   if(tf=="H1" || tf=="M15")
   {
      if(count>0)
      {
         V33XUpdateTrendlineState(rates,count,s,tf,false);
      }
   }
}

void V33XInitializeEngine(
   const MqlRates &d1[],int nd1,
   const MqlRates &h4[],int n4,
   const MqlRates &h1[],int n1,
   const MqlRates &m15[],int n15,
   const MqlRates &m5[],int n5
)
{
   ArrayFree(g_v33_pending);
   ArrayFree(g_v33_zones_h1);
   g_v33_pa_last_bull_rejection=0;
   g_v33_pa_last_bear_rejection=0;
   g_v33_pa_last_bull_outside=0;
   g_v33_pa_last_bear_outside=0;
   g_v33_pa_last_bull_engulf=0;
   g_v33_pa_last_bear_engulf=0;
   g_v33_pa_last_bull_pinbar=0;
   g_v33_pa_last_bear_pinbar=0;
   g_v33_pa_last_bull_inside_break=0;
   g_v33_pa_last_bear_inside_break=0;
   g_v33_pa_last_bull_break_retest=0;
   g_v33_pa_last_bear_break_retest=0;

   // Bootstrap H1 zones over the available causal history.
   for(int i=5;i<n1;i++)
   {
      MqlRates tmp[];
      ArrayResize(tmp,i+1);
      for(int k=0;k<=i;k++)
         tmp[k]=h1[k];
      V33XDetectNewH1Zone(tmp,i+1);
   }

   V33XBootstrapTF(h4,n4,g_v33_state_h4,"H4");
   V33XBootstrapTF(h1,n1,g_v33_state_h1,"H1");
   V33XBootstrapTF(m15,n15,g_v33_state_m15,"M15");
   V33XBootstrapTF(m5,n5,g_v33_state_m5,"M5");

   g_v33_last_d1=nd1>0 ? d1[nd1-1].time : 0;
   g_v33_last_h4=n4>0 ? h4[n4-1].time : 0;
   g_v33_last_h1=n1>0 ? h1[n1-1].time : 0;
   g_v33_last_m15=n15>0 ? m15[n15-1].time : 0;
   g_v33_last_m5=n5>0 ? m5[n5-1].time : 0;
}

// ---------- Public engine entry ----------

void V33InitializeLifecycle()
{
   ArrayFree(g_v33_pending);
   ArrayFree(g_v33_zones_h1);
   V33XResetTFState(g_v33_state_h4);
   V33XResetTFState(g_v33_state_h1);
   V33XResetTFState(g_v33_state_m15);
   V33XResetTFState(g_v33_state_m5);

   g_v33_last_d1=0;
   g_v33_last_h4=0;
   g_v33_last_h1=0;
   g_v33_last_m15=0;
   g_v33_last_m5=0;
   g_v33_engine_initialized=false;
}

void V33RunLifecycle()
{
   MqlRates d1[],h4[],h1[],m15[],m5[];
   if(!V33CopyClosedRates(PERIOD_D1,300,d1) ||
      !V33CopyClosedRates(PERIOD_H4,400,h4) ||
      !V33CopyClosedRates(PERIOD_H1,800,h1) ||
      !V33CopyClosedRates(PERIOD_M15,1200,m15) ||
      !V33CopyClosedRates(PERIOD_M5,1600,m5))
      return;

   if(!g_v33_engine_initialized)
   {
      V33InitializeEngine(
         d1,ArraySize(d1),h4,ArraySize(h4),h1,ArraySize(h1),
         m15,ArraySize(m15),m5,ArraySize(m5)
      );
      g_v33_engine_initialized=true;

      // Process the currently closed bars once so a strategy signal that is
      // already causally available at tester start is not silently lost.
      V33XUpdateTrendlineState(h1,ArraySize(h1),g_v33_state_h1,"H1",true);
      V33XUpdateTrendlineState(m15,ArraySize(m15),g_v33_state_m15,"M15",true);

      V33XProcessDPOrigin(h4,ArraySize(h4),"H4");
      V33XProcessDPOrigin(h1,ArraySize(h1),"H1");
      V33XProcessPAOrigin(d1,ArraySize(d1),h4,ArraySize(h4),h1,ArraySize(h1));

      V33XProcessM15Bar(m15,ArraySize(m15));
      V33XProcessM5Bar(m15,ArraySize(m15),m5,ArraySize(m5));
      return;
   }

   bool new_h4=(h4[ArraySize(h4)-1].time!=g_v33_last_h4);
   bool new_h1=(h1[ArraySize(h1)-1].time!=g_v33_last_h1);
   bool new_m15=(m15[ArraySize(m15)-1].time!=g_v33_last_m15);
   bool new_m5=(m5[ArraySize(m5)-1].time!=g_v33_last_m5);

   if(new_h4)
   {
      V33XUpdateStructureAndSweep(h4,ArraySize(h4),g_v33_state_h4);
      V33XProcessDPOrigin(h4,ArraySize(h4),"H4");
      g_v33_last_h4=h4[ArraySize(h4)-1].time;
   }

   if(new_h1)
   {
      V33XUpdateTrendlineState(h1,ArraySize(h1),g_v33_state_h1,"H1",true);
      V33XUpdateStructureAndSweep(h1,ArraySize(h1),g_v33_state_h1);
      V33XDetectNewH1Zone(h1,ArraySize(h1));
      V33XProcessDPOrigin(h1,ArraySize(h1),"H1");
      V33XProcessPAOrigin(d1,ArraySize(d1),h4,ArraySize(h4),h1,ArraySize(h1));
      g_v33_last_h1=h1[ArraySize(h1)-1].time;
   }

   if(new_m15)
   {
      V33XProcessM15Bar(m15,ArraySize(m15));
      V33XUpdateTrendlineState(m15,ArraySize(m15),g_v33_state_m15,"M15",true);
      g_v33_last_m15=m15[ArraySize(m15)-1].time;
   }

   if(new_m5)
   {
      V33XProcessM5Bar(m15,ArraySize(m15),m5,ArraySize(m5));
      g_v33_last_m5=m5[ArraySize(m5)-1].time;
   }
}
