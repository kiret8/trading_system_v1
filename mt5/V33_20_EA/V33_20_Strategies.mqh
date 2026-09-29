#property strict

// Native V33.20 strategy layer.
// This stage reproduces the causal parts of the Python V33 lifecycle on closed bars:
//   D1/H4/H1 context -> strategy origin -> M15 confirmation -> M5 execution.
// SMC is intentionally NOT a standalone strategy in V33.20 EA.

bool V33BullishPinbar(const MqlRates &r)
{
   double range=r.high-r.low;
   if(range<=0.0) return false;
   double body=MathAbs(r.close-r.open);
   double upper=r.high-MathMax(r.open,r.close);
   double lower=MathMin(r.open,r.close)-r.low;
   double close_pos=(r.close-r.low)/range;
   return body/range<=0.40 &&
          lower>=MathMax(2.0*body,0.50*range) &&
          close_pos>=0.65 &&
          upper<=MathMax(body,0.20*range);
}

bool V33BearishPinbar(const MqlRates &r)
{
   double range=r.high-r.low;
   if(range<=0.0) return false;
   double body=MathAbs(r.close-r.open);
   double upper=r.high-MathMax(r.open,r.close);
   double lower=MathMin(r.open,r.close)-r.low;
   double close_pos=(r.close-r.low)/range;
   return body/range<=0.40 &&
          upper>=MathMax(2.0*body,0.50*range) &&
          close_pos<=0.35 &&
          lower<=MathMax(body,0.20*range);
}

bool V33BullishReject(const MqlRates &r)
{
   double range = r.high-r.low;
   if(range <= 0.0)
      return false;
   double upper = r.high-MathMax(r.open,r.close);
   double lower = MathMin(r.open,r.close)-r.low;
   double close_location = (r.close-r.low)/range;
   return (lower/range >= 0.55 && close_location >= 0.60);
}

bool V33BearishReject(const MqlRates &r)
{
   double range = r.high-r.low;
   if(range <= 0.0)
      return false;
   double upper = r.high-MathMax(r.open,r.close);
   double lower = MathMin(r.open,r.close)-r.low;
   double close_location = (r.close-r.low)/range;
   return (upper/range >= 0.55 && close_location <= 0.40);
}

bool V33BullishEngulf(const MqlRates &prev,const MqlRates &r)
{
   return (r.close>r.open &&
           r.open<=prev.close &&
           r.close>=prev.open &&
           prev.close<prev.open);
}

bool V33BearishEngulf(const MqlRates &prev,const MqlRates &r)
{
   return (r.close<r.open &&
           r.open>=prev.close &&
           r.close<=prev.open &&
           prev.close>prev.open);
}

bool V33OutsideBar(const MqlRates &prev,const MqlRates &r)
{
   return (r.high>prev.high && r.low<prev.low);
}

bool V33InsideBreak(const MqlRates &mother,const MqlRates &inside,const MqlRates &r,bool bullish)
{
   if(inside.high>mother.high || inside.low<mother.low)
      return false;
   if(bullish)
      return r.close>mother.high;
   return r.close<mother.low;
}

bool V33PATriggerAt(const MqlRates &rates[],int count,int i,bool bullish,string &reason)
{
   reason="";
   if(i<=0 || i>=count) return false;
   if(bullish)
   {
      if(V33BullishEngulf(rates[i-1],rates[i])) {reason="m5_price_action_engulfing";return true;}
      if(V33BullishPinbar(rates[i])) {reason="m5_price_action_pinbar";return true;}
      if(V33BullishReject(rates[i])) {reason="m5_price_action_rejection";return true;}
   }
   else
   {
      if(V33BearishEngulf(rates[i-1],rates[i])) {reason="m5_price_action_engulfing";return true;}
      if(V33BearishPinbar(rates[i])) {reason="m5_price_action_pinbar";return true;}
      if(V33BearishReject(rates[i])) {reason="m5_price_action_rejection";return true;}
   }
   if(V33OutsideBar(rates[i-1],rates[i]))
   {
      double range=rates[i].high-rates[i].low;
      if(range>0.0)
      {
         double loc=(rates[i].close-rates[i].low)/range;
         if((bullish && loc>=0.60) || (!bullish && loc<=0.40))
         {reason="m5_price_action_outside";return true;}
      }
   }
   return false;
}
bool V33StructureEventAt(const MqlRates &rates[],int count,int i,bool bullish,string &reason)
{
   reason="";
   if(i<7 || i>=count) return false;
   if(bullish)
   {
      int pivot=-1;
      for(int p=i-1;p>=6;p--)
         if(V33IsPivotHigh(rates,count,p,3,3) && p+3<i){pivot=p;break;}
      if(pivot<0 || rates[i].close<=rates[pivot].high) return false;
      int confirm=pivot+3;
      for(int j=confirm;j<i;j++)
         if(rates[j].close>rates[pivot].high) return false;
      reason="m5_structure_BOS_CHOCH_bullish";
      return true;
   }
   int pivot=-1;
   for(int p=i-1;p>=6;p--)
      if(V33IsPivotLow(rates,count,p,3,3) && p+3<i){pivot=p;break;}
   if(pivot<0 || rates[i].close>=rates[pivot].low) return false;
   int confirm=pivot+3;
   for(int j=confirm;j<i;j++)
      if(rates[j].close<rates[pivot].low) return false;
   reason="m5_structure_BOS_CHOCH_bearish";
   return true;
}
bool V33FindFirstM5Trigger(
   const MqlRates &m5[],int n5,
   datetime start_time,
   bool bullish,
   int max_bars,
   int skip_first_bar,
   int &trigger_idx,
   string &reason
)
{
   int start=V33FirstAtOrAfter(m5,n5,start_time);
   if(start<0)
      return false;

   int stop_i=MathMin(n5-1,start+max_bars-1);
   for(int i=start+skip_first_bar; i<=stop_i; i++)
   {
      string why="";
      if(V33PATriggerAt(m5,n5,i,bullish,why) ||
         V33StructureEventAt(m5,n5,i,bullish,why))
      {
         trigger_idx=i;
         reason=why;
         return true;
      }
   }
   return false;
}

bool V33FindDavidPaulOrigin(
   const MqlRates &rates[],int count,int lookback_bars,int &origin_idx,bool &bullish
)
{
   origin_idx=-1;
   bullish=false;

   int first=MathMax(0,count-lookback_bars);
   int lows[2]; ArrayInitialize(lows,-1);
   int highs[2]; ArrayInitialize(highs,-1);
   int low_count=0, high_count=0;

   // Scan forward and keep the last two pivots of each side, matching Python pairing.
   for(int i=2; i<count-2; i++)
   {
      if(V33IsPivotLow(rates,count,i,2,2))
      {
         if(low_count<2)
         {
            lows[low_count]=i;
            low_count++;
         }
         else
         {
            lows[0]=lows[1];
            lows[1]=i;
         }

         if(i<first)
            continue;

         int a=lows[0], b=lows[1];
         if(low_count>=2 && a>=first)
         {
            double k1,d1,k2,d2;
            if(V33StochKDAt(rates,count,a,14,3,3,k1,d1) &&
               V33StochKDAt(rates,count,b,14,3,3,k2,d2))
            {
               double ema=V33EMAAt(rates,count,b,89);
               double prev_ema=V33EMAAt(rates,count,b-3,89);
               if(ema!=EMPTY_VALUE && prev_ema!=EMPTY_VALUE &&
                  rates[b].low>rates[a].low && k2<k1 &&
                  rates[b].close>ema && ema>prev_ema)
               {
                  // origin is confirmed only after pivot right bars.
                  int confirmed=b+2;
                  if(confirmed<count-1)
                  {
                     origin_idx=confirmed;
                     bullish=true;
                  }
               }
            }
         }
      }

      if(V33IsPivotHigh(rates,count,i,2,2))
      {
         if(high_count<2)
         {
            highs[high_count]=i;
            high_count++;
         }
         else
         {
            highs[0]=highs[1];
            highs[1]=i;
         }

         if(i<first)
            continue;

         int a=highs[0], b=highs[1];
         if(high_count>=2 && a>=first)
         {
            double k1,d1,k2,d2;
            if(V33StochKDAt(rates,count,a,14,3,3,k1,d1) &&
               V33StochKDAt(rates,count,b,14,3,3,k2,d2))
            {
               double ema=V33EMAAt(rates,count,b,89);
               double prev_ema=V33EMAAt(rates,count,b-3,89);
               if(ema!=EMPTY_VALUE && prev_ema!=EMPTY_VALUE &&
                  rates[b].high<rates[a].high && k2>k1 &&
                  rates[b].close<ema && ema<prev_ema)
               {
                  int confirmed=b+2;
                  if(confirmed<count-1)
                  {
                     origin_idx=confirmed;
                     bullish=false;
                  }
               }
            }
         }
      }
   }

   return origin_idx>=0;
}

bool V33DavidPaulSignal(
   const MqlRates &h4[],int n4,
   const MqlRates &h1[],int n1,
   const MqlRates &m15[],int n15,
   const MqlRates &m5[],int n5,
   datetime current_m5_time,
   V33Signal &out
)
{
   int origin4=-1,origin1=-1;
   bool bull4=false,bull1=false;
   bool have4=V33FindDavidPaulOrigin(h4,n4,80,origin4,bull4);
   bool have1=V33FindDavidPaulOrigin(h1,n1,120,origin1,bull1);

   datetime best_time=0;
   string best_tf="";
   bool bullish=false;
   int origin_idx=-1;

   if(have4)
   {
      best_time=h4[origin4].time;
      best_tf="H4";
      bullish=bull4;
      origin_idx=origin4;
   }
   if(have1 && h1[origin1].time>best_time)
   {
      best_time=h1[origin1].time;
      best_tf="H1";
      bullish=bull1;
      origin_idx=origin1;
   }
   if(best_time==0)
      return false;

   int start15=V33FirstAtOrAfter(m15,n15,best_time);
   if(start15<0)
      return false;

   int conf15=-1;
   int end15=MathMin(n15-1,start15+16-1);
   for(int i=start15+1;i<=end15;i++)
   {
      double k,d;
      if(V33StochKDAt(m15,n15,i,14,3,3,k,d))
      {
         if((bullish && k>d) || (!bullish && k<d))
         {
            conf15=i;
            break;
         }
      }

      if(i>=3)
      {
         double prior=bullish ? V33Highest(m15,MathMax(0,i-3),i-1)
                              : V33Lowest(m15,MathMax(0,i-3),i-1);
         if((bullish && m15[i].close>prior) || (!bullish && m15[i].close<prior))
         {
            conf15=i;
            break;
         }
      }

      if(i>=4)
      {
         int p=i-2;
         if(bullish)
         {
            bool pivot=m15[p].low<MathMin(MathMin(m15[p-2].low,m15[p-1].low),MathMin(m15[p+1].low,m15[i].low));
            if(pivot && m15[i].close>m15[i-1].high)
            {
               conf15=i;
               break;
            }
         }
         else
         {
            bool pivot=m15[p].high>MathMax(MathMax(m15[p-2].high,m15[p-1].high),MathMax(m15[p+1].high,m15[i].high));
            if(pivot && m15[i].close<m15[i-1].low)
            {
               conf15=i;
               break;
            }
         }
      }
   }

   if(conf15<0)
      return false;

   int trig=-1;
   string reason="";
   if(!V33FindFirstM5Trigger(m5,n5,m15[conf15].time,bullish,24,1,trig,reason))
      return false;

   if(m5[trig].time!=current_m5_time)
      return false;

   double entry=m5[trig].close;
   double stop=(bullish ? 0.0 : DBL_MAX);
   // Exact Python stop uses the divergence pivot extreme, not recent M5 structure.
   if(best_tf=="H4")
      stop=h4[origin_idx].low; // corrected below for bearish case
   else
      stop=h1[origin_idx].low;

   if(!bullish)
   {
      if(best_tf=="H4") stop=h4[origin_idx].high;
      else stop=h1[origin_idx].high;
   }

   double risk=MathAbs(entry-stop);
   if(risk<=0.0)
      return false;

   double target=bullish ? entry+2.0*risk : entry-2.0*risk;

   V33SetSignal(out,"david_paul_reverse_divergence",bullish ? "bullish":"bearish",
                best_time,m15[conf15].time,m5[trig].time,entry,stop,target,reason,best_tf,0);
   return true;
}

bool V33FindPAOrigin(
   const MqlRates &d1[],int nd1,
   const MqlRates &h4[],int n4,
   const MqlRates &h1[],int n1,
   int &origin_idx,bool &bullish
)
{
   origin_idx=-1;
   bullish=false;
   if(n1<60)
      return false;

   double best_time=0.0;
   int first=MathMax(2,n1-240);

   for(int i=1;i<n1;i++)
   {
      if(i<first || i>=n1)
         continue;

      bool bull=V33BullishReject(h1[i]) || V33BullishPinbar(h1[i]) || V33BullishEngulf(h1[i-1],h1[i]);
      bool bear=V33BearishReject(h1[i]) || V33BearishPinbar(h1[i]) || V33BearishEngulf(h1[i-1],h1[i]);

      if(i>=2)
      {
         bull = bull || V33InsideBreak(h1[i-2],h1[i-1],h1[i],true);
         bear = bear || V33InsideBreak(h1[i-2],h1[i-1],h1[i],false);
      }

      if(!bull && !bear)
         continue;

      double atr=V33ATRAt(h1,n1,i,14);
      if(atr==EMPTY_VALUE)
         continue;

      double tol=MathMax(0.25*atr,0.50*(h1[i].high-h1[i].low));
      bool near=false;

      // Python uses recent D1/H4/H1 highs/lows plus optional trendline/zone levels.
      int d_from=MathMax(0,nd1-20);
      int h4_from=MathMax(0,n4-30);
      int h1_from=MathMax(0,i-50);

      for(int p=d_from;p<nd1 && !near;p++)
      {
         if(bull && MathAbs(h1[i].low-d1[p].low)<=tol) near=true;
         if(bear && MathAbs(h1[i].high-d1[p].high)<=tol) near=true;
      }
      for(int p=h4_from;p<n4 && !near;p++)
      {
         if(bull && MathAbs(h1[i].low-h4[p].low)<=tol) near=true;
         if(bear && MathAbs(h1[i].high-h4[p].high)<=tol) near=true;
      }
      for(int p=h1_from;p<i && !near;p++)
      {
         if(bull && MathAbs(h1[i].low-h1[p].low)<=tol) near=true;
         if(bear && MathAbs(h1[i].high-h1[p].high)<=tol) near=true;
      }

      if(!near)
         continue;

      if((double)h1[i].time>best_time)
      {
         best_time=(double)h1[i].time;
         origin_idx=i;
         bullish=(bull && !bear);
      }
   }
   return origin_idx>=0;
}

bool V33PriceActionSignal(
   const MqlRates &d1[],int nd1,
   const MqlRates &h4[],int n4,
   const MqlRates &h1[],int n1,
   const MqlRates &m15[],int n15,
   const MqlRates &m5[],int n5,
   datetime current_m5_time,
   V33Signal &out
)
{
   int origin=-1;
   bool bullish=false;
   if(!V33FindPAOrigin(d1,nd1,h4,n4,h1,n1,origin,bullish))
      return false;

   datetime origin_time=h1[origin].time;
   int start15=V33FirstAtOrAfter(m15,n15,origin_time);
   if(start15<0)
      return false;

   int conf=-1;
   int end15=MathMin(n15-1,start15+32-1);
   for(int i=start15+1;i<=end15;i++)
   {
      string why="";
      bool pa=V33PATriggerAt(m15,n15,i,bullish,why);
      bool inside=false;
      if(i>=2)
      {
         if(bullish) inside=V33InsideBreak(m15[i-2],m15[i-1],m15[i],true);
         else inside=V33InsideBreak(m15[i-2],m15[i-1],m15[i],false);
      }
      if(pa || inside)
      {
         conf=i;
         break;
      }
   }
   if(conf<0)
      return false;

   int trig=-1;
   string reason="";
   if(!V33FindFirstM5Trigger(m5,n5,m15[conf].time,bullish,16,0,trig,reason))
      return false;

   if(m5[trig].time!=current_m5_time)
      return false;

   double entry=m5[trig].close;
   double stop=bullish ? m15[conf].low : m15[conf].high;
   double risk=MathAbs(entry-stop);
   if(risk<=0.0)
      return false;
   double target=bullish ? entry+2.0*risk : entry-2.0*risk;

   V33SetSignal(out,"price_action",bullish?"bullish":"bearish",
                origin_time,m15[conf].time,m5[trig].time,entry,stop,target,reason,"H1",0);
   return true;
}

bool V33BestTrendline(
   const MqlRates &rates[],int count,int current_idx,bool resistance,
   double &line_now,int &touches,double &strength
)
{
   line_now=0.0;
   touches=0;
   strength=0.0;
   if(current_idx<10)
      return false;

   int pivots[];
   double prices[];
   ArrayResize(pivots,0);
   ArrayResize(prices,0);

   int start=MathMax(3,current_idx-120);
   for(int p=start;p<=current_idx-4;p++)
   {
      bool ok=resistance ? V33IsPivotHigh(rates,count,p,3,3)
                         : V33IsPivotLow(rates,count,p,3,3);
      if(!ok)
         continue;
      int n=ArraySize(pivots);
      if(n>=30)
      {
         for(int j=1;j<n;j++)
         {
            pivots[j-1]=pivots[j];
            prices[j-1]=prices[j];
         }
         n=29;
         ArrayResize(pivots,n);
         ArrayResize(prices,n);
      }
      ArrayResize(pivots,n+1);
      ArrayResize(prices,n+1);
      pivots[n]=p;
      prices[n]=resistance ? rates[p].high : rates[p].low;
   }

   int n=ArraySize(pivots);
   if(n<2)
      return false;

   double best_strength=-1.0;
   double best_slope=0.0;
   double best_intercept=0.0;
   int best_touch=0;

   for(int a=0;a<n-1;a++)
   {
      for(int b=a+1;b<n;b++)
      {
         int p1=pivots[a],p2=pivots[b];
         if(p2<=p1)
            continue;
         double slope=(prices[b]-prices[a])/(double)(p2-p1);
         double intercept=prices[a]-slope*p1;
         int tc=0;
         for(int q=a;q<n;q++)
         {
            double predicted=slope*pivots[q]+intercept;
            double tol=MathMax(MathAbs(prices[q])*0.0015,1e-6);
            if(MathAbs(prices[q]-predicted)<=tol)
               tc++;
         }
         if(tc<3)
            continue;

         double lv=slope*current_idx+intercept;
         double denom=MathMax(MathAbs(rates[current_idx].close),1e-9);
         double distance=MathAbs(lv-rates[current_idx].close);
         double st=MathMin(100.0,50.0+15.0*(tc-3)+35.0/(1.0+100.0*distance/denom));
         if(st>best_strength)
         {
            best_strength=st;
            best_slope=slope;
            best_intercept=intercept;
            best_touch=tc;
         }
      }
   }

   if(best_strength<0.0)
      return false;

   line_now=best_slope*current_idx+best_intercept;
   touches=best_touch;
   strength=best_strength;
   return true;
}

bool V33TrendlineBreakAt(
   const MqlRates &rates[],int count,int i,bool &bullish,int &touches
)
{
   if(i<10)
      return false;

   double cur_line=0.0,prev_line=0.0,st=0.0,st2=0.0;
   int tc=0,tc2=0;

   if(V33BestTrendline(rates,count,i,true,cur_line,tc,st) &&
      V33BestTrendline(rates,count,i-1,true,prev_line,tc2,st2) &&
      tc>=3 && tc2>=3 &&
      rates[i-1].close<=prev_line && rates[i].close>cur_line)
   {
      bullish=true;
      touches=tc;
      return true;
   }

   if(V33BestTrendline(rates,count,i,false,cur_line,tc,st) &&
      V33BestTrendline(rates,count,i-1,false,prev_line,tc2,st2) &&
      tc>=3 && tc2>=3 &&
      rates[i-1].close>=prev_line && rates[i].close<cur_line)
   {
      bullish=false;
      touches=tc;
      return true;
   }

   return false;
}

bool V33TrendlineSignal(
   const MqlRates &h1[],int n1,
   const MqlRates &m15[],int n15,
   const MqlRates &m5[],int n5,
   datetime current_m5_time,
   V33Signal &out
)
{
   // We scan only the recent causal origin window. H1 origins have up to 16 M15
   // confirmation bars; M15 origins use the same downstream confirmation role.
   int max_h1=MathMin(n1-1,90);
   for(int i=MathMax(10,n1-max_h1);i<n1;i++)
   {
      bool bull=false;
      int tc=0;
      if(!V33TrendlineBreakAt(h1,n1,i,bull,tc))
         continue;

      datetime origin=h1[i].time;
      int s=V33FirstAtOrAfter(m15,n15,origin);
      if(s<0)
         continue;

      int conf=-1;
      int end=MathMin(n15-1,s+16-1);
      for(int j=s+1;j<=end;j++)
      {
         string why="";
         if(V33PATriggerAt(m15,n15,j,bull,why) ||
            V33StructureEventAt(m15,n15,j,bull,why))
         {
            conf=j;
            break;
         }
      }
      if(conf<0)
         continue;

      int trig=-1; string why2="";
      if(!V33FindFirstM5Trigger(m5,n5,m15[conf].time,bull,16,0,trig,why2))
         continue;
      if(m5[trig].time!=current_m5_time)
         continue;

      double entry=m5[trig].close;
      double stop=bull ? V33Lowest(m5,MathMax(0,trig-11),trig)
                       : V33Highest(m5,MathMax(0,trig-11),trig);
      double risk=MathAbs(entry-stop);
      if(risk<=0.0)
         continue;
      double target=bull ? entry+2.0*risk : entry-2.0*risk;

      V33SetSignal(out,"trendline_break",bull?"bullish":"bearish",origin,m15[conf].time,
                   m5[trig].time,entry,stop,target,why2,"H1",tc);
      return true;
   }

   // M15-origin path.
   int start_m15=MathMax(10,n15-100);
   for(int i=start_m15;i<n15;i++)
   {
      bool bull=false;
      int tc=0;
      if(!V33TrendlineBreakAt(m15,n15,i,bull,tc))
         continue;

      int conf=i+1;
      if(conf>=n15)
         continue;

      int conf2=-1;
      int end=MathMin(n15-1,i+16);
      for(int j=conf;j<=end;j++)
      {
         string why="";
         if(V33PATriggerAt(m15,n15,j,bull,why) ||
            V33StructureEventAt(m15,n15,j,bull,why))
         {
            conf2=j;
            break;
         }
      }
      if(conf2<0)
         continue;

      int trig=-1; string why2="";
      if(!V33FindFirstM5Trigger(m5,n5,m15[conf2].time,bull,16,0,trig,why2))
         continue;
      if(m5[trig].time!=current_m5_time)
         continue;

      double entry=m5[trig].close;
      double stop=bull ? V33Lowest(m5,MathMax(0,trig-11),trig)
                       : V33Highest(m5,MathMax(0,trig-11),trig);
      double risk=MathAbs(entry-stop);
      if(risk<=0.0)
         continue;
      double target=bull ? entry+2.0*risk : entry-2.0*risk;

      V33SetSignal(out,"trendline_break",bull?"bullish":"bearish",m15[i].time,m15[conf2].time,
                   m5[trig].time,entry,stop,target,why2,"M15",tc);
      return true;
   }

   return false;
}
