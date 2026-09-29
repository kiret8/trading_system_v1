#property strict

// V33.20 full native lifecycle + execution engine.
// Causal state machine:
//   origin -> M15 confirmation -> M5 trigger -> broker-native market execution.
//
// Enabled strategies:
//   David Paul reverse divergence, Price Action, Trendline Break.
//
// The historical Python pipeline may retain a pivot timestamp as its lifecycle
// origin. The native EA acts causally: a pivot/divergence becomes eligible only
// after the required right-side bars have closed. This avoids look-ahead live.

struct V33PendingSetup
{
   string   strategy;
   string   direction;
   string   setup_tf;
   string   origin_reason;
   datetime origin_time;
   datetime confirmation_time;
   double   stop_price;
   int      touches;
   int      stage;          // 0=waiting confirmation, 1=waiting M5 trigger
   int      confirm_bars;
   int      trigger_bars;
};

V33PendingSetup g_v33_pending[];
datetime g_v33_last_h1=0;
datetime g_v33_last_h4=0;
datetime g_v33_last_m15=0;
datetime g_v33_last_m5=0;
int g_v33_day_rollover_key=-1;
int g_v33_day_restore_key=-1;

string V33GVName(ulong ticket)
{
   return StringFormat("V33.20.SL.%I64u",ticket);
}

void V33StoreInitialSL(ulong ticket,double sl)
{
   if(ticket==0 || sl<=0.0)
      return;
   GlobalVariableSet(V33GVName(ticket),sl);
}

double V33LoadInitialSL(ulong ticket,double fallback)
{
   string name=V33GVName(ticket);
   if(GlobalVariableCheck(name))
      return GlobalVariableGet(name);
   return fallback;
}

double V33MedianPriorRanges(const MqlRates &rates[],int count,int i,int lookback=20)
{
   if(i<lookback || i>=count) return EMPTY_VALUE;
   double v[]; ArrayResize(v,lookback);
   for(int j=0;j<lookback;j++) v[j]=MathMax(rates[i-lookback+j].high-rates[i-lookback+j].low,0.0);
   for(int a=1;a<lookback;a++)
   {
      double key=v[a]; int b=a-1;
      while(b>=0 && v[b]>key){v[b+1]=v[b];b--;}
      v[b+1]=key;
   }
   return ((lookback%2)!=0) ? v[lookback/2] : 0.5*(v[lookback/2-1]+v[lookback/2]);
}

bool V33SMCFairValueGapAt(const MqlRates &rates[],int count,int i,bool bullish)
{
   if(i<2 || i>=count) return false;
   return bullish ? rates[i].low>rates[i-2].high : rates[i].high<rates[i-2].low;
}

bool V33SMCDisplacementAt(const MqlRates &rates[],int count,int i,bool bullish)
{
   if(i<20 || i>=count) return false;
   double range=rates[i].high-rates[i].low;
   if(range<=0.0) return false;
   double body=MathAbs(rates[i].close-rates[i].open);
   double med=V33MedianPriorRanges(rates,count,i,20);
   if(med==EMPTY_VALUE || med<=0.0) return false;
   bool dir=bullish ? rates[i].close>rates[i].open : rates[i].close<rates[i].open;
   return dir && range>=1.50*med && body/range>=0.60;
}

bool V33SMCOrderBlockCandidateAt(const MqlRates &rates[],int count,int i,bool bullish)
{
   if(i<=0 || i>=count || !V33SMCDisplacementAt(rates,count,i,bullish)) return false;
   return bullish ? rates[i-1].close<rates[i-1].open : rates[i-1].close>rates[i-1].open;
}

bool V33SMCLiquiditySweepAt(const MqlRates &rates[],int count,int i,bool bullish)
{
   if(i<8 || i>=count) return false;
   int pivot=-1;
   if(bullish)
   {
      for(int p=i-1;p>=6;p--) if(V33IsPivotLow(rates,count,p,3,3)){pivot=p;break;}
      if(pivot<0 || pivot+3>=i || rates[i].low>=rates[pivot].low) return false;
      for(int j=pivot+3;j<i;j++)
         if(rates[j].low<rates[pivot].low && rates[j].close>rates[pivot].low) return false;
      return rates[i].close>rates[pivot].low;
   }
   for(int p=i-1;p>=6;p--) if(V33IsPivotHigh(rates,count,p,3,3)){pivot=p;break;}
   if(pivot<0 || pivot+3>=i || rates[i].high<=rates[pivot].high) return false;
   for(int j=pivot+3;j<i;j++)
      if(rates[j].high>rates[pivot].high && rates[j].close<rates[pivot].high) return false;
   return rates[i].close<rates[pivot].high;
}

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

void V33AddPending(
   string strategy,
   string direction,
   string setup_tf,
   datetime origin_time,
   string origin_reason,
   double stop_price,
   int touches=0
)
{
   if(origin_time<=0)
      return;

   // Setup-reading gate is evaluated at the causal origin timestamp.
   if(!V33IsEntryTimeAllowed(origin_time))
      return;

   for(int i=0;i<ArraySize(g_v33_pending);i++)
   {
      if(g_v33_pending[i].strategy==strategy &&
         g_v33_pending[i].direction==direction &&
         g_v33_pending[i].setup_tf==setup_tf &&
         g_v33_pending[i].origin_time==origin_time)
         return;
   }

   int n=ArraySize(g_v33_pending);
   ArrayResize(g_v33_pending,n+1);
   g_v33_pending[n].strategy=strategy;
   g_v33_pending[n].direction=direction;
   g_v33_pending[n].setup_tf=setup_tf;
   g_v33_pending[n].origin_reason=origin_reason;
   g_v33_pending[n].origin_time=origin_time;
   g_v33_pending[n].confirmation_time=0;
   g_v33_pending[n].stop_price=stop_price;
   g_v33_pending[n].touches=touches;
   g_v33_pending[n].stage=0;
   g_v33_pending[n].confirm_bars=0;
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

bool V33FindPreviousPivotLow(const MqlRates &rates[],int count,int b,int &a)
{
   a=-1;
   for(int p=b-1;p>=2;p--)
   {
      if(V33IsPivotLow(rates,count,p,2,2))
      {
         a=p;
         return true;
      }
   }
   return false;
}

bool V33FindPreviousPivotHigh(const MqlRates &rates[],int count,int b,int &a)
{
   a=-1;
   for(int p=b-1;p>=2;p--)
   {
      if(V33IsPivotHigh(rates,count,p,2,2))
      {
         a=p;
         return true;
      }
   }
   return false;
}

bool V33DetectDPAtLatest(
   const MqlRates &rates[],int count,
   bool &bullish,datetime &origin_time,double &stop_price,string &reason
)
{
   bullish=false;
   origin_time=0;
   stop_price=0.0;
   reason="";

   int b=count-3;
   if(b<4)
      return false;

   int a=-1;

   if(V33IsPivotLow(rates,count,b,2,2) &&
      V33FindPreviousPivotLow(rates,count,b,a) &&
      b-a<=24)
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
            bullish=true;
            origin_time=rates[b].time;
            stop_price=rates[b].low;
            reason="david_paul_reverse_bullish";
            return true;
         }
      }
   }

   if(V33IsPivotHigh(rates,count,b,2,2) &&
      V33FindPreviousPivotHigh(rates,count,b,a) &&
      b-a<=24)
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
            bullish=false;
            origin_time=rates[b].time;
            stop_price=rates[b].high;
            reason="david_paul_reverse_bearish";
            return true;
         }
      }
   }

   return false;
}

bool V33PatternDirectionAt(const MqlRates &rates[],int count,int i,bool bullish,string &reason)
{
   reason="";
   if(i<=0 || i>=count) return false;
   if(bullish)
   {
      if(V33BullishEngulf(rates[i-1],rates[i])) {reason="price_action_engulfing";return true;}
      if(V33BullishPinbar(rates[i])) {reason="price_action_pinbar";return true;}
      if(V33BullishReject(rates[i])) {reason="price_action_rejection";return true;}
   }
   else
   {
      if(V33BearishEngulf(rates[i-1],rates[i])) {reason="price_action_engulfing";return true;}
      if(V33BearishPinbar(rates[i])) {reason="price_action_pinbar";return true;}
      if(V33BearishReject(rates[i])) {reason="price_action_rejection";return true;}
   }
   if(V33OutsideBar(rates[i-1],rates[i]))
   {
      double range=rates[i].high-rates[i].low;
      if(range>0.0)
      {
         double loc=(rates[i].close-rates[i].low)/range;
         if((bullish && loc>=0.60) || (!bullish && loc<=0.40))
         {reason="price_action_outside";return true;}
      }
   }
   return false;
}
bool V33FindLatestPAOrigin(
   const MqlRates &d1[],int nd1,
   const MqlRates &h4[],int n4,
   const MqlRates &h1[],int n1,
   bool &bullish,datetime &origin_time,double &stop_price,string &reason
)
{
   bullish=false;
   origin_time=0;
   stop_price=0.0;
   reason="";

   int i=n1-1;
   if(i<60)
      return false;

   bool bull=V33BullishReject(h1[i]) || V33BullishEngulf(h1[i-1],h1[i]);
   bool bear=V33BearishReject(h1[i]) || V33BearishEngulf(h1[i-1],h1[i]);

   if(i>=2)
   {
      bull = bull || V33InsideBreak(h1[i-2],h1[i-1],h1[i],true);
      bear = bear || V33InsideBreak(h1[i-2],h1[i-1],h1[i],false);
   }

   if(!bull && !bear)
      return false;
   if(bull && bear)
      return false;

   double atr=V33ATRAt(h1,n1,i,14);
   if(atr==EMPTY_VALUE)
      return false;

   double tol=MathMax(0.25*atr,0.50*(h1[i].high-h1[i].low));
   double anchor=bull ? h1[i].low : h1[i].high;
   bool near=false;

   int d_from=MathMax(0,nd1-20);
   int h4_from=MathMax(0,n4-30);
   int h1_from=MathMax(0,i-50);

   for(int p=d_from;p<nd1 && !near;p++)
   {
      if(bull)
      {
         if(MathAbs(anchor-d1[p].low)<=tol || MathAbs(anchor-d1[p].high)<=tol)
            near=true;
      }
      else
      {
         if(MathAbs(anchor-d1[p].low)<=tol || MathAbs(anchor-d1[p].high)<=tol)
            near=true;
      }
   }

   for(int p=h4_from;p<n4 && !near;p++)
   {
      if(bull)
      {
         if(MathAbs(anchor-h4[p].low)<=tol || MathAbs(anchor-h4[p].high)<=tol)
            near=true;
      }
      else
      {
         if(MathAbs(anchor-h4[p].low)<=tol || MathAbs(anchor-h4[p].high)<=tol)
            near=true;
      }
   }

   for(int p=h1_from;p<i && !near;p++)
   {
      if(bull)
      {
         if(MathAbs(anchor-h1[p].low)<=tol || MathAbs(anchor-h1[p].high)<=tol)
            near=true;
      }
      else
      {
         if(MathAbs(anchor-h1[p].low)<=tol || MathAbs(anchor-h1[p].high)<=tol)
            near=true;
      }
   }

   if(!near)
      return false;

   bullish=bull;
   origin_time=h1[i].time;
   stop_price=bull ? h1[i].low : h1[i].high;
   reason=bull ? "price_action_h1_bullish" : "price_action_h1_bearish";
   return true;
}

bool V33ConfirmDPAt(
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
         bool pivot=m15[p].low<MathMin(
            MathMin(m15[p-2].low,m15[p-1].low),
            MathMin(m15[p+1].low,m15[i].low)
         );
         if(pivot && m15[i].close>m15[i-1].high)
         {
            reason="m15_four_bar_fractal_reversal";
            return true;
         }
      }
      else
      {
         bool pivot=m15[p].high>MathMax(
            MathMax(m15[p-2].high,m15[p-1].high),
            MathMax(m15[p+1].high,m15[i].high)
         );
         if(pivot && m15[i].close<m15[i-1].low)
         {
            reason="m15_four_bar_fractal_reversal";
            return true;
         }
      }
   }

   return false;
}

bool V33ConfirmPAAt(
   const MqlRates &m15[],int n15,int i,bool bullish,string &reason
)
{
   return V33PatternDirectionAt(m15,n15,i,bullish,reason);
}
bool V33ConfirmTrendlineAt(
   const MqlRates &m15[],int n15,int i,bool bullish,string &reason
)
{
   if(V33PatternDirectionAt(m15,n15,i,bullish,reason))
      return true;
   if(V33SMCLiquiditySweepAt(m15,n15,i,bullish))
   {reason="m15_smc_liquidity_sweep";return true;}
   if(V33SMCDisplacementAt(m15,n15,i,bullish))
   {reason="m15_smc_displacement";return true;}
   if(V33SMCFairValueGapAt(m15,n15,i,bullish))
   {reason="m15_smc_fvg";return true;}
   if(V33SMCOrderBlockCandidateAt(m15,n15,i,bullish))
   {reason="m15_smc_order_block_candidate";return true;}
   return V33StructureEventAt(m15,n15,i,bullish,reason);
}
bool V33TriggerDPAt(
   const MqlRates &m5[],int n5,int i,bool bullish,string &reason
)
{
   reason="";
   if(i<4)
      return false;

   double prior=bullish ? V33Highest(m5,i-3,i-1)
                        : V33Lowest(m5,i-3,i-1);
   if((bullish && m5[i].close>prior) ||
      (!bullish && m5[i].close<prior))
   {
      reason="m5_short_term_swing_break";
      return true;
   }

   int p=i-2;
   if(bullish)
   {
      bool pivot=m5[p].low<MathMin(
         MathMin(m5[p-2].low,m5[p-1].low),
         MathMin(m5[p+1].low,m5[i].low)
      );
      if(pivot && m5[i].close>m5[i-1].high)
      {
         reason="m5_four_bar_fractal_reversal";
         return true;
      }
   }
   else
   {
      bool pivot=m5[p].high>MathMax(
         MathMax(m5[p-2].high,m5[p-1].high),
         MathMax(m5[p+1].high,m5[i].high)
      );
      if(pivot && m5[i].close<m5[i-1].low)
      {
         reason="m5_four_bar_fractal_reversal";
         return true;
      }
   }

   return false;
}

bool V33TriggerGenericAt(
   const MqlRates &m5[],int n5,int i,bool bullish,string &reason
)
{
   return V33PatternDirectionAt(m5,n5,i,bullish,reason) ||
          V33StructureEventAt(m5,n5,i,bullish,reason);
}

bool V33HasOpenSameStrategy(string strategy,string direction)
{
   // The Python pipeline permits concurrent setups/positions; this function is
   // deliberately not used as a global strategy lock. MaxPositions is the only
   // execution-count gate.
   return false;
}

bool V33DetectStrategyOrigins(
   const MqlRates &d1[],int nd1,
   const MqlRates &h4[],int n4,
   const MqlRates &h1[],int n1,
   const MqlRates &m15[],int n15
)
{
   bool bull=false;
   datetime ot=0;
   double sl=0.0;
   string why="";

   if(V33DetectDPAtLatest(h4,n4,bull,ot,sl,why))
      V33AddPending("david_paul_reverse_divergence",bull?"bullish":"bearish","H4",ot,why,sl,0);

   if(V33DetectDPAtLatest(h1,n1,bull,ot,sl,why))
      V33AddPending("david_paul_reverse_divergence",bull?"bullish":"bearish","H1",ot,why,sl,0);

   if(V33FindLatestPAOrigin(d1,nd1,h4,n4,h1,n1,bull,ot,sl,why))
      V33AddPending("price_action",bull?"bullish":"bearish","H1",ot,why,sl,0);

   bool tl_bull=false;
   int touches=0;

   if(n1>=20 && V33TrendlineBreakAt(h1,n1,n1-1,tl_bull,touches))
      V33AddPending("trendline_break",tl_bull?"bullish":"bearish","H1",
                    h1[n1-1].time,"trendline_break",0.0,MathMax(3,touches));

   if(n15>=20 && V33TrendlineBreakAt(m15,n15,n15-1,tl_bull,touches))
      V33AddPending("trendline_break",tl_bull?"bullish":"bearish","M15",
                    m15[n15-1].time,"trendline_break",0.0,MathMax(3,touches));

   return true;
}

int V33PendingConfirmationMax(const V33PendingSetup &p)
{
   return p.strategy=="price_action" ? 32 : 16;
}

int V33PendingTriggerMax(const V33PendingSetup &p)
{
   return p.strategy=="david_paul_reverse_divergence" ? 24 : 16;
}

bool V33CheckConfirmation(
   const V33PendingSetup &p,
   const MqlRates &m15[],int n15,int i,string &reason
)
{
   if(p.strategy=="david_paul_reverse_divergence")
      return V33ConfirmDPAt(m15,n15,i,p.direction=="bullish",reason);

   if(p.strategy=="price_action")
      return V33ConfirmPAAt(m15,n15,i,p.direction=="bullish",reason);

   return V33ConfirmTrendlineAt(m15,n15,i,p.direction=="bullish",reason);
}

bool V33CheckTrigger(
   const V33PendingSetup &p,
   const MqlRates &m5[],int n5,int i,string &reason
)
{
   if(p.strategy=="david_paul_reverse_divergence")
      return V33TriggerDPAt(m5,n5,i,p.direction=="bullish",reason);

   if(V33PatternDirectionAt(m5,n5,i,p.direction=="bullish",reason))
      return true;
   if(V33SMCLiquiditySweepAt(m5,n5,i,p.direction=="bullish"))
   {reason="m5_smc_liquidity_sweep";return true;}
   if(V33SMCDisplacementAt(m5,n5,i,p.direction=="bullish"))
   {reason="m5_smc_displacement";return true;}
   if(V33SMCFairValueGapAt(m5,n5,i,p.direction=="bullish"))
   {reason="m5_smc_fvg";return true;}
   if(V33SMCOrderBlockCandidateAt(m5,n5,i,p.direction=="bullish"))
   {reason="m5_smc_order_block_candidate";return true;}
   return V33StructureEventAt(m5,n5,i,p.direction=="bullish",reason);
}

double V33StopForTrigger(
   const V33PendingSetup &p,
   const MqlRates &m15[],int n15,
   const MqlRates &m5[],int n5,int i
)
{
   if(p.strategy=="david_paul_reverse_divergence")
      return p.stop_price;

   if(p.strategy=="price_action")
   {
      int conf_idx=V33LastIndexAtOrBefore(m15,n15,p.confirmation_time);
      if(conf_idx>=0)
         return p.direction=="bullish" ? m15[conf_idx].low : m15[conf_idx].high;
   }

   int from=MathMax(0,i-11);
   return p.direction=="bullish" ? V33Lowest(m5,from,i)
                                 : V33Highest(m5,from,i);
}

bool V33BuildSignal(
   const V33PendingSetup &p,
   const MqlRates &m15[],int n15,
   const MqlRates &m5[],int n5,int i,
   string trigger_reason,
   V33Signal &out
)
{
   double entry=m5[i].close;
   double stop=V33StopForTrigger(p,m15,n15,m5,n5,i);
   if(entry<=0.0 || stop<=0.0)
      return false;

   double risk=MathAbs(entry-stop);
   if(risk<=0.0)
      return false;

   if(p.direction=="bullish" && stop>=entry)
      return false;
   if(p.direction=="bearish" && stop<=entry)
      return false;

   double target=p.direction=="bullish" ? entry+2.0*risk : entry-2.0*risk;

   V33SetSignal(out,p.strategy,p.direction,p.origin_time,p.confirmation_time,
                m5[i].time,entry,stop,target,trigger_reason,p.setup_tf,p.touches);
   return true;
}

int V33CountPositions()
{
   int count=0;
   for(int i=0;i<PositionsTotal();i++)
   {
      ulong ticket=PositionGetTicket(i);
      if(ticket==0 || !PositionSelectByTicket(ticket))
         continue;
      if(PositionGetString(POSITION_SYMBOL)==_Symbol &&
         (long)PositionGetInteger(POSITION_MAGIC)==InpMagic)
         count++;
   }
   return count;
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
   if(!InpEnableTrading)
      return false;

   if(V33CountPositions()>=InpMaxPositions)
      return false;

   datetime now_server=TimeCurrent();
   if(!V33IsEntryTimeAllowed(now_server))
      return false;

   MqlTick tick={};
   if(!SymbolInfoTick(_Symbol,tick))
      return false;

   bool bullish=(signal.direction=="bullish");
   double entry=bullish ? tick.ask : tick.bid;
   double stop=signal.stop_price;

   if(entry<=0.0 || stop<=0.0)
      return false;

   if(bullish && stop>=entry)
      return false;
   if(!bullish && stop<=entry)
      return false;

   double risk_distance=MathAbs(entry-stop);
   double target=bullish ? entry+2.0*risk_distance : entry-2.0*risk_distance;

   int digits=(int)SymbolInfoInteger(_Symbol,SYMBOL_DIGITS);
   stop=NormalizeDouble(stop,digits);
   target=NormalizeDouble(target,digits);

   double volume=V33VolumeForRisk(entry,stop,InpRiskFraction);
   if(volume<=0.0)
      return false;

   if(!V33RiskWithinHardCap(entry,stop,volume))
   {
      Print("V33.20 EXECUTION SKIP | hard 1% risk cap");
      return false;
   }

   ENUM_ORDER_TYPE order_type=bullish ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
   if(!V33MarginSufficient(order_type,volume,entry))
   {
      Print("V33.20 EXECUTION SKIP | insufficient free margin");
      return false;
   }

   string comment=StringFormat("V33.20|%s|%s",signal.strategy,signal.setup_tf);

   bool sent=bullish
      ? Trade.Buy(volume,_Symbol,0.0,stop,target,comment)
      : Trade.Sell(volume,_Symbol,0.0,stop,target,comment);

   if(!sent)
   {
      PrintFormat("V33.20 ORDER FAILED | strategy=%s | direction=%s | retcode=%u | volume=%.8f",
                  signal.strategy,signal.direction,Trade.ResultRetcode(),volume);
      return false;
   }

   ulong ticket=0;
   long best_time_msc=-1;
   for(int i=0;i<PositionsTotal();i++)
   {
      ulong candidate=PositionGetTicket(i);
      if(candidate==0 || !PositionSelectByTicket(candidate))
         continue;
      if(PositionGetString(POSITION_SYMBOL)!=_Symbol)
         continue;
      if((long)PositionGetInteger(POSITION_MAGIC)!=InpMagic)
         continue;
      long tmsc=PositionGetInteger(POSITION_TIME_MSC);
      if(tmsc>best_time_msc)
      {
         best_time_msc=tmsc;
         ticket=candidate;
      }
   }

   if(ticket>0)
      V33StoreInitialSL(ticket,stop);

   PrintFormat("V33.20 ORDER OPEN | strategy=%s | direction=%s | ticket=%I64u | volume=%.8f | entry=%.3f | sl=%.3f | tp=%.3f | trigger=%s",
               signal.strategy,signal.direction,ticket,volume,entry,stop,target,
               TimeToString(signal.trigger_time,TIME_DATE|TIME_MINUTES));

   return true;
}

void V33ManageOpenPositions()
{
   datetime server_now=TimeCurrent();
   datetime skopje=V33ServerToSkopje(server_now);

   MqlDateTime dt={};
   TimeToStruct(skopje,dt);
   int day_key=dt.year*10000+dt.mon*100+dt.day;
   int minute=dt.hour*60+dt.min;

   if(V33NewsForceCloseDue(server_now,InpNewsExitMinutes))
   {
      for(int i=PositionsTotal()-1;i>=0;i--)
      {
         ulong ticket=PositionGetTicket(i);
         if(ticket==0 || !PositionSelectByTicket(ticket))
            continue;
         if(PositionGetString(POSITION_SYMBOL)!=_Symbol)
            continue;
         if((long)PositionGetInteger(POSITION_MAGIC)!=InpMagic)
            continue;

         if(Trade.PositionClose(ticket))
            PrintFormat("V33.20 NEWS FORCE CLOSE | ticket=%I64u",ticket);
         else
            PrintFormat("V33.20 NEWS FORCE CLOSE FAILED | ticket=%I64u | retcode=%u",
                        ticket,Trade.ResultRetcode());
      }
   }

   // 22:45 Europe/Skopje: remove SL and persist it.
   if(minute>=InpRolloverStartHour*60+InpRolloverStartMinute &&
      g_v33_day_rollover_key!=day_key)
   {
      g_v33_day_rollover_key=day_key;

      for(int i=PositionsTotal()-1;i>=0;i--)
      {
         ulong ticket=PositionGetTicket(i);
         if(ticket==0 || !PositionSelectByTicket(ticket))
            continue;
         if(PositionGetString(POSITION_SYMBOL)!=_Symbol)
            continue;
         if((long)PositionGetInteger(POSITION_MAGIC)!=InpMagic)
            continue;

         double sl=PositionGetDouble(POSITION_SL);
         double tp=PositionGetDouble(POSITION_TP);

         if(sl>0.0)
            V33StoreInitialSL(ticket,sl);

         if(Trade.PositionModify(ticket,0.0,tp))
            PrintFormat("V33.20 ROLLOVER | SL REMOVED | ticket=%I64u",ticket);
      }
   }

   // 00:15 Europe/Skopje: restore original SL.
   if(minute>=InpRolloverRestoreHour*60+InpRolloverRestoreMinute &&
      minute<InpRolloverStartHour*60+InpRolloverStartMinute &&
      g_v33_day_restore_key!=day_key)
   {
      g_v33_day_restore_key=day_key;

      for(int i=PositionsTotal()-1;i>=0;i--)
      {
         ulong ticket=PositionGetTicket(i);
         if(ticket==0 || !PositionSelectByTicket(ticket))
            continue;
         if(PositionGetString(POSITION_SYMBOL)!=_Symbol)
            continue;
         if((long)PositionGetInteger(POSITION_MAGIC)!=InpMagic)
            continue;

         if(PositionGetDouble(POSITION_SL)>0.0)
            continue;

         double entry=PositionGetDouble(POSITION_PRICE_OPEN);
         double tp=PositionGetDouble(POSITION_TP);
         ENUM_POSITION_TYPE type=(ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);

         double fallback=0.0;
         if(tp>0.0 && entry>0.0)
         {
            double risk=MathAbs(tp-entry)/2.0;
            fallback=(type==POSITION_TYPE_BUY) ? entry-risk : entry+risk;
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
            PrintFormat("V33.20 ROLLOVER RESTORE | stored SL breached | closing ticket=%I64u",ticket);
            Trade.PositionClose(ticket);
            continue;
         }

         if(Trade.PositionModify(ticket,desired,tp))
            PrintFormat("V33.20 ROLLOVER | SL RESTORED | ticket=%I64u | sl=%.3f",ticket,desired);
         else
            PrintFormat("V33.20 ROLLOVER RESTORE FAILED | ticket=%I64u | retcode=%u",
                        ticket,Trade.ResultRetcode());
      }
   }
}

void V33ProcessM15Bar(const MqlRates &m15[],int n15)
{
   int i=n15-1;
   if(i<10)
      return;

   datetime bar_time=m15[i].time;
   if(bar_time==g_v33_last_m15)
      return;
   g_v33_last_m15=bar_time;

   for(int p=ArraySize(g_v33_pending)-1;p>=0;p--)
   {
      if(g_v33_pending[p].stage!=0)
         continue;
      if(bar_time<=g_v33_pending[p].origin_time)
         continue;

      g_v33_pending[p].confirm_bars++;

      if(g_v33_pending[p].confirm_bars>V33PendingConfirmationMax(g_v33_pending[p]))
      {
         V33RemovePending(p);
         continue;
      }

      string reason="";
      if(V33CheckConfirmation(g_v33_pending[p],m15,n15,i,reason))
      {
         g_v33_pending[p].stage=1;
         g_v33_pending[p].confirmation_time=bar_time;
         g_v33_pending[p].trigger_bars=0;

         if(g_v33_pending[p].strategy=="price_action")
            g_v33_pending[p].stop_price=(g_v33_pending[p].direction=="bullish" ? m15[i].low : m15[i].high);

         PrintFormat("V33.20 LIFECYCLE | CONFIRMED | strategy=%s | direction=%s | origin=%s | confirmation=%s | reason=%s",
                     g_v33_pending[p].strategy,g_v33_pending[p].direction,
                     TimeToString(g_v33_pending[p].origin_time,TIME_DATE|TIME_MINUTES),
                     TimeToString(bar_time,TIME_DATE|TIME_MINUTES),reason);
      }
   }
}

void V33ProcessM5Bar(
   const MqlRates &m15[],int n15,
   const MqlRates &m5[],int n5
)
{
   int i=n5-1;
   if(i<20)
      return;

   datetime bar_time=m5[i].time;
   if(bar_time==g_v33_last_m5)
      return;
   g_v33_last_m5=bar_time;

   for(int p=ArraySize(g_v33_pending)-1;p>=0;p--)
   {
      if(g_v33_pending[p].stage!=1)
         continue;

      bool dp=(g_v33_pending[p].strategy=="david_paul_reverse_divergence");
      if(dp ? (bar_time<=g_v33_pending[p].confirmation_time)
            : (bar_time<g_v33_pending[p].confirmation_time))
         continue;

      g_v33_pending[p].trigger_bars++;

      if(g_v33_pending[p].trigger_bars>V33PendingTriggerMax(g_v33_pending[p]))
      {
         V33RemovePending(p);
         continue;
      }

      string reason="";
      if(!V33CheckTrigger(g_v33_pending[p],m5,n5,i,reason))
         continue;

      V33Signal signal;
      if(!V33BuildSignal(g_v33_pending[p],m15,n15,m5,n5,i,reason,signal))
      {
         V33RemovePending(p);
         continue;
      }

      if(!V33IsEntryTimeAllowed(bar_time) || !V33IsEntryTimeAllowed(TimeCurrent()))
      {
         PrintFormat("V33.20 LIFECYCLE | TRIGGER BLOCKED | strategy=%s | time=%s",
                     signal.strategy,TimeToString(bar_time,TIME_DATE|TIME_MINUTES));
         V33RemovePending(p);
         continue;
      }

      V33ParityRecord(signal);

      if(InpEnableTrading)
      {
         if(V33ExecuteSignal(signal))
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
}

void V33InitializeLifecycle()
{
   ArrayFree(g_v33_pending);
   g_v33_last_h1=0;
   g_v33_last_h4=0;
   g_v33_last_m15=0;
   g_v33_last_m5=0;
   g_v33_day_rollover_key=-1;
   g_v33_day_restore_key=-1;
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

   datetime newest_h4=h4[ArraySize(h4)-1].time;
   datetime newest_h1=h1[ArraySize(h1)-1].time;
   datetime newest_m15=m15[ArraySize(m15)-1].time;
   datetime newest_m5=m5[ArraySize(m5)-1].time;

   bool first_run=(g_v33_last_h4==0);
   bool new_h4=(newest_h4!=g_v33_last_h4);
   bool new_h1=(newest_h1!=g_v33_last_h1);
   bool new_m15=(newest_m15!=g_v33_last_m15);
   bool new_m5=(newest_m5!=g_v33_last_m5);

   if(first_run)
   {
      g_v33_last_h4=newest_h4;
      g_v33_last_h1=newest_h1;
      g_v33_last_m15=newest_m15;
      g_v33_last_m5=newest_m5;
      return;
   }

   if(new_h4 || new_h1 || new_m15)
      V33DetectStrategyOrigins(d1,ArraySize(d1),h4,ArraySize(h4),h1,ArraySize(h1),m15,ArraySize(m15));

   if(new_h4)  g_v33_last_h4=newest_h4;
   if(new_h1)  g_v33_last_h1=newest_h1;

   if(new_m15)
      V33ProcessM15Bar(m15,ArraySize(m15));

   if(new_m15)  g_v33_last_m15=newest_m15;
   if(new_m5)
      V33ProcessM5Bar(m15,ArraySize(m15),m5,ArraySize(m5));
   if(new_m5)   g_v33_last_m5=newest_m5;
}
