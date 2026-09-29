#property strict

// Native V33.20 strategy layer.
// This stage reproduces the causal parts of the Python V33 lifecycle on closed bars:
//   D1/H4/H1 context -> strategy origin -> M15 confirmation -> M5 execution.
// SMC is intentionally NOT a standalone strategy in V33.20 EA.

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

bool V33BullishPinbar(const MqlRates &r)
{
   double range=r.high-r.low;
   if(range<=0.0)
      return false;
   double body=MathAbs(r.close-r.open);
   double upper=r.high-MathMax(r.open,r.close);
   double lower=MathMin(r.open,r.close)-r.low;
   double close_pos=(r.close-r.low)/range;
   return (body/range<=0.40 &&
           lower>=MathMax(2.0*body,0.50*range) &&
           close_pos>=0.65 &&
           upper<=MathMax(body,0.20*range));
}

bool V33BearishPinbar(const MqlRates &r)
{
   double range=r.high-r.low;
   if(range<=0.0)
      return false;
   double body=MathAbs(r.close-r.open);
   double upper=r.high-MathMax(r.open,r.close);
   double lower=MathMin(r.open,r.close)-r.low;
   double close_pos=(r.close-r.low)/range;
   return (body/range<=0.40 &&
           upper>=MathMax(2.0*body,0.50*range) &&
           close_pos<=0.35 &&
           lower<=MathMax(body,0.20*range));
}

bool V33SMCFairValueGapAt(const MqlRates &rates[],int count,int i,bool bullish)
{
   if(i<2 || i>=count)
      return false;
   if(bullish)
      return rates[i].low>rates[i-2].high;
   return rates[i].high<rates[i-2].low;
}

double V33MedianPriorRanges(const MqlRates &rates[],int count,int i,int lookback=20)
{
   if(i<lookback || i>=count)
      return EMPTY_VALUE;
   double vals[];
   ArrayResize(vals,lookback);
   for(int j=0;j<lookback;j++)
      vals[j]=MathMax(rates[i-lookback+j].high-rates[i-lookback+j].low,0.0);
   // Small insertion sort; this is only evaluated on a closed bar trigger.
   for(int a=1;a<lookback;a++)
   {
      double key=vals[a];
      int b=a-1;
      while(b>=0 && vals[b]>key)
      {
         vals[b+1]=vals[b];
         b--;
      }
      vals[b+1]=key;
   }
   if((lookback%2)==1)
      return vals[lookback/2];
   return 0.5*(vals[lookback/2-1]+vals[lookback/2]);
}

bool V33SMCDisplacementAt(const MqlRates &rates[],int count,int i,bool bullish)
{
   if(i<20 || i>=count)
      return false;
   double range=rates[i].high-rates[i].low;
   if(range<=0.0)
      return false;
   double body=MathAbs(rates[i].close-rates[i].open);
   double median=V33MedianPriorRanges(rates,count,i,20);
   if(median==EMPTY_VALUE || median<=0.0)
      return false;
   bool direction=(bullish ? rates[i].close>rates[i].open : rates[i].close<rates[i].open);
   return direction && range>=1.50*median && body/range>=0.60;
}

bool V33SMCOrderBlockCandidateAt(const MqlRates &rates[],int count,int i,bool bullish)
{
   if(i<=0 || i>=count || !V33SMCDisplacementAt(rates,count,i,bullish))
      return false;
   if(bullish)
      return rates[i-1].close<rates[i-1].open;
   return rates[i-1].close>rates[i-1].open;
}

bool V33SMCLiquiditySweepAt(const MqlRates &rates[],int count,int i,bool bullish)
{
   if(i<8 || i>=count)
      return false;
   int pivot=-1;
   if(bullish)
   {
      for(int p=i-1;p>=6;p--)
      {
         if(V33IsPivotLow(rates,count,p,3,3))
         {
            pivot=p;
            break;
         }
      }
      if(pivot<0)
         return false;
      int confirm=pivot+3;
      if(confirm>=i || rates[i].low>=rates[pivot].low)
         return false;
      for(int j=confirm;j<i;j++)
         if(rates[j].low<rates[pivot].low && rates[j].close>rates[pivot].low)
            return false;
      return rates[i].close>rates[pivot].low;
   }
   for(int p=i-1;p>=6;p--)
   {
      if(V33IsPivotHigh(rates,count,p,3,3))
      {
         pivot=p;
         break;
      }
   }
   if(pivot<0)
      return false;
   int confirm=pivot+3;
   if(confirm>=i || rates[i].high<=rates[pivot].high)
      return false;
   for(int j=confirm;j<i;j++)
      if(rates[j].high>rates[pivot].high && rates[j].close<rates[pivot].high)
         return false;
   return rates[i].close<rates[pivot].high;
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
   if(i<=0 || i>=count)
      return false;

   if(bullish)
   {
      if(V33BullishEngulf(rates[i-1],rates[i]))
      {
         reason="m5_price_action_engulfing";
         return true;
      }
      if(V33BullishPinbar(rates[i]))
      {
         reason="m5_price_action_pinbar";
         return true;
      }
      if(V33BullishReject(rates[i]))
      {
         reason="m5_price_action_rejection";
         return true;
      }
   }
   else
   {
      if(V33BearishEngulf(rates[i-1],rates[i]))
      {
         reason="m5_price_action_engulfing";
         return true;
      }
      if(V33BearishPinbar(rates[i]))
      {
         reason="m5_price_action_pinbar";
         return true;
      }
      if(V33BearishReject(rates[i]))
      {
         reason="m5_price_action_rejection";
         return true;
      }
   }

   if(V33OutsideBar(rates[i-1],rates[i]))
   {
      double range=rates[i].high-rates[i].low;
      if(range>0.0)
      {
         double loc=(rates[i].close-rates[i].low)/range;
         if((bullish && loc>=0.60) || (!bullish && loc<=0.40))
         {
            reason="m5_price_action_outside";
            return true;
         }
      }
   }
   return false;
}
bool V33TriggerGenericAt(
   const MqlRates &m5[],int n5,int i,bool bullish,string &reason
)
{
   if(V33PATriggerAt(m5,n5,i,bullish,reason))
      return true;

   if(V33SMCLiquiditySweepAt(m5,n5,i,bullish))
   {
      reason="m5_smc_liquidity_sweep";
      return true;
   }
   if(V33SMCDisplacementAt(m5,n5,i,bullish))
   {
      reason="m5_smc_displacement";
      return true;
   }
   if(V33SMCFairValueGapAt(m5,n5,i,bullish))
   {
      reason="m5_smc_fvg";
      return true;
   }
   if(V33SMCOrderBlockCandidateAt(m5,n5,i,bullish))
   {
      reason="m5_smc_order_block_candidate";
      return true;
   }
   if(V33StructureEventAt(m5,n5,i,bullish,reason))
      return true;

   return false;
}

