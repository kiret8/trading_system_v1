#property strict

struct V33Signal
{
   string strategy;
   string direction;
   datetime origin_time;
   datetime confirmation_time;
   datetime trigger_time;
   double entry_price;
   double stop_price;
   double target_price;
   string reason;
   string setup_tf;
   int touches;
};

bool V33CopyClosedRates(ENUM_TIMEFRAMES tf, int count, MqlRates &rates[])
{
   ArrayFree(rates);
   int copied = CopyRates(_Symbol, tf, 1, count, rates);
   if(copied <= 0)
      return false;
   ArraySetAsSeries(rates, false);
   return true;
}

int V33FirstAtOrAfter(const MqlRates &rates[], int count, datetime ts)
{
   for(int i=0; i<count; i++)
      if(rates[i].time >= ts)
         return i;
   return -1;
}

int V33LastIndexAtOrBefore(const MqlRates &rates[], int count, datetime ts)
{
   int out = -1;
   for(int i=0; i<count; i++)
   {
      if(rates[i].time <= ts)
         out = i;
      else
         break;
   }
   return out;
}

double V33Highest(const MqlRates &rates[], int from_idx, int to_idx)
{
   if(from_idx > to_idx)
      return 0.0;
   double out = -DBL_MAX;
   for(int i=from_idx; i<=to_idx; i++)
      if(rates[i].high > out)
         out = rates[i].high;
   return out;
}

double V33Lowest(const MqlRates &rates[], int from_idx, int to_idx)
{
   if(from_idx > to_idx)
      return 0.0;
   double out = DBL_MAX;
   for(int i=from_idx; i<=to_idx; i++)
      if(rates[i].low < out)
         out = rates[i].low;
   return out;
}

bool V33IsPivotHigh(const MqlRates &rates[], int count, int i, int left=2, int right=2)
{
   if(i < left || i + right >= count)
      return false;

   double v = rates[i].high;
   for(int k=1; k<=left; k++)
      if(v < rates[i-k].high)
         return false;
   for(int k=1; k<=right; k++)
      if(v <= rates[i+k].high)
         return false;
   return true;
}

bool V33IsPivotLow(const MqlRates &rates[], int count, int i, int left=2, int right=2)
{
   if(i < left || i + right >= count)
      return false;

   double v = rates[i].low;
   for(int k=1; k<=left; k++)
      if(v > rates[i-k].low)
         return false;
   for(int k=1; k<=right; k++)
      if(v >= rates[i+k].low)
         return false;
   return true;
}

double V33RawStochK(const MqlRates &rates[], int count, int idx, int period=14)
{
   if(idx < period-1)
      return EMPTY_VALUE;

   double hi = -DBL_MAX;
   double lo = DBL_MAX;
   for(int i=idx-period+1; i<=idx; i++)
   {
      if(rates[i].high > hi)
         hi = rates[i].high;
      if(rates[i].low < lo)
         lo = rates[i].low;
   }

   double span = hi - lo;
   if(span <= 0.0)
      return EMPTY_VALUE;

   return 100.0 * (rates[idx].close - lo) / span;
}

bool V33StochKDAt(
   const MqlRates &rates[],
   int count,
   int idx,
   int k_period,
   int smooth_k,
   int smooth_d,
   double &k_out,
   double &d_out
)
{
   k_out = EMPTY_VALUE;
   d_out = EMPTY_VALUE;

   int first = idx - smooth_k - smooth_d + 2;
   if(first < k_period-1)
      return false;

   double k_values[];
   ArrayResize(k_values, smooth_k + smooth_d - 1);

   int needed = ArraySize(k_values);
   for(int j=0; j<needed; j++)
   {
      double raw = V33RawStochK(rates, count, first+j);
      if(raw == EMPTY_VALUE)
         return false;
      k_values[j] = raw;
   }

   // Smoothed %K at idx = SMA(smooth_k) of the last smooth_k raw values.
   int k3_last = needed-1;
   double sum_k = 0.0;
   for(int j=k3_last-smooth_k+1; j<=k3_last; j++)
      sum_k += k_values[j];
   k_out = sum_k / smooth_k;

   // %D = SMA(smooth_d) of the most recent smooth_k-smoothed values.
   if(needed < smooth_k + smooth_d - 1)
      return false;

   double dsum = 0.0;
   for(int n=0; n<smooth_d; n++)
   {
      int end_raw = k3_last-n;
      int start_raw = end_raw-smooth_k+1;
      double ks = 0.0;
      for(int j=start_raw; j<=end_raw; j++)
         ks += k_values[j];
      dsum += ks / smooth_k;
   }
   d_out = dsum / smooth_d;
   return true;
}

double V33EMAAt(const MqlRates &rates[], int count, int idx, int period=89)
{
   if(idx < 0 || idx >= count)
      return EMPTY_VALUE;
   if(idx < period-1)
      return EMPTY_VALUE;

   double alpha = 2.0 / (period + 1.0);
   double ema = rates[0].close;

   for(int i=1; i<=idx; i++)
      ema = alpha * rates[i].close + (1.0-alpha) * ema;

   return ema;
}

double V33ATRAt(const MqlRates &rates[], int count, int idx, int period=14)
{
   if(idx < period)
      return EMPTY_VALUE;

   double sum = 0.0;
   int start = idx-period+1;

   for(int i=start; i<=idx; i++)
   {
      double prev_close = (i > 0 ? rates[i-1].close : rates[i].close);
      double tr = MathMax(
         rates[i].high-rates[i].low,
         MathMax(MathAbs(rates[i].high-prev_close), MathAbs(rates[i].low-prev_close))
      );
      sum += tr;
   }
   return sum / period;
}

void V33AddSignal(
   V33Signal &signals[],
   string strategy,
   string direction,
   datetime origin_time,
   datetime confirmation_time,
   datetime trigger_time,
   double entry,
   double stop,
   double target,
   string reason,
   string setup_tf,
   int touches=0
)
{
   int n = ArraySize(signals);
   ArrayResize(signals, n+1);
   signals[n].strategy = strategy;
   signals[n].direction = direction;
   signals[n].origin_time = origin_time;
   signals[n].confirmation_time = confirmation_time;
   signals[n].trigger_time = trigger_time;
   signals[n].entry_price = entry;
   signals[n].stop_price = stop;
   signals[n].target_price = target;
   signals[n].reason = reason;
   signals[n].setup_tf = setup_tf;
   signals[n].touches = touches;
}


void V33SetSignal(
   V33Signal &out,
   string strategy,
   string direction,
   datetime origin_time,
   datetime confirmation_time,
   datetime trigger_time,
   double entry,
   double stop,
   double target,
   string reason,
   string setup_tf,
   int touches=0
)
{
   out.strategy = strategy;
   out.direction = direction;
   out.origin_time = origin_time;
   out.confirmation_time = confirmation_time;
   out.trigger_time = trigger_time;
   out.entry_price = entry;
   out.stop_price = stop;
   out.target_price = target;
   out.reason = reason;
   out.setup_tf = setup_tf;
   out.touches = touches;
}
