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
   k_out = 0.0;
   d_out = 0.0;
   if(idx < k_period + smooth_k + smooth_d - 3)
      return false;

   double raw[];
   ArrayResize(raw, smooth_k + smooth_d + 8);
   int raw_needed = smooth_k + smooth_d + 4;
   if(idx - raw_needed + 1 < 0)
      return false;

   double smooth[];
   ArrayResize(smooth, smooth_d + 8);

   int raw_start = idx - (smooth_k + smooth_d + 2);
   int raw_end = idx;
   int raw_count = raw_end - raw_start + 1;
   if(raw_start < 0 || raw_count < raw_needed)
      return false;

   for(int j=0; j<raw_count; j++)
   {
      int at = raw_start + j;
      double hi = V33Highest(rates, at-k_period+1, at);
      double lo = V33Lowest(rates, at-k_period+1, at);
      double span = hi - lo;
      raw[j] = (span > 0.0 ? 100.0 * (rates[at].close - lo) / span : 0.0);
   }

   int smooth_count = raw_count - smooth_k + 1;
   if(smooth_count < smooth_d)
      return false;

   int sbase = smooth_count - (smooth_d + 1);
   if(sbase < 0)
      sbase = 0;

   for(int s=sbase; s<smooth_count; s++)
   {
      double sum = 0.0;
      for(int q=0; q<smooth_k; q++)
         sum += raw[s+q];
      smooth[s] = sum / smooth_k;
   }

   int last_s = smooth_count - 1;
   if(last_s < smooth_d - 1)
      return false;

   double sum_d = 0.0;
   for(int q=0; q<smooth_d; q++)
      sum_d += smooth[last_s-q];

   double k_last = smooth[last_s];
   k_out = k_last;
   d_out = sum_d / smooth_d;
   return true;
}

double V33EMAAt(const MqlRates &rates[], int count, int idx, int period=89)
{
   if(idx < 0 || idx >= count)
      return 0.0;

   double alpha = 2.0 / (period + 1.0);
   double ema = rates[0].close;

   for(int i=1; i<=idx; i++)
      ema = alpha * rates[i].close + (1.0 - alpha) * ema;

   return ema;
}

double V33ATRAt(const MqlRates &rates[], int count, int idx, int period=14)
{
   if(idx < period)
      return 0.0;

   double sum = 0.0;
   int start = idx - period + 1;

   for(int i=start; i<=idx; i++)
   {
      double prev = i > 0 ? rates[i-1].close : rates[i].close;
      double tr1 = rates[i].high - rates[i].low;
      double tr2 = MathAbs(rates[i].high - prev);
      double tr3 = MathAbs(rates[i].low - prev);
      sum += MathMax(tr1, MathMax(tr2, tr3));
   }
   return sum / period;
}

string V33DirectionToString(bool bullish)
{
   return bullish ? "bullish" : "bearish";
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
