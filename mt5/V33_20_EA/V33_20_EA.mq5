#property strict
#property version   "33.20"
#property description "V33.20 native MQL5 EA - staged Python parity port"

#include <Trade/Trade.mqh>
#include "V33_20_Config.mqh"
#include "V33_20_Session.mqh"
#include "V33_20_Risk.mqh"
#include "V33_20_Data.mqh"
#include "V33_20_Strategies.mqh"
#include "V33_20_News.mqh"
#include "V33_20_Parity.mqh"

CTrade Trade;

input group "V33.20 Core"
input double InpRiskFraction = 0.005;
input bool   InpEnableTrading = false;
input long   InpMagic = 3320001;
input int    InpMaxPositions = 7;

input group "V33.20 Execution"
input int    InpSlippagePoints = 5;
input bool   InpUseRealTickTesting = true;

input group "V33.20 Session"
input int    InpSessionStartHour = 0;
input int    InpSessionStartMinute = 45;
input int    InpSessionEndHour = 22;
input int    InpSessionEndMinute = 45;
input int    InpRolloverStartHour = 22;
input int    InpRolloverStartMinute = 45;
input int    InpRolloverRestoreHour = 0;
input int    InpRolloverRestoreMinute = 15;

input group "V33.20 News"
input int    InpNewsPreMinutes = 15;
input int    InpNewsPostMinutes = 15;
input int    InpNewsExitMinutes = 3;
input string InpNewsCsvFile = "V33_20/news_events.csv";
input bool   InpRequireNewsData = true;
input bool   InpRunNewsSelfTest = true;
input bool   InpEnableParityRecording = true;
input string InpParityOutputCsv = "V33_20/native_signals.csv";

int OnInit()
{
   if(InpRiskFraction <= 0.0 || InpRiskFraction > 0.01)
   {
      Print("V33.20 ERROR: risk must be > 0 and <= 1%");
      return(INIT_PARAMETERS_INCORRECT);
   }

   if(InpMaxPositions < 1)
   {
      Print("V33.20 ERROR: max positions must be >= 1");
      return(INIT_PARAMETERS_INCORRECT);
   }

   if(_Symbol != V33_SYMBOL)
   {
      PrintFormat("V33.20 ERROR: attach to %s, current symbol=%s", V33_SYMBOL, _Symbol);
      return(INIT_FAILED);
   }

   Trade.SetExpertMagicNumber(InpMagic);
   Trade.SetDeviationInPoints(InpSlippagePoints);

   V33LoadNewsCsv(InpNewsCsvFile, true);
   if(InpRunNewsSelfTest && g_v33_news_loaded)
      V33NewsSelfTest();
   if(InpEnableParityRecording)
      V33ParityOpen();

   PrintFormat(
      "V33.20 EA INIT | symbol=%s | risk=%.4f | trading=%s | slippage=%d",
      _Symbol,
      InpRiskFraction,
      InpEnableTrading ? "ON" : "OFF",
      InpSlippagePoints
   );

   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   V33ParityClose();
   PrintFormat("V33.20 EA DEINIT | reason=%d", reason);
}

void OnTick()
{
   static datetime last_bar = 0;
   datetime server_now = TimeCurrent();

   // News force-close is tick-driven so T-3 does not wait for the next M5 bar.
   if(V33NewsForceCloseDue(server_now, InpNewsExitMinutes))
   {
      for(int i=PositionsTotal()-1; i>=0; i--)
      {
         ulong ticket=PositionGetTicket(i);
         if(ticket==0)
            continue;
         if(!PositionSelectByTicket(ticket))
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

   datetime bar_time = iTime(_Symbol, PERIOD_M5, 0);
   if(bar_time == last_bar)
      return;
   last_bar = bar_time;

   datetime closed_m5_time = iTime(_Symbol, PERIOD_M5, 1);
   if(closed_m5_time <= 0)
      return;

   V33SessionState state = V33GetSessionStateSkopje(
      TimeCurrent(),
      InpSessionStartHour,
      InpSessionStartMinute,
      InpSessionEndHour,
      InpSessionEndMinute,
      InpRolloverStartHour,
      InpRolloverStartMinute,
      InpRolloverRestoreHour,
      InpRolloverRestoreMinute
   );

   PrintFormat(
      "V33.20 BAR | server=%s | skopje=%s | state=%s | entry_allowed=%s | rollover=%s",
      TimeToString(bar_time, TIME_DATE|TIME_MINUTES),
      TimeToString(V33ServerToSkopje(TimeCurrent()), TIME_DATE|TIME_MINUTES),
      V33SessionStateToString(state),
      V33CanReadSetups(state) ? "YES" : "NO",
      V33IsRolloverWindow(state) ? "YES" : "NO"
   );

   string news_reason="";
   bool news_lock=V33NewsLockActive(server_now,InpNewsPreMinutes,InpNewsPostMinutes,news_reason);
   if(news_lock)
   {
      PrintFormat("V33.20 NEWS GATE | blocked | reason=%s",news_reason);
      return;
   }

   if(InpRequireNewsData && !g_v33_news_loaded)
   {
      Print("V33.20 NEWS GATE | blocked | required news CSV not loaded");
      return;
   }

   if(!V33CanReadSetups(state))
      return;

   // Stage 1 native signal diagnostics. No orders are sent yet.
   // This lets us compile and inspect the native signal engine before parity validation.
   MqlRates d1[], h4[], h1[], m15[], m5[];
   if(!V33CopyClosedRates(PERIOD_D1, 300, d1) ||
      !V33CopyClosedRates(PERIOD_H4, 400, h4) ||
      !V33CopyClosedRates(PERIOD_H1, 800, h1) ||
      !V33CopyClosedRates(PERIOD_M15, 1200, m15) ||
      !V33CopyClosedRates(PERIOD_M5, 1600, m5))
   {
      Print("V33.20 DATA: waiting for sufficient MTF history");
      return;
   }

   V33Signal signals[3];
   int signal_count=0;
   V33Signal s;
   if(V33DavidPaulSignal(h4,ArraySize(h4),h1,ArraySize(h1),m15,ArraySize(m15),m5,ArraySize(m5),closed_m5_time,s))
   {
      signals[signal_count]=s;
      signal_count++;
   }
   if(V33PriceActionSignal(d1,ArraySize(d1),h4,ArraySize(h4),h1,ArraySize(h1),m15,ArraySize(m15),m5,ArraySize(m5),closed_m5_time,s))
   {
      signals[signal_count]=s;
      signal_count++;
   }
   if(V33TrendlineSignal(h1,ArraySize(h1),m15,ArraySize(m15),m5,ArraySize(m5),closed_m5_time,s))
   {
      signals[signal_count]=s;
      signal_count++;
   }

   if(signal_count == 0)
   {
      PrintFormat("V33.20 SIGNAL | %s | none", TimeToString(closed_m5_time,TIME_DATE|TIME_MINUTES));
      return;
   }

   for(int i=0; i<signal_count; i++)
   {
      V33ParityRecord(signals[i]);
      PrintFormat(
         "V33.20 SIGNAL | %s | strategy=%s | direction=%s | setup_tf=%s | origin=%s | confirm=%s | trigger=%s | entry=%.3f | sl=%.3f | tp=%.3f | reason=%s | touches=%d",
         TimeToString(closed_m5_time,TIME_DATE|TIME_MINUTES),
         signals[i].strategy,
         signals[i].direction,
         signals[i].setup_tf,
         TimeToString(signals[i].origin_time,TIME_DATE|TIME_MINUTES),
         TimeToString(signals[i].confirmation_time,TIME_DATE|TIME_MINUTES),
         TimeToString(signals[i].trigger_time,TIME_DATE|TIME_MINUTES),
         signals[i].entry_price,
         signals[i].stop_price,
         signals[i].target_price,
         signals[i].reason,
         signals[i].touches
      );
   }

   if(!InpEnableTrading)
      return;

   // Trading remains disabled until Python <-> MQL5 parity is validated.
}
