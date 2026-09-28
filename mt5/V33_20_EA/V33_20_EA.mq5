#property strict
#property version   "33.20"
#property description "V33.20 native MQL5 EA - staged Python parity port"

#include <Trade/Trade.mqh>
#include "V33_20_Config.mqh"
#include "V33_20_Session.mqh"
#include "V33_20_Risk.mqh"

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
   PrintFormat("V33.20 EA DEINIT | reason=%d", reason);
}

void OnTick()
{
   static datetime last_bar = 0;
   datetime bar_time = iTime(_Symbol, PERIOD_M5, 0);

   // The complete D1->H4->H1->M15->M5 lifecycle is added only after parity tests.
   if(bar_time == last_bar)
      return;
   last_bar = bar_time;

   V33SessionState state = V33GetSessionState(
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
      "V33.20 BAR | %s | session=%s | entry_allowed=%s | rollover=%s",
      TimeToString(bar_time, TIME_DATE|TIME_MINUTES),
      V33SessionStateToString(state),
      V33CanReadSetups(state) ? "YES" : "NO",
      V33IsRolloverWindow(state) ? "YES" : "NO"
   );

   if(!InpEnableTrading)
      return;

   // Intentionally no orders in the bootstrap stage.
   // Signal parity is implemented before test/live execution is enabled.
}
