#property strict
#property version   "33.20"
#property description "V33.20 native MQL5 EA - full causal execution engine"

#include <Trade/Trade.mqh>
#include "V33_20_Config.mqh"
#include "V33_20_Session.mqh"
#include "V33_20_Risk.mqh"
#include "V33_20_Data.mqh"
#include "V33_20_Strategies.mqh"
#include "V33_20_News.mqh"
#include "V33_20_Parity.mqh"
#include "V33_20_Lifecycle.mqh"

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
input bool   InpRunNewsSelfTest = false;
input bool   InpEnableParityRecording = true;
input string InpParityOutputCsv = "V33_20/native_signals.csv";

int OnInit()
{
   if(InpRiskFraction <= 0.0 || InpRiskFraction > 0.01)
      return(INIT_PARAMETERS_INCORRECT);

   if(InpMaxPositions < 1 || InpMaxPositions > 7)
      return(INIT_PARAMETERS_INCORRECT);

   if(_Symbol != V33_SYMBOL)
      return(INIT_FAILED);

   Trade.SetExpertMagicNumber(InpMagic);
   Trade.SetDeviationInPoints(InpSlippagePoints);

   V33LoadNewsCsv(InpNewsCsvFile,true);
   if(InpRunNewsSelfTest && g_v33_news_loaded)
      V33NewsSelfTest();

   if(InpEnableParityRecording)
      V33ParityOpen();

   V33InitializeLifecycle();

   PrintFormat("V33.20 EA INIT | symbol=%s | risk=%.4f | trading=%s | max_positions=%d | slippage=%d",
               _Symbol,InpRiskFraction,InpEnableTrading?"ON":"OFF",InpMaxPositions,InpSlippagePoints);

   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   V33ParityClose();
   PrintFormat("V33.20 EA DEINIT | reason=%d",reason);
}

void OnTick()
{
   // Mandatory trade protection is tick-driven.
   V33ManageOpenPositions();

   // Strategy lifecycle advances only when a new closed MTF bar exists.
   V33RunLifecycle();
}
