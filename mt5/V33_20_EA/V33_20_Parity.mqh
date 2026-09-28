#property strict

// Native V33.20 parity recorder.
// The EA writes one row for every native signal it detects on a closed M5 bar.
// The comparison is performed offline against the Python trade-plan reference.

input string InpParityOutputCsv = "V33_20/native_signals.csv";
input bool   InpEnableParityRecording = true;

int g_v33_parity_handle = INVALID_HANDLE;

bool V33ParityOpen()
{
   if(!InpEnableParityRecording)
      return true;
   if(g_v33_parity_handle != INVALID_HANDLE)
      return true;

   g_v33_parity_handle = FileOpen(
      InpParityOutputCsv,
      FILE_READ|FILE_WRITE|FILE_CSV|FILE_ANSI|FILE_COMMON,
      ','
   );

   if(g_v33_parity_handle == INVALID_HANDLE)
   {
      PrintFormat("V33.20 PARITY: cannot open output %s",InpParityOutputCsv);
      return false;
   }

   if(FileSize(g_v33_parity_handle) == 0)
   {
      FileWrite(
         g_v33_parity_handle,
         "trigger_time_utc",
         "strategy",
         "direction",
         "origin_time_utc",
         "confirmation_time_utc",
         "entry_price",
         "stop_price",
         "target_price",
         "reason",
         "setup_tf",
         "touches"
      );
      FileFlush(g_v33_parity_handle);
   }
   else
   {
      FileSeek(g_v33_parity_handle,0,SEEK_END);
   }

   return true;
}

void V33ParityClose()
{
   if(g_v33_parity_handle != INVALID_HANDLE)
   {
      FileFlush(g_v33_parity_handle);
      FileClose(g_v33_parity_handle);
      g_v33_parity_handle = INVALID_HANDLE;
   }
}

void V33ParityRecord(V33Signal &s)
{
   if(!InpEnableParityRecording)
      return;
   if(!V33ParityOpen())
      return;

   FileWrite(
      g_v33_parity_handle,
      TimeToString(V33ServerToUTC(s.trigger_time),TIME_DATE|TIME_SECONDS),
      s.strategy,
      s.direction,
      TimeToString(V33ServerToUTC(s.origin_time),TIME_DATE|TIME_SECONDS),
      TimeToString(V33ServerToUTC(s.confirmation_time),TIME_DATE|TIME_SECONDS),
      DoubleToString(s.entry_price,_Digits),
      DoubleToString(s.stop_price,_Digits),
      DoubleToString(s.target_price,_Digits),
      s.reason,
      s.setup_tf,
      IntegerToString(s.touches)
   );
   FileFlush(g_v33_parity_handle);
}
