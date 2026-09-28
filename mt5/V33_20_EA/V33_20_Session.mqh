#property strict
#include "V33_20_Time.mqh"

enum V33SessionState
{
   V33_SESSION_CLOSED = 0,
   V33_SESSION_ACTIVE = 1,
   V33_SESSION_ROLLOVER = 2,
   V33_SESSION_WEEKEND = 3
};

int V33MinuteOfDay(datetime t)
{
   MqlDateTime dt;
   TimeToStruct(t, dt);
   return dt.hour * 60 + dt.min;
}

bool V33IsWeekend(datetime t)
{
   MqlDateTime dt;
   TimeToStruct(t, dt);
   return (dt.day_of_week == 0 || dt.day_of_week == 6);
}

V33SessionState V33GetSessionState(
   datetime t,
   int start_hour,
   int start_minute,
   int end_hour,
   int end_minute,
   int rollover_hour,
   int rollover_minute,
   int restore_hour,
   int restore_minute
)
{
   if(V33IsWeekend(t))
      return V33_SESSION_WEEKEND;

   int minute = V33MinuteOfDay(t);
   int session_start = start_hour * 60 + start_minute;
   int session_end = end_hour * 60 + end_minute;
   int rollover_start = rollover_hour * 60 + rollover_minute;
   int rollover_restore = restore_hour * 60 + restore_minute;

   if(minute >= rollover_start || minute < rollover_restore)
      return V33_SESSION_ROLLOVER;

   if(minute >= session_start && minute < session_end)
      return V33_SESSION_ACTIVE;

   return V33_SESSION_CLOSED;
}

bool V33CanReadSetups(V33SessionState state)
{
   return state == V33_SESSION_ACTIVE;
}

bool V33IsRolloverWindow(V33SessionState state)
{
   return state == V33_SESSION_ROLLOVER;
}

string V33SessionStateToString(V33SessionState state)
{
   switch(state)
   {
      case V33_SESSION_ACTIVE:   return "ACTIVE";
      case V33_SESSION_ROLLOVER: return "ROLLOVER";
      case V33_SESSION_WEEKEND:  return "WEEKEND";
      default:                   return "CLOSED";
   }
}


V33SessionState V33GetSessionStateSkopje(
   datetime server_time,
   int start_hour,
   int start_minute,
   int end_hour,
   int end_minute,
   int rollover_hour,
   int rollover_minute,
   int restore_hour,
   int restore_minute
)
{
   datetime skopje_time=V33ServerToSkopje(server_time);
   return V33GetSessionState(
      skopje_time,
      start_hour,
      start_minute,
      end_hour,
      end_minute,
      rollover_hour,
      rollover_minute,
      restore_hour,
      restore_minute
   );
}
