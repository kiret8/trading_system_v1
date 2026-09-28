#property strict

// V33.20 time conversion for IC Markets-style server time.
// IC Markets documentation states the platform/server time is GMT+2 or GMT+3
// depending on daylight saving time. The server follows the US DST calendar,
// while Europe/Skopje follows the European DST calendar.
//
// This module deliberately computes both calendars instead of relying on
// TimeGMT()/TimeGMTOffset(), because MetaTrader Strategy Tester simulates
// TimeGMT as server time and does not reproduce historical timezone offsets.

int V33DaysInMonth(int year,int month)
{
   if(month==2)
      return ((year%4==0 && year%100!=0) || (year%400==0)) ? 29 : 28;
   if(month==4 || month==6 || month==9 || month==11)
      return 30;
   return 31;
}

int V33DayOfWeek(int year,int month,int day)
{
   MqlDateTime dt={};
   dt.year=year;
   dt.mon=month;
   dt.day=day;
   dt.hour=0;
   dt.min=0;
   dt.sec=0;
   datetime t=StructToTime(dt);
   MqlDateTime out={};
   TimeToStruct(t,out);
   return out.day_of_week;
}

int V33NthSunday(int year,int month,int nth)
{
   int firstDow=V33DayOfWeek(year,month,1);
   int firstSunday=1+((7-firstDow)%7);
   return firstSunday+7*(nth-1);
}

int V33LastSunday(int year,int month)
{
   int last=V33DaysInMonth(year,month);
   int lastDow=V33DayOfWeek(year,month,last);
   return last-((lastDow)%7);
}

bool V33USDServerDST(int year,int month,int day)
{
   // IC Markets follows the US DST switching calendar for its GMT+2/GMT+3
   // platform/server time. For trading days the date-level rule is sufficient:
   // second Sunday in March through the day before first Sunday in November.
   if(year<2007)
      return false;

   int start=V33NthSunday(year,3,2);
   int end=V33NthSunday(year,11,1);

   if(month<3 || month>11)
      return false;
   if(month>3 && month<11)
      return true;
   if(month==3)
      return day>=start;
   return day<end;
}

bool V33EuropeSkopjeDSTUTC(int year,int month,int day)
{
   // Europe/Skopje: DST starts on the last Sunday of March and ends
   // on the last Sunday of October. The date-level rule is used because
   // transitions occur on Sunday when the market is closed.
   int start=V33LastSunday(year,3);
   int end=V33LastSunday(year,10);

   if(month<3 || month>10)
      return false;
   if(month>3 && month<10)
      return true;
   if(month==3)
      return day>=start;
   return day<end;
}

datetime V33ServerToUTC(datetime server_time)
{
   MqlDateTime dt={};
   TimeToStruct(server_time,dt);
   int offset_min=120+(V33USDServerDST(dt.year,dt.mon,dt.day) ? 60 : 0);
   return server_time-(offset_min*60);
}

datetime V33UTCToSkopje(datetime utc_time)
{
   MqlDateTime dt={};
   TimeToStruct(utc_time,dt);
   int offset_min=60+(V33EuropeSkopjeDSTUTC(dt.year,dt.mon,dt.day) ? 60 : 0);
   return utc_time+(offset_min*60);
}

datetime V33ServerToSkopje(datetime server_time)
{
   return V33UTCToSkopje(V33ServerToUTC(server_time));
}

datetime V33UTCToServer(datetime utc_time)
{
   MqlDateTime dt={};
   TimeToStruct(utc_time,dt);
   int offset_min=120+(V33USDServerDST(dt.year,dt.mon,dt.day) ? 60 : 0);
   return utc_time+(offset_min*60);
}

string V33FormatOffsetText(datetime server_time)
{
   MqlDateTime dt={};
   TimeToStruct(server_time,dt);
   int server_offset=120+(V33USDServerDST(dt.year,dt.mon,dt.day) ? 60 : 0);
   datetime utc=V33ServerToUTC(server_time);
   MqlDateTime ud={};
   TimeToStruct(utc,ud);
   int eu_offset=60+(V33EuropeSkopjeDSTUTC(ud.year,ud.mon,ud.day) ? 60 : 0);
   int difference=eu_offset-server_offset;
   return StringFormat("server_utc=%+dmin | skopje_utc=%+dmin | server_to_skopje=%+dmin",
                       server_offset,eu_offset,difference);
}
