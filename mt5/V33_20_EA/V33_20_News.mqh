#property strict

// Historical/live news gate for V33.20.
// CSV time is UTC. Required header:
// event_at_utc,currency,impact,scheduled
//
// Only scheduled USD high-impact events are hard gates.
// T-15..T+15: no new setup/entry.
// T-3: force-close open V33 positions.
// Non-USD high-impact events are context-only in this gate.

struct V33NewsEvent
{
   datetime event_utc;
   string currency;
   string impact;
   bool scheduled;
};

V33NewsEvent g_v33_news[];
bool g_v33_news_loaded=false;

int V33DaysBeforeYear(int year)
{
   int y=year-1;
   return 365*y + y/4 - y/100 + y/400;
}

int V33DaysFromEpoch(int year,int month,int day)
{
   int days=V33DaysBeforeYear(year)-V33DaysBeforeYear(1970);
   for(int m=1;m<month;m++)
      days+=V33DaysInMonth(year,m);
   days+=(day-1);
   return days;
}

datetime V33UtcPartsToDatetime(int year,int month,int day,int hour,int minute,int second)
{
   long seconds=(long)V33DaysFromEpoch(year,month,day)*86400L;
   seconds+=(long)hour*3600L+(long)minute*60L+second;
   return (datetime)seconds;
}

bool V33ParseUtcTimestamp(string text,datetime &out)
{
   StringReplace(text,"T"," ");
   StringReplace(text,"Z","");
   StringTrimLeft(text);
   StringTrimRight(text);

   string date_part,time_part;
   int space=StringFind(text," ");
   if(space<0)
      return false;

   date_part=StringSubstr(text,0,space);
   time_part=StringSubstr(text,space+1);

   string d[];
   string t[];
   if(StringSplit(date_part,'-',d)!=3)
      return false;
   if(StringSplit(time_part,':',t)<2)
      return false;

   int year=(int)StringToInteger(d[0]);
   int month=(int)StringToInteger(d[1]);
   int day=(int)StringToInteger(d[2]);
   int hour=(int)StringToInteger(t[0]);
   int minute=(int)StringToInteger(t[1]);
   int second=(ArraySize(t)>=3 ? (int)StringToInteger(t[2]) : 0);

   if(year<1970 || month<1 || month>12 || day<1 || day>V33DaysInMonth(year,month) ||
      hour<0 || hour>23 || minute<0 || minute>59 || second<0 || second>59)
      return false;

   out=V33UtcPartsToDatetime(year,month,day,hour,minute,second);
   return true;
}

void V33ClearNews()
{
   ArrayFree(g_v33_news);
   g_v33_news_loaded=false;
}

bool V33LoadNewsCsv(string filename,bool common_folder=true)
{
   V33ClearNews();

   int flags=FILE_READ|FILE_CSV|FILE_ANSI;
   if(common_folder)
      flags|=FILE_COMMON;

   int handle=FileOpen(filename,flags,',');
   if(handle==INVALID_HANDLE)
   {
      PrintFormat("V33.20 NEWS: cannot open %s",filename);
      return false;
   }

   // Skip header.
   if(!FileIsEnding(handle))
   {
      FileReadString(handle);
      FileReadString(handle);
      FileReadString(handle);
      FileReadString(handle);
   }

   while(!FileIsEnding(handle))
   {
      string ts=FileReadString(handle);
      string currency=FileReadString(handle);
      string impact=FileReadString(handle);
      string scheduled_text=FileReadString(handle);

      if(StringLen(ts)==0)
         continue;

      datetime event_utc=0;
      if(!V33ParseUtcTimestamp(ts,event_utc))
         continue;

      int n=ArraySize(g_v33_news);
      ArrayResize(g_v33_news,n+1);
      g_v33_news[n].event_utc=event_utc;
      StringTrimLeft(currency);
      StringTrimRight(currency);
      StringToUpper(currency);

      StringTrimLeft(impact);
      StringTrimRight(impact);
      StringToLower(impact);

      string s=scheduled_text;
      StringTrimLeft(s);
      StringTrimRight(s);
      StringToLower(s);
      g_v33_news[n].currency=currency;
      g_v33_news[n].impact=impact;
      g_v33_news[n].scheduled=(s=="1" || s=="true" || s=="yes");

      if(n>0 && event_utc<g_v33_news[n-1].event_utc)
      {
         // Small datasets are expected here; insertion sort keeps lookup deterministic.
         int j=n;
         while(j>0 && g_v33_news[j].event_utc<g_v33_news[j-1].event_utc)
         {
            V33NewsEvent tmp=g_v33_news[j-1];
            g_v33_news[j-1]=g_v33_news[j];
            g_v33_news[j]=tmp;
            j--;
         }
      }
   }

   FileClose(handle);
   g_v33_news_loaded=true;
   PrintFormat("V33.20 NEWS: loaded %d events from %s",ArraySize(g_v33_news),filename);
   return true;
}

bool V33NewsIsHighImpactUSD(V33NewsEvent &e)
{
   return e.scheduled && e.currency=="USD" && e.impact=="high";
}

bool V33NewsLockActive(datetime server_time,int pre_minutes,int post_minutes,string &reason)
{
   reason="outside_news_window";
   if(!g_v33_news_loaded)
   {
      reason="no_news_data";
      return false;
   }

   datetime now_utc=V33ServerToUTC(server_time);
   for(int i=0;i<ArraySize(g_v33_news);i++)
   {
      if(!V33NewsIsHighImpactUSD(g_v33_news[i]))
         continue;

      datetime start=g_v33_news[i].event_utc-(pre_minutes*60);
      datetime finish=g_v33_news[i].event_utc+(post_minutes*60);

      if(now_utc>=start && now_utc<=finish)
      {
         reason="high_impact_news_window";
         return true;
      }

      if(g_v33_news[i].event_utc>now_utc+(post_minutes*60))
         break;
   }
   return false;
}

bool V33NewsForceCloseDue(datetime server_time,int pre_exit_minutes)
{
   if(!g_v33_news_loaded)
      return false;

   datetime now_utc=V33ServerToUTC(server_time);

   for(int i=0;i<ArraySize(g_v33_news);i++)
   {
      if(!V33NewsIsHighImpactUSD(g_v33_news[i]))
         continue;

      datetime cutoff=g_v33_news[i].event_utc-(pre_exit_minutes*60);

      if(now_utc>=cutoff && now_utc<g_v33_news[i].event_utc)
         return true;

      if(g_v33_news[i].event_utc>now_utc)
         break;
   }
   return false;
}

bool V33NewsNextForceClose(datetime server_time,int pre_exit_minutes,datetime &cutoff_utc)
{
   cutoff_utc=0;
   if(!g_v33_news_loaded)
      return false;

   datetime now_utc=V33ServerToUTC(server_time);
   bool found=false;

   for(int i=0;i<ArraySize(g_v33_news);i++)
   {
      if(!V33NewsIsHighImpactUSD(g_v33_news[i]))
         continue;

      datetime cutoff=g_v33_news[i].event_utc-(pre_exit_minutes*60);
      if(cutoff>=now_utc)
      {
         cutoff_utc=cutoff;
         found=true;
         break;
      }
   }
   return found;
}


void V33NewsSelfTest()
{
   if(!g_v33_news_loaded)
   {
      Print("V33.20 NEWS SELFTEST | FAIL | news not loaded");
      return;
   }

   int checked=0;
   for(int i=0;i<ArraySize(g_v33_news) && checked<3;i++)
   {
      if(!V33NewsIsHighImpactUSD(g_v33_news[i]))
         continue;

      datetime event_utc=g_v33_news[i].event_utc;
      datetime event_server=V33UTCToServer(event_utc);

      string reason="";
      bool lock_m16=V33NewsLockActive(event_server-(16*60),15,15,reason);
      bool lock_m15=V33NewsLockActive(event_server-(15*60),15,15,reason);
      bool lock_t=V33NewsLockActive(event_server,15,15,reason);
      bool lock_p15=V33NewsLockActive(event_server+(15*60),15,15,reason);
      bool lock_p16=V33NewsLockActive(event_server+(16*60),15,15,reason);

      bool force_m4=V33NewsForceCloseDue(event_server-(4*60),3);
      bool force_m3=V33NewsForceCloseDue(event_server-(3*60),3);
      bool force_m1=V33NewsForceCloseDue(event_server-(1*60),3);
      bool force_t=V33NewsForceCloseDue(event_server,3);

      bool ok=(
         !lock_m16 && lock_m15 && lock_t && lock_p15 && !lock_p16 &&
         !force_m4 && force_m3 && force_m1 && !force_t
      );

      PrintFormat(
         "V33.20 NEWS SELFTEST | %s | event_utc=%s | skopje=%s | lock(-16,-15,0,+15,+16)=%s,%s,%s,%s,%s | force(-4,-3,-1,0)=%s,%s,%s,%s | result=%s",
         g_v33_news[i].currency,
         TimeToString(event_utc,TIME_DATE|TIME_SECONDS),
         TimeToString(V33UTCToSkopje(event_utc),TIME_DATE|TIME_MINUTES),
         lock_m16 ? "1":"0",
         lock_m15 ? "1":"0",
         lock_t ? "1":"0",
         lock_p15 ? "1":"0",
         lock_p16 ? "1":"0",
         force_m4 ? "1":"0",
         force_m3 ? "1":"0",
         force_m1 ? "1":"0",
         force_t ? "1":"0",
         ok ? "PASS":"FAIL"
      );
      checked++;
   }
}
