from __future__ import annotations

import pandas as pd
import numpy as np
import re
import weakref
from .schema import SetupLifecycle, TradePlanV33, STAGES
from .smc_full import build_smc_setup_events
from .utils import make_setup_id, prep, as_bool
from .feature_fusion import normalize_zone_table
from .trendline_strategy import build_trendline_origins
from .price_action_strategy import build_pa_origins
from .david_paul_reverse import (
    _bar_close_times,
    build_reverse_divergence_setups,
    find_confirmation,
    find_execution_trigger,
)
from .smc_rules import generate_smc_setups
from .context import context_snapshot, context_compatibility
from ..fundamental.replay import prepare_news_events, setup_reading_allowed, snapshot_at
from ..analysis.confluence_score import _family_fundamental


def _first_dp_stop_breach(
    bars: pd.DataFrame,
    timeframe: str,
    available_after: pd.Timestamp,
    direction: str,
    stop_price: float,
    *,
    max_bars: int,
    through: pd.Timestamp | None = None,
):
    if bars.empty or max_bars <= 0:
        return None

    x = bars.reset_index(drop=True).copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    close_times = _bar_close_times(x["timestamp"], timeframe)
    threshold = pd.Timestamp(available_after)
    if threshold.tzinfo is None:
        threshold = threshold.tz_localize("UTC")
    else:
        threshold = threshold.tz_convert("UTC")

    eligible = close_times > threshold
    if through is not None:
        end = pd.Timestamp(through)
        if end.tzinfo is None:
            end = end.tz_localize("UTC")
        else:
            end = end.tz_convert("UTC")
        eligible &= close_times <= end

    eligible_indices = x.index[eligible][:max_bars]
    if len(eligible_indices) == 0:
        return None

    window = x.loc[eligible_indices]
    if direction == "bearish":
        breached = window["high"].astype(float) >= float(stop_price)
        extreme_column = "high"
    else:
        breached = window["low"].astype(float) <= float(stop_price)
        extreme_column = "low"
    breached_indices = window.index[breached]
    if len(breached_indices) == 0:
        return None

    index = int(breached_indices[0])
    return {
        "timeframe": timeframe,
        "bar_open_time": pd.Timestamp(x["timestamp"].iloc[index]).isoformat(),
        "bar_close_time": pd.Timestamp(close_times.iloc[index]).isoformat(),
        "observed_extreme": float(x[extreme_column].iloc[index]),
        "stop_price": float(stop_price),
    }


class _BarIndex:
    """Cached timestamp index for O(log N) causal windows."""
    def __init__(self, df):
        self.df = prep(df) if df is not None and not df.empty else pd.DataFrame()
        if self.df.empty or "timestamp" not in self.df.columns:
            self.ts = np.array([], dtype="datetime64[ns]")
        else:
            self.ts = self.df["timestamp"].astype("datetime64[ns, UTC]").array.asi8

    def window(self, start, max_bars=None, *, inclusive=True):
        if self.df.empty:
            return self.df
        t = pd.Timestamp(start).value
        side = "left" if inclusive else "right"
        lo = int(np.searchsorted(self.ts, t, side=side))
        hi = len(self.df) if max_bars is None else min(len(self.df), lo + int(max_bars))
        return self.df.iloc[lo:hi]

    def history(self, end, max_bars=None):
        if self.df.empty:
            return self.df
        t = pd.Timestamp(end).value
        hi = int(np.searchsorted(self.ts, t, side="right"))
        lo = 0 if max_bars is None else max(0, hi - int(max_bars))
        return self.df.iloc[lo:hi]


class _SignalIndex:
    """Cached sparse/dense event evidence by exact timestamp."""
    def __init__(self, df):
        self.by_ts = {}
        if df is None or df.empty or "timestamp" not in df.columns:
            return
        x = df.copy()
        x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
        x = x.sort_values("timestamp")
        for r in x.to_dict("records"):
            ts = r.get("timestamp")
            rec = self.by_ts.setdefault(ts, {"directions": set(), "tokens": set(), "bullish": False, "bearish": False})
            d = str(r.get("direction", "")).strip().lower()
            if d in {"bullish", "bearish"}:
                rec["directions"].add(d)
                rec[d] = True
            ev = str(r.get("event", "")).upper()
            if ev:
                rec["tokens"].update(tok for tok in re.split(r"[^A-Z0-9]+", ev) if tok)
            for c, v in r.items():
                cs = str(c).upper()
                if not as_bool(v, False):
                    continue
                if "BULLISH" in cs:
                    rec["bullish"] = True
                    rec["directions"].add("bullish")
                if "BEARISH" in cs:
                    rec["bearish"] = True
                    rec["directions"].add("bearish")
                for tok in ("ENGULF", "REJECTION", "PINBAR", "OUTSIDE", "LIQUIDITY_SWEEP", "DISPLACEMENT", "FVG", "ORDER_BLOCK_CANDIDATE", "BOS", "CHOCH", "BREAK", "BREAKOUT"):
                    if tok in cs:
                        rec["tokens"].add(tok)

    def matches(self, ts, direction, tokens):
        rec = self.by_ts.get(ts)
        if not rec:
            return False
        dirs = rec["directions"]
        if dirs and direction not in dirs:
            return False
        wanted = set(tokens)
        return any(any(tok in existing for tok in wanted) for existing in rec["tokens"])


class StrategyOrchestratorV33:
    """True D1->H4->H1->M15->M5 lifecycle engine.

    D1/H4/H1 are evaluated as context for every strategy. Strategy-specific
    setup origins remain independent, while M15 confirmation and M5 execution
    are shared lifecycle roles. One setup_id produces at most one trade plan.
    """

    def __init__(self, *, risk_fraction: float = 0.01, default_reward_r: float = 2.0):
        if not 0 < risk_fraction <= 0.01:
            raise ValueError("risk_fraction must be > 0 and <= 0.01")
        self.risk_fraction = risk_fraction
        self.default_reward_r = default_reward_r
        self._bar_cache = {}
        self._signal_cache = {}
        self._context_cache = {}
        self._context_cache_frame_key = None

    def _bar_index(self, df):
        if df is None:
            return _BarIndex(pd.DataFrame())
        key=id(df)
        item=self._bar_cache.get(key)
        if item is not None and item[0]() is df:
            return item[1]
        return self._cache_frame_index(self._bar_cache, key, df, _BarIndex)

    def _signal_index(self, df):
        if df is None:
            return _SignalIndex(pd.DataFrame())
        key=id(df)
        item=self._signal_cache.get(key)
        if item is not None and item[0]() is df:
            return item[1]
        return self._cache_frame_index(self._signal_cache, key, df, _SignalIndex)

    @staticmethod
    def _cache_frame_index(cache, key, frame, index_type):
        index = index_type(frame)

        def discard(reference):
            current = cache.get(key)
            if current is not None and current[0] is reference:
                cache.pop(key, None)

        reference = weakref.ref(frame, discard)
        cache[key] = (reference, index)
        return index

    @staticmethod
    def _event_frame(df):
        if df is None or df.empty or "timestamp" not in df.columns:
            return pd.DataFrame()
        if (
            pd.api.types.is_datetime64tz_dtype(df["timestamp"].dtype)
            and str(df["timestamp"].dt.tz) == "UTC"
            and df["timestamp"].is_monotonic_increasing
            and not df["timestamp"].duplicated().any()
        ):
            return df
        x = df.copy()
        x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
        return x.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)

    @staticmethod
    def _event_trigger(row_df: pd.DataFrame, direction: str, allowed_events: set[str]) -> bool:
        if row_df is None or row_df.empty:
            return False
        for _, r in row_df.iterrows():
            rd = str(r.get("direction", "")).lower()
            if rd and rd != direction:
                continue
            ev = str(r.get("event", "")).upper().strip()
            if ev and any(tok in ev for tok in allowed_events):
                return True
            for c, v in r.items():
                cs = str(c).lower()
                if direction == "bullish" and ("bullish" in cs or "bearish" not in cs) and any(tok in cs for tok in ("engulf", "rejection", "pinbar", "outside")) and as_bool(v):
                    return True
                if direction == "bearish" and "bearish" in cs and any(tok in cs for tok in ("engulf", "rejection", "pinbar", "outside")) and as_bool(v):
                    return True
        return False

    @staticmethod
    def _row_at(df, ts):
        if df is None or df.empty or "timestamp" not in df.columns:
            return pd.DataFrame()
        return df[df.timestamp == ts]

    def _first_event_confirmation(self, frame, start_ts, direction, *, max_bars, signal_maps, inclusive=False):
        idx = self._bar_index(frame)
        for b in idx.window(start_ts, max_bars, inclusive=inclusive).itertuples(index=False):
            ts = b.timestamp
            for sig, tokens, reason in signal_maps:
                if sig.matches(ts, direction, tokens):
                    return pd.Series(b._asdict()), reason
        return None, "no_m15_confirmation"

    def _context(self, *, ts, direction, d1, h4, h1, d1_feature=None, h4_feature=None, h1_feature=None):
        frame_key = (
            id(d1), id(h4), id(h1),
            id(d1_feature), id(h4_feature), id(h1_feature),
        )
        if frame_key != self._context_cache_frame_key:
            self._context_cache.clear()
            self._context_cache_frame_key = frame_key

        key = (pd.Timestamp(ts), str(direction))
        cached = self._context_cache.get(key)
        if cached is not None:
            return cached

        snap = context_snapshot(
            ts,
            d1=d1,
            h4=h4,
            h1=h1,
            d1_feature=d1_feature,
            h4_feature=h4_feature,
            h1_feature=h1_feature,
        )
        value = {
            "context": snap,
            "context_compatibility": context_compatibility(snap, direction),
            "context_roles": "D1=macro_context;H4=directional_bias;H1=setup_context",
        }
        self._context_cache[key] = value
        return value

    def _context_row(self, sid, strategy, direction, setup_tf, origin, d1, h4, h1, d1_feature, h4_feature, h1_feature, *, enabled=True, **extra):
        if not enabled:
            return None
        meta = self._context(ts=origin, direction=direction, d1=d1, h4=h4, h1=h1, d1_feature=d1_feature, h4_feature=h4_feature, h1_feature=h1_feature)
        meta.update(extra)
        return SetupLifecycle(sid, strategy, direction, setup_tf, "context", origin, None, None, "ready", "d1_h4_h1_context", meta)

    def _m5_trigger(self, ts0, direction, m5, pa_m5=None, smc_m5=None, structure_m5=None, max_bars=24):
        idx = self._bar_index(m5)
        pa = self._signal_index(pa_m5); smc = self._signal_index(smc_m5); st = self._signal_index(structure_m5)
        for b in idx.window(ts0, max_bars, inclusive=True).itertuples(index=False):
            ts = b.timestamp
            if pa.matches(ts, direction, {"ENGULF", "REJECTION", "PINBAR", "OUTSIDE"}):
                return pd.Series(b._asdict()), "m5_price_action"
            if smc.matches(ts, direction, {"LIQUIDITY_SWEEP", "DISPLACEMENT", "FVG", "ORDER_BLOCK_CANDIDATE"}):
                return pd.Series(b._asdict()), "m5_smc_event"
            if st.matches(ts, direction, {"BOS", "CHOCH"}):
                return pd.Series(b._asdict()), "m5_structure_event"
        return None, "no_m5_trigger"

    def supply_demand(self, h1, m15, m5, zones_h1, *, d1=None, h4=None, d1_feature=None, h4_feature=None, h1_feature=None,
                      pa_m15=None, pa_m5=None, smc_m15=None, smc_m5=None, structure_m15=None, structure_m5=None,
                      max_m15_bars=96, max_m5_bars=24):
        context_enabled = d1 is not None or h4 is not None or h1 is not None
        h1,m15,m5 = map(prep, (h1,m15,m5)); d1 = prep(d1) if d1 is not None else h1.copy(); h4 = prep(h4) if h4 is not None else h1.copy(); z = normalize_zone_table(zones_h1); lifecycles=[]; plans=[]
        if z.empty: return lifecycles, plans
        for i,row in z.iterrows():
            ztype = str(row.get("zone_type", "")).lower()
            if ztype not in {"demand", "supply"}: continue
            proximal, distal = row.get("proximal"), row.get("distal")
            if pd.isna(proximal) or pd.isna(distal): continue
            direction = "bullish" if ztype == "demand" else "bearish"; origin = pd.Timestamp(row["timestamp"])
            sid = make_setup_id("supply_demand", direction, origin, f"zone-{i}")
            ctx=self._context_row(sid,"supply_demand",direction,"H1",origin,d1,h4,h1,d1_feature,h4_feature,h1_feature,enabled=context_enabled,zone_index=int(i));
            if ctx is not None: lifecycles.append(ctx)
            lifecycles.append(SetupLifecycle(sid,"supply_demand",direction,"H1","setup",origin,None,None,"ready","h1_zone_origin",{"zone_index":int(i)}))
            retest=None
            for b in self._bar_index(m15).window(origin,max_m15_bars,inclusive=True).itertuples(index=False):
                if float(b.low)<=float(proximal) and float(b.high)>=float(distal):
                    retest=pd.Series(b._asdict()); break
            if retest is None:
                lifecycles[-1]=SetupLifecycle(sid,"supply_demand",direction,"H1","setup",origin,None,None,"waiting","no_m15_retest",{"zone_index":int(i)}); continue
            lifecycles.append(SetupLifecycle(sid,"supply_demand",direction,"H1","confirmation",origin,retest.timestamp,None,"confirmed","m15_zone_retest",{"zone_index":int(i)}))
            trigger,reason=self._m5_trigger(retest.timestamp,direction,m5,pa_m5,smc_m5,structure_m5,max_m5_bars)
            if trigger is None:
                lifecycles[-1]=SetupLifecycle(sid,"supply_demand",direction,"H1","confirmation",origin,retest.timestamp,None,"waiting",reason,{"zone_index":int(i)}); continue
            entry=float(trigger.close); stop=float(distal); risk=abs(entry-stop)
            if risk<=0:
                lifecycles.append(SetupLifecycle(sid,"supply_demand",direction,"H1","invalidated",origin,retest.timestamp,None,"invalid","zero_or_negative_risk",{"trigger_reason":reason})); continue
            target=entry+self.default_reward_r*risk if direction=="bullish" else entry-self.default_reward_r*risk
            lifecycles.append(SetupLifecycle(sid,"supply_demand",direction,"H1","execution",origin,retest.timestamp,trigger.timestamp,"ready",reason,{"stop_basis":"zone_distal"}))
            plans.append(TradePlanV33(sid,"supply_demand",direction,trigger.timestamp,entry,stop,target,reward_r=self.default_reward_r,stop_basis="zone_distal",target_basis="R_multiple",metadata={"risk_fraction":self.risk_fraction,"mtf":"D1|H4|H1->M15->M5"}))
        return lifecycles, plans

    def divergence(self, m15,m5,divergence_events,*,d1=None,h4=None,h1=None,d1_feature=None,h4_feature=None,h1_feature=None,pa_m5=None,smc_m5=None,structure_m5=None,strategy="regular_divergence_reversal"):
        context_enabled = d1 is not None or h4 is not None or h1 is not None
        m15,m5=map(prep,(m15,m5)); d1 = prep(d1) if d1 is not None else m15.copy(); h4 = prep(h4) if h4 is not None else m15.copy(); h1 = prep(h1) if h1 is not None else m15.copy(); d=self._event_frame(divergence_events); lifecycles=[]; plans=[]
        if d.empty or "timestamp" not in d.columns: return lifecycles, plans
        for i,row in d.sort_values("timestamp").iterrows():
            kind=str(row.get("kind","")).lower(); direction="bullish" if kind=="regular_bullish" else "bearish" if kind=="regular_bearish" else ""
            if strategy=="regular_divergence_reversal" and not kind.startswith("regular_"): continue
            if not direction: continue
            sid=make_setup_id(strategy,direction,row.timestamp,str(i))
            ctx=self._context_row(sid,strategy,direction,"M15",row.timestamp,d1,h4,h1,d1_feature,h4_feature,h1_feature,enabled=context_enabled,divergence_type=kind);
            if ctx is not None: lifecycles.append(ctx)
            lifecycles.append(SetupLifecycle(sid,strategy,direction,"M15","setup",row.timestamp,None,None,"ready","m15_regular_divergence"))
            trigger,reason=self._m5_trigger(row.timestamp,direction,m5,pa_m5,smc_m5,structure_m5,36)
            if trigger is None:
                lifecycles.append(SetupLifecycle(sid,strategy,direction,"M15","confirmation",row.timestamp,None,None,"waiting",reason)); continue
            lifecycles.append(SetupLifecycle(sid,strategy,direction,"M15","confirmation",row.timestamp,trigger.timestamp,trigger.timestamp,"confirmed",reason,{"entry_on_confirmation":True}))
            recent=self._bar_index(m5).history(trigger.timestamp,12); entry=float(trigger.close); stop=float(recent.low.min()) if direction=="bullish" else float(recent.high.max()); risk=abs(entry-stop)
            if risk<=0: continue
            target=entry+self.default_reward_r*risk if direction=="bullish" else entry-self.default_reward_r*risk
            lifecycles.append(SetupLifecycle(sid,strategy,direction,"M15","execution",row.timestamp,trigger.timestamp,trigger.timestamp,"ready","m5_confirmation_entry"))
            plans.append(TradePlanV33(sid,strategy,direction,trigger.timestamp,entry,stop,target,reward_r=self.default_reward_r,stop_basis="m5_recent_extreme",target_basis="R_multiple",metadata={"risk_fraction":self.risk_fraction,"mtf":"D1|H4|H1->M15->M5"}))
        return lifecycles, plans

    def smc(self, h4,h1,m15,m5,*,d1=None,d1_feature=None,h4_feature=None,h1_feature=None,smc_h4=None,smc_h1=None,smc_m15=None,smc_m5=None,structure_h4=None,structure_h1=None,structure_m15=None,structure_m5=None,pa_m15=None,pa_m5=None,entry_model="fvg_origin",stop_buffer_price=0.25,min_tp1_r=1.0,tp1_fraction=0.60,tp2_fraction=0.25,tp3_fraction=0.15):
        context_enabled = d1 is not None or h4 is not None or h1 is not None
        h4,h1,m15,m5=map(prep,(h4,h1,m15,m5)); d1 = prep(d1) if d1 is not None else h4.copy()
        if not 0.50 <= float(tp1_fraction) <= 0.70:
            raise ValueError("tp1_fraction must be between 0.50 and 0.70")
        if not 0.20 <= float(tp2_fraction) <= 0.30:
            raise ValueError("tp2_fraction must be between 0.20 and 0.30")
        if not 0.10 <= float(tp3_fraction) <= 0.20:
            raise ValueError("tp3_fraction must be between 0.10 and 0.20")
        if round(float(tp1_fraction + tp2_fraction + tp3_fraction), 10) != 1.0:
            raise ValueError("SMC target fractions must sum to 1.0")
        if stop_buffer_price < 0:
            raise ValueError("stop_buffer_price must be non-negative")
        if min_tp1_r < 0:
            raise ValueError("min_tp1_r must be non-negative")
        self._smc_diagnostics = {}
        setups=generate_smc_setups(
            d1=d1,h4=h4,h1=h1,m15=m15,m5=m5,
            d1_feature=d1_feature,h4_feature=h4_feature,h1_feature=h1_feature,
            smc_h4=smc_h4,smc_h1=smc_h1,smc_m15=smc_m15,smc_m5=smc_m5,
            structure_h4=structure_h4,structure_h1=structure_h1,structure_m15=structure_m15,structure_m5=structure_m5,
            entry_model=entry_model,
            stop_buffer_price=stop_buffer_price,
            min_tp1_r=min_tp1_r,
            diagnostics=self._smc_diagnostics,
        )
        lifecycles=[]; plans=[]
        for o in setups:
            ctx=self._context_row(o.setup_id,"smc",o.direction,"M15",o.setup_time,d1,h4,h1,d1_feature,h4_feature,h1_feature,enabled=context_enabled,smc_spec=o.metadata.get("smc_spec"),liquidity_kind=o.metadata.get("liquidity_kind"),premium_discount=o.metadata.get("premium_discount"),D1_bias=o.metadata.get("D1_bias"),H4_bias=o.metadata.get("H4_bias"),H1_bias=o.metadata.get("H1_bias"));
            if ctx is not None: lifecycles.append(ctx)
            lifecycles.append(SetupLifecycle(o.setup_id,"smc",o.direction,"M15","setup",o.setup_time,None,None,"ready","smc_liquidity_sweep_mss_fvg",o.metadata.copy()))
            lifecycles.append(SetupLifecycle(o.setup_id,"smc",o.direction,"M15","confirmation",o.setup_time,o.shift_time,None,"confirmed","liquidity_sweep_then_mss_choch_fvg_or_ob",o.metadata.copy()))
            lifecycles.append(SetupLifecycle(o.setup_id,"smc",o.direction,"M15","execution",o.setup_time,o.shift_time,o.metadata.get("m5_fill_time"),"ready","m5_limit_touch_entry_model",{"stop_basis":"liquidity_sweep_extreme","target_basis":"nearest_M5_M15_internal_swing_TP1_required|H1_structure_TP2_optional|HTF_liquidity_TP3_optional_requires_TP2","tp1_r":o.tp1_r,**o.metadata}))
            tp2_fraction_value = float(tp2_fraction) if o.tp2 is not None else None
            tp3_fraction_value = (
                float(tp3_fraction) if o.tp3 is not None else None
            )
            plans.append(TradePlanV33(
                o.setup_id,"smc",o.direction,o.metadata.get("m5_fill_time"),o.entry_level,float(o.metadata["stop"]),float(o.tp1),
                reward_r=float(o.tp1_r),stop_basis="liquidity_sweep_extreme_plus_buffer",target_basis="tp1_required_minR|tp2_optional|tp3_optional_requires_tp2",
                metadata={
                    "risk_fraction":self.risk_fraction,
                    "mtf":"D1|H4|H1->M15->M5",
                    "target_allocation":{
                        "tp1": float(tp1_fraction), "tp2": tp2_fraction_value, "tp3": tp3_fraction_value,
                        "remaining_at_be_if_no_later_target": True,
                    },
                    "stop_buffer_price": float(stop_buffer_price),
                    "tp1_min_r": float(min_tp1_r),
                    "move_stop_to_break_even_at_target1": True,
                    **o.metadata,
                },
                target1_price=None if o.tp1 is None else float(o.tp1),
                target2_price=None if o.tp2 is None else float(o.tp2),
                target3_price=None if o.tp3 is None else float(o.tp3),
                target1_r=None if o.tp1_r is None else float(o.tp1_r),
                target2_r=None if o.tp2_r is None else float(o.tp2_r),
                target3_r=None if o.tp3_r is None else float(o.tp3_r),
                target1_fraction=float(tp1_fraction),
                target2_fraction=tp2_fraction_value,
                target3_fraction=tp3_fraction_value,
                move_stop_to_break_even_at_target1=True,
            ))
        return lifecycles, plans

    def trendline_break(self, h1,m15,m5,*,d1=None,h4=None,d1_feature=None,h4_feature=None,h1_feature=None,trend_h1=None,trend_m15=None,pa_m15=None,pa_m5=None,smc_m15=None,smc_m5=None,structure_m15=None,structure_m5=None,precomputed_origins=None):
        context_enabled = d1 is not None or h4 is not None or h1 is not None
        h4,h1,m15,m5=map(prep,(h4,h1,m15,m5)); d1 = prep(d1) if d1 is not None else h4.copy(); origins = (
            precomputed_origins
            if precomputed_origins is not None
            else build_trendline_origins(trend_h1,trend_m15,base_h1=h1,base_m15=m15)
        ); lifecycles=[]; plans=[]
        if origins.empty: return lifecycles, plans
        pa15=self._event_frame(pa_m15); smc15=self._event_frame(smc_m15); st15=self._event_frame(structure_m15)
        for _,o in origins.iterrows():
            sid=make_setup_id("trendline_break",o.direction,o.timestamp,o.reference)
            ctx=self._context_row(sid,"trendline_break",o.direction,o.timeframe,o.timestamp,d1,h4,h1,d1_feature,h4_feature,h1_feature,enabled=context_enabled,touches=int(o.touches));
            if ctx is not None: lifecycles.append(ctx)
            lifecycles.append(SetupLifecycle(sid,"trendline_break",o.direction,o.timeframe,"setup",o.timestamp,None,None,"ready","trendline_break",{"touches":int(o.touches)}))
            confirm,reason=self._first_event_confirmation(m15,o.timestamp,o.direction,max_bars=16,signal_maps=[
                (self._signal_index(pa_m15), {"ENGULF","REJECTION","PINBAR","OUTSIDE"}, "m15_price_action"),
                (self._signal_index(smc_m15), {"DISPLACEMENT","FVG","ORDER_BLOCK_CANDIDATE","LIQUIDITY_SWEEP"}, "m15_smc_event"),
                (self._signal_index(structure_m15), {"BOS","CHOCH"}, "m15_structure_event"),
            ])
            if confirm is None:
                lifecycles.append(SetupLifecycle(sid,"trendline_break",o.direction,o.timeframe,"confirmation",o.timestamp,None,None,"waiting",reason)); continue
            lifecycles.append(SetupLifecycle(sid,"trendline_break",o.direction,o.timeframe,"confirmation",o.timestamp,confirm.timestamp,None,"confirmed",reason))
            trigger,treason=self._m5_trigger(confirm.timestamp,o.direction,m5,pa_m5,smc_m5,structure_m5,16)
            if trigger is None:
                lifecycles[-1]=SetupLifecycle(sid,"trendline_break",o.direction,o.timeframe,"confirmation",o.timestamp,confirm.timestamp,None,"waiting",treason); continue
            recent=self._bar_index(m5).history(trigger.timestamp,12); entry=float(trigger.close); stop=float(recent.low.min()) if o.direction=="bullish" else float(recent.high.max()); risk=abs(entry-stop)
            if risk<=0: continue
            target=entry+self.default_reward_r*risk if o.direction=="bullish" else entry-self.default_reward_r*risk
            lifecycles.append(SetupLifecycle(sid,"trendline_break",o.direction,o.timeframe,"execution",o.timestamp,confirm.timestamp,trigger.timestamp,"ready",treason,{"stop_basis":"m5_recent_extreme"}))
            plans.append(TradePlanV33(sid,"trendline_break",o.direction,trigger.timestamp,entry,stop,target,reward_r=self.default_reward_r,stop_basis="m5_recent_extreme",target_basis="R_multiple",metadata={"risk_fraction":self.risk_fraction,"mtf":"D1|H4|H1->M15->M5","touches":int(o.touches)}))
        return lifecycles, plans

    def price_action(self, h1,m15,m5,*,d1=None,h4=None,d1_feature=None,h4_feature=None,h1_feature=None,pa_h1=None,pa_m15=None,pa_m5=None,smc_m15=None,smc_m5=None,structure_m15=None,structure_m5=None,trend_h1=None,zones_h1=None,precomputed_origins=None):
        context_enabled = d1 is not None or h4 is not None or h1 is not None
        h4,h1,m15,m5=map(prep,(h4,h1,m15,m5)); d1 = prep(d1) if d1 is not None else h4.copy(); origins = (
            precomputed_origins
            if precomputed_origins is not None
            else build_pa_origins(pa_h1,pa_m15,d1=d1,h4=h4,h1=h1,trend_h1=trend_h1,zones_h1=zones_h1)
        ); lifecycles=[]; plans=[]
        if origins.empty: return lifecycles, plans
        pa15=self._event_frame(pa_m15); smc15=self._event_frame(smc_m15); st15=self._event_frame(structure_m15)
        for _,o in origins.iterrows():
            sid=make_setup_id("price_action",o.direction,o.timestamp,o.reference)
            ctx=self._context_row(sid,"price_action",o.direction,o.timeframe,o.timestamp,d1,h4,h1,d1_feature,h4_feature,h1_feature,enabled=context_enabled,origin_event=o.event);
            if ctx is not None: lifecycles.append(ctx)
            lifecycles.append(SetupLifecycle(sid,"price_action",o.direction,o.timeframe,"setup",o.timestamp,None,None,"ready",str(o.event)))
            confirm,reason=self._first_event_confirmation(m15,o.timestamp,o.direction,max_bars=32,signal_maps=[
                (self._signal_index(pa_m15), {"ENGULF","REJECTION","PINBAR","OUTSIDE","INSIDE_BREAK","BREAK_RETEST"}, "m15_price_action"),
            ])
            if confirm is None:
                lifecycles.append(SetupLifecycle(sid,"price_action",o.direction,o.timeframe,"confirmation",o.timestamp,None,None,"waiting",reason)); continue
            lifecycles.append(SetupLifecycle(sid,"price_action",o.direction,o.timeframe,"confirmation",o.timestamp,confirm.timestamp,None,"confirmed",reason))
            trigger,treason=self._m5_trigger(confirm.timestamp,o.direction,m5,pa_m5,smc_m5,structure_m5,16)
            if trigger is None:
                lifecycles[-1]=SetupLifecycle(sid,"price_action",o.direction,o.timeframe,"confirmation",o.timestamp,confirm.timestamp,None,"waiting",treason); continue
            entry=float(trigger.close)
            # Stop behind the M15 confirmation structure, with M5 only providing execution.
            cb_low=float(confirm.low) if hasattr(confirm,"low") else entry
            cb_high=float(confirm.high) if hasattr(confirm,"high") else entry
            stop=cb_low if o.direction=="bullish" else cb_high
            risk=abs(entry-stop)
            if risk<=0: continue
            target=entry+self.default_reward_r*risk if o.direction=="bullish" else entry-self.default_reward_r*risk
            lifecycles.append(SetupLifecycle(sid,"price_action",o.direction,o.timeframe,"execution",o.timestamp,confirm.timestamp,trigger.timestamp,"ready",treason,{"stop_basis":"m5_recent_extreme"}))
            plans.append(TradePlanV33(sid,"price_action",o.direction,trigger.timestamp,entry,stop,target,reward_r=self.default_reward_r,stop_basis="m5_recent_extreme",target_basis="R_multiple",metadata={"risk_fraction":self.risk_fraction,"mtf":"D1|H4|H1->M15->M5"}))
        return lifecycles, plans

    def david_paul(self, m15,m5,*,d1=None,h4=None,h1=None,d1_feature=None,h4_feature=None,h1_feature=None,precomputed_origins=None,precomputed_m15=None,diagnostics=None):
        context_enabled = d1 is not None or h4 is not None or h1 is not None
        m15,m5=map(prep,(m15,m5)); d1 = prep(d1) if d1 is not None else m15.copy(); h4 = prep(h4) if h4 is not None else m15.copy(); h1 = prep(h1) if h1 is not None else m15.copy(); lifecycles=[]; plans=[]
        dp_m15 = (
            precomputed_m15
            if precomputed_m15 is not None
            else __import__("trading_system.strategy_v33.david_paul_reverse", fromlist=["stochastic_1433"]).stochastic_1433(m15)
        )
        origin_diagnostics = []

        # David Paul reverse divergence is formed on H4/H1, then confirmed on M15 and executed on M5.
        if precomputed_origins is not None:
            setups = precomputed_origins.copy()
        else:
            origins=[]
            for tf,frame in (("H4",h4),("H1",h1)):
                frame_diagnostics = []
                s=build_reverse_divergence_setups(
                    frame,
                    timeframe=tf,
                    max_gap=24,
                    diagnostics=frame_diagnostics,
                )
                origin_diagnostics.extend(
                    item for item in frame_diagnostics
                    if item.get("stage") == "origin_scan_summary"
                )
                if not s.empty:
                    origins.append(s)

            if not origins:
                if diagnostics is not None:
                    diagnostics.extend(origin_diagnostics)
                    diagnostics.append({
                        "stage": "orchestrator_summary",
                        "raw_origin_candidates": sum(
                            int(item.get("bullish_divergence_candidates", 0))
                            + int(item.get("bearish_divergence_candidates", 0))
                            for item in origin_diagnostics
                        ),
                        "ema89_accepted_origins": sum(
                            int(item.get("ema89_accepted", 0))
                            for item in origin_diagnostics
                        ),
                        "ema89_rejected_origins": sum(
                            int(item.get("ema89_rejected", 0))
                            for item in origin_diagnostics
                        ),
                        "origin_count": 0,
                        "lifecycle_count": 0,
                        "plan_count": 0,
                        "reason": "no_ema89_valid_h1_h4_origins",
                    })
                return lifecycles, plans
            setups=pd.concat(origins,ignore_index=True).sort_values(["timestamp","setup_tf"]).drop_duplicates(["timestamp","direction","setup_tf"]).reset_index(drop=True)

        def _pivot_available_at(origin):
            # New origin rows carry this directly. Derive it for older externally
            # supplied precomputed origins; fail closed if the right-hand bars
            # required to confirm the pivot are not present in the source history.
            value = origin.get("pivot_confirmation_time") if hasattr(origin, "get") else None
            if value is not None and not pd.isna(value):
                return pd.Timestamp(value)
            timeframe = str(origin.setup_tf).upper()
            source = h4 if timeframe == "H4" else h1 if timeframe == "H1" else None
            if source is None or source.empty:
                return None
            origin_ts = pd.Timestamp(origin.timestamp)
            positions = source["timestamp"].searchsorted(origin_ts, side="left")
            if positions >= len(source) or pd.Timestamp(source["timestamp"].iloc[int(positions)]) != origin_ts:
                return None
            right_index = int(positions) + 2
            if right_index >= len(source):
                return None
            return pd.Timestamp(_bar_close_times(source["timestamp"], timeframe).iloc[right_index])

        for i,o in setups.iterrows():
            sid=make_setup_id("david_paul_reverse_divergence",o.direction,o.timestamp,o.reference)
            pivot_available_at = _pivot_available_at(o)
            meta_ts = pivot_available_at if pivot_available_at is not None else pd.Timestamp(o.timestamp)
            meta=self._context(ts=meta_ts,direction=o.direction,d1=d1,h4=h4,h1=h1,d1_feature=d1_feature,h4_feature=h4_feature,h1_feature=h1_feature)
            meta.update({"method":"user_specified_david_paul_baseline","trend_filter":"89EMA","oscillator":"stochastic_14_3_3","reverse_divergence":"price_HL_vs_oscillator_LL" if o.direction=="bullish" else "price_LH_vs_oscillator_HH","ma_value":float(o.ma_value),"setup_tf":str(o.setup_tf),"price_extreme":float(o.price_extreme)})
            if pivot_available_at is not None:
                meta["pivot_confirmation_time"] = pivot_available_at.isoformat()
            lifecycles.append(SetupLifecycle(sid,"david_paul_reverse_divergence",o.direction,str(o.setup_tf),"context",o.timestamp,None,None,"ready","d1_h4_h1_context",meta))
            lifecycles.append(SetupLifecycle(sid,"david_paul_reverse_divergence",o.direction,str(o.setup_tf),"setup",o.timestamp,None,None,"ready",str(o.event),meta.copy()))
            if pivot_available_at is None:
                lifecycles.append(SetupLifecycle(sid,"david_paul_reverse_divergence",o.direction,str(o.setup_tf),"confirmation",o.timestamp,None,None,"waiting","insufficient_pivot_confirmation_history",{"required_right_bars":2}))
                continue

            conf,creason=find_confirmation(m15,pivot_available_at,o.direction,max_bars=16,allow_next_candle=False,prepared=dp_m15)
            if conf is None:
                stop_breach = _first_dp_stop_breach(
                    m15,
                    "M15",
                    pivot_available_at,
                    o.direction,
                    float(o.price_extreme),
                    max_bars=16,
                )
                if stop_breach is not None:
                    lifecycles.append(
                        SetupLifecycle(
                            sid,
                            "david_paul_reverse_divergence",
                            o.direction,
                            str(o.setup_tf),
                            "invalidated",
                            o.timestamp,
                            None,
                            None,
                            "rejected",
                            "divergence_pivot_breached_before_confirmation",
                            {
                                "stop_basis": "divergence_pivot_extreme",
                                **stop_breach,
                            },
                        )
                    )
                    continue
                lifecycles.append(SetupLifecycle(sid,"david_paul_reverse_divergence",o.direction,str(o.setup_tf),"confirmation",o.timestamp,None,None,"waiting",creason,{"pivot_confirmation_time":pivot_available_at.isoformat()})); continue

            conf_open = pd.Timestamp(conf.timestamp)
            conf_pos = int(dp_m15["timestamp"].searchsorted(conf_open, side="left"))
            if conf_pos >= len(dp_m15) or pd.Timestamp(dp_m15["timestamp"].iloc[conf_pos]) != conf_open:
                lifecycles.append(SetupLifecycle(sid,"david_paul_reverse_divergence",o.direction,str(o.setup_tf),"confirmation",o.timestamp,None,None,"waiting","confirmation_bar_not_in_prepared_history",{"pivot_confirmation_time":pivot_available_at.isoformat()})); continue
            conf_available_at = pd.Timestamp(_bar_close_times(dp_m15["timestamp"],"M15").iloc[conf_pos])
            stop_breach = _first_dp_stop_breach(
                m15,
                "M15",
                pivot_available_at,
                o.direction,
                float(o.price_extreme),
                max_bars=16,
                through=conf_available_at,
            )
            if stop_breach is not None:
                lifecycles.append(
                    SetupLifecycle(
                        sid,
                        "david_paul_reverse_divergence",
                        o.direction,
                        str(o.setup_tf),
                        "invalidated",
                        o.timestamp,
                        None,
                        None,
                        "rejected",
                        "divergence_pivot_breached_before_confirmation",
                        {
                            "stop_basis": "divergence_pivot_extreme",
                            **stop_breach,
                        },
                    )
                )
                continue
            confirmation_meta = {
                "confirmation_modes":"stochastic|short_term_swing_break|four_bar_fractal_reversal",
                "pivot_confirmation_time":pivot_available_at.isoformat(),
                "m15_confirmation_bar_open_time":conf_open.isoformat(),
                "m15_confirmation_available_at":conf_available_at.isoformat(),
            }
            lifecycles.append(SetupLifecycle(sid,"david_paul_reverse_divergence",o.direction,str(o.setup_tf),"confirmation",o.timestamp,conf_available_at,None,"confirmed",creason,confirmation_meta))

            trigger,treason=find_execution_trigger(m5,conf_available_at,o.direction,max_bars=24,allow_next_candle=False,prepared=m5)
            if trigger is None:
                stop_breach = _first_dp_stop_breach(
                    m5,
                    "M5",
                    conf_available_at,
                    o.direction,
                    float(o.price_extreme),
                    max_bars=24,
                )
                if stop_breach is not None:
                    lifecycles.append(
                        SetupLifecycle(
                            sid,
                            "david_paul_reverse_divergence",
                            o.direction,
                            str(o.setup_tf),
                            "invalidated",
                            o.timestamp,
                            conf_available_at,
                            None,
                            "rejected",
                            "divergence_pivot_breached_before_execution",
                            {
                                "stop_basis": "divergence_pivot_extreme",
                                **stop_breach,
                            },
                        )
                    )
                    continue
                lifecycles[-1]=SetupLifecycle(sid,"david_paul_reverse_divergence",o.direction,str(o.setup_tf),"confirmation",o.timestamp,conf_available_at,None,"waiting",treason,confirmation_meta); continue

            trigger_open = pd.Timestamp(trigger.timestamp)
            trigger_pos = int(m5["timestamp"].searchsorted(trigger_open, side="left"))
            if trigger_pos >= len(m5) or pd.Timestamp(m5["timestamp"].iloc[trigger_pos]) != trigger_open:
                lifecycles[-1]=SetupLifecycle(sid,"david_paul_reverse_divergence",o.direction,str(o.setup_tf),"confirmation",o.timestamp,conf_available_at,None,"waiting","trigger_bar_not_in_prepared_history",confirmation_meta); continue
            trigger_available_at = pd.Timestamp(_bar_close_times(m5["timestamp"],"M5").iloc[trigger_pos])

            entry = float(trigger.close)
            stop = float(o.price_extreme)
            stop_breach = _first_dp_stop_breach(
                m5,
                "M5",
                conf_available_at,
                o.direction,
                stop,
                max_bars=24,
                through=trigger_available_at,
            )
            if stop_breach is not None:
                lifecycles.append(
                    SetupLifecycle(
                        sid,
                        "david_paul_reverse_divergence",
                        o.direction,
                        str(o.setup_tf),
                        "invalidated",
                        o.timestamp,
                        conf_available_at,
                        trigger_available_at,
                        "rejected",
                        "divergence_pivot_breached_before_execution",
                        {
                            "stop_basis": "divergence_pivot_extreme",
                            **stop_breach,
                        },
                    )
                )
                continue
            prices_are_finite = np.isfinite(entry) and np.isfinite(stop)
            stop_side_valid = prices_are_finite and (
                (o.direction == "bullish" and stop < entry)
                or (o.direction == "bearish" and stop > entry)
            )
            if not stop_side_valid:
                reason = (
                    "divergence_pivot_not_valid_at_entry"
                    if prices_are_finite
                    else "invalid_entry_or_divergence_pivot_price"
                )
                lifecycles.append(
                    SetupLifecycle(
                        sid,
                        "david_paul_reverse_divergence",
                        o.direction,
                        str(o.setup_tf),
                        "invalidated",
                        o.timestamp,
                        conf_available_at,
                        trigger_available_at,
                        "rejected",
                        reason,
                        {
                            "stop_basis": "divergence_pivot_extreme",
                            "entry_price": entry,
                            "stop_price": stop,
                            "stop_side_valid": False,
                        },
                    )
                )
                continue
            risk = abs(entry - stop)
            target=entry+self.default_reward_r*risk if o.direction=="bullish" else entry-self.default_reward_r*risk
            execution_meta={
                "stop_basis":"divergence_pivot_extreme",
                "pivot_confirmation_time":pivot_available_at.isoformat(),
                "m15_confirmation_bar_open_time":conf_open.isoformat(),
                "m15_confirmation_available_at":conf_available_at.isoformat(),
                "m5_trigger_bar_open_time":trigger_open.isoformat(),
                "m5_trigger_available_at":trigger_available_at.isoformat(),
            }
            lifecycles.append(SetupLifecycle(sid,"david_paul_reverse_divergence",o.direction,str(o.setup_tf),"execution",o.timestamp,conf_available_at,trigger_available_at,"ready",treason,execution_meta))
            plans.append(TradePlanV33(sid,"david_paul_reverse_divergence",o.direction,trigger.timestamp,entry,stop,target,reward_r=self.default_reward_r,stop_basis="divergence_pivot_extreme",target_basis="R_multiple",metadata={"risk_fraction":self.risk_fraction,"mtf":f"D1|H4|H1->{str(o.setup_tf)}->M15->M5","entry_confirmation":"short_term_swing_or_4bar_fractal",**execution_meta}))
        if diagnostics is not None:
            diagnostics.extend(origin_diagnostics)

            lifecycle_counts = {}
            for item in lifecycles:
                key = (
                    str(item.setup_tf),
                    str(item.stage),
                    str(item.status),
                    str(item.reason),
                )
                lifecycle_counts[key] = lifecycle_counts.get(key, 0) + 1

            diagnostics.append({
                "stage": "lifecycle_summary",
                "lifecycle_count": len(lifecycles),
                "counts": [
                    {
                        "setup_tf": key[0],
                        "lifecycle_stage": key[1],
                        "status": key[2],
                        "reason": key[3],
                        "count": count,
                    }
                    for key, count in sorted(lifecycle_counts.items())
                ],
            })

            diagnostics.append({
                "stage": "orchestrator_summary",
                "raw_origin_candidates": sum(
                    int(item.get("bullish_divergence_candidates", 0))
                    + int(item.get("bearish_divergence_candidates", 0))
                    for item in origin_diagnostics
                ),
                "ema89_accepted_origins": sum(
                    int(item.get("ema89_accepted", 0))
                    for item in origin_diagnostics
                ),
                "ema89_rejected_origins": sum(
                    int(item.get("ema89_rejected", 0))
                    for item in origin_diagnostics
                ),
                "origin_count": len(setups),
                "lifecycle_count": len(lifecycles),
                "plan_count": len(plans),
            })

        return lifecycles, plans

    def run(self, *, frames, features=None, fundamental_events=None, daily_context=None, smc_entry_model="fvg_origin", smc_stop_buffer_price=0.25, smc_min_tp1_r=1.0, smc_tp1_fraction=0.60, smc_tp2_fraction=0.25, smc_tp3_fraction=0.15):
        features=features or {}
        self._bar_cache.clear(); self._signal_cache.clear()
        self._context_cache.clear(); self._context_cache_frame_key = None
        required={"D1","H4","H1","M15","M5"}
        if not required.issubset(frames):
            missing=sorted(required-set(frames)); raise ValueError(f"Missing required MTF frames: {missing}")
        d1,h4,h1,m15,m5=[prep(frames[k]) for k in ("D1","H4","H1","M15","M5")]
        get=lambda k: features.get(k)
        lifecycles=[]; plans=[]
        l,p=self.smc(h4,h1,m15,m5,d1=d1,d1_feature=get("mtf_context_D1"),h4_feature=get("mtf_context_H4"),h1_feature=get("mtf_context_H1"),smc_h4=get("smc_H4"),smc_h1=get("smc_H1"),smc_m15=get("smc_M15"),smc_m5=get("smc_M5"),structure_h4=get("structure_H4"),structure_h1=get("structure_H1"),structure_m15=get("structure_M15"),structure_m5=get("structure_M5"),pa_m15=get("price_action_M15"),pa_m5=get("price_action_M5"),entry_model=smc_entry_model,stop_buffer_price=smc_stop_buffer_price,min_tp1_r=smc_min_tp1_r,tp1_fraction=smc_tp1_fraction,tp2_fraction=smc_tp2_fraction,tp3_fraction=smc_tp3_fraction); lifecycles+=l; plans+=p
        if "supply_demand_H1" in features:
            l,p=self.supply_demand(h1,m15,m5,features["supply_demand_H1"],d1=d1,h4=h4,d1_feature=get("mtf_context_D1"),h4_feature=get("mtf_context_H4"),h1_feature=get("mtf_context_H1"),pa_m15=get("price_action_M15"),pa_m5=get("price_action_M5"),smc_m15=get("smc_M15"),smc_m5=get("smc_M5"),structure_m15=get("structure_M15"),structure_m5=get("structure_M5")); lifecycles+=l; plans+=p
        if "divergence_M15" in features:
            l,p=self.divergence(m15,m5,features["divergence_M15"],d1=d1,h4=h4,h1=h1,d1_feature=get("mtf_context_D1"),h4_feature=get("mtf_context_H4"),h1_feature=get("mtf_context_H1"),pa_m5=get("price_action_M5"),smc_m5=get("smc_M5"),structure_m5=get("structure_M5")); lifecycles+=l; plans+=p
        l,p=self.trendline_break(h1,m15,m5,d1=d1,h4=h4,d1_feature=get("mtf_context_D1"),h4_feature=get("mtf_context_H4"),h1_feature=get("mtf_context_H1"),trend_h1=get("trendlines_H1"),trend_m15=get("trendlines_M15"),pa_m15=get("price_action_M15"),pa_m5=get("price_action_M5"),smc_m15=get("smc_M15"),smc_m5=get("smc_M5"),structure_m15=get("structure_M15"),structure_m5=get("structure_M5")); lifecycles+=l; plans+=p
        l,p=self.price_action(h1,m15,m5,d1=d1,h4=h4,d1_feature=get("mtf_context_D1"),h4_feature=get("mtf_context_H4"),h1_feature=get("mtf_context_H1"),pa_h1=get("price_action_H1"),pa_m15=get("price_action_M15"),pa_m5=get("price_action_M5"),smc_m15=get("smc_M15"),smc_m5=get("smc_M5"),structure_m15=get("structure_M15"),structure_m5=get("structure_M5"),trend_h1=get("trendlines_H1"),zones_h1=get("supply_demand_H1")); lifecycles+=l; plans+=p
        l,p=self.david_paul(m15,m5,d1=d1,h4=h4,h1=h1,d1_feature=get("mtf_context_D1"),h4_feature=get("mtf_context_H4"),h1_feature=get("mtf_context_H1")); lifecycles+=l; plans+=p
        lf=pd.DataFrame([x.__dict__ for x in lifecycles]); tp=pd.DataFrame([x.__dict__ for x in plans])
        if not lf.empty:
            rank={stage:i for i,stage in enumerate(STAGES)}
            lf=lf.drop_duplicates(["setup_id","stage"],keep="last").assign(_stage_rank=lambda z:z["stage"].map(rank).fillna(-1)).sort_values(["origin_time","setup_id","_stage_rank"]).drop(columns="_stage_rank").reset_index(drop=True)
        if not tp.empty: tp=tp.drop_duplicates("setup_id",keep="last").sort_values("entry_time").reset_index(drop=True)

        # Soft historical fundamental evaluation for SMC. Fundamentals never
        # invalidate an SMC setup; they provide directional context/score.
        if not tp.empty and not lf.empty and (fundamental_events is not None or daily_context is not None):
            news_events = prepare_news_events(fundamental_events)
            origin_map = (
                lf.loc[lf["strategy"].eq("smc"), ["setup_id", "origin_time"]]
                .drop_duplicates("setup_id", keep="last")
                .set_index("setup_id")
            )
            f_rows = []
            for sid, direction in zip(tp["setup_id"], tp["direction"]):
                if sid not in origin_map.index:
                    f_rows.append({})
                    continue
                origin = pd.Timestamp(origin_map.loc[sid, "origin_time"])
                snap = snapshot_at(news_events, origin, daily_context=daily_context)
                direction_bias = "bullish" if direction == "bullish" else "bearish" if direction == "bearish" else "neutral"
                fdf = pd.DataFrame([{
                    "timestamp": origin,
                    "direction_bias": direction_bias,
                    "macro_confidence": snap.macro_confidence,
                    "gold_bias": snap.gold_bias,
                    "macro_conflict": snap.macro_conflict,
                }])
                fscore, _ = _family_fundamental(fdf)
                f_rows.append({
                    "fundamental_score": float(fscore.iloc[0]),
                    "fundamental_available": bool(snap.available),
                    "gold_bias": snap.gold_bias,
                    "usd_bias": snap.usd_bias,
                    "geopolitical_risk": snap.geopolitical_risk,
                    "inflation_pressure": snap.inflation_pressure,
                    "monetary_policy_bias": snap.monetary_policy_bias,
                    "energy_pressure": snap.energy_pressure,
                    "macro_confidence": float(snap.macro_confidence),
                    "macro_conflict": bool(snap.macro_conflict),
                    "fundamental_alignment": (
                        "supportive" if (
                            (direction == "bullish" and snap.gold_bias == "bullish")
                            or (direction == "bearish" and snap.gold_bias == "bearish")
                        ) else
                        "conflicting" if (
                            (direction == "bullish" and snap.gold_bias == "bearish")
                            or (direction == "bearish" and snap.gold_bias == "bullish")
                        ) else "neutral"
                    ),
                })
            if f_rows:
                ff = pd.DataFrame(f_rows, index=tp.index)
                for col in ff.columns:
                    tp[col] = ff[col]

        # Universal V33.20+ session/news gate. Strategy-specific setup logic stays
        # unchanged, but no new setup or entry is allowed during the daily rollover,
        # weekend, or the configured high-impact news window.
        news_events = prepare_news_events(fundamental_events)
        if not lf.empty:
            allowed_origin = lf["origin_time"].map(
                lambda x: setup_reading_allowed(pd.Timestamp(x), news_events)[0]
            )
            lf = lf.loc[allowed_origin].reset_index(drop=True)
        if not tp.empty:
            allowed_entry = tp["entry_time"].map(
                lambda x: setup_reading_allowed(pd.Timestamp(x), news_events)[0]
            )
            tp = tp.loc[allowed_entry].reset_index(drop=True)

            # Attach the causal fundamental snapshot as descriptive evidence.
            # The high-impact news gate is the hard execution gate; macro bias/conflict
            # is retained for later analysis rather than silently becoming a new blocker.
            snapshots = []
            for ts0 in tp["entry_time"]:
                snap = snapshot_at(
                    news_events,
                    pd.Timestamp(ts0),
                    daily_context=daily_context,
                )
                snapshots.append({
                    "fundamental_available": snap.available,
                    "gold_bias": snap.gold_bias,
                    "usd_bias": snap.usd_bias,
                    "macro_confidence": snap.macro_confidence,
                    "macro_conflict": snap.macro_conflict,
                    "active_high_impact_events": snap.active_high_impact_events,
                    "news_lock_active": snap.news_lock_active,
                    "news_lock_reason": snap.news_lock_reason,
                })
            if snapshots:
                sf = pd.DataFrame(snapshots, index=tp.index)
                for col in sf.columns:
                    tp[col] = sf[col]

        return lf,tp
