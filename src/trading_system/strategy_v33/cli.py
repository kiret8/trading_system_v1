from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from .orchestrator import StrategyOrchestratorV33
from .serialization import parquet_safe
from .schema import STAGES

def read_p(path: Path) -> pd.DataFrame: return pd.read_parquet(path)

def main()->None:
    p=argparse.ArgumentParser(description="V33.20 full MTF lifecycle with causal SMC M5 execution, TP1-required minimum-R targets, structural sweep SL buffer, TP3-requires-TP2, and SMC execution-event arbitration")
    p.add_argument("--data-dir",type=Path,default=Path("data/processed"))
    p.add_argument("--d1",type=Path,required=True); p.add_argument("--h4",type=Path,required=True); p.add_argument("--h1",type=Path,required=True); p.add_argument("--m15",type=Path,required=True); p.add_argument("--m5",type=Path,required=True)
    p.add_argument("--supply-demand-h1",type=Path); p.add_argument("--divergence-m15",type=Path)
    p.add_argument("--news-events",type=Path,default=Path("data/processed/fundamental/news_events.parquet"),help="Historical causal news events parquet")
    p.add_argument("--gdelt-daily-context",type=Path,default=Path("data/processed/fundamental/gdelt_daily_context.parquet"),help="Causal-availability GDELT daily context parquet")
    p.add_argument("--smc-entry-model",choices=("fvg_origin","fvg_ce","order_block"),default="fvg_origin")
    p.add_argument("--smc-stop-buffer-price",type=float,default=0.25,help="XAUUSD structural sweep SL buffer in price units")
    p.add_argument("--smc-min-tp1-r",type=float,default=1.0,help="Minimum TP1 R multiple for SMC execution eligibility")
    p.add_argument("--smc-tp1-fraction",type=float,default=0.60)
    p.add_argument("--smc-tp2-fraction",type=float,default=0.25)
    p.add_argument("--smc-tp3-fraction",type=float,default=0.15)
    p.add_argument("--output-dir",type=Path,default=Path("data/processed/v33_lifecycle"))
    a=p.parse_args(); frames={tf:read_p(path) for tf,path in (("D1",a.d1),("H4",a.h4),("H1",a.h1),("M15",a.m15),("M5",a.m5))}; features={}
    for tf in ("D1","H4","H1","M15","M5"):
        for folder,name in (("smc","smc"),("structure","structure"),("price_action","price_action"),("volume","volume"),("market_profile","market_profile"),("flow","flow_context"),("mtf_context","mtf_context"),("trendlines","trendlines")):
            path=a.data_dir/folder/f"XAUUSD_{tf}_{name}.parquet"
            if path.exists(): features[f"{name}_{tf}"]=read_p(path)
    fundamental_events = read_p(a.news_events) if a.news_events and a.news_events.exists() else pd.DataFrame()
    daily_context = read_p(a.gdelt_daily_context) if a.gdelt_daily_context and a.gdelt_daily_context.exists() else pd.DataFrame()
    if a.supply_demand_h1 and a.supply_demand_h1.exists(): features["supply_demand_H1"]=read_p(a.supply_demand_h1)
    if a.divergence_m15 and a.divergence_m15.exists(): features["divergence_M15"]=read_p(a.divergence_m15)
    orch=StrategyOrchestratorV33(); lifecycle,trades=orch.run(frames=frames,features=features,fundamental_events=fundamental_events,daily_context=daily_context,smc_entry_model=a.smc_entry_model,smc_stop_buffer_price=a.smc_stop_buffer_price,smc_min_tp1_r=a.smc_min_tp1_r,smc_tp1_fraction=a.smc_tp1_fraction,smc_tp2_fraction=a.smc_tp2_fraction,smc_tp3_fraction=a.smc_tp3_fraction); a.output_dir.mkdir(parents=True,exist_ok=True)
    parquet_safe(lifecycle).to_parquet(a.output_dir/"setup_lifecycle.parquet",index=False); parquet_safe(trades).to_parquet(a.output_dir/"trade_plans.parquet",index=False)
    unique=0 if lifecycle.empty else int(lifecycle.setup_id.nunique()); print(f"FEATURE_LAYERS={len(features):,}"); print(f"UNIQUE_SETUPS={unique:,}"); print(f"LIFECYCLE_ROWS={len(lifecycle):,}"); print(f"TRADE_PLANS={len(trades):,}")
    if not lifecycle.empty:
        print("\nTERMINAL_STATES:")
        stage_rank = {stage: i for i, stage in enumerate(STAGES)}
        terminal = lifecycle.assign(_stage_rank=lifecycle["stage"].map(stage_rank).fillna(-1))
        terminal = terminal.sort_values(["setup_id", "_stage_rank", "origin_time"]).groupby("setup_id", sort=False).tail(1)
        print(terminal.groupby(["strategy", "stage", "status"]).size().to_string())
        print("\nINTEGRITY_CHECK:")
        print(f"unique_setup_ids={lifecycle.setup_id.nunique():,}")
        print(f"trade_plans={len(trades):,}")
        execution_ready = int(((lifecycle["stage"] == "execution") & (lifecycle["status"] == "ready")).sum())
        print(f"execution_ready_rows={execution_ready:,}")
        print(f"unexecuted_or_waiting={lifecycle.setup_id.nunique() - execution_ready:,}")
    if hasattr(orch, "_smc_diagnostics") and orch._smc_diagnostics:
        print("\nSMC_DIAGNOSTICS:")
        for k, v in orch._smc_diagnostics.items():
            if k in {"rr_rejections", "arbiter_rejections", "funnel_rejections"}:
                continue
            print(f"{k}={v:,}")
        arbiter_rejections = orch._smc_diagnostics.get("arbiter_rejections", [])
        if arbiter_rejections:
            arb_path = a.output_dir / "smc_arbiter_rejections.csv"
            pd.DataFrame(arbiter_rejections).to_csv(arb_path, index=False)
            print(f"arbiter_rejections_file={arb_path}")
        funnel_rejections = orch._smc_diagnostics.get("funnel_rejections", [])
        if funnel_rejections:
            funnel_path = a.output_dir / "smc_funnel_rejections.csv"
            pd.DataFrame(funnel_rejections).to_csv(funnel_path, index=False)
            print(f"funnel_rejections_file={funnel_path}")
        for rejection in orch._smc_diagnostics.get("rr_rejections", []):
            print("RR_REJECTION=" + json.dumps(rejection, sort_keys=True))
    if not trades.empty:
        print("\nTRADE_PLANS_BY_STRATEGY:"); print(trades.groupby(["strategy","direction"]).size().to_string())

if __name__=="__main__": main()
