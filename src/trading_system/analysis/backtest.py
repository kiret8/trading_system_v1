from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from trading_system.backtesting.engine import BacktestConfig, backtest_trade_plans, summarize_backtest


def _attach_zone_distal(plans: pd.DataFrame, processed_dir: Path) -> pd.DataFrame:
    if plans.empty or 'strategy_id' not in plans.columns:
        return plans
    out = plans.copy()
    if 'zone_distal' not in out.columns:
        out['zone_distal'] = pd.NA
    if 'zone_id' not in out.columns:
        out['zone_id'] = pd.NA
    sd_mask = out['strategy_id'].astype(str).eq('supply_demand_retest')
    if not sd_mask.any():
        return out
    for tf in sorted(out.loc[sd_mask, 'timeframe'].astype(str).unique()):
        zones_p = processed_dir / 'supply_demand' / f'XAUUSD_{tf}_supply_demand.parquet'
        retest_p = processed_dir / 'zone_retests' / f'XAUUSD_{tf}_retest.parquet'
        if not zones_p.exists() or not retest_p.exists():
            continue
        zones = pd.read_parquet(zones_p).copy()
        ret = pd.read_parquet(retest_p).copy()
        if ret.empty or zones.empty:
            continue
        ret['timestamp'] = pd.to_datetime(ret['timestamp'], utc=True)
        zones = zones.reset_index(drop=True).copy()
        zones['zone_id'] = range(len(zones))
        keep = [c for c in ['zone_id','proximal','distal','zone_type','evidence_score'] if c in zones.columns]
        ret = ret.merge(zones[keep], on='zone_id', how='left', suffixes=('','_zone'))
        ret = ret.sort_values(['timestamp','zone_id'])
        sub = out[(out['timeframe'].astype(str)==tf) & sd_mask].copy()
        sub['event_timestamp'] = pd.to_datetime(sub['event_timestamp'], utc=True)
        # Exact timestamp first. If several zones are touched on the same bar,
        # choose the highest evidence score; this is still causal.
        ret_best = ret.sort_values(['timestamp','evidence_score','zone_id']).drop_duplicates('timestamp', keep='last')
        merged = sub[['trade_event_id','event_timestamp']].merge(ret_best[['timestamp','zone_id','distal']], left_on='event_timestamp', right_on='timestamp', how='left')
        idx_map = dict(zip(merged['trade_event_id'].astype(str), merged.index))
        values = merged.set_index('trade_event_id')
        mask_idx = out.index[out['trade_event_id'].astype(str).isin(values.index)]
        for oi in mask_idx:
            key = str(out.at[oi,'trade_event_id'])
            if key in values.index:
                out.at[oi,'zone_id'] = values.at[key,'zone_id']
                out.at[oi,'zone_distal'] = values.at[key,'distal']
    return out


def main() -> None:
    p = argparse.ArgumentParser(description='Causal research backtest with per-strategy results; no live execution.')
    p.add_argument('--processed-dir', type=Path, default=Path('data/processed'))
    p.add_argument('--trade-plan-dir', type=Path, default=Path('data/processed/trade_plans'))
    p.add_argument('--output-dir', type=Path, default=Path('data/processed/backtest'))
    p.add_argument('--target-r', type=float, default=2.0)
    p.add_argument('--slippage-points', type=float, default=0.0)
    p.add_argument('--point', type=float, default=0.01)
    p.add_argument('--same-bar-policy', choices=['stop_first','target_first','ambiguous'], default='stop_first')
    p.add_argument('--max-bars', type=int, default=None)
    p.add_argument('--news-events', type=Path, default=Path('data/processed/fundamental/news_events.parquet'))
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    news_events = pd.read_parquet(args.news_events) if args.news_events.exists() else pd.DataFrame()
    if news_events.empty:
        print(f'NEWS_EVENTS=0 (missing or empty: {args.news_events})')
    else:
        print(f'NEWS_EVENTS={len(news_events):,} -> {args.news_events.resolve()}')
    all_summaries=[]
    for tf in ('M15','M5'):
        bars_p = args.processed_dir / f'XAUUSD_{tf}.parquet'
        plans_p = args.trade_plan_dir / f'XAUUSD_{tf}_trade_plans.parquet'
        if not bars_p.exists() or not plans_p.exists():
            print(f'{tf}: SKIP (missing bars/trade plans)')
            continue
        bars = pd.read_parquet(bars_p)
        plans = _attach_zone_distal(pd.read_parquet(plans_p), args.processed_dir)
        # Rebuild S/D stop only when a causal zone distal was found.
        if 'zone_distal' in plans.columns:
            mask = plans['strategy_id'].astype(str).eq('supply_demand_retest') & pd.to_numeric(plans['zone_distal'], errors='coerce').notna()
            for idx, row in plans.loc[mask].iterrows():
                entry=float(row['entry_price']); distal=float(row['zone_distal'])
                if str(row['direction'])=='long' and distal < entry:
                    plans.at[idx,'stop_price']=distal
                    plans.at[idx,'stop_distance']=abs(entry-distal)
                    plans.at[idx,'target_price']=entry+float(row['target_r'])*abs(entry-distal)
                    plans.at[idx,'stop_basis']='zone_distal'
                elif str(row['direction'])=='short' and distal > entry:
                    plans.at[idx,'stop_price']=distal
                    plans.at[idx,'stop_distance']=abs(entry-distal)
                    plans.at[idx,'target_price']=entry-float(row['target_r'])*abs(entry-distal)
                    plans.at[idx,'stop_basis']='zone_distal'
        trades = backtest_trade_plans(bars, plans, BacktestConfig(point=args.point, slippage_points_per_side=args.slippage_points, same_bar_policy=args.same_bar_policy, max_bars=args.max_bars, news_events=news_events))
        trades_path=args.output_dir/f'XAUUSD_{tf}_backtest_trades.parquet'
        summary=summarize_backtest(trades)
        summary_path=args.output_dir/f'XAUUSD_{tf}_backtest_summary.parquet'
        trades.to_parquet(trades_path,index=False)
        summary.to_parquet(summary_path,index=False)
        if not summary.empty:
            all_summaries.append(summary)
        print(f'{tf}: BACKTEST_TRADES={len(trades):,} STRATEGIES={summary.strategy_id.nunique() if not summary.empty else 0} -> {trades_path.resolve()}')
        print(summary.to_string(index=False))
    if all_summaries:
        total=pd.concat(all_summaries, ignore_index=True)
        total.to_parquet(args.output_dir/'XAUUSD_backtest_summary_all.parquet', index=False)

if __name__=='__main__':
    main()
