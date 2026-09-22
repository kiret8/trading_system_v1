
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from .zone_retest_fast import annotate_zone_retests_fast

TFS = ('M15','M5')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input-dir', type=Path, default=Path('data/processed'))
    p.add_argument('--output-dir', type=Path, default=Path('data/processed/zone_retests'))
    p.add_argument('--max-retests', type=int, default=8)
    a=p.parse_args(); a.output_dir.mkdir(parents=True, exist_ok=True)
    for tf in TFS:
        bars_p=a.input_dir/f'XAUUSD_{tf}.parquet'
        zones_p=a.input_dir/'supply_demand'/f'XAUUSD_{tf}_supply_demand.parquet'
        if not bars_p.exists() or not zones_p.exists():
            print(f'{tf}: SKIP (missing bars or zones)'); continue
        out=annotate_zone_retests_fast(pd.read_parquet(bars_p), pd.read_parquet(zones_p), a.max_retests)
        dest=a.output_dir/f'XAUUSD_{tf}_retest.parquet'; out.to_parquet(dest,index=False)
        print(f'{tf}: ZONE_RETEST_ROWS={len(out):,} -> {dest.resolve()}')

if __name__=='__main__': main()
