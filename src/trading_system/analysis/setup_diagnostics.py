
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

TFS=('M15','M5')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input-dir',type=Path,default=Path('data/processed'))
    a=p.parse_args()
    for tf in TFS:
        path=a.input_dir/'setup'/f'XAUUSD_{tf}_setup.parquet'
        if not path.exists(): print(f'{tf}: missing {path}'); continue
        x=pd.read_parquet(path)
        print(f'--- {tf} ---')
        print('rows:',len(x))
        print('qualification:', x.get('setup_qualification', pd.Series(dtype=object)).value_counts().to_dict())
        print('score quantiles:')
        if 'setup_score' in x.columns: print(x['setup_score'].quantile([0,.25,.5,.75,.9,.95,.99,1]).to_string())
        for c in ['continuation_long','continuation_short','reverse_long_candidate','reverse_short_candidate','setup_location_confirmed','setup_trigger_confirmed','setup_has_divergence','setup_blocked']:
            if c in x.columns: print(f'{c}: {int(x[c].fillna(False).astype(bool).sum())}')
        if 'setup_block_reason' in x.columns:
            print('block_reasons:', x.loc[x['setup_block_reason'].astype(str).ne(''),'setup_block_reason'].value_counts().head(10).to_dict())

if __name__=='__main__': main()
