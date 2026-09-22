import pandas as pd
from trading_system.strategy_v33.smc_rules import _m5_mss_after_sweep, _time_in_killzone


def _frame(rows):
    return pd.DataFrame(rows)


def test_killzone_uses_skopye_local_time():
    assert _time_in_killzone(pd.Timestamp("2026-06-15 07:30:00+00:00")) is True
    assert _time_in_killzone(pd.Timestamp("2026-06-15 12:30:00+00:00")) is True


def test_m5_mss_requires_break_of_causally_confirmed_post_sweep_swing():
    rows=[]
    for i in range(10):
        rows.append({"timestamp":f"2026-01-01T10:{i:02d}:00Z","open":100+i*0.2,"high":101+i*0.2,"low":99+i*0.2,"close":100+i*0.2})
    x=_frame(rows)
    # synthetic pivot becomes available later and is then broken
    piv_h=[(pd.Timestamp("2026-01-01T10:08:00Z"),pd.Timestamp("2026-01-01T10:06:00Z"),101.3)]
    piv_l=[]
    # overwrite bars after sweep to create a clear close above pivot
    x.loc[8,"open"]=101.4; x.loc[8,"high"]=101.6; x.loc[8,"low"]=101.0; x.loc[8,"close"]=101.2
    x.loc[9,"open"]=101.8; x.loc[9,"high"]=102.8; x.loc[9,"low"]=101.7; x.loc[9,"close"]=102.4
    j,p=_m5_mss_after_sweep(x,5,"bullish",(piv_h,piv_l),max_bars=4)
    assert j == 9
    assert p[2] == 101.3
