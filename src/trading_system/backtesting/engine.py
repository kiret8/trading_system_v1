from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo

from trading_system.fundamental.replay import high_impact_exit_cutoffs, prepare_news_events

SameBarPolicy = Literal['stop_first', 'target_first', 'ambiguous']


@dataclass(frozen=True)
class BacktestConfig:
    point: float = 0.01
    slippage_points_per_side: float = 0.0
    same_bar_policy: SameBarPolicy = 'stop_first'
    max_bars: int | None = None
    news_events: pd.DataFrame | None = None
    news_bars: pd.DataFrame | None = None
    rollover_start_minute_sk: int = 22 * 60 + 45
    rollover_restore_minute_sk: int = 15


class _MinMaxTree:
    def __init__(self, lows: np.ndarray, highs: np.ndarray):
        n = len(lows)
        self.n = n
        size = 1
        while size < n:
            size <<= 1
        self.size = size
        self.min_low = np.full(2 * size, np.inf, dtype=float)
        self.max_high = np.full(2 * size, -np.inf, dtype=float)
        self.min_low[size:size+n] = lows
        self.max_high[size:size+n] = highs
        for i in range(size - 1, 0, -1):
            self.min_low[i] = min(self.min_low[i*2], self.min_low[i*2+1])
            self.max_high[i] = max(self.max_high[i*2], self.max_high[i*2+1])

    def first_below(self, ql: int, threshold: float) -> int | None:
        return self._first(1, 0, self.size - 1, ql, self.n - 1, threshold, below=True)

    def first_above(self, ql: int, threshold: float) -> int | None:
        return self._first(1, 0, self.size - 1, ql, self.n - 1, threshold, below=False)

    def _first(self, node: int, lo: int, hi: int, ql: int, qr: int, threshold: float, *, below: bool) -> int | None:
        if hi < ql or lo > qr or lo >= self.n:
            return None
        extreme = self.min_low[node] if below else self.max_high[node]
        if below and extreme > threshold:
            return None
        if not below and extreme < threshold:
            return None
        if lo == hi:
            return lo if lo < self.n else None
        mid = (lo + hi) // 2
        left = self._first(node*2, lo, mid, ql, qr, threshold, below=below)
        if left is not None:
            return left
        return self._first(node*2+1, mid+1, hi, ql, qr, threshold, below=below)


def _prepare_bars(bars: pd.DataFrame) -> pd.DataFrame:
    x = bars.copy()
    x['timestamp'] = pd.to_datetime(x['timestamp'], utc=True, errors='raise')
    return x.sort_values('timestamp').drop_duplicates('timestamp', keep='last').reset_index(drop=True)


def _prepare_plans(plans: pd.DataFrame) -> pd.DataFrame:
    x = plans.copy()
    x['event_timestamp'] = pd.to_datetime(x['event_timestamp'], utc=True, errors='raise')
    return x.sort_values('event_timestamp').reset_index(drop=True)


def backtest_trade_plans(bars: pd.DataFrame, plans: pd.DataFrame, config: BacktestConfig | None = None) -> pd.DataFrame:
    cfg = config or BacktestConfig()
    if cfg.point <= 0:
        raise ValueError('point must be positive')
    if cfg.slippage_points_per_side < 0:
        raise ValueError('slippage_points_per_side must be non-negative')
    if cfg.same_bar_policy not in {'stop_first', 'target_first', 'ambiguous'}:
        raise ValueError('invalid same_bar_policy')
    if bars.empty or plans.empty:
        return pd.DataFrame()

    b = _prepare_bars(bars)
    p = _prepare_plans(plans)
    highs = pd.to_numeric(b['high'], errors='coerce').to_numpy(float)
    lows = pd.to_numeric(b['low'], errors='coerce').to_numpy(float)
    closes = pd.to_numeric(b['close'], errors='coerce').to_numpy(float)
    spreads = pd.to_numeric(b.get('spread', pd.Series(0.0, index=b.index)), errors='coerce').fillna(0.0).to_numpy(float)
    ts = pd.DatetimeIndex(b['timestamp'])
    rows: list[dict] = []
    news_events = prepare_news_events(cfg.news_events)
    news_cutoffs = high_impact_exit_cutoffs(news_events, pre_exit_minutes=3)
    nb = _prepare_bars(cfg.news_bars) if cfg.news_bars is not None and not cfg.news_bars.empty else pd.DataFrame()
    nb_ts = pd.DatetimeIndex(nb['timestamp']) if not nb.empty else pd.DatetimeIndex([])
    nb_open = pd.to_numeric(nb['open'], errors='coerce').to_numpy(float) if not nb.empty else np.array([], dtype=float)
    skopje = ZoneInfo("Europe/Skopje")

    for r in p.itertuples(index=False):
        event_ts = pd.Timestamp(r.event_timestamp)
        idx = int(ts.searchsorted(event_ts, side='right')) - 1
        future_start = idx + 1
        if idx < 0 or future_start >= len(b):
            rows.append(_timeout_row(r, np.nan, np.nan, 'NO_FUTURE_DATA'))
            continue
        future_end = len(b) - 1 if cfg.max_bars is None else min(len(b) - 1, future_start + cfg.max_bars - 1)
        trade_news_cutoffs = [(cutoff, reason) for cutoff, reason in news_cutoffs if cutoff > event_ts]

        entry = float(r.entry_price)
        stop = float(r.stop_price)
        direction = str(r.direction)
        risk_dist = abs(entry - stop)
        if risk_dist <= 0:
            rows.append(_timeout_row(r, entry, stop, 'INVALID_STOP_DISTANCE'))
            continue

        targets = []
        for i in (1, 2, 3):
            price = getattr(r, f'target{i}_price', None) if hasattr(r, f'target{i}_price') else None
            frac = getattr(r, f'target{i}_fraction', None) if hasattr(r, f'target{i}_fraction') else None
            tr = getattr(r, f'target{i}_r', None) if hasattr(r, f'target{i}_r') else None
            if price is not None and not pd.isna(price) and frac is not None and float(frac) > 0:
                targets.append((i, float(price), float(frac), None if tr is None or pd.isna(tr) else float(tr)))
        # Fallback to legacy single-target plans.
        if not targets:
            target = float(r.target_price)
            targets = [(1, target, 1.0, float(r.target_r))]

        remaining = 1.0
        realized_r = 0.0
        tp_hits = {1: False, 2: False, 3: False}
        stop_moved_to_be = False
        current_stop = stop
        last_exit_idx = None
        resolution = 'end_of_data'
        result = 'TIMEOUT'
        exit_price_value = np.nan
        exit_timestamp_value = pd.NaT
        exit_spread_value = np.nan
        original_stop = stop
        stop_removed_for_rollover = False

        def stop_hit(high, low, level):
            return low <= level if direction == 'long' else high >= level

        def target_hit(high, low, level):
            return high >= level if direction == 'long' else low <= level

        def target_priority(hit_targets):
            return sorted(hit_targets, key=lambda x: x[0])

        for bi in range(future_start, future_end + 1):
            bar_ts = pd.Timestamp(ts[bi])
            local = bar_ts.tz_convert(skopje)
            local_minute = local.hour * 60 + local.minute

            # An already-open trade survives the daily rollover, but its SL is
            # removed from 22:45 until 00:15 Skopje time, then restored.
            rollover_removed = (
                local_minute >= cfg.rollover_start_minute_sk
                or local_minute < cfg.rollover_restore_minute_sk
            )
            if rollover_removed:
                current_stop = None
                stop_removed_for_rollover = True
            elif stop_removed_for_rollover:
                current_stop = entry if stop_moved_to_be else original_stop
                stop_removed_for_rollover = False

            # Scheduled high-impact news forces a close at T-3. Breaking
            # high-impact news is closed at publication because no earlier
            # timestamp is causally knowable.
            forced = None
            forced_cutoff_ts = None
            forced_precision_idx = None
            for cutoff_ts, reason in trade_news_cutoffs:
                cutoff_ts = pd.Timestamp(cutoff_ts)
                if cutoff_ts <= bar_ts:
                    forced = reason
                    forced_cutoff_ts = cutoff_ts
                    break
                next_bar_ts = pd.Timestamp(ts[bi + 1]) if bi + 1 < len(ts) else pd.NaT
                if pd.notna(next_bar_ts) and cutoff_ts < next_bar_ts:
                    forced = reason
                    forced_cutoff_ts = cutoff_ts
                    break
            if forced is not None:
                # A cutoff can occur inside an M5 candle. Using that candle's
                # close would leak post-cutoff information. Prefer an M1 (or
                # finer) precision bar and use the bar OPEN at/before cutoff.
                if forced_cutoff_ts is not None and not nb.empty:
                    pi = int(nb_ts.searchsorted(forced_cutoff_ts, side='right')) - 1
                    if 0 <= pi < len(nb):
                        forced_precision_idx = pi
                        exit_price_value = float(nb_open[pi])
                        exit_timestamp_value = nb.iloc[pi]["timestamp"]
                        if "spread" in nb.columns:
                            exit_spread_value = float(pd.to_numeric(nb.iloc[pi]["spread"], errors="coerce"))

                if not np.isfinite(exit_price_value):
                    # Fallback without precision data: execute at the next
                    # available M5 bar OPEN after the cutoff, never the
                    # containing bar CLOSE.
                    next_idx = bi + 1 if bi + 1 < len(b) else bi
                    exit_price_value = float(b.iloc[next_idx]["open"])
                    exit_timestamp_value = b.iloc[next_idx]["timestamp"]
                    exit_spread_value = float(spreads[next_idx])
                exit_price = exit_price_value
                realized_r += remaining * (
                    (exit_price - entry) / risk_dist
                    if direction == 'long'
                    else (entry - exit_price) / risk_dist
                )
                remaining = 0.0
                result = 'WIN' if realized_r > 0 else 'LOSS' if realized_r < 0 else 'TIMEOUT'
                resolution = forced
                # Keep last_exit_idx in M5 space for holding-period accounting;
                # precision-bar timestamp/cost are tracked separately.
                last_exit_idx = bi
                break

            high = float(highs[bi]); low = float(lows[bi])
            stop_hit_now = False if current_stop is None else stop_hit(high, low, current_stop)
            hit_targets = [t for t in targets if not tp_hits[t[0]] and target_hit(high, low, t[1])]

            if stop_hit_now and hit_targets:
                if cfg.same_bar_policy == 'ambiguous':
                    resolution = 'same_bar_both'; result = 'AMBIGUOUS'; last_exit_idx = bi; break
                if cfg.same_bar_policy == 'stop_first':
                    # Stop liquidates the remaining position before target assumptions.
                    realized_r += remaining * ((-1.0) if current_stop != entry or not stop_moved_to_be else 0.0)
                    remaining = 0.0
                    result = 'LOSS' if realized_r < 0 else 'WIN'
                    resolution = 'stop'; exit_price_value = float(current_stop); exit_timestamp_value = b.iloc[bi]['timestamp']; exit_spread_value = float(spreads[bi]); last_exit_idx = bi; break
                # target_first: continue processing targets before checking the stop.

            for target_idx, price, frac, tr in target_priority(hit_targets):
                if remaining <= 0:
                    break
                close_frac = min(float(frac), remaining)
                rr = tr if tr is not None else ((price-entry)/risk_dist if direction == 'long' else (entry-price)/risk_dist)
                realized_r += close_frac * rr
                remaining -= close_frac
                tp_hits[target_idx] = True
                last_exit_idx = bi
                exit_price_value = float(price)
                exit_timestamp_value = b.iloc[bi]["timestamp"]
                exit_spread_value = float(spreads[bi])
                if target_idx == 1 and remaining > 0:
                    current_stop = entry
                    stop_moved_to_be = True

            if remaining <= 1e-12:
                result = 'WIN'; resolution = 'targets'; break

            # Under target-first, if the stop was also touched and TP1 moved the stop
            # to BE, the remaining position is exposed to that new stop only from the
            # next bar; same-bar sequencing stays deterministic.
            if stop_hit_now and (not hit_targets or cfg.same_bar_policy == 'target_first'):
                if not (cfg.same_bar_policy == 'target_first' and stop_moved_to_be and any(t[0] == 1 for t in hit_targets)):
                    stop_r = -1.0 if not stop_moved_to_be else 0.0
                    realized_r += remaining * stop_r
                    remaining = 0.0
                    result = 'LOSS' if realized_r < 0 else 'WIN'
                    resolution = 'stop'; exit_price_value = float(current_stop); exit_timestamp_value = b.iloc[bi]['timestamp']; exit_spread_value = float(spreads[bi]); last_exit_idx = bi; break

        if result == 'TIMEOUT' and remaining > 0:
            last_idx = future_end
            mark_r = _mark_to_market_r(direction, entry, closes[last_idx], risk_dist)
            realized_r += remaining * mark_r
            last_exit_idx = last_idx
            exit_price_value = float(closes[last_idx])
            exit_timestamp_value = b.iloc[last_idx]["timestamp"]
            exit_spread_value = float(spreads[last_idx])
            resolution = 'end_of_data'
            result = 'WIN' if realized_r > 0 else 'LOSS' if realized_r < 0 else 'TIMEOUT'

        if result == 'AMBIGUOUS':
            cost_r = np.nan
            raw_r = np.nan
        else:
            exit_idx = future_end if last_exit_idx is None else last_exit_idx
            exit_spread = float(exit_spread_value) if np.isfinite(exit_spread_value) else float(spreads[exit_idx])
            cost_r = _round_trip_cost_r(float(spreads[idx]), exit_spread, cfg.point, cfg.slippage_points_per_side, risk_dist)
            raw_r = float(realized_r)

        exit_idx = future_end if last_exit_idx is None else last_exit_idx
        row = {**_base_row(r), 'result': result,
               'exit_timestamp': exit_timestamp_value if pd.notna(exit_timestamp_value) else b.iloc[exit_idx]['timestamp'],
               'exit_price': float(exit_price_value) if np.isfinite(exit_price_value) else np.nan,
               'raw_r': raw_r, 'cost_r': cost_r, 'net_r': raw_r - cost_r if np.isfinite(raw_r) and np.isfinite(cost_r) else raw_r,
               'bars_held': int(exit_idx - idx), 'resolution': resolution,
               'tp1_hit': bool(tp_hits[1]), 'tp2_hit': bool(tp_hits[2]), 'tp3_hit': bool(tp_hits[3]),
               'stop_moved_to_be': bool(stop_moved_to_be)}
        rows.append(row)

    return pd.DataFrame(rows)

def _base_row(r) -> dict:
    return {k: getattr(r, k) for k in ['trade_event_id','setup_instance_id','strategy_id','direction','timeframe','event_timestamp','entry_price','stop_price','target_price','target_r','risk_fraction'] if hasattr(r, k)}


def _timeout_row(r, entry: float, stop: float, reason: str) -> dict:
    return {**_base_row(r), 'result': reason, 'exit_timestamp': pd.NaT, 'exit_price': np.nan, 'raw_r': np.nan, 'cost_r': np.nan, 'net_r': np.nan, 'bars_held': 0, 'resolution': reason}


def _mark_to_market_r(direction: str, entry: float, exit_price: float, risk_dist: float) -> float:
    return ((exit_price - entry) if direction == 'long' else (entry - exit_price)) / risk_dist


def _round_trip_cost_r(entry_spread_points: float, exit_spread_points: float, point: float, slippage_points_per_side: float, risk_dist: float) -> float:
    if risk_dist <= 0:
        return np.nan
    price_cost = ((entry_spread_points + exit_spread_points) * 0.5 * point) + (2.0 * slippage_points_per_side * point)
    return float(price_cost / risk_dist)


def summarize_backtest(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    rows = []
    group_cols = ['strategy_id', 'timeframe']
    for (strategy_id, timeframe), g in trades.groupby(group_cols, dropna=False):
        net = pd.to_numeric(g['net_r'], errors='coerce')
        valid = net.dropna()
        wins = int((valid > 0).sum())
        losses = int((valid < 0).sum())
        gross_profit = float(valid[valid > 0].sum())
        gross_loss = float(-valid[valid < 0].sum())
        equity = valid.cumsum()
        drawdown = equity - equity.cummax()
        rows.append({
            'strategy_id': strategy_id,
            'timeframe': timeframe,
            'trades': int(len(g)),
            'resolved_trades': int(len(valid)),
            'wins': wins,
            'losses': losses,
            'ambiguous': int((g['result'] == 'AMBIGUOUS').sum()),
            'timeouts': int((g['result'] == 'TIMEOUT').sum()),
            'win_rate': float(wins / len(valid)) if len(valid) else np.nan,
            'avg_net_r': float(valid.mean()) if len(valid) else np.nan,
            'expectancy_r': float(valid.mean()) if len(valid) else np.nan,
            'profit_factor': float(gross_profit / gross_loss) if gross_loss > 0 else np.inf,
            'total_net_r': float(valid.sum()) if len(valid) else np.nan,
            'max_drawdown_r': float(drawdown.min()) if len(valid) else np.nan,
            'avg_win_r': float(valid[valid > 0].mean()) if wins else np.nan,
            'avg_loss_r': float(valid[valid < 0].mean()) if losses else np.nan,
        })
    return pd.DataFrame(rows).sort_values(['timeframe','strategy_id']).reset_index(drop=True)
