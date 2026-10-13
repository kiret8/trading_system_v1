"""D1-filtered H4 breakout trend-following strategy with causal macro context (XAUUSD).

This module owns its M1 execution loop, balance-based risk sizing and trailing-stop
management. It uses the existing commission/spread model and the existing fundamental
snapshot/score pipeline. Fundamentals are logged as soft context, never used to veto
a technical signal. Entry locks and portfolio limits can be disabled for experiments.

Timestamp convention (verified against the M1 aggregation of the project data):
every D1/H4/M1 ``timestamp`` is the bar OPEN time. A bar is complete and
usable only from ``close_time = min(open + period, next_open)``.

Execution is an M1 approximation, not a tick-by-tick simulation.
"""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo

from trading_system.analysis.confluence_score import _family_fundamental
from trading_system.backtesting.portfolio import (
    PortfolioBacktestConfig,
    _commission,
    _commission_rate_for_timestamp,
)
from trading_system.fundamental.replay import (
    directional_alignment,
    prepare_daily_context,
    prepare_news_events,
    setup_reading_allowed,
    snapshot_at,
)

STRATEGY_NAME = "TrendFollowingBreakoutStrategy"
VARIANT_TRAILING_ONLY = "trailing_stop_only"
VARIANT_OPPOSITE_D1 = "exit_on_opposite_d1_regime"

_FAR_FUTURE = pd.Timestamp("2100-01-01T00:00:00Z")


@dataclass(frozen=True)
class TrendFollowingBreakoutConfig:
    initial_capital: float = 10_000.0
    risk_fraction: float = 0.01
    # Set to None to disable the corresponding portfolio-level limit.
    max_total_open_risk: float | None = 0.04
    max_open_positions: int | None = 1
    entry_locks_enabled: bool = True
    point: float = 0.01
    contract_size: float = 100.0
    volume_step: float = 0.01
    volume_min: float = 0.01
    atr_period: int = 20
    breakout_lookback: int = 20
    ema_period: int = 200
    ema_slope_lookback: int = 20
    initial_stop_atr: float = 2.0
    trail_atr: float = 3.0
    entry_slippage_price: float = 0.02
    commission_rate_override: float | None = None
    pre_news_minutes: int = 15
    post_news_minutes: int = 15
    rollover_start_minute_sk: int = 22 * 60 + 45
    rollover_restore_minute_sk: int = 15
    session_end_minute_sk: int = 22 * 60 + 45
    timezone: str = "Europe/Skopje"
    exit_on_opposite_d1_regime: bool = False

    def __post_init__(self) -> None:
        if not 0 < self.risk_fraction <= 0.01:
            raise ValueError("risk_fraction must be > 0 and <= 1%; no fallback risk is allowed")
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if self.max_open_positions is not None and self.max_open_positions < 1:
            raise ValueError("max_open_positions must be None or at least 1")
        if self.max_total_open_risk is not None and self.max_total_open_risk < self.risk_fraction:
            raise ValueError("max_total_open_risk must be None or >= risk_fraction")
        if self.entry_slippage_price < 0:
            raise ValueError("entry_slippage_price must be non-negative")

    def engine_config(self) -> PortfolioBacktestConfig:
        """Existing-engine config object used only for the commission schedule."""
        return PortfolioBacktestConfig(
            initial_capital=self.initial_capital,
            risk_fraction=self.risk_fraction,
            # This engine config is used only for commission schedules in this strategy.
            max_total_open_risk=(self.max_total_open_risk if self.max_total_open_risk is not None else 1.0),
            point=self.point,
            contract_size=self.contract_size,
            volume_step=self.volume_step,
            volume_min=self.volume_min,
            commission_rate_override=self.commission_rate_override,
            entry_slippage_price=self.entry_slippage_price,
        )

    def variant(self, name: str) -> "TrendFollowingBreakoutConfig":
        if name == VARIANT_TRAILING_ONLY:
            return replace(self, exit_on_opposite_d1_regime=False)
        if name == VARIANT_OPPOSITE_D1:
            return replace(self, exit_on_opposite_d1_regime=True)
        raise ValueError(f"unknown variant: {name}")


# ---------------------------------------------------------------- indicators

def _ns(values: Any) -> np.ndarray:
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ns").asi8


def _utc(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def bar_close_times(timestamps: pd.Series, period: pd.Timedelta) -> pd.Series:
    """Close time of bars stamped with their open time: ``min(open + period, next_open)``."""
    ts = pd.Series(pd.to_datetime(timestamps, utc=True)).reset_index(drop=True).dt.as_unit("ns")
    nominal = ts + period
    nxt = ts.shift(-1)
    return nominal.where(nxt.isna() | (nominal <= nxt), nxt)


def wilder_atr(high: Any, low: Any, close: Any, period: int = 20) -> np.ndarray:
    """Wilder ATR seeded with the simple mean of the first ``period`` true ranges.

    The first bar has no previous close, so its true range is skipped: the seed
    is the mean of TR[1..period] and the first ATR value sits at index ``period``.
    """
    h = np.asarray(high, dtype=float)
    lo = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(h)
    out = np.full(n, np.nan)
    if n <= period:
        return out
    prev = c[:-1]
    tr = np.full(n, np.nan)
    tr[1:] = np.maximum.reduce([h[1:] - lo[1:], np.abs(h[1:] - prev), np.abs(lo[1:] - prev)])
    out[period] = tr[1 : period + 1].mean()
    for i in range(period + 1, n):
        out[i] = (out[i - 1] * (period - 1) + tr[i]) / period
    return out


def seeded_ema(values: Any, period: int) -> np.ndarray:
    """EMA seeded with the SMA of the first ``period`` values (NaN before that)."""
    v = np.asarray(values, dtype=float)
    out = np.full(len(v), np.nan)
    if len(v) < period:
        return out
    out[period - 1] = v[:period].mean()
    alpha = 2.0 / (period + 1)
    for i in range(period, len(v)):
        out[i] = alpha * v[i] + (1.0 - alpha) * out[i - 1]
    return out


def d1_regime_table(d1: pd.DataFrame, cfg: TrendFollowingBreakoutConfig | None = None) -> pd.DataFrame:
    """Regime of every D1 bar, usable from that bar's ``close_time``.

    bullish: close > EMA and EMA > EMA ``slope_lookback`` bars earlier;
    bearish: mirrored; everything else (including warm-up) is neutral.
    """
    cfg = cfg or TrendFollowingBreakoutConfig()
    x = d1.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True)
    x = x.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    ema = seeded_ema(x["close"].to_numpy(float), cfg.ema_period)
    ema_prev = np.full(len(x), np.nan)
    k = cfg.ema_slope_lookback
    if len(x) > k:
        ema_prev[k:] = ema[:-k]
    close = x["close"].to_numpy(float)
    bull = (close > ema) & (ema > ema_prev)
    bear = (close < ema) & (ema < ema_prev)
    regime = np.where(bull, "bullish", np.where(bear, "bearish", "neutral"))
    return pd.DataFrame(
        {
            "timestamp": x["timestamp"],
            "close_time": bar_close_times(x["timestamp"], pd.Timedelta(days=1)),
            "close": close,
            "ema": ema,
            "ema_prev": ema_prev,
            "regime": regime,
        }
    )


def h4_breakout_table(h4: pd.DataFrame, cfg: TrendFollowingBreakoutConfig | None = None) -> pd.DataFrame:
    """H4 ATR and 20-bar breakout levels; the signal bar is excluded from its own window."""
    cfg = cfg or TrendFollowingBreakoutConfig()
    x = h4.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True)
    x = x.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    n = cfg.breakout_lookback
    window_high = x["high"].rolling(n).max().shift(1)
    window_low = x["low"].rolling(n).min().shift(1)
    close = x["close"]
    breakout = np.where(close > window_high, "long", np.where(close < window_low, "short", ""))
    return pd.DataFrame(
        {
            "timestamp": x["timestamp"],
            "close_time": bar_close_times(x["timestamp"], pd.Timedelta(hours=4)),
            "high": x["high"],
            "low": x["low"],
            "close": close,
            "atr": wilder_atr(x["high"], x["low"], close, cfg.atr_period),
            "window_high": window_high,
            "window_low": window_low,
            "breakout": breakout,
        }
    )


def regime_at(d1_table: pd.DataFrame, when: Any) -> str:
    """Regime of the last D1 bar completed at or before ``when``."""
    idx = int(np.searchsorted(_ns(d1_table["close_time"]), _ns([when])[0], side="right")) - 1
    return "neutral" if idx < 0 else str(d1_table["regime"].iloc[idx])


def generate_signals(
    d1_table: pd.DataFrame,
    h4_table: pd.DataFrame,
    *,
    start: Any,
    end: Any,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Regime-aligned breakout signals whose H4 close lies in ``[start, end)``."""
    t = h4_table[h4_table["breakout"].ne("") & h4_table["atr"].notna()]
    t = t[(t["close_time"] >= _utc(start)) & (t["close_time"] < _utc(end))]
    idx = np.searchsorted(_ns(d1_table["close_time"]), _ns(t["close_time"]), side="right") - 1
    d1_reg = d1_table["regime"].tolist()
    d1_stamp = d1_table["timestamp"].tolist()
    regimes = np.array([d1_reg[j] if j >= 0 else "neutral" for j in idx], dtype=object)
    d1_open = [d1_stamp[j] if j >= 0 else pd.NaT for j in idx]
    expected = np.where(t["breakout"].to_numpy() == "long", "bullish", "bearish")
    aligned = regimes == expected
    out = pd.DataFrame(
        {
            "signal_id": [
                f"TFB_{d}_{pd.Timestamp(c).strftime('%Y%m%dT%H%M%SZ')}"
                for d, c in zip(t["breakout"], t["close_time"])
            ],
            "direction": t["breakout"].to_numpy(),
            "h4_open_time": t["timestamp"].tolist(),
            "signal_time": t["close_time"].tolist(),
            "signal_close": t["close"].to_numpy(),
            "window_high": t["window_high"].to_numpy(),
            "window_low": t["window_low"].to_numpy(),
            "atr": t["atr"].to_numpy(),
            "d1_regime": regimes,
            "d1_regime_bar_open": d1_open,
            "regime_aligned": aligned,
        }
    )
    stats = {
        "raw_breakouts": int(len(out)),
        "blocked_by_d1_regime": int((~aligned).sum()),
        "long_signals": int((aligned & (out["direction"] == "long")).to_numpy().sum()),
        "short_signals": int((aligned & (out["direction"] == "short")).to_numpy().sum()),
    }
    signals = out[aligned].drop(columns="regime_aligned").reset_index(drop=True)
    for col in ("h4_open_time", "signal_time", "d1_regime_bar_open"):
        signals[col] = pd.to_datetime(signals[col], utc=True)
    return signals, stats


def map_signal_to_m1(m1_timestamps: Any, signal_time: Any) -> int | None:
    """Index of the first M1 bar opening at or after ``signal_time`` (None if absent)."""
    ts = _ns(m1_timestamps)
    i = int(np.searchsorted(ts, _ns([signal_time])[0], side="left"))
    return None if i >= len(ts) else i


# ------------------------------------------------------------------- sizing

def trail_stop(direction: str, previous_sl: float, extreme: float, atr: float, multiple: float) -> float:
    """Ratcheting trailing stop: it only ever moves in the profitable direction."""
    if not math.isfinite(atr):
        return previous_sl
    if direction == "long":
        return max(previous_sl, extreme - multiple * atr)
    return min(previous_sl, extreme + multiple * atr)


def _sizing_commission_rate(now: pd.Timestamp, cfg: TrendFollowingBreakoutConfig) -> float:
    """Highest schedule rate that can apply, so the 1% cap cannot be exceeded by a rate step."""
    engine = cfg.engine_config()
    return max(
        _commission_rate_for_timestamp(now, engine),
        _commission_rate_for_timestamp(_FAR_FUTURE, engine),
    )


def size_position(
    *,
    equity: float,
    entry: float,
    stop: float,
    commission_rate: float,
    cfg: TrendFollowingBreakoutConfig,
) -> dict[str, Any]:
    """Volume so that stop loss + entry/stop commissions never exceed ``risk_fraction`` of equity.

    Spread and slippage are already inside ``entry`` (ask / slipped bid), so the
    distance to ``stop`` is the all-in price risk. No larger-risk fallback exists.
    """
    budget = float(equity) * cfg.risk_fraction
    distance = abs(entry - stop)
    per_lot = (
        distance * cfg.contract_size
        + _commission(entry * cfg.contract_size, commission_rate)
        + _commission(stop * cfg.contract_size, commission_rate)
    )
    min_lot_risk = cfg.volume_min * per_lot
    result = {
        "risk_budget": budget,
        "risk_per_lot": per_lot,
        "min_lot_risk": min_lot_risk,
        "volume": 0.0,
        "risk_with_costs": 0.0,
    }
    if distance <= 0 or per_lot <= 0 or budget <= 0:
        return result
    lots = math.floor(budget / per_lot / cfg.volume_step + 1e-9) * cfg.volume_step
    while lots >= cfg.volume_min - 1e-12 and lots * per_lot > budget + 1e-9:
        lots -= cfg.volume_step
    lots = round(lots, 8)
    if lots >= cfg.volume_min - 1e-12:
        result["volume"] = lots
        result["risk_with_costs"] = lots * per_lot
    return result



# Fundamental context is descriptive only; it never removes or changes a technical signal.
FUNDAMENTAL_CONTEXT_COLUMNS = (
    "fundamental_timestamp",
    "fundamental_available",
    "fundamental_event_count_lookback",
    "fundamental_topics",
    "fundamental_recent_news",
    "fundamental_score",
    "fundamental_score_available",
    "fundamental_alignment",
    "fundamental_gold_bias",
    "fundamental_usd_bias",
    "fundamental_geopolitical_risk",
    "fundamental_inflation_pressure",
    "fundamental_monetary_policy_bias",
    "fundamental_energy_pressure",
    "fundamental_macro_confidence",
    "fundamental_macro_conflict",
    "fundamental_gold_score",
    "fundamental_active_high_impact_events",
    "fundamental_news_window_active",
    "fundamental_news_window_reason",
    "fundamental_lookback_hours",
)


def attach_fundamental_context(
    signals: pd.DataFrame,
    news_events: pd.DataFrame | None,
    *,
    daily_context: pd.DataFrame | None = None,
    lookback_hours: int = 72,
) -> pd.DataFrame:
    """Add causal fundamental snapshot, directional score and alignment to each signal.

    Snapshots are evaluated as of the completed H4 signal timestamp. Fundamental
    data is a soft confluence/context field only: this function never filters,
    delays or changes the technical signal.
    """
    out = signals.copy()
    if out.empty:
        for col in FUNDAMENTAL_CONTEXT_COLUMNS:
            if col not in out.columns:
                out[col] = pd.Series(index=out.index, dtype="object")
        return out

    news = prepare_news_events(news_events)
    daily = prepare_daily_context(daily_context)
    rows: list[dict[str, Any]] = []
    for row in out.to_dict("records"):
        signal_time = _utc(row["signal_time"])
        direction = str(row["direction"]).strip().lower()
        direction_bias = "bullish" if direction in {"long", "bullish"} else "bearish"
        # Enforce causal availability before snapshot_at, including its descriptive
        # scheduled-news-window field: a future calendar row cannot leak backwards.
        causal_news = news[news["published_at"] <= signal_time].copy() if not news.empty else news
        causal_daily = daily[daily["published_at"] <= signal_time].copy() if not daily.empty else daily
        # Failed/missing GDELT daily fetches may be retained as diagnostics by the
        # provider; they are not evidence and must not make this snapshot appear
        # available or leak their topics/headlines into the context window.
        if not causal_daily.empty and "availability_status" in causal_daily.columns:
            causal_daily = causal_daily[
                causal_daily["availability_status"].astype(str).str.strip().str.lower().eq("available")
            ].copy()
        snap = snapshot_at(
            causal_news,
            signal_time,
            lookback_hours=lookback_hours,
            daily_context=causal_daily,
        )
        context_frames: list[pd.DataFrame] = []
        lookback_start = signal_time - pd.Timedelta(hours=lookback_hours)
        if not causal_news.empty:
            context_frames.append(causal_news[causal_news["published_at"] >= lookback_start].copy())
        if not causal_daily.empty:
            context_frames.append(causal_daily[causal_daily["published_at"] >= lookback_start].copy())
        context_window = (
            pd.concat(context_frames, ignore_index=True, sort=False).sort_values("published_at", ascending=False)
            if context_frames and any(not frame.empty for frame in context_frames)
            else pd.DataFrame()
        )
        # The existing snapshot flag means any past event was known. For this run,
        # current fundamental evidence must also exist inside the lookback.
        context_is_available = bool(snap.available and not context_window.empty)
        if context_is_available:
            score_frame = pd.DataFrame([{
                "timestamp": signal_time,
                "direction_bias": direction_bias,
                "macro_confidence": snap.macro_confidence,
                "gold_bias": snap.gold_bias,
                "macro_conflict": snap.macro_conflict,
            }])
            score, score_available = _family_fundamental(score_frame)
            fundamental_score = float(score.iloc[0])
            score_is_available = bool(score_available.iloc[0]) if hasattr(score_available, "iloc") else bool(score_available)
        else:
            # Neutral prior, explicitly marked unavailable rather than treated as evidence.
            fundamental_score = 50.0
            score_is_available = False

        topic_set: set[str] = set()
        topic_values = context_window["topics"] if not context_window.empty and "topics" in context_window.columns else []
        for value in topic_values:
            if isinstance(value, (list, tuple, set)):
                topic_set.update(
                    str(item).strip() for item in value
                    if str(item).strip() and str(item).strip().lower() not in {"none", "nan", "<na>"}
                )
                continue
            raw = str(value).strip()
            parsed: Any = raw
            if raw.startswith(("[", "(")):
                try:
                    parsed = ast.literal_eval(raw)
                except (ValueError, SyntaxError):
                    parsed = raw
            if isinstance(parsed, (list, tuple, set)):
                topic_set.update(
                    str(item).strip() for item in parsed
                    if str(item).strip() and str(item).strip().lower() not in {"none", "nan", "<na>"}
                )
            elif raw and raw.lower() not in {"none", "nan", "<na>"}:
                topic_set.update(part.strip() for part in raw.split(";") if part.strip())
        recent_news: list[str] = []
        if not context_window.empty:
            for event in context_window.head(5).itertuples(index=False):
                published = getattr(event, "published_at", pd.NaT)
                title = getattr(event, "title", "")
                summary = getattr(event, "summary", "")
                source = getattr(event, "source", "")
                title_text = "" if pd.isna(title) else str(title).strip()
                summary_text = "" if pd.isna(summary) else str(summary).strip()
                source_text = "" if pd.isna(source) else str(source).strip()
                if not title_text and not summary_text:
                    continue
                stamp = pd.Timestamp(published).isoformat() if pd.notna(published) else ""
                detail = title_text
                if summary_text and summary_text != title_text:
                    detail = f"{detail} — {summary_text}" if detail else summary_text
                if source_text:
                    detail = f"[{source_text}] {detail}"
                recent_news.append(f"{stamp}: {detail}" if stamp else detail)

        rows.append({
            "fundamental_timestamp": snap.timestamp,
            "fundamental_available": context_is_available,
            "fundamental_event_count_lookback": int(len(context_window)),
            "fundamental_topics": ";".join(sorted(topic_set)),
            "fundamental_recent_news": " || ".join(recent_news),
            "fundamental_score": fundamental_score,
            "fundamental_score_available": score_is_available,
            "fundamental_alignment": directional_alignment(snap, direction) if context_is_available else "neutral",
            "fundamental_gold_bias": snap.gold_bias,
            "fundamental_usd_bias": snap.usd_bias,
            "fundamental_geopolitical_risk": snap.geopolitical_risk,
            "fundamental_inflation_pressure": snap.inflation_pressure,
            "fundamental_monetary_policy_bias": snap.monetary_policy_bias,
            "fundamental_energy_pressure": snap.energy_pressure,
            "fundamental_macro_confidence": float(snap.macro_confidence),
            "fundamental_macro_conflict": bool(snap.macro_conflict),
            "fundamental_gold_score": float(snap.gold_score),
            "fundamental_active_high_impact_events": int(snap.active_high_impact_events),
            # This is descriptive telemetry only; it does not block a signal.
            "fundamental_news_window_active": bool(snap.news_lock_active),
            "fundamental_news_window_reason": snap.news_lock_reason,
            "fundamental_lookback_hours": int(snap.lookback_hours),
        })
    context = pd.DataFrame(rows, index=out.index)
    for col in FUNDAMENTAL_CONTEXT_COLUMNS:
        out[col] = context[col]
    return out


# --------------------------------------------------------------- simulation

@dataclass
class _Pos:
    signal_id: str
    direction: str
    entry_idx: int
    entry_time: pd.Timestamp
    entry_price: float
    initial_sl: float
    sl: float
    extreme: float
    lots: float
    risk_budget: float
    risk_with_costs: float
    entry_spread_points: float
    signal_atr: float
    entry_commission: float
    fundamental_context: dict[str, Any]
    sl_updates: int = 0
    gross: float = 0.0
    costs: float = 0.0

    @property
    def price_risk(self) -> float:
        return abs(self.entry_price - self.initial_sl)


def simulate_trend_following(
    signals: pd.DataFrame,
    *,
    m1: pd.DataFrame,
    h4_atr: pd.DataFrame,
    d1_regimes: pd.DataFrame,
    news_events: pd.DataFrame | None = None,
    config: TrendFollowingBreakoutConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Replay ``signals`` on M1 bars. Returns (equity, trades, decisions, result).

    ``signals`` needs: signal_id, direction ('long'/'short'), signal_time (H4 close), atr.
    ``h4_atr`` needs: close_time, atr.  ``d1_regimes`` needs: close_time, regime.
    ``m1`` needs: timestamp, open, high, low, close, spread (points). Quotes are Bid;
    Ask = Bid + spread. Longs fill at Ask+slippage and exit at Bid; shorts fill at
    Bid-slippage and exit at Ask.
    """
    cfg = config or TrendFollowingBreakoutConfig()
    engine_cfg = cfg.engine_config()
    if m1 is None or m1.empty:
        raise ValueError("m1 history is required")

    bars = m1.copy()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
    bars = bars.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    n = len(bars)
    ts_index = pd.DatetimeIndex(bars["timestamp"])
    ts_ns = ts_index.as_unit("ns").asi8
    o = bars["open"].to_numpy(float)
    hi = bars["high"].to_numpy(float)
    lo = bars["low"].to_numpy(float)
    cl = bars["close"].to_numpy(float)
    sp = bars["spread"].to_numpy(float) * cfg.point

    local = ts_index.tz_convert(ZoneInfo(cfg.timezone))
    minute = np.asarray(local.hour * 60 + local.minute)
    rollover = (minute >= cfg.rollover_start_minute_sk) | (minute < cfg.rollover_restore_minute_sk)

    h4 = h4_atr.dropna(subset=["atr"]).sort_values("close_time")
    atr_idx = np.searchsorted(_ns(h4["close_time"]), ts_ns, side="right") - 1
    atr_values = h4["atr"].to_numpy(float)
    atr_arr = np.where(atr_idx >= 0, atr_values[np.maximum(atr_idx, 0)] if len(atr_values) else np.nan, np.nan)

    d1 = d1_regimes.sort_values("close_time")
    d1_ns = _ns(d1["close_time"])
    d1_regime = d1["regime"].to_numpy()

    # Keep the full event set available; setup_reading_allowed applies its own
    # narrow USD/high-impact test only when entry_locks_enabled is True.
    news = prepare_news_events(news_events)
    sig = signals.copy() if signals is not None else pd.DataFrame()
    decisions: list[dict[str, Any]] = []
    entries_at: dict[int, list[dict[str, Any]]] = {}
    if not sig.empty:
        sig["signal_time"] = pd.to_datetime(sig["signal_time"], utc=True)
        for row in sig.sort_values("signal_time").to_dict("records"):
            idx = map_signal_to_m1(ts_index, row["signal_time"])
            if idx is None:
                decisions.append(_decision(row, "skipped", "no_m1_available_after_signal"))
            else:
                entries_at.setdefault(idx, []).append(row)

    balance = float(cfg.initial_capital)
    positions: list[_Pos] = []
    trades: list[dict[str, Any]] = []
    balance_arr = np.empty(n)
    eq_adverse = np.empty(n)
    eq_close = np.empty(n)
    open_arr = np.zeros(n, dtype=np.int8)
    regime_ptr = 0
    latest_regime = "neutral"
    max_open_positions_observed = 0
    max_open_risk_amount_observed = 0.0
    max_open_risk_fraction_at_entry_check = 0.0
    portfolio_risk_cap_rejections = 0

    def close_pos(p: _Pos, i: int, price: float, reason: str) -> None:
        nonlocal balance
        sign = 1.0 if p.direction == "long" else -1.0
        gross = (price - p.entry_price) * sign * cfg.contract_size * p.lots
        commission = _commission(
            price * cfg.contract_size * p.lots, _commission_rate_for_timestamp(ts_index[i], engine_cfg)
        )
        balance += gross - commission
        p.gross += gross
        p.costs += commission
        trades.append(_trade_row(p, cfg, ts_index[i], price, reason, "closed", i))
        positions[:] = [active for active in positions if active is not p]

    def open_exit_price(p: _Pos, i: int) -> float:
        return o[i] if p.direction == "long" else o[i] + sp[i]

    def open_risk_amount() -> float:
        # Conservative reservation: count each trade's original stop risk even after trailing tightens.
        return float(sum(p.risk_with_costs for p in positions))

    def stop_hit(p: _Pos, i: int, entry_bar: bool) -> float | None:
        if p.direction == "long":
            hit = lo[i] <= p.sl and (not entry_bar or lo[i] < o[i] or p.entry_price <= p.sl)
            return min(o[i], p.sl) if hit else None
        ask_open, ask_high = o[i] + sp[i], hi[i] + sp[i]
        hit = ask_high >= p.sl and (not entry_bar or ask_high > ask_open or p.entry_price >= p.sl)
        return max(ask_open, p.sl) if hit else None

    def ratchet(p: _Pos, i: int) -> None:
        # Uses this bar's extreme, so the tighter stop first applies on bar i+1.
        p.extreme = max(p.extreme, hi[i]) if p.direction == "long" else min(p.extreme, lo[i])
        new_sl = trail_stop(p.direction, p.sl, p.extreme, atr_arr[i], cfg.trail_atr)
        if new_sl != p.sl:
            p.sl = new_sl
            p.sl_updates += 1

    for i in range(n):
        now = ts_ns[i]
        while regime_ptr < len(d1_ns) and d1_ns[regime_ptr] <= now:
            latest_regime = str(d1_regime[regime_ptr])
            regime_ptr += 1

        # Manage positions independently: the active stop remains live through news,
        # rollover and weekends; this strategy has no forced calendar-based exit.
        for p in list(positions):
            if p.entry_idx >= i:
                continue
            # No forced exits for news or weekends. Positions remain managed by
            # the active stop/trailing stop, and by the optional opposing-D1 rule.
            if cfg.exit_on_opposite_d1_regime and latest_regime == (
                "bearish" if p.direction == "long" else "bullish"
            ):
                close_pos(p, i, open_exit_price(p, i), "opposite_d1_regime")
            else:
                fill = stop_hit(p, i, entry_bar=False)
                if fill is not None:
                    close_pos(p, i, fill, "stop")
            if any(active is p for active in positions):
                ratchet(p, i)

        for row in entries_at.get(i, []):
            rec = _decision(row, "skipped", "", entry_idx=i, bar_time=ts_index[i])
            reason = None
            if cfg.max_open_positions is not None and len(positions) >= cfg.max_open_positions:
                reason = "position_already_open" if cfg.max_open_positions == 1 else "max_open_positions_reached"
            elif cfg.entry_locks_enabled and rollover[i]:
                reason = "rollover_lock"
            elif cfg.entry_locks_enabled:
                allowed, why = setup_reading_allowed(
                    ts_index[i], news, pre_news_minutes=cfg.pre_news_minutes,
                    post_news_minutes=cfg.post_news_minutes,
                )
                if not allowed:
                    reason = "high_impact_news_window" if why == "high_impact_news_window" else why

            atr = float(row["atr"])
            if reason is None and not (math.isfinite(atr) and atr > 0):
                reason = "invalid_atr"

            if reason is None:
                long = row["direction"] == "long"
                entry = o[i] + sp[i] + cfg.entry_slippage_price if long else o[i] - cfg.entry_slippage_price
                stop = entry - cfg.initial_stop_atr * atr if long else entry + cfg.initial_stop_atr * atr
                # Position risk is 1% of the realized balance at the moment of entry,
                # not a fixed lot and not floating-equity sizing.
                balance_before_entry = float(balance)
                rec.update(entry_price=entry, initial_sl=stop, equity_before=balance_before_entry,
                           balance_before_entry=balance_before_entry)

                if not math.isfinite(balance_before_entry) or balance_before_entry <= 0:
                    reason = "non_positive_balance"
                else:
                    sized = size_position(
                        equity=balance_before_entry, entry=entry, stop=stop,
                        commission_rate=_sizing_commission_rate(ts_index[i], cfg), cfg=cfg,
                    )
                    rec.update(
                        risk_budget=sized["risk_budget"], min_lot_risk=sized["min_lot_risk"],
                        volume=sized["volume"], risk_with_costs=sized["risk_with_costs"],
                    )
                    if sized["volume"] <= 0:
                        reason = "min_lot_exceeds_1pct_risk_budget"
                    elif cfg.max_total_open_risk is not None:
                        candidate_total_risk = open_risk_amount() + float(sized["risk_with_costs"])
                        risk_cap_amount = balance_before_entry * cfg.max_total_open_risk
                        if candidate_total_risk > risk_cap_amount + 1e-9:
                            reason = "max_total_open_risk"
                            portfolio_risk_cap_rejections += 1

            if reason is not None:
                rec["reason"] = reason
                decisions.append(rec)
                continue

            lots = rec["volume"]
            entry_commission = _commission(
                rec["entry_price"] * cfg.contract_size * lots,
                _commission_rate_for_timestamp(ts_index[i], engine_cfg),
            )
            balance -= entry_commission
            pos = _Pos(
                signal_id=str(row["signal_id"]), direction=str(row["direction"]), entry_idx=i,
                entry_time=ts_index[i], entry_price=rec["entry_price"], initial_sl=rec["initial_sl"],
                sl=rec["initial_sl"], extreme=hi[i] if row["direction"] == "long" else lo[i],
                lots=lots, risk_budget=rec["risk_budget"], risk_with_costs=rec["risk_with_costs"],
                entry_spread_points=sp[i] / cfg.point, signal_atr=atr,
                entry_commission=entry_commission,
                fundamental_context={key: row.get(key) for key in FUNDAMENTAL_CONTEXT_COLUMNS},
                costs=entry_commission,
            )
            positions.append(pos)
            rec.update(decision="opened", reason="")
            decisions.append(rec)

            # Track portfolio exposure when a new position is admitted.
            max_open_positions_observed = max(max_open_positions_observed, len(positions))
            risk_now = open_risk_amount()
            max_open_risk_amount_observed = max(max_open_risk_amount_observed, risk_now)
            max_open_risk_fraction_at_entry_check = max(
                max_open_risk_fraction_at_entry_check, risk_now / balance_before_entry
            )

            fill = stop_hit(pos, i, entry_bar=True)
            if fill is not None:
                close_pos(pos, i, fill, "stop")
            else:
                ratchet(pos, i)

        balance_arr[i] = balance
        eq_adverse[i] = balance
        eq_close[i] = balance
        for p in positions:
            sign = 1.0 if p.direction == "long" else -1.0
            adverse = lo[i] if p.direction == "long" else hi[i] + sp[i]
            marked = cl[i] if p.direction == "long" else cl[i] + sp[i]
            scale = sign * cfg.contract_size * p.lots
            eq_adverse[i] += (adverse - p.entry_price) * scale
            eq_close[i] += (marked - p.entry_price) * scale
        open_arr[i] = len(positions)

    for p in positions:
        trades.append(_trade_row(p, cfg, pd.NaT, None, "end_of_data", "open_at_end", n - 1))

    equity = pd.DataFrame(
        {
            "timestamp": ts_index,
            "balance": balance_arr,
            "equity": eq_close,
            "equity_adverse": eq_adverse,
            "open_positions": open_arr,
        }
    )
    trades_df = pd.DataFrame(trades)
    decisions_df = pd.DataFrame(decisions)
    if not decisions_df.empty:
        decisions_df = decisions_df.sort_values("signal_time").reset_index(drop=True)
    result = {
        "variant": VARIANT_OPPOSITE_D1 if cfg.exit_on_opposite_d1_regime else VARIANT_TRAILING_ONLY,
        "rollover_stop_suspensions": 0,
        "news_force_closes": 0,
        "weekend_force_closes": 0,
        "entry_locks_enabled": bool(cfg.entry_locks_enabled),
        "max_open_positions_limit": cfg.max_open_positions,
        "max_total_open_risk_limit": cfg.max_total_open_risk,
        "risk_fraction_per_position": float(cfg.risk_fraction),
        "bars_simulated": n,
        "max_open_positions_observed": int(max_open_positions_observed),
        "max_open_risk_amount_observed": float(max_open_risk_amount_observed),
        "max_open_risk_fraction_at_entry_check": float(max_open_risk_fraction_at_entry_check),
        "portfolio_risk_cap_rejections": int(portfolio_risk_cap_rejections),
    }
    return equity, trades_df, decisions_df, result


def _decision(row: dict[str, Any], decision: str, reason: str, *, entry_idx: int | None = None,
              bar_time: pd.Timestamp | None = None) -> dict[str, Any]:
    delay = (
        (bar_time - pd.Timestamp(row["signal_time"])).total_seconds() / 60.0 if bar_time is not None else None
    )
    return {
        "signal_id": row["signal_id"],
        "direction": row["direction"],
        **{key: row.get(key) for key in FUNDAMENTAL_CONTEXT_COLUMNS},
        "signal_time": pd.Timestamp(row["signal_time"]),
        "entry_bar_time": bar_time,
        "entry_delay_minutes": delay,
        "decision": decision,
        "reason": reason,
        "atr": row.get("atr"),
        "entry_price": None,
        "initial_sl": None,
        "equity_before": None,
        "risk_budget": None,
        "min_lot_risk": None,
        "volume": None,
        "risk_with_costs": None,
    }


def _trade_row(p: _Pos, cfg: TrendFollowingBreakoutConfig, exit_time: Any, exit_price: float | None,
               reason: str, status: str, exit_idx: int) -> dict[str, Any]:
    price_risk_amount = p.price_risk * cfg.contract_size * p.lots
    pnl = p.gross - p.costs
    closed = status == "closed"
    return {
        "signal_id": p.signal_id,
        "direction": p.direction,
        "status": status,
        "entry_time": p.entry_time,
        "exit_time": exit_time,
        "entry_price": p.entry_price,
        "exit_price": exit_price,
        "volume_lots": p.lots,
        "initial_sl": p.initial_sl,
        "final_sl": p.sl,
        "sl_updates": p.sl_updates,
        "signal_atr": p.signal_atr,
        "entry_spread_points": p.entry_spread_points,
        "risk_budget": p.risk_budget,
        "risk_with_costs": p.risk_with_costs,
        "price_risk_amount": price_risk_amount,
        "gross_pnl": p.gross if closed else None,
        "costs": p.costs if closed else None,
        "pnl": pnl if closed else None,
        "r_multiple": pnl / price_risk_amount if closed and price_risk_amount > 0 else None,
        "exit_reason": reason,
        **p.fundamental_context,
    }


# ------------------------------------------------------------------ metrics

def compute_metrics(
    *,
    variant: str,
    signals_count: int,
    decisions: pd.DataFrame,
    trades: pd.DataFrame,
    equity: pd.DataFrame,
    initial_capital: float,
) -> dict[str, Any]:
    closed = trades[trades["status"] == "closed"] if not trades.empty else trades
    pnl = pd.to_numeric(closed["pnl"], errors="coerce").dropna() if len(closed) else pd.Series(dtype=float)
    gross_profit = float(pnl[pnl > 0].sum())
    gross_loss = float(-pnl[pnl < 0].sum())
    r = pd.to_numeric(closed["r_multiple"], errors="coerce").dropna() if len(closed) else pd.Series(dtype=float)
    skipped = (
        decisions[decisions["decision"] == "skipped"] if not decisions.empty else decisions
    )
    skipped_by_reason = (
        {str(k): int(v) for k, v in skipped["reason"].value_counts().items()} if len(skipped) else {}
    )

    def drawdown(col: str) -> dict[str, Any]:
        eq = np.concatenate([[initial_capital], equity[col].to_numpy(float)])
        times = [None, *equity["timestamp"].tolist()]
        peak = np.maximum.accumulate(eq)
        cash = eq - peak
        pct = eq / peak - 1.0
        i_cash, i_pct = int(np.argmin(cash)), int(np.argmin(pct))
        return {
            "max_drawdown_amount": float(cash[i_cash]),
            "max_drawdown_amount_time": str(times[i_cash]) if i_cash else None,
            "max_drawdown_pct": float(pct[i_pct]),
            "max_drawdown_pct_time": str(times[i_pct]) if i_pct else None,
        }

    final_equity = float(equity["equity"].iloc[-1]) if len(equity) else float(initial_capital)
    adverse = drawdown("equity_adverse")
    marked = drawdown("equity")
    return {
        "variant": variant,
        "plans_signals": int(signals_count),
        "opened_trades": int(len(trades)),
        "closed_trades": int(len(closed)),
        "open_at_end": int((trades["status"] == "open_at_end").sum()) if len(trades) else 0,
        "skipped_signals": int(len(skipped)),
        "skipped_by_reason": skipped_by_reason,
        "net_pnl_closed": float(pnl.sum()),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": gross_profit / gross_loss if gross_loss > 0 else None,
        "win_rate": float((pnl > 0).mean()) if len(pnl) else None,
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "expectancy_r": float(r.mean()) if len(r) else None,
        "total_costs": float(pd.to_numeric(closed["costs"], errors="coerce").sum()) if len(closed) else 0.0,
        "exit_reasons": (
            {str(k): int(v) for k, v in closed["exit_reason"].value_counts().items()} if len(closed) else {}
        ),
        "initial_equity": float(initial_capital),
        "final_equity": final_equity,
        "equity_change": final_equity - float(initial_capital),
        "max_drawdown_amount": adverse["max_drawdown_amount"],
        "max_drawdown_amount_time": adverse["max_drawdown_amount_time"],
        "max_drawdown_pct": adverse["max_drawdown_pct"],
        "max_drawdown_pct_time": adverse["max_drawdown_pct_time"],
        "max_drawdown_pct_close_marked": marked["max_drawdown_pct"],
        "drawdown_basis": "equity_adverse: intrabar adverse mark (long Low, short High+spread) vs running peak incl. initial capital",
    }


__all__ = [
    "STRATEGY_NAME",
    "TrendFollowingBreakoutConfig",
    "VARIANT_OPPOSITE_D1",
    "VARIANT_TRAILING_ONLY",
    "FUNDAMENTAL_CONTEXT_COLUMNS",
    "attach_fundamental_context",
    "bar_close_times",
    "compute_metrics",
    "d1_regime_table",
    "generate_signals",
    "h4_breakout_table",
    "map_signal_to_m1",
    "regime_at",
    "seeded_ema",
    "simulate_trend_following",
    "size_position",
    "trail_stop",
    "wilder_atr",
]
