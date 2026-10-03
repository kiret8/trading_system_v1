from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Trendline:
    kind: str
    start_timestamp: pd.Timestamp
    end_timestamp: pd.Timestamp
    slope: float
    intercept: float
    touches: int
    strength: float


_COLUMNS = [
    "timestamp", "trendline_kind", "line_start", "line_end",
    "slope_per_bar", "touches", "strength", "distance_to_line", "line_value",
]


def _load(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="raise")
    return df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)


def _pivots(df: pd.DataFrame, pivot_window: int) -> list[tuple[int, str, float, int]]:
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    out: list[tuple[int, str, float, int]] = []
    for i in range(pivot_window, len(df) - pivot_window):
        hi = high[i]
        lo = low[i]
        if hi >= high[i-pivot_window:i].max() and hi > high[i+1:i+pivot_window+1].max():
            out.append((i, "resistance", hi, i + pivot_window))
        if lo <= low[i-pivot_window:i].min() and lo < low[i+1:i+pivot_window+1].min():
            out.append((i, "support", lo, i + pivot_window))
    return out


def _best_line(recent: list[tuple[int, str, float, int]], *, kind: str, current_i: int,
               min_touches: int, tolerance_fraction: float) -> Trendline | None:
    if len(recent) < 2:
        return None
    best: Trendline | None = None
    vals = np.asarray([p[2] for p in recent], dtype=float)
    xs_all = np.asarray([p[0] for p in recent], dtype=float)
    ts_all = [p[0] for p in recent]
    # Pair search is intentionally bounded by recent-pivot count, not bar count.
    for a in range(len(recent) - 1):
        for b in range(a + 1, len(recent)):
            p1, _, y1, _ = recent[a]
            p2, _, y2, _ = recent[b]
            if p2 <= p1:
                continue
            slope = (y2 - y1) / (p2 - p1)
            intercept = y1 - slope * p1
            mask = xs_all >= p1
            predicted = slope * xs_all[mask] + intercept
            observed = vals[mask]
            tol = np.maximum(np.abs(observed) * tolerance_fraction, 1e-6)
            touch_count = int(np.sum(np.abs(observed - predicted) <= tol))
            if touch_count < min_touches:
                continue
            line_now = slope * current_i + intercept
            current_price = observed[-1] if False else float(recent[-1][2])
            denom = max(abs(current_price), 1e-9)
            # Strength rewards extra touches and proximity without encoding a direction.
            distance = abs(line_now - current_price)
            strength = float(min(100.0, 50.0 + 15.0 * (touch_count - min_touches) + 35.0 / (1.0 + 100.0 * distance / denom)))
            candidate = Trendline(
                kind=kind,
                start_timestamp=pd.Timestamp("1970-01-01", tz="UTC"),
                end_timestamp=pd.Timestamp("1970-01-01", tz="UTC"),
                slope=float(slope),
                intercept=float(intercept),
                touches=touch_count,
                strength=strength,
            )
            candidate._meta = None if False else getattr(candidate, "_meta", None)  # type: ignore[attr-defined]
            if best is None or candidate.strength > best.strength:
                best = candidate
                # Store indices out-of-band on a lightweight subclass is overkill; recompute below.
                best = Trendline(kind, pd.Timestamp(p1, unit="s", tz="UTC"), pd.Timestamp(p2, unit="s", tz="UTC"), float(slope), float(intercept), touch_count, strength)
                best._p1 = p1 if False else None  # type: ignore[attr-defined]
    return best


def detect_trendlines(
    df: pd.DataFrame,
    *,
    min_touches: int = 3,
    pivot_window: int = 3,
    tolerance_fraction: float = 0.0015,
    max_lookback_pivots: int = 30,
    min_timestamp=None,
) -> pd.DataFrame:
    """Detect causal multi-touch support/resistance evidence efficiently.

    Trendline candidates are recalculated only when a new pivot becomes confirmed;
    the selected line is then carried forward until another pivot confirmation.
    """
    if len(df) < pivot_window * 2 + 5:
        return pd.DataFrame(columns=_COLUMNS)
    x = df.copy().sort_values("timestamp").reset_index(drop=True)
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")

    emit_from = None if min_timestamp is None else pd.Timestamp(min_timestamp)

    # Compute pivots on the full causal frame so we can identify exactly which
    # historical pivots may still be retained by the bounded 30-pivot state.
    full_pivots = _pivots(x, pivot_window)
    if emit_from is not None and full_pivots:
        cutoff_i = int(
            x["timestamp"].searchsorted(emit_from, side="left")
        )
        required_starts = []
        for kind in ("support", "resistance"):
            eligible = [
                p for p in full_pivots
                if p[1] == kind and p[3] <= cutoff_i
            ]
            for p in eligible[-int(max_lookback_pivots):]:
                required_starts.append(max(0, int(p[0]) - int(pivot_window)))
        start_i = min(required_starts) if required_starts else max(0, cutoff_i - 1)
        x = x.iloc[start_i:].reset_index(drop=True)

    close = x["close"].to_numpy(float)
    timestamps = x["timestamp"].tolist()
    pivots = _pivots(x, pivot_window)
    by_confirm: dict[int, list[tuple[int, str, float, int]]] = {}
    for p in pivots:
        by_confirm.setdefault(p[3], []).append(p)

    recent_support: list[tuple[int, str, float, int]] = []
    recent_resistance: list[tuple[int, str, float, int]] = []
    active: dict[str, Trendline | None] = {"support": None, "resistance": None}
    events: list[dict] = []

    for i in range(len(x)):
        new_pivots = by_confirm.get(i, [])
        if new_pivots:
            for p in new_pivots:
                target = recent_support if p[1] == "support" else recent_resistance
                target.append(p)
                del target[:-max_lookback_pivots]
            for kind, recent in (("support", recent_support), ("resistance", recent_resistance)):
                if len(recent) >= 2:
                    # Evaluate all pivot pairs in one NumPy batch. Pair order from
                    # np.triu_indices is lexicographic by (a, b), matching the
                    # historical nested-loop tie-breaking semantics.
                    recent_xs = np.fromiter((p[0] for p in recent), dtype=np.int64, count=len(recent))
                    recent_ys = np.fromiter((p[2] for p in recent), dtype=float, count=len(recent))
                    tolerances = np.maximum(np.abs(recent_ys) * tolerance_fraction, 1e-6)
                    pair_a, pair_b = np.triu_indices(len(recent), k=1)
                    x1 = recent_xs[pair_a].astype(float)
                    x2 = recent_xs[pair_b].astype(float)
                    y1 = recent_ys[pair_a]
                    y2 = recent_ys[pair_b]

                    slopes = (y2 - y1) / (x2 - x1)
                    intercepts = y1 - slopes * x1

                    pivot_idx = np.arange(len(recent))
                    predicted = slopes[:, None] * recent_xs.astype(float)[None, :] + intercepts[:, None]
                    valid = pivot_idx[None, :] >= pair_a[:, None]
                    touch_mask = (np.abs(recent_ys[None, :] - predicted) <= tolerances[None, :]) & valid
                    touch_counts = touch_mask.sum(axis=1).astype(int)
                    eligible = touch_counts >= int(min_touches)

                    if np.any(eligible):
                        line_now = slopes * float(i) + intercepts
                        distance = np.abs(float(close[i]) - line_now)
                        denom = max(abs(float(close[i])), 1e-9)
                        strengths = np.minimum(
                            100.0,
                            50.0
                            + 15.0 * (touch_counts - int(min_touches))
                            + 35.0 / (1.0 + 100.0 * distance / denom),
                        )
                        strengths = np.where(eligible, strengths, -np.inf)
                        best_idx = int(np.argmax(strengths))
                        p1_i = int(recent_xs[pair_a[best_idx]])
                        p2_i = int(recent_xs[pair_b[best_idx]])
                        active[kind] = Trendline(
                            kind,
                            timestamps[p1_i],
                            timestamps[p2_i],
                            float(slopes[best_idx]),
                            float(intercepts[best_idx]),
                            int(touch_counts[best_idx]),
                            float(strengths[best_idx]),
                        )
                    else:
                        active[kind] = None

        for kind, line in active.items():
            if line is None:
                continue
            if emit_from is not None and timestamps[i] < emit_from:
                continue
            line_now = line.slope * i + line.intercept
            events.append({
                "timestamp": timestamps[i],
                "trendline_kind": kind,
                "line_start": line.start_timestamp,
                "line_end": line.end_timestamp,
                "slope_per_bar": line.slope,
                "touches": line.touches,
                "strength": line.strength,
                "distance_to_line": abs(close[i] - line_now),
                "line_value": float(line_now),
            })
    return pd.DataFrame(events, columns=_COLUMNS)


def run(input_dir: Path, output_dir: Path, *, min_touches: int = 3) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for tf in ("D1", "H4", "H1", "M15", "M5"):
        path = input_dir / f"XAUUSD_{tf}.parquet"
        if not path.exists():
            print(f"{tf}: SKIP")
            continue
        out = detect_trendlines(_load(path), min_touches=min_touches)
        dest = output_dir / f"XAUUSD_{tf}_trendlines.parquet"
        out.to_parquet(dest, index=False)
        print(f"{tf}: TRENDLINE_ROWS={len(out):,} -> {dest.resolve()}")
