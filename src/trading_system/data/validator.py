from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "timestamp", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"
]


@dataclass(frozen=True)
class GapInfo:
    start: pd.Timestamp
    previous: pd.Timestamp
    duration: pd.Timedelta
    start_minute_of_day: int
    expected_session_gap: bool
    reason: str


@dataclass(frozen=True)
class ValidationReport:
    rows: int
    duplicates: int
    missing_timestamps: int
    expected_session_gaps: int
    unexpected_gaps: int
    bad_ohlc_rows: int
    non_monotonic: bool
    timezone_aware: bool
    gap_details: tuple[GapInfo, ...] = ()

    @property
    def is_valid(self) -> bool:
        return (
            self.rows > 0
            and self.duplicates == 0
            and self.unexpected_gaps == 0
            and self.bad_ohlc_rows == 0
            and not self.non_monotonic
            and self.timezone_aware
        )


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = pd.Timestamp(year=year, month=month, day=1)
    offset = (weekday - first.weekday()) % 7
    return (first + pd.Timedelta(days=offset + 7 * (n - 1))).date()


def _last_weekday(year: int, month: int, weekday: int) -> date:
    next_month = pd.Timestamp(year + (month == 12), 1 if month == 12 else month + 1, 1)
    return (next_month - pd.Timedelta(days=1 + ((next_month.weekday() - weekday) % 7))).date()


def us_market_holidays(year: int) -> set[date]:
    """Common US holidays that can materially alter metals CFD trading hours."""
    holidays: set[date] = set()
    # New Year's Day; observed on Friday/Monday when it falls on a weekend.
    new_year = date(year, 1, 1)
    holidays.add(new_year)
    if new_year.weekday() == 5:
        holidays.add(date(year - 1, 12, 31))
    elif new_year.weekday() == 6:
        holidays.add(date(year, 1, 2))

    # MLK, Presidents' Day, Memorial Day, Juneteenth, Labor Day, Thanksgiving.
    holidays.add(_nth_weekday(year, 1, 0, 3))
    holidays.add(_nth_weekday(year, 2, 0, 3))
    holidays.add(_last_weekday(year, 5, 0))
    juneteenth = date(year, 6, 19)
    holidays.add(juneteenth)
    if juneteenth.weekday() == 5:
        holidays.add(date(year, 6, 18))
    elif juneteenth.weekday() == 6:
        holidays.add(date(year, 6, 20))
    holidays.add(_nth_weekday(year, 9, 0, 1))
    holidays.add(_nth_weekday(year, 11, 3, 4))
    # Independence Day and Veterans Day.
    for month, day in ((7, 4), (11, 11), (12, 25)):
        h = date(year, month, day)
        holidays.add(h)
        if h.weekday() == 5:
            holidays.add(date(year, month, day - 1))
        elif h.weekday() == 6:
            holidays.add(date(year, month, day + 1))
    return holidays


def _gap_records(timestamps: pd.Series, expected: pd.Timedelta) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timedelta, int]]:
    diffs = timestamps.diff()
    records: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timedelta, int]] = []
    for idx in diffs.index[diffs > expected]:
        previous = timestamps.iloc[idx - 1]
        current = timestamps.iloc[idx]
        duration = current - previous
        minute = current.hour * 60 + current.minute
        records.append((current, previous, duration, minute))
    return records


def _cluster_by_time(minutes: list[int], tolerance: int = 10) -> list[tuple[int, int]]:
    """Return circular minute-of-day clusters as (center, count)."""
    if not minutes:
        return []
    vals = sorted(minutes)
    clusters: list[list[int]] = [[vals[0]]]
    for value in vals[1:]:
        if value - clusters[-1][-1] <= tolerance:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    # Merge across midnight.
    if len(clusters) > 1 and (clusters[0][0] + 1440 - clusters[-1][-1]) <= tolerance:
        clusters[0] = clusters[-1] + [v for v in clusters[0]]
        clusters.pop()
    out = []
    for c in clusters:
        center = round(sum(c) / len(c)) % 1440
        out.append((center, len(c)))
    return out


def _classify_session_gaps(
    records: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timedelta, int]],
    session_start_tolerance_minutes: int = 15,
    recurring_start_min_count: int = 2,
    max_session_gap_hours: int = 96,
) -> list[GapInfo]:
    if not records:
        return []

    minutes = [r[3] for r in records]
    clusters = [
        (center, count)
        for center, count in _cluster_by_time(minutes, tolerance=session_start_tolerance_minutes)
        if count >= recurring_start_min_count
    ]

    out: list[GapInfo] = []
    holiday_cache: dict[int, set[date]] = {}
    for current, previous, duration, minute in records:
        expected = False
        reason = "unexpected"

        # Weekend closures are always expected for this feed.
        if previous.weekday() >= 4 and current.weekday() == 0 and duration <= pd.Timedelta(days=4):
            expected = True
            reason = "weekend"
        else:
            # Daily/holiday maintenance breaks tend to recur near one of a few UTC session starts.
            for center, count in clusters:
                circular_distance = min(abs(minute - center), 1440 - abs(minute - center))
                if circular_distance <= session_start_tolerance_minutes and duration <= pd.Timedelta(hours=max_session_gap_hours):
                    expected = True
                    reason = f"recurring_session_break:{center:04d}"
                    break

            # One-off/holiday gaps are acceptable when the gap crosses a common US market holiday.
            if not expected:
                dates = pd.date_range(previous.normalize(), current.normalize(), freq="D")
                for d in dates:
                    y = int(d.year)
                    holiday_cache.setdefault(y, us_market_holidays(y))
                    if d.date() in holiday_cache[y]:
                        expected = duration <= pd.Timedelta(hours=max_session_gap_hours)
                        if expected:
                            reason = "holiday_or_reduced_session"
                        break

        out.append(GapInfo(current, previous, duration, minute, expected, reason))
    return out


def validate_ohlc(
    df: pd.DataFrame,
    expected_frequency: str = "1min",
    session_start_tolerance_minutes: int = 15,
    recurring_start_min_count: int = 2,
    max_session_gap_hours: int = 96,
) -> ValidationReport:
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="raise")
    non_monotonic = not work["timestamp"].is_monotonic_increasing
    work = work.sort_values("timestamp").reset_index(drop=True)

    duplicates = int(work["timestamp"].duplicated().sum())
    timezone_aware = bool(getattr(work["timestamp"].dt, "tz", None) is not None)
    bad = (
        (work["high"] < work[["open", "close", "low"]].max(axis=1))
        | (work["low"] > work[["open", "close", "high"]].min(axis=1))
        | (work[["open", "high", "low", "close"]] <= 0).any(axis=1)
    )
    bad_ohlc_rows = int(bad.sum())

    expected = pd.Timedelta(expected_frequency)
    records = _gap_records(work["timestamp"], expected)
    classified = _classify_session_gaps(
        records,
        session_start_tolerance_minutes=session_start_tolerance_minutes,
        recurring_start_min_count=recurring_start_min_count,
        max_session_gap_hours=max_session_gap_hours,
    )
    expected_session_gaps = sum(g.expected_session_gap for g in classified)
    unexpected_gaps = len(classified) - expected_session_gaps

    return ValidationReport(
        rows=len(work),
        duplicates=duplicates,
        missing_timestamps=len(records),
        expected_session_gaps=expected_session_gaps,
        unexpected_gaps=unexpected_gaps,
        bad_ohlc_rows=bad_ohlc_rows,
        non_monotonic=non_monotonic,
        timezone_aware=timezone_aware,
        gap_details=tuple(classified),
    )


def validate_file(path: Path, expected_frequency: str = "1min") -> ValidationReport:
    df = pd.read_parquet(path)
    report = validate_ohlc(df, expected_frequency=expected_frequency)
    print(f"FILE: {path.resolve()}")
    print(f"ROWS: {report.rows:,}")
    print(f"DUPLICATES: {report.duplicates}")
    print(f"MISSING_INTERVALS: {report.missing_timestamps}")
    print(f"EXPECTED_SESSION_GAPS: {report.expected_session_gaps}")
    print(f"UNEXPECTED_GAPS: {report.unexpected_gaps}")
    print(f"BAD_OHLC_ROWS: {report.bad_ohlc_rows}")
    print(f"NON_MONOTONIC: {report.non_monotonic}")
    print(f"TIMEZONE_AWARE: {report.timezone_aware}")
    print(f"VALID: {report.is_valid}")
    unexpected = [g for g in report.gap_details if not g.expected_session_gap]
    if unexpected:
        print("UNEXPECTED_GAP_DETAILS:")
        for g in unexpected[:20]:
            print(f"  {g.previous.isoformat()} -> {g.start.isoformat()} | {g.duration} | {g.reason}")
        if len(unexpected) > 20:
            print(f"  ... and {len(unexpected) - 20} more")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate canonical OHLC bar data with session and holiday gap awareness.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--frequency", default="1min")
    parser.add_argument("--session-tolerance", type=int, default=15)
    args = parser.parse_args()
    report = validate_file(args.path, expected_frequency=args.frequency)
    raise SystemExit(0 if report.is_valid else 1)


if __name__ == "__main__":
    main()
