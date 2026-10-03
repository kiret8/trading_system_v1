from __future__ import annotations

import importlib.util
from pathlib import Path
from time import perf_counter

import pandas as pd


def _load_module():
    path = Path(__file__).resolve().with_name("simulate_final_causal_portfolio_backtest.py")
    spec = importlib.util.spec_from_file_location("final_causal_benchmark", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    module = _load_module()
    input_dir = Path("data/processed/live_mt5_reference_period")
    news_path = Path("data/processed/fundamental/news_events_true_replay.parquet")

    frames = module._load_frames(input_dir)
    news = module.prepare_news_events(pd.read_parquet(news_path))

    start = pd.Timestamp("2025-09-10T00:00:00Z")
    end = pd.Timestamp("2026-09-10T00:00:00Z")
    labels = frames["M5"].loc[
        (frames["M5"]["timestamp"] >= start)
        & (frames["M5"]["timestamp"] < end),
        "timestamp",
    ].tolist()
    if len(labels) < 8:
        raise SystemExit("Not enough M5 cycles for benchmark.")

    positions = [int(round(i * (len(labels) - 1) / 7)) for i in range(8)]
    samples = [labels[i] for i in positions]

    times = []
    plans_total = 0
    blocked = 0
    for idx, label in enumerate(samples, start=1):
        observation_time = pd.Timestamp(label) + pd.Timedelta(minutes=5)
        allowed, _ = module.setup_reading_allowed(observation_time, news)
        if not allowed:
            blocked += 1
            print(f"SAMPLE {idx}/8 label={label} BLOCKED")
            continue

        t0 = perf_counter()
        plans = module._production_plans_at_cycle(
            frames,
            observation_time,
            risk_fraction=0.005,
        )
        elapsed = perf_counter() - t0
        times.append(elapsed)
        plans_total += len(plans)
        print(
            f"SAMPLE {idx}/8 label={label} "
            f"elapsed_s={elapsed:.3f} plans={len(plans)}"
        )

    if not times:
        raise SystemExit("All benchmark samples were blocked.")
    avg = sum(times) / len(times)
    median = sorted(times)[len(times) // 2]
    print(f"BENCHMARK_SAMPLES={len(times)}")
    print(f"BENCHMARK_AVG_S={avg:.3f}")
    print(f"BENCHMARK_MEDIAN_S={median:.3f}")
    print(f"BENCHMARK_MIN_S={min(times):.3f}")
    print(f"BENCHMARK_MAX_S={max(times):.3f}")
    print(f"BENCHMARK_PLANS_TOTAL={plans_total}")
    print(f"BENCHMARK_BLOCKED={blocked}")
    print(
        "ESTIMATED_HOURS_AT_AVG="
        f"{avg * len(labels) / 3600.0:.2f}"
    )


if __name__ == "__main__":
    main()
