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


def _find_allowed_run(module, labels, news, run_length: int = 36):
    for start in range(0, len(labels) - run_length + 1):
        run = labels[start:start + run_length]
        if all(
            module.setup_reading_allowed(
                pd.Timestamp(label) + pd.Timedelta(minutes=5), news
            )[0]
            for label in run
        ):
            return run
    raise SystemExit(f"Unable to find {run_length} consecutive unblocked M5 cycles.")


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
    if len(labels) < 36:
        raise SystemExit("Not enough M5 cycles for benchmark.")

    samples = _find_allowed_run(module, labels, news, run_length=36)
    cache = module.CausalCycleCache()
    orchestrator = module.StrategyOrchestratorV33(
        risk_fraction=0.005,
        default_reward_r=2.0,
    )

    times = []
    plans_total = 0
    for idx, label in enumerate(samples, start=1):
        observation_time = pd.Timestamp(label) + pd.Timedelta(minutes=5)
        t0 = perf_counter()
        plans = module._production_plans_at_cycle(
            frames,
            observation_time,
            risk_fraction=0.005,
            cache=cache,
            orchestrator=orchestrator,
        )
        elapsed = perf_counter() - t0
        times.append(elapsed)
        plans_total += len(plans)
        print(
            f"CYCLE {idx:02d}/36 label={label} "
            f"elapsed_s={elapsed:.3f} plans={len(plans)}"
        )

    warm = times[1:]
    warm_avg = sum(warm) / len(warm)
    warm_median = sorted(warm)[len(warm) // 2]

    print(f"BENCHMARK_CYCLES={len(times)}")
    print(f"BENCHMARK_COLD_S={times[0]:.3f}")
    print(f"BENCHMARK_WARM_AVG_S={warm_avg:.3f}")
    print(f"BENCHMARK_WARM_MEDIAN_S={warm_median:.3f}")
    print(f"BENCHMARK_WARM_MIN_S={min(warm):.3f}")
    print(f"BENCHMARK_WARM_MAX_S={max(warm):.3f}")
    print(f"BENCHMARK_PLANS_TOTAL={plans_total}")
    print(f"BENCHMARK_START={samples[0]}")
    print(f"BENCHMARK_END={samples[-1]}")
    print(
        "ESTIMATED_HOURS_AT_WARM_AVG="
        f"{warm_avg * len(labels) / 3600.0:.2f}"
    )


if __name__ == "__main__":
    main()
