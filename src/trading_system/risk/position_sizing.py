from dataclasses import dataclass


MAX_RISK_FRACTION = 0.01  # 1% hard cap per trade


@dataclass(frozen=True)
class PositionSpec:
    equity: float
    risk_fraction: float
    entry_price: float
    stop_price: float
    loss_per_unit_at_stop: float


def risk_amount(spec: PositionSpec) -> float:
    if spec.equity <= 0:
        raise ValueError("Equity must be positive")
    if not 0 < spec.risk_fraction <= MAX_RISK_FRACTION:
        raise ValueError("risk_fraction must be > 0 and <= 1%")
    return spec.equity * spec.risk_fraction


def position_size(spec: PositionSpec) -> float:
    risk = risk_amount(spec)
    if spec.loss_per_unit_at_stop <= 0:
        raise ValueError("loss_per_unit_at_stop must be positive")
    return risk / spec.loss_per_unit_at_stop
