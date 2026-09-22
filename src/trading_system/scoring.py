from dataclasses import dataclass


COMPONENTS = (
    "context",
    "market_structure",
    "smc",
    "supply_demand",
    "volume",
    "market_profile",
    "price_action",
    "fundamental",
)

# To reduce double-counting, related signals should eventually be grouped into
# evidence families and capped. The simple weighted score below remains the
# V1 baseline until the individual detectors are statistically validated.



@dataclass(frozen=True)
class ScoreResult:
    total: float
    threshold: float
    decision: str


def weighted_score(values: dict[str, float], weights: dict[str, float], threshold: float = 75) -> ScoreResult:
    missing = [name for name in COMPONENTS if name not in values or name not in weights]
    if missing:
        raise ValueError(f"Missing scoring components: {missing}")
    if abs(sum(weights[c] for c in COMPONENTS) - 100) > 1e-9:
        raise ValueError("Weights must total 100")
    if any(not 0 <= values[c] <= 100 for c in COMPONENTS):
        raise ValueError("Component scores must be between 0 and 100")

    total = sum(values[c] * weights[c] / 100 for c in COMPONENTS)
    if total >= 90:
        decision = "A+"
    elif total >= 85:
        decision = "STRONG"
    elif total >= threshold:
        decision = "VALID"
    else:
        decision = "NO_TRADE"
    return ScoreResult(total=total, threshold=threshold, decision=decision)
