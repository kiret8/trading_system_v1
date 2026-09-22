from trading_system.risk.position_sizing import PositionSpec, risk_amount, position_size


def test_one_percent_risk():
    spec = PositionSpec(10_000, 0.01, 3000, 2990, 10)
    assert risk_amount(spec) == 100
    assert position_size(spec) == 10


def test_risk_cannot_exceed_one_percent():
    spec = PositionSpec(10_000, 0.0101, 3000, 2990, 10)
    try:
        risk_amount(spec)
    except ValueError:
        return
    assert False
