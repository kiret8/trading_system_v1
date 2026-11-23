from __future__ import annotations

from types import SimpleNamespace

import pytest

from trading_system.live_mt5.account_profiles import (
    AccountProfileError,
    account_trade_mode_name,
    validate_account_profile,
    validate_order_permissions,
)


class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2


@pytest.mark.parametrize(
    ("profile", "mode", "dry_run", "expected"),
    [
        ("demo", 0, False, "DEMO"),
        ("demo", 0, True, "DEMO"),
        ("live", 2, False, "REAL"),
        ("live", 2, True, "REAL"),
        ("funded", 0, True, "DEMO"),
        ("funded", 2, True, "REAL"),
    ],
)
def test_valid_account_profiles_are_assessed_without_conflating_profile_and_mt5_mode(
    profile, mode, dry_run, expected
):
    assessment = validate_account_profile(
        profile,
        mode,
        FakeMT5(),
        dry_run=dry_run,
    )

    assert assessment.profile == profile
    assert assessment.observed_mode_name == expected
    assert assessment.observed_mode == mode


@pytest.mark.parametrize(
    ("profile", "mode", "dry_run", "message"),
    [
        ("demo", 2, True, "DEMO mode"),
        ("live", 0, True, "REAL mode"),
        ("funded", 1, True, "CONTEST"),
        ("live", 1, True, "REAL mode"),
        ("funded", 2, False, "FUNDED ORDER SUBMISSION SAFETY STOP"),
        ("funded", 0, False, "FUNDED ORDER SUBMISSION SAFETY STOP"),
        ("investor", 0, True, "Unsupported account profile"),
        ("demo", None, True, "trade mode is unavailable"),
    ],
)
def test_invalid_account_profiles_fail_closed(profile, mode, dry_run, message):
    with pytest.raises(AccountProfileError, match=message):
        validate_account_profile(
            profile,
            mode,
            FakeMT5(),
            dry_run=dry_run,
        )


def test_mode_name_reports_unknown_mt5_mode():
    assert account_trade_mode_name(FakeMT5(), 99) == "UNKNOWN(99)"



@pytest.mark.parametrize(
    ("account", "terminal", "message"),
    [
        (
            SimpleNamespace(trade_allowed=False, trade_expert=True),
            SimpleNamespace(connected=True, trade_allowed=True, tradeapi_disabled=False),
            "account trade_allowed",
        ),
        (
            SimpleNamespace(trade_allowed=True, trade_expert=False),
            SimpleNamespace(connected=True, trade_allowed=True, tradeapi_disabled=False),
            "trade_expert",
        ),
        (
            SimpleNamespace(trade_allowed=True, trade_expert=True),
            SimpleNamespace(connected=False, trade_allowed=True, tradeapi_disabled=False),
            "not confirmed connected",
        ),
        (
            SimpleNamespace(trade_allowed=True, trade_expert=True),
            SimpleNamespace(connected=True, trade_allowed=False, tradeapi_disabled=False),
            "terminal trade_allowed",
        ),
        (
            SimpleNamespace(trade_allowed=True, trade_expert=True),
            SimpleNamespace(connected=True, trade_allowed=True, tradeapi_disabled=True),
            "tradeapi_disabled",
        ),
        (
            SimpleNamespace(trade_allowed=True),
            SimpleNamespace(connected=True, trade_allowed=True, tradeapi_disabled=False),
            "trade_expert",
        ),
        (
            SimpleNamespace(trade_allowed=True, trade_expert=True),
            None,
            "terminal information is unavailable",
        ),
    ],
)
def test_order_permissions_fail_closed_when_account_or_terminal_disables_trading(
    account, terminal, message
):
    with pytest.raises(AccountProfileError, match=message):
        validate_order_permissions(account, terminal)


def test_order_permissions_accept_enabled_account_and_terminal():
    validate_order_permissions(
        SimpleNamespace(trade_allowed=True, trade_expert=True),
        SimpleNamespace(
            connected=True,
            trade_allowed=True,
            tradeapi_disabled=False,
        ),
    )
