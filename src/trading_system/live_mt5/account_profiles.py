from __future__ import annotations

from dataclasses import dataclass
from typing import Any


SUPPORTED_ACCOUNT_PROFILES = frozenset({"demo", "live", "funded"})


class AccountProfileError(RuntimeError):
    """Raised when the selected account profile is not safe for the MT5 account."""


@dataclass(frozen=True)
class AccountProfileAssessment:
    profile: str
    observed_mode: int
    observed_mode_name: str


def account_trade_mode_name(mt5: Any, value: Any) -> str:
    modes = {
        int(getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)): "DEMO",
        int(getattr(mt5, "ACCOUNT_TRADE_MODE_CONTEST", 1)): "CONTEST",
        int(getattr(mt5, "ACCOUNT_TRADE_MODE_REAL", 2)): "REAL",
    }
    try:
        normalized = int(value)
    except (TypeError, ValueError):
        return f"UNKNOWN({value!r})"
    return modes.get(normalized, f"UNKNOWN({normalized})")


def validate_order_permissions(account: Any, terminal: Any) -> None:
    """Fail closed unless both the account and terminal permit EA order submission."""
    if account is None:
        raise AccountProfileError(
            "MT5 account information is unavailable; cannot verify order permissions."
        )
    if terminal is None:
        raise AccountProfileError(
            "MT5 terminal information is unavailable; cannot verify order permissions."
        )

    if getattr(account, "trade_allowed", None) is not True:
        raise AccountProfileError(
            "MT5 account trade_allowed is not True; order submission is disabled."
        )
    if getattr(account, "trade_expert", None) is not True:
        raise AccountProfileError(
            "MT5 account trade_expert is not True; Expert Advisor trading is disabled."
        )
    if getattr(terminal, "connected", None) is not True:
        raise AccountProfileError(
            "MT5 terminal is not confirmed connected; order submission is disabled."
        )
    if getattr(terminal, "trade_allowed", None) is not True:
        raise AccountProfileError(
            "MT5 terminal trade_allowed is not True; AutoTrading is disabled."
        )
    if getattr(terminal, "tradeapi_disabled", None) is not False:
        raise AccountProfileError(
            "MT5 terminal tradeapi_disabled is not False; Python trading API is disabled."
        )


def validate_account_profile(
    profile: str,
    observed_mode: Any,
    mt5: Any,
    *,
    dry_run: bool,
) -> AccountProfileAssessment:
    """Validate operator-selected profile against MT5's observed account mode.

    The operator profile and MT5 trade-mode enum are intentionally separate.
    Funded accounts may be surfaced by a firm as either Demo or Real, but actual
    Funded order submission remains disabled until verified firm-specific loss
    and drawdown guardrails are implemented.
    """
    selected = str(profile or "").strip().casefold()
    if selected not in SUPPORTED_ACCOUNT_PROFILES:
        allowed = ", ".join(sorted(SUPPORTED_ACCOUNT_PROFILES))
        raise AccountProfileError(
            f"Unsupported account profile {profile!r}; expected one of: {allowed}."
        )

    try:
        mode = int(observed_mode)
    except (TypeError, ValueError):
        raise AccountProfileError(
            "MT5 account trade mode is unavailable; refusing to select an account profile."
        ) from None

    demo = int(getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0))
    contest = int(getattr(mt5, "ACCOUNT_TRADE_MODE_CONTEST", 1))
    real = int(getattr(mt5, "ACCOUNT_TRADE_MODE_REAL", 2))
    mode_name = account_trade_mode_name(mt5, mode)

    if selected == "demo" and mode != demo:
        raise AccountProfileError(
            f"Account profile DEMO requires MT5 DEMO mode; terminal reports {mode_name}."
        )
    if selected == "live" and mode != real:
        raise AccountProfileError(
            f"Account profile LIVE requires MT5 REAL mode; terminal reports {mode_name}."
        )
    if selected == "funded" and mode not in {demo, real}:
        raise AccountProfileError(
            "Account profile FUNDED requires an MT5 DEMO or REAL account; "
            f"terminal reports {mode_name}."
        )
    if mode == contest:
        raise AccountProfileError(
            "MT5 CONTEST accounts are not supported by Demo, Live, or Funded profiles."
        )
    if selected == "funded" and not dry_run:
        raise AccountProfileError(
            "FUNDED ORDER SUBMISSION SAFETY STOP: funded order submission is disabled "
            "until verified prop-program daily-loss and overall-drawdown guardrails "
            "are implemented and configured. Use dry-run for profile validation."
        )

    return AccountProfileAssessment(
        profile=selected,
        observed_mode=mode,
        observed_mode_name=mode_name,
    )
