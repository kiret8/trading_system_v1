from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trading_system.live_mt5.runner import LiveConfig, LiveMT5Runner
from trading_system.live_mt5.state import StateStore


class AccountMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2

    def __init__(self, mode: int, login: int = 123456, server: str = "Broker-Demo"):
        self.account = SimpleNamespace(
            trade_mode=mode,
            login=login,
            server=server,
            equity=10_000.0,
            balance=10_000.0,
            trade_allowed=True,
            trade_expert=True,
        )

    def account_info(self):
        return self.account

    def last_error(self):
        return (0, "ok")

    def terminal_info(self):
        return SimpleNamespace(
            connected=True,
            trade_allowed=True,
            tradeapi_disabled=False,
        )


def _runner(
    tmp_path: Path,
    *,
    mode: int,
    profile: str,
    dry_run: bool = True,
    login: int = 123456,
    server: str = "Broker-Demo",
) -> LiveMT5Runner:
    mt5 = AccountMT5(mode, login=login, server=server)
    return LiveMT5Runner(
        SimpleNamespace(mt5=mt5),
        LiveConfig(
            account_profile=profile,
            dry_run=dry_run,
            state_path=tmp_path / "state.json",
            audit_path=tmp_path / "audit.jsonl",
        ),
    )


@pytest.mark.parametrize(
    ("mode", "profile", "dry_run", "audit_event"),
    [
        (0, "demo", False, "demo_account_verified"),
        (0, "demo", True, "demo_account_verified"),
        (2, "live", False, "account_profile_verified"),
        (2, "live", True, "account_profile_verified"),
        (0, "funded", True, "account_profile_verified"),
        (2, "funded", True, "account_profile_verified"),
    ],
)
def test_runner_pins_account_identity_and_selected_profile(
    tmp_path, mode, profile, dry_run, audit_event
):
    runner = _runner(
        tmp_path,
        mode=mode,
        profile=profile,
        dry_run=dry_run,
        server=f"Broker-{profile}",
    )

    runner._verify_account_profile()

    assert runner.state_store.state.account_login == 123456
    assert runner.state_store.state.account_server == f"Broker-{profile}"
    assert runner.state_store.state.account_profile == profile

    restored = StateStore(tmp_path / "state.json")
    restored.load()
    assert restored.state.account_profile == profile

    rows = [
        json.loads(line)
        for line in (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["event"] == audit_event
    assert rows[0]["account_profile"] == profile
    assert rows[0]["dry_run"] is dry_run


def test_runner_rejects_profile_switch_for_same_pinned_account(tmp_path):
    store = StateStore(tmp_path / "state.json")
    store.state.account_login = 123456
    store.state.account_server = "Broker-Demo"
    store.state.account_profile = "demo"
    store.save()

    runner = _runner(tmp_path, mode=2, profile="live")
    runner.state_store.load()

    with pytest.raises(RuntimeError, match="differs from the state-pinned profile"):
        runner._verify_account_profile()


def test_runner_rejects_account_login_or_server_change(tmp_path):
    store = StateStore(tmp_path / "state.json")
    store.state.account_login = 123456
    store.state.account_server = "Broker-Demo"
    store.state.account_profile = "demo"
    store.save()

    login_runner = _runner(tmp_path, mode=0, profile="demo", login=999999)
    login_runner.state_store.load()
    with pytest.raises(RuntimeError, match="login differs"):
        login_runner._verify_account_profile()

    server_runner = _runner(
        tmp_path,
        mode=0,
        profile="demo",
        server="Different-Demo-Server",
    )
    server_runner.state_store.load()
    with pytest.raises(RuntimeError, match="server differs"):
        server_runner._verify_account_profile()


@pytest.mark.parametrize("mode", [0, 2])
def test_runner_blocks_funded_order_submission_before_order_path(tmp_path, mode):
    runner = _runner(
        tmp_path,
        mode=mode,
        profile="funded",
        dry_run=False,
    )

    with pytest.raises(RuntimeError, match="FUNDED ORDER SUBMISSION SAFETY STOP"):
        runner._verify_account_profile()


def test_runner_rejects_contest_and_wrong_profile_mode(tmp_path):
    contest_runner = _runner(tmp_path, mode=1, profile="demo")
    with pytest.raises(RuntimeError, match="CONTEST"):
        contest_runner._verify_account_profile()

    live_runner = _runner(tmp_path, mode=0, profile="live")
    with pytest.raises(RuntimeError, match="requires MT5 REAL mode"):
        live_runner._verify_account_profile()


def test_legacy_state_without_profile_can_be_pinned_as_demo(tmp_path):
    state_path = tmp_path / "state.json"
    state_path.write_text(
        '{"account_login": 123456, "account_server": "Broker-Demo"}',
        encoding="utf-8",
    )
    runner = _runner(tmp_path, mode=0, profile="demo")

    runner.state_store.load()
    runner._verify_account_profile()

    assert runner.state_store.state.account_profile == "demo"
