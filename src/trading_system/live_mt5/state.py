from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ManagedPositionState:
    ticket: int
    setup_id: str
    strategy: str
    direction: str
    entry_time: str
    entry_price: float
    volume: float
    stop_price: float
    target_price: float
    rollover_saved_sl: float | None = None
    last_seen_sl: float = 0.0
    last_seen_tp: float = 0.0
    # TFB-only live trailing state; defaults preserve compatibility with older state files.
    trailing_extreme: float | None = None
    last_trailing_m1: str | None = None


@dataclass
class LiveState:
    schema_version: int = 1
    last_processed_m5: str | None = None
    last_processed_tfb_h4: str | None = None
    account_login: int | None = None
    account_server: str | None = None
    account_profile: str | None = None
    resolved_symbol: str | None = None
    broker_timestamp_mode: str | None = None
    broker_server_timezone: str | None = None
    executed_setups: dict[str, dict[str, Any]] = field(default_factory=dict)
    positions: dict[str, ManagedPositionState] = field(default_factory=dict)


class StateStore:
    """Atomic persistent state for restart-safe execution bookkeeping."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.state = LiveState()

    def load(self) -> LiveState:
        if not self.path.exists():
            self.state = LiveState()
            return self.state

        with self.path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)

        self.state = LiveState(
            schema_version=int(raw.get("schema_version", 1)),
            last_processed_m5=raw.get("last_processed_m5"),
            last_processed_tfb_h4=raw.get("last_processed_tfb_h4"),
            account_login=(int(raw["account_login"]) if raw.get("account_login") is not None else None),
            account_server=(str(raw["account_server"]) if raw.get("account_server") is not None else None),
            account_profile=(str(raw["account_profile"]).casefold() if raw.get("account_profile") is not None else None),
            resolved_symbol=(str(raw["resolved_symbol"]) if raw.get("resolved_symbol") is not None else None),
            broker_timestamp_mode=(
                str(raw["broker_timestamp_mode"]).casefold()
                if raw.get("broker_timestamp_mode") is not None else None
            ),
            broker_server_timezone=(
                str(raw["broker_server_timezone"])
                if raw.get("broker_server_timezone") is not None else None
            ),
            executed_setups=dict(raw.get("executed_setups", {})),
            positions={
                str(key): ManagedPositionState(**value)
                for key, value in dict(raw.get("positions", {})).items()
            },
        )
        return self.state

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self.state)
        temp_path = self.path.with_suffix(self.path.suffix + ".tmp")

        with temp_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, default=str)
            fh.flush()
            os.fsync(fh.fileno())

        os.replace(temp_path, self.path)

    def mark_setup_executed(
        self,
        setup_id: str,
        payload: dict[str, Any],
    ) -> None:
        self.state.executed_setups[str(setup_id)] = payload

    def register_position(self, position: ManagedPositionState) -> None:
        self.state.positions[str(position.ticket)] = position

    def remove_position(self, ticket: int) -> None:
        self.state.positions.pop(str(ticket), None)
