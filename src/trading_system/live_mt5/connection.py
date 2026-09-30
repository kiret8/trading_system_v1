from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class MT5Connection:
    """Thin, reconnectable wrapper around the MetaTrader5 Python package."""

    path: str | None = None
    login: int | None = None
    password: str | None = None
    server: str | None = None
    timeout_ms: int = 60_000
    portable: bool = False

    def __post_init__(self) -> None:
        self._mt5: Any | None = None
        self._connected = False

    @property
    def mt5(self) -> Any:
        if self._mt5 is None:
            try:
                import MetaTrader5 as mt5
            except ImportError as exc:
                raise RuntimeError(
                    "MetaTrader5 package is not installed. Install with "
                    "pip install -e '.[mt5]'"
                ) from exc
            self._mt5 = mt5
        return self._mt5

    def connect(self) -> bool:
        kwargs: dict[str, Any] = {
            "timeout": int(self.timeout_ms),
            "portable": bool(self.portable),
        }
        if self.path:
            kwargs["path"] = self.path
        if self.login is not None:
            kwargs["login"] = int(self.login)
        if self.password is not None:
            kwargs["password"] = self.password
        if self.server:
            kwargs["server"] = self.server

        ok = bool(self.mt5.initialize(**kwargs))
        self._connected = ok
        return ok

    def is_alive(self) -> bool:
        if not self._connected:
            return False
        try:
            return self.mt5.terminal_info() is not None and self.mt5.account_info() is not None
        except Exception:
            return False

    def ensure(self) -> None:
        if self.is_alive():
            return
        try:
            self.mt5.shutdown()
        except Exception:
            pass
        if not self.connect():
            raise RuntimeError(f"MT5 initialize failed: {self.mt5.last_error()}")

    def last_error(self) -> Any:
        return self.mt5.last_error()

    def shutdown(self) -> None:
        if self._mt5 is not None:
            self.mt5.shutdown()
        self._connected = False
