"""Player name book: Cricsheet names ("V Kohli") ↔ display names ("Virat Kohli")."""

from __future__ import annotations

from functools import lru_cache

from aegisiq.data.catalog import PLAYER_FULL_NAMES

_DISPLAY: dict[str, str] = {}
for full, cs in PLAYER_FULL_NAMES.items():
    _DISPLAY.setdefault(cs, full)


def display(cricsheet_name: str | None) -> str:
    """Friendly name for a Cricsheet player name (falls back to the Cricsheet form)."""
    if not cricsheet_name:
        return ""
    return _DISPLAY.get(cricsheet_name, cricsheet_name)


@lru_cache(maxsize=1)
def reverse() -> dict[str, str]:
    """display name → Cricsheet name."""
    return {v: k for k, v in _DISPLAY.items()}


def to_key(name: str) -> str:
    return reverse().get(name, name)
