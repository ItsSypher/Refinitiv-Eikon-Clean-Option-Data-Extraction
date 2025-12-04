"""Utility helpers for configuration, dates, and symbol handling."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Dict, List
import yaml


class ConfigError(Exception):
    """Raised when configuration values are missing or invalid."""


def load_config(path: Path) -> Dict[str, Any]:
    """Load YAML configuration from disk."""
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    required_keys = ["tickers", "settings", "output"]
    for key in required_keys:
        if key not in data:
            raise ConfigError(f"Missing required config section: {key}")
    # Require either 'dates' or 'maturity_dates'
    if "dates" not in data and "maturity_dates" not in data:
        raise ConfigError("Missing required config section: 'dates' or 'maturity_dates'")
    return data


def parse_month_year(value: str) -> dt.date:
    """Parse an MM/YY string into a date representing the first day of that month."""
    try:
        month_str, year_str = value.split("/")
        month = int(month_str)
        year = 2000 + int(year_str) if int(year_str) < 100 else int(year_str)
        return dt.date(year=year, month=month, day=1)
    except Exception as exc:
        raise ConfigError(f"Invalid month/year format (expected MM/YY): {value}") from exc


def first_trading_day(month_start: dt.date) -> dt.date:
    """Compute the first trading day of a month (skips weekends)."""
    candidate = month_start
    # Shift forward if weekend
    while candidate.weekday() >= 5:  # 5=Sat,6=Sun
        candidate += dt.timedelta(days=1)
    return candidate


def ric_to_yf(ric: str) -> str:
    """Convert an Eikon RIC to a yfinance symbol when possible."""
    # Handle Berkshire class symbols like BRK.B -> BRK-B
    base = ric
    if "." in ric:
        root, suffix = ric.split(".", maxsplit=1)
        # For US exchanges (.O, .N), drop suffix
        if suffix in {"O", "N"}:
            base = root
        else:
            # Keep suffix for international symbols (e.g., VOD.L)
            base = f"{root}.{suffix}" if suffix else root
    if "." in base:
        # yfinance expects dash for class shares: BRK.B -> BRK-B
        base = base.replace(".", "-")
    return base


def ensure_list(value: Any, field_name: str) -> List[Any]:
    """Ensure the provided value is a list."""
    if not isinstance(value, list):
        raise ConfigError(f"Config field '{field_name}' must be a list")
    return value


def round_to_increment(price: float, increment: float) -> float:
    """Round a price to the nearest increment (e.g., $5 strikes)."""
    if increment <= 0:
        raise ValueError("Increment must be positive")
    return round(price / increment) * increment
