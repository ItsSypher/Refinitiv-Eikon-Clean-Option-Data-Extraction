"""Option chain retrieval and expiry/strike selection helpers."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, TYPE_CHECKING

import pandas as pd

from .utils import round_to_increment

if TYPE_CHECKING:
    from .eikon_client import EikonClient


@dataclass
class ExpiryChoice:
    target_days: int
    actual_expiry: Optional[dt.date]
    dte: Optional[int]


class OptionChainService:
    """Service to fetch option chains and choose expiries near target maturities."""

    def __init__(self, client: "EikonClient", maturity_tolerance: int = 7) -> None:
        self.client = client
        self.maturity_tolerance = maturity_tolerance

    def fetch_chain(self, ticker: str) -> pd.DataFrame:
        """Retrieve the option chain for a ticker using discovery search.

        Returns a DataFrame with columns: RIC, ExpiryDate, StrikePrice, CallPutOption
        """
        import time
        import lseg.data as ld

        # Ensure session is open
        self.client.open()

        # Retry with backoff for rate limits
        resp = None
        max_retries = 5
        delay = 2.0
        for attempt in range(max_retries):
            try:
                resp = ld.discovery.search(
                    query=ticker,
                    filter="SearchAllCategory eq 'Options'",
                    select="RIC,ExpiryDate,StrikePrice,CallPutOption",
                )
                break
            except Exception as e:
                if "429" in str(e) and attempt < max_retries - 1:
                    print(f"Rate limited, waiting {delay}s before retry ({attempt + 1}/{max_retries})...")
                    time.sleep(delay)
                    delay *= 1.5
                else:
                    raise

        if resp is None or resp.empty:
            return pd.DataFrame(columns=["RIC", "ExpiryDate", "StrikePrice", "CallPutOption"])
        # Normalize column names
        df = resp.rename(
            columns={
                "RIC": "ric",
                "ExpiryDate": "expiry",
                "StrikePrice": "strike",
                "CallPutOption": "put_call",
            }
        )
        # Ensure date type
        if "expiry" in df:
            df["expiry"] = pd.to_datetime(df["expiry"]).dt.date
        return df

    def _choose_nearest_expiry(self, expiries: Sequence[dt.date], start_date: dt.date, target_days: int) -> Tuple[Optional[dt.date], Optional[int]]:
        if not expiries:
            return None, None
        target = start_date + dt.timedelta(days=target_days)
        best = None
        best_abs = None
        for exp in expiries:
            delta = (exp - start_date).days
            abs_delta = abs(delta - target_days)
            if best is None or abs_delta < best_abs:
                best = exp
                best_abs = abs_delta
        if best is None:
            return None, None
        dte = (best - start_date).days
        if abs(dte - target_days) > self.maturity_tolerance:
            return None, None
        return best, dte

    def select_expiries(self, chain: pd.DataFrame, start_date: dt.date, targets: Sequence[int]) -> List[ExpiryChoice]:
        expiries = sorted({d for d in chain.get("expiry", []) if pd.notna(d)})
        choices: List[ExpiryChoice] = []
        for t in targets:
            exp, dte = self._choose_nearest_expiry(expiries, start_date, t)
            choices.append(ExpiryChoice(target_days=t, actual_expiry=exp, dte=dte))
        return choices

    def strikes_at_increment(self, chain: pd.DataFrame, increment: float, around_price: float, strikes_around: int) -> List[float]:
        """Return strikes at the given increment centered on rounded ATM, limited to strikes available in chain."""
        atm = round_to_increment(around_price, increment)
        desired = [atm + increment * k for k in range(-strikes_around, strikes_around + 1)]
        available = set(chain.get("strike", []))
        strikes = [s for s in desired if s in available]
        # If not enough strikes due to availability, extend outward until we have at least the desired count when possible
        if len(strikes) < len(desired):
            missing = len(desired) - len(strikes)
            extra = sorted(available)
            for s in extra:
                if s not in strikes and s % increment == 0:
                    strikes.append(s)
                if len(strikes) >= len(desired):
                    break
        return sorted(set(strikes))


__all__ = ["OptionChainService", "ExpiryChoice"]
