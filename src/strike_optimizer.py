"""Strike window optimization based on unified volume signals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import pandas as pd


@dataclass
class OptimizationResult:
    strikes: List[float]
    nan_percent: float
    iterations: int


class StrikeOptimizer:
    """Optimize a unified strike window using volume to reduce NaNs."""

    def __init__(self, max_nan_percent: float, max_iterations: int, strike_increment: float):
        self.max_nan_percent = max_nan_percent
        self.max_iterations = max_iterations
        self.strike_increment = strike_increment

    def _nan_percent(self, row: pd.Series, data_cols: List[str]) -> float:
        total = len(data_cols)
        missing = row[data_cols].isna().sum()
        return (missing / total) * 100 if total else 0.0

    def _volume_split(self, df: pd.DataFrame, atm: float, vol_cols: List[str]) -> Tuple[float, float]:
        """Compute ITM vs OTM volume using combined calls and puts for both maturities."""
        # ITM definition: calls strike < atm, puts strike > atm
        # OTM definition: calls strike > atm, puts strike < atm
        vol_itm = 0.0
        vol_otm = 0.0
        for _, row in df.iterrows():
            strike = row.get("strike")
            vol_sum = sum(v for v in (row.get(c) for c in vol_cols) if pd.notna(v))
            if strike is None:
                continue
            if strike < atm:
                vol_itm += vol_sum  # calls ITM, puts OTM
            elif strike > atm:
                vol_otm += vol_sum  # calls OTM, puts ITM
            else:
                # ATM contributes to both sides equally
                vol_itm += vol_sum / 2
                vol_otm += vol_sum / 2
        return vol_itm, vol_otm

    def optimize(self, base_strikes: List[float], atm: float, data_fetch_fn, data_cols: List[str], vol_cols: List[str]) -> OptimizationResult:
        """Iteratively adjust strikes using volume direction until NaN threshold is met."""
        strikes = sorted(base_strikes)
        for iteration in range(self.max_iterations + 1):
            df = data_fetch_fn(strikes)
            if df.empty:
                return OptimizationResult(strikes=strikes, nan_percent=100.0, iterations=iteration)

            nan_percents = df.apply(lambda r: self._nan_percent(r, data_cols), axis=1)
            worst_nan = float(nan_percents.max()) if not nan_percents.empty else 0.0
            if worst_nan <= self.max_nan_percent:
                return OptimizationResult(strikes=strikes, nan_percent=worst_nan, iterations=iteration)

            # Need to adjust window based on volume
            vol_itm, vol_otm = self._volume_split(df, atm, vol_cols)
            if vol_itm == vol_otm:
                # No signal; expand symmetrically by one increment on both sides
                min_s, max_s = min(strikes), max(strikes)
                strikes = sorted(set(strikes + [min_s - self.strike_increment, max_s + self.strike_increment]))
            elif vol_otm > vol_itm:
                # Shift window up: drop lowest, add one above highest
                min_s, max_s = min(strikes), max(strikes)
                strikes = sorted(set([s for s in strikes if s != min_s] + [max_s + self.strike_increment]))
            else:
                # Shift window down: drop highest, add one below lowest
                min_s, max_s = min(strikes), max(strikes)
                strikes = sorted(set([s for s in strikes if s != max_s] + [min_s - self.strike_increment]))

        # If max iterations reached without meeting threshold
        df = data_fetch_fn(strikes)
        nan_percents = df.apply(lambda r: self._nan_percent(r, data_cols), axis=1)
        worst_nan = float(nan_percents.max()) if not nan_percents.empty else 100.0
        return OptimizationResult(strikes=strikes, nan_percent=worst_nan, iterations=self.max_iterations)


__all__ = ["StrikeOptimizer", "OptimizationResult"]
