"""Data retrieval for paired 30d/45d maturities with volume fallbacks."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import pandas as pd

from .eikon_client import EikonClient


@dataclass
class FetchConfig:
    maturity_targets: List[int]
    volume_fields: List[str]


@dataclass
class PairData:
    df: pd.DataFrame


class OptionDataFetcher:
    """Fetch option snapshots for given strikes and expiries using chain filtering."""

    def __init__(self, client: EikonClient, volume_fields: Sequence[str]):
        self.client = client
        self.volume_fields = list(volume_fields)

    @staticmethod
    def _filter_chain(chain: pd.DataFrame, expiry: dt.date, strikes: Sequence[float], put_call: str) -> pd.DataFrame:
        mask = (
            (chain["expiry"] == expiry)
            & (chain["strike"].isin(strikes))
            & (chain["put_call"].str.upper() == put_call.upper())
        )
        return chain.loc[mask]

    def _fetch_slice(self, rics: List[str]) -> pd.DataFrame:
        fields = [
            "CF_CLOSE",
            "IMP_VOLT",
            "DELTA",
            "GAMMA",
            "VEGA",
        ] + self.volume_fields
        return self.client.get_data_batched(universe=rics, fields=fields)

    def fetch_pair(self, chain: pd.DataFrame, strikes: List[float], start_date: dt.date, exp_30: dt.date, exp_45: dt.date, atm: float) -> pd.DataFrame:
        """Fetch both maturities for calls and puts across unified strikes."""
        rows: List[Dict] = []

        # Gather RICs for each maturity and type
        slices = {
            "call_30": self._filter_chain(chain, exp_30, strikes, "CALL"),
            "put_30": self._filter_chain(chain, exp_30, strikes, "PUT"),
            "call_45": self._filter_chain(chain, exp_45, strikes, "CALL"),
            "put_45": self._filter_chain(chain, exp_45, strikes, "PUT"),
        }

        # Fetch data for all slices
        fetched: Dict[str, pd.DataFrame] = {}
        for key, df_slice in slices.items():
            rics = df_slice["ric"].tolist() if not df_slice.empty else []
            fetched[key] = self._fetch_slice(rics) if rics else pd.DataFrame()

        volume_cols = ["call_30_volume", "put_30_volume", "call_45_volume", "put_45_volume"]

        for strike in strikes:
            row: Dict[str, Optional[float]] = {
                "ticker": None,
                "start_date": start_date,
                "stock_price": None,
                "strike": strike,
                "exp_30d": exp_30,
                "exp_45d": exp_45,
                "dte_30d": (exp_30 - start_date).days,
                "dte_45d": (exp_45 - start_date).days,
            }
            # For each quadrant, pick matching instrument
            for label, key in [
                ("call_30", "call_30"),
                ("put_30", "put_30"),
                ("call_45", "call_45"),
                ("put_45", "put_45"),
            ]:
                df_slice = slices[key]
                df_data = fetched[key]
                if df_slice.empty or df_data.empty:
                    # leave NaNs
                    row[f"{label}_close"] = None
                    row[f"{label}_iv"] = None
                    row[f"{label}_delta"] = None
                    row[f"{label}_gamma"] = None
                    row[f"{label}_vega"] = None
                    row[f"{label}_volume"] = None
                    continue
                # Find matching RIC for strike (there should be one)
                match = df_slice[df_slice["strike"] == strike]
                if match.empty:
                    row[f"{label}_close"] = None
                    row[f"{label}_iv"] = None
                    row[f"{label}_delta"] = None
                    row[f"{label}_gamma"] = None
                    row[f"{label}_vega"] = None
                    row[f"{label}_volume"] = None
                    continue
                ric = match.iloc[0]["ric"]
                row["ticker"] = row["ticker"] or match.iloc[0].get("ric")  # keeps RIC as identifier
                data_row = df_data[df_data["Instrument"] == ric]
                if data_row.empty:
                    row[f"{label}_close"] = None
                    row[f"{label}_iv"] = None
                    row[f"{label}_delta"] = None
                    row[f"{label}_gamma"] = None
                    row[f"{label}_vega"] = None
                    row[f"{label}_volume"] = None
                    continue
                dr = data_row.iloc[0]
                row[f"{label}_close"] = dr.get("CF_CLOSE")
                row[f"{label}_iv"] = dr.get("IMP_VOLT")
                row[f"{label}_delta"] = dr.get("DELTA")
                row[f"{label}_gamma"] = dr.get("GAMMA")
                row[f"{label}_vega"] = dr.get("VEGA")
                # Volume fallback chain
                vol_val = None
                for vf in self.volume_fields:
                    val = dr.get(vf)
                    if pd.notna(val):
                        vol_val = val
                        break
                row[f"{label}_volume"] = vol_val
            rows.append(row)

        return pd.DataFrame(rows)


__all__ = ["OptionDataFetcher", "FetchConfig", "PairData"]
