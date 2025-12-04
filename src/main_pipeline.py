"""Main orchestration for paired 30d/45d options retrieval with unified strike window."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import List

import pandas as pd

from .data_fetcher import OptionDataFetcher
from .eikon_client import EikonClient, EikonConfig
from .option_chain import OptionChainService
from .stock_price import fetch_close_price
from .strike_optimizer import StrikeOptimizer
from .utils import ConfigError, ensure_list, first_trading_day, load_config, parse_month_year, round_to_increment


def run_pipeline(config_path: Path) -> pd.DataFrame:
    cfg = load_config(config_path)
    tickers = ensure_list(cfg.get("tickers"), "tickers")
    dates = ensure_list(cfg.get("dates"), "dates")
    settings = cfg.get("settings", {})
    output_cfg = cfg.get("output", {})

    maturity_targets: List[int] = settings.get("maturity_targets", [30, 45])
    maturity_tolerance: int = settings.get("maturity_tolerance", 7)
    strikes_around_atm: int = settings.get("strikes_around_atm", 5)
    strike_increment: float = settings.get("strike_increment", 5)
    max_nan_percent: float = settings.get("max_nan_percent", 3)
    max_iterations: int = settings.get("max_optimization_iterations", 5)
    volume_fields: List[str] = settings.get("volume_fields", ["ACVOL_1", "VOLUME", "TRDVOL_1"])
    app_key_env: str = settings.get("eikon_app_key_env", "EIKON_APP_KEY")

    client = EikonClient(EikonConfig(app_key_env=app_key_env))
    # Open session early so all LSEG calls succeed
    client.open()

    chain_service = OptionChainService(client=client, maturity_tolerance=maturity_tolerance)
    fetcher = OptionDataFetcher(client=client, volume_fields=volume_fields)
    optimizer = StrikeOptimizer(
        max_nan_percent=max_nan_percent,
        max_iterations=max_iterations,
        strike_increment=strike_increment,
    )

    all_rows: List[pd.DataFrame] = []

    for tic in tickers:
        for month in dates:
            month_start = parse_month_year(month)
            start_date = first_trading_day(month_start)
            try:
                stock_px = fetch_close_price(tic, start_date)
            except Exception as exc:  # noqa: BLE001
                print(f"Skipping {tic} {month}: failed to fetch stock price ({exc})")
                continue

            # Get chain
            chain = chain_service.fetch_chain(tic)
            if chain.empty:
                print(f"No option chain for {tic}; skipping {month}")
                continue

            # Select expiries
            expiry_choices = chain_service.select_expiries(chain, start_date, maturity_targets)
            if len(expiry_choices) < 2 or any(ch.actual_expiry is None for ch in expiry_choices):
                print(f"Could not find both expiries for {tic} {month}; skipping")
                continue
            exp_30 = expiry_choices[0].actual_expiry
            exp_45 = expiry_choices[1].actual_expiry
            if exp_30 is None or exp_45 is None:
                continue

            # Initial strike window
            atm = round_to_increment(stock_px, strike_increment)
            strikes = chain_service.strikes_at_increment(
                chain=chain,
                increment=strike_increment,
                around_price=stock_px,
                strikes_around=strikes_around_atm,
            )
            if not strikes:
                print(f"No strikes available for {tic} {month}; skipping")
                continue

            # Optimization loop via callback
            data_cols = [
                "call_30_close",
                "call_30_iv",
                "call_30_delta",
                "call_30_gamma",
                "call_30_vega",
                "call_30_volume",
                "put_30_close",
                "put_30_iv",
                "put_30_delta",
                "put_30_gamma",
                "put_30_vega",
                "put_30_volume",
                "call_45_close",
                "call_45_iv",
                "call_45_delta",
                "call_45_gamma",
                "call_45_vega",
                "call_45_volume",
                "put_45_close",
                "put_45_iv",
                "put_45_delta",
                "put_45_gamma",
                "put_45_vega",
                "put_45_volume",
            ]
            vol_cols = [
                "call_30_volume",
                "put_30_volume",
                "call_45_volume",
                "put_45_volume",
            ]

            def fetch_for_strikes(strike_list: List[float]) -> pd.DataFrame:
                df = fetcher.fetch_pair(
                    chain=chain,
                    strikes=strike_list,
                    start_date=start_date,
                    exp_30=exp_30,
                    exp_45=exp_45,
                    atm=atm,
                )
                # Attach stock and ticker info
                df["ticker"] = tic
                df["stock_price"] = stock_px
                df["start_date"] = start_date
                return df

            opt_result = optimizer.optimize(
                base_strikes=strikes,
                atm=atm,
                data_fetch_fn=fetch_for_strikes,
                data_cols=data_cols,
                vol_cols=vol_cols,
            )

            final_df = fetch_for_strikes(opt_result.strikes)
            final_df["nan_percent"] = opt_result.nan_percent
            final_df["iterations"] = opt_result.iterations
            all_rows.append(final_df)

    if not all_rows:
        return pd.DataFrame()

    return pd.concat(all_rows, ignore_index=True)


def save_output(df: pd.DataFrame, output_dir: Path, filename: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    df.to_csv(path, index=False)
    return path


__all__ = ["run_pipeline", "save_output"]
