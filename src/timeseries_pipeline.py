"""
Time-series options pipeline - fetches daily option data from ~60 trading days 
before maturity until expiration for specified expiry dates.

Uses the expired option RIC format: {base_ric}^{exp_month_code}{year}
For example: AAPLC152418000.U^C24 for a March 2024 expired call option.
"""

from __future__ import annotations

import datetime as dt
import time
import warnings
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Suppress pandas FutureWarning from lseg.data
warnings.filterwarnings('ignore', category=FutureWarning, module='lseg.data')
pd.set_option('future.no_silent_downcasting', True)

import lseg.data as ld

from .stock_price import fetch_close_price
from .utils import (
    ensure_list,
    load_config,
    round_to_increment,
)


# Expiration month codes for options
EXP_MONTH_CODES = {
    1: 'A', 2: 'B', 3: 'C', 4: 'D', 5: 'E', 6: 'F',
    7: 'G', 8: 'H', 9: 'I', 10: 'J', 11: 'K', 12: 'L'
}

# Month codes in RIC: Calls use A-L, Puts use M-X
CALL_MONTH_CODES = {
    1: 'A', 2: 'B', 3: 'C', 4: 'D', 5: 'E', 6: 'F',
    7: 'G', 8: 'H', 9: 'I', 10: 'J', 11: 'K', 12: 'L'
}
PUT_MONTH_CODES = {
    1: 'M', 2: 'N', 3: 'O', 4: 'P', 5: 'Q', 6: 'R',
    7: 'S', 8: 'T', 9: 'U', 10: 'V', 11: 'W', 12: 'X'
}

# For strikes > 999.999, use lowercase month codes
CALL_MONTH_CODES_BIG = {k: v.lower() for k, v in CALL_MONTH_CODES.items()}
PUT_MONTH_CODES_BIG = {k: v.lower() for k, v in PUT_MONTH_CODES.items()}


def get_strike_string(strike: float) -> str:
    """Convert strike price to RIC format string."""
    if isinstance(strike, float):
        int_part = int(strike)
        dec_str = str(strike).split('.')[1] if '.' in str(strike) else '00'
        dec_part = dec_str[:2].ljust(2, '0')
    else:
        int_part = int(strike)
        dec_part = '00'

    if int_part < 10:
        return f'00{int_part}{dec_part}'
    elif int_part < 100:
        return f'0{int_part}{dec_part}'
    elif int_part < 1000:
        return f'{int_part}{dec_part}'
    elif int_part < 10000:
        return f'{int_part}0'
    elif int_part < 20000:
        return f'A{str(int_part)[-4:]}'
    elif int_part < 30000:
        return f'B{str(int_part)[-4:]}'
    elif int_part < 40000:
        return f'C{str(int_part)[-4:]}'
    elif int_part < 50000:
        return f'D{str(int_part)[-4:]}'
    else:
        return f'{int_part}'


def build_option_ric(
    ticker: str,
    expiry_date: dt.date,
    strike: float,
    is_call: bool,
    is_expired: bool = False,
) -> str:
    """
    Build an OPRA option RIC.
    
    Format: {Ticker}{MonthCode}{Day:02d}{Year:02d}{Strike}.U[^{ExpCode}{Year}]
    
    For expired options, append: ^{exp_month_code}{year_2digit}
    """
    # Get ticker root (remove exchange suffix)
    if '.' in ticker:
        asset_name = ticker.split('.')[0]
    else:
        asset_name = ticker
    
    # Get month code based on call/put and strike size
    if is_call:
        if strike > 999.999:
            month_code = CALL_MONTH_CODES_BIG[expiry_date.month]
        else:
            month_code = CALL_MONTH_CODES[expiry_date.month]
    else:
        if strike > 999.999:
            month_code = PUT_MONTH_CODES_BIG[expiry_date.month]
        else:
            month_code = PUT_MONTH_CODES[expiry_date.month]
    
    # Format strike
    strike_str = get_strike_string(strike)
    
    # Build base RIC
    day_str = f'{expiry_date.day:02d}'
    year_str = str(expiry_date.year)[-2:]
    base_ric = f'{asset_name}{month_code}{day_str}{year_str}{strike_str}.U'
    
    # Add expiration suffix for expired options
    if is_expired:
        exp_code = EXP_MONTH_CODES[expiry_date.month]
        exp_suffix = f'^{exp_code}{year_str}'
        return base_ric + exp_suffix
    
    return base_ric


def get_trading_days_before(end_date: dt.date, num_days: int) -> dt.date:
    """
    Calculate a start date that is approximately num_days trading days before end_date.
    Accounts for weekends (adds ~40% buffer for weekends).
    """
    # Rough estimate: 5 trading days per week, so multiply by 7/5 = 1.4
    calendar_days = int(num_days * 1.5)  # Add buffer for weekends and holidays
    start = end_date - timedelta(days=calendar_days)
    
    # Make sure we don't start on a weekend
    while start.weekday() >= 5:
        start -= timedelta(days=1)
    
    return start


class TimeSeriesOptionsPipeline:
    """Pipeline for fetching time-series options data leading up to expiration."""

    def __init__(
        self,
        lookback_trading_days: int,
        strikes_around_atm: int,
        strike_increment: float,
        max_nan_percent: float,
        volume_fields: List[str],
    ):
        self.lookback_trading_days = lookback_trading_days
        self.strikes_around_atm = strikes_around_atm
        self.strike_increment = strike_increment
        self.max_nan_percent = max_nan_percent
        self.volume_fields = volume_fields
        self._session_open = False

    def _ensure_session(self):
        if not self._session_open:
            ld.open_session()
            self._session_open = True

    def _close_session(self):
        if self._session_open:
            try:
                ld.close_session()
            except:
                pass
            self._session_open = False

    def _generate_strikes(self, atm_price: float) -> List[float]:
        """Generate strikes at $5 increments around ATM."""
        atm = round_to_increment(atm_price, self.strike_increment)
        strikes = [
            atm + self.strike_increment * k
            for k in range(-self.strikes_around_atm, self.strikes_around_atm + 1)
        ]
        return sorted(strikes)

    def _fetch_underlying_history(
        self,
        ticker: str,
        start_date: dt.date,
        end_date: dt.date,
    ) -> Dict[dt.date, float]:
        """Fetch historical underlying prices and return as date->price dict."""
        self._ensure_session()
        
        try:
            result = ld.get_history(
                universe=[ticker],
                fields=['TRDPRC_1'],
                start=start_date.strftime('%Y-%m-%d'),
                end=end_date.strftime('%Y-%m-%d'),
                interval='1D'
            )
            
            if result is None or result.empty:
                return {}
            
            prices = {}
            for idx in result.index:
                date_key = idx.date() if hasattr(idx, 'date') else idx
                # Handle both single column and multi-column cases
                if isinstance(result.columns, pd.MultiIndex):
                    val = result.loc[idx, (ticker, 'TRDPRC_1')]
                else:
                    val = result.loc[idx, 'TRDPRC_1'] if 'TRDPRC_1' in result.columns else result.iloc[result.index.get_loc(idx), 0]
                
                if not pd.isna(val):
                    prices[date_key] = float(val)
            
            return prices
        except Exception as e:
            print(f"    Warning: Failed to fetch underlying prices: {str(e)[:80]}")
            return {}

    def _fetch_option_history(
        self,
        rics: List[str],
        start_date: dt.date,
        end_date: dt.date,
    ) -> pd.DataFrame:
        """Fetch historical data for option RICs."""
        self._ensure_session()
        
        if not rics:
            return pd.DataFrame()
        
        fields = ['BID', 'ASK', 'TRDPRC_1', 'IMP_VOLT', 'DELTA', 'GAMMA', 'VEGA', 'THETA'] + self.volume_fields
        
        # Retry with backoff
        max_retries = 3
        delay = 2.0
        for attempt in range(max_retries):
            try:
                result = ld.get_history(
                    universe=rics,
                    fields=fields,
                    start=start_date.strftime('%Y-%m-%d'),
                    end=end_date.strftime('%Y-%m-%d'),
                    interval='1D'
                )
                return result if result is not None else pd.DataFrame()
            except Exception as e:
                if '429' in str(e) and attempt < max_retries - 1:
                    print(f"    Rate limited, waiting {delay}s...")
                    time.sleep(delay)
                    delay *= 1.5
                elif 'No data' in str(e) or 'not found' in str(e).lower():
                    return pd.DataFrame()
                else:
                    if attempt == max_retries - 1:
                        print(f"    Warning: Failed to fetch data: {str(e)[:80]}")
                    return pd.DataFrame()
        
        return pd.DataFrame()

    def _extract_timeseries(
        self,
        history_df: pd.DataFrame,
        ric: str,
    ) -> pd.DataFrame:
        """Extract time series data for a single RIC from the history DataFrame."""
        if history_df.empty:
            return pd.DataFrame()
        
        try:
            if isinstance(history_df.columns, pd.MultiIndex):
                # MultiIndex columns (RIC, Field)
                if ric not in history_df.columns.get_level_values(0):
                    return pd.DataFrame()
                ric_data = history_df[ric].copy()
            else:
                # Single RIC case - columns are just field names
                ric_data = history_df.copy()
            
            return ric_data
        except Exception as e:
            print(f"    Warning extracting {ric}: {e}")
            return pd.DataFrame()

    def _build_row(
        self,
        date: dt.date,
        strike: float,
        ticker: str,
        expiry_date: dt.date,
        underlying_price: Optional[float],
        call_data: Optional[pd.Series],
        put_data: Optional[pd.Series],
    ) -> Dict:
        """Build a single row with call and put data for one date/strike."""
        dte = (expiry_date - date).days
        
        row = {
            'ticker': ticker,
            'date': date,
            'expiry': expiry_date,
            'dte': dte,
            'strike': strike,
            'underlying_close': underlying_price,
        }

        def extract_values(data: Optional[pd.Series], prefix: str):
            if data is None or data.empty:
                row[f'{prefix}_close'] = None
                row[f'{prefix}_bid'] = None
                row[f'{prefix}_ask'] = None
                row[f'{prefix}_iv'] = None
                row[f'{prefix}_delta'] = None
                row[f'{prefix}_gamma'] = None
                row[f'{prefix}_vega'] = None
                row[f'{prefix}_theta'] = None
                row[f'{prefix}_volume'] = None
                return
            
            # Close price (prefer TRDPRC_1, fallback to mid of BID/ASK)
            close = data.get('TRDPRC_1')
            if pd.isna(close):
                bid = data.get('BID')
                ask = data.get('ASK')
                if not pd.isna(bid) and not pd.isna(ask):
                    close = (bid + ask) / 2
            row[f'{prefix}_close'] = close if not pd.isna(close) else None
            
            row[f'{prefix}_bid'] = data.get('BID') if not pd.isna(data.get('BID')) else None
            row[f'{prefix}_ask'] = data.get('ASK') if not pd.isna(data.get('ASK')) else None
            row[f'{prefix}_iv'] = data.get('IMP_VOLT') if not pd.isna(data.get('IMP_VOLT')) else None
            row[f'{prefix}_delta'] = data.get('DELTA') if not pd.isna(data.get('DELTA')) else None
            row[f'{prefix}_gamma'] = data.get('GAMMA') if not pd.isna(data.get('GAMMA')) else None
            row[f'{prefix}_vega'] = data.get('VEGA') if not pd.isna(data.get('VEGA')) else None
            row[f'{prefix}_theta'] = data.get('THETA') if not pd.isna(data.get('THETA')) else None
            
            # Volume with fallback chain
            vol = None
            for vf in self.volume_fields:
                val = data.get(vf)
                if val is not None and not pd.isna(val):
                    vol = val
                    break
            row[f'{prefix}_volume'] = vol

        extract_values(call_data, 'call')
        extract_values(put_data, 'put')

        return row

    def _calculate_nan_percent(self, row: Dict) -> float:
        """Calculate the percentage of NaN values in data columns."""
        data_cols = [
            'call_close', 'call_bid', 'call_ask', 'call_iv', 'call_delta', 
            'call_gamma', 'call_vega', 'call_theta', 'call_volume',
            'put_close', 'put_bid', 'put_ask', 'put_iv', 'put_delta', 
            'put_gamma', 'put_vega', 'put_theta', 'put_volume',
        ]
        total = len(data_cols)
        missing = sum(1 for c in data_cols if row.get(c) is None or pd.isna(row.get(c)))
        return (missing / total) * 100 if total else 0.0

    def process_ticker_expiry(
        self,
        ticker: str,
        expiry_date: dt.date,
    ) -> Optional[pd.DataFrame]:
        """Process a single ticker/expiry combination, fetching daily data."""
        print(f"Processing {ticker} for expiry {expiry_date}...")

        # Calculate start date (~60 trading days before expiry)
        start_date = get_trading_days_before(expiry_date, self.lookback_trading_days)
        print(f"  Date range: {start_date} to {expiry_date}")

        # Get stock price at start of period to determine ATM strikes
        try:
            stock_price = fetch_close_price(ticker, start_date)
        except Exception as e:
            print(f"  Failed to fetch stock price: {e}")
            return None

        atm = round_to_increment(stock_price, self.strike_increment)
        print(f"  Stock price at start: ${stock_price:.2f}, ATM: ${atm:.2f}")

        # Determine if options are expired (relative to today)
        today = dt.date.today()
        is_expired = expiry_date < today

        # Generate strikes
        strikes = self._generate_strikes(stock_price)
        print(f"  Strikes: {strikes}")

        # Build RICs for all strikes
        call_rics = {}
        put_rics = {}
        
        for strike in strikes:
            call_ric = build_option_ric(ticker, expiry_date, strike, is_call=True, is_expired=is_expired)
            put_ric = build_option_ric(ticker, expiry_date, strike, is_call=False, is_expired=is_expired)
            call_rics[strike] = call_ric
            put_rics[strike] = put_ric

        print(f"  Sample RICs: {call_rics[strikes[0]]}, {put_rics[strikes[0]]}")

        # Fetch underlying price history
        print(f"  Fetching underlying prices...")
        underlying_prices = self._fetch_underlying_history(ticker, start_date, expiry_date)
        print(f"  Got {len(underlying_prices)} underlying price points")

        # Fetch historical data for all RICs
        all_call_rics = list(call_rics.values())
        all_put_rics = list(put_rics.values())

        print(f"  Fetching call data...")
        hist_calls = self._fetch_option_history(all_call_rics, start_date, expiry_date)
        print(f"  Fetching put data...")
        hist_puts = self._fetch_option_history(all_put_rics, start_date, expiry_date)

        if hist_calls.empty and hist_puts.empty:
            print(f"  No data retrieved")
            return None

        # Extract time series for each strike
        call_series = {}
        put_series = {}
        
        for strike in strikes:
            call_series[strike] = self._extract_timeseries(hist_calls, call_rics[strike])
            put_series[strike] = self._extract_timeseries(hist_puts, put_rics[strike])

        # Get union of all available dates
        all_dates = set()
        for df in list(call_series.values()) + list(put_series.values()):
            if not df.empty:
                for idx in df.index:
                    if hasattr(idx, 'date'):
                        all_dates.add(idx.date())
                    else:
                        all_dates.add(idx)
        
        all_dates = sorted(all_dates)
        print(f"  Found {len(all_dates)} trading days")

        # Build output rows (one per date/strike combination)
        rows = []
        for date in all_dates:
            for strike in strikes:
                # Get call data for this date
                call_data = None
                call_df = call_series[strike]
                if not call_df.empty:
                    try:
                        if hasattr(call_df.index, 'date'):
                            matching = [i for i in call_df.index if (i.date() if hasattr(i, 'date') else i) == date]
                            if matching:
                                call_data = call_df.loc[matching[0]]
                        elif date in call_df.index:
                            call_data = call_df.loc[date]
                    except:
                        pass
                
                # Get put data for this date
                put_data = None
                put_df = put_series[strike]
                if not put_df.empty:
                    try:
                        if hasattr(put_df.index, 'date'):
                            matching = [i for i in put_df.index if (i.date() if hasattr(i, 'date') else i) == date]
                            if matching:
                                put_data = put_df.loc[matching[0]]
                        elif date in put_df.index:
                            put_data = put_df.loc[date]
                    except:
                        pass
                
                row = self._build_row(
                    date=date,
                    strike=strike,
                    ticker=ticker,
                    expiry_date=expiry_date,
                    underlying_price=underlying_prices.get(date),
                    call_data=call_data,
                    put_data=put_data,
                )
                row['nan_percent'] = self._calculate_nan_percent(row)
                rows.append(row)

        result_df = pd.DataFrame(rows)
        
        # Log data quality
        if not result_df.empty:
            avg_nan = result_df['nan_percent'].mean()
            print(f"  Retrieved {len(result_df)} rows ({len(all_dates)} days x {len(strikes)} strikes), avg NaN%: {avg_nan:.1f}%")
        else:
            print(f"  No data retrieved")

        return result_df


def load_existing_data(output_dir: Path, filename: str) -> Tuple[pd.DataFrame, set]:
    """
    Load existing data from output file and return set of (ticker, expiry) pairs already fetched.
    
    Returns:
        Tuple of (existing_df, existing_pairs) where existing_pairs is a set of (ticker, expiry_date) tuples
    """
    output_path = output_dir / filename
    
    if not output_path.exists():
        return pd.DataFrame(), set()
    
    try:
        existing_df = pd.read_csv(output_path)
        
        if existing_df.empty or 'ticker' not in existing_df.columns or 'expiry' not in existing_df.columns:
            return pd.DataFrame(), set()
        
        # Parse expiry column as date
        existing_df['expiry'] = pd.to_datetime(existing_df['expiry']).dt.date
        
        # Extract unique (ticker, expiry) pairs
        existing_pairs = set(
            zip(existing_df['ticker'].values, existing_df['expiry'].values)
        )
        
        print(f"Found existing data with {len(existing_pairs)} ticker/expiry combinations")
        return existing_df, existing_pairs
        
    except Exception as e:
        print(f"Warning: Could not load existing data: {e}")
        return pd.DataFrame(), set()


def append_to_output(df: pd.DataFrame, output_dir: Path, filename: str) -> None:
    """Append DataFrame to existing CSV file, or create if doesn't exist."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    
    if path.exists():
        # Append without header
        df.to_csv(path, mode='a', header=False, index=False)
    else:
        # Create new file with header
        df.to_csv(path, index=False)


def run_timeseries_pipeline(config_path: Path, skip_existing: bool = True) -> pd.DataFrame:
    """
    Run the time-series options pipeline from config.
    
    Args:
        config_path: Path to config file
        skip_existing: If True, skip fetching data for ticker/maturity combinations that already exist
    
    Data is appended to the output file immediately after each ticker/expiry is processed,
    so progress is not lost if the process is interrupted.
    """
    cfg = load_config(config_path)
    tickers = ensure_list(cfg.get("tickers"), "tickers")
    maturity_dates = ensure_list(cfg.get("maturity_dates"), "maturity_dates")
    settings = cfg.get("settings", {})
    output_cfg = cfg.get("output", {})
    
    output_dir = Path(output_cfg.get("directory", "data/output"))
    filename = output_cfg.get("filename", "options_timeseries.csv")

    pipeline = TimeSeriesOptionsPipeline(
        lookback_trading_days=settings.get("lookback_trading_days", 60),
        strikes_around_atm=settings.get("strikes_around_atm", 5),
        strike_increment=settings.get("strike_increment", 5),
        max_nan_percent=settings.get("max_nan_percent", 3),
        volume_fields=settings.get("volume_fields", ["ACVOL_UNS", "TRDVOL_1", "NUM_MOVES"]),
    )

    # Load existing data if skip_existing is enabled
    existing_pairs = set()
    if skip_existing:
        _, existing_pairs = load_existing_data(output_dir, filename)

    skipped_count = 0
    fetched_count = 0
    total_rows = 0

    try:
        for ticker in tickers:
            for expiry_input in maturity_dates:
                # Parse expiry date - handle both string and datetime.date
                try:
                    if isinstance(expiry_input, dt.date):
                        expiry_date = expiry_input
                    elif isinstance(expiry_input, str):
                        expiry_date = dt.datetime.strptime(expiry_input, '%Y-%m-%d').date()
                    else:
                        print(f"Invalid date format: {expiry_input}")
                        continue
                except ValueError:
                    print(f"Invalid date format: {expiry_input}, expected YYYY-MM-DD")
                    continue

                # Skip if data already exists for this ticker/expiry
                if skip_existing and (ticker, expiry_date) in existing_pairs:
                    print(f"Skipping {ticker} {expiry_date} - data already exists")
                    skipped_count += 1
                    continue

                try:
                    result = pipeline.process_ticker_expiry(ticker, expiry_date)
                    if result is not None and not result.empty:
                        # Append immediately to file so data is not lost on interruption
                        append_to_output(result, output_dir, filename)
                        fetched_count += 1
                        total_rows += len(result)
                        print(f"  -> Appended {len(result)} rows to {filename}")
                except Exception as e:
                    print(f"Error processing {ticker} {expiry_date}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
    finally:
        pipeline._close_session()

    # Summary
    print(f"\n{'='*50}")
    print(f"Pipeline complete:")
    print(f"  - Fetched: {fetched_count} ticker/expiry combinations ({total_rows} rows)")
    if skipped_count > 0:
        print(f"  - Skipped: {skipped_count} ticker/expiry combinations (data already exists)")
    print(f"  - Output: {output_dir / filename}")
    print(f"{'='*50}")

    # Load and return the complete dataset
    output_path = output_dir / filename
    if output_path.exists():
        return pd.read_csv(output_path)
    return pd.DataFrame()


def save_output(df: pd.DataFrame, output_dir: Path, filename: str) -> Path:
    """Save DataFrame to CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    df.to_csv(path, index=False)
    return path


__all__ = ["run_timeseries_pipeline", "save_output", "TimeSeriesOptionsPipeline"]
