"""
Historical options pipeline - fetches paired 30d/60d options data for past dates.

Uses the expired option RIC format: {base_ric}^{exp_month_code}{year}
For example: AAPLC152418000.U^C24 for a March 2024 expired call option.
"""

from __future__ import annotations

import datetime as dt
import time
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import lseg.data as ld

from .stock_price import fetch_close_price
from .utils import (
    ensure_list,
    first_trading_day,
    load_config,
    parse_month_year,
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


def find_monthly_expiry(year: int, month: int) -> dt.date:
    """Find the 3rd Friday of the month (standard monthly option expiry)."""
    # Start with the 1st of the month
    first_day = dt.date(year, month, 1)
    # Find the first Friday
    days_until_friday = (4 - first_day.weekday()) % 7
    first_friday = first_day + timedelta(days=days_until_friday)
    # Third Friday is 14 days later
    third_friday = first_friday + timedelta(days=14)
    return third_friday


def get_next_monthly_expiries(start_date: dt.date, count: int = 4) -> List[dt.date]:
    """
    Get the next N monthly option expiries (3rd Fridays) from start_date.
    """
    expiries = []
    check_date = start_date
    
    while len(expiries) < count:
        expiry = find_monthly_expiry(check_date.year, check_date.month)
        
        # If this month's expiry is in the past, move to next month
        if expiry <= start_date:
            if check_date.month == 12:
                check_date = dt.date(check_date.year + 1, 1, 1)
            else:
                check_date = dt.date(check_date.year, check_date.month + 1, 1)
            continue
        
        expiries.append(expiry)
        # Move to next month
        if check_date.month == 12:
            check_date = dt.date(check_date.year + 1, 1, 1)
        else:
            check_date = dt.date(check_date.year, check_date.month + 1, 1)
    
    return expiries


def get_target_expiry(start_date: dt.date, target_days: int, tolerance: int = 21) -> Optional[dt.date]:
    """
    Find a monthly expiry date close to start_date + target_days.
    Returns the 3rd Friday of the appropriate month.
    
    For 30-day target: returns the next monthly expiry
    For 60-day target: returns the second monthly expiry
    """
    # Get next 4 monthly expiries to choose from
    upcoming_expiries = get_next_monthly_expiries(start_date, count=4)
    
    if not upcoming_expiries:
        return None
    
    target_date = start_date + timedelta(days=target_days)
    
    # Find the best match within tolerance
    candidates = []
    for expiry in upcoming_expiries:
        dte = (expiry - start_date).days
        delta = abs(dte - target_days)
        if delta <= tolerance:
            candidates.append((expiry, dte, delta))
    
    if not candidates:
        # If no exact match, just return the closest expiry
        # This ensures we always get a result for major targets like 30/60
        closest = min(upcoming_expiries, key=lambda e: abs((e - start_date).days - target_days))
        return closest
    
    # Return the closest one to target
    candidates.sort(key=lambda x: x[2])
    return candidates[0][0]


class HistoricalOptionsPipeline:
    """Pipeline for fetching historical paired options data."""

    def __init__(
        self,
        maturity_targets: List[int],
        maturity_tolerance: int,
        strikes_around_atm: int,
        strike_increment: float,
        max_nan_percent: float,
        max_optimization_iterations: int,
        volume_fields: List[str],
    ):
        self.maturity_targets = maturity_targets
        self.maturity_tolerance = maturity_tolerance
        self.strikes_around_atm = strikes_around_atm
        self.strike_increment = strike_increment
        self.max_nan_percent = max_nan_percent
        self.max_optimization_iterations = max_optimization_iterations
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
        
        fields = ['BID', 'ASK', 'TRDPRC_1', 'IMP_VOLT', 'DELTA', 'GAMMA', 'VEGA'] + self.volume_fields
        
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

    def _get_single_day_data(
        self,
        history_df: pd.DataFrame,
        target_date: dt.date,
    ) -> Tuple[Dict[str, Dict], Optional[dt.date]]:
        """Extract single day's data from history DataFrame.
        
        Returns a tuple of (data_dict, actual_date) where actual_date is the
        closest available trading date to target_date.
        """
        result = {}
        actual_date = None
        
        if history_df.empty:
            return result, None
        
        # Helper to find closest date in index
        def find_closest_date(idx, target):
            if hasattr(idx, 'date'):
                dates = [i.date() if hasattr(i, 'date') else i for i in idx]
            else:
                dates = list(idx)
            
            # First try exact match
            if target in dates:
                return target
            
            # Find closest date within a few days
            valid_dates = [d for d in dates if abs((d - target).days) <= 5]
            if valid_dates:
                return min(valid_dates, key=lambda d: abs((d - target).days))
            return None
        
        # Handle MultiIndex columns (RIC, Field)
        if isinstance(history_df.columns, pd.MultiIndex):
            rics = history_df.columns.get_level_values(0).unique()
            for ric in rics:
                ric_data = history_df[ric]
                
                # Find closest available date
                closest = find_closest_date(ric_data.index, target_date)
                if closest is None:
                    continue
                
                if actual_date is None:
                    actual_date = closest
                
                # Get the row
                if hasattr(ric_data.index, 'date'):
                    date_match = [i for i in ric_data.index if (i.date() if hasattr(i, 'date') else i) == closest]
                    if date_match:
                        row = ric_data.loc[date_match[0]]
                    else:
                        continue
                else:
                    row = ric_data.loc[closest]
                
                result[ric] = row.to_dict()
        else:
            # Single RIC case
            closest = find_closest_date(history_df.index, target_date)
            if closest is not None:
                actual_date = closest
                if hasattr(history_df.index, 'date'):
                    date_match = [i for i in history_df.index if (i.date() if hasattr(i, 'date') else i) == closest]
                    if date_match:
                        row = history_df.loc[date_match[0]]
                        ric = history_df.columns[0].split()[0] if ' ' in str(history_df.columns[0]) else 'unknown'
                        result[ric] = row.to_dict()
                else:
                    row = history_df.loc[closest]
                    ric = history_df.columns[0].split()[0] if ' ' in str(history_df.columns[0]) else 'unknown'
                    result[ric] = row.to_dict()
        
        return result, actual_date

    def _build_paired_row(
        self,
        strike: float,
        ticker: str,
        start_date: dt.date,
        stock_price: float,
        exp_30: dt.date,
        exp_60: dt.date,
        data_30_call: Optional[Dict],
        data_30_put: Optional[Dict],
        data_60_call: Optional[Dict],
        data_60_put: Optional[Dict],
    ) -> Dict:
        """Build a single row with paired 30d/60d data for a strike."""
        row = {
            'ticker': ticker,
            'start_date': start_date,
            'stock_price': stock_price,
            'strike': strike,
            'exp_30d': exp_30,
            'exp_60d': exp_60,
            'dte_30d': (exp_30 - start_date).days,
            'dte_60d': (exp_60 - start_date).days,
        }

        def extract_values(data: Optional[Dict], prefix: str):
            if data is None:
                row[f'{prefix}_close'] = None
                row[f'{prefix}_iv'] = None
                row[f'{prefix}_delta'] = None
                row[f'{prefix}_gamma'] = None
                row[f'{prefix}_vega'] = None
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
            
            row[f'{prefix}_iv'] = data.get('IMP_VOLT') if not pd.isna(data.get('IMP_VOLT')) else None
            row[f'{prefix}_delta'] = data.get('DELTA') if not pd.isna(data.get('DELTA')) else None
            row[f'{prefix}_gamma'] = data.get('GAMMA') if not pd.isna(data.get('GAMMA')) else None
            row[f'{prefix}_vega'] = data.get('VEGA') if not pd.isna(data.get('VEGA')) else None
            
            # Volume with fallback chain
            vol = None
            for vf in self.volume_fields:
                val = data.get(vf)
                if val is not None and not pd.isna(val):
                    vol = val
                    break
            row[f'{prefix}_volume'] = vol

        extract_values(data_30_call, 'call_30d')
        extract_values(data_30_put, 'put_30d')
        extract_values(data_60_call, 'call_60d')
        extract_values(data_60_put, 'put_60d')

        return row

    def _calculate_nan_percent(self, row: Dict) -> float:
        """Calculate the percentage of NaN values in data columns."""
        data_cols = [
            'call_30d_close', 'call_30d_iv', 'call_30d_delta', 'call_30d_gamma', 'call_30d_vega', 'call_30d_volume',
            'put_30d_close', 'put_30d_iv', 'put_30d_delta', 'put_30d_gamma', 'put_30d_vega', 'put_30d_volume',
            'call_60d_close', 'call_60d_iv', 'call_60d_delta', 'call_60d_gamma', 'call_60d_vega', 'call_60d_volume',
            'put_60d_close', 'put_60d_iv', 'put_60d_delta', 'put_60d_gamma', 'put_60d_vega', 'put_60d_volume',
        ]
        total = len(data_cols)
        missing = sum(1 for c in data_cols if row.get(c) is None or pd.isna(row.get(c)))
        return (missing / total) * 100 if total else 0.0

    def process_ticker_date(
        self,
        ticker: str,
        start_date: dt.date,
    ) -> Optional[pd.DataFrame]:
        """Process a single ticker/date combination."""
        print(f"Processing {ticker} for {start_date}...")

        # Get stock price
        try:
            stock_price = fetch_close_price(ticker, start_date)
        except Exception as e:
            print(f"  Failed to fetch stock price: {e}")
            return None

        atm = round_to_increment(stock_price, self.strike_increment)
        print(f"  Stock price: ${stock_price:.2f}, ATM: ${atm:.2f}")

        # Find target expiries (3rd Friday of appropriate months)
        exp_30 = get_target_expiry(start_date, self.maturity_targets[0], self.maturity_tolerance)
        exp_60 = get_target_expiry(start_date, self.maturity_targets[1], self.maturity_tolerance)

        if exp_30 is None or exp_60 is None:
            print(f"  Could not find target expiries within tolerance")
            return None

        print(f"  Expiries: 30d={exp_30} (DTE={(exp_30 - start_date).days}), "
              f"60d={exp_60} (DTE={(exp_60 - start_date).days})")

        # Determine if options are expired (relative to today)
        today = dt.date.today()
        is_30_expired = exp_30 < today
        is_60_expired = exp_60 < today

        # Generate strikes
        strikes = self._generate_strikes(stock_price)
        print(f"  Strikes: {strikes}")

        # Build RICs for all strikes
        rics_30_call = []
        rics_30_put = []
        rics_60_call = []
        rics_60_put = []
        
        ric_to_strike = {}
        
        for strike in strikes:
            ric = build_option_ric(ticker, exp_30, strike, is_call=True, is_expired=is_30_expired)
            rics_30_call.append(ric)
            ric_to_strike[ric] = strike
            
            ric = build_option_ric(ticker, exp_30, strike, is_call=False, is_expired=is_30_expired)
            rics_30_put.append(ric)
            ric_to_strike[ric] = strike
            
            ric = build_option_ric(ticker, exp_60, strike, is_call=True, is_expired=is_60_expired)
            rics_60_call.append(ric)
            ric_to_strike[ric] = strike
            
            ric = build_option_ric(ticker, exp_60, strike, is_call=False, is_expired=is_60_expired)
            rics_60_put.append(ric)
            ric_to_strike[ric] = strike

        print(f"  Sample RICs: {rics_30_call[0]}, {rics_30_put[0]}")

        # Fetch historical data (use a date window around start_date)
        fetch_start = start_date - timedelta(days=5)
        fetch_end = start_date + timedelta(days=5)

        print(f"  Fetching 30d call data...")
        hist_30_call = self._fetch_option_history(rics_30_call, fetch_start, fetch_end)
        print(f"  Fetching 30d put data...")
        hist_30_put = self._fetch_option_history(rics_30_put, fetch_start, fetch_end)
        print(f"  Fetching 60d call data...")
        hist_60_call = self._fetch_option_history(rics_60_call, fetch_start, fetch_end)
        print(f"  Fetching 60d put data...")
        hist_60_put = self._fetch_option_history(rics_60_put, fetch_start, fetch_end)

        # Extract data for the specific start_date (or closest trading day)
        data_30_call, actual_date = self._get_single_day_data(hist_30_call, start_date)
        data_30_put, _ = self._get_single_day_data(hist_30_put, start_date)
        data_60_call, _ = self._get_single_day_data(hist_60_call, start_date)
        data_60_put, _ = self._get_single_day_data(hist_60_put, start_date)
        
        # Use actual trading date if different from requested date
        if actual_date and actual_date != start_date:
            print(f"  Note: Using actual trading date {actual_date} (requested {start_date})")
            start_date = actual_date

        # Build output rows
        rows = []
        for i, strike in enumerate(strikes):
            row = self._build_paired_row(
                strike=strike,
                ticker=ticker,
                start_date=start_date,
                stock_price=stock_price,
                exp_30=exp_30,
                exp_60=exp_60,
                data_30_call=data_30_call.get(rics_30_call[i]),
                data_30_put=data_30_put.get(rics_30_put[i]),
                data_60_call=data_60_call.get(rics_60_call[i]),
                data_60_put=data_60_put.get(rics_60_put[i]),
            )
            row['nan_percent'] = self._calculate_nan_percent(row)
            rows.append(row)

        result_df = pd.DataFrame(rows)
        
        # Log data quality
        if not result_df.empty:
            avg_nan = result_df['nan_percent'].mean()
            print(f"  Retrieved {len(result_df)} rows, avg NaN%: {avg_nan:.1f}%")
        else:
            print(f"  No data retrieved")

        return result_df


def run_historical_pipeline(config_path: Path) -> pd.DataFrame:
    """Run the historical options pipeline from config."""
    cfg = load_config(config_path)
    tickers = ensure_list(cfg.get("tickers"), "tickers")
    dates = ensure_list(cfg.get("dates"), "dates")
    settings = cfg.get("settings", {})

    pipeline = HistoricalOptionsPipeline(
        maturity_targets=settings.get("maturity_targets", [30, 60]),
        maturity_tolerance=settings.get("maturity_tolerance", 21),
        strikes_around_atm=settings.get("strikes_around_atm", 5),
        strike_increment=settings.get("strike_increment", 5),
        max_nan_percent=settings.get("max_nan_percent", 3),
        max_optimization_iterations=settings.get("max_optimization_iterations", 5),
        volume_fields=settings.get("volume_fields", ["ACVOL_UNS", "TRDVOL_1", "NUM_MOVES"]),
    )

    all_results: List[pd.DataFrame] = []

    try:
        for ticker in tickers:
            for month_str in dates:
                month_start = parse_month_year(month_str)
                start_date = first_trading_day(month_start)

                try:
                    result = pipeline.process_ticker_date(ticker, start_date)
                    if result is not None and not result.empty:
                        all_results.append(result)
                except Exception as e:
                    print(f"Error processing {ticker} {month_str}: {e}")
                    continue
    finally:
        pipeline._close_session()

    if not all_results:
        return pd.DataFrame()

    return pd.concat(all_results, ignore_index=True)


def save_output(df: pd.DataFrame, output_dir: Path, filename: str) -> Path:
    """Save DataFrame to CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    df.to_csv(path, index=False)
    return path


__all__ = ["run_historical_pipeline", "save_output", "HistoricalOptionsPipeline"]
