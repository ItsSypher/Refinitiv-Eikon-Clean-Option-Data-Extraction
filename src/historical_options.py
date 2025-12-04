"""
Historical Options Data Fetcher for LSEG/Refinitiv Data API

This module provides utilities for:
1. Discovering historical/expired option contracts
2. Fetching historical pricing snapshots (greeks, IV, close, volume)
3. Constructing option RICs for historical contracts
"""

from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Dict, Any

import pandas as pd


@dataclass
class HistoricalOptionsConfig:
    """Configuration for historical options data fetching."""
    
    # Default fields to fetch for options
    pricing_fields: List[str] = None
    greeks_fields: List[str] = None
    volume_fields: List[str] = None
    
    # Rate limit settings
    max_retries: int = 5
    initial_delay: float = 2.0
    
    # Search settings
    max_search_results: int = 10000
    
    def __post_init__(self):
        if self.pricing_fields is None:
            self.pricing_fields = [
                "CF_CLOSE", "CF_LAST", "BID", "ASK",
                "OPEN_PRC", "HIGH_1", "LOW_1", "MID_PRICE"
            ]
        if self.greeks_fields is None:
            self.greeks_fields = [
                "DELTA", "GAMMA", "VEGA", "THETA", "RHO", "IMP_VOLT"
            ]
        if self.volume_fields is None:
            self.volume_fields = [
                "ACVOL_UNS", "TRDVOL_1", "NUM_MOVES"
            ]
    
    @property
    def all_fields(self) -> List[str]:
        """Return all fields combined."""
        return self.pricing_fields + self.greeks_fields + self.volume_fields


class HistoricalOptionRIC:
    """Utilities for constructing and parsing option RICs."""
    
    # Month codes for US options
    CALL_MONTH_CODES = 'ABCDEFGHIJKL'
    PUT_MONTH_CODES = 'MNOPQRSTUVWX'
    
    @classmethod
    def construct_us_equity_ric(
        cls,
        underlying: str,
        expiry_date: dt.date,
        strike: float,
        is_call: bool,
        exchange: str = "U"  # OPRA
    ) -> str:
        """
        Construct a US equity option RIC.
        
        Format: {Ticker}{MonthCode}{Day:02d}{Year:02d}{Strike:05d}.{Exchange}
        
        Args:
            underlying: Stock ticker (e.g., 'AAPL')
            expiry_date: Option expiration date
            strike: Strike price in dollars
            is_call: True for Call, False for Put
            exchange: Exchange code (default 'U' for OPRA)
        
        Returns:
            Option RIC string
            
        Example:
            >>> HistoricalOptionRIC.construct_us_equity_ric("AAPL", dt.date(2024, 3, 15), 150.0, True)
            'AAPLC150324015000.U'
        """
        month = expiry_date.month
        day = expiry_date.day
        year = expiry_date.year % 100  # Last 2 digits
        
        month_code = cls.CALL_MONTH_CODES[month - 1] if is_call else cls.PUT_MONTH_CODES[month - 1]
        
        # Strike formatted as integer (strike * 100, no decimals)
        strike_str = f"{int(strike * 100):05d}"
        
        # Format: AAPL{monthcode}{day:02d}{year:02d}{strike}.{exchange}
        ric = f"{underlying}{month_code}{day:02d}{year:02d}{strike_str}.{exchange}"
        return ric
    
    @classmethod
    def construct_ric_batch(
        cls,
        underlying: str,
        expiry_date: dt.date,
        strikes: Sequence[float],
        exchange: str = "U"
    ) -> Dict[str, List[str]]:
        """
        Construct RICs for multiple strikes.
        
        Returns:
            Dict with 'calls' and 'puts' lists of RICs
        """
        calls = []
        puts = []
        for strike in strikes:
            calls.append(cls.construct_us_equity_ric(underlying, expiry_date, strike, True, exchange))
            puts.append(cls.construct_us_equity_ric(underlying, expiry_date, strike, False, exchange))
        return {"calls": calls, "puts": puts}


class HistoricalOptionsDiscovery:
    """Discover historical/expired option contracts."""
    
    def __init__(self, config: Optional[HistoricalOptionsConfig] = None):
        self.config = config or HistoricalOptionsConfig()
        self._session_open = False
    
    def _ensure_session(self):
        """Ensure LSEG data session is open."""
        import lseg.data as ld
        if not self._session_open:
            ld.open_session()
            self._session_open = True
    
    def _retry_with_backoff(self, func, description: str = ""):
        """Execute function with exponential backoff for rate limits."""
        delay = self.config.initial_delay
        for attempt in range(self.config.max_retries):
            try:
                return func()
            except Exception as e:
                if "429" in str(e) and attempt < self.config.max_retries - 1:
                    print(f"Rate limited{' for ' + description if description else ''}, "
                          f"waiting {delay:.1f}s (attempt {attempt + 1}/{self.config.max_retries})...")
                    time.sleep(delay)
                    delay *= 1.5
                else:
                    raise
    
    def search_expired_options(
        self,
        underlying_ric: str,
        expiry_start: dt.date,
        expiry_end: dt.date,
        strike_min: Optional[float] = None,
        strike_max: Optional[float] = None,
        option_type: Optional[str] = None  # 'Call' or 'Put'
    ) -> pd.DataFrame:
        """
        Search for expired option contracts within a date range.
        
        Args:
            underlying_ric: Full RIC of underlying (e.g., 'AAPL.O', 'IBM.N')
            expiry_start: Start of expiry date range
            expiry_end: End of expiry date range
            strike_min: Minimum strike price filter
            strike_max: Maximum strike price filter
            option_type: 'Call' or 'Put' to filter, None for both
        
        Returns:
            DataFrame with columns: RIC, ExpiryDate, StrikePrice, CallPutOption, AssetState
        """
        import lseg.data as ld
        self._ensure_session()
        
        # Build filter
        filters = [
            f"UnderlyingQuoteRIC eq '{underlying_ric}'",
            "RCSAssetClass eq 'OPT'",
            f"ExpiryDate ge {expiry_start.strftime('%Y-%m-%d')}",
            f"ExpiryDate lt {expiry_end.strftime('%Y-%m-%d')}"
        ]
        
        if strike_min is not None:
            filters.append(f"StrikePrice ge {strike_min}")
        if strike_max is not None:
            filters.append(f"StrikePrice le {strike_max}")
        if option_type:
            filters.append(f"CallPutOption eq '{option_type}'")
        
        filter_str = " and ".join(filters)
        
        def do_search():
            return ld.discovery.search(
                view=ld.discovery.Views.EQUITY_DERIVATIVE_QUOTES,
                filter=filter_str,
                select="RIC, ExpiryDate, StrikePrice, CallPutOption, AssetState, ExchangeName",
                top=self.config.max_search_results
            )
        
        result = self._retry_with_backoff(do_search, f"searching {underlying_ric} options")
        
        if result is None or result.empty:
            return pd.DataFrame(columns=[
                "RIC", "ExpiryDate", "StrikePrice", "CallPutOption", "AssetState", "ExchangeName"
            ])
        
        return result
    
    def find_options_on_date(
        self,
        underlying_ric: str,
        trading_date: dt.date,
        days_forward: int = 60,
        strike_min: Optional[float] = None,
        strike_max: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Find all options that would have been trading on a specific historical date.
        
        An option was trading on a date if its ExpiryDate >= that date.
        
        Args:
            underlying_ric: Full RIC of underlying
            trading_date: The historical date to find options for
            days_forward: How many days forward to search for expiries
            strike_min: Minimum strike price filter
            strike_max: Maximum strike price filter
        
        Returns:
            DataFrame with available options on that date
        """
        end_date = trading_date + dt.timedelta(days=days_forward)
        return self.search_expired_options(
            underlying_ric=underlying_ric,
            expiry_start=trading_date,
            expiry_end=end_date,
            strike_min=strike_min,
            strike_max=strike_max
        )


class HistoricalOptionsDataFetcher:
    """Fetch historical pricing data for options."""
    
    def __init__(self, config: Optional[HistoricalOptionsConfig] = None):
        self.config = config or HistoricalOptionsConfig()
        self._session_open = False
    
    def _ensure_session(self):
        """Ensure LSEG data session is open."""
        import lseg.data as ld
        if not self._session_open:
            ld.open_session()
            self._session_open = True
    
    def _retry_with_backoff(self, func, description: str = ""):
        """Execute function with exponential backoff for rate limits."""
        delay = self.config.initial_delay
        for attempt in range(self.config.max_retries):
            try:
                return func()
            except Exception as e:
                if "429" in str(e) and attempt < self.config.max_retries - 1:
                    print(f"Rate limited{' for ' + description if description else ''}, "
                          f"waiting {delay:.1f}s (attempt {attempt + 1}/{self.config.max_retries})...")
                    time.sleep(delay)
                    delay *= 1.5
                else:
                    raise
    
    def get_history(
        self,
        option_rics: Sequence[str],
        start_date: dt.date,
        end_date: Optional[dt.date] = None,
        fields: Optional[Sequence[str]] = None,
        interval: str = "1D"
    ) -> pd.DataFrame:
        """
        Fetch historical pricing data for option RICs.
        
        Args:
            option_rics: List of option RIC codes
            start_date: Start date for historical data
            end_date: End date (defaults to start_date + 1 day for single day)
            fields: Fields to fetch (defaults to all configured fields)
            interval: Data interval ('1D', '1W', '1M', etc.)
        
        Returns:
            DataFrame with historical pricing data
        """
        import lseg.data as ld
        self._ensure_session()
        
        if end_date is None:
            end_date = start_date + dt.timedelta(days=1)
        
        if fields is None:
            fields = self.config.all_fields
        
        start_str = start_date.strftime('%Y-%m-%d')
        end_str = end_date.strftime('%Y-%m-%d')
        
        def do_fetch():
            return ld.get_history(
                universe=list(option_rics),
                fields=list(fields),
                start=start_str,
                end=end_str,
                interval=interval
            )
        
        result = self._retry_with_backoff(do_fetch, f"fetching history for {len(option_rics)} RICs")
        
        if result is None:
            return pd.DataFrame()
        
        return result
    
    def get_snapshot(
        self,
        option_rics: Sequence[str],
        date: dt.date,
        fields: Optional[Sequence[str]] = None
    ) -> pd.DataFrame:
        """
        Get a single-day snapshot of historical option data.
        
        Args:
            option_rics: List of option RIC codes
            date: Date for the snapshot
            fields: Fields to fetch
        
        Returns:
            DataFrame with snapshot data
        """
        return self.get_history(
            option_rics=option_rics,
            start_date=date,
            end_date=date + dt.timedelta(days=1),
            fields=fields,
            interval="1D"
        )
    
    def get_data_batch(
        self,
        option_rics: Sequence[str],
        fields: Optional[Sequence[str]] = None,
        batch_size: int = 100
    ) -> pd.DataFrame:
        """
        Fetch current/last available data for options using get_data.
        
        Useful for getting the last known values for expired options.
        
        Args:
            option_rics: List of option RIC codes
            fields: Fields to fetch
            batch_size: Number of RICs per batch request
        
        Returns:
            DataFrame with data
        """
        import lseg.data as ld
        self._ensure_session()
        
        if fields is None:
            fields = self.config.all_fields + ["EXPIR_DATE", "STRIKE_PRC", "PUTCALLIND"]
        
        all_data = []
        rics_list = list(option_rics)
        
        for i in range(0, len(rics_list), batch_size):
            batch = rics_list[i:i + batch_size]
            
            def do_fetch():
                return ld.get_data(
                    universe=batch,
                    fields=list(fields)
                )
            
            result = self._retry_with_backoff(
                do_fetch, 
                f"batch {i // batch_size + 1}/{(len(rics_list) + batch_size - 1) // batch_size}"
            )
            
            if result is not None and not result.empty:
                all_data.append(result)
        
        if not all_data:
            return pd.DataFrame()
        
        return pd.concat(all_data, ignore_index=True)


# Convenience function for quick access
def fetch_historical_options(
    underlying: str,
    underlying_ric: str,
    trading_date: dt.date,
    strike_min: Optional[float] = None,
    strike_max: Optional[float] = None,
    fetch_data: bool = True
) -> Dict[str, Any]:
    """
    One-stop function to find and fetch historical options data.
    
    Args:
        underlying: Stock ticker (e.g., 'AAPL')
        underlying_ric: Full RIC of underlying (e.g., 'AAPL.O')
        trading_date: The historical date to get options for
        strike_min: Minimum strike price filter
        strike_max: Maximum strike price filter
        fetch_data: Whether to also fetch pricing data
    
    Returns:
        Dict with:
            'options': DataFrame of available options
            'data': DataFrame of pricing data (if fetch_data=True)
    """
    config = HistoricalOptionsConfig()
    discovery = HistoricalOptionsDiscovery(config)
    fetcher = HistoricalOptionsDataFetcher(config)
    
    # Find options
    options = discovery.find_options_on_date(
        underlying_ric=underlying_ric,
        trading_date=trading_date,
        strike_min=strike_min,
        strike_max=strike_max
    )
    
    result = {"options": options, "data": pd.DataFrame()}
    
    # Fetch data if requested
    if fetch_data and not options.empty:
        rics = options["RIC"].tolist()
        data = fetcher.get_snapshot(rics, trading_date)
        result["data"] = data
    
    return result


if __name__ == "__main__":
    # Example usage
    import lseg.data as ld
    
    # Configuration
    trading_date = dt.date(2024, 3, 1)
    underlying = "AAPL"
    underlying_ric = "AAPL.O"
    
    print(f"Fetching historical options for {underlying} on {trading_date}...")
    
    try:
        result = fetch_historical_options(
            underlying=underlying,
            underlying_ric=underlying_ric,
            trading_date=trading_date,
            strike_min=150.0,
            strike_max=200.0,
            fetch_data=True
        )
        
        print(f"\nFound {len(result['options'])} options:")
        print(result['options'].head(10))
        
        if not result['data'].empty:
            print(f"\nPricing data ({len(result['data'])} rows):")
            print(result['data'].head(10))
    
    except Exception as e:
        print(f"Error: {e}")
    
    finally:
        try:
            ld.close_session()
        except:
            pass
