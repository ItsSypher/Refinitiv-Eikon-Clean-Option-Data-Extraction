# Fetching Historical Option Chain Data from LSEG/Refinitiv Data API

## Executive Summary

This document covers how to:
1. **Discover historical/expired option contracts** that existed on a past date
2. **Fetch historical pricing snapshots** (greeks, IV, close price, volume) for those contracts
3. **Construct option RICs** for historical contracts
4. **Available fields** for historical options data

---

## Key Challenges and Solutions

### Challenge 1: Discovery Search Shows Current Options Only

**Problem**: `ld.discovery.search()` returns currently *active* options by default.

**Solution**: Use the `ExpiryDate` filter to find options that expired in a date range. For historical contracts, you need to:
- Search for options with `ExpiryDate` in the past
- Use `AssetState` filter (DC = De-activated/expired)

```python
import lseg.data as ld
from lseg.data.content import search
import datetime as dt

# Open session
ld.open_session()

# Example: Find AAPL options that expired in March 2024
# These were the options that EXISTED and were trading in March 2024
historical_options = ld.discovery.search(
    view=ld.discovery.Views.DERIVATIVE_QUOTES,
    filter="""
        TickerSymbol eq 'AAPL' 
        and SearchAllCategory eq 'Options' 
        and ExpiryDate ge 2024-03-01 
        and ExpiryDate lt 2024-04-01
    """,
    select="RIC, ExpiryDate, StrikePrice, CallPutOption, UnderlyingQuoteRIC, AssetState",
    top=10000  # Increase for more results
)
print(historical_options)
```

### Challenge 2: Finding Options That Traded on a Specific Historical Date

**Approach**: Since we want options that were trading on March 1, 2024, we need options whose `ExpiryDate >= 2024-03-01`. These are the contracts that would have been available.

```python
# Find all options on AAPL that would have been ACTIVE on March 1, 2024
# These are options with ExpiryDate >= March 1, 2024 that existed at that time

historical_date = dt.date(2024, 3, 1)

# Strategy 1: Search for options with expiry >= your target date
# This finds options that hadn't expired yet on that date
options_on_date = ld.discovery.search(
    view=ld.discovery.Views.EQUITY_DERIVATIVE_QUOTES,
    filter=f"""
        UnderlyingQuoteRIC eq 'AAPL.O' 
        and RCSAssetClass eq 'OPT'
        and ExpiryDate ge {historical_date.strftime('%Y-%m-%d')}
    """,
    select="RIC, ExpiryDate, StrikePrice, CallPutOption, AssetState",
    top=10000
)

# This will include both:
# - Currently active options (ExpiryDate still in future)
# - Expired options that existed on that date (DC = deactivated)
```

---

## Fetching Historical Pricing Data with get_history

### Method 1: Using `ld.get_history()` (Recommended)

Once you have option RICs, use `get_history()` to fetch historical snapshots:

```python
import lseg.data as ld
import datetime as dt

# Session open
ld.open_session()

# Example option RICs (replace with actual historical RICs)
# Option RIC format typically: {ticker}{strike type}{strike}{expiry code}
# e.g., AAPL230317C00150000.U for AAPL March 17, 2023 $150 Call
option_rics = [
    "AAPLC170315000.U",  # Example - AAPL Call option
    "AAPLO170315000.U",  # Example - AAPL Put option
]

# Fetch historical data for a specific date range
historical_data = ld.get_history(
    universe=option_rics,
    fields=[
        "CF_CLOSE",     # Close price
        "IMP_VOLT",     # Implied volatility
        "DELTA",        # Delta
        "GAMMA",        # Gamma
        "VEGA",         # Vega
        "ACVOL_UNS",    # Accumulated volume (unadjusted)
        "TRDVOL_1",     # Trade volume
        "BID",          # Bid price
        "ASK",          # Ask price
        "OPEN_PRC",     # Open price
        "HIGH_1",       # High
        "LOW_1",        # Low
    ],
    start="2024-03-01",
    end="2024-03-02",   # For a single day snapshot
    interval="1D"       # Daily interval
)
print(historical_data)
```

### Method 2: Using Historical Pricing Content Layer

For more control over historical data:

```python
from lseg.data.content import historical_pricing
from lseg.data.content.historical_pricing import Intervals

# Daily summaries for options
response = historical_pricing.summaries.Definition(
    universe=option_rics,
    interval=Intervals.DAILY,
    start="2024-03-01",
    end="2024-03-31",
    fields=[
        "CF_CLOSE", "IMP_VOLT", "DELTA", "GAMMA", "VEGA",
        "ACVOL_UNS", "MKT_OPEN", "MKT_HIGH", "MKT_LOW"
    ]
).get_data()

df = response.data.df
print(df)
```

---

## Available Fields for Historical Options

### Pricing Fields
| Field | Description |
|-------|-------------|
| `CF_CLOSE` | Closing price |
| `CF_LAST` | Last traded price |
| `BID` | Bid price |
| `ASK` | Ask price |
| `MKT_OPEN` / `OPEN_PRC` | Open price |
| `MKT_HIGH` / `HIGH_1` | High price |
| `MKT_LOW` / `LOW_1` | Low price |
| `MID_PRICE` | Mid price |

### Greeks Fields
| Field | Description |
|-------|-------------|
| `DELTA` | Option delta |
| `GAMMA` | Option gamma |
| `VEGA` | Option vega |
| `THETA` | Option theta |
| `RHO` | Option rho |
| `IMP_VOLT` | Implied volatility (%) |

### Volume Fields  
| Field | Description |
|-------|-------------|
| `ACVOL_UNS` | Accumulated volume (unadjusted) |
| `TRDVOL_1` | Trade volume |
| `NUM_MOVES` | Number of trades |
| `TURNOVER` | Turnover value |

### Option-Specific Fields
| Field | Description |
|-------|-------------|
| `STRIKE_PRC` | Strike price |
| `EXPIR_DATE` | Expiry date |
| `PUTCALLIND` | Put/Call indicator |
| `UNDERLYING` | Underlying RIC |

---

## Option RIC Construction

### Standard US Equity Option RIC Format

Format: `{Ticker}{ExpMonth}{Strike Type}{Strike}{.Exchange}`

Example breakdown for `AAPLC172315000.U`:
- `AAPL` - Underlying ticker
- `C` - Call (or `O`/`P` for Put)  
- `17` - Day of month (17th)
- `23` - Year (2023)
- `15000` - Strike price ($150.00 * 100)
- `.U` - Exchange suffix (OPRA)

### Month Codes for Options
| Month | Call Code | Put Code |
|-------|-----------|----------|
| January | A | M |
| February | B | N |
| March | C | O |
| April | D | P |
| May | E | Q |
| June | F | R |
| July | G | S |
| August | H | T |
| September | I | U |
| October | J | V |
| November | K | W |
| December | L | X |

### Constructing Historical RICs Programmatically

```python
def construct_option_ric(
    underlying: str,
    expiry_date: dt.date,
    strike: float,
    is_call: bool,
    exchange: str = "U"  # OPRA
) -> str:
    """
    Construct a US equity option RIC.
    
    Args:
        underlying: Stock ticker (e.g., 'AAPL')
        expiry_date: Option expiration date
        strike: Strike price
        is_call: True for Call, False for Put
        exchange: Exchange code (default 'U' for OPRA)
    
    Returns:
        Option RIC string
    """
    month = expiry_date.month
    day = expiry_date.day
    year = expiry_date.year % 100  # Last 2 digits
    
    # Month codes
    call_codes = 'ABCDEFGHIJKL'
    put_codes = 'MNOPQRSTUVWX'
    
    month_code = call_codes[month - 1] if is_call else put_codes[month - 1]
    
    # Strike formatted as integer (strike * 100, no decimals)
    strike_str = f"{int(strike * 100):05d}"
    
    # Format: AAPL{monthcode}{day:02d}{year:02d}{strike}.{exchange}
    ric = f"{underlying}{month_code}{day:02d}{year:02d}{strike_str}.{exchange}"
    return ric

# Example usage
ric = construct_option_ric("AAPL", dt.date(2024, 3, 15), 150.0, True)
print(ric)  # Output: AAPLC150324015000.U
```

---

## Complete Working Example: Historical Options for a Specific Date

```python
import lseg.data as ld
import pandas as pd
import datetime as dt

def fetch_historical_options_chain(
    underlying: str,
    historical_date: dt.date,
    underlying_ric: str = None
) -> pd.DataFrame:
    """
    Fetch option contracts that were trading on a specific historical date.
    
    Args:
        underlying: Stock ticker (e.g., 'AAPL')
        historical_date: The date for which to find options
        underlying_ric: Full RIC of underlying (e.g., 'AAPL.O')
    
    Returns:
        DataFrame with option RICs and details
    """
    ld.open_session()
    
    if underlying_ric is None:
        underlying_ric = f"{underlying}.O"  # Default to NASDAQ
    
    # Search for options that were available on that date
    # (expiry date >= historical_date means it was still trading)
    date_str = historical_date.strftime('%Y-%m-%d')
    
    # Also search for recently expired ones (within 60 days after historical_date)
    end_date = (historical_date + dt.timedelta(days=60)).strftime('%Y-%m-%d')
    
    try:
        options = ld.discovery.search(
            view=ld.discovery.Views.EQUITY_DERIVATIVE_QUOTES,
            filter=f"""
                UnderlyingQuoteRIC eq '{underlying_ric}'
                and RCSAssetClass eq 'OPT'
                and ExpiryDate ge {date_str}
                and ExpiryDate lt {end_date}
            """,
            select="RIC, ExpiryDate, StrikePrice, CallPutOption, AssetState, ExchangeName",
            top=10000
        )
        return options
    except Exception as e:
        print(f"Error fetching options: {e}")
        return pd.DataFrame()


def fetch_historical_option_data(
    option_rics: list,
    start_date: str,
    end_date: str = None
) -> pd.DataFrame:
    """
    Fetch historical pricing data for option RICs.
    
    Args:
        option_rics: List of option RIC codes
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD), defaults to start_date + 1 day
    
    Returns:
        DataFrame with historical pricing data
    """
    ld.open_session()
    
    if end_date is None:
        end_dt = dt.datetime.strptime(start_date, '%Y-%m-%d') + dt.timedelta(days=1)
        end_date = end_dt.strftime('%Y-%m-%d')
    
    fields = [
        "CF_CLOSE", "CF_LAST", "BID", "ASK",
        "IMP_VOLT", "DELTA", "GAMMA", "VEGA", "THETA",
        "ACVOL_UNS", "OPEN_PRC", "HIGH_1", "LOW_1"
    ]
    
    try:
        data = ld.get_history(
            universe=option_rics,
            fields=fields,
            start=start_date,
            end=end_date,
            interval="1D"
        )
        return data
    except Exception as e:
        print(f"Error fetching historical data: {e}")
        return pd.DataFrame()


# =====================
# USAGE EXAMPLE
# =====================

if __name__ == "__main__":
    # Step 1: Find options that were trading on March 1, 2024
    historical_date = dt.date(2024, 3, 1)
    
    options_chain = fetch_historical_options_chain(
        underlying="AAPL",
        historical_date=historical_date,
        underlying_ric="AAPL.O"
    )
    
    print("Options available on", historical_date)
    print(options_chain.head(20))
    
    # Step 2: Get historical data for those options
    if not options_chain.empty:
        sample_rics = options_chain['RIC'].head(10).tolist()
        
        historical_data = fetch_historical_option_data(
            option_rics=sample_rics,
            start_date="2024-03-01",
            end_date="2024-03-05"
        )
        
        print("\nHistorical Option Data:")
        print(historical_data)
    
    ld.close_session()
```

---

## Using get_data for Real-Time Fields on Historical RICs

For snapshot data, you can also use `ld.get_data()`:

```python
# Get current snapshot (or last available) for historical/expired options
data = ld.get_data(
    universe=["AAPLC170315000.U", "AAPLO170315000.U"],
    fields=[
        "CF_CLOSE", "CF_DATE", "EXPIR_DATE", "STRIKE_PRC",
        "PUTCALLIND", "IMP_VOLT", "DELTA", "GAMMA", "VEGA", "UNDERLYING"
    ]
)
print(data)
```

---

## Important Limitations and Notes

### 1. Historical Data Availability
- Historical options data availability varies by exchange and data tier
- Greeks and IV may not be available for all historical periods
- Some fields may only have EOD (end-of-day) data

### 2. Expired Options Search
- `AssetState eq 'DC'` means De-activated (expired)
- `AssetState eq 'AC'` means Active
- Always filter by `ExpiryDate` range when searching for historical contracts

### 3. Rate Limits
- Discovery search has rate limits (429 errors)
- Implement exponential backoff for large searches
- Break large requests into batches

### 4. Alternative: Chain RICs
For option chains, you can also use chain RICs:
```python
# Chain RIC for AAPL options
chain_ric = "0#AAPL*.U"  # All AAPL options on OPRA

from lseg.data.content.pricing import Chain
chain = Chain(name=chain_ric)
constituents = chain.constituents
```

---

## Search Filters Quick Reference

```python
# Find options for a specific underlying
filter = "UnderlyingQuoteRIC eq 'AAPL.O'"

# Find only calls
filter = "CallPutOption eq 'Call'"

# Find only puts  
filter = "CallPutOption eq 'Put'"

# Filter by strike range
filter = "StrikePrice ge 150 and StrikePrice le 160"

# Filter by expiry date range
filter = "ExpiryDate ge 2024-03-01 and ExpiryDate lt 2024-04-01"

# Find expired options
filter = "AssetState eq 'DC' and ExpiryDate ge 2024-01-01 and ExpiryDate lt 2024-02-01"

# Find active options
filter = "AssetState eq 'AC'"

# Combine multiple filters
filter = """
    UnderlyingQuoteRIC eq 'AAPL.O' 
    and RCSAssetClass eq 'OPT' 
    and ExpiryDate ge 2024-03-01 
    and StrikePrice ge 140 
    and StrikePrice le 160
"""
```

---

## Troubleshooting

### No Data Returned
1. Verify the option RIC format is correct
2. Check if the option existed on that date
3. Ensure your data subscription covers historical options
4. Try with just `CF_CLOSE` field first to verify data exists

### Rate Limit Errors (429)
```python
import time

def fetch_with_retry(func, max_retries=5, initial_delay=2.0):
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            if "429" in str(e) and attempt < max_retries - 1:
                print(f"Rate limited, waiting {delay}s...")
                time.sleep(delay)
                delay *= 1.5
            else:
                raise
```

### Missing Greeks
Greeks may not be available for:
- Very old historical data
- Options with low liquidity
- Certain exchanges/data sources

Try requesting only price fields first, then add greeks.
