"""
Post-process options timeseries data to fill missing data.

1. Interpolates missing close prices based on surrounding data
2. Computes missing Greeks using Black-Scholes
3. Updates NaN percentages

Reads the raw output CSV and outputs a new CSV with filled data.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from src.greeks_calculator import fill_missing_greeks_in_dataframe, recalculate_nan_percent


def interpolate_prices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Interpolate missing close prices within each ticker/expiry/strike group.
    
    Uses linear interpolation along the time dimension.
    Also interpolates bid/ask if close is interpolated.
    """
    df = df.copy()
    
    # Ensure date is datetime for proper sorting
    df['date'] = pd.to_datetime(df['date'])
    
    # Track interpolated values
    df['call_close_interpolated'] = False
    df['put_close_interpolated'] = False
    
    # Columns to interpolate
    price_cols = ['call_close', 'call_bid', 'call_ask', 'put_close', 'put_bid', 'put_ask']
    
    # Group by ticker, expiry, strike and interpolate within each group
    groups = df.groupby(['ticker', 'expiry', 'strike'])
    
    interpolated_count = {'call_close': 0, 'put_close': 0}
    
    for (ticker, expiry, strike), group_idx in groups.groups.items():
        group = df.loc[group_idx].sort_values('date')
        
        for col in price_cols:
            if col not in df.columns:
                continue
                
            # Get the series for this group
            series = group[col].copy()
            missing_before = series.isna().sum()
            
            if missing_before > 0 and missing_before < len(series):
                # Interpolate missing values
                interpolated = series.interpolate(method='linear', limit_direction='both')
                
                # Update the dataframe
                df.loc[group_idx, col] = interpolated.values
                
                # Track which values were interpolated
                if col == 'call_close':
                    was_missing = series.isna()
                    now_filled = was_missing & ~interpolated.isna()
                    df.loc[group_idx[now_filled.values], 'call_close_interpolated'] = True
                    interpolated_count['call_close'] += now_filled.sum()
                elif col == 'put_close':
                    was_missing = series.isna()
                    now_filled = was_missing & ~interpolated.isna()
                    df.loc[group_idx[now_filled.values], 'put_close_interpolated'] = True
                    interpolated_count['put_close'] += now_filled.sum()
    
    # Convert date back to string format
    df['date'] = df['date'].dt.strftime('%Y-%m-%d')
    
    return df, interpolated_count


def interpolate_underlying(df: pd.DataFrame) -> pd.DataFrame:
    """
    Interpolate missing underlying close prices within each ticker.
    
    Uses all dates for the ticker (across all expiries) to interpolate,
    since underlying price is the same regardless of which option expiry.
    """
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    
    interpolated_count = 0
    
    for ticker in df['ticker'].unique():
        ticker_mask = df['ticker'] == ticker
        
        # Get unique date/underlying pairs across ALL expiries for this ticker
        ticker_dates = df.loc[ticker_mask, ['date', 'underlying_close']].drop_duplicates('date').sort_values('date')
        
        # Create a complete date->price mapping using all available data
        date_to_price = {}
        for _, row in ticker_dates.iterrows():
            if pd.notna(row['underlying_close']):
                date_to_price[row['date']] = row['underlying_close']
        
        # Now interpolate the series
        all_dates = ticker_dates['date'].tolist()
        prices_series = pd.Series([date_to_price.get(d, np.nan) for d in all_dates], index=all_dates)
        
        missing_before = prices_series.isna().sum()
        if missing_before > 0 and missing_before < len(prices_series):
            prices_filled = prices_series.interpolate(method='linear', limit_direction='both')
            
            # Update the mapping with interpolated values
            for date in all_dates:
                if pd.isna(prices_series[date]) and pd.notna(prices_filled[date]):
                    date_to_price[date] = prices_filled[date]
        
        # Apply the filled prices back to all rows for this ticker
        for date, price in date_to_price.items():
            mask = ticker_mask & (df['date'] == date) & df['underlying_close'].isna()
            count = mask.sum()
            if count > 0:
                df.loc[mask, 'underlying_close'] = price
                interpolated_count += count
    
    df['date'] = df['date'].dt.strftime('%Y-%m-%d')
    return df, interpolated_count


def process_options_data(
    input_path: Path,
    output_path: Path,
) -> None:
    """Load CSV, interpolate prices, fill missing Greeks, recalculate NaN%, and save."""
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    original_rows = len(df)
    original_nan_mean = df['nan_percent'].mean()
    print(f"  Loaded {original_rows} rows, avg NaN%: {original_nan_mean:.2f}%")
    
    # Count missing values before
    missing_before = {
        'underlying_close': df['underlying_close'].isna().sum(),
        'call_close': df['call_close'].isna().sum(),
        'put_close': df['put_close'].isna().sum(),
        'call_iv': df['call_iv'].isna().sum(),
        'call_delta': df['call_delta'].isna().sum(),
        'call_gamma': df['call_gamma'].isna().sum(),
        'call_vega': df['call_vega'].isna().sum(),
        'call_theta': df['call_theta'].isna().sum(),
        'put_iv': df['put_iv'].isna().sum(),
        'put_delta': df['put_delta'].isna().sum(),
        'put_gamma': df['put_gamma'].isna().sum(),
        'put_vega': df['put_vega'].isna().sum(),
        'put_theta': df['put_theta'].isna().sum(),
    }
    
    print("\nMissing values before filling:")
    for col, count in missing_before.items():
        if count > 0:
            print(f"  {col}: {count} ({100*count/original_rows:.1f}%)")
    
    # Step 1: Interpolate underlying prices
    print("\nInterpolating underlying prices...")
    df, underlying_interpolated = interpolate_underlying(df)
    print(f"  Interpolated {underlying_interpolated} underlying price values")
    
    # Step 2: Interpolate option prices
    print("\nInterpolating option close prices...")
    df, price_interpolated = interpolate_prices(df)
    print(f"  Interpolated {price_interpolated['call_close']} call prices, {price_interpolated['put_close']} put prices")
    
    # Step 3: Fill missing Greeks using Black-Scholes
    print("\nFilling missing Greeks using Black-Scholes...")
    df = fill_missing_greeks_in_dataframe(df, inplace=False)
    
    # Count how many rows had computed values
    call_computed = df['call_computed'].sum()
    put_computed = df['put_computed'].sum()
    print(f"  Computed Greeks for {call_computed} calls and {put_computed} puts")
    
    # Recalculate NaN percentages
    print("\nRecalculating NaN percentages...")
    df['nan_percent'] = df.apply(recalculate_nan_percent, axis=1)
    
    # Count missing values after
    missing_after = {
        'underlying_close': df['underlying_close'].isna().sum(),
        'call_close': df['call_close'].isna().sum(),
        'put_close': df['put_close'].isna().sum(),
        'call_iv': df['call_iv'].isna().sum(),
        'call_delta': df['call_delta'].isna().sum(),
        'call_gamma': df['call_gamma'].isna().sum(),
        'call_vega': df['call_vega'].isna().sum(),
        'call_theta': df['call_theta'].isna().sum(),
        'put_iv': df['put_iv'].isna().sum(),
        'put_delta': df['put_delta'].isna().sum(),
        'put_gamma': df['put_gamma'].isna().sum(),
        'put_vega': df['put_vega'].isna().sum(),
        'put_theta': df['put_theta'].isna().sum(),
    }
    
    print("\nMissing values after filling:")
    for col, count in missing_after.items():
        if col in missing_before:
            filled = missing_before[col] - count
            if missing_before[col] > 0:
                print(f"  {col}: {count} (filled {filled})")
    
    new_nan_mean = df['nan_percent'].mean()
    print(f"\nAvg NaN%: {original_nan_mean:.2f}% -> {new_nan_mean:.2f}%")
    
    # Save output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Reorder columns for cleaner output
    col_order = [
        'ticker', 'date', 'expiry', 'dte', 'strike', 'underlying_close',
        'call_close', 'call_close_interpolated', 'call_bid', 'call_ask', 
        'call_iv', 'call_delta', 'call_gamma', 'call_vega', 'call_theta', 
        'call_volume', 'call_computed',
        'put_close', 'put_close_interpolated', 'put_bid', 'put_ask', 
        'put_iv', 'put_delta', 'put_gamma', 'put_vega', 'put_theta', 
        'put_volume', 'put_computed',
        'nan_percent'
    ]
    
    # Only include columns that exist
    col_order = [c for c in col_order if c in df.columns]
    df = df[col_order]
    
    # Round all numeric columns to at most 4 decimal places
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = df[col].round(4)
    
    # Save CSV
    df.to_csv(output_path, index=False)
    print(f"\nSaved {len(df)} rows to {output_path}")
    
    # Save Excel with formatting (optional - may fail with large files or slow filesystems)
    excel_path = output_path.with_suffix('.xlsx')
    try:
        save_excel_formatted(df, excel_path)
        print(f"Saved formatted Excel to {excel_path}")
    except Exception as e:
        print(f"Warning: Excel export failed ({type(e).__name__}: {e})")
        print(f"  CSV output is available at {output_path}")


def save_excel_formatted(df: pd.DataFrame, path: Path, max_rows: int = 50000) -> None:
    """
    Save DataFrame to Excel with formatting for readability.
    
    For large datasets, skips detailed formatting to avoid timeout issues.
    """
    
    # Create a copy for Excel output
    df_excel = df.copy()
    
    # Round numeric columns for readability
    numeric_cols = df_excel.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if 'volume' in col.lower():
            df_excel[col] = df_excel[col].round(0)
        elif 'percent' in col.lower():
            df_excel[col] = df_excel[col].round(2)
        elif 'iv' in col.lower():
            df_excel[col] = df_excel[col].round(2)
        elif 'delta' in col.lower() or 'gamma' in col.lower() or 'theta' in col.lower():
            df_excel[col] = df_excel[col].round(4)
        elif 'vega' in col.lower():
            df_excel[col] = df_excel[col].round(4)
        elif 'close' in col.lower() or 'bid' in col.lower() or 'ask' in col.lower():
            df_excel[col] = df_excel[col].round(2)
        elif col == 'underlying_close':
            df_excel[col] = df_excel[col].round(2)
    
    # For large files, use simpler/faster export to avoid timeout
    is_large = len(df_excel) > max_rows
    
    if is_large:
        print(f"  Large dataset ({len(df_excel)} rows) - skipping Excel export")
        print(f"  Consider using CSV output or filtering data for Excel export")
        return
    
    # Write to Excel with openpyxl for formatting
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        df_excel.to_excel(writer, index=False, sheet_name='Options Data')
        
        # Get the worksheet
        worksheet = writer.sheets['Options Data']
        
        # Auto-adjust column widths
        for idx, col in enumerate(df_excel.columns, 1):
            max_length = max(
                len(str(col)),
                df_excel[col].astype(str).str.len().max() if len(df_excel) > 0 else 0
            )
            # Cap width and add padding
            adjusted_width = min(max_length + 2, 20)
            worksheet.column_dimensions[worksheet.cell(1, idx).column_letter].width = adjusted_width
        
        # Freeze the header row
        worksheet.freeze_panes = 'A2'
        
        # Format header row
        from openpyxl.styles import Font, PatternFill, Alignment
        header_font = Font(bold=True)
        header_fill = PatternFill(start_color='D9E1F2', end_color='D9E1F2', fill_type='solid')
        
        for cell in worksheet[1]:
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal='center')


def main():
    input_path = Path("data/output/options_timeseries.csv")
    output_path = Path("data/output/options_timeseries_filled.csv")
    
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return
    
    process_options_data(input_path, output_path)


if __name__ == "__main__":
    main()
