# Clean Option Data

Fetch and post-process US equity options time series using the LSEG Data Library (Refinitiv). The pipeline pulls daily call/put prices and Greeks from ~60 trading days before expiration through expiry, saves incremental CSV output, and can backfill missing values (IV and Greeks) with Black-Scholes.

## What it does
- Builds OPRA RICs for selected tickers, expiries, and strikes around ATM, handling expired contracts and >$1,000 strikes.
- Calls LSEG Data Library for option quotes/Greeks and yfinance for underlying closes when needed.
- Writes `data/output/options_timeseries.csv` incrementally so partial runs are preserved.
- Optional post-processing (`fill_greeks.py`) interpolates prices, fills Greeks/IV, recalculates NaN%, and exports a filled CSV/Excel.
- Helper modules for historical/expired option discovery and strike-window optimization.

## Prerequisites
- Python 3.10+ recommended.
- LSEG Data Library credentials available via an app key environment variable (default name: `EIKON_APP_KEY`).
- Install deps: `pip install -r requirements.txt`.

## Configure
Edit [config/settings.yaml](config/settings.yaml):
- `tickers`: list of RICs (e.g., `AAPL.O`).
- `maturity_dates`: option expiry dates (YYYY-MM-DD).
- `settings`: tuning knobs such as `lookback_trading_days` (~60), `strikes_around_atm`, `strike_increment`, `max_nan_percent`, `volume_fields`, and the env var name for the app key.
- `output`: `directory` and `filename` for the raw CSV.

## Run the time-series fetch
- Export your app key: `export EIKON_APP_KEY=<your_key>` (or the env var named in config).
- Run: `python main.py`
  - Uses the default config path `config/settings.yaml`.
  - Appends each ticker/expiry block to `data/output/options_timeseries.csv` as it finishes (skip-existing enabled to avoid duplicates).

## Post-process and fill Greeks
- After a fetch completes, run: `python fill_greeks.py`
  - Reads `data/output/options_timeseries.csv`.
  - Outputs `data/output/options_timeseries_filled.csv` and, when feasible, a formatted Excel file.

## Data layout
See [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md) for column definitions and interpolation/computation flags. Historical discovery utilities and field references are in [docs/HISTORICAL_OPTIONS_DATA.md](docs/HISTORICAL_OPTIONS_DATA.md).

## Key modules
- Time-series pipeline: [src/timeseries_pipeline.py](src/timeseries_pipeline.py)
- Post-processing & Greeks: [fill_greeks.py](fill_greeks.py), [src/greeks_calculator.py](src/greeks_calculator.py)
- Historical discovery/fetch helpers: [src/historical_options.py](src/historical_options.py), [src/historical_pipeline.py](src/historical_pipeline.py)
- Utilities & stock prices: [src/utils.py](src/utils.py), [src/stock_price.py](src/stock_price.py)

## Troubleshooting
- Empty output: confirm the app key env var is set and LSEG session can open; check for rate limiting in logs.
- Missing data for a ticker/expiry: verify the expiry exists for the ticker and that the strike window/NaN threshold is reasonable.
- Large runs: the pipeline writes incrementally—rerun safely; already-fetched ticker/expiry pairs are skipped by default.
