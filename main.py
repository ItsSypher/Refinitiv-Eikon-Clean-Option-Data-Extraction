"""Entry point for options data retrieval pipeline."""

from pathlib import Path

from src.timeseries_pipeline import run_timeseries_pipeline
from src.utils import load_config


def main() -> None:
    config_path = Path("config/settings.yaml")
    
    # Run pipeline - data is saved incrementally as each ticker/expiry is processed
    df = run_timeseries_pipeline(config_path)
    
    if df.empty:
        print("No data retrieved; check logs and configuration.")
        return
    
    print(f"\nTotal rows in output file: {len(df)}")


if __name__ == "__main__":
    main()
