"""Entry point for options data retrieval pipeline."""

from pathlib import Path

from src.main_pipeline import run_pipeline, save_output


def main() -> None:
    config_path = Path("config/settings.yaml")
    df = run_pipeline(config_path)
    if df.empty:
        print("No data retrieved; check logs and configuration.")
        return
    output_dir = Path("data/output")
    output_file = save_output(df, output_dir, filename="options_data.csv")
    print(f"Wrote {len(df)} rows to {output_file}")


if __name__ == "__main__":
    main()
