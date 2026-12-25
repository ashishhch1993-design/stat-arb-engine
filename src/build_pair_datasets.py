
from pathlib import Path
import pandas as pd

from src.pair_config import PAIR_UNIVERSE

# ==========================================
# STAT-ARB ENGINE
# MULTI-PAIR DATASET BUILDER
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "pair_scanner"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "pair_scanner"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_stock_data(symbol):

    file_path = RAW_DIR / f"{symbol}.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Missing file: {file_path}")

    df = pd.read_csv(file_path, parse_dates=["Date"])

    df = df[["Date", symbol]].copy()

    df = df.dropna()
    df = df.drop_duplicates(subset="Date")
    df = df.sort_values("Date")

    return df


def build_pair_dataset(stock_1, stock_2):

    # Load individual stock data
    data_1 = load_stock_data(stock_1)
    data_2 = load_stock_data(stock_2)

    # Align both stocks using common trading dates
    pair_data = pd.merge(
        data_1,
        data_2,
        on="Date",
        how="inner"
    )

    pair_data = pair_data.sort_values("Date")
    pair_data = pair_data.dropna()

    # Create pair name
    pair_name = f"{stock_1}_{stock_2}"

    # Save processed dataset
    output_file = OUTPUT_DIR / f"{pair_name}.csv"

    pair_data.to_csv(output_file, index=False)

    print("\n" + "-" * 50)
    print(f"Pair: {pair_name}")
    print(f"Common trading dates: {len(pair_data)}")
    print(f"First date: {pair_data['Date'].min()}")
    print(f"Last date: {pair_data['Date'].max()}")
    print(f"Saved: {output_file}")

    return len(pair_data)


def main():

    print("=" * 60)
    print("STAT-ARB ENGINE - PAIR DATASET BUILDER")
    print("=" * 60)

    successful = 0
    failed = 0

    for stock_1, stock_2 in PAIR_UNIVERSE:

        try:

            rows = build_pair_dataset(stock_1, stock_2)

            if rows > 0:
                successful += 1
            else:
                failed += 1
                print("WARNING: No common trading dates.")

        except Exception as error:

            failed += 1

            print(f"\nERROR: {stock_1} - {stock_2}")
            print(error)

    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)

    print(f"Total pairs: {len(PAIR_UNIVERSE)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    print("\nDataset building completed.")


if __name__ == "__main__":
    main()
