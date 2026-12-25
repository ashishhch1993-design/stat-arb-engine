
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "pair_scanner"


def main():

    files = sorted(DATA_DIR.glob("*.csv"))

    print("=" * 65)
    print("STAT-ARB ENGINE - DATA VALIDATION")
    print("=" * 65)

    print(f"\nTotal CSV files found: {len(files)}")

    if not files:
        print("ERROR: No CSV files found.")
        return

    validation_results = []

    for file in files:

        df = pd.read_csv(file)

        stock = file.stem

        date_column = "Date" if "Date" in df.columns else df.columns[0]

        price_columns = [
            col for col in df.columns
            if col != date_column
        ]

        if len(price_columns) != 1:
            print(f"\n{stock}: INVALID COLUMN STRUCTURE")
            continue

        price_column = price_columns[0]

        df[date_column] = pd.to_datetime(
            df[date_column], errors="coerce"
        )

        df[price_column] = pd.to_numeric(
            df[price_column], errors="coerce"
        )

        total_rows = len(df)
        missing_dates = df[date_column].isna().sum()
        missing_prices = df[price_column].isna().sum()
        duplicate_dates = df[date_column].duplicated().sum()
        invalid_prices = (df[price_column] <= 0).sum()

        valid = (
            total_rows > 0
            and missing_dates == 0
            and missing_prices == 0
            and duplicate_dates == 0
            and invalid_prices == 0
        )

        validation_results.append(valid)

        print(f"\nStock: {stock}")
        print(f"Rows: {total_rows}")
        print(f"First date: {df[date_column].min()}")
        print(f"Last date: {df[date_column].max()}")
        print(f"Missing dates: {missing_dates}")
        print(f"Missing prices: {missing_prices}")
        print(f"Duplicate dates: {duplicate_dates}")
        print(f"Invalid prices: {invalid_prices}")
        print(f"Status: {'PASS' if valid else 'FAIL'}")

    print("\n" + "=" * 65)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Files checked: {len(files)}")
    print(f"Passed: {sum(validation_results)}")
    print(f"Failed: {len(validation_results) - sum(validation_results)}")


if __name__ == "__main__":
    main()
