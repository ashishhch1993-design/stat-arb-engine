
from pathlib import Path
import pandas as pd


# 1. Define project directories
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


# 2. Read both stock datasets
hdfc = pd.read_csv(
    RAW_DATA_DIR / "HDFCBANK.NS.csv",
    index_col="Date",
    parse_dates=True
)

icici = pd.read_csv(
    RAW_DATA_DIR / "ICICIBANK.NS.csv",
    index_col="Date",
    parse_dates=True
)


# 3. Select closing prices
hdfc_close = hdfc["Close"].rename("HDFCBANK")
icici_close = icici["Close"].rename("ICICIBANK")


# 4. Combine both datasets
pair_data = pd.concat(
    [hdfc_close, icici_close],
    axis=1,
    join="inner"
)


# 5. Validate combined dataset
pair_data = pair_data.sort_index()
pair_data = pair_data.dropna()

if pair_data.index.has_duplicates:
    raise ValueError("Duplicate dates found!")

if pair_data.isna().any().any():
    raise ValueError("Missing values found!")


# 6. Save processed dataset
output_file = PROCESSED_DATA_DIR / "pair_data.csv"

pair_data.to_csv(output_file, index_label="Date")


# 7. Display validation summary
print("\nDATA CLEANING COMPLETED")
print("-----------------------")
print("Shape:", pair_data.shape)
print("Columns:", pair_data.columns.tolist())
print("Date range:", pair_data.index.min(), "to", pair_data.index.max())
print("Missing values:", pair_data.isna().sum().sum())
print("Duplicate dates:", pair_data.index.duplicated().sum())
print("\nFirst 5 observations:")
print(pair_data.head())

print(f"\nSaved successfully: {output_file}")
