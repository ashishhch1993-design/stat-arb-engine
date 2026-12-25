
from pathlib import Path
import yfinance as yf
import pandas as pd


# 1. Define project directories
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


# 2. Define stocks to download
STOCKS = [
    "HDFCBANK.NS",
    "ICICIBANK.NS"
]


# 3. Create download function
def download_data(ticker):

    print(f"\nDownloading data for {ticker}...")

    data = yf.download(
        ticker,
        period="5y",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    # Check whether data was received
    if data.empty:
        raise ValueError(f"No data received for {ticker}")

    # Handle multi-level columns returned by yfinance
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Check required columns
    required_columns = ["Open", "High", "Low", "Close", "Volume"]

    missing_columns = [
        col for col in required_columns if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns for {ticker}: {missing_columns}"
        )

    # Sort dates chronologically
    data = data.sort_index()

    # Check for duplicate dates
    if data.index.has_duplicates:
        raise ValueError(f"Duplicate dates found for {ticker}")

    # Save original downloaded data
    file_path = RAW_DATA_DIR / f"{ticker}.csv"
    data.to_csv(file_path, index_label="Date")

    # Display download summary
    print(f"Saved successfully: {file_path}")
    print(f"Total records: {len(data)}")
    print(f"Date range: {data.index.min()} to {data.index.max()}")
    print(f"Missing values:\n{data.isna().sum()}")


# 4. Download both stocks
if __name__ == "__main__":

    for stock in STOCKS:
        download_data(stock)

    print("\nData download process completed.")
