
from pathlib import Path
import yfinance as yf
import pandas as pd

from src.pair_config import (
    PAIR_UNIVERSE,
    LOOKBACK_PERIOD,
    DATA_INTERVAL,
    EXCHANGE_SUFFIX
)

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "pair_scanner"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


def download_stock_data(symbol):

    ticker = symbol + EXCHANGE_SUFFIX

    print(f"\nDownloading {ticker}...")

    data = yf.download(
        ticker,
        period=LOOKBACK_PERIOD,
        interval=DATA_INTERVAL,
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        print(f"WARNING: No data received for {ticker}")
        return None

    # Handle newer yfinance multi-level column format
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    if "Close" not in data.columns:
        print(f"WARNING: Close price missing for {ticker}")
        return None

    result = data[["Close"]].copy()

    result.columns = [symbol]

    result.index = pd.to_datetime(result.index)
    result.index.name = "Date"

    result = result.dropna()

    output_file = RAW_DATA_DIR / f"{symbol}.csv"

    result.to_csv(output_file)

    print(f"Saved: {output_file}")
    print(f"Rows downloaded: {len(result)}")

    return result


def main():

    # Collect unique stocks from all pairs
    stocks = sorted({
        stock
        for pair in PAIR_UNIVERSE
        for stock in pair
    })

    print("=" * 50)
    print("STAT-ARB ENGINE - MULTI-PAIR DATA DOWNLOADER")
    print("=" * 50)

    print(f"Total pairs: {len(PAIR_UNIVERSE)}")
    print(f"Unique stocks: {len(stocks)}")

    successful = []
    failed = []

    for stock in stocks:

        result = download_stock_data(stock)

        if result is not None:
            successful.append(stock)
        else:
            failed.append(stock)

    print("\n" + "=" * 50)
    print("DOWNLOAD SUMMARY")
    print("=" * 50)

    print(f"Successful downloads: {len(successful)}")
    print(f"Failed downloads: {len(failed)}")

    if failed:
        print("\nFailed stocks:")
        print(failed)

    print("\nDownloader completed.")


if __name__ == "__main__":
    main()
