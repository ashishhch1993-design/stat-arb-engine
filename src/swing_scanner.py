
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.stats.multitest import multipletests


# ============================================================
# STAT-ARB ENGINE
# REFINED SWING TRADING STATISTICAL SCANNER
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pair_scanner"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "scanner_results"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAINING_RATIO = 0.80

SIGNIFICANCE_LEVEL = 0.05

MINIMUM_OBSERVATIONS = 100


# ============================================================
# FUNCTION 1: SAFE ADF TEST
# Uses standard tuple output, not result-object attributes
# ============================================================

def run_adf_test(series):

    clean_series = pd.Series(series).dropna().astype(float)

    if len(clean_series) < 20:
        raise ValueError("Insufficient observations for ADF test")

    if clean_series.nunique() < 2:
        raise ValueError("ADF cannot be performed on a constant series")

    # result_object=False guarantees standard tuple output
    result = adfuller(
        clean_series,
        autolag="AIC",
        result_object=False
    )

    adf_statistic = float(result[0])
    adf_pvalue = float(result[1])

    return adf_statistic, adf_pvalue


# ============================================================
# FUNCTION 2: ANALYSE ONE PAIR
# ============================================================

def analyse_pair(stock_1, stock_2):

    pair_name = f"{stock_1}_{stock_2}"

    file_path = DATA_DIR / f"{pair_name}.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    df = pd.read_csv(file_path)

    required_columns = ["Date", stock_1, stock_2]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df[stock_1] = pd.to_numeric(
        df[stock_1],
        errors="coerce"
    )

    df[stock_2] = pd.to_numeric(
        df[stock_2],
        errors="coerce"
    )

    df = (
        df.dropna()
        .drop_duplicates(subset="Date")
        .sort_values("Date")
        .reset_index(drop=True)
    )

    if len(df) < MINIMUM_OBSERVATIONS:
        raise ValueError("Insufficient valid observations")

    if (df[[stock_1, stock_2]] <= 0).any().any():
        raise ValueError("Stock prices must be positive")

    # --------------------------------------------------------
    # 1. CHRONOLOGICAL TRAINING / TEST SPLIT
    # --------------------------------------------------------

    split_index = int(len(df) * TRAINING_RATIO)

    train = df.iloc[:split_index].copy()
    test = df.iloc[split_index:].copy()

    if len(train) < 50 or len(test) < 20:
        raise ValueError("Training or test sample is too small")

    # --------------------------------------------------------
    # 2. LOG PRICE CALCULATION
    # --------------------------------------------------------

    train_log_1 = np.log(train[stock_1])
    train_log_2 = np.log(train[stock_2])

    test_log_1 = np.log(test[stock_1])
    test_log_2 = np.log(test[stock_2])

    # --------------------------------------------------------
    # 3. RETURNS CORRELATION
    # --------------------------------------------------------

    returns_1 = train[stock_1].pct_change()
    returns_2 = train[stock_2].pct_change()

    correlation = returns_1.corr(returns_2)

    if not np.isfinite(correlation):
        raise ValueError("Returns correlation is invalid")

    # --------------------------------------------------------
    # 4. ENGLE-GRANGER COINTEGRATION TEST
    # Training data only
    # --------------------------------------------------------

    coint_stat, coint_pvalue, coint_critical_values = coint(
        train_log_1,
        train_log_2,
        trend="c"
    )

    if not np.isfinite(coint_pvalue):
        raise ValueError("Cointegration p-value is invalid")

    # --------------------------------------------------------
    # 5. HEDGE RATIO AND INTERCEPT
    #
    # Log Stock 1 = Intercept + Beta * Log Stock 2
    # --------------------------------------------------------

    hedge_ratio, intercept = np.polyfit(
        train_log_2.to_numpy(),
        train_log_1.to_numpy(),
        1
    )

    if not np.isfinite(hedge_ratio):
        raise ValueError("Invalid hedge ratio")

    if abs(hedge_ratio) < 1e-10:
        raise ValueError("Hedge ratio is approximately zero")

    # --------------------------------------------------------
    # 6. TRAINING SPREAD
    # --------------------------------------------------------

    train_spread = (
        train_log_1
        - intercept
        - hedge_ratio * train_log_2
    )

    spread_mean = float(train_spread.mean())

    spread_std = float(train_spread.std())

    if not np.isfinite(spread_std) or spread_std <= 0:
        raise ValueError("Invalid spread standard deviation")

    # --------------------------------------------------------
    # 7. ADF TEST ON TRAINING RESIDUAL SPREAD
    # Diagnostic only; cointegration test is primary.
    # --------------------------------------------------------

    adf_stat, adf_pvalue = run_adf_test(train_spread)

    # --------------------------------------------------------
    # 8. OUT-OF-SAMPLE SPREAD
    #
    # Use training hedge ratio and intercept.
    # Do not refit using test data.
    # --------------------------------------------------------

    test_spread = (
        test_log_1
        - intercept
        - hedge_ratio * test_log_2
    )

    test_zscore = (
        test_spread - spread_mean
    ) / spread_std

    # --------------------------------------------------------
    # 9. OUT-OF-SAMPLE ADF DIAGNOSTIC
    # Exploratory only; not used for pair selection.
    # --------------------------------------------------------

    oos_adf_pvalue = np.nan

    if len(test_spread) >= 20:

        try:
            _, oos_adf_pvalue = run_adf_test(test_spread)
        except ValueError:
            pass

    # --------------------------------------------------------
    # 10. HEDGE RATIO CLASSIFICATION
    # --------------------------------------------------------

    if hedge_ratio > 0:
        hedge_ratio_status = "POSITIVE"
    else:
        hedge_ratio_status = "NEGATIVE - REVIEW"

    # --------------------------------------------------------
    # 11. INITIAL STATISTICAL CLASSIFICATION
    # --------------------------------------------------------

    if coint_pvalue < SIGNIFICANCE_LEVEL:

        statistical_status = "COINTEGRATION CANDIDATE"

    elif coint_pvalue < 0.10:

        statistical_status = "FURTHER REVIEW"

    else:

        statistical_status = "NOT QUALIFIED"

    # --------------------------------------------------------
    # 12. SAVE RESULTS
    # --------------------------------------------------------

    result = {

        "Pair": pair_name,

        "Training_Rows": len(train),
        "Test_Rows": len(test),

        "Training_Start": train["Date"].min(),
        "Training_End": train["Date"].max(),

        "Test_Start": test["Date"].min(),
        "Test_End": test["Date"].max(),

        "Returns_Correlation": correlation,

        "Cointegration_Statistic": coint_stat,
        "Cointegration_PValue": coint_pvalue,

        "Hedge_Ratio": hedge_ratio,
        "Hedge_Ratio_Status": hedge_ratio_status,

        "Intercept": intercept,

        "Spread_Mean": spread_mean,
        "Spread_Std": spread_std,

        "ADF_Statistic": adf_stat,
        "ADF_PValue_Diagnostic": adf_pvalue,

        "OOS_ADF_PValue_Exploratory": oos_adf_pvalue,

        "OOS_Last_ZScore": float(test_zscore.iloc[-1]),

        "Statistical_Status": statistical_status
    }

    return result


# ============================================================
# FUNCTION 3: REFINED PAIR CLASSIFICATION
# ============================================================

def classify_pair(row):

    adjusted_pvalue = row["Cointegration_Adjusted_PValue"]

    hedge_ratio = row["Hedge_Ratio"]

    if (
        adjusted_pvalue < 0.05
        and hedge_ratio > 0
    ):

        return "STATISTICALLY QUALIFIED"

    elif (
        adjusted_pvalue < 0.10
        and hedge_ratio > 0
    ):

        return "FURTHER REVIEW"

    else:

        return "NOT QUALIFIED"


# ============================================================
# FUNCTION 4: MAIN SCANNER
# ============================================================

def main():

    from src.pair_config import PAIR_UNIVERSE

    print("=" * 80)
    print("STAT-ARB ENGINE - REFINED SWING PAIR SCANNER")
    print("=" * 80)

    results = []

    failed_pairs = []

    # --------------------------------------------------------
    # ANALYSE ALL CONFIGURED PAIRS
    # --------------------------------------------------------

    for stock_1, stock_2 in PAIR_UNIVERSE:

        pair_name = f"{stock_1}_{stock_2}"

        print(f"\nAnalysing: {pair_name}")

        try:

            result = analyse_pair(stock_1, stock_2)

            results.append(result)

            print(
                f"Correlation: "
                f"{result['Returns_Correlation']:.4f}"
            )

            print(
                f"Cointegration p-value: "
                f"{result['Cointegration_PValue']:.4f}"
            )

            print(
                f"ADF diagnostic p-value: "
                f"{result['ADF_PValue_Diagnostic']:.4f}"
            )

            print(
                f"Hedge ratio: "
                f"{result['Hedge_Ratio']:.4f}"
            )

            print(
                f"Status: "
                f"{result['Statistical_Status']}"
            )

        except Exception as error:

            failed_pairs.append({
                "Pair": pair_name,
                "Error": str(error)
            })

            print(f"ERROR: {error}")

    # --------------------------------------------------------
    # CHECK RESULTS
    # --------------------------------------------------------

    if not results:

        print("\nNo pairs were successfully analysed.")

        if failed_pairs:
            print("\nFailure details:")

            for item in failed_pairs:
                print(item["Pair"], ":", item["Error"])

        return

    # --------------------------------------------------------
    # CREATE RESULTS DATAFRAME
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    # --------------------------------------------------------
    # 13. BENJAMINI-HOCHBERG MULTIPLE-TESTING CORRECTION
    # Applied only to successfully tested pairs.
    # --------------------------------------------------------

    adjusted_pvalues = multipletests(
        results_df["Cointegration_PValue"].to_numpy(),
        method="fdr_bh"
    )[1]

    results_df["Cointegration_Adjusted_PValue"] = adjusted_pvalues

    # --------------------------------------------------------
    # 14. REFINED CLASSIFICATION
    # --------------------------------------------------------

    results_df["Refined_Status"] = results_df.apply(
        classify_pair,
        axis=1
    )

    # --------------------------------------------------------
    # 15. RANKING
    # --------------------------------------------------------

    results_df = results_df.sort_values(
        by="Cointegration_Adjusted_PValue",
        ascending=True
    ).reset_index(drop=True)

    results_df.insert(
        0,
        "Statistical_Rank",
        range(1, len(results_df) + 1)
    )

    # --------------------------------------------------------
    # 16. SAVE RESULTS
    # --------------------------------------------------------

    output_file = OUTPUT_DIR / "swing_scanner_results.csv"

    results_df.to_csv(
        output_file,
        index=False
    )

    # Save failures separately for troubleshooting.
    if failed_pairs:

        failure_file = OUTPUT_DIR / "swing_scanner_failures.csv"

        pd.DataFrame(failed_pairs).to_csv(
            failure_file,
            index=False
        )

    # --------------------------------------------------------
    # 17. DISPLAY FINAL RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 110)
    print("FINAL REFINED SWING SCANNER RESULTS")
    print("=" * 110)

    display_columns = [

        "Statistical_Rank",
        "Pair",
        "Returns_Correlation",
        "Cointegration_PValue",
        "Cointegration_Adjusted_PValue",
        "ADF_PValue_Diagnostic",
        "Hedge_Ratio",
        "Hedge_Ratio_Status",
        "Refined_Status"
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    # --------------------------------------------------------
    # 18. FINAL SUMMARY
    # --------------------------------------------------------

    qualified = (
        results_df["Refined_Status"]
        == "STATISTICALLY QUALIFIED"
    ).sum()

    review = (
        results_df["Refined_Status"]
        == "FURTHER REVIEW"
    ).sum()

    not_qualified = (
        results_df["Refined_Status"]
        == "NOT QUALIFIED"
    ).sum()

    print("\n" + "=" * 80)
    print("SCANNER SUMMARY")
    print("=" * 80)

    print(f"Pairs configured: {len(PAIR_UNIVERSE)}")
    print(f"Pairs successfully analysed: {len(results_df)}")
    print(f"Pairs failed: {len(failed_pairs)}")

    print(f"Statistically qualified: {qualified}")
    print(f"Further review: {review}")
    print(f"Not qualified: {not_qualified}")

    print(f"\nResults saved to:\n{output_file}")

    if failed_pairs:
        print("\nSome pairs failed. Check swing_scanner_failures.csv.")

    print("\nSWING SCANNER COMPLETED.")


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
