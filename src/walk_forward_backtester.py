
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FOLDER = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pair_scanner"
)

OUTPUT_FOLDER = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "walk_forward_results"
)

INITIAL_TRAINING_RATIO = 0.60
TEST_WINDOW_RATIO = 0.10

INITIAL_CAPITAL = 100_000
GROSS_NOTIONAL = 100_000

# Illustrative transaction cost, not verified broker charges.
COST_BPS_PER_LEG_PER_SIDE = 5

ENTRY_ZSCORE = 2.0
EXIT_ZSCORE = 0.20
STOP_ZSCORE = 3.0

MIN_TRAINING_ROWS = 200
MIN_TEST_ROWS = 30


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def get_transaction_cost():

    cost_rate = COST_BPS_PER_LEG_PER_SIDE / 10_000

    return GROSS_NOTIONAL * cost_rate


def calculate_max_drawdown(equity_values):

    equity = pd.Series(equity_values, dtype=float)

    running_peak = equity.cummax()

    drawdown = equity - running_peak

    return float(drawdown.min())


def calculate_profit_factor(trades):

    if trades.empty:
        return 0.0

    winning_profit = trades.loc[
        trades["Net_PnL"] > 0,
        "Net_PnL"
    ].sum()

    losing_amount = abs(
        trades.loc[
            trades["Net_PnL"] < 0,
            "Net_PnL"
        ].sum()
    )

    if losing_amount == 0:

        if winning_profit > 0:
            return float("inf")

        return 0.0

    return float(winning_profit / losing_amount)


# ============================================================
# 3. CREATE WALK-FORWARD WINDOWS
# ============================================================

def create_walk_forward_windows(total_rows):

    initial_training_rows = int(
        total_rows * INITIAL_TRAINING_RATIO
    )

    test_window_rows = max(
        int(total_rows * TEST_WINDOW_RATIO),
        1
    )

    windows = []

    fold_number = 1

    test_start = initial_training_rows

    while test_start < total_rows:

        test_end = min(
            test_start + test_window_rows,
            total_rows
        )

        training_start = 0
        training_end = test_start

        training_rows = training_end - training_start

        testing_rows = test_end - test_start

        if (
            training_rows >= MIN_TRAINING_ROWS
            and testing_rows >= MIN_TEST_ROWS
        ):

            windows.append({
                "Fold": fold_number,
                "Train_Start": training_start,
                "Train_End": training_end,
                "Test_Start": test_start,
                "Test_End": test_end
            })

            fold_number += 1

        test_start = test_end

    return windows


# ============================================================
# 4. BACKTEST ONE FOLD
# ============================================================

def backtest_one_fold(
    pair_name,
    df,
    stock1,
    stock2,
    window
):

    fold_number = window["Fold"]

    training = (
        df.iloc[
            window["Train_Start"]:window["Train_End"]
        ]
        .copy()
    )

    testing = (
        df.iloc[
            window["Test_Start"]:window["Test_End"]
        ]
        .copy()
        .reset_index(drop=True)
    )

    if len(training) < MIN_TRAINING_ROWS:
        raise ValueError("Insufficient training data.")

    if len(testing) < MIN_TEST_ROWS:
        raise ValueError("Insufficient testing data.")

    # --------------------------------------------------------
    # A. ESTIMATE PARAMETERS ON TRAINING DATA ONLY
    # --------------------------------------------------------

    log_stock1 = np.log(
        training[stock1].to_numpy()
    )

    log_stock2 = np.log(
        training[stock2].to_numpy()
    )

    hedge_ratio, intercept = np.polyfit(
        log_stock2,
        log_stock1,
        1
    )

    if hedge_ratio <= 0:

        return {
            "summary": {
                "Pair": pair_name,
                "Fold": fold_number,
                "Status": "EXCLUDED - NEGATIVE HEDGE RATIO",
                "Training_Rows": len(training),
                "Testing_Rows": len(testing),
                "Hedge_Ratio": hedge_ratio,
                "Total_Trades": 0,
                "Closed_Trades": 0,
                "Open_Trades": 0
            },
            "trades": [],
            "equity": []
        }

    training_spread = (
        log_stock1
        - (
            intercept
            + hedge_ratio * log_stock2
        )
    )

    spread_mean = float(
        np.mean(training_spread)
    )

    spread_std = float(
        np.std(training_spread, ddof=1)
    )

    if not np.isfinite(spread_std) or spread_std <= 0:
        raise ValueError("Invalid training spread standard deviation.")

    # --------------------------------------------------------
    # B. CALCULATE TESTING Z-SCORES
    # --------------------------------------------------------

    test_log_stock1 = np.log(
        testing[stock1].to_numpy()
    )

    test_log_stock2 = np.log(
        testing[stock2].to_numpy()
    )

    test_spread = (
        test_log_stock1
        - (
            intercept
            + hedge_ratio * test_log_stock2
        )
    )

    testing["Spread"] = test_spread

    testing["Z_Score"] = (
        test_spread - spread_mean
    ) / spread_std

    testing["Return_1"] = (
        testing[stock1].pct_change()
    )

    testing["Return_2"] = (
        testing[stock2].pct_change()
    )

    testing["Pair_Return"] = (
        testing["Return_1"]
        - hedge_ratio * testing["Return_2"]
    ) / (1 + hedge_ratio)

    # --------------------------------------------------------
    # C. INITIALISE FOLD ACCOUNTING
    # --------------------------------------------------------

    position = 0

    current_trade = None

    trades = []

    equity_records = []

    realised_net_pnl = 0.0

    one_side_cost = get_transaction_cost()

    first_date = testing.loc[0, "Date"]

    equity_records.append({
        "Pair": pair_name,
        "Fold": fold_number,
        "Date": first_date,
        "Daily_Gross_PnL": 0.0,
        "Daily_Realised_Net_PnL": 0.0,
        "Cumulative_Realised_Net_PnL": 0.0,
        "Open_Gross_Unrealised_PnL": 0.0,
        "Open_Entry_Costs": 0.0,
        "Mark_To_Market_Equity": INITIAL_CAPITAL
    })

    # --------------------------------------------------------
    # D. RUN TESTING PERIOD
    # --------------------------------------------------------

    for i in range(1, len(testing)):

        current_date = testing.loc[i, "Date"]

        previous_z = float(
            testing.loc[i - 1, "Z_Score"]
        )

        daily_gross_pnl = 0.0

        daily_realised_net_pnl = 0.0

        trade_closed_today = False

        # ----------------------------------------------------
        # 1. UPDATE EXISTING POSITION
        # ----------------------------------------------------

        if position != 0 and current_trade is not None:

            pair_return = testing.loc[i, "Pair_Return"]

            if pd.notna(pair_return):

                directional_return = (
                    position * float(pair_return)
                )

                interval_pnl = (
                    GROSS_NOTIONAL
                    * directional_return
                )

                current_trade["Gross_PnL"] += interval_pnl

                current_trade["Holding_Days"] += 1

                daily_gross_pnl += interval_pnl

        # ----------------------------------------------------
        # 2. CHECK EXIT
        # ----------------------------------------------------

        exit_reason = None

        if position == 1:

            if previous_z <= -STOP_ZSCORE:

                exit_reason = "STOP LOSS"

            elif abs(previous_z) <= EXIT_ZSCORE:

                exit_reason = "MEAN REVERSION"

        elif position == -1:

            if previous_z >= STOP_ZSCORE:

                exit_reason = "STOP LOSS"

            elif abs(previous_z) <= EXIT_ZSCORE:

                exit_reason = "MEAN REVERSION"

        if exit_reason is not None:

            current_trade["Exit_Date"] = current_date

            current_trade["Exit_ZScore"] = previous_z

            current_trade["Exit_Reason"] = exit_reason

            current_trade["Exit_Cost"] = one_side_cost

            current_trade["Transaction_Cost"] += one_side_cost

            current_trade["Net_PnL"] = (
                current_trade["Gross_PnL"]
                - current_trade["Transaction_Cost"]
            )

            current_trade["Status"] = "CLOSED"

            realised_net_pnl += current_trade["Net_PnL"]

            daily_realised_net_pnl += (
                current_trade["Net_PnL"]
            )

            trades.append(current_trade)

            current_trade = None

            position = 0

            trade_closed_today = True

        # ----------------------------------------------------
        # 3. CHECK ENTRY
        # ----------------------------------------------------

        # Do not reopen on the same day as an exit.
        if position == 0 and not trade_closed_today:

            new_position = 0

            direction = None

            if previous_z >= ENTRY_ZSCORE:

                new_position = -1

                direction = "SHORT SPREAD"

            elif previous_z <= -ENTRY_ZSCORE:

                new_position = 1

                direction = "LONG SPREAD"

            if new_position != 0:

                position = new_position

                current_trade = {
                    "Pair": pair_name,
                    "Fold": fold_number,
                    "Direction": direction,
                    "Entry_Date": current_date,
                    "Entry_ZScore": previous_z,
                    "Exit_Date": None,
                    "Exit_ZScore": None,
                    "Exit_Reason": None,
                    "Gross_PnL": 0.0,
                    "Entry_Cost": one_side_cost,
                    "Exit_Cost": 0.0,
                    "Transaction_Cost": one_side_cost,
                    "Net_PnL": None,
                    "Estimated_Net_PnL_If_Closed": None,
                    "Holding_Days": 0,
                    "Status": "OPEN"
                }

        # ----------------------------------------------------
        # 4. CALCULATE MARK-TO-MARKET EQUITY
        # ----------------------------------------------------

        open_gross = 0.0

        open_entry_costs = 0.0

        if current_trade is not None:

            open_gross = current_trade["Gross_PnL"]

            open_entry_costs = current_trade["Entry_Cost"]

        mark_to_market_equity = (
            INITIAL_CAPITAL
            + realised_net_pnl
            + open_gross
            - open_entry_costs
        )

        equity_records.append({
            "Pair": pair_name,
            "Fold": fold_number,
            "Date": current_date,
            "Daily_Gross_PnL": daily_gross_pnl,
            "Daily_Realised_Net_PnL": daily_realised_net_pnl,
            "Cumulative_Realised_Net_PnL": realised_net_pnl,
            "Open_Gross_Unrealised_PnL": open_gross,
            "Open_Entry_Costs": open_entry_costs,
            "Mark_To_Market_Equity": mark_to_market_equity
        })

    # --------------------------------------------------------
    # E. SAVE ANY OPEN TRADE
    # --------------------------------------------------------

    if current_trade is not None:

        current_trade["Exit_Reason"] = "OPEN AT FOLD END"

        current_trade["Estimated_Exit_Cost"] = one_side_cost

        current_trade["Estimated_Net_PnL_If_Closed"] = (
            current_trade["Gross_PnL"]
            - current_trade["Transaction_Cost"]
            - one_side_cost
        )

        current_trade["Status"] = "OPEN"

        trades.append(current_trade)

    # --------------------------------------------------------
    # F. CALCULATE FOLD PERFORMANCE
    # --------------------------------------------------------

    trade_df = pd.DataFrame(trades)

    if trade_df.empty:

        closed_trades = pd.DataFrame()

        open_trades = pd.DataFrame()

    else:

        closed_trades = trade_df[
            trade_df["Status"] == "CLOSED"
        ].copy()

        open_trades = trade_df[
            trade_df["Status"] == "OPEN"
        ].copy()

    closed_count = len(closed_trades)

    open_count = len(open_trades)

    wins = (
        int((closed_trades["Net_PnL"] > 0).sum())
        if closed_count else 0
    )

    losses = (
        int((closed_trades["Net_PnL"] < 0).sum())
        if closed_count else 0
    )

    win_rate = (
        wins / closed_count * 100
        if closed_count else 0.0
    )

    realised_gross = (
        float(closed_trades["Gross_PnL"].sum())
        if closed_count else 0.0
    )

    realised_costs = (
        float(closed_trades["Transaction_Cost"].sum())
        if closed_count else 0.0
    )

    realised_net = (
        float(closed_trades["Net_PnL"].sum())
        if closed_count else 0.0
    )

    open_gross = (
        float(open_trades["Gross_PnL"].sum())
        if open_count else 0.0
    )

    open_entry_costs = (
        float(open_trades["Entry_Cost"].sum())
        if open_count else 0.0
    )

    estimated_open_exit_costs = (
        one_side_cost * open_count
    )

    estimated_open_net = (
        open_gross
        - open_entry_costs
        - estimated_open_exit_costs
    )

    expectancy = (
        float(closed_trades["Net_PnL"].mean())
        if closed_count else 0.0
    )

    average_holding = (
        float(closed_trades["Holding_Days"].mean())
        if closed_count else 0.0
    )

    profit_factor = calculate_profit_factor(
        closed_trades
    )

    equity_df = pd.DataFrame(equity_records)

    max_drawdown = calculate_max_drawdown(
        equity_df["Mark_To_Market_Equity"]
    )

    ending_equity = float(
        equity_df["Mark_To_Market_Equity"].iloc[-1]
    )

    summary = {
        "Pair": pair_name,
        "Fold": fold_number,
        "Status": "ANALYSED",
        "Training_Start": training["Date"].min(),
        "Training_End": training["Date"].max(),
        "Testing_Start": testing["Date"].min(),
        "Testing_End": testing["Date"].max(),
        "Training_Rows": len(training),
        "Testing_Rows": len(testing),
        "Hedge_Ratio": hedge_ratio,
        "Spread_Mean": spread_mean,
        "Spread_Std": spread_std,
        "Total_Trades": len(trade_df),
        "Closed_Trades": closed_count,
        "Open_Trades": open_count,
        "Wins": wins,
        "Losses": losses,
        "Win_Rate_Percent": win_rate,
        "Realised_Gross_PnL": realised_gross,
        "Realised_Transaction_Costs": realised_costs,
        "Realised_Net_PnL": realised_net,
        "Open_Gross_Unrealised_PnL": open_gross,
        "Open_Entry_Costs": open_entry_costs,
        "Estimated_Open_Exit_Costs": estimated_open_exit_costs,
        "Estimated_Open_Net_PnL_If_Closed": estimated_open_net,
        "Expectancy_Per_Closed_Trade": expectancy,
        "Average_Holding_Days": average_holding,
        "Profit_Factor": profit_factor,
        "Maximum_Drawdown": max_drawdown,
        "Ending_Mark_To_Market_Equity": ending_equity
    }

    return {
        "summary": summary,
        "trades": trades,
        "equity": equity_records
    }


# ============================================================
# 5. RUN WALK-FORWARD TESTING FOR ONE PAIR
# ============================================================

def backtest_pair(file_path):

    pair_name = file_path.stem

    df = pd.read_csv(file_path)

    if "Date" not in df.columns:
        raise ValueError("Date column is missing.")

    df["Date"] = pd.to_datetime(df["Date"])

    price_columns = [
        column for column in df.columns
        if column != "Date"
    ]

    if len(price_columns) != 2:
        raise ValueError("Expected exactly two price columns.")

    stock1, stock2 = price_columns

    df[stock1] = pd.to_numeric(df[stock1], errors="coerce")

    df[stock2] = pd.to_numeric(df[stock2], errors="coerce")

    df = (
        df[["Date", stock1, stock2]]
        .dropna()
        .sort_values("Date")
        .drop_duplicates(subset="Date")
        .reset_index(drop=True)
    )

    if (df[[stock1, stock2]] <= 0).any().any():
        raise ValueError("Prices must be positive.")

    windows = create_walk_forward_windows(len(df))

    if not windows:
        raise ValueError("No valid walk-forward windows.")

    pair_summaries = []

    pair_trades = []

    pair_equity = []

    for window in windows:

        print(
            f"  Fold {window['Fold']}: "
            f"training rows "
            f"{window['Train_End'] - window['Train_Start']}, "
            f"testing rows "
            f"{window['Test_End'] - window['Test_Start']}"
        )

        result = backtest_one_fold(
            pair_name,
            df,
            stock1,
            stock2,
            window
        )

        pair_summaries.append(result["summary"])

        pair_trades.extend(result["trades"])

        pair_equity.extend(result["equity"])

    return {
        "summaries": pair_summaries,
        "trades": pair_trades,
        "equity": pair_equity
    }


# ============================================================
# 6. CREATE OVERALL PAIR SUMMARY
# ============================================================

def create_pair_summary(fold_summary_df):

    results = []

    if fold_summary_df.empty:
        return pd.DataFrame()

    for pair_name, group in fold_summary_df.groupby("Pair"):

        valid_folds = group[
            group["Status"] == "ANALYSED"
        ].copy()

        if valid_folds.empty:
            continue

        closed_trades = int(
            valid_folds["Closed_Trades"].sum()
        )

        wins = int(valid_folds["Wins"].sum())

        losses = int(valid_folds["Losses"].sum())

        realised_net = float(
            valid_folds["Realised_Net_PnL"].sum()
        )

        realised_gross = float(
            valid_folds["Realised_Gross_PnL"].sum()
        )

        realised_costs = float(
            valid_folds["Realised_Transaction_Costs"].sum()
        )

        open_gross = float(
            valid_folds["Open_Gross_Unrealised_PnL"].sum()
        )

        open_entry_costs = float(
            valid_folds["Open_Entry_Costs"].sum()
        )

        estimated_open_exit_costs = float(
            valid_folds["Estimated_Open_Exit_Costs"].sum()
        )

        estimated_open_net = (
            open_gross
            - open_entry_costs
            - estimated_open_exit_costs
        )

        total_trades = int(
            valid_folds["Total_Trades"].sum()
        )

        open_trades = int(
            valid_folds["Open_Trades"].sum()
        )

        win_rate = (
            wins / closed_trades * 100
            if closed_trades else 0.0
        )

        expectancy = (
            realised_net / closed_trades
            if closed_trades else 0.0
        )

        # Aggregate profit factor across all closed trades
        # is calculated later from the full trade ledger.

        results.append({
            "Pair": pair_name,
            "Valid_Folds": len(valid_folds),
            "Total_Trades": total_trades,
            "Closed_Trades": closed_trades,
            "Open_Trades": open_trades,
            "Wins": wins,
            "Losses": losses,
            "Win_Rate_Percent": win_rate,
            "Realised_Gross_PnL": realised_gross,
            "Realised_Transaction_Costs": realised_costs,
            "Realised_Net_PnL": realised_net,
            "Open_Gross_Unrealised_PnL": open_gross,
            "Estimated_Open_Net_PnL_If_Closed": estimated_open_net,
            "Expectancy_Per_Closed_Trade": expectancy,
            "Positive_Folds": int(
                (valid_folds["Realised_Net_PnL"] > 0).sum()
            ),
            "Negative_Folds": int(
                (valid_folds["Realised_Net_PnL"] < 0).sum()
            ),
            "Average_Fold_Net_PnL": float(
                valid_folds["Realised_Net_PnL"].mean()
            )
        })

    return pd.DataFrame(results)


# ============================================================
# 7. MAIN FUNCTION
# ============================================================

def main():

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    files = sorted(
        INPUT_FOLDER.glob("*.csv")
    )

    if not files:

        print("No pair datasets found.")

        return

    print("=" * 75)

    print("STAT-ARB ENGINE - WALK-FORWARD BACKTESTER")

    print("=" * 75)

    print(f"Pairs found: {len(files)}")

    print(
        f"Initial training ratio: "
        f"{INITIAL_TRAINING_RATIO:.0%}"
    )

    print(
        f"Test window ratio: "
        f"{TEST_WINDOW_RATIO:.0%}"
    )

    print()

    all_summaries = []

    all_trades = []

    all_equity = []

    failures = []

    for file_path in files:

        print("=" * 75)

        print(f"PAIR: {file_path.stem}")

        print("=" * 75)

        try:

            result = backtest_pair(file_path)

            all_summaries.extend(
                result["summaries"]
            )

            all_trades.extend(
                result["trades"]
            )

            all_equity.extend(
                result["equity"]
            )

            print(
                f"Completed folds: "
                f"{len(result['summaries'])}"
            )

            print()

        except Exception as error:

            failures.append({
                "Pair": file_path.stem,
                "Error": str(error)
            })

            print(f"FAILED: {error}")

            print()

    # --------------------------------------------------------
    # SAVE FOLD SUMMARY
    # --------------------------------------------------------

    if all_summaries:

        fold_summary_df = pd.DataFrame(
            all_summaries
        )

        fold_summary_path = (
            OUTPUT_FOLDER
            / "walk_forward_fold_summary.csv"
        )

        fold_summary_df.to_csv(
            fold_summary_path,
            index=False
        )

        print(
            f"Fold summary saved: {fold_summary_path}"
        )

        # ----------------------------------------------------
        # SAVE OVERALL PAIR SUMMARY
        # ----------------------------------------------------

        pair_summary_df = create_pair_summary(
            fold_summary_df
        )

        if not pair_summary_df.empty:

            # Calculate profit factor from all closed trades.
            trades_df = pd.DataFrame(all_trades)

            for index, row in pair_summary_df.iterrows():

                pair_name = row["Pair"]

                if not trades_df.empty:

                    pair_closed = trades_df[
                        (trades_df["Pair"] == pair_name)
                        & (trades_df["Status"] == "CLOSED")
                    ]

                    pair_summary_df.loc[
                        index,
                        "Profit_Factor"
                    ] = calculate_profit_factor(
                        pair_closed
                    )

                else:

                    pair_summary_df.loc[
                        index,
                        "Profit_Factor"
                    ] = 0.0

            pair_summary_df = pair_summary_df.sort_values(
                by="Realised_Net_PnL",
                ascending=False
            )

            pair_summary_df.insert(
                0,
                "Rank",
                range(1, len(pair_summary_df) + 1)
            )

            pair_summary_path = (
                OUTPUT_FOLDER
                / "walk_forward_pair_summary.csv"
            )

            pair_summary_df.to_csv(
                pair_summary_path,
                index=False
            )

            print(
                f"Pair summary saved: {pair_summary_path}"
            )

            print()

            print("=" * 100)

            print("WALK-FORWARD PAIR PERFORMANCE")

            print("=" * 100)

            display_columns = [
                "Rank",
                "Pair",
                "Valid_Folds",
                "Closed_Trades",
                "Win_Rate_Percent",
                "Realised_Net_PnL",
                "Positive_Folds",
                "Negative_Folds",
                "Profit_Factor"
            ]

            print(
                pair_summary_df[
                    display_columns
                ].to_string(index=False)
            )

    # --------------------------------------------------------
    # SAVE TRADE LEDGER
    # --------------------------------------------------------

    if all_trades:

        trades_df = pd.DataFrame(all_trades)

        trades_path = (
            OUTPUT_FOLDER
            / "walk_forward_trades.csv"
        )

        trades_df.to_csv(
            trades_path,
            index=False
        )

        print()

        print(f"Trade ledger saved: {trades_path}")

    # --------------------------------------------------------
    # SAVE DAILY EQUITY
    # --------------------------------------------------------

    if all_equity:

        equity_df = pd.DataFrame(all_equity)

        equity_path = (
            OUTPUT_FOLDER
            / "walk_forward_daily_equity.csv"
        )

        equity_df.to_csv(
            equity_path,
            index=False
        )

        print(
            f"Daily equity saved: {equity_path}"
        )

    # --------------------------------------------------------
    # SAVE FAILURES
    # --------------------------------------------------------

    if failures:

        failures_df = pd.DataFrame(failures)

        failures_path = (
            OUTPUT_FOLDER
            / "walk_forward_failures.csv"
        )

        failures_df.to_csv(
            failures_path,
            index=False
        )

        print(
            f"Failure report saved: {failures_path}"
        )

    print()

    print("=" * 75)

    print("WALK-FORWARD BACKTEST COMPLETED")

    print(f"Pairs processed: {len(files)}")

    print(f"Pairs failed: {len(failures)}")

    print("=" * 75)


if __name__ == "__main__":

    main()
