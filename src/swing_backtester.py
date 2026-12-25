
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FOLDER = PROJECT_ROOT / "data" / "processed" / "pair_scanner"

OUTPUT_FOLDER = (
    PROJECT_ROOT
    / "data" / "processed" / "backtest_results"
)

TRAINING_RATIO = 0.80

INITIAL_CAPITAL_PER_PAIR = 100_000
GROSS_NOTIONAL_PER_TRADE = 100_000

# Illustrative assumption, NOT actual broker charges.
COST_BPS_PER_LEG_PER_SIDE = 5

ENTRY_ZSCORE = 2.0
EXIT_ZSCORE = 0.20
STOP_ZSCORE = 3.0

MIN_TRAINING_ROWS = 200
MIN_TEST_ROWS = 30


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def transaction_cost():

    cost_rate = COST_BPS_PER_LEG_PER_SIDE / 10_000

    # Two legs: one transaction on each leg.
    return GROSS_NOTIONAL_PER_TRADE * cost_rate


def calculate_max_drawdown(equity_values):

    equity = pd.Series(equity_values, dtype=float)

    running_peak = equity.cummax()

    drawdown = equity - running_peak

    return float(drawdown.min())


def calculate_profit_factor(closed_trades):

    if closed_trades.empty:
        return 0.0

    winning_profit = closed_trades.loc[
        closed_trades["Net_PnL"] > 0,
        "Net_PnL"
    ].sum()

    losing_amount = abs(
        closed_trades.loc[
            closed_trades["Net_PnL"] < 0,
            "Net_PnL"
        ].sum()
    )

    if losing_amount == 0:

        if winning_profit > 0:
            return float("inf")

        return 0.0

    return float(winning_profit / losing_amount)


# ============================================================
# 3. BACKTEST ONE PAIR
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

    total_rows = len(df)

    split_index = int(total_rows * TRAINING_RATIO)

    training = df.iloc[:split_index].copy()

    testing = (
        df.iloc[split_index:]
        .copy()
        .reset_index(drop=True)
    )

    if len(training) < MIN_TRAINING_ROWS:
        raise ValueError("Insufficient training rows.")

    if len(testing) < MIN_TEST_ROWS:
        raise ValueError("Insufficient testing rows.")

    # --------------------------------------------------------
    # A. ESTIMATE PARAMETERS USING TRAINING DATA ONLY
    # --------------------------------------------------------

    log_stock1 = np.log(training[stock1].to_numpy())
    log_stock2 = np.log(training[stock2].to_numpy())

    hedge_ratio, intercept = np.polyfit(
        log_stock2,
        log_stock1,
        1
    )

    if hedge_ratio <= 0:

        return {
            "summary": {
                "Pair": pair_name,
                "Status": "EXCLUDED - NEGATIVE HEDGE RATIO",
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
        - (intercept + hedge_ratio * log_stock2)
    )

    spread_mean = float(np.mean(training_spread))

    spread_std = float(
        np.std(training_spread, ddof=1)
    )

    if not np.isfinite(spread_std) or spread_std == 0:
        raise ValueError("Invalid spread standard deviation.")

    # --------------------------------------------------------
    # B. OUT-OF-SAMPLE Z-SCORE
    # --------------------------------------------------------

    test_log_stock1 = np.log(testing[stock1].to_numpy())

    test_log_stock2 = np.log(testing[stock2].to_numpy())

    test_spread = (
        test_log_stock1
        - (intercept + hedge_ratio * test_log_stock2)
    )

    testing["Spread"] = test_spread

    testing["Z_Score"] = (
        test_spread - spread_mean
    ) / spread_std

    testing["Return_1"] = testing[stock1].pct_change()

    testing["Return_2"] = testing[stock2].pct_change()

    # Pair return for normalised gross exposure.
    testing["Pair_Return"] = (
        testing["Return_1"]
        - hedge_ratio * testing["Return_2"]
    ) / (1 + hedge_ratio)

    # --------------------------------------------------------
    # C. INITIALISE ACCOUNTING
    # --------------------------------------------------------

    position = 0

    current_trade = None

    trades = []

    equity_records = []

    realised_net_pnl = 0.0

    one_side_cost = transaction_cost()

    # Record initial equity before the first test observation.
    first_test_date = testing.loc[0, "Date"]

    equity_records.append({
        "Date": first_test_date,
        "Daily_Gross_PnL": 0.0,
        "Daily_Realised_Net_PnL": 0.0,
        "Realised_Net_PnL_Cumulative": 0.0,
        "Open_Gross_Unrealised_PnL": 0.0,
        "Open_Entry_Costs": 0.0,
        "Estimated_Open_Exit_Costs": 0.0,
        "Mark_To_Market_Equity": INITIAL_CAPITAL_PER_PAIR
    })

    # --------------------------------------------------------
    # D. SIMULATE TRADES
    # --------------------------------------------------------

    for i in range(1, len(testing)):

        current_date = testing.loc[i, "Date"]

        previous_z = float(
            testing.loc[i - 1, "Z_Score"]
        )

        daily_gross_pnl = 0.0

        daily_realised_pnl = 0.0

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

                # Fixed initial gross notional assumption.
                interval_pnl = (
                    GROSS_NOTIONAL_PER_TRADE
                    * directional_return
                )

                current_trade["Gross_PnL"] += interval_pnl

                current_trade["Holding_Days"] += 1

                daily_gross_pnl += interval_pnl

        # ----------------------------------------------------
        # 2. CHECK EXIT CONDITIONS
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

            # Realised P&L is booked only on exit.
            realised_net_pnl += current_trade["Net_PnL"]

            daily_realised_pnl += current_trade["Net_PnL"]

            trades.append(current_trade)

            current_trade = None

            position = 0

            trade_closed_today = True

        # ----------------------------------------------------
        # 3. ENTRY CONDITIONS
        # ----------------------------------------------------

        # No same-day re-entry after an exit.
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
                    "Estimated_Exit_Cost": None,
                    "Estimated_Net_PnL_If_Closed": None,
                    "Holding_Days": 0,
                    "Status": "OPEN"
                }

        # ----------------------------------------------------
        # 4. CALCULATE OPEN POSITION VALUE
        # ----------------------------------------------------

        open_gross_pnl = 0.0

        open_entry_costs = 0.0

        estimated_open_exit_costs = 0.0

        if current_trade is not None:

            open_gross_pnl = current_trade["Gross_PnL"]

            open_entry_costs = (
                current_trade["Entry_Cost"]
            )

            estimated_open_exit_costs = one_side_cost

        # ----------------------------------------------------
        # 5. CALCULATE EQUITY WITHOUT DOUBLE COUNTING
        # ----------------------------------------------------

        mark_to_market_equity = (
            INITIAL_CAPITAL_PER_PAIR
            + realised_net_pnl
            + open_gross_pnl
            - open_entry_costs
        )

        equity_records.append({
            "Date": current_date,
            "Daily_Gross_PnL": daily_gross_pnl,
            "Daily_Realised_Net_PnL": daily_realised_pnl,
            "Realised_Net_PnL_Cumulative": realised_net_pnl,
            "Open_Gross_Unrealised_PnL": open_gross_pnl,
            "Open_Entry_Costs": open_entry_costs,
            "Estimated_Open_Exit_Costs": estimated_open_exit_costs,
            "Mark_To_Market_Equity": mark_to_market_equity
        })

    # --------------------------------------------------------
    # E. RECORD OPEN TRADE
    # --------------------------------------------------------

    if current_trade is not None:

        current_trade["Exit_Reason"] = "STILL OPEN"

        current_trade["Estimated_Exit_Cost"] = one_side_cost

        current_trade["Estimated_Net_PnL_If_Closed"] = (
            current_trade["Gross_PnL"]
            - current_trade["Transaction_Cost"]
            - one_side_cost
        )

        current_trade["Status"] = "OPEN"

        trades.append(current_trade)

    # --------------------------------------------------------
    # F. CALCULATE PERFORMANCE METRICS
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

    total_trades = len(trade_df)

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

    open_entry_costs_total = (
        float(open_trades["Entry_Cost"].sum())
        if open_count else 0.0
    )

    estimated_open_exit_costs_total = (
        one_side_cost * open_count
    )

    estimated_open_net_if_closed = (
        open_gross
        - open_entry_costs_total
        - estimated_open_exit_costs_total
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
        "Status": "ANALYSED",
        "Training_Rows": len(training),
        "Testing_Rows": len(testing),
        "Test_Start": testing["Date"].min(),
        "Test_End": testing["Date"].max(),
        "Hedge_Ratio": hedge_ratio,
        "Spread_Mean": spread_mean,
        "Spread_Std": spread_std,
        "Total_Trades": total_trades,
        "Closed_Trades": closed_count,
        "Open_Trades": open_count,
        "Wins": wins,
        "Losses": losses,
        "Win_Rate_Percent": win_rate,
        "Realised_Gross_PnL": realised_gross,
        "Realised_Transaction_Costs": realised_costs,
        "Realised_Net_PnL": realised_net,
        "Open_Gross_Unrealised_PnL": open_gross,
        "Open_Entry_Costs": open_entry_costs_total,
        "Estimated_Open_Exit_Costs": estimated_open_exit_costs_total,
        "Estimated_Open_Net_PnL_If_Closed": estimated_open_net_if_closed,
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
# 4. RUN ALL PAIRS
# ============================================================

def main():

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    files = sorted(INPUT_FOLDER.glob("*.csv"))

    if not files:

        print("No pair datasets found.")

        return

    print("=" * 70)

    print("STAT-ARB ENGINE - FINAL ACCOUNTING BACKTESTER")

    print("=" * 70)

    print(f"Pairs found: {len(files)}")

    print(f"Training split: {TRAINING_RATIO:.0%}")

    print(f"Testing split: {(1 - TRAINING_RATIO):.0%}")

    print(
        f"Initial capital per pair: "
        f"Rs. {INITIAL_CAPITAL_PER_PAIR:,.0f}"
    )

    print()

    summaries = []

    all_trades = []

    all_equity = []

    failures = []

    for file_path in files:

        print(f"Testing: {file_path.stem}")

        try:

            result = backtest_pair(file_path)

            summaries.append(result["summary"])

            all_trades.extend(result["trades"])

            for row in result["equity"]:

                equity_row = row.copy()

                equity_row["Pair"] = file_path.stem

                all_equity.append(equity_row)

            print(
                f"Status: {result['summary']['Status']}"
            )

            print(
                f"Total trades: "
                f"{result['summary'].get('Total_Trades', 0)}"
            )

            print(
                f"Closed trades: "
                f"{result['summary'].get('Closed_Trades', 0)}"
            )

            print(
                f"Open trades: "
                f"{result['summary'].get('Open_Trades', 0)}"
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
    # SAVE SUMMARY
    # --------------------------------------------------------

    if summaries:

        summary_df = pd.DataFrame(summaries)

        summary_df = summary_df.sort_values(
            by="Realised_Net_PnL",
            ascending=False,
            na_position="last"
        )

        summary_df.insert(
            0,
            "Rank",
            range(1, len(summary_df) + 1)
        )

        summary_path = (
            OUTPUT_FOLDER / "swing_backtest_summary.csv"
        )

        summary_df.to_csv(
            summary_path,
            index=False
        )

        print("=" * 70)

        print("FINAL PAIR PERFORMANCE")

        print("=" * 70)

        display_columns = [
            "Rank",
            "Pair",
            "Closed_Trades",
            "Open_Trades",
            "Win_Rate_Percent",
            "Realised_Net_PnL",
            "Estimated_Open_Net_PnL_If_Closed",
            "Maximum_Drawdown",
            "Ending_Mark_To_Market_Equity"
        ]

        print(
            summary_df[display_columns].to_string(
                index=False
            )
        )

        print()

        print(f"Summary saved: {summary_path}")

    # --------------------------------------------------------
    # SAVE TRADE DETAILS
    # --------------------------------------------------------

    if all_trades:

        trades_df = pd.DataFrame(all_trades)

        trades_path = (
            OUTPUT_FOLDER / "swing_backtest_trades.csv"
        )

        trades_df.to_csv(
            trades_path,
            index=False
        )

        print(f"Trade details saved: {trades_path}")

    # --------------------------------------------------------
    # SAVE DAILY EQUITY
    # --------------------------------------------------------

    if all_equity:

        equity_df = pd.DataFrame(all_equity)

        equity_path = (
            OUTPUT_FOLDER / "swing_backtest_daily_equity.csv"
        )

        equity_df.to_csv(
            equity_path,
            index=False
        )

        print(f"Daily equity saved: {equity_path}")

    # --------------------------------------------------------
    # SAVE FAILURES
    # --------------------------------------------------------

    if failures:

        failure_df = pd.DataFrame(failures)

        failure_path = (
            OUTPUT_FOLDER / "swing_backtest_failures.csv"
        )

        failure_df.to_csv(
            failure_path,
            index=False
        )

        print(f"Failure report saved: {failure_path}")

    print()

    print("=" * 70)

    print("BACKTEST COMPLETED")

    print(f"Successfully analysed: {len(summaries)}")

    print(f"Failed: {len(failures)}")

    print("=" * 70)


if __name__ == "__main__":

    main()
