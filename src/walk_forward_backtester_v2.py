
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FOLDER = (
    PROJECT_ROOT / "data" / "processed" / "pair_scanner"
)

OUTPUT_FOLDER = (
    PROJECT_ROOT / "data" / "processed" / "walk_forward_results_v2"
)

INITIAL_TRAINING_RATIO = 0.60
TEST_WINDOW_RATIO = 0.10

INITIAL_CAPITAL = 100_000.0

# Combined gross notional of BOTH legs.
GROSS_NOTIONAL = 100_000.0

# 5 basis points per leg per side.
# Since both leg exposures add up to GROSS_NOTIONAL:
# total cost per side = Rs. 50.
COST_BPS_PER_LEG_PER_SIDE = 5

ENTRY_ZSCORE = 2.0
EXIT_ZSCORE = 0.20
STOP_ZSCORE = 3.0

MIN_TRAINING_ROWS = 200
MIN_TEST_ROWS = 30

RECONCILIATION_TOLERANCE = 0.01


# ============================================================
# 2. VALIDATION AND ACCOUNTING HELPERS
# ============================================================

def safe_float(value, label="value"):

    result = float(value)

    if not np.isfinite(result):
        raise ValueError(
            f"Invalid numerical {label}: {value}"
        )

    return result


def get_transaction_cost():

    cost_rate = (
        COST_BPS_PER_LEG_PER_SIDE / 10_000
    )

    return GROSS_NOTIONAL * cost_rate


def calculate_max_drawdown(equity_values):

    equity = pd.Series(
        equity_values,
        dtype=float
    )

    if equity.empty:
        return 0.0

    running_peak = equity.cummax()

    return float(
        (equity - running_peak).min()
    )


def calculate_profit_factor(trades):

    if trades.empty:
        return 0.0

    winners = trades.loc[
        trades["Net_PnL"] > 0,
        "Net_PnL"
    ].sum()

    losers = abs(
        trades.loc[
            trades["Net_PnL"] < 0,
            "Net_PnL"
        ].sum()
    )

    if losers == 0:
        return float("inf") if winners > 0 else 0.0

    return float(winners / losers)


def validate_price_data(df, stock1, stock2):

    required = [
        "Date",
        stock1,
        stock2
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df = df[required].copy()

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    for col in [stock1, stock2]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=required
    )

    df = (
        df.sort_values("Date")
        .drop_duplicates(
            subset="Date",
            keep="last"
        )
        .reset_index(drop=True)
    )

    if df.empty:
        raise ValueError("No valid price observations.")

    prices = df[[stock1, stock2]].to_numpy(
        dtype=float
    )

    if not np.isfinite(prices).all():
        raise ValueError(
            "Price data contains infinite values."
        )

    if (prices <= 0).any():
        raise ValueError(
            "Stock prices must be positive."
        )

    return df


# ============================================================
# 3. STRATEGY SIGNALS
# ============================================================

def get_entry_signal(z_score):

    if ENTRY_ZSCORE >= STOP_ZSCORE:
        raise ValueError(
            "Entry threshold must be below stop threshold."
        )

    # Short spread: positive Z-score.
    if (
        z_score >= ENTRY_ZSCORE
        and z_score < STOP_ZSCORE
    ):
        return -1, "SHORT SPREAD"

    # Long spread: negative Z-score.
    if (
        z_score <= -ENTRY_ZSCORE
        and z_score > -STOP_ZSCORE
    ):
        return 1, "LONG SPREAD"

    return 0, None


def get_exit_signal(position, z_score):

    if position == 1:

        if z_score <= -STOP_ZSCORE:
            return "STOP LOSS"

        if abs(z_score) <= EXIT_ZSCORE:
            return "MEAN REVERSION"

    elif position == -1:

        if z_score >= STOP_ZSCORE:
            return "STOP LOSS"

        if abs(z_score) <= EXIT_ZSCORE:
            return "MEAN REVERSION"

    return None


# ============================================================
# 4. WALK-FORWARD WINDOWS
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

        training_rows = test_start
        testing_rows = test_end - test_start

        if (
            training_rows >= MIN_TRAINING_ROWS
            and testing_rows >= MIN_TEST_ROWS
        ):

            windows.append({
                "Fold": fold_number,
                "Train_Start": 0,
                "Train_End": test_start,
                "Test_Start": test_start,
                "Test_End": test_end
            })

            fold_number += 1

        test_start = test_end

    return windows


# ============================================================
# 5. BACKTEST ONE FOLD
# ============================================================

def backtest_one_fold(
    pair_name,
    df,
    stock1,
    stock2,
    window
):

    fold = window["Fold"]

    training = df.iloc[
        window["Train_Start"]:window["Train_End"]
    ].copy()

    testing = df.iloc[
        window["Test_Start"]:window["Test_End"]
    ].copy().reset_index(drop=True)

    if len(training) < MIN_TRAINING_ROWS:
        raise ValueError("Insufficient training observations.")

    if len(testing) < MIN_TEST_ROWS:
        raise ValueError("Insufficient testing observations.")

    # --------------------------------------------------------
    # A. TRAINING PARAMETERS
    # --------------------------------------------------------

    log1 = np.log(
        training[stock1].to_numpy(dtype=float)
    )

    log2 = np.log(
        training[stock2].to_numpy(dtype=float)
    )

    hedge_ratio, intercept = np.polyfit(
        log2,
        log1,
        1
    )

    hedge_ratio = safe_float(
        hedge_ratio,
        "hedge ratio"
    )

    intercept = safe_float(
        intercept,
        "intercept"
    )

    if hedge_ratio <= 0:

        return {
            "summary": {
                "Pair": pair_name,
                "Fold": fold,
                "Status": "EXCLUDED - NON-POSITIVE HEDGE RATIO",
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
        log1 - (intercept + hedge_ratio * log2)
    )

    spread_mean = safe_float(
        np.mean(training_spread),
        "spread mean"
    )

    spread_std = safe_float(
        np.std(training_spread, ddof=1),
        "spread standard deviation"
    )

    if spread_std <= 0:
        raise ValueError(
            "Training spread standard deviation is not positive."
        )

    # --------------------------------------------------------
    # B. TEST Z-SCORES AND STOCK RETURNS
    # --------------------------------------------------------

    test_log1 = np.log(
        testing[stock1].to_numpy(dtype=float)
    )

    test_log2 = np.log(
        testing[stock2].to_numpy(dtype=float)
    )

    testing["Spread"] = (
        test_log1
        - (intercept + hedge_ratio * test_log2)
    )

    testing["Z_Score"] = (
        testing["Spread"] - spread_mean
    ) / spread_std

    testing["Return_1"] = (
        testing[stock1].pct_change()
    )

    testing["Return_2"] = (
        testing[stock2].pct_change()
    )

    # Combined gross notional weights.
    weight_1 = 1.0 / (1.0 + hedge_ratio)

    weight_2 = (
        hedge_ratio / (1.0 + hedge_ratio)
    )

    # Long spread = long leg 1, short leg 2.
    # Short spread = short leg 1, long leg 2.
    testing["Pair_Return"] = (
        weight_1 * testing["Return_1"]
        - weight_2 * testing["Return_2"]
    )

    if not np.isfinite(
        testing["Z_Score"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite Z-score detected.")

    # --------------------------------------------------------
    # C. INITIALISE FOLD STATE
    # --------------------------------------------------------

    position = 0
    current_trade = None

    trades = []
    equity_records = []

    realised_net_pnl = 0.0

    one_side_cost = get_transaction_cost()

    rejected_stop_breached = 0
    rejected_stale_entries = 0
    accepted_entries = 0

    equity_records.append({
        "Pair": pair_name,
        "Fold": fold,
        "Date": testing.loc[0, "Date"],
        "Daily_Gross_PnL": 0.0,
        "Daily_Realised_Net_PnL": 0.0,
        "Cumulative_Realised_Net_PnL": 0.0,
        "Open_Gross_Unrealised_PnL": 0.0,
        "Open_Entry_Costs": 0.0,
        "Mark_To_Market_Equity": INITIAL_CAPITAL
    })

    # --------------------------------------------------------
    # D. DAILY EXECUTION LOOP
    # --------------------------------------------------------

    for i in range(1, len(testing)):

        current_date = testing.loc[i, "Date"]

        previous_date = testing.loc[i - 1, "Date"]

        previous_z = safe_float(
            testing.loc[i - 1, "Z_Score"],
            "previous Z-score"
        )

        current_z = safe_float(
            testing.loc[i, "Z_Score"],
            "current Z-score"
        )

        daily_gross_pnl = 0.0
        daily_realised_net_pnl = 0.0

        trade_closed_today = False

        # ----------------------------------------------------
        # 1. UPDATE EXISTING POSITION
        # ----------------------------------------------------

        if position != 0 and current_trade is not None:

            pair_return = testing.loc[i, "Pair_Return"]

            if pd.isna(pair_return):
                raise ValueError(
                    "Missing return while a position is open."
                )

            pair_return = safe_float(
                pair_return,
                "pair return"
            )

            interval_pnl = (
                GROSS_NOTIONAL
                * position
                * pair_return
            )

            current_trade["Gross_PnL"] += interval_pnl

            current_trade["Holding_Intervals"] += 1

            daily_gross_pnl += interval_pnl

        # ----------------------------------------------------
        # 2. EXIT USING PREVIOUS CLOSE SIGNAL
        #    EXECUTION AT CURRENT CLOSE
        # ----------------------------------------------------

        if position != 0:

            exit_reason = get_exit_signal(
                position,
                previous_z
            )

            if exit_reason is not None:

                current_trade["Exit_Signal_Date"] = previous_date

                current_trade["Exit_Date"] = current_date

                current_trade["Exit_Signal_ZScore"] = previous_z

                current_trade["Exit_Execution_ZScore"] = current_z

                current_trade["Exit_Execution_Price_1"] = (
                    testing.loc[i, stock1]
                )

                current_trade["Exit_Execution_Price_2"] = (
                    testing.loc[i, stock2]
                )

                current_trade["Exit_Reason"] = exit_reason

                current_trade["Exit_Cost"] = one_side_cost

                current_trade["Transaction_Cost"] += (
                    one_side_cost
                )

                current_trade["Net_PnL"] = (
                    current_trade["Gross_PnL"]
                    - current_trade["Transaction_Cost"]
                )

                current_trade[
                    "Estimated_Net_PnL_If_Closed"
                ] = current_trade["Net_PnL"]

                current_trade["Status"] = "CLOSED"

                realised_net_pnl += (
                    current_trade["Net_PnL"]
                )

                daily_realised_net_pnl += (
                    current_trade["Net_PnL"]
                )

                trades.append(current_trade)

                current_trade = None
                position = 0

                trade_closed_today = True

        # ----------------------------------------------------
        # 3. ENTRY SIGNAL AND NEXT-CLOSE VALIDATION
        # ----------------------------------------------------

        if position == 0 and not trade_closed_today:

            if (
                previous_z >= STOP_ZSCORE
                or previous_z <= -STOP_ZSCORE
            ):

                rejected_stop_breached += 1

            else:

                proposed_position, direction = (
                    get_entry_signal(previous_z)
                )

                if proposed_position != 0:

                    # Do not enter on a stale signal.
                    # The execution-date Z-score must still
                    # be in the same permitted entry zone.
                    execution_position, _ = (
                        get_entry_signal(current_z)
                    )

                    if execution_position != proposed_position:

                        rejected_stale_entries += 1

                    else:

                        position = proposed_position

                        accepted_entries += 1

                        current_trade = {
                            "Pair": pair_name,
                            "Fold": fold,
                            "Direction": direction,

                            "Signal_Date": previous_date,
                            "Entry_Date": current_date,

                            "Entry_Signal_ZScore": previous_z,
                            "Entry_Execution_ZScore": current_z,

                            "Entry_Execution_Price_1": (
                                testing.loc[i, stock1]
                            ),

                            "Entry_Execution_Price_2": (
                                testing.loc[i, stock2]
                            ),

                            "Exit_Signal_Date": None,
                            "Exit_Date": None,

                            "Exit_Signal_ZScore": None,
                            "Exit_Execution_ZScore": None,

                            "Exit_Execution_Price_1": None,
                            "Exit_Execution_Price_2": None,

                            "Exit_Reason": "OPEN AT FOLD END",

                            "Gross_PnL": 0.0,

                            "Entry_Cost": one_side_cost,
                            "Exit_Cost": 0.0,
                            "Transaction_Cost": one_side_cost,

                            "Net_PnL": None,
                            "Estimated_Net_PnL_If_Closed": None,
                            "Estimated_Exit_Cost": None,

                            "Holding_Intervals": 0,
                            "Status": "OPEN"
                        }

        # ----------------------------------------------------
        # 4. MARK-TO-MARKET EQUITY
        # ----------------------------------------------------

        open_gross = 0.0
        open_entry_costs = 0.0

        if current_trade is not None:

            open_gross = current_trade["Gross_PnL"]

            open_entry_costs = (
                current_trade["Entry_Cost"]
            )

        mark_to_market_equity = (
            INITIAL_CAPITAL
            + realised_net_pnl
            + open_gross
            - open_entry_costs
        )

        equity_records.append({
            "Pair": pair_name,
            "Fold": fold,
            "Date": current_date,

            "Daily_Gross_PnL": daily_gross_pnl,

            "Daily_Realised_Net_PnL": (
                daily_realised_net_pnl
            ),

            "Cumulative_Realised_Net_PnL": (
                realised_net_pnl
            ),

            "Open_Gross_Unrealised_PnL": open_gross,

            "Open_Entry_Costs": open_entry_costs,

            "Mark_To_Market_Equity": (
                mark_to_market_equity
            )
        })

    # --------------------------------------------------------
    # E. SAVE OPEN POSITION AT FOLD END
    # --------------------------------------------------------

    if current_trade is not None:

        current_trade["Exit_Reason"] = "OPEN AT FOLD END"

        current_trade["Estimated_Exit_Cost"] = (
            one_side_cost
        )

        current_trade[
            "Estimated_Net_PnL_If_Closed"
        ] = (
            current_trade["Gross_PnL"]
            - current_trade["Transaction_Cost"]
            - one_side_cost
        )

        current_trade["Status"] = "OPEN"

        trades.append(current_trade)

    # --------------------------------------------------------
    # F. FOLD PERFORMANCE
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

    profit_factor = calculate_profit_factor(
        closed_trades
    )

    stop_exits = (
        int(
            (
                closed_trades["Exit_Reason"]
                == "STOP LOSS"
            ).sum()
        )
        if closed_count else 0
    )

    mean_exits = (
        int(
            (
                closed_trades["Exit_Reason"]
                == "MEAN REVERSION"
            ).sum()
        )
        if closed_count else 0
    )

    equity_df = pd.DataFrame(equity_records)

    max_drawdown = calculate_max_drawdown(
        equity_df["Mark_To_Market_Equity"]
    )

    ending_equity = safe_float(
        equity_df["Mark_To_Market_Equity"].iloc[-1],
        "ending equity"
    )

    expected_equity = (
        INITIAL_CAPITAL
        + realised_net
        + open_gross
        - open_entry_costs
    )

    if abs(
        ending_equity - expected_equity
    ) > RECONCILIATION_TOLERANCE:

        raise ValueError(
            f"Equity reconciliation failed: "
            f"{pair_name}, fold {fold}"
        )

    # --------------------------------------------------------
    # G. FOLD SUMMARY
    # --------------------------------------------------------

    summary = {
        "Pair": pair_name,
        "Fold": fold,
        "Status": "ANALYSED",

        "Training_Start": training["Date"].min(),
        "Training_End": training["Date"].max(),

        "Testing_Start": testing["Date"].min(),
        "Testing_End": testing["Date"].max(),

        "Training_Rows": len(training),
        "Testing_Rows": len(testing),

        "Hedge_Ratio": hedge_ratio,
        "Intercept": intercept,

        "Spread_Mean": spread_mean,
        "Spread_Std": spread_std,

        "Entry_ZScore": ENTRY_ZSCORE,
        "Exit_ZScore": EXIT_ZSCORE,
        "Stop_ZScore": STOP_ZSCORE,

        "Gross_Notional": GROSS_NOTIONAL,
        "Transaction_Cost_Per_Side": one_side_cost,
        "Round_Trip_Cost": one_side_cost * 2,

        "Total_Trades": len(trade_df),
        "Closed_Trades": closed_count,
        "Open_Trades": open_count,

        "Wins": wins,
        "Losses": losses,
        "Win_Rate_Percent": win_rate,

        "Stop_Loss_Exits": stop_exits,
        "Mean_Reversion_Exits": mean_exits,

        "Accepted_Entries": accepted_entries,
        "Rejected_Stop_Breached_Entries": (
            rejected_stop_breached
        ),
        "Rejected_Stale_Entries": (
            rejected_stale_entries
        ),

        "Realised_Gross_PnL": realised_gross,
        "Realised_Transaction_Costs": realised_costs,
        "Realised_Net_PnL": realised_net,

        "Open_Gross_Unrealised_PnL": open_gross,
        "Open_Entry_Costs": open_entry_costs,
        "Estimated_Open_Exit_Costs": (
            estimated_open_exit_costs
        ),
        "Estimated_Open_Net_PnL_If_Closed": (
            estimated_open_net
        ),

        "Expectancy_Per_Closed_Trade": expectancy,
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
# 6. BACKTEST ONE PAIR
# ============================================================

def backtest_pair(file_path):

    pair_name = file_path.stem

    df = pd.read_csv(file_path)

    price_columns = [
        col for col in df.columns
        if col != "Date"
    ]

    if len(price_columns) != 2:
        raise ValueError(
            "Expected exactly two stock price columns."
        )

    stock1, stock2 = price_columns

    df = validate_price_data(
        df,
        stock1,
        stock2
    )

    windows = create_walk_forward_windows(
        len(df)
    )

    if not windows:
        raise ValueError(
            "No valid walk-forward windows."
        )

    summaries = []
    trades = []
    equity = []

    for window in windows:

        print(
            f"  Fold {window['Fold']}: "
            f"training rows {window['Train_End']}, "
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

        summaries.append(result["summary"])
        trades.extend(result["trades"])
        equity.extend(result["equity"])

    return {
        "summaries": summaries,
        "trades": trades,
        "equity": equity
    }


# ============================================================
# 7. PAIR SUMMARY
# ============================================================

def create_pair_summary(
    fold_summary_df,
    trades_df
):

    results = []

    analysed = fold_summary_df[
        fold_summary_df["Status"] == "ANALYSED"
    ]

    for pair_name, group in analysed.groupby("Pair"):

        pair_trades = trades_df[
            trades_df["Pair"] == pair_name
        ].copy() if not trades_df.empty else pd.DataFrame()

        closed = (
            pair_trades[
                pair_trades["Status"] == "CLOSED"
            ]
            if not pair_trades.empty
            else pd.DataFrame()
        )

        open_positions = (
            pair_trades[
                pair_trades["Status"] == "OPEN"
            ]
            if not pair_trades.empty
            else pd.DataFrame()
        )

        closed_count = len(closed)
        open_count = len(open_positions)

        realised_gross = float(
            group["Realised_Gross_PnL"].sum()
        )

        realised_costs = float(
            group["Realised_Transaction_Costs"].sum()
        )

        realised_net = float(
            group["Realised_Net_PnL"].sum()
        )

        open_gross = float(
            group["Open_Gross_Unrealised_PnL"].sum()
        )

        open_entry_costs = float(
            group["Open_Entry_Costs"].sum()
        )

        estimated_exit_costs = float(
            group["Estimated_Open_Exit_Costs"].sum()
        )

        winners = int(
            (closed["Net_PnL"] > 0).sum()
        ) if closed_count else 0

        losers = int(
            (closed["Net_PnL"] < 0).sum()
        ) if closed_count else 0

        win_rate = (
            winners / closed_count * 100
            if closed_count else 0.0
        )

        results.append({
            "Pair": pair_name,
            "Valid_Folds": len(group),

            "Total_Trades": len(pair_trades),
            "Closed_Trades": closed_count,
            "Open_Trades": open_count,

            "Wins": winners,
            "Losses": losers,
            "Win_Rate_Percent": win_rate,

            "Stop_Loss_Exits": int(
                group["Stop_Loss_Exits"].sum()
            ),

            "Mean_Reversion_Exits": int(
                group["Mean_Reversion_Exits"].sum()
            ),

            "Accepted_Entries": int(
                group["Accepted_Entries"].sum()
            ),

            "Rejected_Stop_Breached_Entries": int(
                group["Rejected_Stop_Breached_Entries"].sum()
            ),

            "Rejected_Stale_Entries": int(
                group["Rejected_Stale_Entries"].sum()
            ),

            "Realised_Gross_PnL": realised_gross,
            "Realised_Transaction_Costs": realised_costs,
            "Realised_Net_PnL": realised_net,

            "Open_Gross_Unrealised_PnL": open_gross,
            "Open_Entry_Costs": open_entry_costs,
            "Estimated_Open_Exit_Costs": estimated_exit_costs,

            "Estimated_Open_Net_PnL_If_Closed": (
                open_gross
                - open_entry_costs
                - estimated_exit_costs
            ),

            "Expectancy_Per_Closed_Trade": (
                realised_net / closed_count
                if closed_count else 0.0
            ),

            "Profit_Factor": calculate_profit_factor(
                closed
            )
        })

    result_df = pd.DataFrame(results)

    if not result_df.empty:

        result_df = result_df.sort_values(
            "Realised_Net_PnL",
            ascending=False
        ).reset_index(drop=True)

        result_df.insert(
            0,
            "Rank",
            range(1, len(result_df) + 1)
        )

    return result_df


# ============================================================
# 8. MAIN
# ============================================================

def main():

    if (
        INITIAL_CAPITAL <= 0
        or GROSS_NOTIONAL <= 0
    ):
        raise ValueError(
            "Capital and notional must be positive."
        )

    if not (
        0 < INITIAL_TRAINING_RATIO < 1
        and 0 < TEST_WINDOW_RATIO < 1
    ):
        raise ValueError(
            "Invalid walk-forward ratios."
        )

    if (
        ENTRY_ZSCORE <= 0
        or EXIT_ZSCORE < 0
        or STOP_ZSCORE <= ENTRY_ZSCORE
    ):
        raise ValueError(
            "Invalid strategy thresholds."
        )

    if COST_BPS_PER_LEG_PER_SIDE < 0:
        raise ValueError(
            "Transaction cost cannot be negative."
        )

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    files = sorted(
        INPUT_FOLDER.glob("*.csv")
    )

    if not files:
        raise FileNotFoundError(
            f"No pair datasets found: {INPUT_FOLDER}"
        )

    print("=" * 78)
    print("STAT-ARB ENGINE - WALK-FORWARD BACKTESTER V2")
    print("NEXT-SESSION CLOSE EXECUTION MODEL")
    print("=" * 78)

    print(f"Pairs found: {len(files)}")
    print(f"Training ratio: {INITIAL_TRAINING_RATIO:.0%}")
    print(f"Test window ratio: {TEST_WINDOW_RATIO:.0%}")

    print(
        f"Combined gross notional: Rs. {GROSS_NOTIONAL:,.2f}"
    )

    print(
        f"Transaction cost per side: Rs. "
        f"{get_transaction_cost():,.2f}"
    )

    print(
        f"Entry range: {ENTRY_ZSCORE} to below {STOP_ZSCORE}"
    )

    print(
        f"Stop-loss: +/-{STOP_ZSCORE}"
    )

    print(
        f"Mean-reversion exit: absolute Z <= {EXIT_ZSCORE}"
    )

    print()

    all_summaries = []
    all_trades = []
    all_equity = []
    failures = []

    for file_path in files:

        print("=" * 78)
        print(f"PAIR: {file_path.stem}")
        print("=" * 78)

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

        except Exception as error:

            failures.append({
                "Pair": file_path.stem,
                "Error": str(error)
            })

            print(f"FAILED: {error}")

        print()

    fold_df = pd.DataFrame(all_summaries)
    trades_df = pd.DataFrame(all_trades)
    equity_df = pd.DataFrame(all_equity)

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    if not fold_df.empty:

        fold_df.to_csv(
            OUTPUT_FOLDER / "walk_forward_fold_summary_v2.csv",
            index=False
        )

    if not trades_df.empty:

        trades_df.to_csv(
            OUTPUT_FOLDER / "walk_forward_trades_v2.csv",
            index=False
        )

    if not equity_df.empty:

        equity_df.to_csv(
            OUTPUT_FOLDER / "walk_forward_daily_equity_v2.csv",
            index=False
        )

    if not fold_df.empty:

        pair_df = create_pair_summary(
            fold_df,
            trades_df
        )

        if not pair_df.empty:

            pair_df.to_csv(
                OUTPUT_FOLDER / "walk_forward_pair_summary_v2.csv",
                index=False
            )

            print("=" * 120)
            print("PAIR PERFORMANCE")
            print("=" * 120)

            columns = [
                "Rank",
                "Pair",
                "Closed_Trades",
                "Open_Trades",
                "Win_Rate_Percent",
                "Stop_Loss_Exits",
                "Mean_Reversion_Exits",
                "Rejected_Stale_Entries",
                "Realised_Net_PnL",
                "Profit_Factor"
            ]

            print(
                pair_df[columns].to_string(
                    index=False
                )
            )

    if failures:

        pd.DataFrame(failures).to_csv(
            OUTPUT_FOLDER / "walk_forward_failures_v2.csv",
            index=False
        )

    # --------------------------------------------------------
    # FINAL RECONCILIATION
    # --------------------------------------------------------

    analysed_folds = (
        int(
            (fold_df["Status"] == "ANALYSED").sum()
        )
        if not fold_df.empty else 0
    )

    excluded_folds = (
        int(
            (fold_df["Status"] != "ANALYSED").sum()
        )
        if not fold_df.empty else 0
    )

    closed_count = (
        int(
            (trades_df["Status"] == "CLOSED").sum()
        )
        if not trades_df.empty else 0
    )

    open_count = (
        int(
            (trades_df["Status"] == "OPEN").sum()
        )
        if not trades_df.empty else 0
    )

    print()
    print("=" * 78)
    print("WALK-FORWARD BACKTESTER V2 COMPLETED")
    print("=" * 78)

    print(f"Pairs processed: {len(files)}")
    print(f"Pairs failed: {len(failures)}")
    print(f"Analysed folds: {analysed_folds}")
    print(f"Excluded folds: {excluded_folds}")
    print(f"Closed trades: {closed_count}")
    print(f"Open trades: {open_count}")

    print(
        f"Results folder: {OUTPUT_FOLDER}"
    )

    print("=" * 78)


if __name__ == "__main__":
    main()
