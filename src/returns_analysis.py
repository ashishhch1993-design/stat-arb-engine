
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import linregress
from statsmodels.tsa.stattools import coint, adfuller, acf
from statsmodels.graphics.tsaplots import plot_acf


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_FOLDER = Path(__file__).resolve().parents[1]

DATA_FOLDER = PROJECT_FOLDER / "data" / "processed"

DATA_FILE = DATA_FOLDER / "pair_data.csv"

OUTPUT_FOLDER = DATA_FOLDER

INITIAL_CAPITAL = 200000

TRAINING_RATIO = 0.80

ROLLING_WINDOW = 60

ENTRY_Z = 2.0

EXIT_Z = 0.0

STOP_Z = 3.0

# Illustrative fixed quantities.
# These are not dynamically hedge-ratio-adjusted.

HDFC_QTY = 62

ICICI_QTY = 31

# Estimated charge assumptions.
# These are simplified estimates, not verified broker charges.

BROKERAGE_RATE = 0.001
MAX_BROKERAGE = 20
MIN_BROKERAGE = 5

STT_RATE = 0.001
NSE_RATE = 0.000030699
STAMP_RATE = 0.00015
SEBI_RATE = 0.0000001
IPFT_RATE = 0.000000001
GST_RATE = 0.18

# Assumed DP charge per scrip debit.
DP_CHARGE = 20


# =========================================================
# 2. HELPER FUNCTION: ESTIMATE TRADING CHARGES
# =========================================================

def estimate_charges(trade):
    """
    Estimate charges for a completed or hypothetically
    closed two-leg trade.

    This is an illustrative model. Actual charges depend
    on the broker, instrument, exchange and applicable rates.
    """

    entry_hdfc = trade["Entry_HDFC"]
    entry_icici = trade["Entry_ICICI"]

    exit_hdfc = trade["Exit_HDFC"]
    exit_icici = trade["Exit_ICICI"]

    turnovers = [
        entry_hdfc * HDFC_QTY,
        entry_icici * ICICI_QTY,
        exit_hdfc * HDFC_QTY,
        exit_icici * ICICI_QTY
    ]

    # Brokerage on four orders.

    brokerage = sum(
        min(
            MAX_BROKERAGE,
            max(
                MIN_BROKERAGE,
                value * BROKERAGE_RATE
            )
        )
        for value in turnovers
    )

    total_turnover = sum(turnovers)

    stt = total_turnover * STT_RATE

    exchange_charge = total_turnover * NSE_RATE

    # Position = 1: Buy HDFC and sell ICICI at entry.
    # Position = -1: Sell HDFC and buy ICICI at entry.

    if trade["Position"] == 1:

        buy_turnover = (
            entry_hdfc * HDFC_QTY
            + exit_icici * ICICI_QTY
        )

    else:

        buy_turnover = (
            entry_icici * ICICI_QTY
            + exit_hdfc * HDFC_QTY
        )

    stamp_duty = buy_turnover * STAMP_RATE

    sebi = total_turnover * SEBI_RATE

    ipft = total_turnover * IPFT_RATE

    gst = (
        brokerage
        + exchange_charge
        + sebi
        + ipft
    ) * GST_RATE

    # Simplified assumption: one DP debit per stock.

    dp_charges = (
        DP_CHARGE * 2
    ) * (1 + GST_RATE)

    total_charges = (
        brokerage
        + stt
        + exchange_charge
        + stamp_duty
        + sebi
        + ipft
        + gst
        + dp_charges
    )

    return total_charges


# =========================================================
# 3. LOAD AND VALIDATE HISTORICAL DATA
# =========================================================

if not DATA_FILE.exists():

    raise FileNotFoundError(
        f"Historical data file not found: {DATA_FILE}"
    )

data = pd.read_csv(DATA_FILE)

required_columns = [
    "Date",
    "HDFCBANK",
    "ICICIBANK"
]

missing_columns = [
    column
    for column in required_columns
    if column not in data.columns
]

if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

data = data[required_columns].copy()

data["Date"] = pd.to_datetime(
    data["Date"],
    errors="coerce"
)

data["HDFCBANK"] = pd.to_numeric(
    data["HDFCBANK"],
    errors="coerce"
)

data["ICICIBANK"] = pd.to_numeric(
    data["ICICIBANK"],
    errors="coerce"
)

data = data.dropna(
    subset=required_columns
)

data = data.sort_values(
    "Date"
).reset_index(drop=True)

if data["Date"].duplicated().any():

    raise ValueError(
        "Duplicate dates found in historical data."
    )

if (data[["HDFCBANK", "ICICIBANK"]] <= 0).any().any():

    raise ValueError(
        "Stock prices must be positive."
    )

if len(data) < 100:

    raise ValueError(
        "Not enough historical observations for this analysis."
    )

print("\nDATA CHECK")

print("Total rows:", len(data))

print("First date:", data["Date"].min())

print("Last date:", data["Date"].max())

print(data.head())


# =========================================================
# 4. CHRONOLOGICAL TRAINING / TESTING SPLIT
# =========================================================

split_point = int(
    len(data) * TRAINING_RATIO
)

train_data = data.iloc[
    :split_point
].copy()

test_data = data.iloc[
    split_point:
].copy()

if len(train_data) <= ROLLING_WINDOW:

    raise ValueError(
        "Training data must contain more observations "
        "than the rolling window."
    )

if test_data.empty:

    raise ValueError(
        "Testing dataset is empty."
    )

print("\nTRAINING AND TESTING SPLIT")

print("Training rows:", len(train_data))

print("Testing rows:", len(test_data))

print("Total rows:", len(data))

print(
    "Training dates:",
    train_data["Date"].min(),
    "to",
    train_data["Date"].max()
)

print(
    "Testing dates:",
    test_data["Date"].min(),
    "to",
    test_data["Date"].max()
)


# =========================================================
# 5. RETURNS, CORRELATION AND COINTEGRATION
# =========================================================

train_data["HDFC_RETURNS"] = (
    train_data["HDFCBANK"].pct_change()
)

train_data["ICICI_RETURNS"] = (
    train_data["ICICIBANK"].pct_change()
)

correlation = train_data[
    "HDFC_RETURNS"
].corr(
    train_data["ICICI_RETURNS"]
)

cointegration_result = coint(
    train_data["HDFCBANK"],
    train_data["ICICIBANK"]
)

cointegration_pvalue = cointegration_result[1]

print("\nTRAINING RETURNS CORRELATION:")

print(correlation)

print("\nTRAINING COINTEGRATION P-VALUE:")

print(cointegration_pvalue)


# =========================================================
# 6. TRAINING-ONLY HEDGE RATIO AND INTERCEPT
# =========================================================

hedge_result = linregress(
    train_data["ICICIBANK"],
    train_data["HDFCBANK"]
)

hedge_ratio = hedge_result.slope

intercept = hedge_result.intercept

print("\nTRAINING PARAMETERS")

print("Hedge Ratio:", hedge_ratio)

print("Intercept:", intercept)

if hedge_ratio <= 0:

    print(
        "WARNING: Hedge ratio is not positive. "
        "Review the economic suitability of this pair."
    )


# =========================================================
# 7. CALCULATE SPREAD
# =========================================================

train_data["SPREAD"] = (
    train_data["HDFCBANK"]
    - (
        intercept
        + hedge_ratio * train_data["ICICIBANK"]
    )
)

test_data["SPREAD"] = (
    test_data["HDFCBANK"]
    - (
        intercept
        + hedge_ratio * test_data["ICICIBANK"]
    )
)

print("\nTRAINING SPREAD")

print(
    train_data[
        ["Date", "HDFCBANK", "ICICIBANK", "SPREAD"]
    ].head(10)
)

print("\nTESTING SPREAD")

print(
    test_data[
        ["Date", "HDFCBANK", "ICICIBANK", "SPREAD"]
    ].head(10)
)


# =========================================================
# 8. TRAINING SPREAD STATISTICS
# =========================================================

spread_mean = train_data["SPREAD"].mean()

spread_std = train_data["SPREAD"].std()

print("\nTRAINING SPREAD MEAN:")

print(spread_mean)

print("\nTRAINING SPREAD STANDARD DEVIATION:")

print(spread_std)


# =========================================================
# 9. ADF AND AUTOCORRELATION TESTS
# =========================================================

adf_result = adfuller(
    train_data["SPREAD"].dropna()
)

print("\nTRAINING ADF TEST")

print("ADF Statistic:", adf_result[0])

print("ADF p-value:", adf_result[1])

print("Used Lags:", adf_result[2])

print("Observations:", adf_result[3])

print("Critical Values:", adf_result[4])

print("Information Criterion:", adf_result[5])

acf_lags = min(
    20,
    len(train_data["SPREAD"].dropna()) - 1
)

autocorrelation = acf(
    train_data["SPREAD"].dropna(),
    nlags=acf_lags
)

print("\nTRAINING AUTOCORRELATION")

print(autocorrelation)

plot_acf(
    train_data["SPREAD"].dropna(),
    lags=acf_lags
)

plt.title(
    "Training Spread - Autocorrelation"
)

plt.tight_layout()

plt.show()


# =========================================================
# 10. CALCULATE ROLLING Z-SCORE
# =========================================================

# Training and testing spreads are combined so the first
# testing observation can use the previous 60 training days.

combined_data = pd.concat(
    [train_data, test_data],
    ignore_index=True
)

# Today's statistics use only the previous 60 observations.

combined_data["ROLLING_MEAN"] = (
    combined_data["SPREAD"]
    .shift(1)
    .rolling(
        window=ROLLING_WINDOW,
        min_periods=ROLLING_WINDOW
    )
    .mean()
)

combined_data["ROLLING_STD"] = (
    combined_data["SPREAD"]
    .shift(1)
    .rolling(
        window=ROLLING_WINDOW,
        min_periods=ROLLING_WINDOW
    )
    .std()
)

combined_data["ROLLING_Z_SCORE"] = (
    (
        combined_data["SPREAD"]
        - combined_data["ROLLING_MEAN"]
    )
    / combined_data["ROLLING_STD"].replace(0, np.nan)
)

# Retain testing observations only.

test_data = combined_data.iloc[
    split_point:
].copy()

test_data = test_data.reset_index(
    drop=True
)

print("\nTESTING PERIOD Z-SCORE")

print(
    test_data[
        [
            "Date",
            "SPREAD",
            "ROLLING_MEAN",
            "ROLLING_STD",
            "ROLLING_Z_SCORE"
        ]
    ].head(10)
)


# =========================================================
# 11. GENERATE TRADING SIGNALS
# =========================================================

test_data["SIGNAL"] = 0

# +2 or above = Short spread.

test_data.loc[
    test_data["ROLLING_Z_SCORE"] >= ENTRY_Z,
    "SIGNAL"
] = 1

# -2 or below = Long spread.

test_data.loc[
    test_data["ROLLING_Z_SCORE"] <= -ENTRY_Z,
    "SIGNAL"
] = -1

print("\nTESTING SIGNAL COUNTS")

print(
    test_data["SIGNAL"].value_counts().sort_index()
)


# =========================================================
# 12. BACKTEST THE TESTING PERIOD
# =========================================================

position = 0

active_trade = None

trades = []

last_signal_not_executed = False

for i in range(len(test_data)):

    z = test_data.loc[
        i,
        "ROLLING_Z_SCORE"
    ]

    # No trading decision when Z-score is unavailable.

    if pd.isna(z):
        continue

    # Execution is assumed at the next trading day's close.
    # Therefore, the last testing observation cannot execute
    # a new entry or exit.

    if i + 1 >= len(test_data):

        if position == 0 and (
            z >= ENTRY_Z or z <= -ENTRY_Z
        ):

            last_signal_not_executed = True

        continue

    execution_row = test_data.iloc[i + 1]

    signal_date = test_data.loc[
        i,
        "Date"
    ]

    # -----------------------------------------------------
    # NO ACTIVE POSITION: LOOK FOR ENTRY
    # -----------------------------------------------------

    if position == 0:

        # Short spread:
        # Short HDFC and long ICICI.

        if z >= ENTRY_Z:

            position = -1

            active_trade = {
                "Position": position,
                "Entry_Signal_Date": signal_date,
                "Entry_Date": execution_row["Date"],
                "Entry_Signal_Z": z,
                "Entry_HDFC": execution_row["HDFCBANK"],
                "Entry_ICICI": execution_row["ICICIBANK"]
            }

        # Long spread:
        # Long HDFC and short ICICI.

        elif z <= -ENTRY_Z:

            position = 1

            active_trade = {
                "Position": position,
                "Entry_Signal_Date": signal_date,
                "Entry_Date": execution_row["Date"],
                "Entry_Signal_Z": z,
                "Entry_HDFC": execution_row["HDFCBANK"],
                "Entry_ICICI": execution_row["ICICIBANK"]
            }

    # -----------------------------------------------------
    # ACTIVE SHORT SPREAD: CHECK EXIT
    # -----------------------------------------------------

    elif position == -1:

        exit_condition = (
            z <= EXIT_Z
            or z >= STOP_Z
        )

        if exit_condition:

            exit_hdfc = execution_row["HDFCBANK"]

            exit_icici = execution_row["ICICIBANK"]

            hdfc_pnl = (
                active_trade["Entry_HDFC"] - exit_hdfc
            ) * HDFC_QTY

            icici_pnl = (
                exit_icici - active_trade["Entry_ICICI"]
            ) * ICICI_QTY

            exit_reason = (
                "Mean Reversion"
                if z <= EXIT_Z
                else "Stop Loss"
            )

            trades.append({
                **active_trade,
                "Exit_Signal_Date": signal_date,
                "Exit_Date": execution_row["Date"],
                "Exit_Signal_Z": z,
                "Exit_Reason": exit_reason,
                "Exit_HDFC": exit_hdfc,
                "Exit_ICICI": exit_icici,
                "HDFC_PnL": hdfc_pnl,
                "ICICI_PnL": icici_pnl,
                "Total_PnL": hdfc_pnl + icici_pnl
            })

            position = 0

            active_trade = None

    # -----------------------------------------------------
    # ACTIVE LONG SPREAD: CHECK EXIT
    # -----------------------------------------------------

    elif position == 1:

        exit_condition = (
            z >= EXIT_Z
            or z <= -STOP_Z
        )

        if exit_condition:

            exit_hdfc = execution_row["HDFCBANK"]

            exit_icici = execution_row["ICICIBANK"]

            hdfc_pnl = (
                exit_hdfc - active_trade["Entry_HDFC"]
            ) * HDFC_QTY

            icici_pnl = (
                active_trade["Entry_ICICI"] - exit_icici
            ) * ICICI_QTY

            exit_reason = (
                "Mean Reversion"
                if z >= EXIT_Z
                else "Stop Loss"
            )

            trades.append({
                **active_trade,
                "Exit_Signal_Date": signal_date,
                "Exit_Date": execution_row["Date"],
                "Exit_Signal_Z": z,
                "Exit_Reason": exit_reason,
                "Exit_HDFC": exit_hdfc,
                "Exit_ICICI": exit_icici,
                "HDFC_PnL": hdfc_pnl,
                "ICICI_PnL": icici_pnl,
                "Total_PnL": hdfc_pnl + icici_pnl
            })

            position = 0

            active_trade = None


# =========================================================
# 13. COMPLETED TRADES REPORT
# =========================================================

trades_df = pd.DataFrame(trades)

if not trades_df.empty:

    trades_df["Entry_Date"] = pd.to_datetime(
        trades_df["Entry_Date"]
    )

    trades_df["Exit_Date"] = pd.to_datetime(
        trades_df["Exit_Date"]
    )

    trades_df["Holding_Days"] = (
        trades_df["Exit_Date"]
        - trades_df["Entry_Date"]
    ).dt.days

print("\nOUT-OF-SAMPLE COMPLETED TRADES")

if trades_df.empty:

    print("No completed trades in the testing period.")

else:

    print(trades_df.to_string(index=False))

    print(
        "\nTotal completed trades:",
        len(trades_df)
    )

    print(
        "Average holding days:",
        round(trades_df["Holding_Days"].mean(), 2)
    )


# =========================================================
# 14. OPEN POSITION AND UNREALISED P&L
# =========================================================

open_trade_pnl = 0.0

open_trade_charges = 0.0

open_trade_net_pnl = 0.0

open_trade_details = None

if active_trade is not None:

    final_row = test_data.iloc[-1]

    final_hdfc = final_row["HDFCBANK"]

    final_icici = final_row["ICICIBANK"]

    if active_trade["Position"] == -1:

        # Short HDFC, long ICICI.

        hdfc_unrealised = (
            active_trade["Entry_HDFC"] - final_hdfc
        ) * HDFC_QTY

        icici_unrealised = (
            final_icici - active_trade["Entry_ICICI"]
        ) * ICICI_QTY

    else:

        # Long HDFC, short ICICI.

        hdfc_unrealised = (
            final_hdfc - active_trade["Entry_HDFC"]
        ) * HDFC_QTY

        icici_unrealised = (
            active_trade["Entry_ICICI"] - final_icici
        ) * ICICI_QTY

    open_trade_pnl = (
        hdfc_unrealised + icici_unrealised
    )

    # Estimate full round-trip charges by treating the
    # final testing prices as hypothetical exit prices.

    hypothetical_trade = {
        **active_trade,
        "Exit_HDFC": final_hdfc,
        "Exit_ICICI": final_icici
    }

    open_trade_charges = estimate_charges(
        hypothetical_trade
    )

    open_trade_net_pnl = (
        open_trade_pnl - open_trade_charges
    )

    open_trade_details = {
        **active_trade,
        "Final_Date": final_row["Date"],
        "Final_HDFC": final_hdfc,
        "Final_ICICI": final_icici,
        "Unrealised_Gross_PnL": open_trade_pnl,
        "Estimated_Closing_Charges": open_trade_charges,
        "Estimated_Unrealised_Net_PnL": open_trade_net_pnl
    }

    print(
        "\nWARNING: One trade remains open at the end "
        "of the testing period."
    )

    print("It is excluded from completed-trade P&L.")

    print("\nOPEN TRADE DETAILS")

    print("Position:", active_trade["Position"])

    print("Entry Date:", active_trade["Entry_Date"])

    print("Entry HDFC:", active_trade["Entry_HDFC"])

    print("Entry ICICI:", active_trade["Entry_ICICI"])

    print("Final Testing Date:", final_row["Date"])

    print("\nOPEN TRADE UNREALISED P&L")

    print("HDFC P&L:", round(hdfc_unrealised, 2))

    print("ICICI P&L:", round(icici_unrealised, 2))

    print("Gross Unrealised P&L:", round(open_trade_pnl, 2))

    print(
        "Estimated Closing Charges:",
        round(open_trade_charges, 2)
    )

    print(
        "Estimated Net Unrealised P&L:",
        round(open_trade_net_pnl, 2)
    )

else:

    print("\nNO OPEN POSITION AT THE END OF TESTING PERIOD.")


if last_signal_not_executed:

    print(
        "\nNOTE: A signal occurred on the final testing day. "
        "It was not executed because no following-day price "
        "was available in the testing dataset."
    )


# =========================================================
# 15. COMPLETED-TRADE CHARGES AND NET P&L
# =========================================================

net_results = []

if not trades_df.empty:

    for _, trade in trades_df.iterrows():

        total_charges = estimate_charges(trade)

        gross_pnl = trade["Total_PnL"]

        net_pnl = gross_pnl - total_charges

        net_results.append({
            "Gross_PnL": gross_pnl,
            "Total_Charges": total_charges,
            "Net_PnL": net_pnl
        })

net_df = pd.DataFrame(
    net_results,
    columns=[
        "Gross_PnL",
        "Total_Charges",
        "Net_PnL"
    ]
)

# Always create these columns, even when there are no trades.

if not net_df.empty:

    net_df["CUMULATIVE_PNL"] = (
        net_df["Net_PnL"].cumsum()
    )

    net_df["EQUITY"] = (
        INITIAL_CAPITAL + net_df["CUMULATIVE_PNL"]
    )

else:

    net_df["CUMULATIVE_PNL"] = pd.Series(dtype=float)

    net_df["EQUITY"] = pd.Series(dtype=float)


# =========================================================
# 16. PERFORMANCE METRICS
# =========================================================

total_gross_pnl = (
    net_df["Gross_PnL"].sum()
    if not net_df.empty else 0.0
)

total_charges = (
    net_df["Total_Charges"].sum()
    if not net_df.empty else 0.0
)

total_net_pnl = (
    net_df["Net_PnL"].sum()
    if not net_df.empty else 0.0
)

final_equity = (
    INITIAL_CAPITAL + total_net_pnl
)

combined_gross_pnl = (
    total_net_pnl + open_trade_pnl
)

combined_estimated_net_pnl = (
    total_net_pnl + open_trade_net_pnl
)

combined_estimated_equity = (
    INITIAL_CAPITAL + combined_estimated_net_pnl
)

combined_estimated_return = (
    combined_estimated_net_pnl
    / INITIAL_CAPITAL
) * 100

total_trades = len(trades_df)

winning_trades = (
    (trades_df["Total_PnL"] > 0).sum()
    if total_trades > 0 else 0
)

losing_trades = (
    (trades_df["Total_PnL"] < 0).sum()
    if total_trades > 0 else 0
)

win_rate = (
    winning_trades / total_trades * 100
    if total_trades > 0 else 0.0
)

expectancy = (
    net_df["Net_PnL"].mean()
    if not net_df.empty else 0.0
)


# =========================================================
# 17. EQUITY CURVE AND MAXIMUM DRAWDOWN
# =========================================================

equity_values = pd.Series(
    [INITIAL_CAPITAL]
    + (
        net_df["EQUITY"].tolist()
        if not net_df.empty else []
    ),
    dtype=float
)

peak_equity = equity_values.cummax()

drawdown = equity_values - peak_equity

drawdown_percent = (
    drawdown / peak_equity
) * 100

maximum_drawdown = (
    drawdown.min()
    if not drawdown.empty else 0.0
)

maximum_drawdown_percent = (
    drawdown_percent.min()
    if not drawdown_percent.empty else 0.0
)


# =========================================================
# 18. TRADE-LEVEL SHARPE-LIKE STATISTIC
# =========================================================

sharpe_ratio = np.nan

if (
    len(net_df) > 1
    and net_df["Net_PnL"].std() != 0
):

    trade_returns = (
        net_df["Net_PnL"] / INITIAL_CAPITAL
    )

    sharpe_ratio = (
        trade_returns.mean()
        / trade_returns.std()
    ) * np.sqrt(len(trade_returns))


# =========================================================
# 19. PRINT FINAL PERFORMANCE REPORT
# =========================================================

print("\n" + "=" * 55)

print("OUT-OF-SAMPLE PERFORMANCE REPORT")

print("=" * 55)

print("Completed trades:", total_trades)

print("Winning trades:", winning_trades)

print("Losing trades:", losing_trades)

print("Win rate:", round(win_rate, 2), "%")

print("Gross P&L:", round(total_gross_pnl, 2))

print("Total Charges:", round(total_charges, 2))

print("Realised Net P&L:", round(total_net_pnl, 2))

print("Final Realised Equity:", round(final_equity, 2))

print("Maximum Drawdown:", round(maximum_drawdown, 2))

print(
    "Maximum Drawdown (%):",
    round(maximum_drawdown_percent, 2),
    "%"
)

print("Strategy Expectancy:", round(expectancy, 2))

if pd.notna(sharpe_ratio):

    print(
        "Trade-Level Sharpe-Like Statistic:",
        round(sharpe_ratio, 2)
    )

    print("(Not an annualised Sharpe ratio)")

else:

    print("Trade-Level Sharpe-Like Statistic: Not available")

print("\nCOMBINED OPEN-POSITION ESTIMATE")

print("Realised Net P&L:", round(total_net_pnl, 2))

print("Open Trade Gross P&L:", round(open_trade_pnl, 2))

print(
    "Open Trade Estimated Closing Charges:",
    round(open_trade_charges, 2)
)

print(
    "Open Trade Estimated Net P&L:",
    round(open_trade_net_pnl, 2)
)

print(
    "Combined Estimated Net P&L:",
    round(combined_estimated_net_pnl, 2)
)

print(
    "Combined Estimated Equity:",
    round(combined_estimated_equity, 2)
)

print(
    "Combined Estimated Return:",
    round(combined_estimated_return, 2),
    "%"
)


# =========================================================
# 20. SAVE RESULTS
# =========================================================

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

test_data.to_csv(
    OUTPUT_FOLDER / "out_of_sample_test_data.csv",
    index=False
)

trades_df.to_csv(
    OUTPUT_FOLDER / "out_of_sample_trades.csv",
    index=False
)

net_df.to_csv(
    OUTPUT_FOLDER / "out_of_sample_net_results.csv",
    index=False
)

if open_trade_details is not None:

    pd.DataFrame(
        [open_trade_details]
    ).to_csv(
        OUTPUT_FOLDER / "out_of_sample_open_trade.csv",
        index=False
    )

else:

    pd.DataFrame().to_csv(
        OUTPUT_FOLDER / "out_of_sample_open_trade.csv",
        index=False
    )

print("\nSAVED OUTPUT FILES")

print("out_of_sample_test_data.csv")

print("out_of_sample_trades.csv")

print("out_of_sample_net_results.csv")

print("out_of_sample_open_trade.csv")


# =========================================================
# 21. PLOT EQUITY CURVE
# =========================================================

plt.figure(figsize=(12, 5))

plt.plot(
    equity_values,
    linewidth=2,
    label="Portfolio Equity"
)

plt.axhline(
    INITIAL_CAPITAL,
    linestyle="--",
    alpha=0.6,
    label="Initial Capital"
)

plt.title(
    "STAT-ARB ENGINE - Out-of-Sample Equity Curve"
)

plt.xlabel("Completed Trades")

plt.ylabel("Account Equity (₹)")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.show()


# =========================================================
# 22. PLOT DRAWDOWN
# =========================================================

plt.figure(figsize=(12, 4))

plt.plot(
    drawdown_percent,
    color="red",
    linewidth=1.8
)

plt.title(
    "STAT-ARB ENGINE - Completed-Trade Drawdown"
)

plt.xlabel("Completed Trades")

plt.ylabel("Drawdown (%)")

plt.grid(alpha=0.3)

plt.tight_layout()

plt.show()


# =========================================================
# 23. PROJECT LIMITATIONS
# =========================================================

print("\nPROJECT LIMITATIONS")

print(
    "1. Fixed quantities are illustrative and are not "
    "dynamically hedge-ratio-adjusted."
)

print(
    "2. Trading charges are simplified estimates, "
    "not verified broker contract-note costs."
)

print(
    "3. Overnight short selling in NSE cash equity requires "
    "a permitted borrowing or instrument arrangement."
)

print(
    "4. Slippage, market impact and liquidity constraints "
    "are not modelled."
)

print(
    "5. Drawdown is based on completed trades and does not "
    "include daily mark-to-market changes in open positions."
)

print(
    "6. This is a learning and research prototype, "
    "not a live trading system."
)

print("\nBACKTEST COMPLETED.")
