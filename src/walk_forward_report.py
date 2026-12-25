
from pathlib import Path
import pandas as pd


# =========================================================
# 1. PROJECT PATHS
# =========================================================

PROJECT_FOLDER = Path(__file__).resolve().parents[1]

RESULTS_FOLDER = (
    PROJECT_FOLDER
    / "data"
    / "processed"
    / "walk_forward_results"
)

PAIR_SUMMARY_FILE = (
    RESULTS_FOLDER / "walk_forward_pair_summary.csv"
)

OUTPUT_FILE = (
    RESULTS_FOLDER / "walk_forward_pair_classification.csv"
)

MIN_CLOSED_TRADES = 20
MIN_POSITIVE_FOLDS = 2


# =========================================================
# 2. LOAD EXISTING PAIR SUMMARY
# =========================================================

if not PAIR_SUMMARY_FILE.exists():
    raise FileNotFoundError(
        f"File not found: {PAIR_SUMMARY_FILE}"
    )

df = pd.read_csv(PAIR_SUMMARY_FILE)

required_columns = [
    "Pair",
    "Valid_Folds",
    "Total_Trades",
    "Closed_Trades",
    "Open_Trades",
    "Realised_Net_PnL",
    "Positive_Folds",
    "Negative_Folds",
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# =========================================================
# 3. CLASSIFY EACH PAIR
# =========================================================

def classify_pair(row):

    closed = int(row["Closed_Trades"])
    open_trades = int(row["Open_Trades"])
    net_pnl = float(row["Realised_Net_PnL"])
    positive_folds = int(row["Positive_Folds"])

    if closed == 0 and open_trades == 0:
        return "NO TRADES"

    if closed < MIN_CLOSED_TRADES:
        return "INSUFFICIENT TRADES"

    if (
        net_pnl > 0
        and positive_folds >= MIN_POSITIVE_FOLDS
    ):
        return "POSITIVE CANDIDATE"

    if net_pnl < 0:
        return "LOSING PAIR"

    return "NEEDS FURTHER REVIEW"


df["Research_Status"] = df.apply(
    classify_pair,
    axis=1
)


# =========================================================
# 4. CREATE A FAIR RANKING
# =========================================================

# Rank only positive candidates.
# Do not rank pairs with too few trades as successful.

df["Candidate_Rank"] = pd.NA

candidate_mask = (
    df["Research_Status"] == "POSITIVE CANDIDATE"
)

candidates = df.loc[candidate_mask].sort_values(
    by=[
        "Realised_Net_PnL",
        "Profit_Factor",
        "Closed_Trades",
    ],
    ascending=[False, False, False]
)

for rank, index in enumerate(candidates.index, start=1):
    df.loc[index, "Candidate_Rank"] = rank


# =========================================================
# 5. SORT REPORT BY RESEARCH STATUS
# =========================================================

status_order = {
    "POSITIVE CANDIDATE": 1,
    "NEEDS FURTHER REVIEW": 2,
    "LOSING PAIR": 3,
    "INSUFFICIENT TRADES": 4,
    "NO TRADES": 5,
}

df["Status_Order"] = df["Research_Status"].map(
    status_order
)

df = df.sort_values(
    by=[
        "Status_Order",
        "Candidate_Rank",
        "Realised_Net_PnL",
    ],
    ascending=[True, True, False],
    na_position="last"
)

df = df.drop(columns=["Status_Order"])

df.to_csv(OUTPUT_FILE, index=False)


# =========================================================
# 6. DISPLAY RESULTS
# =========================================================

print("\n" + "=" * 75)
print("STAT-ARB ENGINE - WALK-FORWARD PAIR CLASSIFICATION")
print("=" * 75)

print("\nRESEARCH CLASSIFICATION\n")

display_columns = [
    "Pair",
    "Closed_Trades",
    "Open_Trades",
    "Win_Rate_Percent",
    "Realised_Net_PnL",
    "Positive_Folds",
    "Negative_Folds",
    "Research_Status",
    "Candidate_Rank",
]

print(
    df[display_columns].to_string(
        index=False,
        na_rep="-"
    )
)

print("\n" + "-" * 75)
print("CLASSIFICATION SUMMARY")
print("-" * 75)

print(
    df["Research_Status"].value_counts().to_string()
)

print("\nReport saved to:")
print(OUTPUT_FILE)

print("\nREPORT COMPLETED.")
