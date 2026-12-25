
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="STAT-ARB ENGINE | Quant Research",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parents[1]

OUT = (
    ROOT
    / "data"
    / "processed"
    / "walk_forward_results_v2"
)

FILES = {
    "summary": OUT / "walk_forward_pair_summary_v2.csv",
    "trades": OUT / "walk_forward_trades_v2.csv",
    "equity": OUT / "walk_forward_daily_equity_v2.csv",
}

TEAL = "#19C6B4"
DARK_BG = "#0B1220"
CARD_BG = "#121D2D"
MUTED = "#8FA3B8"
GRID = "#26364A"
RED = "#F06B75"
GREEN = "#25C99A"


# ==========================================================
# 2. CUSTOM DESIGN
# ==========================================================

st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
    );

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #0B1220;
        color: #E7EDF5;
    }

    [data-testid="stHeader"] {
        background: rgba(11, 18, 32, 0.95);
    }

    [data-testid="stSidebar"] {
        background: #0E1929;
        border-right: 1px solid #26364A;
    }

    [data-testid="stSidebar"] * {
        color: #DCE7F2;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    h1, h2, h3 {
        color: #F1F5F9 !important;
        font-weight: 700 !important;
    }

    p, label, span {
        color: #C4D0DE;
    }

    .brand {
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 3px;
        color: #19C6B4;
        margin-bottom: 8px;
    }

    .hero-title {
        font-size: 34px;
        font-weight: 800;
        color: #F1F5F9;
        letter-spacing: -1.2px;
        margin-bottom: 4px;
    }

    .hero-subtitle {
        color: #8FA3B8;
        font-size: 14px;
        margin-bottom: 25px;
    }

    .section-label {
        color: #19C6B4;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 8px;
    }

    .kpi-card {
        background: linear-gradient(
            145deg,
            #162438,
            #111B2B
        );
        border: 1px solid #26364A;
        border-radius: 13px;
        padding: 19px 20px;
        min-height: 125px;
    }

    .kpi-label {
        color: #8FA3B8;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 13px;
    }

    .kpi-value {
        color: #F1F5F9;
        font-size: 25px;
        font-weight: 700;
        letter-spacing: -0.7px;
        overflow-wrap: anywhere;
    }

    .kpi-negative {
        color: #F06B75;
    }

    .kpi-positive {
        color: #25C99A;
    }

    .kpi-note {
        color: #71869D;
        font-size: 11px;
        margin-top: 8px;
    }

    .panel {
        background: #121D2D;
        border: 1px solid #26364A;
        border-radius: 13px;
        padding: 18px;
    }

    .status-pill {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 20px;
        background: #163C3B;
        color: #54D9C6;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }

    .warning-panel {
        background: #2B2518;
        border: 1px solid #66512A;
        border-radius: 10px;
        padding: 15px 18px;
        color: #E9C77C;
        font-size: 13px;
        line-height: 1.7;
    }

    .info-panel {
        background: #142A34;
        border: 1px solid #24505A;
        border-radius: 10px;
        padding: 15px 18px;
        color: #A8DCD8;
        font-size: 13px;
        line-height: 1.7;
    }

    div[data-testid="stMetric"] {
        background: #121D2D;
        border: 1px solid #26364A;
        border-radius: 12px;
        padding: 14px;
    }

    div[data-testid="stMetricLabel"] {
        color: #8FA3B8;
    }

    div[data-testid="stMetricValue"] {
        color: #F1F5F9;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        border-bottom: 1px solid #26364A;
    }

    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: #8FA3B8;
        border-radius: 8px 8px 0 0;
        padding: 12px 18px;
    }

    .stTabs [aria-selected="true"] {
        color: #19C6B4 !important;
        border-bottom: 2px solid #19C6B4 !important;
    }

    .stButton button {
        background: #153B3A;
        color: #54D9C6;
        border: 1px solid #24776D;
        border-radius: 8px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #26364A;
        border-radius: 10px;
    }

    hr {
        border-color: #26364A;
    }

    footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# 3. REUSABLE FUNCTIONS
# ==========================================================

@st.cache_data
def load_csv(path_string, modified_time):

    path = Path(path_string)

    if not path.exists():
        return None

    return pd.read_csv(path)


def money(value):

    value = float(value)

    return f"₹{value:,.2f}"


def number(value):

    return f"{float(value):,.2f}"


def kpi_card(label, value, note="", color="normal"):

    color_class = ""

    if color == "negative":
        color_class = "kpi-negative"

    elif color == "positive":
        color_class = "kpi-positive"

    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value {color_class}">
                {value}
            </div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def style_chart(fig, height=360):

    fig.update_layout(
        height=height,
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(
            family="Inter",
            color="#C4D0DE",
            size=11
        ),
        margin=dict(
            l=15,
            r=15,
            t=45,
            b=15
        ),
        hoverlabel=dict(
            bgcolor="#1C2B40",
            font_color="#FFFFFF"
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)"
        )
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor=GRID
    )

    fig.update_yaxes(
        gridcolor=GRID,
        zeroline=False,
        linecolor=GRID
    )

    return fig


def section_heading(label, title):

    st.markdown(
        f"""
        <div class="section-label">{label}</div>
        <h3 style="margin-top:0;">{title}</h3>
        """,
        unsafe_allow_html=True
    )


# ==========================================================
# 4. LOAD AND VALIDATE FILES
# ==========================================================

st.markdown(
    """
    <div class="brand">QUANTITATIVE RESEARCH PLATFORM</div>
    <div class="hero-title">STAT-ARB ENGINE</div>
    <div class="hero-subtitle">
        Statistical Arbitrage Research |
        Walk-Forward Backtesting V2
    </div>
    """,
    unsafe_allow_html=True
)

missing = [
    str(path.relative_to(ROOT))
    for path in FILES.values()
    if not path.exists()
]

if missing:

    st.error(
        "Required V2 result files are missing. "
        "Run the V2 backtester first."
    )

    st.code("\n".join(missing))

    st.stop()


summary = load_csv(
    str(FILES["summary"]),
    FILES["summary"].stat().st_mtime
)

trades = load_csv(
    str(FILES["trades"]),
    FILES["trades"].stat().st_mtime
)

equity = load_csv(
    str(FILES["equity"]),
    FILES["equity"].stat().st_mtime
)


if summary is None or trades is None or equity is None:

    st.error("One or more result files could not be loaded.")
    st.stop()


# ==========================================================
# 5. DATA VALIDATION
# ==========================================================

required_columns = [
    (
        summary,
        [
            "Pair",
            "Closed_Trades",
            "Open_Trades",
            "Realised_Net_PnL"
        ]
    ),
    (
        trades,
        [
            "Pair",
            "Status",
            "Net_PnL",
            "Exit_Reason"
        ]
    ),
    (
        equity,
        [
            "Pair",
            "Fold",
            "Date",
            "Mark_To_Market_Equity"
        ]
    )
]

for dataframe, columns in required_columns:

    absent = [
        column
        for column in columns
        if column not in dataframe.columns
    ]

    if absent:

        st.error(
            "Unexpected CSV schema. Missing columns: "
            + ", ".join(absent)
        )

        st.stop()


# ==========================================================
# 6. DATA PREPARATION
# ==========================================================

equity["Date"] = pd.to_datetime(
    equity["Date"],
    errors="coerce"
)

numeric_equity_columns = [
    "Mark_To_Market_Equity",
    "Daily_Gross_PnL",
    "Daily_Realised_Net_PnL",
    "Cumulative_Realised_Net_PnL",
    "Open_Gross_Unrealised_PnL",
    "Open_Entry_Costs"
]

for column in numeric_equity_columns:

    if column in equity.columns:

        equity[column] = pd.to_numeric(
            equity[column],
            errors="coerce"
        )


for column in [
    "Entry_Date",
    "Exit_Date",
    "Signal_Date",
    "Exit_Signal_Date"
]:

    if column in trades.columns:

        trades[column] = pd.to_datetime(
            trades[column],
            errors="coerce"
        )


numeric_trade_columns = [
    "Net_PnL",
    "Gross_PnL",
    "Transaction_Cost",
    "Entry_Cost",
    "Exit_Cost",
    "Estimated_Net_PnL_If_Closed",
    "Entry_Signal_ZScore",
    "Entry_Execution_ZScore",
    "Exit_Signal_ZScore",
    "Exit_Execution_ZScore",
    "Holding_Intervals"
]

for column in numeric_trade_columns:

    if column in trades.columns:

        trades[column] = pd.to_numeric(
            trades[column],
            errors="coerce"
        )


numeric_summary_columns = [
    "Realised_Net_PnL",
    "Closed_Trades",
    "Open_Trades",
    "Total_Trades",
    "Wins",
    "Losses",
    "Win_Rate_Percent",
    "Profit_Factor"
]

for column in numeric_summary_columns:

    if column in summary.columns:

        summary[column] = pd.to_numeric(
            summary[column],
            errors="coerce"
        )


# ==========================================================
# 7. TRADE CLASSIFICATION
# ==========================================================

closed = trades[
    trades["Status"]
    .astype(str)
    .str.upper()
    .eq("CLOSED")
].copy()

opened = trades[
    trades["Status"]
    .astype(str)
    .str.upper()
    .eq("OPEN")
].copy()


# ==========================================================
# 8. PERFORMANCE CALCULATIONS
# ==========================================================

realised_net = pd.to_numeric(
    closed.get(
        "Net_PnL",
        pd.Series(dtype=float)
    ),
    errors="coerce"
).sum()

closed_gross = pd.to_numeric(
    closed.get(
        "Gross_PnL",
        pd.Series(dtype=float)
    ),
    errors="coerce"
).sum()

costs = pd.to_numeric(
    closed.get(
        "Transaction_Cost",
        pd.Series(dtype=float)
    ),
    errors="coerce"
).sum()

if len(closed):

    win_rate = (
        pd.to_numeric(
            closed["Net_PnL"],
            errors="coerce"
        ).gt(0).mean()
        * 100
    )

else:

    win_rate = 0.0


if len(opened) and "Estimated_Net_PnL_If_Closed" in opened.columns:

    estimated_open_net = pd.to_numeric(
        opened["Estimated_Net_PnL_If_Closed"],
        errors="coerce"
    ).sum()

else:

    estimated_open_net = 0.0


# ==========================================================
# 9. SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">STAT-ARB ENGINE</div>
        <div style="font-size:12px;color:#8FA3B8;">
            QUANT RESEARCH TERMINAL
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### Research Workspace")

    st.markdown(
        """
        **Model:** Walk-Forward V2

        **Data:** Daily historical prices

        **Execution:** Next-session close

        **Capital per fold:** ₹1,00,000

        **Transaction cost:** 5 bps per leg per side
        """
    )

    st.divider()

    st.markdown("### Dataset Status")

    st.markdown(
        '<span class="status-pill">DATA LOADED</span>',
        unsafe_allow_html=True
    )

    st.caption(
        f"Pairs analysed: {len(summary)}"
    )

    st.caption(
        f"Trade records: {len(trades)}"
    )

    st.caption(
        f"Equity records: {len(equity)}"
    )

    st.divider()

    if st.button("Refresh dashboard", width="stretch"):

        st.cache_data.clear()
        st.rerun()

    st.caption(
        "Research build | Not a live trading system"
    )


# ==========================================================
# 10. TOP PERFORMANCE OVERVIEW
# ==========================================================

section_heading(
    "PERFORMANCE OVERVIEW",
    "Strategy Performance"
)

k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    kpi_card(
        "CLOSED TRADES",
        f"{len(closed)}",
        "Completed positions"
    )

with k2:
    kpi_card(
        "OPEN TRADES",
        f"{len(opened)}",
        "Unclosed positions"
    )

with k3:
    kpi_card(
        "REALISED NET P&L",
        money(realised_net),
        "After recorded transaction costs",
        "negative" if realised_net < 0 else "positive"
    )

with k4:
    kpi_card(
        "WIN RATE",
        f"{win_rate:.1f}%",
        "Closed trades only",
        "negative" if win_rate < 50 else "positive"
    )

with k5:
    kpi_card(
        "TRANSACTION COSTS",
        money(costs),
        "Closed trade costs"
    )


st.markdown("<br>", unsafe_allow_html=True)

st.markdown(
    f"""
    <div class="warning-panel">
        <b>Capital methodology:</b>
        Each walk-forward fold starts with independent
        ₹100,000 capital. Fold results must not be added
        together as one continuously compounded portfolio.
        <br><br>
        <b>Closed gross P&L:</b> {money(closed_gross)}
        &nbsp; | &nbsp;
        <b>Estimated open net P&L:</b>
        {money(estimated_open_net)}
        <br>
        Estimated open P&L is not realised and is not included
        in the realised net P&L KPI.
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# 11. MAIN NAVIGATION
# ==========================================================

overview_tab, pairs_tab, trades_tab, diagnostics_tab = st.tabs(
    [
        "Overview",
        "Pair Analytics",
        "Trade Book",
        "Research Diagnostics"
    ]
)


# ==========================================================
# 12. OVERVIEW TAB
# ==========================================================

with overview_tab:

    section_heading(
        "PORTFOLIO MONITOR",
        "Equity & Risk Analysis"
    )

    pairs = sorted(
        equity["Pair"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    if pairs:

        selected_pair = st.selectbox(
            "Select stock pair",
            pairs,
            key="overview_pair"
        )

        pair_equity = equity[
            equity["Pair"].astype(str).eq(selected_pair)
        ].copy()

        folds = sorted(
            pair_equity["Fold"]
            .dropna()
            .unique()
            .tolist(),
            key=str
        )

        if folds:

            selected_fold = st.selectbox(
                "Select independent fold",
                folds,
                key="overview_fold"
            )

            curve = pair_equity[
                pair_equity["Fold"].astype(str)
                .eq(str(selected_fold))
            ].copy()

            curve = curve.sort_values("Date")

            if not curve.empty:

                curve["Drawdown_Percent"] = (
                    (
                        curve["Mark_To_Market_Equity"]
                        /
                        curve["Mark_To_Market_Equity"].cummax()
                    ) - 1
                ) * 100

                chart_col1, chart_col2 = st.columns(
                    [2, 1]
                )

                with chart_col1:

                    fig_equity = px.line(
                        curve,
                        x="Date",
                        y="Mark_To_Market_Equity",
                        title="Mark-to-Market Equity Curve"
                    )

                    fig_equity.update_traces(
                        line=dict(
                            color=TEAL,
                            width=2.5
                        ),
                        fill="tozeroy",
                        fillcolor="rgba(25,198,180,0.08)"
                    )

                    fig_equity = style_chart(
                        fig_equity,
                        390
                    )

                    fig_equity.update_yaxes(
                        title="Equity (₹)"
                    )

                    st.plotly_chart(
                        fig_equity,
                        width="stretch"
                    )

                with chart_col2:

                    fig_drawdown = px.area(
                        curve,
                        x="Date",
                        y="Drawdown_Percent",
                        title="Drawdown Profile"
                    )

                    fig_drawdown.update_traces(
                        line=dict(
                            color=RED,
                            width=2
                        ),
                        fillcolor="rgba(240,107,117,0.16)"
                    )

                    fig_drawdown = style_chart(
                        fig_drawdown,
                        390
                    )

                    fig_drawdown.update_yaxes(
                        title="Drawdown (%)"
                    )

                    st.plotly_chart(
                        fig_drawdown,
                        width="stretch"
                    )

                max_drawdown = curve[
                    "Drawdown_Percent"
                ].min()

                ending_equity = curve[
                    "Mark_To_Market_Equity"
                ].iloc[-1]

                m1, m2, m3 = st.columns(3)

                m1.metric(
                    "Ending Mark-to-Market Equity",
                    money(ending_equity)
                )

                m2.metric(
                    "Maximum Drawdown",
                    f"{max_drawdown:.2f}%"
                )

                m3.metric(
                    "Observations",
                    f"{len(curve):,}"
                )

            else:

                st.info(
                    "No equity observations available for this fold."
                )

        else:

            st.info(
                "No walk-forward folds available for this pair."
            )

    else:

        st.info("No equity curve data available.")


# ==========================================================
# 13. PAIR ANALYTICS TAB
# ==========================================================

with pairs_tab:

    section_heading(
        "CROSS-SECTIONAL ANALYSIS",
        "Pair-Level Performance"
    )

    display_columns = [
        "Rank",
        "Pair",
        "Valid_Folds",
        "Total_Trades",
        "Closed_Trades",
        "Open_Trades",
        "Wins",
        "Losses",
        "Win_Rate_Percent",
        "Stop_Loss_Exits",
        "Mean_Reversion_Exits",
        "Rejected_Stale_Entries",
        "Realised_Net_PnL",
        "Profit_Factor"
    ]

    available_columns = [
        column
        for column in display_columns
        if column in summary.columns
    ]

    st.dataframe(
        summary[available_columns],
        width="stretch",
        hide_index=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    if (
        "Pair" in summary.columns
        and "Realised_Net_PnL" in summary.columns
    ):

        pair_chart_data = summary.copy()

        pair_chart_data["Realised_Net_PnL"] = (
            pd.to_numeric(
                pair_chart_data["Realised_Net_PnL"],
                errors="coerce"
            )
        )

        pair_chart_data = pair_chart_data.dropna(
            subset=["Realised_Net_PnL"]
        )

        pair_chart_data = pair_chart_data.sort_values(
            "Realised_Net_PnL"
        )

        if not pair_chart_data.empty:

            fig_pairs = px.bar(
                pair_chart_data,
                x="Realised_Net_PnL",
                y="Pair",
                orientation="h",
                title="Realised Net P&L by Pair",
                text="Realised_Net_PnL"
            )

            fig_pairs.update_traces(
                marker_color=[
                    GREEN if value >= 0 else RED
                    for value in pair_chart_data[
                        "Realised_Net_PnL"
                    ]
                ],
                texttemplate="₹%{x:,.0f}",
                textposition="outside"
            )

            fig_pairs = style_chart(
                fig_pairs,
                max(350, len(pair_chart_data) * 42)
            )

            fig_pairs.update_layout(
                showlegend=False,
                xaxis_title="Realised Net P&L (₹)",
                yaxis_title=""
            )

            st.plotly_chart(
                fig_pairs,
                width="stretch"
            )


# ==========================================================
# 14. TRADE BOOK TAB
# ==========================================================

with trades_tab:

    section_heading(
        "EXECUTION RECORDS",
        "Trade Book & Exit Analysis"
    )

    status_filter = st.multiselect(
        "Trade status",
        ["CLOSED", "OPEN"],
        default=["CLOSED", "OPEN"]
    )

    filtered = trades[
        trades["Status"]
        .astype(str)
        .str.upper()
        .isin(status_filter)
    ].copy()

    trade_columns = [
        "Pair",
        "Fold",
        "Direction",
        "Signal_Date",
        "Entry_Date",
        "Entry_Signal_ZScore",
        "Entry_Execution_ZScore",
        "Exit_Signal_Date",
        "Exit_Date",
        "Exit_Execution_ZScore",
        "Exit_Reason",
        "Gross_PnL",
        "Transaction_Cost",
        "Net_PnL",
        "Estimated_Net_PnL_If_Closed",
        "Holding_Intervals",
        "Status"
    ]

    available_trade_columns = [
        column
        for column in trade_columns
        if column in filtered.columns
    ]

    st.dataframe(
        filtered[available_trade_columns],
        width="stretch",
        hide_index=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        if (
            not closed.empty
            and "Exit_Reason" in closed.columns
        ):

            exit_counts = (
                closed["Exit_Reason"]
                .fillna("Not specified")
                .astype(str)
                .value_counts()
                .reset_index()
            )

            exit_counts.columns = [
                "Exit Reason",
                "Trade Count"
            ]

            fig_exit = px.pie(
                exit_counts,
                names="Exit Reason",
                values="Trade Count",
                title="Closed Trade Exit Distribution",
                hole=0.65
            )

            fig_exit.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )

            fig_exit = style_chart(
                fig_exit,
                350
            )

            st.plotly_chart(
                fig_exit,
                width="stretch"
            )

        else:

            st.info("No closed trade exit data available.")

    with chart_col2:

        if (
            not closed.empty
            and "Net_PnL" in closed.columns
        ):

            pnl_data = closed.dropna(
                subset=["Net_PnL"]
            )

            if not pnl_data.empty:

                fig_pnl = px.histogram(
                    pnl_data,
                    x="Net_PnL",
                    nbins=15,
                    title="Closed Trade Net P&L Distribution"
                )

                fig_pnl.update_traces(
                    marker_color=TEAL
                )

                fig_pnl = style_chart(
                    fig_pnl,
                    350
                )

                fig_pnl.update_xaxes(
                    title="Net P&L (₹)"
                )

                fig_pnl.update_yaxes(
                    title="Number of Trades"
                )

                st.plotly_chart(
                    fig_pnl,
                    width="stretch"
                )

            else:

                st.info("No valid P&L observations.")

        else:

            st.info("No closed trade P&L available.")


# ==========================================================
# 15. RESEARCH DIAGNOSTICS TAB
# ==========================================================

with diagnostics_tab:

    section_heading(
        "MODEL VALIDATION",
        "Walk-Forward Research Diagnostics"
    )

    total_trades = len(trades)

    stop_exits = 0
    mean_exits = 0
    stale_rejections = 0

    if "Exit_Reason" in closed.columns:

        exit_reasons = (
            closed["Exit_Reason"]
            .fillna("")
            .astype(str)
            .str.upper()
        )

        stop_exits = exit_reasons.str.contains(
            "STOP",
            regex=False
        ).sum()

        mean_exits = exit_reasons.str.contains(
            "MEAN",
            regex=False
        ).sum()

    if "Rejected_Stale_Entries" in summary.columns:

        stale_rejections = pd.to_numeric(
            summary["Rejected_Stale_Entries"],
            errors="coerce"
        ).fillna(0).sum()

    d1, d2, d3, d4 = st.columns(4)

    d1.metric(
        "Pairs Analysed",
        f"{len(summary)}"
    )

    d2.metric(
        "Total Trade Records",
        f"{total_trades}"
    )

    d3.metric(
        "Stop-Loss Exit Labels",
        f"{stop_exits}"
    )

    d4.metric(
        "Mean-Reversion Exit Labels",
        f"{mean_exits}"
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.metric(
        "Rejected Stale Entries",
        f"{stale_rejections:,.0f}"
    )

    st.markdown(
        """
        <div class="info-panel">
            <b>Walk-forward methodology</b><br><br>
            • Model parameters are estimated using training data only.<br>
            • Test-window signals use the training estimates.<br>
            • Signal dates and execution dates are recorded separately.<br>
            • Stale entry signals are rejected at execution.<br>
            • Each fold starts with independent ₹100,000 capital.<br>
            • Transaction costs are modelled at 5 bps per leg per side.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="warning-panel">
            <b>Research limitations</b><br><br>
            • Fixed-notional daily-close approximation.<br>
            • No exact share-by-share execution.<br>
            • No intraday execution modelling.<br>
            • No opening-gap modelling.<br>
            • No slippage or market-impact modelling.<br>
            • No liquidity constraints.<br>
            • No short-selling availability modelling.<br>
            • Transaction costs are illustrative.<br>
            • Historical results do not establish future profitability.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.caption(
        "Exit labels are displayed from the supplied trade ledger. "
        "They are not independently validated by this dashboard."
    )


# ==========================================================
# 16. FOOTER
# ==========================================================

st.divider()

footer_left, footer_right = st.columns(2)

with footer_left:

    st.caption(
        "STAT-ARB ENGINE | Quantitative Research Platform"
    )

with footer_right:

    st.caption(
        "Walk-Forward V2 | Educational and research purposes only"
    )
