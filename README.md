\# STAT-ARB ENGINE

\## Statistical Arbitrage Research \& Backtesting Platform



A Python-based quantitative research project focused on investigating statistical arbitrage and pairs-trading opportunities in Indian banking equities.



STAT-ARB ENGINE brings together financial data collection, statistical analysis, pair screening, backtesting, trade-level performance evaluation, and an interactive Streamlit dashboard.



\*\*Project purpose:\*\* Demonstrate quantitative research, Python programming, financial data analysis, backtesting methodology, and dashboard development.



> \*\*Important:\*\* This is an educational research prototype, not a live trading system. Historical backtest results do not establish future profitability.



\---



\## 1. Project Overview



The project investigates whether selected banking stocks exhibit statistical relationships that may be studied through a pairs-trading framework.



The research workflow includes:



\- Historical stock-price data collection.

\- Data cleaning and pair-dataset preparation.

\- Daily returns and correlation analysis.

\- Cointegration testing using the Engle-Granger method.

\- Hedge-ratio estimation using Ordinary Least Squares (OLS).

\- Spread calculation and stationarity testing using the Augmented Dickey-Fuller (ADF) test.

\- Z-score-based signal generation.

\- Swing and walk-forward backtesting.

\- Trade-level and portfolio-level performance analysis.

\- Interactive performance dashboard.



\## 2. Technology Stack



| Technology | Purpose |

|---|---|

| Python | Core programming |

| NumPy | Numerical calculations |

| Pandas | Financial data processing |

| SciPy | Statistical calculations |

| Statsmodels | Cointegration, ADF and statistical testing |

| yfinance | Historical market data |

| Matplotlib | Research visualisations |

| Streamlit | Interactive dashboard |

| Plotly | Interactive charts |



\## 3. Project Structure



```text

Stat\_Arb\_Engine/

│

├── data/

│   ├── raw/

│   └── processed/

│       └── walk\_forward\_results\_v2/

│

├── notebooks/

│

├── src/

│   ├── data\_download.py

│   ├── data\_cleaning.py

│   ├── returns\_analysis.py

│   ├── multi\_pair\_download.py

│   ├── multi\_pair\_validation.py

│   ├── build\_pair\_datasets.py

│   ├── swing\_scanner.py

│   ├── swing\_backtester.py

│   ├── walk\_forward\_backtester.py

│   ├── walk\_forward\_backtester\_v2.py

│   └── walk\_forward\_report.py

│

├── dashboard/

│   └── app.py

│

├── tests/

│

├── requirements.txt

└── README.md

```



\## 4. Statistical Research Methodology



\### Pair Screening

Candidate stock pairs are evaluated using correlation and cointegration tests.



\### Hedge Ratio Estimation

OLS regression is used to estimate the hedge ratio between two stocks.



\### Spread Analysis

The relationship between the two stocks is represented through a calculated spread.



\### Stationarity Testing

The ADF test is used to examine whether the spread behaves as a stationary time series.



\### Z-Score Analysis

The spread's deviation from its historical mean is measured using a Z-score.



\### Trading Signals

Z-score thresholds are used to identify potential long-spread and short-spread opportunities according to the strategy rules.



\## 5. Walk-Forward Backtesting



The V2 backtesting framework uses a walk-forward approach.



Key methodological features:



\- Model parameters are estimated using training data only.

\- Test-window signals use estimates from the training period.

\- Signal dates and execution dates are recorded separately.

\- Previous-session closing data generates signals.

\- Modelled execution takes place at the current session's close.

\- Stale entry signals are rejected at execution.

\- Each fold starts with independent capital of ₹1,00,000.

\- Transaction costs are modelled at 5 basis points per leg per side.



The framework produces trade records, pair-level summaries, fold-level summaries, and daily mark-to-market equity data.



\## 6. Latest V2 Backtesting Results



The supplied V2 research output contains:



| Metric | Result |

|---|---:|

| Total trade records | 38 |

| Closed trades | 17 |

| Open trades | 21 |

| Closed gross P\&L | -₹50,700.67 |

| Transaction costs | ₹1,700.00 |

| Closed realised net P\&L | -₹52,400.67 |

| Winning closed trades | 2 |

| Closed-trade win rate | 11.8% |



The results represent a negative research outcome in this particular backtest.



Each fold starts with independent capital. Fold results should not be added together as though they represent one continuously compounded portfolio.



Open-trade P\&L is not included in realised net P\&L.



\*\*Research interpretation:\*\* The current backtest does not demonstrate a profitable trading edge. The results are retained transparently as part of the research process rather than adjusted to produce attractive performance figures.



\## 7. Interactive Dashboard



The project includes a Streamlit dashboard with four main sections:



\- \*\*Overview:\*\* Equity curve, drawdown profile and performance metrics.

\- \*\*Pairs:\*\* Pair-level trade statistics and realised P\&L.

\- \*\*Trades:\*\* Closed and open trade records, P\&L and exit information.

\- \*\*Research Diagnostics:\*\* Backtesting methodology, trade statistics and model limitations.



\### Dashboard Preview



Add your actual dashboard screenshots here after capturing them.



\## 8. Installation and Setup



\### Requirements



\- Python 3.11 or later.

\- pip.

\- Internet connection for historical data downloads.



\### Step 1: Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd Stat\_Arb\_Engine

```



\### Step 2: Create a virtual environment



```bash

python -m venv .venv

```



\### Step 3: Activate the environment



Windows CMD:



```bat

.venv\\Scripts\\activate.bat

```



\### Step 4: Install dependencies



```bash

python -m pip install -r requirements.txt

```



\## 9. Running the Dashboard



From the project root, with the virtual environment activated:



```bash

streamlit run dashboard/app.py

```



The dashboard uses the V2 processed result files located in:



```text

data/processed/walk\_forward\_results\_v2/

```



Expected result files:



\- `walk\_forward\_daily\_equity\_v2.csv`

\- `walk\_forward\_fold\_summary\_v2.csv`

\- `walk\_forward\_pair\_summary\_v2.csv`

\- `walk\_forward\_trades\_v2.csv`



The V2 result files must be present before launching the dashboard.



\## 10. Research Limitations



This project uses simplified historical backtesting assumptions.



Current limitations include:



\- Daily closing-price data rather than intraday execution data.

\- No exact share-by-share execution simulation.

\- No opening-gap modelling.

\- No slippage or market-impact modelling.

\- No liquidity constraints.

\- No short-selling availability modelling.

\- Simplified illustrative transaction costs.

\- No broker integration or automated order placement.

\- Historical statistical relationships may change over time.



The results should be interpreted as research outputs, not predictions of future market performance.



\## 11. Future Development



Potential future research extensions include:



\- Additional statistical diagnostics.

\- More robust out-of-sample validation.

\- Improved transaction-cost and execution modelling.

\- Automated research reporting.

\- Additional visual analytics.

\- Improved testing and reproducibility.



These are potential extensions, not claims about currently implemented functionality.



\## 12. Disclaimer



STAT-ARB ENGINE is developed exclusively for educational, quantitative research, and portfolio demonstration purposes.



It is not investment advice, a recommendation to buy or sell securities, or a validated live-trading strategy.



The author makes no guarantee regarding the accuracy of third-party historical data or future strategy performance.
## Dashboard Preview

### Performance Overview

![STAT-ARB ENGINE Performance Overview](stat_arb_engine_overview.png)
### Pair Analytics

![STAT-ARB ENGINE Pair Analytics](stat_arb_engine_pair_analytics.png)
### Trade Book & Exit Analysis

![STAT-ARB ENGINE Trade Book](stat_arb_engine_trade_book.png)
### Research Diagnostics

![STAT-ARB ENGINE Research Diagnostics](research_diagnostics.png)

