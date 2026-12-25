
# ==========================================
# STAT-ARB ENGINE
# 10-PAIR CONFIGURATION
# ==========================================

PAIR_UNIVERSE = [
    ("HDFCBANK", "ICICIBANK"),
    ("SBIN", "AXISBANK"),
    ("KOTAKBANK", "INDUSINDBK"),
    ("BANKBARODA", "CANBK"),
    ("PNB", "UNIONBANK"),
    ("FEDERALBNK", "IDFCFIRSTB"),
    ("HDFCBANK", "AXISBANK"),
    ("ICICIBANK", "KOTAKBANK"),
    ("SBIN", "BANKBARODA"),
    ("AXISBANK", "INDUSINDBK"),
]

# Active pair for individual research
ACTIVE_PAIR = PAIR_UNIVERSE[0]

# Historical data settings
LOOKBACK_PERIOD = "5y"
DATA_INTERVAL = "1d"

# Stock exchange suffix for Yahoo Finance
EXCHANGE_SUFFIX = ".NS"
