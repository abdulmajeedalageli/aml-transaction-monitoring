"""Paths and constants shared by the pipeline scripts."""
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"

TRANSACTIONS_CSV = RAW_DIR / "HI-Small_Trans.csv"
ACCOUNTS_CSV = RAW_DIR / "HI-Small_accounts.csv"
PATTERNS_TXT = RAW_DIR / "HI-Small_Patterns.txt"

CLEAN_PARQUET = PROCESSED_DIR / "transactions_clean.parquet"
FEATURES_PARQUET = PROCESSED_DIR / "features.parquet"

# All boundaries below are half-open: a row belongs to [start, end).
DATA_START = datetime(2022, 9, 1)
# From 2022-09-11 the simulator stops producing normal activity: the remaining
# 1,108 rows are ~58% laundering, so they are dropped (see data quality report).
DATA_END = datetime(2022, 9, 11)

# Sep 1 is used only as feature history: every account starts with an empty
# history there, and all 481,056 Reinvestment transactions fall on that day.
BURN_IN_END = datetime(2022, 9, 2)
TRAIN_END = datetime(2022, 9, 7)
VALID_END = datetime(2022, 9, 9)

MODELS_DIR = ROOT / "models"
SCORES_PARQUET = PROCESSED_DIR / "scores.parquet"
FIGURES_DIR = REPORTS_DIR / "figures"
