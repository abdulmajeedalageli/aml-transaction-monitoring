"""Parse HI-Small_Patterns.txt and link its transactions to the clean data.

The file lists laundering transactions in blocks:
    BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16-degree Fan-Out
    <transaction rows, same format as the transactions CSV>
    END LAUNDERING ATTEMPT - FAN-OUT
"""
import io
import re

import polars as pl

from aml.config import PATTERNS_TXT
from aml.load import TRANSACTION_SCHEMA

HEADER = re.compile(r"^BEGIN LAUNDERING ATTEMPT - ([A-Z-]+)")
MATCH_KEYS = [
    "timestamp", "from_bank", "from_account", "to_bank", "to_account",
    "amount_paid", "payment_currency", "amount_received", "receiving_currency", "payment_format",
]


def read_patterns(path=PATTERNS_TXT) -> pl.DataFrame:
    """One row per listed transaction, with its attempt number and pattern type."""
    lines, attempts, patterns = [], [], []
    attempt, pattern = -1, None
    for line in path.read_text().splitlines():
        header = HEADER.match(line)
        if header:
            attempt += 1
            pattern = header.group(1)
        elif line.startswith("END"):
            pattern = None
        elif line.strip():
            lines.append(line)
            attempts.append(attempt)
            patterns.append(pattern)
    rows = pl.read_csv(io.StringIO("\n".join(lines)), has_header=False, schema=TRANSACTION_SCHEMA)
    return rows.with_columns(
        pl.Series("attempt", attempts),
        pl.Series("pattern", patterns),
        pl.col("timestamp").str.strptime(pl.Datetime("us"), "%Y/%m/%d %H:%M"),
        pl.col("from_bank").str.strip_chars_start("0"),  # same bank ID convention as the clean data
        pl.col("to_bank").str.strip_chars_start("0"),
    )


def link_patterns(clean: pl.DataFrame, patterns: pl.DataFrame) -> pl.DataFrame:
    """Pattern rows with the tx_id of the matching clean transaction (null if not found)."""
    return patterns.join(clean.select(MATCH_KEYS + ["tx_id"]), on=MATCH_KEYS, how="left")
