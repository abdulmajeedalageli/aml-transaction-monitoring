"""Readers for the raw IBM AML files."""
import polars as pl

from aml.config import ACCOUNTS_CSV, TRANSACTIONS_CSV

# The raw header calls both the sender and the receiver column "Account",
# so we supply our own names. Bank codes are strings to keep leading zeros.
TRANSACTION_SCHEMA = {
    "timestamp": pl.String,
    "from_bank": pl.String,
    "from_account": pl.String,
    "to_bank": pl.String,
    "to_account": pl.String,
    "amount_received": pl.Float64,
    "receiving_currency": pl.String,
    "amount_paid": pl.Float64,
    "payment_currency": pl.String,
    "payment_format": pl.String,
    "is_laundering": pl.Int8,
}

ACCOUNT_SCHEMA = {
    "bank_name": pl.String,
    "bank_id": pl.String,
    "account": pl.String,
    "entity_id": pl.String,
    "entity_name": pl.String,
}


def read_transactions(path=TRANSACTIONS_CSV) -> pl.DataFrame:
    return pl.read_csv(path, has_header=False, skip_rows=1, schema=TRANSACTION_SCHEMA)


def read_accounts(path=ACCOUNTS_CSV) -> pl.DataFrame:
    return pl.read_csv(path, has_header=False, skip_rows=1, schema=ACCOUNT_SCHEMA)
