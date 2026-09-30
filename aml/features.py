"""Per-transaction features that only look at strictly earlier transactions.

Run: python -m aml.features
Reads data/processed/transactions_clean.parquet and writes data/processed/features.parquet
and reports/feature_dictionary.md.

Timestamps have minute resolution and the order within a minute is unknown, so a
transaction's history is every transaction of the same account with an earlier
minute. Other transactions in the same minute are never visible to each other.
"""
import time

import polars as pl

from aml.config import CLEAN_PARQUET, FEATURES_PARQUET, REPORTS_DIR
from aml.report import markdown_table

WINDOWS = ["1h", "24h", "7d"]

# name -> (uses history?, description). Also the source for the feature dictionary.
FEATURES = {
    "log_amount_usd": (False, "log(1 + amount paid in USD)."),
    "payment_format": (False, "Payment format: ACH, Bitcoin, Cash, Cheque, Credit Card, Reinvestment, Wire."),
    "is_cross_bank": (False, "1 if sender and receiver banks differ."),
    "is_cross_currency": (False, "1 if payment currency differs from receiving currency."),
    "is_self_transfer": (False, "1 if sender and receiver are the same account."),
    "is_same_entity": (False, "1 if sender and receiver accounts belong to the same entity (accounts file)."),
    "from_entity_type": (False, "Sender entity type from the accounts file (Corporation, Partnership, ...)."),
    "to_entity_type": (False, "Receiver entity type from the accounts file."),
    "hour_of_day": (False, "Hour of the timestamp, 0-23."),
    "is_night": (False, "1 if the hour is 00-05."),
    **{f"sender_out_count_{w}": (True, f"Sender's outgoing transactions in the previous {w}.") for w in WINDOWS},
    **{f"sender_out_sum_usd_{w}": (True, f"Sender's outgoing USD total in the previous {w}.") for w in WINDOWS},
    **{f"receiver_in_count_{w}": (True, f"Receiver's incoming transactions in the previous {w}.") for w in WINDOWS},
    **{f"receiver_in_sum_usd_{w}": (True, f"Receiver's incoming USD total in the previous {w}.") for w in WINDOWS},
    "sender_amount_to_mean_7d": (True, "Amount / sender's mean outgoing amount in the previous 7d. Null without history."),
    "sender_log_amount_zscore_7d": (True, "(log amount - mean) / std of the sender's outgoing log amounts in the "
                                          "previous 7d. Null with fewer than 2 prior transactions or zero spread."),
    "sender_distinct_receivers": (True, "Distinct accounts the sender paid before this transaction (since data start)."),
    "receiver_distinct_senders": (True, "Distinct accounts that paid the receiver before this transaction (since data start)."),
    "is_new_counterparty": (True, "1 if the sender never paid this receiver before."),
}
FEATURE_COLUMNS = list(FEATURES)
CATEGORICAL_FEATURES = ["payment_format", "from_entity_type", "to_entity_type"]
ID_COLUMNS = ["tx_id", "timestamp", "sender", "receiver", "amount_usd", "is_laundering"]


def _prior(expr: pl.Expr, how: str, window: str, account: str) -> pl.Expr:
    """`how` (sum/mean/std) of `expr` over the account's transactions in [t - window, t).

    closed="left" excludes the current minute, so neither this transaction nor
    others in the same minute are counted.
    """
    rolling = getattr(expr, f"rolling_{how}_by")
    return rolling("timestamp", window_size=window, closed="left").over(account)


def _distinct_prior(df: pl.DataFrame, account: str, counterparty: str, name: str) -> pl.DataFrame:
    """Add the number of distinct counterparties seen by `account` strictly before each row.

    A counterparty counts from the minute of its first transaction with the account, so
    we count pair first-appearances and look up the running total at the last minute
    strictly before each transaction (as-of join without exact matches).
    """
    running = (
        df.group_by(account, counterparty)
        .agg(pl.col("timestamp").min().alias("first_seen"))
        .group_by(account, "first_seen")
        .len()
        .sort("first_seen")
        .with_columns(pl.col("len").cum_sum().over(account).alias(name))
        .drop("len")
    )
    return (
        df.join_asof(running, left_on="timestamp", right_on="first_seen", by=account,
                     strategy="backward", allow_exact_matches=False, check_sortedness=False)
        .drop("first_seen")
        .with_columns(pl.col(name).fill_null(0))
    )


def build_features(tx: pl.DataFrame) -> pl.DataFrame:
    df = tx.sort("timestamp", "tx_id").with_columns(
        (pl.col("from_bank") + ":" + pl.col("from_account")).alias("sender"),
        (pl.col("to_bank") + ":" + pl.col("to_account")).alias("receiver"),
        pl.col("amount_usd").log1p().alias("log_amount_usd"),
        pl.lit(1, pl.UInt32).alias("_one"),
    )

    # Rolling windows
    df = df.with_columns(
        *(_prior(pl.col("_one"), "sum", w, "sender").fill_null(0).alias(f"sender_out_count_{w}") for w in WINDOWS),
        *(_prior(pl.col("amount_usd"), "sum", w, "sender").fill_null(0).alias(f"sender_out_sum_usd_{w}") for w in WINDOWS),
        *(_prior(pl.col("_one"), "sum", w, "receiver").fill_null(0).alias(f"receiver_in_count_{w}") for w in WINDOWS),
        *(_prior(pl.col("amount_usd"), "sum", w, "receiver").fill_null(0).alias(f"receiver_in_sum_usd_{w}") for w in WINDOWS),
        _prior(pl.col("log_amount_usd"), "mean", "7d", "sender").alias("_log_mean_7d"),
        _prior(pl.col("log_amount_usd"), "std", "7d", "sender").fill_nan(None).alias("_log_std_7d"),
    )

    # Amount relative to the sender's own recent behaviour
    mean_7d = pl.col("sender_out_sum_usd_7d") / pl.col("sender_out_count_7d")
    df = df.with_columns(
        pl.when(pl.col("sender_out_count_7d") > 0).then(pl.col("amount_usd") / mean_7d)
        .alias("sender_amount_to_mean_7d"),
        pl.when(pl.col("_log_std_7d") > 0)
        .then((pl.col("log_amount_usd") - pl.col("_log_mean_7d")) / pl.col("_log_std_7d"))
        .alias("sender_log_amount_zscore_7d"),
    )

    # Counterparties
    df = _distinct_prior(df, "sender", "receiver", "sender_distinct_receivers")
    df = _distinct_prior(df, "receiver", "sender", "receiver_distinct_senders")
    df = df.with_columns(
        (pl.col("timestamp").min().over("sender", "receiver") == pl.col("timestamp")).alias("is_new_counterparty"),
    )

    # Attributes of the transaction itself
    df = df.with_columns(
        (pl.col("from_bank") != pl.col("to_bank")).alias("is_cross_bank"),
        (pl.col("payment_currency") != pl.col("receiving_currency")).alias("is_cross_currency"),
        (pl.col("sender") == pl.col("receiver")).alias("is_self_transfer"),
        (pl.col("from_entity_id") == pl.col("to_entity_id")).alias("is_same_entity"),
        pl.col("timestamp").dt.hour().cast(pl.Int8).alias("hour_of_day"),
        (pl.col("timestamp").dt.hour() < 6).alias("is_night"),
    )

    flags = [c for c in FEATURE_COLUMNS if c.startswith("is_")]
    return df.with_columns(pl.col(flags).cast(pl.Int8)).select(ID_COLUMNS + FEATURE_COLUMNS)


def write_feature_dictionary(features: pl.DataFrame) -> None:
    null_pct = features.select(pl.col(FEATURE_COLUMNS).null_count() / features.height * 100).row(0, named=True)
    rows = [
        {
            "Feature": f"`{name}`",
            "Type": "categorical" if name in CATEGORICAL_FEATURES else str(features.schema[name]),
            "Uses history": uses_history,
            "Description": description,
            "% null": f"{null_pct[name]:.2f}%",
        }
        for name, (uses_history, description) in FEATURES.items()
    ]
    text = f"""# Feature dictionary

Generated by `python -m aml.features` over {features.height:,} transactions. One row per transaction.

## How history is defined

- History features ("Uses history" = yes) use only transactions of the same account with a **strictly earlier
  timestamp**. Timestamps have minute resolution and the order within a minute is unknown, so transactions in the
  same minute never see each other, and a transaction never sees itself.
- Sender features use the sender's **outgoing** transactions; receiver features use the receiver's **incoming**
  transactions. An account is (bank ID, account number).
- Windows are `[t - window, t)`. Amounts are in USD, converted with the rates in the data quality report.
- `tests/test_no_future_leakage.py` checks this: for sampled transactions, deleting every later and same-minute
  transaction does not change any feature value.

## Caveats

- The data starts on 2022-09-01, so windows are truncated near the start: 24h windows are complete from Sep 2,
  7d windows from Sep 8. `sender_distinct_receivers` and `receiver_distinct_senders` count since data start, so
  they grow over time. Both effects make early rows look like they have less history than they really would.
- Null means "not defined" (no prior transactions), not zero. The models handle nulls explicitly.

## Features

{markdown_table(rows)}

ID columns kept alongside the features (not model inputs): {", ".join(f"`{c}`" for c in ID_COLUMNS)}.
"""
    (REPORTS_DIR / "feature_dictionary.md").write_text(text, encoding="utf-8")


def main() -> None:
    start = time.time()
    tx = pl.read_parquet(CLEAN_PARQUET)
    features = build_features(tx)
    assert features.height == tx.height
    features.write_parquet(FEATURES_PARQUET)
    write_feature_dictionary(features)
    print(f"{features.height:,} rows x {len(FEATURE_COLUMNS)} features in {time.time() - start:.0f}s")
    print(f"wrote {FEATURES_PARQUET} and reports/feature_dictionary.md")


if __name__ == "__main__":
    main()
