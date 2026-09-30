"""Features must not use future data.

For a sample of transactions, delete every transaction that is later than it or in the
same minute, rebuild the features, and check the sampled transaction's features are
unchanged. If any feature looked at a later or same-minute transaction, its value would
change once that transaction is gone.

A negative control runs the same check against deliberately leaky feature code and
expects it to fail, so a passing test means something.
"""
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from aml import features
from aml.features import FEATURE_COLUMNS, build_features


def synthetic_transactions(n: int = 1500, seed: int = 0) -> pl.DataFrame:
    """Few accounts and few distinct minutes, so histories overlap and same-minute ties are common."""
    rng = np.random.default_rng(seed)
    minutes = rng.choice(rng.integers(0, 10 * 24 * 60, 400), n)  # spans 10 days, exercises all windows
    senders = rng.integers(0, 12, n)
    receivers = rng.integers(0, 12, n)
    start = datetime(2022, 9, 1)
    return pl.DataFrame({
        "tx_id": np.arange(n),
        "timestamp": [start + timedelta(minutes=int(m)) for m in minutes],
        "from_bank": [str(a % 3) for a in senders],
        "from_account": [f"A{a}" for a in senders],
        "to_bank": [str(a % 3) for a in receivers],
        "to_account": [f"A{a}" for a in receivers],
        "amount_usd": rng.lognormal(6, 2, n),
        "payment_currency": rng.choice(["US Dollar", "Euro"], n),
        "receiving_currency": rng.choice(["US Dollar", "Euro"], n),
        "payment_format": rng.choice(["ACH", "Cheque", "Wire"], n),
        "is_laundering": rng.integers(0, 2, n),
        "from_entity_id": [f"E{a // 2}" for a in senders],
        "to_entity_id": [f"E{a // 2}" for a in receivers],
        "from_entity_type": "Corporation",
        "to_entity_type": "Partnership",
    })


def rows_that_see_the_future(tx: pl.DataFrame, sample: pl.DataFrame) -> list[int]:
    """tx_ids in `sample` whose features change when later and same-minute transactions are deleted."""
    full = build_features(tx)
    changed = []
    for tx_id, t in sample.select("tx_id", "timestamp").iter_rows():
        visible = tx.filter((pl.col("timestamp") < t) | (pl.col("tx_id") == tx_id))
        rebuilt = build_features(visible).filter(pl.col("tx_id") == tx_id).select(FEATURE_COLUMNS)
        expected = full.filter(pl.col("tx_id") == tx_id).select(FEATURE_COLUMNS)
        try:
            assert_frame_equal(rebuilt, expected)
        except AssertionError:
            changed.append(tx_id)
    return changed


def test_features_ignore_later_and_same_minute_transactions():
    tx = synthetic_transactions()
    sample = build_features(tx).sample(80, seed=1)

    # The check only means something if sampled rows have history and same-minute neighbours.
    assert (sample["sender_out_count_1h"] > 0).any()
    assert (sample["sender_out_count_7d"] > 0).any()
    ties = tx.group_by("timestamp").len().filter(pl.col("len") > 1)["timestamp"]
    assert sample["timestamp"].is_in(ties.implode()).sum() > 40

    assert rows_that_see_the_future(tx, sample) == []


def _rolling_including_current_minute(expr, how, window, account):
    return getattr(expr, f"rolling_{how}_by")("timestamp", window_size=window, closed="both").over(account)


def _aggregate_over_whole_history(expr, how, window, account):
    return getattr(expr, how)().over(account)


def _distinct_counterparties_ever(df, account, counterparty, name):
    return df.with_columns(pl.col(counterparty).n_unique().over(account).alias(name))


@pytest.mark.parametrize("target, leaky", [
    ("_prior", _rolling_including_current_minute),
    ("_prior", _aggregate_over_whole_history),
    ("_distinct_prior", _distinct_counterparties_ever),
])
def test_check_catches_leaky_features(monkeypatch, target, leaky):
    monkeypatch.setattr(features, target, leaky)
    tx = synthetic_transactions()
    sample = build_features(tx).sample(80, seed=1)
    assert rows_that_see_the_future(tx, sample), f"leaky {leaky.__name__} was not detected"
