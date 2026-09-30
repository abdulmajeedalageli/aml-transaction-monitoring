"""Load, quality-check, join and clean the raw IBM AML transactions.

Run: python -m aml.clean
Writes data/processed/transactions_clean.parquet and reports/data_quality_report.md.
"""
import polars as pl

from aml.config import CLEAN_PARQUET, DATA_END, PROCESSED_DIR, REPORTS_DIR
from aml.load import TRANSACTION_SCHEMA, read_accounts, read_transactions
from aml.report import markdown_table, pct

USD = "US Dollar"
RAW_COLUMNS = list(TRANSACTION_SCHEMA)


def derive_usd_rates(tx: pl.DataFrame) -> pl.DataFrame:
    """US dollars per unit of each currency, implied by cross-currency rows involving USD.

    Small amounts are rounded (to the cent, or 1e-6 for Bitcoin), which distorts the
    implied rate, so only rows with at least $10 on the USD side are used.
    """
    paid_in_other = tx.filter(
        (pl.col("receiving_currency") == USD) & (pl.col("payment_currency") != USD) & (pl.col("amount_received") >= 10)
    ).select(pl.col("payment_currency").alias("currency"), (pl.col("amount_received") / pl.col("amount_paid")).alias("rate"))
    received_in_other = tx.filter(
        (pl.col("payment_currency") == USD) & (pl.col("receiving_currency") != USD) & (pl.col("amount_paid") >= 10)
    ).select(pl.col("receiving_currency").alias("currency"), (pl.col("amount_paid") / pl.col("amount_received")).alias("rate"))
    rates = (
        pl.concat([paid_in_other, received_in_other])
        .group_by("currency")
        .agg(pl.col("rate").median().alias("usd_per_unit"), pl.len().alias("rows_used"))
    )
    usd = pl.DataFrame({"currency": [USD], "usd_per_unit": [1.0], "rows_used": [0]}, schema=rates.schema)
    return pl.concat([rates, usd]).sort("currency")


def account_side(accounts: pl.DataFrame, prefix: str) -> pl.DataFrame:
    """Accounts file columns renamed for joining on the sender ('from') or receiver ('to') side."""
    return accounts.select(
        pl.col("bank_id").alias(f"{prefix}_bank_id"),
        pl.col("account").alias(f"{prefix}_account"),
        pl.col("entity_id").alias(f"{prefix}_entity_id"),
        pl.col("entity_type").alias(f"{prefix}_entity_type"),
        pl.col("bank_name").alias(f"{prefix}_bank_name"),
    )


def main() -> None:
    raw = read_transactions().with_row_index("tx_id")  # tx_id = 0-based data row in the raw CSV
    accounts = read_accounts()
    n_raw = raw.height

    tx = raw.with_columns(
        pl.col("timestamp").str.strptime(pl.Datetime("us"), "%Y/%m/%d %H:%M", strict=False),
        pl.col("from_bank").str.strip_chars_start("0").alias("from_bank_id"),
        pl.col("to_bank").str.strip_chars_start("0").alias("to_bank_id"),
    )
    rates = derive_usd_rates(tx)
    tx = tx.join(rates.select(pl.col("currency").alias("payment_currency"), "usd_per_unit"), on="payment_currency", how="left")
    tx = tx.with_columns((pl.col("amount_paid") * pl.col("usd_per_unit")).alias("amount_usd")).drop("usd_per_unit")
    assert tx["amount_usd"].null_count() == 0, "every payment currency needs a USD rate"

    checks: list[dict] = []

    def add(issue: str, affected: int, decision: str) -> None:
        checks.append({"Issue": issue, "Rows affected": affected, "% of rows": pct(affected, n_raw), "Decision": decision})

    def laundering(frame: pl.DataFrame) -> int:
        return int(frame["is_laundering"].sum())

    # Nulls and labels
    add("Null values (any column)", raw.filter(pl.any_horizontal(pl.all().is_null())).height, "None found; no action.")
    add("Label not 0/1", raw.filter(~pl.col("is_laundering").is_in([0, 1])).height, "None found; no action.")

    # Timestamps
    add("Unparseable timestamp", tx["timestamp"].null_count(), "None found; no action.")
    out_of_order = tx.select((pl.col("timestamp") < pl.col("timestamp").shift(1)).sum()).item()
    add("File only roughly in time order: row has an earlier timestamp than the row above it", out_of_order,
        "Sort by timestamp (then raw row) before any time-based step.")
    same_minute = tx.select((pl.len().over("from_bank_id", "from_account", "timestamp") > 1).sum()).item()
    add("Timestamps only have minute resolution: row shares its minute with another row from the same sender",
        same_minute,
        "Order within a minute is unknown, so history features use strictly earlier minutes only.")
    tail = tx.filter(pl.col("timestamp") >= DATA_END)
    add(f"Simulation tail on/after {DATA_END:%Y-%m-%d} ({laundering(tail):,} laundering, "
        f"{pct(laundering(tail), tail.height, 1)})", tail.height,
        "Dropped: normal activity has stopped, so these days would inflate any time-based test set.")

    # Duplicates
    in_dup_groups = raw.filter(raw.select(RAW_COLUMNS).is_duplicated())
    extra_copies = n_raw - raw.select(RAW_COLUMNS).unique().height
    add(f"Exact duplicate rows (extra copies; {in_dup_groups.height} rows in duplicate groups, "
        f"{laundering(in_dup_groups)} laundering)", extra_copies,
        "Dropped the extra copies. Without a transaction ID a genuine repeat cannot be told apart; "
        "the effect is negligible either way.")

    # Amounts
    add("Zero or negative amount (paid or received)",
        tx.filter((pl.col("amount_paid") <= 0) | (pl.col("amount_received") <= 0)).height, "None found; no action.")
    tiny = tx.filter(pl.col("amount_usd") < 0.01)
    add(f"Amount below 1 US cent after conversion ({laundering(tiny)} laundering)", tiny.height,
        "Kept: valid positive amounts in the simulator.")

    # Self-transfers
    self_tx = tx.filter((pl.col("from_bank_id") == pl.col("to_bank_id")) & (pl.col("from_account") == pl.col("to_account")))
    add(f"Self-transfer, same bank and account ({laundering(self_tx)} laundering, "
        f"rate {pct(laundering(self_tx), self_tx.height)})", self_tx.height,
        "Kept: real account activity (mostly Reinvestment). Flagged with feature is_self_transfer.")

    # Currencies
    cross_ccy = tx.filter(pl.col("payment_currency") != pl.col("receiving_currency"))
    add(f"Payment currency differs from receiving currency ({laundering(cross_ccy)} laundering)", cross_ccy.height,
        "Kept: FX payments. Flagged with is_cross_currency; all amounts converted to USD with rates derived from the data.")
    add("Same currency on both sides but amount paid differs from amount received",
        tx.filter((pl.col("payment_currency") == pl.col("receiving_currency"))
                  & (pl.col("amount_paid") != pl.col("amount_received"))).height,
        "None found; no action.")
    reinvest = tx.filter(pl.col("payment_format") == "Reinvestment")
    reinvest_days = reinvest["timestamp"].dt.date().unique().sort().to_list()
    add(f"Payment format 'Reinvestment' occurs only on {', '.join(map(str, reinvest_days))} "
        f"({laundering(reinvest)} laundering)", reinvest.height,
        "Kept. It explains that day's volume spike; Sep 1 is used as feature history only, so no model "
        "trains or is tested on Reinvestment rows.")
    is_btc_format = pl.col("payment_format") == "Bitcoin"
    add("Payment format 'Bitcoin' but payment currency is not Bitcoin, or the reverse",
        tx.filter(is_btc_format != (pl.col("payment_currency") == "Bitcoin")).height,
        "Kept: no way to tell which field is wrong; small.")

    # Bank codes and account identity
    add("Bank code zero-padded in transactions file (e.g. '010') but not in accounts file ('10')",
        tx.filter(pl.col("from_bank").str.starts_with("0") | pl.col("to_bank").str.starts_with("0")).height,
        "Leading zeros stripped; the stripped code (= accounts file Bank ID) is the bank identifier everywhere.")
    codes = pl.concat([tx["from_bank"], tx["to_bank"]]).unique().to_frame("code")
    codes = codes.with_columns(pl.col("code").str.strip_chars_start("0").alias("bank_id"))
    colliding = codes.filter(pl.len().over("bank_id") > 1)
    add(f"Inconsistent padding: {colliding.height} raw codes are {colliding['bank_id'].n_unique()} banks written "
        "two ways (e.g. '010' and '0010')",
        tx.filter(pl.col("from_bank").is_in(colliding["code"].to_list())
                  | pl.col("to_bank").is_in(colliding["code"].to_list())).height,
        "Treated as one bank: the accounts file has a single Bank ID and bank name for each pair. "
        "Matters for is_cross_bank.")
    shared_numbers = accounts.filter(pl.col("account").is_duplicated())["account"].unique().to_list()
    add(f"Account number used at two banks ({len(shared_numbers)} numbers)",
        tx.filter(pl.col("from_account").is_in(shared_numbers) | pl.col("to_account").is_in(shared_numbers)).height,
        "Accounts are identified by (bank, account number), never the number alone.")

    # Accounts file checks
    acc_checks = [
        {"Issue": "Null values (any column)",
         "Rows affected": accounts.filter(pl.any_horizontal(pl.all().is_null())).height, "Decision": "None found; no action."},
        {"Issue": "Duplicate (bank ID, account number)",
         "Rows affected": accounts.height - accounts.select("bank_id", "account").unique().height,
         "Decision": "None found; the pair is a valid join key."},
        {"Issue": "Account number appears under more than one bank ID",
         "Rows affected": accounts.filter(pl.col("account").is_duplicated()).height,
         "Decision": "Join on (bank ID, account number)."},
        {"Issue": "Bank ID with leading zeros",
         "Rows affected": accounts.filter(pl.col("bank_id").str.starts_with("0")).height, "Decision": "None found."},
    ]

    # Clean: drop tail and duplicates, join accounts, sort
    clean = tx.filter(pl.col("timestamp") < DATA_END).unique(subset=RAW_COLUMNS, keep="first", maintain_order=True)
    acc = accounts.with_columns(
        pl.col("bank_id").str.strip_chars_start("0"),
        pl.col("entity_name").str.replace(r"\s*#\d+$", "").alias("entity_type"),  # "Corporation #33520" -> "Corporation"
    )
    n_before_join = clean.height
    for side in ("from", "to"):
        clean = clean.join(account_side(acc, side), on=[f"{side}_bank_id", f"{side}_account"], how="left", validate="m:1")
    assert clean.height == n_before_join
    unmatched = clean.filter(pl.col("from_entity_id").is_null() | pl.col("to_entity_id").is_null()).height
    add("Sender or receiver not found in accounts file (after cleaning)", unmatched,
        "None found; no action." if unmatched == 0 else "Kept with null account attributes.")

    clean = clean.sort("timestamp", "tx_id").select(
        "tx_id", "timestamp",
        pl.col("from_bank_id").alias("from_bank"), "from_account", pl.col("to_bank_id").alias("to_bank"), "to_account",
        "amount_paid", "payment_currency", "amount_received", "receiving_currency", "amount_usd",
        "payment_format", "is_laundering",
        "from_entity_id", "from_entity_type", "from_bank_name", "to_entity_id", "to_entity_type", "to_bank_name",
    )
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean.write_parquet(CLEAN_PARQUET)

    # Rate check: converting both sides of FX rows should give (nearly) the same USD amount
    usd_gap = (
        cross_ccy.join(rates.select(pl.col("currency").alias("receiving_currency"), "usd_per_unit"), on="receiving_currency")
        .filter(pl.col("amount_usd") >= 10)
        .select(((pl.col("amount_received") * pl.col("usd_per_unit") / pl.col("amount_usd")) - 1).abs().alias("gap"))["gap"]
    )

    per_day = (
        tx.group_by(pl.col("timestamp").dt.date().alias("Date"))
        .agg(pl.len().alias("Rows"), pl.col("is_laundering").sum().cast(pl.Int64).alias("Laundering"))
        .sort("Date")
        .with_columns(
            pl.format("{}%", (pl.col("Laundering") / pl.col("Rows") * 100).round(3)).alias("Laundering rate"),
            (pl.col("Date") < DATA_END.date()).alias("Kept"),
        )
    )

    report = f"""# Data quality report

Source: IBM "HI-Small" synthetic AML dataset (simulated, not real bank data).
Generated by `python -m aml.clean`. Every number below is computed by that script.

## Summary

| | Rows | Laundering | Laundering rate |
|---|---|---|---|
| Raw transactions | {n_raw:,} | {laundering(raw):,} | {pct(laundering(raw), n_raw)} |
| Clean transactions | {clean.height:,} | {laundering(clean):,} | {pct(laundering(clean), clean.height)} |

Raw accounts file: {accounts.height:,} rows. Clean period: {clean['timestamp'].min():%Y-%m-%d %H:%M} to {clean['timestamp'].max():%Y-%m-%d %H:%M}.

## Transactions file

"% of rows" is relative to the {n_raw:,} raw transactions. Checks run on the raw data unless stated otherwise.

{markdown_table(checks)}

## Accounts file

{markdown_table(acc_checks)}

Entity types (from the entity name, e.g. "Corporation #33520" -> "Corporation"):

{markdown_table(acc['entity_type'].value_counts().sort('count', descending=True).rename({'entity_type': 'Entity type', 'count': 'Accounts'}))}

## Rows and laundering rate per day

{markdown_table(per_day)}

## Exchange rates derived from the data

No exchange-rate table ships with the dataset, so each rate is the median implied rate
(amount received / amount paid) over cross-currency rows involving USD with at least $10 on the USD side.

{markdown_table(rates.rename({'currency': 'Currency', 'usd_per_unit': 'USD per unit', 'rows_used': 'Rows used'}))}

Check: for cross-currency rows of at least $10, converting the received side with these rates differs from the
converted paid side by a median of {pct(usd_gap.median(), 1, 3)} (95th percentile {pct(usd_gap.quantile(0.95), 1, 3)}).

## Output

`data/processed/transactions_clean.parquet`: {clean.height:,} rows sorted by timestamp, with sender and receiver
account attributes (entity ID, entity type, bank name) and `amount_usd` (amount paid converted to USD).
`from_bank`/`to_bank` are bank IDs with leading zeros stripped, matching the accounts file.
`tx_id` is the 0-based data row of the raw CSV, so every row can be traced back to the source file.
"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "data_quality_report.md").write_text(report, encoding="utf-8")
    print(f"raw {n_raw:,} -> clean {clean.height:,} rows; laundering {laundering(clean):,}")
    print(f"wrote {CLEAN_PARQUET} and reports/data_quality_report.md")


if __name__ == "__main__":
    main()
