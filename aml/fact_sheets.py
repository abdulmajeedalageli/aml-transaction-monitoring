"""Fact sheets for the 20 highest-scoring test alerts.

Run: python -m aml.fact_sheets   (after aml.explain)
Each sheet holds only facts known when the alert fires: the transaction, both accounts,
their earlier activity, and the model's largest SHAP contributions. The label and
pattern type are shown in a separate "evaluation only" line.
Writes reports/alert_fact_sheets.md and reports/alert_fact_sheets.json.
"""
import json
from collections import Counter

import polars as pl

from aml.config import CLEAN_PARQUET, FEATURES_PARQUET, REPORTS_DIR
from aml.explain import TOP_ALERTS_SHAP
from aml.features import FEATURES
from aml.patterns import MATCH_KEYS, link_patterns, read_patterns
from aml.report import fmt, markdown_table

RECENT = 5  # earlier transactions shown per account
TX_COLUMNS = ["timestamp", "sender", "receiver", "amount_paid", "payment_currency", "amount_usd", "payment_format"]


def with_account_keys(df: pl.DataFrame) -> pl.DataFrame:
    """Same account keys as the feature table: bank ID + account number."""
    return df.with_columns(
        (pl.col("from_bank") + ":" + pl.col("from_account")).alias("sender"),
        (pl.col("to_bank") + ":" + pl.col("to_account")).alias("receiver"),
    )


def recent(transactions: pl.DataFrame, side: str, account: str, before) -> list[dict]:
    """The account's last RECENT transactions on one side (sender/receiver) strictly before `before`."""
    rows = (
        transactions.filter((pl.col(side) == account) & (pl.col("timestamp") < before))
        .sort("timestamp", "tx_id")
        .tail(RECENT)
    )
    return [
        {"time": fmt(r["timestamp"]), "from": r["sender"], "to": r["receiver"],
         "amount": f"{r['amount_paid']:,.2f} {r['payment_currency']}", "usd": f"{r['amount_usd']:,.2f}",
         "format": r["payment_format"]}
        for r in rows.iter_rows(named=True)
    ]


def build_sheets() -> list[dict]:
    shap_rows = pl.read_parquet(TOP_ALERTS_SHAP)
    alerts = shap_rows.select("rank", "tx_id", "score", "is_laundering").unique().sort("rank")
    ids = alerts["tx_id"].implode()

    clean = with_account_keys(pl.read_parquet(CLEAN_PARQUET))
    features = pl.read_parquet(FEATURES_PARQUET).filter(pl.col("tx_id").is_in(ids))
    alert_tx = clean.filter(pl.col("tx_id").is_in(ids)).join(features.drop("timestamp", "sender", "receiver", "amount_usd", "is_laundering"), on="tx_id")
    accounts = pl.concat([alert_tx["sender"], alert_tx["receiver"]]).unique().implode()
    related = clean.filter(pl.col("sender").is_in(accounts) | pl.col("receiver").is_in(accounts)).select(["tx_id"] + TX_COLUMNS)
    truth = link_patterns(clean.select(MATCH_KEYS + ["tx_id"]), read_patterns()).drop_nulls("tx_id").select("tx_id", "pattern", "attempt")

    sheets = []
    for alert in alerts.join(alert_tx, on="tx_id").join(truth, on="tx_id", how="left").sort("rank").iter_rows(named=True):
        t, sender, receiver = alert["timestamp"], alert["sender"], alert["receiver"]
        reasons = shap_rows.filter(pl.col("tx_id") == alert["tx_id"]).sort("shap", descending=True, nulls_last=True)
        sheets.append({
            "rank": alert["rank"],
            "tx_id": alert["tx_id"],
            "score": round(alert["score"], 4),
            "transaction": {
                "time": fmt(t), "format": alert["payment_format"],
                "amount_paid": f"{alert['amount_paid']:,.2f} {alert['payment_currency']}",
                "amount_received": f"{alert['amount_received']:,.2f} {alert['receiving_currency']}",
                "usd": round(alert["amount_usd"], 2),
            },
            "sender": {
                "account": sender, "bank": alert["from_bank_name"],
                "entity": f"{alert['from_entity_type']} ({alert['from_entity_id']})",
                "out_24h": f"{alert['sender_out_count_24h']} txns, USD {alert['sender_out_sum_usd_24h']:,.2f}",
                "out_7d": f"{alert['sender_out_count_7d']} txns, USD {alert['sender_out_sum_usd_7d']:,.2f}",
                "distinct_receivers_before": alert["sender_distinct_receivers"],
                "recent_outgoing": recent(related, "sender", sender, t),
            },
            "receiver": {
                "account": receiver, "bank": alert["to_bank_name"],
                "entity": f"{alert['to_entity_type']} ({alert['to_entity_id']})",
                "in_24h": f"{alert['receiver_in_count_24h']} txns, USD {alert['receiver_in_sum_usd_24h']:,.2f}",
                "in_7d": f"{alert['receiver_in_count_7d']} txns, USD {alert['receiver_in_sum_usd_7d']:,.2f}",
                "distinct_senders_before": alert["receiver_distinct_senders"],
                "recent_incoming": recent(related, "receiver", receiver, t),
            },
            "first_payment_between_accounts": bool(alert["is_new_counterparty"]),
            "top_shap": [
                {"feature": r["feature"], "value": r["value"], "shap": round(r["shap"], 2), "meaning": FEATURES[r["feature"]][1]}
                for r in reasons.iter_rows(named=True)
            ],
            "evaluation_only": {
                "is_laundering": alert["is_laundering"],
                "pattern": alert["pattern"] or "not in Patterns.txt",
                "attempt": alert["attempt"],
            },
        })

    # Cross-reference alerts in this list that share an account
    for sheet in sheets:
        sheet["linked_alerts"] = [
            other["rank"] for other in sheets
            if other is not sheet and {other["sender"]["account"], other["receiver"]["account"]}
            & {sheet["sender"]["account"], sheet["receiver"]["account"]}
        ]
    return sheets


def to_markdown(sheet: dict) -> str:
    tx, s, r = sheet["transaction"], sheet["sender"], sheet["receiver"]
    accounts = markdown_table([
        {"": "Account", "Sender": s["account"], "Receiver": r["account"]},
        {"": "Bank", "Sender": s["bank"], "Receiver": r["bank"]},
        {"": "Entity", "Sender": s["entity"], "Receiver": r["entity"]},
        {"": "Previous 24h", "Sender": f"out: {s['out_24h']}", "Receiver": f"in: {r['in_24h']}"},
        {"": "Previous 7d", "Sender": f"out: {s['out_7d']}", "Receiver": f"in: {r['in_7d']}"},
        {"": "Distinct counterparties before", "Sender": f"{s['distinct_receivers_before']} receivers",
         "Receiver": f"{r['distinct_senders_before']} senders"},
    ])
    reasons = markdown_table([
        {"Feature": f"`{x['feature']}`", "Value": x["value"], "SHAP": f"{x['shap']:+.2f}", "Meaning": x["meaning"]}
        for x in sheet["top_shap"]
    ])

    def history(rows: list[dict], title: str) -> str:
        if not rows:
            return f"{title}: none in the data before this alert."
        return f"{title}:\n\n" + markdown_table([
            {"Time": x["time"], "From": x["from"], "To": x["to"], "Amount": x["amount"], "USD": x["usd"], "Format": x["format"]}
            for x in rows
        ])

    truth = sheet["evaluation_only"]
    linked = ", ".join(f"#{n}" for n in sheet["linked_alerts"]) or "none"
    return f"""## Alert #{sheet['rank']}: tx {sheet['tx_id']} (score {sheet['score']})

**Transaction:** {tx['time']}, {tx['format']}, paid {tx['amount_paid']}, received {tx['amount_received']} (USD {tx['usd']:,.2f}).
First payment from this sender to this receiver: {"yes" if sheet['first_payment_between_accounts'] else "no"}.
Other alerts in this list sharing an account: {linked}.

{accounts}

Largest SHAP contributions (log-odds; positive = towards laundering):

{reasons}

{history(s['recent_outgoing'], f"Sender's last {RECENT} outgoing transactions before the alert")}

{history(r['recent_incoming'], f"Receiver's last {RECENT} incoming transactions before the alert")}

*Evaluation only (not known to an investigator):* labelled {"laundering" if truth['is_laundering'] else "normal"}; pattern {truth['pattern']}{f" (attempt {truth['attempt']})" if truth['attempt'] is not None else ""}.
"""


def main() -> None:
    sheets = build_sheets()
    (REPORTS_DIR / "alert_fact_sheets.json").write_text(json.dumps(sheets, indent=2, default=str), encoding="utf-8")

    senders = {x["sender"]["account"] for x in sheets}
    receivers = {x["receiver"]["account"] for x in sheets}
    attempts = {x["evaluation_only"]["attempt"] for x in sheets if x["evaluation_only"]["attempt"] is not None}
    formats = sorted({x["transaction"]["format"] for x in sheets})
    n_true = sum(x["evaluation_only"]["is_laundering"] for x in sheets)
    by_receiver = Counter(x["receiver"]["account"] for x in sheets).most_common(1)[0]
    header = f"""# Alert fact sheets: top {len(sheets)} test alerts

Generated by `python -m aml.fact_sheets`. The {len(sheets)} highest-scoring LightGBM transactions in the test split
(Sep 9-10). Account activity is as of the alert time: only earlier transactions are shown, as for the model.

- {len(senders)} distinct senders, {len(receivers)} distinct receivers; payment formats: {", ".join(formats)}.
- Most common receiver: {by_receiver[0]}, in {by_receiver[1]} of the {len(sheets)} alerts.
- Evaluation only: {n_true} of {len(sheets)} are labelled laundering, from {len(attempts)} laundering attempts in Patterns.txt.

"""
    text = header + "\n---\n\n".join(to_markdown(x) for x in sheets)
    (REPORTS_DIR / "alert_fact_sheets.md").write_text(text, encoding="utf-8")
    print(header)
    print("wrote reports/alert_fact_sheets.md and reports/alert_fact_sheets.json")


if __name__ == "__main__":
    main()
