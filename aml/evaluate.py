"""Metrics for both models, the alert threshold, and recall per laundering pattern type.

Run: python -m aml.evaluate
Reads data/processed/scores.parquet. Writes reports/model_report.md, reports/metrics.json
and reports/figures/pr_curves_test.png.

The alert threshold is chosen on the validation split only and applied unchanged to test.
"""
import json

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, precision_recall_curve

from aml.config import CLEAN_PARQUET, FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, SCORES_PARQUET
from aml.patterns import MATCH_KEYS, link_patterns, read_patterns
from aml.plots import pr_curves
from aml.report import markdown_table, pct

MODELS = {"score_lgbm": "LightGBM", "score_lr": "Logistic regression"}
PRECISION_TARGETS = (0.1, 0.2, 0.5)
# Operating point, fixed before looking at test: the threshold with the highest validation
# recall among those with validation precision >= 20% (at least 1 in 5 alerts is laundering).
OPERATING_PRECISION = 0.2
NO_PATTERN = "Not in Patterns.txt"


def recall_at_precision(y: np.ndarray, s: np.ndarray, target: float) -> float:
    precision, recall, _ = precision_recall_curve(y, s)
    return float(recall[precision >= target].max())


def threshold_for_precision(y: np.ndarray, s: np.ndarray, target: float) -> float | None:
    """Highest-recall threshold with precision >= target; among equal recall, the highest threshold."""
    precision, recall, thresholds = precision_recall_curve(y, s)
    precision, recall = precision[:-1], recall[:-1]  # the last point has no threshold
    ok = np.flatnonzero(precision >= target)
    if ok.size == 0:
        return None
    best = ok[recall[ok] == recall[ok].max()].max()
    return float(thresholds[best])


def at_threshold(y: np.ndarray, s: np.ndarray, threshold: float) -> dict:
    alert = s >= threshold
    tp = int((alert & (y == 1)).sum())
    fp = int((alert & (y == 0)).sum())
    fn = int((~alert & (y == 1)).sum())
    tn = int((~alert & (y == 0)).sum())
    return {
        "alerts": tp + fp,
        "alerts_per_1000": 1000 * (tp + fp) / len(y),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def pattern_recall(test: pl.DataFrame, thresholds: dict) -> tuple[pl.DataFrame, dict]:
    """Recall per pattern type for test laundering transactions, plus attempt-level detection."""
    clean = pl.read_parquet(CLEAN_PARQUET, columns=MATCH_KEYS + ["tx_id"])
    linked = link_patterns(clean, read_patterns())
    link_stats = {"pattern_rows": linked.height, "matched": int(linked["tx_id"].is_not_null().sum())}
    linked = linked.drop_nulls("tx_id").select("tx_id", "attempt", "pattern")

    positives = (
        test.filter(pl.col("is_laundering") == 1)
        .join(linked, on="tx_id", how="left")
        .with_columns(
            pl.col("pattern").fill_null(NO_PATTERN),
            *((pl.col(col) >= thresholds[col]).alias(f"alert_{col}") for col in MODELS),
        )
    )
    per_tx = positives.group_by("pattern").agg(
        pl.len().alias("Test laundering txns"),
        *(pl.col(f"alert_{col}").sum().alias(f"{name} detected") for col, name in MODELS.items()),
    )
    per_attempt = (
        positives.drop_nulls("attempt")
        .group_by("pattern", "attempt")
        .agg(pl.col("alert_score_lgbm").any())
        .group_by("pattern")
        .agg(pl.len().alias("Attempts in test"), pl.col("alert_score_lgbm").sum().alias("Attempts with >=1 LightGBM alert"))
    )
    table = per_tx.join(per_attempt, on="pattern", how="left").sort(
        pl.col("pattern") == NO_PATTERN, "Test laundering txns", descending=[False, True]
    )
    total = {c: table[c].sum() for c in table.columns if c != "pattern"}
    table = pl.concat([table, pl.DataFrame({"pattern": ["All laundering"], **{c: [v] for c, v in total.items()}},
                                           schema=table.schema)])
    table = table.with_columns(
        *(pl.format("{}%", (pl.col(f"{name} detected") / pl.col("Test laundering txns") * 100).round(1))
          .alias(f"{name} recall") for name in MODELS.values())
    ).rename({"pattern": "Pattern"})
    columns = ["Pattern", "Test laundering txns"]
    for name in MODELS.values():
        columns += [f"{name} detected", f"{name} recall"]
    return table.select(columns + ["Attempts in test", "Attempts with >=1 LightGBM alert"]), link_stats


def by_payment_format(test_scores: pl.DataFrame, threshold: float) -> pl.DataFrame:
    """Laundering rate per payment format in train, and LightGBM alert coverage per format in test."""
    train = pl.read_parquet(PROCESSED_DIR / "train.parquet", columns=["payment_format", "is_laundering"])
    train = train.group_by("payment_format").agg(pl.len().alias("Train rows"), pl.col("is_laundering").sum().alias("_pos"))
    test = (
        pl.read_parquet(PROCESSED_DIR / "test.parquet", columns=["tx_id", "payment_format"])
        .join(test_scores.select("tx_id", "is_laundering", "score_lgbm"), on="tx_id")
        .with_columns((pl.col("score_lgbm") >= threshold).alias("alert"))
        .group_by("payment_format")
        .agg(
            pl.col("is_laundering").sum().alias("Test laundering"),
            (pl.col("alert") & (pl.col("is_laundering") == 1)).sum().alias("LightGBM detected"),
            pl.col("alert").sum().alias("LightGBM alerts"),
        )
    )
    return (
        train.join(test, on="payment_format", how="full", coalesce=True)
        .sort("_pos", descending=True)
        .with_columns(
            pl.format("{}%", (pl.col("_pos") / pl.col("Train rows") * 100).round(3)).alias("Train laundering rate"),
            pl.format("{}%", (pl.col("_pos") / pl.col("_pos").sum() * 100).round(1)).alias("Share of train laundering"),
        )
        .select(pl.col("payment_format").alias("Payment format"), "Train rows", "Train laundering rate",
                "Share of train laundering", "Test laundering", "LightGBM detected", "LightGBM alerts")
    )


def main() -> None:
    scores = pl.read_parquet(SCORES_PARQUET)
    splits = {name: scores.filter(pl.col("split") == name) for name in ("valid", "test")}
    y = {name: df["is_laundering"].to_numpy() for name, df in splits.items()}

    metrics: dict = {"operating_precision_target": OPERATING_PRECISION, "models": {}}
    thresholds = {}
    for col, name in MODELS.items():
        thresholds[col] = threshold_for_precision(y["valid"], splits["valid"][col].to_numpy(), OPERATING_PRECISION)
        assert thresholds[col] is not None, f"{name} never reaches {OPERATING_PRECISION:.0%} precision on validation"
        metrics["models"][name] = {"threshold": thresholds[col]}
        for split, df in splits.items():
            s = df[col].to_numpy()
            metrics["models"][name][split] = {
                "pr_auc": float(average_precision_score(y[split], s)),
                **{f"recall_at_precision_{t:.0%}": recall_at_precision(y[split], s, t) for t in PRECISION_TARGETS},
                **at_threshold(y[split], s, thresholds[col]),
            }
    for split, df in splits.items():
        metrics[split] = {"rows": df.height, "laundering": int(y[split].sum()), "prevalence": float(y[split].mean())}
    metrics["lgbm_trees"] = lgb.Booster(model_file=str(MODELS_DIR / "lgbm.txt")).num_trees()

    patterns, link_stats = pattern_recall(splits["test"], thresholds)
    metrics["pattern_link"] = link_stats
    metrics["pattern_recall_test"] = patterns.to_dicts()
    formats = by_payment_format(splits["test"], thresholds["score_lgbm"])
    metrics["payment_format"] = formats.to_dicts()
    ach = formats.filter(pl.col("Payment format") == "ACH").row(0, named=True)
    ach_row_share = pct(ach["Train rows"], formats["Train rows"].sum(), 1)
    other_detected = formats.filter(pl.col("Payment format") != "ACH")["LightGBM detected"].sum()
    other_laundering = formats.filter(pl.col("Payment format") != "ACH")["Test laundering"].sum()
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    # Figure: test PR curves with the validation-chosen operating point
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    curves = []
    for col, name in MODELS.items():
        precision, recall, _ = precision_recall_curve(y["test"], splits["test"][col].to_numpy())
        m = metrics["models"][name]["test"]
        curves.append({"label": f"{name} (PR-AUC {m['pr_auc']:.3f})", "recall": recall, "precision": precision,
                       "point": (m["recall"], m["precision"]), "point_label": "alert threshold"})
    pr_curves(curves, FIGURES_DIR / "pr_curves_test.png", "Precision-recall on the test split (Sep 9-10)")

    # Report
    ranking_rows, operating_rows = [], []
    for name, m in metrics["models"].items():
        for split in ("valid", "test"):
            r = m[split]
            ranking_rows.append({
                "Model": name, "Split": split, "PR-AUC": f"{r['pr_auc']:.3f}",
                **{f"Recall @ precision >= {t:.0%}": f"{r[f'recall_at_precision_{t:.0%}']:.1%}" for t in PRECISION_TARGETS},
            })
            operating_rows.append({
                "Model": name, "Split": split, "Threshold": f"{m['threshold']:.4f}", "Alerts": r["alerts"],
                "Alerts per 1,000 txns": f"{r['alerts_per_1000']:.2f}", "Precision": f"{r['precision']:.1%}",
                "Recall": f"{r['recall']:.1%}",
            })
    confusion_blocks = []
    for name, m in metrics["models"].items():
        t = m["test"]
        confusion_blocks.append(f"**{name}** (threshold {m['threshold']:.4f})\n\n" + markdown_table([
            {"": "Actual laundering", "Alerted": t["tp"], "Not alerted": t["fn"]},
            {"": "Actual normal", "Alerted": t["fp"], "Not alerted": t["tn"]},
        ]))
    confusion_text = "\n\n".join(confusion_blocks)

    text = f"""# Model report

Generated by `python -m aml.train` and `python -m aml.evaluate`. Data: IBM HI-Small (synthetic).

| Split | Rows | Laundering | Prevalence |
|---|---|---|---|
| valid | {metrics['valid']['rows']:,} | {metrics['valid']['laundering']:,} | {pct(metrics['valid']['laundering'], metrics['valid']['rows'])} |
| test | {metrics['test']['rows']:,} | {metrics['test']['laundering']:,} | {pct(metrics['test']['laundering'], metrics['test']['rows'])} |

Models, both trained on the train split (Sep 2-6) with balanced class weights:
- Logistic regression: standardised features, log1p on counts/sums/ratios, missing flags, one-hot categoricals.
- LightGBM: the same 27 features, native categoricals, early stopping on validation PR-AUC ({metrics['lgbm_trees']} trees kept).

Accuracy is not reported: with ~0.1% positives, flagging nothing is 99.9% accurate.

## Ranking quality

PR-AUC of a random score equals the prevalence (~0.001). "Recall @ precision >= X" is the highest recall
at which precision is still at least X on that split's own precision-recall curve.

{markdown_table(ranking_rows)}

## Operating point (threshold chosen on validation)

The threshold is the one with the highest validation recall among those with validation precision >= {OPERATING_PRECISION:.0%}.
It is then applied unchanged to test, so the test row is what a deployed model would have produced.

{markdown_table(operating_rows)}

![Precision-recall curves on test](figures/pr_curves_test.png)

## Confusion matrices on test

{confusion_text}

## Recall per laundering pattern type (test, at the operating threshold)

Patterns.txt lists {link_stats['pattern_rows']:,} laundering transactions in 370 attempts; {link_stats['matched']:,} match a clean
transaction exactly (the other {link_stats['pattern_rows'] - link_stats['matched']:,} are in the dropped Sep 11-18 tail). Laundering transactions that are not
in Patterns.txt are shown as "{NO_PATTERN}". An attempt counts as detected if at least one of its test
transactions is alerted.

{markdown_table(patterns)}

## Payment format: the strongest signal, and a simulator artefact

ACH is {ach_row_share} of training rows but {ach['Share of train laundering']} of training laundering.
LightGBM learns this (payment_format is its top SHAP feature, see `shap_report.md`). On test it detects
{ach['LightGBM detected']} of {ach['Test laundering']} ACH laundering transactions and {other_detected} of {other_laundering} non-ACH ones.
In real data, a payment rail alone would not separate laundering this cleanly.

{markdown_table(formats)}

## Caveats

- Scores are not calibrated probabilities: class weighting inflates them. Only the ranking and the threshold matter.
- The validation split is used twice (early stopping and threshold choice); test is used once, for this report.
- The operating precision target of {OPERATING_PRECISION:.0%} is a choice, not an industry standard. Real AML alert precision is usually far lower,
  and this synthetic data is easier than real data.
"""
    (REPORTS_DIR / "model_report.md").write_text(text, encoding="utf-8")
    print(markdown_table(ranking_rows))
    print()
    print(markdown_table(operating_rows))
    print()
    print(confusion_text)
    print()
    print(markdown_table(patterns))


if __name__ == "__main__":
    main()
