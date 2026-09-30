# AML transaction monitoring on synthetic data

A transaction-monitoring pipeline on IBM's synthetic anti-money-laundering dataset: data-quality checks,
leakage-safe behavioural features, a time-based split, a logistic regression baseline and a LightGBM model,
SHAP explanations, recall per laundering typology, and fact sheets for the top alerts.

Every number in this README is produced by the scripts in `aml/` and written to `reports/`.

## Problem

Banks score payments and send the suspicious ones to investigators as alerts. Two things matter:

- **Missed laundering** (recall), and
- **Investigator workload**: every alert costs review time, so alert volume and alert precision matter as much
  as ranking quality.

Laundering is rare (about 0.1% of transactions here), so accuracy is meaningless: flagging nothing would be
99.9% accurate. This project reports PR-AUC, recall at fixed precision, alerts per 1,000 transactions, and a
confusion matrix at a threshold chosen on the validation set.

## Dataset

IBM **HI-Small** from AMLworld ([Altman et al., NeurIPS 2023 Datasets and Benchmarks](https://arxiv.org/abs/2306.16424)),
downloaded from [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml).

> **The data is synthetic.** It comes from a multi-agent simulation of banks, companies and individuals, some of
> whom launder money. There are no real customers or banks. Anything this project learns about which signals
> matter describes the simulator, not real-world laundering.

| File | Content |
|---|---|
| `HI-Small_Trans.csv` | 5,078,345 transactions (5,177 labelled laundering) |
| `HI-Small_accounts.csv` | 518,581 accounts: bank, entity, entity type |
| `HI-Small_Patterns.txt` | 3,209 laundering transactions grouped into 370 attempts of 8 pattern types |

After cleaning: **5,077,228 transactions, 4,522 laundering (0.089%), 2022-09-01 to 2022-09-10.**
Main data-quality findings ([full report](reports/data_quality_report.md)):

- From 2022-09-11 the simulator stops generating normal activity: the last 1,108 rows are 59.1% laundering.
  They were dropped, because a time-based test set containing them would inflate every metric.
- Bank codes are zero-padded in the transactions file but not in the accounts file, and 116 raw codes are 58 banks
  written two ways (e.g. `010` and `0010`). Leading zeros are stripped everywhere.
- 8 account numbers exist at two different banks, so an account is identified by (bank, account number).
- All 481,056 Reinvestment transactions (none laundering) occur on 2022-09-01 only.
- No exchange-rate table ships with the data; USD rates are derived from cross-currency rows.
- 9 exact duplicate rows were dropped; there are no nulls and no zero or negative amounts.

## Approach

1. **Clean and join** (`aml/clean.py`): parse, drop the simulation tail and duplicates, join sender and receiver
   account attributes, convert amounts to USD.
2. **Features** (`aml/features.py`, [dictionary](reports/feature_dictionary.md)): 27 features. 10 describe the
   transaction itself (amount, payment format, cross-bank, cross-currency, entity types, hour). 17 describe
   account history: the sender's outgoing and the receiver's incoming count and USD sum over 1h, 24h and 7d;
   amount versus the sender's 7-day mean and a log-amount z-score; distinct counterparties; first payment
   between the two accounts. History features use **only transactions with a strictly earlier timestamp**.
   Timestamps have minute resolution, so transactions in the same minute never see each other.
   `tests/test_no_future_leakage.py` checks this: deleting every later and same-minute transaction must not change
   any feature of the remaining transaction. As a negative control, the same check is run against three deliberately
   leaky versions of the feature code (current minute included, whole-history aggregates, all-time counterparty
   counts) and must fail for each.
3. **Time-based split** (`aml/split.py`, [report](reports/split_report.md)), never random:

   | Split | Dates | Rows | Laundering | Rate |
   |---|---|---|---|---|
   | burn-in (history only) | Sep 1 | 1,114,919 | 322 | 0.029% |
   | train | Sep 2-6 | 2,134,000 | 2,208 | 0.103% |
   | validation | Sep 7-8 | 965,521 | 1,036 | 0.107% |
   | test | Sep 9-10 | 862,788 | 956 | 0.111% |

4. **Models** (`aml/train.py`): logistic regression (standardised, log-transformed skewed features, one-hot
   categoricals) and LightGBM (native categoricals, early stopping on validation PR-AUC, 168 trees). Both use
   balanced class weights.
5. **Alert threshold** (`aml/evaluate.py`): the threshold with the highest validation recall among those with
   validation precision of at least 20%, then applied unchanged to test.
6. **Explanations** (`aml/explain.py`, `aml/fact_sheets.py`): SHAP global importance, SHAP explanations and fact
   sheets for the 20 highest-scoring test alerts, and recall per laundering pattern type from Patterns.txt.
7. **Ablation** (`aml/ablation.py`): LightGBM retrained without `payment_format`, to measure how much the result
   depends on it.

## Results

Test split: Sep 9-10, 862,788 transactions, 956 laundering. Full details in the
[model report](reports/model_report.md) and [metrics.json](reports/metrics.json).

**Ranking quality** (a random score has PR-AUC equal to the prevalence, about 0.001):

| Model | PR-AUC | Recall @ precision >= 10% | Recall @ precision >= 20% | Recall @ precision >= 50% |
|---|---|---|---|---|
| LightGBM | 0.439 | 67.4% | 57.5% | 42.9% |
| Logistic regression | 0.147 | 55.3% | 25.5% | 2.6% |

**At the threshold chosen on validation:**

| Model | Alerts | Alerts per 1,000 txns | Precision | Recall |
|---|---|---|---|---|
| LightGBM | 2,459 | 2.85 | 22.0% | 56.5% |
| Logistic regression | 2,516 | 2.92 | 14.5% | 38.2% |

LightGBM confusion matrix on test:

| | Alerted | Not alerted |
|---|---|---|
| Actual laundering | 540 | 416 |
| Actual normal | 1,919 | 859,913 |

![Precision-recall curves on test](reports/figures/pr_curves_test.png)

**Recall per laundering pattern type** (test, at the validation threshold). An attempt counts as detected if at
least one of its test transactions is alerted.

| Pattern | Test laundering txns | LightGBM recall | Logistic regression recall | Attempts detected (LightGBM) |
|---|---|---|---|---|
| GATHER-SCATTER | 127 | 86.6% | 59.8% | 33 of 37 |
| SCATTER-GATHER | 110 | 86.4% | 64.5% | 19 of 22 |
| STACK | 84 | 84.5% | 36.9% | 21 of 22 |
| FAN-OUT | 65 | 90.8% | 61.5% | 18 of 20 |
| FAN-IN | 57 | 84.2% | 57.9% | 17 of 18 |
| CYCLE | 55 | 81.8% | 47.3% | 19 of 22 |
| BIPARTITE | 44 | 75.0% | 29.5% | 11 of 16 |
| RANDOM | 43 | 74.4% | 39.5% | 14 of 17 |
| Not in Patterns.txt | 371 | 12.7% | 15.6% | |
| All laundering | 956 | 56.5% | 38.2% | 152 of 174 |

**What the model relies on** ([SHAP report](reports/shap_report.md)): the top features by mean |SHAP| are
payment format, amount, the sender's outgoing count in the last hour, and whether this is the first payment
between the two accounts. The 20 highest-scoring test transactions are all labelled laundering and all are ACH
payments; their [fact sheets](reports/alert_fact_sheets.md) show the accounts, earlier activity and SHAP reasons.

![Global SHAP importance](reports/figures/shap_global.png)

**Ablation: without `payment_format`** ([report](reports/ablation_report.md)). Same parameters, split and threshold
rule; test split.

| Model | PR-AUC | Recall @ precision >= 20% | Alerts per 1,000 txns | Precision | Recall | Non-ACH laundering detected |
|---|---|---|---|---|---|---|
| LightGBM, all 27 features | 0.439 | 57.5% | 2.85 | 22.0% | 56.5% | 0 of 122 |
| LightGBM without payment_format | 0.298 | 45.6% | 1.71 | 24.7% | 38.2% | 1 of 122 |

Dropping payment format costs about a third of the PR-AUC, but the behavioural features alone still score double
the logistic regression baseline (0.147). Neither version detects non-ACH laundering, so that gap comes from the
features, not from the payment-format shortcut.

## Limitations

- **Synthetic data, and the strongest signal is a simulator artefact.** ACH is 13.0% of training transactions but
  85.5% of training laundering. LightGBM detects 540 of 834 ACH laundering transactions in test and 0 of 122
  non-ACH ones (1 of 122 without the payment-format feature). A real payment rail would not separate laundering
  this cleanly.
- **Laundering outside the documented patterns is mostly missed**: 47 of 371 (12.7%) test laundering
  transactions not listed in Patterns.txt are alerted.
- **Short history.** The data covers 10 days: 7-day windows are only complete from Sep 8, and the distinct
  counterparty counts start at the beginning of the data, so they grow over time.
- **Transactions, not accounts.** Real monitoring usually alerts on accounts or customers. Alerts here are
  concentrated: the top 20 come from 11 laundering attempts, and 8 of them pay the same receiver.
- **No graph features** beyond counterparty counts, although the laundering patterns are graph shapes
  (cycles, fan-in/fan-out). Graph-based models are the natural next step.
- **Modelling choices.** The 20% precision target is a choice, not a standard. The validation split is used for
  both early stopping and the threshold. There is no hyperparameter search. Class weighting means the scores
  are not calibrated probabilities. The logistic regression threshold did not transfer well (20.1% validation
  precision, 14.5% on test).
- **Not included:** sanctions screening and LLM-generated alert summaries.

## How to run

Tested with Python 3.10 on Windows (16 GB RAM).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Download `HI-Small_Trans.csv`, `HI-Small_accounts.csv` and `HI-Small_Patterns.txt` from Kaggle into `data/raw/`,
then run the steps in order:

```bash
python -m aml.clean        # data quality report, clean parquet
python -m aml.features     # features + feature dictionary
python -m aml.split        # train / valid / test by timestamp
python -m pytest           # leakage test
python -m aml.train        # logistic regression + LightGBM
python -m aml.evaluate     # metrics, threshold, pattern recall, PR curves
python -m aml.explain      # SHAP
python -m aml.fact_sheets  # top-20 alert fact sheets
python -m aml.ablation     # LightGBM without payment_format
```

On Windows, set `PYTHONUTF8=1` if the console cannot print table characters.

## Repository layout

| Path | Purpose |
|---|---|
| `aml/config.py` | Paths and split dates |
| `aml/load.py`, `aml/clean.py` | Raw file readers; quality checks, join, cleaning |
| `aml/features.py` | Feature engineering |
| `aml/split.py` | Time-based split |
| `aml/train.py`, `aml/evaluate.py` | Models; metrics and threshold |
| `aml/patterns.py` | Parse Patterns.txt and link it to transactions |
| `aml/explain.py`, `aml/fact_sheets.py` | SHAP; alert fact sheets |
| `aml/ablation.py` | LightGBM without payment format |
| `tests/test_no_future_leakage.py` | Proves no feature uses later or same-minute transactions, with a negative control |
| `reports/` | Generated reports, metrics and figures |
