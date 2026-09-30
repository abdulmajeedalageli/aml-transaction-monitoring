"""Train a logistic regression baseline and a class-weighted LightGBM model.

Run: python -m aml.train
Reads data/processed/{train,valid}.parquet (plus test, for scoring only).
Writes models/ and data/processed/scores.parquet (validation and test scores for both models).
Test labels are not used here.
"""
import json
import pickle
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aml.config import MODELS_DIR, PROCESSED_DIR, SCORES_PARQUET
from aml.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS

NUMERIC_FEATURES = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]
# Counts, sums and ratios are heavily right-skewed; the linear model sees log1p of them.
LOG_FEATURES = [
    c for c in NUMERIC_FEATURES
    if c.startswith(("sender_out_", "receiver_in_", "sender_distinct", "receiver_distinct")) or c == "sender_amount_to_mean_7d"
]
NULLABLE_FEATURES = ["sender_amount_to_mean_7d", "sender_log_amount_zscore_7d"]

LGBM_PARAMS = dict(
    objective="binary",
    class_weight="balanced",
    metric="average_precision",
    n_estimators=2000,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1,
)


def load_split(name: str) -> pl.DataFrame:
    return pl.read_parquet(PROCESSED_DIR / f"{name}.parquet")


def category_maps(train: pl.DataFrame) -> dict[str, dict[str, int]]:
    """Integer code per category, learned from the training split only."""
    return {c: {v: i for i, v in enumerate(sorted(train[c].drop_nulls().unique()))} for c in CATEGORICAL_FEATURES}


def lgbm_matrix(df: pl.DataFrame, cats: dict, columns: list[str] = FEATURE_COLUMNS) -> np.ndarray:
    """`columns` in order; categoricals as integer codes; nulls and unseen categories as NaN."""
    return df.select(
        pl.col(c).replace_strict(cats[c], default=None, return_dtype=pl.Float64) if c in cats
        else pl.col(c).cast(pl.Float64)
        for c in columns
    ).to_numpy()


def fit_lgbm(train: pl.DataFrame, valid: pl.DataFrame, cats: dict, columns: list[str] = FEATURE_COLUMNS) -> lgb.LGBMClassifier:
    """Class-weighted LightGBM with early stopping on validation PR-AUC."""
    model = lgb.LGBMClassifier(**LGBM_PARAMS)
    model.fit(
        lgbm_matrix(train, cats, columns), train["is_laundering"].to_numpy(),
        eval_X=lgbm_matrix(valid, cats, columns),
        eval_y=valid["is_laundering"].to_numpy(),
        feature_name=columns,
        categorical_feature=[columns.index(c) for c in CATEGORICAL_FEATURES if c in columns],
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)],
    )
    return model


def lr_matrix(df: pl.DataFrame, cats: dict) -> np.ndarray:
    """log1p on skewed features, nulls -> 0 plus a missing flag, one-hot categoricals."""
    numeric = [
        (pl.col(c).cast(pl.Float64).log1p() if c in LOG_FEATURES else pl.col(c).cast(pl.Float64)).fill_null(0).alias(c)
        for c in NUMERIC_FEATURES
    ]
    missing = [pl.col(c).is_null().cast(pl.Float64).alias(f"{c}_missing") for c in NULLABLE_FEATURES]
    one_hot = [
        (pl.col(c) == v).fill_null(False).cast(pl.Float64).alias(f"{c}={v}") for c, values in cats.items() for v in values
    ]
    return df.select(numeric + missing + one_hot).to_numpy()


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    train, valid, test = (load_split(n) for n in ("train", "valid", "test"))
    cats = category_maps(train)
    (MODELS_DIR / "category_maps.json").write_text(json.dumps(cats, indent=2))
    y_train, y_valid = train["is_laundering"].to_numpy(), valid["is_laundering"].to_numpy()

    start = time.time()
    lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    lr.fit(lr_matrix(train, cats), y_train)
    lr_scores = {name: lr.predict_proba(lr_matrix(df, cats))[:, 1] for name, df in [("valid", valid), ("test", test)]}
    with open(MODELS_DIR / "logreg.pkl", "wb") as f:
        pickle.dump(lr, f)
    print(f"logistic regression: {time.time() - start:.0f}s, "
          f"valid PR-AUC {average_precision_score(y_valid, lr_scores['valid']):.4f}")

    start = time.time()
    model = fit_lgbm(train, valid, cats)
    model.booster_.save_model(MODELS_DIR / "lgbm.txt")
    lgbm_scores = {name: model.booster_.predict(lgbm_matrix(df, cats)) for name, df in [("valid", valid), ("test", test)]}
    print(f"LightGBM: {time.time() - start:.0f}s, best iteration {model.best_iteration_}, "
          f"valid PR-AUC {average_precision_score(y_valid, lgbm_scores['valid']):.4f}")

    scores = pl.concat([
        df.select("tx_id", "timestamp", "is_laundering").with_columns(
            pl.lit(name).alias("split"),
            pl.Series("score_lr", lr_scores[name]),
            pl.Series("score_lgbm", lgbm_scores[name]),
        )
        for name, df in [("valid", valid), ("test", test)]
    ])
    scores.write_parquet(SCORES_PARQUET)
    print(f"wrote {SCORES_PARQUET}")


if __name__ == "__main__":
    main()
