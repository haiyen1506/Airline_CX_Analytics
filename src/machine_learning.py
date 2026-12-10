from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import ID_COLUMNS, RANDOM_STATE, TARGET, TARGET_BINARY
from data_processing import feature_columns


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    columns = feature_columns(df)
    return df[columns].copy(), df[TARGET_BINARY].astype(int).copy()


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipe, numeric),
            ("categorical", categorical_pipe, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def model_candidates() -> dict[str, object]:
    return {
        "Dummy": DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE),
        "Logistic Regression": LogisticRegression(
            max_iter=1200, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=140,
            max_depth=18,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=260,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            subsample=0.9,
            colsample_bytree=0.85,
            class_weight="balanced",
            n_jobs=-1,
            verbosity=-1,
            random_state=RANDOM_STATE,
        ),
    }


def _scores(estimator, X, y) -> dict[str, float]:
    prediction = estimator.predict(X)
    probability = estimator.predict_proba(X)[:, 1] if hasattr(estimator, "predict_proba") else None
    return {
        "accuracy": accuracy_score(y, prediction),
        "precision_macro": precision_score(y, prediction, average="macro", zero_division=0),
        "recall_macro": recall_score(y, prediction, average="macro", zero_division=0),
        "f1_macro": f1_score(y, prediction, average="macro", zero_division=0),
        "precision_class_0": precision_score(y, prediction, pos_label=0, zero_division=0),
        "recall_class_0": recall_score(y, prediction, pos_label=0, zero_division=0),
        "f1_class_0": f1_score(y, prediction, pos_label=0, zero_division=0),
        "roc_auc": roc_auc_score(y, probability) if probability is not None else np.nan,
    }


def run_experiment(
    development_df: pd.DataFrame,
    holdout_df: pd.DataFrame | None,
    output_dir: str | Path,
    model_dir: str | Path,
    mode_name: str,
) -> dict:
    output_dir = Path(output_dir)
    model_dir = Path(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    X, y = split_features_target(development_df)
    if holdout_df is None:
        X_dev, X_holdout, y_dev, y_holdout = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
        )
    else:
        X_dev, y_dev = X, y
        X_holdout, y_holdout = split_features_target(holdout_df)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_rows = []
    final_rows = []
    fitted = {}

    for name, estimator in model_candidates().items():
        pipeline = Pipeline([("preprocess", make_preprocessor(X_dev)), ("model", estimator)])
        start = time.perf_counter()
        scores = cross_validate(
            pipeline,
            X_dev,
            y_dev,
            cv=cv,
            scoring={"accuracy": "accuracy", "macro_f1": "f1_macro", "roc_auc": "roc_auc"},
            n_jobs=1,
            return_train_score=False,
        )
        pipeline.fit(X_dev, y_dev)
        elapsed = time.perf_counter() - start
        cv_rows.append(
            {
                "mode": mode_name,
                "model": name,
                "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
                "cv_macro_f1_mean": float(scores["test_macro_f1"].mean()),
                "cv_macro_f1_std": float(scores["test_macro_f1"].std()),
                "cv_roc_auc_mean": float(scores["test_roc_auc"].mean()),
                "training_seconds": elapsed,
            }
        )
        metrics = _scores(pipeline, X_holdout, y_holdout)
        metrics.update({"mode": mode_name, "model": name, "training_seconds": elapsed})
        final_rows.append(metrics)
        fitted[name] = pipeline

    cv_table = pd.DataFrame(cv_rows).sort_values("cv_macro_f1_mean", ascending=False)
    final_table = pd.DataFrame(final_rows).sort_values("f1_macro", ascending=False)
    best_name = str(cv_table.iloc[0]["model"])
    best_pipeline = fitted[best_name]
    joblib.dump(best_pipeline, model_dir / "best_pipeline.joblib")
    joblib.dump(fitted, model_dir / "all_pipelines.joblib")

    best_pred = best_pipeline.predict(X_holdout)
    best_probability = best_pipeline.predict_proba(X_holdout)[:, 1]
    cm = confusion_matrix(y_holdout, best_pred, labels=[0, 1])
    report = classification_report(
        y_holdout,
        best_pred,
        target_names=["neutral_or_dissatisfied", "satisfied"],
        output_dict=True,
        zero_division=0,
    )

    cv_table.to_csv(output_dir / "cross_validation_metrics.csv", index=False)
    final_table.to_csv(output_dir / "holdout_metrics.csv", index=False)
    pd.DataFrame(cm, index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"]).to_csv(
        output_dir / "confusion_matrix.csv"
    )
    with open(output_dir / "classification_report.json", "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    with open(model_dir / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "mode": mode_name,
                "best_model": best_name,
                "feature_columns": list(X.columns),
                "holdout_rows": int(len(X_holdout)),
                "development_rows": int(len(X_dev)),
                "random_state": RANDOM_STATE,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    return {
        "best_name": best_name,
        "best_pipeline": best_pipeline,
        "cv_table": cv_table,
        "final_table": final_table,
        "X_holdout": X_holdout,
        "y_holdout": y_holdout,
        "predictions": best_pred,
        "probabilities": best_probability,
        "confusion_matrix": cm,
    }


def transformed_features(pipeline, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    preprocessor = pipeline.named_steps["preprocess"]
    transformed = preprocessor.transform(X)
    names = list(preprocessor.get_feature_names_out())
    return transformed, names

