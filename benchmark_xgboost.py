"""Leakage-safe XGBoost benchmark for the loan-approval dataset.

The original notebook explores several models, but it label-encodes and scales
before splitting and applies SMOTE before cross-validation. This module is a
separate, reproducible benchmark: preprocessing lives inside each scikit-learn
Pipeline, the held-out test split is stratified, cross-validation is run only
on the training split, and class imbalance is handled with class weights
instead of synthetic samples.

Two columns are deliberately excluded:

* ``RiskScore`` -- in the Kaggle generator it is calculated after
  ``LoanApproved`` and is multiplied by 0.8 for approved loans, so it leaks
  the target.
* ``ApplicationDate`` -- a sequential synthetic date/identifier spanning
  2018-2072 in the published file, not a realistic application-time feature.

Example:
    python benchmark_xgboost.py --data Loan.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

TARGET = "LoanApproved"
EXCLUDED_COLUMNS = {
    "ApplicationDate": "sequential synthetic date/identifier",
    "RiskScore": "post-outcome score calculated using LoanApproved (target leakage)",
}
DEFAULT_RANDOM_STATE = 42


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load and validate the loan CSV."""
    frame = pd.read_csv(path)
    validate_schema(frame)
    return frame


def validate_schema(frame: pd.DataFrame) -> None:
    """Validate the minimum schema required by the benchmark."""
    if TARGET not in frame.columns:
        raise ValueError(f"Dataset must contain target column {TARGET!r}")
    if frame.empty:
        raise ValueError("Dataset is empty")

    feature_columns = [
        column
        for column in frame.columns
        if column != TARGET and column not in EXCLUDED_COLUMNS
    ]
    if not feature_columns:
        raise ValueError("Dataset contains no usable feature columns")

    target = frame[TARGET]
    if target.isna().any():
        raise ValueError(f"Target column {TARGET!r} contains missing values")
    values = set(pd.unique(target.dropna()))
    if not values.issubset({0, 1, 0.0, 1.0, True, False}):
        raise ValueError(
            f"Target column {TARGET!r} must be binary 0/1; found {sorted(map(str, values))}"
        )
    if len(values) != 2:
        raise ValueError(f"Target column {TARGET!r} must contain both classes")


def split_features_target(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Return model features, target, and excluded columns present in the data."""
    validate_schema(frame)
    excluded_present = [c for c in EXCLUDED_COLUMNS if c in frame.columns]
    features = frame.drop(columns=[TARGET, *excluded_present]).copy()
    target = frame[TARGET].astype(int)
    return features, target, excluded_present


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Build preprocessing that is fitted only on training data in a Pipeline."""
    numeric_features = features.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [
        column for column in features.columns if column not in numeric_features
    ]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_features:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_features,
            )
        )
    if not transformers:
        raise ValueError("No numeric or categorical features found")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_models(
    features: pd.DataFrame,
    *,
    scale_pos_weight: float,
    random_state: int = DEFAULT_RANDOM_STATE,
    random_forest_estimators: int = 300,
    xgboost_estimators: int = 400,
) -> dict[str, Pipeline]:
    """Create comparable pipelines sharing the same preprocessing design."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(features)),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(features)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=random_forest_estimators,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(features)),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=xgboost_estimators,
                        learning_rate=0.05,
                        max_depth=4,
                        min_child_weight=1,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        reg_lambda=1.0,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        tree_method="hist",
                        scale_pos_weight=scale_pos_weight,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def calibration_summary(
    y_true: np.ndarray, y_probability: np.ndarray, *, bins: int = 10
) -> dict[str, Any]:
    """Return expected calibration error and a compact reliability table."""
    y_true = np.asarray(y_true, dtype=float)
    y_probability = np.asarray(y_probability, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    # Put probability == 1.0 in the final bin.
    bin_index = np.minimum(np.digitize(y_probability, edges[1:-1], right=False), bins - 1)

    rows: list[dict[str, float | int]] = []
    ece = 0.0
    for index in range(bins):
        mask = bin_index == index
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "bin_lower": float(edges[index]),
                    "bin_upper": float(edges[index + 1]),
                    "count": 0,
                    "mean_predicted": None,
                    "observed_rate": None,
                }
            )
            continue
        mean_predicted = float(y_probability[mask].mean())
        observed_rate = float(y_true[mask].mean())
        ece += (count / len(y_true)) * abs(mean_predicted - observed_rate)
        rows.append(
            {
                "bin_lower": float(edges[index]),
                "bin_upper": float(edges[index + 1]),
                "count": count,
                "mean_predicted": mean_predicted,
                "observed_rate": observed_rate,
            }
        )
    return {"expected_calibration_error": float(ece), "bins": rows}


def compute_metrics(
    y_true: np.ndarray, y_probability: np.ndarray, *, threshold: float = 0.5
) -> dict[str, Any]:
    """Compute ranking, threshold, confusion-matrix, and calibration metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_probability = np.asarray(y_probability, dtype=float)
    if y_true.shape != y_probability.shape:
        raise ValueError("y_true and y_probability must have the same shape")
    if np.any((y_probability < 0) | (y_probability > 1)):
        raise ValueError("Probabilities must be between 0 and 1")

    y_pred = (y_probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
        "pr_auc": float(average_precision_score(y_true, y_probability)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, y_probability)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "calibration": calibration_summary(y_true, y_probability),
    }


def cross_validate_models(
    models: dict[str, Pipeline],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    cv_folds: int = 5,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Cross-validate on the training split only, preprocessing inside folds."""
    splitter = StratifiedKFold(
        n_splits=cv_folds, shuffle=True, random_state=random_state
    )
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "brier_score": "neg_brier_score",
    }
    results: dict[str, Any] = {}
    for name, model in models.items():
        scores = cross_validate(
            model,
            x_train,
            y_train,
            cv=splitter,
            scoring=scoring,
            n_jobs=1,
        )
        model_results: dict[str, Any] = {}
        for metric in scoring:
            values = scores[f"test_{metric}"].astype(float)
            if metric == "brier_score":
                values = -values
            model_results[metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "folds": [float(value) for value in values],
            }
        results[name] = model_results
    return results


def transformed_feature_names(pipeline: Pipeline) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    return [str(name) for name in preprocessor.get_feature_names_out()]


def xgboost_feature_importance(
    pipeline: Pipeline, *, top_n: int = 15
) -> list[dict[str, float | str]]:
    classifier = pipeline.named_steps["classifier"]
    names = transformed_feature_names(pipeline)
    importances = np.asarray(classifier.feature_importances_, dtype=float)
    order = np.argsort(importances)[::-1][:top_n]
    return [
        {"feature": names[index], "importance": float(importances[index])}
        for index in order
    ]


def xgboost_shap_summary(
    pipeline: Pipeline,
    x_sample: pd.DataFrame,
    *,
    top_n: int = 15,
) -> list[dict[str, float | str]]:
    """Compute mean absolute TreeSHAP values on transformed test features."""
    import shap  # Optional at import time; documented in requirements-benchmark.txt.

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    transformed = preprocessor.transform(x_sample)
    names = transformed_feature_names(pipeline)

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(transformed)
    if isinstance(shap_values, list):
        # Binary classifiers in older SHAP versions return one array per class.
        shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    shap_values = np.asarray(shap_values, dtype=float)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    mean_absolute = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_absolute)[::-1][:top_n]
    return [
        {
            "feature": names[index],
            "mean_absolute_shap": float(mean_absolute[index]),
        }
        for index in order
    ]


def run_benchmark(
    frame: pd.DataFrame,
    *,
    test_size: float = 0.2,
    cv_folds: int = 5,
    random_state: int = DEFAULT_RANDOM_STATE,
    shap_sample_size: int = 1000,
    include_shap: bool = True,
    random_forest_estimators: int = 300,
    xgboost_estimators: int = 400,
) -> dict[str, Any]:
    """Run the full benchmark and return a JSON-serializable result."""
    started = time.perf_counter()
    features, target, excluded_present = split_features_target(frame)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        stratify=target,
        random_state=random_state,
    )
    negative = int((y_train == 0).sum())
    positive = int((y_train == 1).sum())
    scale_pos_weight = negative / positive

    models = build_models(
        features,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        random_forest_estimators=random_forest_estimators,
        xgboost_estimators=xgboost_estimators,
    )
    cv_results = cross_validate_models(
        models,
        x_train,
        y_train,
        cv_folds=cv_folds,
        random_state=random_state,
    )

    test_results: dict[str, Any] = {}
    fitted_models: dict[str, Pipeline] = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        test_results[name] = compute_metrics(y_test.to_numpy(), probabilities)
        fitted_models[name] = model

    shap_rows: list[dict[str, float | str]] = []
    if include_shap:
        sample_size = min(shap_sample_size, len(x_test))
        shap_sample = x_test.sample(n=sample_size, random_state=random_state)
        shap_rows = xgboost_shap_summary(fitted_models["xgboost"], shap_sample)

    return {
        "dataset": {
            "rows": int(len(frame)),
            "columns_in_file": int(len(frame.columns)),
            "features_used": int(features.shape[1]),
            "feature_columns": features.columns.tolist(),
            "excluded_columns": {
                column: EXCLUDED_COLUMNS[column] for column in excluded_present
            },
            "class_counts": {
                "rejected_0": int((target == 0).sum()),
                "approved_1": int((target == 1).sum()),
            },
            "approval_rate": float(target.mean()),
        },
        "protocol": {
            "split": "stratified train/test split",
            "test_size": float(test_size),
            "random_state": int(random_state),
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "train_class_counts": {"rejected_0": negative, "approved_1": positive},
            "test_class_counts": {
                "rejected_0": int((y_test == 0).sum()),
                "approved_1": int((y_test == 1).sum()),
            },
            "cross_validation": f"{cv_folds}-fold StratifiedKFold on training split only",
            "preprocessing": (
                "median/most-frequent imputation, one-hot encoding with "
                "handle_unknown='ignore', and numeric scaling inside each Pipeline"
            ),
            "imbalance_handling": (
                "class_weight='balanced' for logistic regression, "
                "class_weight='balanced_subsample' for random forest, and "
                f"scale_pos_weight={scale_pos_weight:.6f} for XGBoost; no SMOTE"
            ),
            "threshold": 0.5,
            "shap_sample_rows": int(min(shap_sample_size, len(x_test)))
            if include_shap
            else 0,
        },
        "cross_validation": cv_results,
        "test": test_results,
        "xgboost_feature_importance": xgboost_feature_importance(
            fitted_models["xgboost"]
        ),
        "xgboost_shap_summary": shap_rows,
        "versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "runtime_seconds": float(time.perf_counter() - started),
    }


def _format_metric(value: float) -> str:
    return f"{value:.4f}"


def render_markdown(results: dict[str, Any]) -> str:
    """Render the compact generated benchmark report."""
    dataset = results["dataset"]
    protocol = results["protocol"]
    labels = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
    }

    lines = [
        "# XGBoost benchmark results",
        "",
        "Generated by `benchmark_xgboost.py`; do not edit the measured values by hand.",
        "",
        f"- Rows: {dataset['rows']:,}; features used: {dataset['features_used']}",
        f"- Approval rate: {dataset['approval_rate']:.3f}",
        f"- Split: {protocol['train_rows']:,} train / {protocol['test_rows']:,} test "
        f"(stratified, random_state={protocol['random_state']})",
        f"- Cross-validation: {protocol['cross_validation']}",
        f"- Imbalance handling: {protocol['imbalance_handling']}",
        "- Excluded leakage/identifier columns: "
        + ", ".join(
            f"`{column}` ({reason})"
            for column, reason in dataset["excluded_columns"].items()
        ),
        "",
        "## Held-out test results (threshold = 0.50)",
        "",
        "| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier | ECE | Confusion matrix (TN, FP, FN, TP) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key, label in labels.items():
        metrics = results["test"][key]
        cm = metrics["confusion_matrix"]
        lines.append(
            "| {label} | {roc} | {pr} | {precision} | {recall} | {f1} | "
            "{brier} | {ece} | ({tn}, {fp}, {fn}, {tp}) |".format(
                label=label,
                roc=_format_metric(metrics["roc_auc"]),
                pr=_format_metric(metrics["pr_auc"]),
                precision=_format_metric(metrics["precision"]),
                recall=_format_metric(metrics["recall"]),
                f1=_format_metric(metrics["f1"]),
                brier=_format_metric(metrics["brier_score"]),
                ece=_format_metric(
                    metrics["calibration"]["expected_calibration_error"]
                ),
                tn=cm["true_negative"],
                fp=cm["false_positive"],
                fn=cm["false_negative"],
                tp=cm["true_positive"],
            )
        )

    lines.extend(
        [
            "",
            "## Training-split cross-validation (mean ± std)",
            "",
            "| Model | ROC-AUC | PR-AUC | F1 | Brier |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, label in labels.items():
        cv = results["cross_validation"][key]
        lines.append(
            f"| {label} | {_format_metric(cv['roc_auc']['mean'])} ± "
            f"{_format_metric(cv['roc_auc']['std'])} | "
            f"{_format_metric(cv['pr_auc']['mean'])} ± "
            f"{_format_metric(cv['pr_auc']['std'])} | "
            f"{_format_metric(cv['f1']['mean'])} ± "
            f"{_format_metric(cv['f1']['std'])} | "
            f"{_format_metric(cv['brier_score']['mean'])} ± "
            f"{_format_metric(cv['brier_score']['std'])} |"
        )

    lines.extend(
        [
            "",
            "## XGBoost feature importance (gain-based, top 15)",
            "",
            "| Rank | Transformed feature | Importance |",
            "|---:|---|---:|",
        ]
    )
    for rank, row in enumerate(results["xgboost_feature_importance"], start=1):
        lines.append(
            f"| {rank} | `{row['feature']}` | {_format_metric(row['importance'])} |"
        )

    if results["xgboost_shap_summary"]:
        lines.extend(
            [
                "",
                f"## XGBoost SHAP summary (mean |SHAP|, {protocol['shap_sample_rows']:,} test rows)",
                "",
                "| Rank | Transformed feature | Mean absolute SHAP |",
                "|---:|---|---:|",
            ]
        )
        for rank, row in enumerate(results["xgboost_shap_summary"], start=1):
            lines.append(
                f"| {rank} | `{row['feature']}` | "
                f"{_format_metric(row['mean_absolute_shap'])} |"
            )

    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            "- This is a synthetic Kaggle dataset with a rule-generated target; near-perfect ranking does not imply real lending performance.",
            "- `RiskScore` is excluded because the generator calculates it using the approval outcome.",
            "- Class weighting improves minority-class emphasis but can distort probability calibration; compare Brier score and ECE before using probabilities for decisions.",
            "- Feature importance and SHAP describe this fitted model on this dataset, not causal effects or fair-lending compliance.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="Loan.csv", help="Path to Loan.csv")
    parser.add_argument(
        "--output-json",
        default="results/xgboost_benchmark.json",
        help="Where to write generated JSON results",
    )
    parser.add_argument(
        "--output-md",
        default="results/xgboost_benchmark.md",
        help="Where to write generated Markdown results",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--shap-sample-size", type=int, default=1000)
    parser.add_argument("--no-shap", action="store_true", help="Skip SHAP summary")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_dataset(args.data)
    results = run_benchmark(
        frame,
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        random_state=args.random_state,
        shap_sample_size=args.shap_sample_size,
        include_shap=not args.no_shap,
    )

    json_path = Path(args.output_json)
    markdown_path = Path(args.output_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(results), encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")
    for name, metrics in results["test"].items():
        print(
            f"{name}: ROC-AUC={metrics['roc_auc']:.4f}, "
            f"PR-AUC={metrics['pr_auc']:.4f}, F1={metrics['f1']:.4f}, "
            f"Brier={metrics['brier_score']:.4f}"
        )


if __name__ == "__main__":
    main()
