import numpy as np
import pandas as pd
import pytest

from benchmark_xgboost import (
    build_models,
    build_preprocessor,
    compute_metrics,
    load_dataset,
    run_benchmark,
    split_features_target,
    validate_schema,
)


def make_frame(rows: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    credit_score = rng.normal(650, 70, rows)
    income = rng.lognormal(10.8, 0.45, rows)
    debt_ratio = rng.beta(2, 5, rows)
    employment = rng.choice(["Employed", "Self-Employed", "Unemployed"], rows)
    score = (
        (credit_score - 650) / 90
        + (np.log(income) - 10.8)
        - debt_ratio * 2
        + (employment == "Employed") * 0.4
        + rng.normal(0, 0.35, rows)
    )
    approved = (score > np.quantile(score, 0.72)).astype(int)
    return pd.DataFrame(
        {
            "ApplicationDate": pd.date_range("2024-01-01", periods=rows).astype(str),
            "Age": rng.integers(21, 70, rows),
            "AnnualIncome": income,
            "CreditScore": credit_score,
            "DebtToIncomeRatio": debt_ratio,
            "EmploymentStatus": employment,
            "LoanApproved": approved,
            # Deliberately leaky in the real dataset; must never be a feature.
            "RiskScore": np.where(approved == 1, 35, 55),
        }
    )


def test_load_dataset_and_schema_validation(tmp_path):
    path = tmp_path / "Loan.csv"
    make_frame().to_csv(path, index=False)
    loaded = load_dataset(path)
    assert loaded.shape[0] == 160

    with pytest.raises(ValueError, match="target column"):
        validate_schema(pd.DataFrame({"Age": [30, 40]}))
    with pytest.raises(ValueError, match="binary"):
        validate_schema(pd.DataFrame({"Age": [30, 40], "LoanApproved": [0, 2]}))


def test_leakage_columns_are_excluded():
    features, target, excluded = split_features_target(make_frame())
    assert excluded == ["ApplicationDate", "RiskScore"]
    assert "ApplicationDate" not in features
    assert "RiskScore" not in features
    assert set(target.unique()) == {0, 1}


def test_preprocessor_handles_missing_and_unseen_categories():
    frame = make_frame()
    features, _, _ = split_features_target(frame)
    preprocessor = build_preprocessor(features.iloc[:100])
    transformed = preprocessor.fit_transform(features.iloc[:100])
    assert transformed.shape[0] == 100
    assert not np.isnan(transformed).any()

    unseen = features.iloc[[0]].copy()
    unseen.loc[:, "EmploymentStatus"] = "Contractor"
    unseen.loc[:, "AnnualIncome"] = np.nan
    transformed_unseen = preprocessor.transform(unseen)
    assert transformed_unseen.shape[1] == transformed.shape[1]
    assert not np.isnan(transformed_unseen).any()


def test_compute_metrics_known_values():
    metrics = compute_metrics(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.6, 0.4, 0.9]),
        threshold=0.5,
    )
    assert metrics["confusion_matrix"] == {
        "true_negative": 1,
        "false_positive": 1,
        "false_negative": 1,
        "true_positive": 1,
    }
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["brier_score"] == pytest.approx(0.185)
    assert 0 <= metrics["calibration"]["expected_calibration_error"] <= 1


def test_all_pipelines_train_on_small_fixture():
    frame = make_frame()
    features, target, _ = split_features_target(frame)
    scale_pos_weight = (target == 0).sum() / (target == 1).sum()
    models = build_models(
        features,
        scale_pos_weight=scale_pos_weight,
        random_forest_estimators=12,
        xgboost_estimators=12,
    )
    assert set(models) == {"logistic_regression", "random_forest", "xgboost"}
    for model in models.values():
        model.fit(features, target)
        probabilities = model.predict_proba(features.head())[:, 1]
        assert probabilities.shape == (5,)
        assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_run_benchmark_small_fixture_without_shap():
    results = run_benchmark(
        make_frame(),
        cv_folds=3,
        include_shap=False,
        random_forest_estimators=12,
        xgboost_estimators=12,
    )
    assert results["dataset"]["rows"] == 160
    assert results["protocol"]["train_rows"] + results["protocol"]["test_rows"] == 160
    assert set(results["test"]) == {"logistic_regression", "random_forest", "xgboost"}
    assert results["xgboost_feature_importance"]
    assert results["xgboost_shap_summary"] == []
