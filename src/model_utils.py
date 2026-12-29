"""Shared ML pipeline utilities, artifact loading, and prediction explanations."""

import json
import joblib
import pandas as pd
import numpy as np

from src.data_processing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    prepare_features_for_model,
)

try:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    from src.fallback_ml import (
        SimpleGradientBoostingClassifier,
        SimplePipeline,
        SimpleRandomForestClassifier,
        TabularPreprocessor,
        WeightedLogisticRegression,
    )

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"


def build_preprocessor():
    """Create the preprocessing transformer (scaling + one-hot encoding)."""
    if SKLEARN_AVAILABLE:
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_FEATURES),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    CATEGORICAL_FEATURES,
                ),
            ]
        )
    return TabularPreprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)


def get_candidate_models() -> dict:
    """Return candidate classification pipelines to compare."""
    if SKLEARN_AVAILABLE:
        return {
            "Logistic Regression": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=42,
                        ),
                    ),
                ]
            ),
            "Random Forest": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=250,
                            max_depth=10,
                            min_samples_leaf=5,
                            class_weight="balanced",
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "Gradient Boosting": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        GradientBoostingClassifier(
                            n_estimators=150,
                            learning_rate=0.06,
                            max_depth=3,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        }

    return {
        "Logistic Regression": SimplePipeline(
            build_preprocessor(),
            WeightedLogisticRegression(C=1.0, class_weight="balanced", max_iter=1000),
        ),
        "Random Forest": SimplePipeline(
            build_preprocessor(),
            SimpleRandomForestClassifier(
                n_estimators=80, max_depth=8, min_samples_leaf=8, random_state=42
            ),
        ),
        "Gradient Boosting": SimplePipeline(
            build_preprocessor(),
            SimpleGradientBoostingClassifier(
                n_estimators=80, learning_rate=0.08, max_depth=3, min_samples_leaf=12, random_state=42
            ),
        ),
    }


def load_model_artifacts() -> tuple[object, dict]:
    """Load the saved model pipeline and evaluation metadata."""
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run `python train_model.py` first to train "
            "and save the churn prediction model."
        )
    pipeline = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return pipeline, metrics


def predict_customer(
    pipeline,
    customer_data: dict,
    reference_df: pd.DataFrame,
    threshold: float = 0.50,
) -> dict:
    """
    Generate a churn prediction and plain-English driver explanation
    for a single customer profile.
    """
    input_df = pd.DataFrame([customer_data])
    # Add placeholder ChurnFlag so prepare_features_for_model works consistently
    input_df["ChurnFlag"] = 0
    X_single, _ = prepare_features_for_model(input_df)

    probability = float(pipeline.predict_proba(X_single)[0, 1])
    predicted_class = 1 if probability >= threshold else 0

    if probability >= 0.65:
        risk_level = "High Risk"
    elif probability >= threshold:
        risk_level = "Moderate Risk"
    else:
        risk_level = "Low Risk"

    explanations = _explain_against_dataset(customer_data, reference_df)

    return {
        "probability": probability,
        "predicted_class": predicted_class,
        "predicted_label": "Likely to Churn" if predicted_class == 1 else "Likely to Stay",
        "risk_level": risk_level,
        "threshold": threshold,
        "explanations": explanations,
    }


def _explain_against_dataset(customer: dict, df: pd.DataFrame) -> list[dict]:
    """
    Compare key customer attributes against actual historical churn rates
    in the reference dataset to provide grounded, readable explanations.
    """
    overall_rate = float(df["ChurnFlag"].mean() * 100)
    factors: list[dict] = []

    def add_categorical_factor(label: str, col: str, val):
        subset = df[df[col] == val]
        if len(subset) == 0:
            return
        rate = float(subset["ChurnFlag"].mean() * 100)
        diff = rate - overall_rate
        direction = "increases risk" if diff > 3 else ("lowers risk" if diff < -3 else "near average")
        factors.append(
            {
                "factor": f"{label}: {val}",
                "segment_churn_pct": round(rate, 1),
                "diff_vs_avg": round(diff, 1),
                "direction": direction,
                "note": (
                    f"Customers with {label.lower()} = '{val}' churn at {rate:.1f}% "
                    f"(vs {overall_rate:.1f}% overall)."
                ),
            }
        )

    add_categorical_factor("Contract", "Contract", customer["Contract"])
    add_categorical_factor("Internet Service", "InternetService", customer["InternetService"])
    add_categorical_factor("Payment Method", "PaymentMethod", customer["PaymentMethod"])
    add_categorical_factor("Tech Support", "TechSupport", customer["TechSupport"])
    add_categorical_factor("Online Security", "OnlineSecurity", customer["OnlineSecurity"])

    # Tenure comparison
    tenure = int(customer["tenure"])
    if tenure <= 12:
        subset = df[df["tenure"] <= 12]
        band_label = "0-12 months"
    elif tenure <= 24:
        subset = df[(df["tenure"] > 12) & (df["tenure"] <= 24)]
        band_label = "13-24 months"
    elif tenure <= 48:
        subset = df[(df["tenure"] > 24) & (df["tenure"] <= 48)]
        band_label = "25-48 months"
    else:
        subset = df[df["tenure"] > 48]
        band_label = "49+ months"

    if len(subset) > 0:
        rate = float(subset["ChurnFlag"].mean() * 100)
        diff = rate - overall_rate
        direction = "increases risk" if diff > 3 else ("lowers risk" if diff < -3 else "near average")
        factors.append(
            {
                "factor": f"Tenure: {tenure} months ({band_label})",
                "segment_churn_pct": round(rate, 1),
                "diff_vs_avg": round(diff, 1),
                "direction": direction,
                "note": (
                    f"Customers in the {band_label} tenure band churn at {rate:.1f}% "
                    f"(vs {overall_rate:.1f}% overall)."
                ),
            }
        )

    # Monthly charges comparison
    charges = float(customer["MonthlyCharges"])
    avg_churned_charge = float(df.loc[df["ChurnFlag"] == 1, "MonthlyCharges"].mean())
    avg_retained_charge = float(df.loc[df["ChurnFlag"] == 0, "MonthlyCharges"].mean())
    if charges >= avg_churned_charge:
        direction = "increases risk"
        note = (
            f"Monthly charge (${charges:.2f}) is at or above the average for churned "
            f"customers (${avg_churned_charge:.2f})."
        )
    elif charges <= avg_retained_charge:
        direction = "lowers risk"
        note = (
            f"Monthly charge (${charges:.2f}) is at or below the average for retained "
            f"customers (${avg_retained_charge:.2f})."
        )
    else:
        direction = "near average"
        note = (
            f"Monthly charge (${charges:.2f}) sits between retained (${avg_retained_charge:.2f}) "
            f"and churned (${avg_churned_charge:.2f}) averages."
        )

    factors.append(
        {
            "factor": f"Monthly Charges: ${charges:.2f}",
            "segment_churn_pct": round(overall_rate, 1),
            "diff_vs_avg": round(charges - float(df["MonthlyCharges"].mean()), 1),
            "direction": direction,
            "note": note,
        }
    )

    # Sort strongest risk-increasing / risk-lowering factors first
    factors.sort(key=lambda x: abs(x["diff_vs_avg"]) if "Monthly Charges" not in x["factor"] else 0, reverse=True)
    return factors[:6]
