"""Train, evaluate, compare, and save churn prediction models."""

import json
import joblib
import numpy as np

from src.data_processing import (
    DATA_PATH,
    clean_telco_data,
    load_raw_data,
    prepare_features_for_model,
)
from src.model_utils import (
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    SKLEARN_AVAILABLE,
    get_candidate_models,
)

if SKLEARN_AVAILABLE:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
    )
    from sklearn.model_selection import train_test_split
else:
    from src.fallback_ml import (
        compute_binary_metrics,
        compute_roc_curve,
        stratified_train_test_split,
    )


def evaluate_predictions(y_true, y_pred, y_prob) -> dict:
    """Compute standard binary classification metrics."""
    if SKLEARN_AVAILABLE:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = float(roc_auc_score(y_true, y_prob))
        return {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred)), 4),
            "recall": round(float(recall_score(y_true, y_pred)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred)), 4),
            "roc_auc": round(auc, 4),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "_fpr": fpr,
            "_tpr": tpr,
        }
    else:
        bm = compute_binary_metrics(y_true, y_pred)
        fpr, tpr, auc = compute_roc_curve(y_true, y_prob)
        return {
            "accuracy": round(bm["accuracy"], 4),
            "precision": round(bm["precision"], 4),
            "recall": round(bm["recall"], 4),
            "f1_score": round(bm["f1_score"], 4),
            "roc_auc": round(float(auc), 4),
            "confusion_matrix": bm["confusion_matrix"],
            "_fpr": fpr,
            "_tpr": tpr,
        }


def extract_top_features(pipeline, top_n: int = 12) -> list[dict]:
    """Extract top influential features from the fitted pipeline for reporting."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()

    clean_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in feature_names
    ]

    if hasattr(classifier, "coef_"):
        importances = np.abs(classifier.coef_[0])
        signed = classifier.coef_[0]
        order = np.argsort(importances)[::-1][:top_n]
        return [
            {
                "feature": clean_names[i],
                "importance": round(float(importances[i]), 4),
                "direction": "Increases churn risk" if signed[i] > 0 else "Reduces churn risk",
            }
            for i in order
        ]
    elif hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        order = np.argsort(importances)[::-1][:top_n]
        return [
            {
                "feature": clean_names[i],
                "importance": round(float(importances[i]), 4),
                "direction": "Model split importance",
            }
            for i in order
        ]
    return []


def downsample_curve(fpr: np.ndarray, tpr: np.ndarray, max_points: int = 120) -> tuple[list[float], list[float]]:
    """Keep ROC curve JSON compact while preserving shape."""
    if len(fpr) <= max_points:
        return [round(float(x), 4) for x in fpr], [round(float(y), 4) for y in tpr]
    idx = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
    return [round(float(fpr[i]), 4) for i in idx], [round(float(tpr[i]), 4) for i in idx]


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    backend = "scikit-learn" if SKLEARN_AVAILABLE else "numpy/scipy fallback"
    print(f"Training backend: {backend}")
    print(f"Loading dataset from: {DATA_PATH}")

    raw_df = load_raw_data(DATA_PATH)
    df, cleaning_summary = clean_telco_data(raw_df)

    print("\nData cleaning summary:")
    for key, val in cleaning_summary.items():
        print(f"  - {key}: {val}")

    X, y = prepare_features_for_model(df)

    if SKLEARN_AVAILABLE:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
    else:
        X_train, X_test, y_train, y_test = stratified_train_test_split(
            X, y, test_size=0.20, random_state=42
        )

    print(f"\nTrain set: {len(X_train):,} rows | Test set: {len(X_test):,} rows")

    models = get_candidate_models()
    results = {}
    roc_curves = {}
    fitted_models = {}

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)

        ev = evaluate_predictions(y_test, y_pred, y_prob)
        fpr = ev.pop("_fpr")
        tpr = ev.pop("_tpr")
        results[name] = ev

        fpr_s, tpr_s = downsample_curve(fpr, tpr)
        roc_curves[name] = {"fpr": fpr_s, "tpr": tpr_s, "auc": ev["roc_auc"]}
        fitted_models[name] = pipeline

        print(
            f"\n[{name}] "
            f"Acc={ev['accuracy']:.4f} | Prec={ev['precision']:.4f} | "
            f"Rec={ev['recall']:.4f} | F1={ev['f1_score']:.4f} | AUC={ev['roc_auc']:.4f}"
        )

    # Select best model prioritizing ROC-AUC and Recall (cost of missing churners)
    best_name = max(
        results.keys(),
        key=lambda k: 0.65 * results[k]["roc_auc"] + 0.35 * results[k]["recall"],
    )
    best_pipeline = fitted_models[best_name]

    # Compute threshold comparison for the selected model
    best_prob = best_pipeline.predict_proba(X_test)[:, 1]
    threshold_table = []
    for thr in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        pred_t = (best_prob >= thr).astype(int)
        ev_t = evaluate_predictions(y_test, pred_t, best_prob)
        threshold_table.append(
            {
                "threshold": thr,
                "precision": ev_t["precision"],
                "recall": ev_t["recall"],
                "f1_score": ev_t["f1_score"],
                "accuracy": ev_t["accuracy"],
            }
        )

    top_features = extract_top_features(best_pipeline, top_n=12)

    joblib.dump(best_pipeline, MODEL_PATH)

    payload = {
        "backend": backend,
        "best_model": best_name,
        "selection_rationale": (
            "Selected using a weighted balance of ROC-AUC (65%) and Recall (35%) "
            "at the default 0.50 threshold, reflecting the higher business cost of "
            "missing customers who are likely to churn."
        ),
        "test_size": int(len(X_test)),
        "train_size": int(len(X_train)),
        "random_state": 42,
        "cleaning_summary": cleaning_summary,
        "models": results,
        "roc_curves": roc_curves,
        "threshold_analysis": threshold_table,
        "top_features": top_features,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nBest model selected: {best_name}")
    print(f"Saved model to:   {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
