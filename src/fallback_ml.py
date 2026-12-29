"""
Pure NumPy/SciPy ML implementations used ONLY as a fallback when scikit-learn
cannot be imported (for example, when Windows Application Control blocks a newly
installed scikit-learn binary extension on Python 3.15).

All estimators expose the standard fit / predict / predict_proba interface so
they can be saved with Joblib and consumed identically by the dashboard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def stratified_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = 42,
):
    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y)
    train_idx = []
    test_idx = []

    for cls in np.unique(y_arr):
        cls_idx = np.where(y_arr == cls)[0].copy()
        rng.shuffle(cls_idx)
        n_test = int(round(len(cls_idx) * test_size))
        test_idx.extend(cls_idx[:n_test])
        train_idx.extend(cls_idx[n_test:])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return (
        X.iloc[train_idx].reset_index(drop=True),
        X.iloc[test_idx].reset_index(drop=True),
        y.iloc[train_idx].reset_index(drop=True),
        y.iloc[test_idx].reset_index(drop=True),
    )


def compute_confusion_matrix(y_true, y_pred) -> list[list[int]]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return [[tn, fp], [fn, tp]]


def compute_binary_metrics(y_true, y_pred) -> dict:
    cm = compute_confusion_matrix(y_true, y_pred)
    tn, fp = cm[0]
    fn, tp = cm[1]
    total = max(tn + fp + fn + tp, 1)
    acc = (tn + tp) / total
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "confusion_matrix": cm,
    }


def compute_roc_curve(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    desc = np.argsort(-y_prob)
    y_sorted = y_true[desc]
    p_sorted = y_prob[desc]

    distinct = np.where(np.diff(p_sorted))[0]
    threshold_idxs = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = 1 + threshold_idxs - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]

    fpr = fps / max(fps[-1], 1)
    tpr = tps / max(tps[-1], 1)
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, auc


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


class TabularPreprocessor:
    """Standardizes numeric columns and one-hot encodes categorical columns."""

    def __init__(self, numeric_features: list[str], categorical_features: list[str]):
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features)
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None
        self.categories_: dict[str, list[str]] = {}
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame) -> "TabularPreprocessor":
        num_vals = X[self.numeric_features].astype(float).to_numpy()
        self.means_ = num_vals.mean(axis=0)
        stds = num_vals.std(axis=0)
        self.stds_ = np.where(stds == 0, 1.0, stds)

        self.feature_names_ = [f"num__{c}" for c in self.numeric_features]
        self.categories_ = {}
        for col in self.categorical_features:
            cats = sorted(X[col].astype(str).unique().tolist())
            self.categories_[col] = cats
            for c in cats:
                self.feature_names_.append(f"cat__{col}_{c}")
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        num_vals = X[self.numeric_features].astype(float).to_numpy()
        num_scaled = (num_vals - self.means_) / self.stds_
        parts = [num_scaled]
        for col in self.categorical_features:
            vals = X[col].astype(str).to_numpy()
            cats = self.categories_[col]
            block = np.zeros((len(vals), len(cats)), dtype=float)
            for j, c in enumerate(cats):
                block[:, j] = (vals == c).astype(float)
            parts.append(block)
        return np.hstack(parts)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    def get_feature_names_out(self) -> np.ndarray:
        return np.array(self.feature_names_)


class WeightedLogisticRegression:
    """L2-regularized Logistic Regression with optional balanced class weights."""

    def __init__(self, C: float = 1.0, class_weight: str | None = "balanced", max_iter: int = 1000):
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "WeightedLogisticRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape

        if self.class_weight == "balanced":
            n_pos = max(y.sum(), 1.0)
            n_neg = max(n - y.sum(), 1.0)
            w = np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
        else:
            w = np.ones(n, dtype=float)

        reg = 1.0 / self.C

        def loss_and_grad(params):
            coef = params[:-1]
            bias = params[-1]
            p = _sigmoid(X @ coef + bias)
            eps = 1e-12
            loss = -np.sum(w * (y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)))
            loss += 0.5 * reg * np.sum(coef ** 2)
            diff = w * (p - y)
            grad_coef = X.T @ diff + reg * coef
            grad_bias = np.sum(diff)
            return loss, np.append(grad_coef, grad_bias)

        init = np.zeros(d + 1, dtype=float)
        res = minimize(
            loss_and_grad,
            init,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        self.coef_ = res.x[:-1].reshape(1, -1)
        self.intercept_ = np.array([res.x[-1]])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = _sigmoid(np.asarray(X, dtype=float) @ self.coef_[0] + self.intercept_[0])
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class _SimpleRegressionTree:
    """Fast vectorized CART regression tree used inside RF and Gradient Boosting."""

    def __init__(self, max_depth: int = 3, min_samples_leaf: int = 10, max_features: int | None = None, rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng or np.random.default_rng(42)
        self.root = None
        self.importances_ = None

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None):
        if sample_weight is None:
            sample_weight = np.ones(len(y), dtype=float)
        self.importances_ = np.zeros(X.shape[1], dtype=float)
        total_weight = float(np.sum(sample_weight))
        self.root = self._build(X, y, sample_weight, depth=0, total_weight=total_weight)
        s = self.importances_.sum()
        if s > 0:
            self.importances_ /= s
        return self

    def _build(self, X, y, w, depth, total_weight):
        w_sum = float(np.sum(w))
        val = float(np.sum(w * y) / max(w_sum, 1e-12))
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf:
            return ("leaf", val)

        parent_mean = val
        parent_sse = float(np.sum(w * (y - parent_mean) ** 2))
        if parent_sse <= 1e-12:
            return ("leaf", val)

        n_features = X.shape[1]
        if self.max_features is not None and self.max_features < n_features:
            feat_idx = self.rng.choice(n_features, size=self.max_features, replace=False)
        else:
            feat_idx = np.arange(n_features)

        best_gain = 0.0
        best_feat = -1
        best_thr = 0.0

        for f in feat_idx:
            col = X[:, f]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                continue
            if len(uniq) > 10:
                thresholds = np.unique(np.quantile(col, np.linspace(0.1, 0.9, 9)))
            else:
                thresholds = (uniq[:-1] + uniq[1:]) / 2.0

            for thr in thresholds:
                left = col <= thr
                n_left = int(np.sum(left))
                n_right = len(y) - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                w_l = float(np.sum(w[left]))
                w_r = w_sum - w_l
                if w_l <= 1e-12 or w_r <= 1e-12:
                    continue
                mean_l = float(np.sum(w[left] * y[left]) / w_l)
                mean_r = float(np.sum(w[~left] * y[~left]) / w_r)
                # Variance reduction gain
                gain = w_l * (mean_l - parent_mean) ** 2 + w_r * (mean_r - parent_mean) ** 2
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thr = float(thr)

        if best_feat == -1:
            return ("leaf", val)

        self.importances_[best_feat] += best_gain / max(total_weight, 1e-12)
        left_mask = X[:, best_feat] <= best_thr
        left_node = self._build(X[left_mask], y[left_mask], w[left_mask], depth + 1, total_weight)
        right_node = self._build(X[~left_mask], y[~left_mask], w[~left_mask], depth + 1, total_weight)
        return ("node", best_feat, best_thr, left_node, right_node)

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(len(X), dtype=float)
        self._pred_node(self.root, X, np.arange(len(X)), out)
        return out

    def _pred_node(self, node, X, idx, out):
        if len(idx) == 0:
            return
        if node[0] == "leaf":
            out[idx] = node[1]
            return
        _, feat, thr, left_node, right_node = node
        mask = X[idx, feat] <= thr
        self._pred_node(left_node, X, idx[mask], out)
        self._pred_node(right_node, X, idx[~mask], out)


class SimpleRandomForestClassifier:
    """Bagged decision tree ensemble with class-weight balancing."""

    def __init__(self, n_estimators: int = 80, max_depth: int = 8, min_samples_leaf: int = 8, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.trees_: list[_SimpleRegressionTree] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleRandomForestClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        n_pos = max(y.sum(), 1.0)
        n_neg = max(n - y.sum(), 1.0)
        sample_w = np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))

        rng = np.random.default_rng(self.random_state)
        max_features = max(1, int(np.sqrt(d)))
        self.trees_ = []
        imp = np.zeros(d, dtype=float)

        for _ in range(self.n_estimators):
            boot = rng.integers(0, n, size=n)
            tree = _SimpleRegressionTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_features,
                rng=rng,
            )
            tree.fit(X[boot], y[boot], sample_weight=sample_w[boot])
            self.trees_.append(tree)
            imp += tree.importances_

        self.feature_importances_ = imp / max(imp.sum(), 1e-12)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.mean([t.predict(X) for t in self.trees_], axis=0)
        p1 = np.clip(preds, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class SimpleGradientBoostingClassifier:
    """Binary logistic gradient boosting over shallow CART trees."""

    def __init__(self, n_estimators: int = 80, learning_rate: float = 0.08, max_depth: int = 3, min_samples_leaf: int = 12, random_state: int = 42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.init_score_: float = 0.0
        self.trees_: list[_SimpleRegressionTree] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleGradientBoostingClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        p0 = float(np.clip(y.mean(), 1e-5, 1.0 - 1e-5))
        self.init_score_ = float(np.log(p0 / (1.0 - p0)))
        F = np.full(len(y), self.init_score_, dtype=float)

        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        imp = np.zeros(X.shape[1], dtype=float)

        for _ in range(self.n_estimators):
            p = _sigmoid(F)
            residuals = y - p
            tree = _SimpleRegressionTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max(1, int(X.shape[1] * 0.7)),
                rng=rng,
            )
            tree.fit(X, residuals)
            step = tree.predict(X)
            F = F + self.learning_rate * step
            self.trees_.append(tree)
            imp += tree.importances_

        self.feature_importances_ = imp / max(imp.sum(), 1e-12)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.init_score_, dtype=float)
        for tree in self.trees_:
            F += self.learning_rate * tree.predict(X)
        p1 = _sigmoid(F)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class SimplePipeline:
    """Minimal scikit-learn compatible Pipeline wrapper."""

    def __init__(self, preprocessor: TabularPreprocessor, classifier):
        self.named_steps = {
            "preprocessor": preprocessor,
            "classifier": classifier,
        }

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SimplePipeline":
        Xt = self.named_steps["preprocessor"].fit_transform(X)
        self.named_steps["classifier"].fit(Xt, np.asarray(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xt = self.named_steps["preprocessor"].transform(X)
        return self.named_steps["classifier"].predict_proba(Xt)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xt = self.named_steps["preprocessor"].transform(X)
        return self.named_steps["classifier"].predict(Xt)
