"""Model pipelines. Every model is a full sklearn Pipeline (impute -> log -> scale -> classifier),
so the exact same preprocessing is applied at training and at inference time.

NOTE: `signed_log1p` must stay importable from this module path, otherwise saved joblib files
cannot be loaded.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import settings

SEED = settings.RANDOM_STATE

# Models whose cost grows badly with the number of rows; they train on a smaller sample.
SLOW_MODELS = {"SVM", "KNN"}


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """sign(x) * log(1 + |x|): tames the extremely heavy-tailed flow features (bytes/s, durations)."""
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


def _wrap(clf) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(signed_log1p, validate=False)),
        ("scale", StandardScaler()),
        ("clf", clf),
    ])


def build_models() -> dict[str, Pipeline]:
    """The six compared algorithms. class_weight='balanced' addresses class imbalance where supported."""
    return {
        "Logistic Regression": _wrap(LogisticRegression(max_iter=500, class_weight="balanced", random_state=SEED)),
        "Decision Tree": _wrap(DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=SEED)),
        "Random Forest": _wrap(RandomForestClassifier(n_estimators=100, n_jobs=-1, class_weight="balanced",
                                                      random_state=SEED)),
        "SVM": _wrap(SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=SEED)),
        "KNN": _wrap(KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
        "Gradient Boosting": _wrap(HistGradientBoostingClassifier(max_iter=150, class_weight="balanced",
                                                                  random_state=SEED)),
    }


def tuning_space() -> dict[str, list]:
    """Random-forest search space used when tuning is enabled."""
    return {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [10, 20, 30, None],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", 0.5],
    }
