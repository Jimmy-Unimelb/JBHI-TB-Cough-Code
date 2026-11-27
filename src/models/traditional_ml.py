"""Traditional machine-learning runners for binary classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.evaluation.classification_metrics import safe_auc, safe_prauc


RANDOM_SEED = 76


@dataclass
class FittedModel:
    model_name: str
    estimator: Any
    params: dict[str, Any]
    validation_auc: float
    validation_prauc: float
    scaler_used: bool


def _validate_xy(
    X: np.ndarray,
    y: np.ndarray,
    *,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    X_array = np.asarray(X, dtype=float)
    y_array = np.asarray(y).astype(int)
    if X_array.ndim != 2:
        raise ValueError(f"{split_name} X must be two-dimensional, got {X_array.shape}")
    if y_array.ndim != 1:
        raise ValueError(f"{split_name} y must be one-dimensional, got {y_array.shape}")
    if len(X_array) != len(y_array):
        raise ValueError(
            f"{split_name} X and y length mismatch: {len(X_array)} != {len(y_array)}"
        )
    if not np.isfinite(X_array).all():
        raise ValueError(f"{split_name} X contains non-finite values")
    if not np.isin(y_array, [0, 1]).all():
        raise ValueError(f"{split_name} y must contain only 0 and 1")
    return X_array, y_array


def predict_positive_probability(model: FittedModel, X: np.ndarray) -> np.ndarray:
    """Return predicted probability for the positive class."""
    X_array = np.asarray(X, dtype=float)
    estimator = model.estimator
    if not hasattr(estimator, "predict_proba"):
        raise ValueError(
            f"{model.model_name} estimator cannot produce positive-class probabilities"
        )

    prediction_input: Any = X_array
    feature_names = getattr(estimator, "feature_name_", None)
    if feature_names is not None and len(feature_names) == X_array.shape[1]:
        prediction_input = pd.DataFrame(X_array, columns=feature_names)

    probabilities = np.asarray(estimator.predict_proba(prediction_input), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError(
            f"{model.model_name} estimator returned invalid probability shape: "
            f"{probabilities.shape}"
        )
    positive_probability = probabilities[:, 1]
    if not np.isfinite(positive_probability).all():
        raise ValueError(f"{model.model_name} produced non-finite probabilities")
    return positive_probability


def _bundle_model(
    *,
    model_name: str,
    estimator: Any,
    params: dict[str, Any],
    X_val: np.ndarray,
    y_val: np.ndarray,
    scaler_used: bool,
) -> FittedModel:
    bundle = FittedModel(
        model_name=model_name,
        estimator=estimator,
        params=params,
        validation_auc=float("nan"),
        validation_prauc=float("nan"),
        scaler_used=scaler_used,
    )
    p_val = predict_positive_probability(bundle, X_val)
    bundle.validation_auc = safe_auc(y_val, p_val)
    bundle.validation_prauc = safe_prauc(y_val, p_val)
    return bundle


def fit_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seed: int = RANDOM_SEED,
    class_weight: str | dict[int, float] | None = None,
) -> FittedModel:
    """Fit logistic regression and score it by validation AUROC."""
    X_train, y_train = _validate_xy(X_train, y_train, split_name="Train")
    X_val, y_val = _validate_xy(X_val, y_val, split_name="Validation")
    estimator = LogisticRegression(
        random_state=seed,
        max_iter=1000,
        solver="lbfgs",
        class_weight=class_weight,
    )
    estimator.fit(X_train, y_train)
    return _bundle_model(
        model_name="logistic_regression",
        estimator=estimator,
        params={
            "random_state": seed,
            "max_iter": 1000,
            "solver": "lbfgs",
            "class_weight": class_weight,
        },
        X_val=X_val,
        y_val=y_val,
        scaler_used=True,
    )


def fit_linear_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seed: int = RANDOM_SEED,
    class_weight: str | dict[int, float] | None = None,
) -> FittedModel:
    """Fit a calibrated linear SVM and score it by validation AUROC."""
    X_train, y_train = _validate_xy(X_train, y_train, split_name="Train")
    X_val, y_val = _validate_xy(X_val, y_val, split_name="Validation")
    base_estimator = LinearSVC(
        random_state=seed,
        max_iter=10000,
        dual="auto",
        class_weight=class_weight,
    )
    estimator = CalibratedClassifierCV(base_estimator, method="sigmoid", cv=3)
    estimator.fit(X_train, y_train)
    return _bundle_model(
        model_name="linear_svm",
        estimator=estimator,
        params={
            "random_state": seed,
            "max_iter": 10000,
            "calibrated": True,
            "calibration_method": "sigmoid",
            "calibration_cv": 3,
            "class_weight": class_weight,
        },
        X_val=X_val,
        y_val=y_val,
        scaler_used=True,
    )


def fit_lightgbm_optuna(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seed: int = RANDOM_SEED,
    n_trials: int = 25,
    scale_pos_weight: float | None = None,
) -> FittedModel:
    """Fit a LightGBM model with Optuna tuning when optional dependencies exist."""
    try:
        import lightgbm as lgb
        import optuna
    except ImportError as exc:
        raise ImportError(
            "fit_lightgbm_optuna requires optional dependencies lightgbm and optuna"
        ) from exc

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X_train, y_train = _validate_xy(X_train, y_train, split_name="Train")
    X_val, y_val = _validate_xy(X_val, y_val, split_name="Validation")

    def objective(trial: Any) -> float:
        params = {
            "objective": "binary",
            "metric": "auc",
            "verbosity": -1,
            "boosting_type": "gbdt",
            "seed": seed,
            "feature_fraction_seed": seed,
            "bagging_seed": seed,
            "num_threads": 1,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 2, 20),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 0, 5),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
        }
        if scale_pos_weight is not None:
            params["scale_pos_weight"] = float(scale_pos_weight)
        estimator = lgb.LGBMClassifier(**params, n_estimators=200)
        estimator.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
        )
        validation_frame = pd.DataFrame(X_val, columns=estimator.feature_name_)
        p_val = estimator.predict_proba(validation_frame)[:, 1]
        return safe_auc(y_val, p_val)

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = dict(study.best_trial.params)
    final_params = {
        "objective": "binary",
        "metric": "auc",
        "verbosity": -1,
        "boosting_type": "gbdt",
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "num_threads": 1,
        **best_params,
    }
    if scale_pos_weight is not None:
        final_params["scale_pos_weight"] = float(scale_pos_weight)
    estimator = lgb.LGBMClassifier(**final_params, n_estimators=200)
    estimator.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
    )
    return _bundle_model(
        model_name="lightgbm",
        estimator=estimator,
        params={
            "random_state": seed,
            "n_trials": n_trials,
            "scale_pos_weight": scale_pos_weight,
            **final_params,
        },
        X_val=X_val,
        y_val=y_val,
        scaler_used=False,
    )
