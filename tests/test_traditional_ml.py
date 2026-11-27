import unittest

import numpy as np

from src.models.traditional_ml import (
    FittedModel,
    fit_lightgbm_optuna,
    fit_linear_svm,
    fit_logistic_regression,
    predict_positive_probability,
)


def _toy_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train = np.asarray(
        [
            [-2.0, -1.0],
            [-1.5, -0.7],
            [-1.0, -1.2],
            [1.0, 1.2],
            [1.4, 0.8],
            [2.0, 1.0],
        ]
    )
    y_train = np.asarray([0, 0, 0, 1, 1, 1])
    X_val = np.asarray(
        [
            [-1.8, -0.9],
            [-1.2, -0.8],
            [1.2, 0.9],
            [1.8, 1.1],
        ]
    )
    y_val = np.asarray([0, 0, 1, 1])
    return X_train, y_train, X_val, y_val


class TraditionalMLTests(unittest.TestCase):
    def test_fit_logistic_regression_returns_positive_class_probabilities(self) -> None:
        X_train, y_train, X_val, y_val = _toy_data()

        model = fit_logistic_regression(X_train, y_train, X_val, y_val, seed=76)
        probabilities = predict_positive_probability(model, X_val)

        self.assertIsInstance(model, FittedModel)
        self.assertEqual(model.model_name, "logistic_regression")
        self.assertTrue(model.scaler_used)
        self.assertEqual(model.validation_auc, 1.0)
        self.assertEqual(model.validation_prauc, 1.0)
        self.assertEqual(probabilities.shape, (4,))
        self.assertTrue(np.all((probabilities >= 0.0) & (probabilities <= 1.0)))
        self.assertGreater(probabilities[y_val == 1].mean(), probabilities[y_val == 0].mean())

    def test_fit_logistic_regression_records_balanced_class_weight(self) -> None:
        X_train, y_train, X_val, y_val = _toy_data()

        model = fit_logistic_regression(
            X_train,
            y_train,
            X_val,
            y_val,
            seed=76,
            class_weight="balanced",
        )

        self.assertEqual(model.params["class_weight"], "balanced")
        self.assertEqual(model.estimator.class_weight, "balanced")

    def test_fit_linear_svm_returns_calibrated_positive_class_probabilities(self) -> None:
        X_train, y_train, X_val, y_val = _toy_data()

        model = fit_linear_svm(X_train, y_train, X_val, y_val, seed=76)
        probabilities = predict_positive_probability(model, X_val)

        self.assertEqual(model.model_name, "linear_svm")
        self.assertTrue(model.scaler_used)
        self.assertEqual(model.params["calibrated"], True)
        self.assertEqual(model.validation_auc, 1.0)
        self.assertEqual(probabilities.shape, (4,))
        self.assertTrue(np.all((probabilities >= 0.0) & (probabilities <= 1.0)))
        self.assertGreater(probabilities[y_val == 1].mean(), probabilities[y_val == 0].mean())

    def test_fit_linear_svm_records_balanced_class_weight(self) -> None:
        X_train, y_train, X_val, y_val = _toy_data()

        model = fit_linear_svm(
            X_train,
            y_train,
            X_val,
            y_val,
            seed=76,
            class_weight="balanced",
        )

        self.assertEqual(model.params["class_weight"], "balanced")

    def test_predict_positive_probability_rejects_estimators_without_probability(
        self,
    ) -> None:
        class NoProbabilityEstimator:
            pass

        model = FittedModel(
            model_name="bad",
            estimator=NoProbabilityEstimator(),
            params={},
            validation_auc=float("nan"),
            validation_prauc=float("nan"),
            scaler_used=False,
        )

        with self.assertRaisesRegex(ValueError, "positive-class probabilities"):
            predict_positive_probability(model, np.asarray([[0.0, 1.0]]))

    def test_lightgbm_import_is_optional_with_clear_error_when_unavailable(self) -> None:
        X_train, y_train, X_val, y_val = _toy_data()

        try:
            import lightgbm  # noqa: F401
            import optuna  # noqa: F401
        except ImportError:
            with self.assertRaisesRegex(ImportError, "lightgbm and optuna"):
                fit_lightgbm_optuna(X_train, y_train, X_val, y_val, seed=76, n_trials=1)
        else:
            model = fit_lightgbm_optuna(X_train, y_train, X_val, y_val, seed=76, n_trials=1)
            probabilities = predict_positive_probability(model, X_val)
            self.assertEqual(model.model_name, "lightgbm")
            self.assertFalse(model.scaler_used)
            self.assertEqual(probabilities.shape, (4,))


if __name__ == "__main__":
    unittest.main()
