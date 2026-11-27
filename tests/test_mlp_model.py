import unittest

import numpy as np
import torch
from torch import nn

from src.models.mlp import (
    FixedMLP,
    MLPTrainingConfig,
    extract_penultimate_activation,
    fit_mlp,
    predict_mlp_probability,
)


def _toy_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train = np.asarray(
        [
            [-2.0, -1.0],
            [-1.5, -1.2],
            [-1.0, -0.8],
            [1.0, 0.8],
            [1.5, 1.2],
            [2.0, 1.0],
        ],
        dtype=np.float32,
    )
    y_train = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int64)
    X_val = np.asarray(
        [
            [-1.8, -1.1],
            [-1.2, -0.9],
            [1.2, 0.9],
            [1.8, 1.1],
        ],
        dtype=np.float32,
    )
    y_val = np.asarray([0, 0, 1, 1], dtype=np.int64)
    return X_train, y_train, X_val, y_val


class MLPModelTests(unittest.TestCase):
    def test_fixed_mlp_architecture_is_input_256_64_1_with_dropout(self) -> None:
        model = FixedMLP(input_dim=5)
        linear_layers = [
            module for module in model.network if isinstance(module, nn.Linear)
        ]
        dropout_layers = [
            module for module in model.network if isinstance(module, nn.Dropout)
        ]
        relu_layers = [
            module for module in model.network if isinstance(module, nn.ReLU)
        ]

        self.assertEqual(
            [(layer.in_features, layer.out_features) for layer in linear_layers],
            [(5, 256), (256, 64), (64, 1)],
        )
        self.assertEqual(len(relu_layers), 2)
        self.assertEqual([layer.p for layer in dropout_layers], [0.3, 0.3])

    def test_forward_returns_logits(self) -> None:
        model = FixedMLP(input_dim=2)
        X = torch.zeros((3, 2), dtype=torch.float32)

        logits = model(X)

        self.assertEqual(tuple(logits.shape), (3,))
        self.assertFalse(torch.all((logits >= 0.0) & (logits <= 1.0)))

    def test_predict_probability_applies_sigmoid(self) -> None:
        model = FixedMLP(input_dim=2)
        X = np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)

        probabilities = predict_mlp_probability(model, X)

        self.assertEqual(probabilities.shape, (2,))
        self.assertTrue(np.all((probabilities >= 0.0) & (probabilities <= 1.0)))

    def test_extract_penultimate_activation_returns_64_columns(self) -> None:
        model = FixedMLP(input_dim=2)
        X = np.asarray([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float32)

        activations = extract_penultimate_activation(model, X)

        self.assertEqual(activations.shape, (3, 64))

    def test_fit_mlp_selects_best_checkpoint_by_validation_auc(self) -> None:
        X_train, y_train, X_val, y_val = _toy_data()
        config = MLPTrainingConfig(
            seed=76,
            max_epochs=20,
            patience=5,
            learning_rate=0.05,
            batch_size=6,
        )

        result = fit_mlp(X_train, y_train, X_val, y_val, config=config)
        probabilities = predict_mlp_probability(result.model, X_val)

        self.assertGreaterEqual(result.best_validation_auc, 0.9)
        self.assertEqual(result.history[result.best_epoch]["val_auroc"], result.best_validation_auc)
        self.assertEqual(probabilities.shape, (4,))

    def test_fit_mlp_records_positive_class_weight(self) -> None:
        X_train, y_train, X_val, y_val = _toy_data()
        config = MLPTrainingConfig(
            seed=76,
            max_epochs=2,
            patience=1,
            learning_rate=0.01,
            batch_size=6,
            pos_weight=2.5,
        )

        result = fit_mlp(X_train, y_train, X_val, y_val, config=config)

        self.assertEqual(result.config.pos_weight, 2.5)

    def test_fit_mlp_is_deterministic_for_tiny_seeded_run(self) -> None:
        X_train, y_train, X_val, y_val = _toy_data()
        config = MLPTrainingConfig(
            seed=76,
            max_epochs=6,
            patience=3,
            learning_rate=0.02,
            batch_size=3,
        )

        first = fit_mlp(X_train, y_train, X_val, y_val, config=config)
        second = fit_mlp(X_train, y_train, X_val, y_val, config=config)

        self.assertEqual(first.best_epoch, second.best_epoch)
        self.assertEqual(first.best_validation_auc, second.best_validation_auc)
        np.testing.assert_allclose(
            predict_mlp_probability(first.model, X_val),
            predict_mlp_probability(second.model, X_val),
        )


if __name__ == "__main__":
    unittest.main()
