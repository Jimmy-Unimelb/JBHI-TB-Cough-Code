"""Fixed MLP runner for binary cough-event classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.classification_metrics import safe_auc


RANDOM_SEED = 76


class FixedMLP(nn.Module):
    """Fixed binary classifier architecture: input_dim -> 256 -> 64 -> 1."""

    def __init__(self, input_dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(64, 1),
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.network(X).squeeze(-1)

    def penultimate(self, X: torch.Tensor) -> torch.Tensor:
        hidden = self.network[0](X)
        hidden = self.network[1](hidden)
        hidden = self.network[2](hidden)
        hidden = self.network[3](hidden)
        hidden = self.network[4](hidden)
        return hidden


@dataclass(frozen=True)
class MLPTrainingConfig:
    seed: int = RANDOM_SEED
    max_epochs: int = 100
    patience: int = 10
    learning_rate: float = 1e-3
    batch_size: int = 32
    pos_weight: float | None = None


@dataclass
class MLPTrainingResult:
    model: FixedMLP
    config: MLPTrainingConfig
    best_epoch: int
    best_validation_auc: float
    history: list[dict[str, Any]]


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _validate_xy(
    X: np.ndarray,
    y: np.ndarray,
    *,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    X_array = np.asarray(X, dtype=np.float32)
    y_array = np.asarray(y, dtype=np.float32)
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
    if not np.isin(y_array, [0.0, 1.0]).all():
        raise ValueError(f"{split_name} y must contain only 0 and 1")
    return X_array, y_array


def _tensor_dataset(X: np.ndarray, y: np.ndarray) -> TensorDataset:
    return TensorDataset(
        torch.as_tensor(X, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
    )


def _copy_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.state_dict().items()
    }


def predict_mlp_probability(
    model: FixedMLP,
    X: np.ndarray,
) -> np.ndarray:
    """Predict positive-class probability with sigmoid(logits)."""
    X_array = np.asarray(X, dtype=np.float32)
    if X_array.ndim != 2:
        raise ValueError(f"X must be two-dimensional, got {X_array.shape}")
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(X_array, dtype=torch.float32))
        probabilities = torch.sigmoid(logits).cpu().numpy()
    return probabilities.astype(float)


def extract_penultimate_activation(
    model: FixedMLP,
    X: np.ndarray,
) -> np.ndarray:
    """Extract the 64-dimensional penultimate hidden representation."""
    X_array = np.asarray(X, dtype=np.float32)
    if X_array.ndim != 2:
        raise ValueError(f"X must be two-dimensional, got {X_array.shape}")
    model.eval()
    with torch.no_grad():
        activations = model.penultimate(torch.as_tensor(X_array, dtype=torch.float32))
    return activations.cpu().numpy().astype(float)


def fit_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    config: MLPTrainingConfig | None = None,
) -> MLPTrainingResult:
    """Train a fixed MLP and select the best checkpoint by validation AUROC."""
    config = config or MLPTrainingConfig()
    _set_seed(config.seed)
    X_train, y_train = _validate_xy(X_train, y_train, split_name="Train")
    X_val, y_val = _validate_xy(X_val, y_val, split_name="Validation")
    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError(
            "Train and validation feature dimensions differ: "
            f"{X_train.shape[1]} != {X_val.shape[1]}"
        )

    model = FixedMLP(input_dim=X_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    if config.pos_weight is None:
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.as_tensor(float(config.pos_weight), dtype=torch.float32)
        )
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    train_loader = DataLoader(
        _tensor_dataset(X_train, y_train),
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )

    best_epoch = -1
    best_validation_auc = float("-inf")
    best_state = _copy_state_dict(model)
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    for epoch in range(config.max_epochs):
        model.train()
        epoch_losses = []
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu().item()))

        p_val = predict_mlp_probability(model, X_val)
        val_auc = safe_auc(y_val.astype(int), p_val)
        mean_train_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        history.append(
            {
                "epoch": epoch,
                "train_loss": mean_train_loss,
                "val_auroc": val_auc,
            }
        )

        improved = np.isnan(best_validation_auc)
        if not np.isnan(val_auc):
            improved = val_auc > best_validation_auc
        if improved:
            best_epoch = epoch
            best_validation_auc = float(val_auc)
            best_state = _copy_state_dict(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    model.load_state_dict(best_state)
    return MLPTrainingResult(
        model=model,
        config=config,
        best_epoch=best_epoch,
        best_validation_auc=float(best_validation_auc),
        history=history,
    )
