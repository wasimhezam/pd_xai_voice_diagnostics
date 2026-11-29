"""Neural network baseline wrapper for tabular voice features."""

from __future__ import annotations

from sklearn.neural_network import MLPClassifier


def build_mlp_model(seed: int) -> MLPClassifier:
    """Return a regularized two-hidden-layer MLP classifier."""
    return MLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=400,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=seed,
    )
