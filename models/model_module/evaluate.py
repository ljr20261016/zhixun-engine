"""Metrics matching the supplied baseline evaluation."""

from os import PathLike

import numpy as np

from .data_loader import load_data
from .preprocess import feature_matrix


def evaluate_model(model, eval_data):
    """Evaluate a labeled JSONL path or ordered arrays x and y."""
    if isinstance(eval_data, (str, PathLike)):
        eval_data = load_data(eval_data, model)
    expected = np.asarray(eval_data["y"])
    X = feature_matrix(model, eval_data)
    if expected.shape != (len(X),) or expected.dtype.kind not in "fiu" or not np.isfinite(expected).all():
        raise ValueError("Expected one finite numerical target per sample")
    prediction = model.predict(X)
    if model.meta["task"] == "regression":
        if (expected < 0).any():
            raise ValueError("RUL targets must be nonnegative")
        error = prediction - expected
        return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error)))}
    if not np.isin(expected, np.arange(len(model.meta["classes"]))).all():
        raise ValueError("Unknown class index for this checkpoint")
    predicted = prediction.argmax(axis=1)
    f1 = []
    for label in np.union1d(expected, predicted):
        true = expected == label
        pred = predicted == label
        f1.append(2 * np.sum(true & pred) / (np.sum(true) + np.sum(pred)))
    return {"macro_f1": float(np.mean(f1)), "accuracy": float(np.mean(expected == predicted))}
