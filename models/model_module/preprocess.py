"""Validate inputs against the checkpoint's feature schema."""

import numpy as np

from .model_utils import backend


def feature_matrix(model, data):
    if isinstance(data, dict):
        if "x" in data:
            if "paths" in data and data["paths"] != model.meta["paths"]:
                raise ValueError("Feature schema differs from checkpoint")
            data = data["x"]
        else:
            data = [data.get("inputs", data)]
    if isinstance(data, (list, tuple)) and len(data) and isinstance(data[0], dict):
        rows = []
        for inputs in data:
            paths, values = backend().data.flatten(inputs)
            if paths != model.meta["paths"]:
                raise ValueError("Feature schema differs from checkpoint")
            rows.append(values)
        data = rows
    X = np.asarray(data, dtype=np.float64)
    if X.ndim != 2 or not len(X) or X.shape[1] != len(model.meta["paths"]) or not np.isfinite(X).all():
        raise ValueError("Expected a nonempty finite feature matrix matching the checkpoint schema")
    return X


def preprocess(model, data):
    """Inspect features after frozen scaling and clipping."""
    return model.normalized(feature_matrix(model, data))
