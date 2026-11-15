"""Predict with the baseline-compatible JSON output format."""

from .preprocess import feature_matrix


def predict_model(model, data):
    """Return one output dictionary per input sample."""
    prediction = model.predict(feature_matrix(model, data))
    if model.meta["task"] == "regression":
        return [{"outputs": {"value": float(value)}} for value in prediction]
    names = model.meta["classes"]
    return [
        {"outputs": [{"label": name, "score": float(score)} for name, score in zip(names, row)]}
        for row in prediction
    ]
