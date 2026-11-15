"""Read platform JSONL and public Gas Sensor replay batches."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .model_utils import backend


def task_config(task):
    if task not in ("gas", "bearing", "cmapss"):
        raise ValueError(f"Unknown task {task!r}")
    path = Path(__file__).with_name("configs") / f"{task}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_data(path, model):
    return backend().data.read_dataset(path, model.meta["task"], model.meta["classes"], model.meta["paths"])


def load_gas_batch(path, batch):
    """Read 128 columns and convert source class IDs into checkpoint indices."""
    if batch not in range(1, 11):
        raise ValueError("Gas batch must be in 1–10")
    name = f"batch{batch}.dat"
    with ZipFile(path) as archive:
        matches = [member for member in archive.namelist() if member.rsplit("/", 1)[-1] == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one {name} in {path}, found {len(matches)}")
        lines = archive.read(matches[0]).splitlines()
    rows = [line.split() for line in lines if line.strip()]
    X = np.empty((len(rows), 128), dtype=np.float64)
    y = np.empty(len(rows), dtype=np.int64)
    for row, tokens in enumerate(rows):
        y[row] = int(tokens[0]) - 1
        features = {int(key): float(value) for key, value in (token.split(b":", 1) for token in tokens[1:])}
        if len(tokens) != 129 or set(features) != set(range(1, 129)):
            raise ValueError(f"Invalid feature IDs in Batch {batch}, row {row + 1}")
        X[row] = [features[key] for key in range(1, 129)]
    if len(X) == 0 or not np.isin(y, np.arange(6)).all() or not np.isfinite(X).all():
        raise ValueError(f"Empty batch or invalid data in Batch {batch}")
    return {"x": X, "y": y}
