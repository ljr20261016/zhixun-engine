"""Continue training from a required baseline or candidate checkpoint."""

import json
import math
from pathlib import Path
from time import perf_counter

from .data_loader import load_data, task_config
from .evaluate import evaluate_model
from .model_utils import checkpoint_digest, load_model, save_model


def _parameters(config, defaults):
    params = {key: config.get(key, defaults[key]) for key in ("learning_rate", "epochs", "batch_size", "round_limit")}
    rate = params["learning_rate"]
    if type(rate) not in (int, float) or not math.isfinite(rate) or not 1e-6 <= rate <= 0.05:
        raise ValueError("learning_rate must be in [0.000001, 0.05]")
    for key, limit in (("epochs", 100), ("batch_size", 4096), ("round_limit", 10)):
        if type(params[key]) is not int or not 1 <= params[key] <= limit:
            raise ValueError(f"{key} must be an integer in [1, {limit}]")
    return params


def _reserve_attempt(root, limit):
    root.mkdir(parents=True, exist_ok=True)
    for number in range(1, limit + 1):
        path = root / f"attempt-{number:02d}"
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return number, path
    raise ValueError(f"Local trial budget exhausted ({limit} attempts)")


def train_model(task, train_data, config, checkpoint):
    """Resume native training; return a JSON-compatible run record.

    train_data and config["eval_data"] are labeled JSONL paths. The caller
    supplies the authorized training split and a ledger directory per experiment.
    """
    defaults = task_config(task)
    config = dict(config)
    params = _parameters(config, defaults)
    unknown = config.keys() - params.keys() - {"eval_data", "run_dir", "split", "batch"}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    if not checkpoint or not config.get("eval_data") or not config.get("run_dir"):
        raise ValueError("checkpoint, eval_data and run_dir are required")
    split = config.get("split", "caller-supplied validation")
    batch = config.get("batch", "")
    if not isinstance(split, str) or not split.strip() or type(batch) not in (str, int):
        raise ValueError("split must be a nonempty string and batch must be a string or integer")

    model = load_model(checkpoint)
    if (model.meta["profile"], model.meta["task"]) != (defaults["profile"], defaults["task"]):
        raise ValueError("Checkpoint profile does not match task")
    if task == "bearing" and model.meta.get("target_unit") != "minutes":
        raise ValueError("Bearing RUL requires a checkpoint using minutes")
    training = load_data(train_data, model)
    validation = load_data(config["eval_data"], model)
    if set(training["ids"]).intersection(validation["ids"]):
        raise ValueError("Training and validation IDs overlap")

    model.meta.update(learning_rate=params["learning_rate"], batch_size=params["batch_size"])
    model.validate()
    before = evaluate_model(model, validation)
    attempt, output = _reserve_attempt(Path(config["run_dir"]) / task, params["round_limit"])
    result = {
        "task": task, "profile": defaults["profile"], "attempt": attempt,
        "model_version": f"{task}-candidate-{attempt:02d}",
        "checkpoint": None, "checkpoint_sha256": None, "base_checkpoint": str(checkpoint),
        "base_checkpoint_sha256": checkpoint_digest(checkpoint), "rounds_used": attempt,
        "seed": model.meta["seed"], "config": params, "batch": batch, "split": split,
        "train_rows": len(training["ids"]), "validation_rows": len(validation["ids"]),
        "train_sha256": training["sha256"], "validation_sha256": validation["sha256"],
        "initial_epochs": model.meta["epochs"], "initial_steps": model.meta["steps"],
        "metrics_before": before, "metrics": None, "status": "failed", "failure_reason": None,
        "history": [], "training_seconds": 0.0,
    }
    started = perf_counter()
    try:
        losses = model.fit(training["x"], training["y"], params["epochs"])
        result.update(training_seconds=perf_counter() - started)
        after = evaluate_model(model, validation)
        candidate = output / "checkpoint.npz"
        save_model(model, candidate)
        result.update(
            status="success", checkpoint=str(candidate), checkpoint_sha256=checkpoint_digest(candidate),
            final_epochs=model.meta["epochs"], final_steps=model.meta["steps"], metrics=after,
            history=[{"epoch": result["initial_epochs"] + index, "loss": loss}
                     for index, loss in enumerate(losses, 1)],
        )
    except (ValueError, ArithmeticError, OSError) as error:
        result["failure_reason"] = f"{type(error).__name__}: {error}"
        result["training_seconds"] = perf_counter() - started
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result
