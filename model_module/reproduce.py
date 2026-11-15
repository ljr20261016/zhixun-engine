"""Reproduce the bundled baselines and run validation-only model selection."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from zipfile import ZipFile

import numpy as np

from .data_loader import load_data, load_gas_batch
from .evaluate import evaluate_model
from .model_utils import checkpoint_digest, configure_baseline, load_model
from .predict import predict_model
from .preprocess import preprocess
from .train import train_model

PACKAGES = {
    "gas": ("A", "cpu-a-guide-20261110-v1", "7a992b92d92c807869c3eccf25b3bf82dcdeba9174e161d6e8b61d82c3ec8851"),
    "bearing": ("B", "cpu-b-rul-20261110-v1", "68db6a72c29bac11a4f86e97d9c1f524d35695464fd5f3f6d131f1431bc69d68"),
    "cmapss": ("C", "cpu-c-guide-20261110-v1", "6cb8784e2cab7ee93453e756abf54c168721c667ca0c2c1327f5faae96e4211f"),
}
GAS_SPLIT = "Package public: Batch 1 train / Batch 2 validation"
SPLITS = {"gas": GAS_SPLIT, "bearing": "Package public: bearing-disjoint",
          "cmapss": "Package public: engine-disjoint FD001–FD004"}
PRIMARY = {"gas": "macro_f1", "bearing": "rmse", "cmapss": "rmse"}
UNIT = {"gas": "fraction", "bearing": "minutes", "cmapss": "cycles"}
FIELDS = ("task", "experiment", "model_version", "split", "batch", "unit", "sample_count",
          "macro_f1", "accuracy", "rmse", "mae", "attempt", "rounds_used", "epochs",
          "initial_steps", "final_steps", "learning_rate", "batch_size", "training_seconds",
          "base_checkpoint_sha256", "checkpoint_sha256", "checkpoint", "status", "failure_reason")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def audit_split(task, model, path):
    data = load_data(path, model)
    groups = Counter()
    subsets = Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            meta = json.loads(line)["meta"]
            if task == "gas":
                group = str(meta["source_batch"])
            elif task == "bearing":
                group = meta["bearing"]
            else:
                subset = meta["source_subset"]
                group = f"{subset}/{meta['unit']}"
                subsets[subset] += 1
            groups[group] += 1
    y = data["y"]
    target = (dict(zip(model.meta["classes"], np.bincount(y, minlength=len(model.meta["classes"])).tolist()))
              if task == "gas" else {"min": float(y.min()), "median": float(np.median(y)), "max": float(y.max())})
    normalized = preprocess(model, data)
    report = {
        "rows": len(y), "feature_count": data["x"].shape[1], "feature_dtype": str(data["x"].dtype),
        "target_dtype": str(y.dtype), "target_summary": target, "unit": UNIT[task],
        "nonfinite_features": int((~np.isfinite(data["x"])).sum()),
        "nonfinite_targets": int((~np.isfinite(y)).sum()),
        "constant_columns": int((np.ptp(data["x"], axis=0) == 0).sum()),
        "features_at_clip_boundary": int((np.abs(normalized) == 10).sum()),
        "group_count": len(groups), "group_rows": dict(sorted(groups.items())),
        "subset_rows": dict(sorted(subsets.items())), "sha256": data["sha256"],
    }
    return data, report


def _row(task, experiment, version, split, samples, metrics, **extra):
    return {"task": task, "experiment": experiment, "model_version": version,
            "split": split, "unit": UNIT[task], "sample_count": samples, "status": "success", **metrics, **extra}


def _relative(path, root):
    return Path(path).resolve().relative_to(root.resolve()).as_posix()


def _extract(packages, output):
    roots = {}
    for task, (profile, name, digest) in PACKAGES.items():
        source = packages / (name + ".zip")
        if sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Package SHA-256 differs from the verified version: {source.name}")
        pack = output / "packages" / profile
        with ZipFile(source) as archive:
            archive.extractall(pack)
        roots[task] = pack
    return roots


def _reproduce(task, pack, output, rows):
    profile, _, _ = PACKAGES[task]
    checkpoint = pack / "checkpoint.npz"
    report = json.loads((pack / "training.json").read_text(encoding="utf-8"))
    expected = report["validation_after"]
    if checkpoint_digest(checkpoint) != report["checkpoint_sha256"]:
        raise ValueError(f"{task}: bundled checkpoint disagrees with the package report")
    original = load_model(checkpoint)
    validation_path = pack / "public/validation.jsonl"
    validation, audit_val = audit_split(task, original, validation_path)
    train, audit_train = audit_split(task, original, pack / "public/train.jsonl")
    for split, data in (("train", train), ("validation", validation)):
        if data["sha256"] != report[f"{split}_sha256"]:
            raise ValueError(f"{task}: {split} SHA-256 mismatch")
    if set(train["ids"]) & set(validation["ids"]) or set(audit_train["group_rows"]) & set(audit_val["group_rows"]):
        raise ValueError(f"{task}: training/validation overlap")
    reconstructed = (output / "reproduced" / profile).resolve()
    subprocess.run(
        [sys.executable, "-m", "baselines.train", "--profile", profile, "--train", "public/train.jsonl",
         "--validation", "public/validation.jsonl", "--output", str(reconstructed), "--stage-id", "baseline-reproduction"],
        cwd=pack, check=True, stdout=subprocess.DEVNULL,
    )
    rebuilt = json.loads((reconstructed / "training.json").read_text(encoding="utf-8"))
    rebuilt_checkpoint = reconstructed / "checkpoint.npz"
    verified = evaluate_model(original, validation)
    observed = evaluate_model(load_model(rebuilt_checkpoint), validation)
    for result in (verified, observed, rebuilt["validation_after"]):
        for metric, reference in expected.items():
            np.testing.assert_allclose(result[metric], reference, rtol=0, atol=1e-10)
    for label, version, metrics, path in (
        ("package_reference", f"{profile}-package-report", expected, checkpoint),
        ("baseline_checkpoint_eval", f"{profile}-supplied-v1", verified, checkpoint),
        ("baseline_reproduction", f"{profile}-reproduced-v1", observed, rebuilt_checkpoint),
    ):
        extras = {"checkpoint_sha256": checkpoint_digest(path), "checkpoint": _relative(path, output)}
        if label == "baseline_reproduction":
            extras.update(epochs=rebuilt["final_epochs"], initial_steps=0, final_steps=rebuilt["final_steps"],
                          learning_rate=rebuilt["learning_rate"], batch_size=rebuilt["batch_size"],
                          training_seconds=rebuilt["training_seconds"], rounds_used=0)
        rows.append(_row(task, label, version, SPLITS[task], len(validation["y"]), metrics, **extras))
    with validation_path.open(encoding="utf-8") as stream:
        raw_example = json.loads(next(stream))["inputs"]
    demo = predict_model(original, raw_example)[0]
    return {"profile": profile, "package_id": PACKAGES[task][1], "parameter_count": report["parameter_count"],
            "official_scoring_ready": report["official_scoring_ready"], "package_environment": {
                "python": report["python_version"], "numpy": report["numpy_version"], "cpu": report["machine"]},
            "reference": expected, "supplied_evaluation": verified, "reproduced": observed,
            "difference": {metric: observed[metric] - value for metric, value in expected.items()},
            "supplied_checkpoint_sha256": report["checkpoint_sha256"],
            "reproduced_checkpoint_sha256": rebuilt["checkpoint_sha256"],
            "reproduction_seconds": rebuilt["training_seconds"], "prediction_example": demo,
            "train": audit_train, "validation": audit_val}


def _trials(task, pack, root, rows):
    validation_path = pack / "public/validation.jsonl"
    learning_rates = (0.0003, 0.001, 0.003, 0.01) if task == "gas" else (0.0003,)
    outcomes = []
    for rate in learning_rates:
        config = {"eval_data": validation_path, "run_dir": root / "attempts", "split": SPLITS[task],
                  "batch": "1" if task == "gas" else "public/train", "round_limit": 10,
                  "epochs": 3 if task == "gas" else 1, "learning_rate": rate}
        outcome = train_model(task, pack / "public/train.jsonl", config, pack / "checkpoint.npz")
        outcomes.append(outcome)
        rows.append(_row(
            task, "continuation", outcome["model_version"], SPLITS[task], outcome["validation_rows"],
            outcome["metrics"] or {}, batch=config["batch"], attempt=outcome["attempt"],
            rounds_used=outcome["rounds_used"], status=outcome["status"], failure_reason=outcome["failure_reason"],
            epochs=config["epochs"], learning_rate=rate, batch_size=outcome["config"]["batch_size"],
            training_seconds=outcome["training_seconds"], initial_steps=outcome["initial_steps"],
            final_steps=outcome.get("final_steps"), base_checkpoint_sha256=outcome["base_checkpoint_sha256"],
            checkpoint_sha256=outcome["checkpoint_sha256"],
            checkpoint=_relative(outcome["checkpoint"], root) if outcome["checkpoint"] else None,
        ))
        print(f'{task:7s} trial {outcome["attempt"]}  lr={rate:g}  {outcome["status"]}  {outcome["metrics"]}', flush=True)
    return outcomes


def _replay(pack, uci, selected, rows, root):
    static = load_model(pack / "checkpoint.npz")
    candidate = load_model(selected["checkpoint"])
    validation = load_data(pack / "public/validation.jsonl", static)
    result = []
    for batch in range(2, 11):
        data = load_gas_batch(uci, batch)
        if batch == 2:
            np.testing.assert_array_equal(data["x"], validation["x"])
            np.testing.assert_array_equal(data["y"], validation["y"])
        split = ("Package public validation (UCI Batch 2)" if batch == 2
                 else f"UCI public historical replay / Batch {batch} (evaluation only)")
        before, after = evaluate_model(static, data), evaluate_model(candidate, data)
        result.append({"batch": batch, "rows": len(data["y"]), "static": before, "continued": after})
        for label, version, metrics, checkpoint in (
            ("static_replay", "A-supplied-v1", before, pack / "checkpoint.npz"),
            ("continued_replay", selected["model_version"], after, selected["checkpoint"]),
        ):
            rows.append(_row("gas", label, version, split, len(data["y"]), metrics, batch=batch,
                             checkpoint_sha256=checkpoint_digest(checkpoint), checkpoint=_relative(checkpoint, root)))
    return result


def _plot(replay, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    batches = [row["batch"] for row in replay]
    fig, ax = plt.subplots(figsize=(10.5, 5.2), layout="constrained")
    ax.axvspan(1.76, 2.24, color="#e0e7ff", zorder=0)
    ax.plot(batches, [row["static"]["macro_f1"] for row in replay], "o-", linewidth=2.3,
            color="#495773", label="Supplied V1 (static)")
    ax.plot(batches, [row["continued"]["macro_f1"] for row in replay], "s-", linewidth=2.3,
            color="#087c67", label="Selected checkpoint continuation")
    ax.set(xlim=(1.72, 10.27), ylim=(0, 1), xticks=batches, xlabel="UCI time batch", ylabel="Macro-F1")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False)
    ax.set_title("Gas sensor drift | Static V1 vs. continuation", loc="left", fontweight="bold", pad=16)
    ax.text(0, -.19, "Batch 1: training only. Shaded Batch 2: package validation and model selection. "
            "Batches 3–10: public historical replay.", transform=ax.transAxes, color="#495773", fontsize=9)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def run(package_dir, uci_zip, root):
    root.mkdir(parents=True, exist_ok=False)
    packages = _extract(package_dir, root)
    configure_baseline(packages["gas"])
    rows = []
    summary = {"environment": {"python": platform.python_version(), "numpy": np.__version__,
                                "system": platform.system(), "machine": platform.machine()},
               "baseline": {}, "continuation": {}}
    print(f'Python {platform.python_version()} | NumPy {np.__version__} | CPU | bundled public splits', flush=True)
    for task, pack in packages.items():
        report = _reproduce(task, pack, root, rows)
        summary["baseline"][task] = report
        print(f'{task:7s} reproduced {report["reproduced"]}  |  parameters={report["parameter_count"]}', flush=True)
    for task, pack in packages.items():
        summary["continuation"][task] = _trials(task, pack, root, rows)
    gas = [trial for trial in summary["continuation"]["gas"] if trial["status"] == "success"]
    if gas:
        selected = max(gas, key=lambda item: (item["metrics"][PRIMARY["gas"]], -item["attempt"]))
        replay = _replay(packages["gas"], uci_zip, selected, rows, root)
        summary.update(replay=replay, selected_gas_attempt=selected["attempt"])
        _plot(replay, root / "gas_replay.png")
        print(f'Selected gas trial {selected["attempt"]} on Batch 2; evaluated Batches 3–10 without refitting.', flush=True)
    for attempts in summary["continuation"].values():
        for trial in attempts:
            for key in ("checkpoint", "base_checkpoint"):
                if trial[key] is not None:
                    trial[key] = _relative(trial[key], root)
    with (root / "results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / "summary.json", summary)
    print(f"Saved results.csv and summary.json in {root.name}", flush=True)
    if any(item["status"] != "success" for attempts in summary["continuation"].values() for item in attempts):
        raise RuntimeError("One or more trials failed; see results.csv and the attempt logs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--uci-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="A new experiment directory")
    args = parser.parse_args()
    run(args.package_dir, args.uci_zip, args.output)


if __name__ == "__main__":
    main()
