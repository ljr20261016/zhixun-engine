"""Exercise the actual harness.py train process and platform-style /previous mount."""

import hashlib
import json
import os
from pathlib import Path
import runpy
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

from contest_submission import TASKS_BY_DATASET, backend, digest_hex


OFFICIAL_PACKAGES = {"A": "cpu-a-guide-20261110-v1", "B": "cpu-b-rul-20261110-v1",
                     "C": "cpu-c-guide-20261110-v1"}
ReplayingHost = runpy.run_path(str(Path(__file__).with_name("model_stub.py")))["ReplayingHost"]


def parent_manifest(parent, artifact_id):
    directory = parent.parent
    declared = ["checkpoint.npz"]
    code_paths = ["training_recipe.py"] if (directory / "training_recipe.py").is_file() else []
    declared.extend(code_paths)
    files = []
    for name in declared:
        source = directory / name
        copyfile(source, Path("/previous") / name)
        files.append({"path": name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "size_bytes": source.stat().st_size})
    return {"artifact_id": artifact_id,
            "artifact": {"checkpoint_paths": ["checkpoint.npz"], "code_paths": code_paths},
            "files": files}


def execute_round(harness, start, history, key, work):
    host = ReplayingHost(start, history, backend(key)[0])
    stderr_path = work / f"stderr-{key}-{start['round_index']}.txt"
    with stderr_path.open("w+", encoding="utf-8") as error_log:
        with subprocess.Popen([sys.executable, str(harness), "train"], text=True, encoding="utf-8",
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error_log) as proc:
            proc.stdin.write(json.dumps(start) + "\n")
            proc.stdin.flush()
            for line in proc.stdout:
                frame = json.loads(line)
                if frame.get("type") == "round_failed":
                    break
                host.write(line)
                proc.stdin.write(host.readline())
                proc.stdin.flush()
                if frame.get("type") == "round_complete":
                    break
            proc.stdin.close()
            status = proc.wait(timeout=60)
        if status != 0:
            error_log.seek(0)
            raise RuntimeError(error_log.read())
    assert host.record is not None
    return host


def replay(key, baseline, harness, work):
    _, task, _ = TASKS_BY_DATASET[key]
    package = baseline / OFFICIAL_PACKAGES[key]
    parent = package / "checkpoint.npz"
    parent_id = "baseline"
    history = []
    skipped = 0
    for index in range(1, 11):
        manifest = parent_manifest(parent, parent_id)
        parent_hash = manifest["files"][0]["sha256"]
        if index % 2 == 0:
            parent_hash = "sha256:" + parent_hash
            manifest["files"][0]["sha256"] = parent_hash
        projection = {"train_path": str(package / "public/train.jsonl"),
                      "validation_path": str(package / "public/validation.jsonl")}
        if key == "B" and index == 10:
            changed = work / "validation-reordered.jsonl"
            lines = Path(projection["validation_path"]).read_text(encoding="utf-8").splitlines()
            changed.write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")
            projection["validation_path"] = str(changed)
        frame = {"type": "start", "protocol": "contest.harness.workspace.v2", "prompt": "Offline CLI replay",
                 "prompt_version": "offline", "dataset_key": key, "round_index": index,
                 "task_contract": {"task": task, "public_projection": projection},
                 "model_name": "offline-stub", "max_output_tokens": 512,
                 "parent_checkpoint_sha256": parent_hash, "parent_artifact": manifest,
                 "artifacts": [manifest]}
        host = execute_round(harness, frame, history, key, work)
        record = host.record
        config = record["configuration"]
        assert record["history_ids"] == [item["id"] for item in history]
        assert len(record["model_call_ids"]) == host.calls
        if host.candidate:
            result = work / f"{key}-{index}"
            result.mkdir()
            for name, contents in host.candidate.items():
                (result / name).write_bytes(contents)
            report = json.loads((result / "training.json").read_text(encoding="utf-8"))
            checkpoint = result / "checkpoint.npz"
            assert digest_hex(report["parent_checkpoint_sha256"]) == digest_hex(parent_hash)
            assert report["checkpoint_sha256"] == backend(key)[0].checkpoint_digest(checkpoint)
            assert report["final_steps"] > report["initial_steps"]
            if key == "B":
                assert config["label_provenance"]["status"] == "draft"
            if record["selected_artifact_id"] != parent_id:
                parent = checkpoint
                parent_id = record["selected_artifact_id"]
        else:
            assert config["epochs"] == 0 or config["gate_passed"] is False
            assert record["selected_artifact_id"] == parent_id
            skipped += 1
        assert "drift" in config and "drift_change" in config
        assert len(config["planning_failure_details"])==len(config["planning_errors"])
        for detail in config["planning_failure_details"]:
            assert detail["error_type"] and "finish_reason" in detail
        if index>1:
            assert config["drift_change"]["validation"] is not None
        history.append({"id": f"{key}-{index}", "round_index": index, **record})
        print(key, index, "trained" if host.candidate else "kept locally",
              "metric", config.get("candidate_metric", config["parent_metric"]),
              "selected", parent_id, "calls", host.calls, flush=True)
    if os.getenv("REPLAY_RESULTS"):
        target=Path(os.environ["REPLAY_RESULTS"])/f"{key}.json"
        target.write_text(json.dumps(history,ensure_ascii=False,indent=2))
    if key == "B":
        assert sum(len(r["configuration"]["planning_errors"])==3 for r in history)==6
    with (package / "public/validation.jsonl").open(encoding="utf-8") as handle:
        inputs = json.loads(next(handle))["inputs"]
    completed = subprocess.run([sys.executable, str(harness), "predict"], check=True,
                               input=json.dumps({"task": task, "inputs": inputs}) + "\n",
                               capture_output=True, text=True,
                               env={**os.environ, "CONTEST_ARTIFACT_PATH": str(parent),
                                    "CONTEST_DATASET_KEY": key})
    prediction = json.loads(completed.stdout)["outputs"]
    assert len(prediction) == 6 if task == "classification" else prediction["value"] >= 0
    print(f"{key}: actual CLI ten rounds and one prediction OK", flush=True)
    if key == "B":
        frame["parent_artifact"] = parent_manifest(parent, parent_id)
        frame["parent_checkpoint_sha256"] = "0" * 64
        frame["artifacts"] = [frame["parent_artifact"]]
        failed = subprocess.run([sys.executable, str(harness), "train"], text=True, capture_output=True,
                                input=json.dumps(frame) + "\n", timeout=30)
        assert failed.returncode != 0 and "parent checkpoint does not match" in failed.stderr
        assert json.loads(failed.stdout)["type"] == "round_failed"
        frame["parent_checkpoint_sha256"] = frame["parent_artifact"]["files"][0]["sha256"]
        frame["parent_artifact"]["files"][0]["sha256"] = "0" * 64
        failed = subprocess.run([sys.executable, str(harness), "train"], text=True, capture_output=True,
                                input=json.dumps(frame) + "\n", timeout=30)
        assert failed.returncode != 0
        assert json.loads(failed.stdout) == {"type": "round_failed", "error": "PARENT_DIGEST_MISMATCH"}
        frame["parent_artifact"]["files"][0]["sha256"] = frame["parent_checkpoint_sha256"]
        frame["parent_artifact"]["artifact"]["checkpoint_paths"] = ["undeclared.npz"]
        failed = subprocess.run([sys.executable, str(harness), "train"], text=True, capture_output=True,
                                input=json.dumps(frame) + "\n", timeout=30)
        assert failed.returncode != 0 and "checkpoint.npz is not declared" in failed.stderr
        assert json.loads(failed.stdout)["type"] == "round_failed"
        print("B: wrong parent digest, wrong file digest and undeclared checkpoint rejected", flush=True)


if __name__ == "__main__":
    key, app_path, baseline_path = sys.argv[1:]
    with TemporaryDirectory() as directory:
        work = Path(directory)
        os.environ["CONTEST_WORK"] = str(work)
        replay(key, Path(baseline_path), Path(app_path) / "harness.py", work)

