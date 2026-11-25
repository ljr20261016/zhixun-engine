"""Validate ten-round execution and rejection reuse with real public data."""

import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

from contest_harness.round import Round
from contest_submission import TASKS_BY_DATASET, backend, train


Host = runpy.run_path(str(Path(__file__).with_name("platform-smoke.py")))["Host"]


class ReplayingHost(Host):
    def write(self, raw):
        frame = json.loads(raw)
        if frame["type"] != "model_request":
            return super().write(raw)
        self.calls += 1
        key = self.frame["dataset_key"]
        index = self.frame["round_index"]
        if frame.get("tools"):
            offered = [tool["function"]["name"] for tool in frame["tools"]]
            if self.calls == 1 and index in (3, 6, 9):
                message = {"content": "Invalid plain text plan"}
            else:
                if self.calls > 1:
                    assert offered == ["write_training_recipe"]
                    assert all(item["role"] != "assistant" for item in frame["messages"])
                rate = .001 if key in ("A","B") else .0003
                strategy = {"A": "fine_steps", "B": ("large_batch" if index == 1 else "fine_steps"), "C": "standard"}[key]
                message = self.tool_call("write_training_recipe", {
                    "train": True, "learning_rate": rate, "strategy": strategy,
                })
        else:
            assert self.candidate
            message = {"content": "accept"}
        self.reply = {"type": "model_response", "id": frame["id"],
                      "call_id": f"offline-{index}-{self.calls}",
                      "response": {"choices": [{"message": message}]}}


def replay(key, baseline, harness, work):
    _, task, metric = TASKS_BY_DATASET[key]
    package = baseline / TASKS_BY_DATASET[key][0]
    model_api = backend(key)[0]
    parent = package / "checkpoint.npz"
    parent_id = "baseline"
    history = []
    skipped = 0
    for index in range(1, 11):
        parent_hash = model_api.checkpoint_digest(parent)
        manifest = {"artifact_id": parent_id, "artifact": {
            "checkpoint_paths": ["checkpoint.npz"], "code_paths": []},
            "files": [{"path": "checkpoint.npz", "sha256": parent_hash,
                       "size_bytes": parent.stat().st_size}]}
        projection = {"train_path": str(package / "public/train.jsonl"),
                      "validation_path": str(package / "public/validation.jsonl")}
        if key == "B" and index == 10:
            changed = work / "validation-reordered.jsonl"
            lines = Path(projection["validation_path"]).read_text(encoding="utf-8").splitlines()
            changed.write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")
            projection["validation_path"] = str(changed)
        start = {"type": "start", "protocol": "contest.harness.workspace.v2",
                 "prompt": "Offline smoke test", "prompt_version": "offline",
                 "dataset_key": key, "round_index": index,
                 "task_contract": {"task": task, "public_projection": projection},
                 "model_name": "offline-stub", "max_output_tokens": 512,
                 "parent_checkpoint_sha256": parent_hash, "parent_artifact": manifest,
                 "artifacts": [manifest]}
        host = ReplayingHost(start, history, model_api)
        rnd = Round.start(host, host)
        rnd.parent.root = parent.parent
        train(rnd)
        record = host.record
        assert record and record["history_ids"] == [item["id"] for item in history]
        assert len(record["model_call_ids"]) == host.calls
        config = record["configuration"]
        if host.candidate:
            result = work / f"{key}-{index}"
            result.mkdir()
            for name, contents in host.candidate.items():
                (result / name).write_bytes(contents)
            report = json.loads((result / "training.json").read_text(encoding="utf-8"))
            checkpoint = result / "checkpoint.npz"
            assert report["parent_checkpoint_sha256"] == parent_hash
            assert report["checkpoint_sha256"] == model_api.checkpoint_digest(checkpoint)
            assert report["final_steps"] > report["initial_steps"]
            if key == "B":
                assert config["label_provenance"]["status"] == "draft"
            if record["selected_artifact_id"] != parent_id:
                parent = checkpoint
                parent_id = record["selected_artifact_id"]
        else:
            assert key == "B" and config["epochs"] == 0 and "reused_failure" in config
            assert record["selected_artifact_id"] == parent_id
            skipped += 1
        print(key, index, "trained" if host.candidate else "skipped duplicate",
              "metric", config.get("candidate_metric", config["parent_metric"]),
              "selected", parent_id, "calls", host.calls, flush=True)
        history.append({"id": f"{key}-{index}", "round_index": index, **record})
    if key == "B":
        assert skipped == 6, skipped
        assert history[-1]["configuration"]["epochs"] == 1
    with (package / "public/validation.jsonl").open(encoding="utf-8") as handle:
        inputs = json.loads(next(handle))["inputs"]
    completed = subprocess.run([sys.executable, str(harness), "predict"], check=True,
                               input=json.dumps({"task": task, "inputs": inputs}) + "\n",
                               capture_output=True, text=True,
                               env={**os.environ, "CONTEST_ARTIFACT_PATH": str(parent),
                                    "CONTEST_DATASET_KEY": key})
    prediction = json.loads(completed.stdout)["outputs"]
    assert len(prediction) == 6 if task == "classification" else prediction["value"] >= 0
    print(f"{key}: ten rounds, prediction OK, {skipped} repeated failures skipped", flush=True)


if __name__ == "__main__":
    key, app_path, baseline_path = sys.argv[1:]
    with TemporaryDirectory() as directory:
        work = Path(directory)
        os.environ["CONTEST_WORK"] = str(work)
        replay(key, Path(baseline_path), Path(app_path) / "harness.py", work)

