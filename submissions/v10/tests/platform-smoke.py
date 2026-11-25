"""Replay two SDK rounds for one task using a local stub and the staged code."""

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from contest_harness.round import Round
from contest_submission import TASKS_BY_DATASET, backend, train


class Host:
    def __init__(self, frame, history, model_api):
        self.frame = frame
        self.history = history
        self.model_api = model_api
        self.reply = frame
        self.calls = 0
        self.candidate = {}
        self.record = None

    def readline(self):
        reply, self.reply = self.reply, None
        if reply is None:
            raise RuntimeError("unexpected SDK read")
        return json.dumps(reply) + "\n"

    def flush(self):
        pass

    def write(self, raw):
        frame = json.loads(raw)
        kind = frame["type"]
        if kind == "round_complete":
            self.record = frame["record"]
            self.reply = {"type": "round_ack", "accepted": True}
            return
        if kind == "history_request":
            response = {"type": "history_response", "records": self.history}
        elif kind == "candidate_request":
            assert frame["parent_checkpoint_sha256"] == self.frame["parent_checkpoint_sha256"]
            assert frame["artifact"]["checkpoint_paths"] == ["checkpoint.npz"]
            assert frame["artifact"]["code_paths"] == ["training_recipe.py"]
            self.candidate = {item["path"]: base64.b64decode(item["data_base64"], validate=True)
                              for item in frame["files"]}
            assert sum(map(len, self.candidate.values())) <= 64 * 1024 ** 2
            response = {"type": "candidate_response", "artifact_id": "candidate-" + str(self.frame["round_index"]),
                        "summary": {"fixture": "offline; no platform metrics"}}
        elif kind == "model_request":
            self.calls += 1
            if self.calls == 1:
                assert frame["tools"][0]["function"]["name"] == "read_training_recipe"
                message = self.tool_call("read_training_recipe", {})
            elif self.calls == 2:
                observed = json.loads(frame["messages"][-1]["content"])["code"]
                assert "TRAIN = False" in observed
                message = self.tool_call("write_training_recipe", {"train": True, "learning_rate": 0.0003})
            else:
                assert self.candidate
                message = {"content": "accept"}
            response = {"type": "model_response", "call_id": f"offline-{self.frame['round_index']}-{self.calls}",
                        "response": {"choices": [{"message": message}]}}
        else:
            raise RuntimeError(f"unknown SDK frame {kind}")
        self.reply = {**response, "id": frame["id"]}

    def tool_call(self, name, arguments):
        return {"content": None, "tool_calls": [{"id": f"tool-{self.calls}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def run_round(key, index, package, harness, parent, parent_id, work, history):
    _, task, _ = TASKS_BY_DATASET[key]
    model_api = backend(key)[0]
    parent_hash = model_api.checkpoint_digest(parent)
    manifest = {"artifact_id": parent_id, "artifact": {"checkpoint_paths": ["checkpoint.npz"], "code_paths": []},
                "files": [{"path": "checkpoint.npz", "sha256": parent_hash, "size_bytes": parent.stat().st_size}]}
    start = {"type": "start", "protocol": "contest.harness.workspace.v2", "prompt": "Offline smoke test",
             "prompt_version": "offline", "dataset_key": key, "round_index": index,
             "task_contract": {"task": task, "public_projection": {
                 "train_path": str(package / "public/train.jsonl"),
                 "validation_path": str(package / "public/validation.jsonl"),
             }}, "model_name": "offline-stub", "max_output_tokens": 512,
             "parent_checkpoint_sha256": parent_hash, "parent_artifact": manifest, "artifacts": [manifest]}
    host = Host(start, history, model_api)
    rnd = Round.start(host, host)
    rnd.parent.root = parent.parent
    train(rnd)
    assert host.record and host.calls == 3 and len(host.record["model_call_ids"]) == 3
    assert host.record["history_ids"] == [record["id"] for record in history]
    result = work / f"round-{index}"
    result.mkdir()
    for name, data in host.candidate.items():
        (result / name).write_bytes(data)
    checkpoint = result / "checkpoint.npz"
    report = json.loads((result / "training.json").read_text(encoding="utf-8"))
    assert report["parent_checkpoint_sha256"] == parent_hash == model_api.checkpoint_digest(parent)
    assert report["checkpoint_sha256"] == model_api.checkpoint_digest(checkpoint)
    assert report["final_steps"] > report["initial_steps"]
    with (package / "public/validation.jsonl").open(encoding="utf-8") as handle:
        inputs = json.loads(next(handle))["inputs"]
    completed = subprocess.run(
        [sys.executable, str(harness), "predict"], check=True, capture_output=True, text=True,
        input=json.dumps({"task": task, "inputs": inputs}) + "\n",
        env={**os.environ, "CONTEST_ARTIFACT_PATH": str(checkpoint), "CONTEST_DATASET_KEY": key},
    )
    prediction = json.loads(completed.stdout)["outputs"]
    assert len(prediction) == 6 if task == "classification" else prediction["value"] >= 0
    selected = host.record["selected_artifact_id"]
    print(f"{key} round={index} {report['initial_steps']}->{report['final_steps']} "
          f"artifact={checkpoint.stat().st_size} bytes decision={selected} prediction=ok", flush=True)
    return checkpoint if selected != parent_id else parent, selected, {"id": f"{key}-{index}", **host.record}


if __name__ == "__main__":
    dataset, build_path, baseline_path = sys.argv[1:]
    harness_path = Path(build_path).resolve() / "app/harness.py"
    baseline = Path(baseline_path).resolve() / TASKS_BY_DATASET[dataset][0]
    declaration = subprocess.check_output([sys.executable, str(harness_path), "describe"], text=True)
    assert json.loads(declaration)["tasks"] == ["classification", "regression"]
    with TemporaryDirectory() as directory:
        work_path = Path(directory)
        os.environ["CONTEST_WORK"] = str(work_path)
        selected_path, selected_id, record = run_round(
            dataset, 1, baseline, harness_path, baseline / "checkpoint.npz", "baseline", work_path, [],
        )
        run_round(dataset, 2, baseline, harness_path, selected_path, selected_id, work_path, [record])
