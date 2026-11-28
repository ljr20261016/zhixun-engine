"""Exercise both continuation and single-sample prediction using a local stand-in for the platform."""
import argparse
import hashlib
from io import StringIO
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import zipfile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np


def prepare(image, pack, work):
    with tarfile.open(image) as archive:
        layers = json.load(archive.extractfile("manifest.json"))[0]["Layers"]
        for name in layers:
            with tarfile.open(fileobj=archive.extractfile(name), mode="r|*") as layer:
                for member in layer:
                    path = PurePosixPath(member.name)
                    if member.isfile() and path.parts[0]=="app" and ".." not in path.parts:
                        dest = work.joinpath(*path.parts)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(layer.extractfile(member).read())
                    sdk = "usr/local/lib/python3.12/site-packages/"
                    if member.isfile() and member.name.startswith(sdk + "contest_harness/") and path.suffix == ".py" and ".." not in path.parts:
                        dest = work / "sdk" / member.name.removeprefix(sdk)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(layer.extractfile(member).read())
    if hashlib.sha256(pack.read_bytes()).hexdigest() != "68db6a72c29bac11a4f86e97d9c1f524d35695464fd5f3f6d131f1431bc69d68":
        raise ValueError("unexpected public pack")
    with zipfile.ZipFile(pack) as archive:
        for name in ("checkpoint.npz","public/train.jsonl","public/validation.jsonl"):
            dest = work/name
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(archive.read(name))


class LocalRound:
    dataset_key = "B"
    task = {"task":"regression"}
    max_output_tokens = 2048

    def __init__(self, history, parent, train, validation, candidate_dir):
        self.history = lambda: history.copy()
        self.round_index = len(history)+1
        self.data = SimpleNamespace(train_path=train,validation_path=validation)
        self.parent = SimpleNamespace(descriptor={"checkpoint_paths":["checkpoint.npz"]},
            path=lambda name: parent, artifact_id=str(parent),
            checkpoint_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
        self.candidate = candidate_dir
        self.submitted = 0
        self.call_ids = []
        self.decline = False
        self.strict = False

    def model(self, messages, **options):
        if "tools" in options:
            # Exercise the same deterministic fallback for both images.
            return SimpleNamespace(response={"choices":[{"finish_reason":"length"}]})
        return SimpleNamespace(text="keep" if self.decline else "accept")

    def _rpc(self, kind, expect, **fields):
        assert kind == "model_request" and expect == "model_response"
        self.model_limits.append(fields["max_tokens"])
        if "tools" in fields:
            choice = {"finish_reason": "length"}
        else:
            review = fields["messages"][0]["content"].startswith("Review the public validation evidence")
            choice = {"message": {"content": "Retain the parent." if review else ("keep" if self.decline else "accept")}}
        return {"call_id": f"{self.dataset_key}-{self.round_index}-{len(self.call_ids)+1}",
                "response": {"choices": [choice]}}

    def enable_sdk_checks(self):
        from threading import Lock
        from contest_harness.round import Round
        self.model = Round.model.__get__(self, LocalRound)
        self.strict = True
        self.history_ids = []
        self.model_limits = []
        self._lock = Lock()
        self._finished = False
        self._reader = StringIO('{"type":"round_ack","accepted":true}\n')
        self._writer = StringIO()

    def submit_candidate(self, directory, **kwargs):
        self.submitted += 1
        shutil.copyfile(directory/'checkpoint.npz',self.candidate)
        self.report = json.loads((directory/'training.json').read_text())
        return {"artifact_id":str(self.candidate),"summary":self.report["validation_after"]}

    def finish(self, **record):
        if self.strict:
            from contest_harness.round import Round
            Round.finish(self, **record)
            wire = json.loads(self._writer.getvalue())
            assert wire["type"] == "round_complete"
            assert wire["record"]["model_call_ids"] == self.call_ids
            assert record.get("model_call_ids", self.call_ids) == self.call_ids
        self.record = record


def run(work, out, strict=False):
    sys.path.insert(0,str(work/'app'))
    sys.path.insert(0,str(work/'sdk'))
    from contest_submission import train, predict, backend
    model_api, data_api, _, _ = backend("B")
    os.environ["CONTEST_WORK"] = str(work)
    rows=(work/'public/validation.jsonl').read_text().splitlines()
    devices=[json.loads(line)['meta']['bearing'] for line in rows]
    train_lines=(work/'public/train.jsonl').read_text().splitlines()
    shifted=work/'shifted-train.jsonl'
    shifted.write_bytes(('\n'.join(line for i,line in enumerate(train_lines)
                                   if i%2==0 and json.loads(line)['meta']['bearing']!='Bearing3_1')+'\n').encode())
    partial=work/'partial-train.jsonl'
    partial.write_bytes(('\n'.join(train_lines[::2])+'\n').encode())
    start=work/'checkpoint.npz'
    obj=model_api.Model.load(start)
    full=data_api.read_dataset(work/'public/validation.jsonl','regression',[],obj.meta['paths'])
    result={}
    for scenario in ('fixed','short_first','long_first','shift_both_first_keep','narrow_start','same_devices_expand'):
        parent=start
        history=[]
        records=[]
        for number in range(1,11):
            path=work/'view.jsonl'
            take=np.ones(len(rows),dtype=bool)
            if scenario!='fixed' and number in (4,5,6,9,10):
                take=(np.asarray(devices)=='Bearing3_4') == ((number in (4,5,6)) == (scenario=='long_first'))
            if scenario=='narrow_start':
                take = np.asarray(devices)!='Bearing3_4' if number<=3 else np.ones(len(rows),dtype=bool)
            if scenario=='same_devices_expand':
                take=np.ones(len(rows),dtype=bool)
            path.write_bytes(('\n'.join(line for line,used in zip(rows,take) if used)+'\n').encode())
            changed = ((scenario=='shift_both_first_keep' and number in (4,5,6))
                       or (scenario=='narrow_start' and number<=3))
            train_path=shifted if changed else work/'public/train.jsonl'
            if scenario=='same_devices_expand' and number<=3:
                train_path=partial
            rnd=LocalRound(history,parent,train_path,path,work/f'{scenario}-{number}.npz')
            rnd.decline = scenario=='shift_both_first_keep' and number==1
            if strict:
                rnd.enable_sdk_checks()
            t=time.perf_counter()
            for attempt in range(4):
                try:
                    train(rnd)
                    break
                except PermissionError as error:
                    # Windows can transiently lock the atomic directory rename. Retry before submission only.
                    if getattr(error, "winerror", None) != 5 or rnd.submitted or rnd.call_ids or attempt == 3:
                        raise
                    time.sleep(.3 * (1 + attempt))
            duration=time.perf_counter()-t
            cfg=rnd.record['configuration']
            parent=Path(rnd.record['selected_artifact_id'])
            selected=model_api.Model.load(parent)
            values=selected.predict(full['x'])
            ref=obj.predict(full['x'][take])
            expected=full['y'][take]
            err=float(np.sqrt(np.mean((values[take]-expected)**2)))
            # Use the Harness prediction adapter on a real individual input, with the selected checkpoint.
            os.environ['CONTEST_ARTIFACT_PATH']=str(parent)
            sample=SimpleNamespace(dataset_key='B',task='regression',inputs=json.loads(rows[0])['inputs'])
            value=predict(sample,work)['outputs']['value']
            assert np.isclose(value,values[0],rtol=1e-10) and rnd.submitted<=1
            records.append(dict(round=number,recipe=cfg['recipe_id'],accepted=cfg['accepted'],submitted=rnd.submitted,
                local_seconds=duration,parameters=selected.meta['parameter_count'],rmse=err,
                model_call_ids=rnd.call_ids, model_token_limits=getattr(rnd,"model_limits",[]),
                retention_review="retention_review" in cfg,
                mae=float(np.mean(abs(values[take]-expected))),full_rmse=float(np.sqrt(np.mean((values-full['y'])**2))),
                gain_over_static=1-err/float(np.sqrt(np.mean((ref-expected)**2))),
                group_rmse={str(g):float(np.sqrt(np.mean((values[np.asarray(devices)==g]-full['y'][np.asarray(devices)==g])**2)))
                            for g in np.unique(devices)}))
            history.append(dict(round_index=number,configuration=cfg))
        result[scenario]=records
        print(scenario,records[0]['rmse'],records[-1]['full_rmse'],min(r['gain_over_static'] for r in records),flush=True)
    out.write_text(json.dumps(result,indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('pack',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--strict-sdk',action='store_true')
    args=p.parse_args()
    with TemporaryDirectory(dir=Path.cwd()) as folder:
        work=Path(folder)
        prepare(args.image,args.pack,work)
        run(work,args.output,args.strict_sdk)
