"""Export five truthful offline experiment runs for SwanLab 0.10.5."""
from pathlib import Path
import json,os
import swanlab

root=Path(__file__).resolve().parent
records=root/"evidence"
logdir=root/"swanlog-complete"
logdir.mkdir(exist_ok=True)
project="zhixun-engine"
workspace="jingshui-ycq"
tag="local-offline-public-replay"
digest=json.loads((records/"image-source-manifest.json").read_text())["image_sha256"]
def init(name,kind,extra):
    return swanlab.init(project=project,workspace=workspace,name=name,mode="offline",logdir=str(logdir),
        description="本地离线公开数据回放，模拟模型回复；非平台或隐藏集成绩。v10 保持 v9 训练策略。",
        tags=["v10","offline","public-data","mock-model"],config={"kind":kind,"provenance":tag,
        "platform_score":False,"model_response":"offline simulated host","image_sha256":digest,**extra})

for key in "ABC":
    rows=json.loads((records/f"replay-{key}.json").read_text())
    metric="macro_f1" if key=="A" else "rmse"
    init(f"v10-offline-replay-{key}","fixed_public_replay",{
      "dataset":key,"rounds":10,"metric":metric,
      "recipe_sequence":[r["configuration"]["recipe_id"] for r in rows],
      "gate_reasons":[r["configuration"].get("gate_reason","keep") for r in rows],
      "planning_errors":[r["configuration"]["planning_failure_details"] for r in rows]})
    try:
      for r in rows:
        c=r["configuration"];vals={"public/parent":float(c["parent_metric"]),
          "public/selected":float(c["candidate_metric"] if c["accepted"] else c["parent_metric"]),
          "decision/accepted":int(c["accepted"]),"decision/submitted":int(c["submitted"]),
          "planning/failures":len(c["planning_errors"]),"resource/round_seconds":c["round_seconds"],
          "resource/training_seconds":c.get("training_seconds",0),"drift/ks":c["drift"]["drift_score"],
          "drift/changed_fraction":c["drift"]["changed_fraction"]}
        if "candidate_metric" in c:vals["public/candidate"]=c["candidate_metric"]
        if key=="C":
          vals["public/parent_log_tail"]=c["parent_metrics"]["log_tail"]
          if "candidate_metrics" in c:vals["public/candidate_log_tail"]=c["candidate_metrics"]["log_tail"]
        if key=="A":
          vals["public/parent_acetaldehyde_f1"]=c["parent_diagnosis"]["classes"]["Acetaldehyde"]["f1"]
          if "candidate_diagnosis" in c:vals["public/candidate_acetaldehyde_f1"]=c["candidate_diagnosis"]["classes"]["Acetaldehyde"]["f1"]
        swanlab.log(vals,step=r["round_index"])
    finally:swanlab.finish()
for scenario in (1,2):
    runs={key:json.loads((records/f"stress-{scenario}-{key}.json").read_text()) for key in "ABC"}
    init(f"v10-offline-stress-{scenario}","synthetic_public_validation_stress",{"scenario":scenario,"rounds":10,"reference":"v8 recipe-only offline reference","candidate":"v9-equivalent v10"})
    try:
      for n in range(1,11):
        vals={}
        for key,rows in runs.items():
          for r in rows:
            if r["round"]!=n:continue
            policy="v8_reference" if r["policy"]=="v8_reference" else "v10"
            prefix=key+"/"+policy
            vals[prefix+"/selected_metric"]=r["metric"]
            vals[prefix+"/relative_improvement"]=r["relative_to_initial"]
            vals[prefix+"/accepted"]=int(r["accepted"])
            if key=="C":vals[prefix+"/log_tail"]=r["selected_metrics"]["log_tail"]
            if key!="A":vals[prefix+"/worst_group_rmse"]=r["selected_diagnostics"]["worst_group_rmse"]
        swanlab.log(vals,step=n)
    finally:swanlab.finish()
print("Generated five offline runs in",logdir)

