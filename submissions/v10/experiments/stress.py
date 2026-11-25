"""Paired stress replay of old/new policies on changed public validation projections.
No fitting on validation rows, no hidden data, no claim of platform-score equivalence.
"""
import copy,json,re,sys,time,os
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(os.getenv("APP_DIR",str(Path(__file__).resolve().parents[1]/"app"))).resolve()))
if os.getenv("VARIANT_DIR"):sys.path.insert(0,str(Path(os.environ["VARIANT_DIR"]).resolve()))
from contest_submission import backend,TASKS_BY_DATASET
from optimization import RECIPES,training_options,training_arrays,diagnostics,safety_gate,ranked_recipes,signature,cross_round
scenario=int(sys.argv[1]) if len(sys.argv)>1 else 1
result=[]
for key,(name,task,metric) in TASKS_BY_DATASET.items():
 if os.getenv("STRESS_TASK") and key!=os.environ["STRESS_TASK"]:continue
 root=Path(os.environ["BASELINE_ROOT"])/name.replace("_","-")
 mod,d,t,_=backend(key);initial=mod.Model.load(root/"checkpoint.npz")
 tr,va=[d.read_dataset(root/f"public/{part}.jsonl", task,initial.meta["classes"],initial.meta["paths"]) for part in ("train","validation")]
 groups=None
 if key=="B":groups=np.array([re.search(r"Bearing\d+_\d+",i).group() for i in va["ids"]])
 if key=="C":groups=np.array([re.search(r"fd\d+_train_u\d+",i).group() if re.search(r"fd\d+_train_u\d+",i) else i for i in va["ids"]])
 def projection(round_no):
  # Use public validation rows only; for gas, synthesize feature drift with fixed
  # training-derived scaler, for RUL, hold out whole devices/engines.
  if key=="A":
   val={**va,"x":va["x"].copy()}
   if round_no in (4,5,6,9,10):
    direction=np.sin(np.arange(val["x"].shape[1])+round_no//3) if scenario==1 else np.repeat(np.random.default_rng(2027+round_no//3).normal(0,1,16),8)
    val["x"]+=initial.scale*direction*(.4 if round_no in (4,5,6) else .8)
   return val
  if round_no in (4,5,6):
   selected=np.unique(groups)[::2] if scenario==1 else np.unique(groups)[1::2]
  elif round_no in (9,10):
   selected=np.unique(groups)[1::2] if scenario==1 else np.unique(groups)[::2]
  else:return va
  mask=np.isin(groups,selected)
  return {**va,"x":va["x"][mask],"y":va["y"][mask],"ids":list(np.asarray(va["ids"])[mask])}
 for policy in ("v8_reference","v9"):
  parent=copy.deepcopy(initial); history=[]; last_sig=None; rejected=set(); context=None
  for number in range(1,11):
   val=projection(number)
   prediction=parent.predict(val["x"]);before=t.metrics(parent,val,prediction);diag=diagnostics(key,parent,val,prediction)
   initial_metrics=t.metrics(initial,val)
   sig=signature(parent,val["x"]); drift=cross_round(sig,last_sig);last_sig=sig
   key_context=(tuple(np.asarray(sig).ravel()),parent.meta["steps"])
   if key_context!=context:rejected=set();context=key_context
   severe=bool(drift and drift["p90"]>.3)
   if history:
    best=(max if key=="A" else min)(r["configuration"]["parent_metric"] for r in history)
    severe|=(best-before[metric]>.03 if key=="A" else before[metric]>best*1.05)
   tail=before.get("log_tail");tail_spike=bool(tail is not None and history and tail>history[-1]["configuration"]["tail"]+.4)
   if policy=="v8_reference":
    choice={"A":"a_fast","B":"b_large" if number==1 else "b_fine","C":"c_standard"}[key]
   else:
    ranks=ranked_recipes(key,number,severe,tail_spike,history)
    choice=next((x for x in ranks if x not in rejected),None)
    if len(rejected)>=3 and not severe and not tail_spike:choice=None
   accept=False;after=before;reason="keep";seconds=0.
   if choice:
    lr,scale,epochs,method=RECIPES[key][choice];c=copy.deepcopy(parent);c.meta.update(learning_rate=lr,batch_size=int(initial.meta["batch_size"]*scale))
    start=time.perf_counter();effective=training_arrays(key,method,c,tr);c.fit(effective["x"],effective["y"],epochs,**training_options(key,method,c,effective));seconds=time.perf_counter()-start
    pred=c.predict(val["x"]);after=t.metrics(c,val,pred)
    if policy=="v9":
     accept,reason=safety_gate(key,before,after,diag,diagnostics(key,c,val,pred),method)
    else:
     accept=(after[metric]>before[metric] if key=="A" else after[metric]<before[metric]) and (key!="C" or after["log_tail"]<=before["log_tail"]+.05)
     reason="v8 metric gate"
    if accept:parent=c
    else:rejected.add(choice)
   score=after[metric] if accept else before[metric]
   relative=(score-initial_metrics[metric])/max(abs(initial_metrics[metric]),1e-9) if key=="A" else (initial_metrics[metric]-score)/max(abs(initial_metrics[metric]),1e-9)
   selected_prediction=parent.predict(val["x"]);selected_metrics=t.metrics(parent,val,selected_prediction);selected_diag=diagnostics(key,parent,val,selected_prediction)
   r={"selected_metrics":selected_metrics,"selected_diagnostics":selected_diag,"task":key,"policy":policy,"round":number,"metric":score,"relative_to_initial":relative,"seconds":seconds,"recipe":choice,"accepted":accept,"reason":reason,"configuration":{"recipe_id":choice,"accepted":accept,"parent_metric":before[metric],"tail":tail}}
   result.append(r);history.append(r)
  rows=[r for r in result if r["task"]==key and r["policy"]==policy]
  print(key,policy,"mean",round(float(np.mean([r["relative_to_initial"] for r in rows])),5),"worst",round(min(r["relative_to_initial"] for r in rows),5),"final",round(rows[-1]["metric"],5),"train_s",round(sum(r["seconds"] for r in rows),4),flush=True)
  (Path(os.environ["RESULT_DIR"])/f"stress-{scenario}-{key}.json").write_text(json.dumps([r for r in result if r["task"]==key],indent=2))
