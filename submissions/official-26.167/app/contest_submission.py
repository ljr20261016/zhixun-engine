"""Three-task continuation and prediction for Harness SDK 1.0.2."""

import hashlib
import json
import os
import time
import numpy as np
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory


TASKS = ("classification", "regression")
TASKS_BY_DATASET = {
    "A": ("cpu_a_guide_20261110_v1", "classification", "macro_f1"),
    "B": ("cpu_b_rul_20261110_v1", "regression", "rmse"),
    "C": ("cpu_c_guide_20261110_v1", "regression", "rmse"),
}
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
CHECKPOINT = "checkpoint.npz"
from optimization import RECIPES, diagnostics, signature, cross_round, safety_gate, ranked_recipes


@lru_cache(maxsize=3)
def backend(key):
    if key == "A":
        from baseline.cpu_a_guide_20261110_v1.baselines import model, data, train, predict
    elif key == "B":
        from baseline.cpu_b_rul_20261110_v1.baselines import model, data, train, predict
    elif key == "C":
        from baseline.cpu_c_guide_20261110_v1.baselines import model, data, train, predict
    else:
        raise ValueError(f"unsupported dataset: {key}")
    return model, data, train, predict


def digest_hex(value):
    if not isinstance(value, str):
        raise ValueError("checkpoint digest must be a SHA-256 string")
    digest = value.removeprefix("sha256:").lower()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("checkpoint digest must contain 64 hexadecimal characters")
    return digest


def request(rnd, messages, token_limit=1024, **options):
    return rnd.model(messages, max_tokens=min(token_limit, rnd.max_output_tokens), temperature=0, **options)


def finish_round(rnd, *, started, selected_artifact_id, hypothesis, change_summary, reason, configuration, seed):
    if not rnd.call_ids:
        review_started = time.monotonic()
        evidence = {
            "dataset": rnd.dataset_key,
            "parent_metrics": configuration["parent_metrics"],
            "candidate_metrics": configuration.get("candidate_metrics"),
            "local_probes": configuration.get("local_probes", []),
            "gate_reason": configuration.get("gate_reason"),
            "decision_reason": reason,
        }
        receipt = request(rnd, [{"role": "user", "content":
            "Review the public validation evidence for retaining the parent model. "
            "Give one short sentence about the main metric or the absence of a viable candidate. "
            + json.dumps(evidence, allow_nan=False, separators=(",", ":"))}], token_limit=256)
        configuration["retention_review"] = receipt.text.strip()[:240]
        configuration["retention_review_seconds"] = time.monotonic() - review_started
    configuration["round_seconds"] = time.monotonic() - started
    return rnd.finish(selected_artifact_id=selected_artifact_id, hypothesis=hypothesis,
        change_summary=change_summary, reason=reason, configuration=configuration, seed=seed,
        model_call_ids=list(rnd.call_ids))


def model_message(receipt):
    try:
        choice = receipt.response["choices"][0]
        if choice.get("finish_reason") == "length":
            return {}
        message = choice["message"]
    except (AttributeError, KeyError, IndexError, TypeError):
        return {}
    return message if isinstance(message, dict) else {}


def summarize_history(history):
    fields = ("recipe_id","parent_metric","candidate_metric","accepted","gate_reason",
              "drift_change","tail","training_seconds","submitted")
    return [{"round": item.get("round_index"), **{key: item.get("configuration",{}).get(key) for key in fields}}
            for item in history[-4:] if isinstance(item.get("configuration"),dict)]


def public_context_digest(rnd, prepared):
    digest = hashlib.sha256()
    digest.update(digest_hex(rnd.parent.checkpoint_sha256).encode("ascii"))
    for partition in prepared:
        digest.update(bytes.fromhex(digest_hex(partition["sha256"])))
    return digest.hexdigest()


def rejected_probes(history, context):
    rejected = set()
    for item in history:
        cfg = item.get("configuration", {})
        if not isinstance(cfg, dict) or cfg.get("public_context") != context:
            continue
        if cfg.get("gate_passed") is False and cfg.get("recipe_id"):
            rejected.add(cfg["recipe_id"])
        rejected.update(row["recipe_id"] for row in cfg.get("local_probes", [])
                        if not row["gate_passed"])
    return rejected


def write_recipe(path, key, choice, batch):
    if choice=="keep":
        path.write_text("TRAIN = False\n",encoding="utf-8")
        return None
    rate,multiplier,epochs,method=RECIPES[key][choice]
    recipe={"recipe_id":choice,"learning_rate":rate,"batch_size":max(1,int(batch*multiplier)),
            "epochs":epochs,"method":method}
    path.write_text("TRAIN = True\n"+"".join(f"{name.upper()} = {value!r}\n" for name,value in recipe.items()),encoding="utf-8")
    return recipe


def parse_choice(receipt, allowed):
    message=model_message(receipt)
    calls=message.get("tool_calls")
    if not isinstance(calls,list) or len(calls)!=1:
        raise ValueError("missing/truncated response or expected exactly one tool call")
    call=calls[0]
    if not isinstance(call,dict) or call.get("type","function")!="function" or not isinstance(call.get("id"),str) or not call["id"].strip():
        raise ValueError("invalid call metadata")
    fn=call.get("function")
    if not isinstance(fn,dict) or fn.get("name")!="write_training_recipe" or not isinstance(fn.get("arguments"),str):
        raise ValueError("expected write_training_recipe")
    args=json.loads(fn["arguments"])
    if not isinstance(args,dict) or set(args)!={"choice"} or args["choice"] not in allowed:
        raise ValueError("invalid recipe choice")
    return args["choice"]


def retry_evidence(evidence):
    fields = ("dataset", "round", "metric", "severe_change", "tail_spike", "recipes")
    summary = {name: evidence[name] for name in fields}
    parent = evidence["parent"]
    summary["parent"] = {name: parent[name] for name in (evidence["metric"], "log_tail")
                         if name in parent}
    diagnosis = evidence["diagnosis"]
    if evidence["dataset"] == "A":
        summary["class_f1_and_count"] = {name: [row["f1"], row["n"]]
                                         for name, row in diagnosis["classes"].items()}
        summary["confusions"] = diagnosis["confusions"]
        summary["stress_min_f1"] = diagnosis["stress_min_f1"]
        summary["stress_mean_f1"] = diagnosis["stress_mean_f1"]
    else:
        summary["group_rmse_and_count"] = {row["group"]: [row["rmse"], row["n"]]
                                           for row in diagnosis["groups"]}
        summary["group_mean_rmse"] = diagnosis["group_mean_rmse"]
        summary["worst_group_rmse"] = diagnosis["worst_group_rmse"]
    drift = evidence["current_train_vs_validation"]
    summary["drift"] = {name: drift[name] for name in ("status", "drift_score", "changed_fraction")}
    summary["validation_change"] = evidence["cross_round"]["validation"]
    history_fields = ("round", "recipe_id", "parent_metric", "candidate_metric", "accepted", "gate_reason", "tail")
    summary["recent"] = [{name: row[name] for name in history_fields if row.get(name) is not None}
                         for row in evidence["recent"]]
    return summary


def plan(rnd, current_recipe, evidence, choices, force_experiment):
    allowed=choices+([] if force_experiment and choices else ["keep"])
    tool={"type":"function","function":{"name":"write_training_recipe",
        "description":"Write the chosen CPU training recipe from this round's permitted experiments.",
        "parameters":{"type":"object","properties":{"choice":{"type":"string","enum":allowed}},
                      "required":["choice"],"additionalProperties":False}}}
    prompt=json.dumps(evidence,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    messages=[{"role":"system","content":"You are deciding one CPU continuation experiment. Use public evidence and history. Choose one permitted recipe via the tool. Keep is appropriate only if training is unlikely to help."},
              {"role":"user","content":"Current recipe code: "+current_recipe+"\nEvidence: "+prompt}]
    failures=[]
    failure_details=[]
    bearing = evidence["dataset"] == "B"
    if bearing:
        if not choices:
            return "keep", failures, failure_details, "no untried bearing recipe for this context"
        summary = retry_evidence(evidence)
        compact = {name: summary[name] for name in ("round", "parent", "group_mean_rmse",
                                                    "worst_group_rmse", "validation_change", "recipes")}
        messages = [{"role": "user", "content":
                    "Call write_training_recipe once. Choose a permitted continuation recipe "
                    "according to public RMSE and historical ranking. Evidence: "
                    + json.dumps(compact, allow_nan=False, separators=(",", ":"))}]
    gas = evidence["dataset"] == "A"
    if gas:
        if not choices:
            return "keep", failures, failure_details, "no untried gas recipe for this context"
        summary = retry_evidence(evidence)
        compact = {name: summary[name] for name in
                   ("round", "parent", "class_f1_and_count", "confusions", "stress_min_f1",
                    "validation_change", "recipes", "recent")}
        messages = [{"role": "user", "content":
                    "Choose one permitted recipe with write_training_recipe. Return just the tool call. "
                    + json.dumps(compact, allow_nan=False, separators=(",", ":"))}]
    for attempt in range(1 if bearing or gas else 3):
        receipt=None
        try:
            receipt=request(rnd,messages,token_limit=2048 if bearing or gas or attempt else 1024,tools=[tool])
            choice=parse_choice(receipt,allowed)
            return choice, failures, failure_details, "model wrote a valid recipe"
        except (ValueError,TypeError,KeyError,RecursionError) as error:
            failures.append(str(error)[:180])
            finish_reason=None
            try:
                reason=receipt.response["choices"][0].get("finish_reason")
                if isinstance(reason,str):
                    finish_reason=reason[:80]
            except (AttributeError, KeyError, IndexError, TypeError):
                pass
            failure_details.append({"attempt":attempt+1,"error_type":type(error).__name__,
                                    "finish_reason":finish_reason,"message":str(error)[:180]})
            if attempt == 0 and not (bearing or gas):
                compact = json.dumps(retry_evidence(evidence), ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":"))
                messages = [{"role": "user", "content":
                    "Call write_training_recipe exactly once with one choice from its enum, ordered by priority. "
                    "Choose keep only if permitted and training is unlikely to help. Evidence: " + compact}]
    choice=choices[0] if choices else "keep"
    return choice,failures,failure_details,"bounded fallback to highest ranked untried recipe"


def public_evidence(model, data_api, train_api, rnd, metric, history):
    from drift.drift_tools import analyze_drift, DriftConfig
    train_data=data_api.read_dataset(rnd.data.train_path,model.meta["task"],model.meta["classes"],model.meta["paths"])
    validation=data_api.read_dataset(rnd.data.validation_path,model.meta["task"],model.meta["classes"],model.meta["paths"])
    prediction=model.predict(validation["x"])
    parent_metrics=train_api.metrics(model,validation,prediction)
    diag=diagnostics(rnd.dataset_key,model,validation,prediction)
    def sampled_rows(partition):
        x=partition["x"]
        return x[np.linspace(0,len(x)-1,min(512,len(x)),dtype=int)]
    drift=analyze_drift(sampled_rows(train_data),sampled_rows(validation),config=DriftConfig(max_samples=512))
    top=sorted(drift["feature_details"],key=lambda row: -(row.get("ks") or 0))[:3]
    drift_summary={name:drift[name] for name in ("status","drift_score","changed_fraction")}
    drift_summary["top_features"]=[{name:row.get(name) for name in ("column","ks","psi")} for row in top]
    drift_summary["seconds"]=drift["elapsed_seconds"]
    train_signature=signature(model,train_data["x"])
    valid_signature=signature(model,validation["x"])
    prior=history[-1].get("configuration",{}) if history else {}
    change={"train":cross_round(train_signature,prior.get("train_signature")),
            "validation":cross_round(valid_signature,prior.get("validation_signature"))}
    evidence={"dataset":rnd.dataset_key,"round":rnd.round_index,"metric":metric,
              "parent":parent_metrics,"diagnosis":diag,
              "current_train_vs_validation":drift_summary,"cross_round":change,
              "recent":summarize_history(history)}
    return (train_data,validation),parent_metrics,diag,evidence,train_signature,valid_signature


def train(rnd):
    started=time.monotonic()
    key=rnd.dataset_key
    _,task,metric=TASKS_BY_DATASET[key]
    if rnd.task.get("task")!=task:
        raise ValueError("round task does not match the baseline")
    model_api,data_api,train_api,_=backend(key)
    if CHECKPOINT not in rnd.parent.descriptor["checkpoint_paths"]:
        raise ValueError("checkpoint.npz is not declared in the parent artifact")
    parent=rnd.parent.path(CHECKPOINT)
    parent_digest=digest_hex(rnd.parent.checkpoint_sha256)
    if digest_hex(model_api.checkpoint_digest(parent))!=parent_digest:
        raise ValueError("parent checkpoint does not match the round digest")
    model=model_api.Model.load(parent)
    seed=model.meta["seed"]
    history=rnd.history()
    prepared,baseline,parent_diag,evidence,train_sig,val_sig=public_evidence(model,data_api,train_api,rnd,metric,history)
    context=public_context_digest(rnd,prepared)
    rejected=rejected_probes(history,context)
    prior=history[-1].get("configuration",{}) if history else {}
    original_batch=prior.get("original_batch",model.meta["batch_size"])
    current=baseline[metric]
    previous=[r.get("configuration",{}).get("parent_metric") for r in history]
    previous=[x for x in previous if type(x) in (int,float)]
    severe=False
    if previous:
        best=max(previous) if key=="A" else min(previous)
        severe=(best-current>.03) if key=="A" else (current>best*1.05)
    cross=evidence["cross_round"]["validation"]
    severe=severe or bool(cross and cross["p90"]>.3)
    tail=baseline.get("log_tail")
    tail_spike=tail is not None and prior.get("tail") is not None and tail>prior["tail"]+.4
    ranked=ranked_recipes(key,rnd.round_index,severe,tail_spike,history)
    kernel_screen = False
    if key == "B":
        from optimization import bearing_groups
        training_groups = bearing_groups(prepared[0]["ids"])
        devices = len(np.unique(training_groups)) if training_groups is not None else 0
        train_rows = len(prepared[0]["y"])
        earlier = [item["configuration"] for item in history
                   if any(p["recipe_id"] == "b_kernel" for p in item.get("configuration", {}).get("local_probes", []))]
        if "bearing_kernel" in model.meta:
            # One refit when a previously narrow training projection gains device coverage.
            kernel_screen = (len(earlier) < 2 and devices > model.meta.get("kernel_devices", 0)
                             and train_rows > model.meta.get("kernel_training_rows", 0))
        elif not earlier:
            kernel_screen = True
        elif len(earlier) == 1:
            prior_probe = earlier[0]
            kernel_screen = (devices >= prior_probe.get("training_devices", 0)
                             and train_rows >= prior_probe.get("training_rows", 0)
                             and (prior_probe.get("public_context") != context
                                  or prior_probe.get("selection_advice") == "invalid"))
    if kernel_screen:
        ranked = ["b_kernel", *ranked]
    choices=[name for name in ranked if name not in rejected]
    # Limit expensive remote evaluations on unchanged contexts. Preserve at least
    # three genuine measured candidates where viable. Severe degradation reopens
    # exploration of fresh configurations.
    submitted_count=sum(bool(r.get("configuration",{}).get("submitted")) for r in history)
    same_failures=sum(1 for r in history if r.get("configuration",{}).get("public_context")==context
                      and r.get("configuration",{}).get("gate_passed") is False)
    if same_failures>=3 and submitted_count>=3 and not severe and not tail_spike and not kernel_screen:
        choices=[]
    force=bool(choices and (submitted_count<3 or severe or tail_spike))
    evidence["recommended"]=choices
    evidence["recipes"]={name:RECIPES[key][name] for name in choices}
    evidence["severe_change"]=severe
    evidence["tail_spike"]=tail_spike
    evidence["identical_rejected"]=sorted(rejected)
    # The distribution fingerprints are persisted for the next round, not supplied to the model.
    configuration={"parent_metric":current,"parent_metrics":baseline,"parent_diagnosis":parent_diag,
        "original_batch":original_batch,"tail":tail,"public_context":context,
        "drift":evidence["current_train_vs_validation"],"drift_change":evidence["cross_round"],
        "train_signature":train_sig,"validation_signature":val_sig,
        "severe_change":severe,"tail_spike":tail_spike,"submitted":False,
        "evidence_seconds":time.monotonic()-started}
    if key == "B":
        configuration.update(training_rows=train_rows, training_devices=devices)
    with TemporaryDirectory(prefix="continuation-",dir=os.environ.get("CONTEST_WORK","/workspace")) as tmp:
        work=Path(tmp)
        recipe=work/"training_recipe.py"
        write_recipe(recipe,key,"keep",original_batch)
        options={}
        if key=="B":
            provenance={"status":"draft","method":"Uses the minute-valued RUL labels supplied in this round's public training projection."}
            path=work/"label_provenance.json"
            path.write_text(json.dumps(provenance),encoding="utf-8")
            options["label_provenance"]=path
            configuration["label_provenance"]=provenance

        def run_candidate(name, destination):
            params = write_recipe(recipe, key, name, original_batch)
            result = train_api.train_run(
                key, rnd.data.train_path, rnd.data.validation_path, destination,
                resume=parent, batch_size=params["batch_size"], epochs=params["epochs"],
                learning_rate=params["learning_rate"], stage_id=f"{key}-round-{rnd.round_index}",
                prepared=prepared, parent_metrics=baseline, method=params["method"], **options,
            )
            if digest_hex(result["parent_checkpoint_sha256"]) != parent_digest:
                raise ValueError("training report references a different parent")
            (destination / recipe.name).write_bytes(recipe.read_bytes())
            return params, result

        screened = {}
        start_plan = time.monotonic()
        if key == "B" and choices and (kernel_screen or rnd.round_index == 1 or same_failures == 2):
            start_screen = time.monotonic()
            recipes = choices[:3]
            if kernel_screen:
                recipes = [name for name in ("b_kernel", "b_balanced", "b_robust") if name in choices]
            probes = []
            for index, name in enumerate(recipes):
                directory = work / f"bearing-probe-{index}"
                params, report = run_candidate(name, directory)
                after = report["validation_after"]
                child_diag = report["validation_diagnostics"]
                passed, reason = safety_gate(key, baseline, after, parent_diag, child_diag, params["method"])
                screened[name] = directory, params, report
                probes.append({"recipe_id": name, "candidate_metric": after[metric],
                               "gate_passed": passed, "gate_reason": reason,
                               "training_seconds": report["training_seconds"]})
            eligible = [row for row in probes if row["gate_passed"]]
            # Preserve the first three host measurement opportunities when all probes are rejected.
            ranked = eligible or (probes if submitted_count < 3 else [])
            choice = min(ranked, key=lambda row: row["candidate_metric"])["recipe_id"] if ranked else "keep"
            failures, failure_details = [], []
            configuration.update(local_probes=probes, screening_seconds=time.monotonic()-start_screen)
            if choice == "keep" and probes:
                configuration["gate_passed"] = False
            plan_reason = "screened up to three bearing recipes on the current public validation"
            planning_seconds = 0.0
        else:
            choice,failures,failure_details,plan_reason=plan(rnd,recipe.read_text(),evidence,choices,force)
            planning_seconds = time.monotonic() - start_plan
        configuration.update(planning_errors=failures,planning_failure_details=failure_details,
                             planning_seconds=planning_seconds,recipe_id=choice)
        if choice == "keep":
            configuration.update(epochs=0,accepted=False)
            finish_round(rnd, started=started, selected_artifact_id=rnd.parent.artifact_id,
                hypothesis="Preserve continuity when no worthwhile bounded experiment remains.",
                change_summary="Retained parent; no selected CPU continuation.",reason=plan_reason,
                configuration=configuration,seed=seed)
            return
        if choice in screened:
            candidate, params, report = screened[choice]
        else:
            candidate = work / "candidate"
            params, report = run_candidate(choice, candidate)
        configuration.update(params)
        if key == "A":
            trained = model_api.Model.load(candidate / CHECKPOINT)
            head = trained.meta.get("ac_head")
            configuration["gas_prediction_head"] = ("paired_gas_heads" if head and "gas_pair" in head else
                                                     "relative_ridge" if head and "ridge" in head else
                                                     "class_distribution" if head else "mlp")
            configuration["gas_parameter_count"] = trained.meta["parameter_count"]
        method=params["method"]
        hypothesis=f"{key} {choice}: test {method} continuation against parent on this round's public validation."
        after=report["validation_after"]
        child_diag=report["validation_diagnostics"]
        passed,gate_reason=safety_gate(key,baseline,after,parent_diag,child_diag,method)
        relative_gain = (after[metric]-current if key=="A" else current-after[metric])/max(abs(current),1e-9)
        configuration.update(relative_gain=relative_gain,candidate_metric=after[metric],candidate_metrics=after,candidate_diagnosis=child_diag,
                             gate_passed=passed,gate_reason=gate_reason,training_seconds=report["training_seconds"])
        change=f"Continued parent using {choice}, {method}, {params['epochs']} CPU epoch(s)."
        submitted=None
        if passed or submitted_count<3:
            measurement_start=time.monotonic()
            configuration["submitted"]=True
            submitted=rnd.submit_candidate(candidate,hypothesis=hypothesis,change_summary=change,
                configuration=configuration,seed=seed,checkpoint_paths=[CHECKPOINT],
                code_paths=[recipe.name],predict_argv=PREDICT_ARGV)
            configuration["measurement_seconds"]=time.monotonic()-measurement_start
        comparison={"recipe":choice,"parent":baseline,"candidate":after,"gate":gate_reason,
                    "platform":submitted.get("summary") if submitted else None}
        decision_start=time.monotonic()
        if key == "B" and not passed:
            advice = "skipped_gate"
        else:
            advice=request(rnd,[{"role":"user","content":"Review actual experiment results. Reply exactly accept or keep. Respect the primary and group/tail gate. "+json.dumps(comparison,allow_nan=False,separators=(",",":"))}]).text.strip().lower()
        if key != "B" and passed and submitted and advice not in ("accept","keep"):
            advice=request(rnd,[{"role":"user","content":"Give exactly accept or keep for this measured candidate: "+json.dumps(comparison,allow_nan=False,separators=(",",":"))}],token_limit=512).text.strip().lower()
        configuration["decision_seconds"]=time.monotonic()-decision_start
        accepted=bool(submitted and passed and advice=="accept")
        configuration.update(accepted=accepted,selection_advice=advice if advice in ("accept","keep","skipped_gate") else "invalid")
        reason=f"{plan_reason}; {gate_reason}. Model advice: {configuration['selection_advice']}. {metric}: {current:.8f} to {after[metric]:.8f}."
        finish_round(rnd, started=started, selected_artifact_id=submitted["artifact_id"] if accepted else rnd.parent.artifact_id,
            hypothesis=hypothesis,change_summary=change,reason=reason,configuration=configuration,seed=seed)


@lru_cache(maxsize=1)
def load_model(path, key):
    model = backend(key)[0].Model.load(path)
    if model.meta.get("profile") != key:
        raise ValueError("selected checkpoint has a different profile")
    return model


def predict(sample, model_dir):
    key = sample.dataset_key or os.environ.get("CONTEST_DATASET_KEY")
    if key is None and sample.task == "classification":
        key = "A"
    if key not in TASKS_BY_DATASET or sample.task != TASKS_BY_DATASET[key][1]:
        raise ValueError("prediction request lacks a matching dataset and task")
    path = Path(os.environ.get("CONTEST_ARTIFACT_PATH") or model_dir / CHECKPOINT)
    return backend(key)[3].predict(load_model(path, key), sample.inputs)
