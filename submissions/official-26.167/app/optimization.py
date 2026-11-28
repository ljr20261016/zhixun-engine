"""Auditable diagnostics and bounded CPU continuation recipes."""
import math
import re
import numpy as np

# (learning rate, batch multiplier, epochs, training method)
RECIPES = {
    "A": {
        "a_fast": (.002, .5, 6, "standard"),
        "a_augment": (.0015, .5, 10, "augment"),
        "a_balanced": (.001, .5, 4, "balanced"),
        "a_focus": (.003, .5, 3, "focus"),
        "a_gentle": (.0003, .5, 2, "standard"),
        "a_head": (.003, .5, 4, "head_balanced"),
        "a_standard": (.001, 1, 2, "standard"),
    },
    "B": {
        "b_kernel": (.0003, 1, 1, "bearing_kernel"),
        "b_large": (.001, 2, 1, "standard"),
        "b_fine": (.001, .5, 1, "standard"),
        "b_balanced": (.001, .5, 2, "group"),
        "b_group_large": (.001, 2, 1, "group"),
        "b_head": (.001, 1, 1, "head"),
        "b_robust": (.0003, 1, 1, "robust"),
        "b_gentle": (.00001, 4, 1, "standard"),
    },
    "C": {
        "c_fast": (.001, 2, 1, "standard"),
        "c_standard": (.0003, 1, 1, "standard"),
        "c_tail": (.0003, 2, 1, "tail"),
        "c_mixed": (.0003, 2, 1, "mixed"),
        "c_head_tail": (.0003, 2, 1, "head_tail"),
        "c_robust": (.0003, 2, 1, "robust"),
        "c_damped": (.0003, 2, 1, "damped"),
    },
}


def inverse_weights(groups, power=.5):
    _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = counts[idx].astype(float)**(-power)
    return weights / weights.mean()


def bearing_groups(ids):
    matches = [re.search(r"bearing\d+_\d+", item, re.I) for item in ids]
    return np.asarray([m.group().lower() for m in matches]) if all(matches) else None


def training_arrays(key, method, model, data):
    if key=="A" and method=="augment":
        rng=np.random.default_rng(model.meta["seed"]+3)
        x=data["x"]
        blocks=[x]
        features=np.arange(x.shape[1])
        labels=[data["y"]]
        for block_index in range(5):
            indices=np.linspace(0,len(x)-1,min(len(x),2400),dtype=int)
            if block_index<3:
                noise=np.repeat(rng.normal(0,.8,(len(indices),(x.shape[1]+7)//8)),8,axis=1)[:,:x.shape[1]]
            else:
                phase=rng.uniform(0,2*np.pi,(len(indices),1))
                noise=np.sin(features+phase)*rng.normal(0,.8,(len(indices),1))
            # Simulate multiplicative changes in sensitivity shared by a sensor's response channels.
            gains = rng.normal(0, .30, (len(indices), (len(features)+7)//8))
            gains = np.exp(np.repeat(gains,8,axis=1)[:,:len(features)])
            blocks.append(x[indices]*gains + .6*noise*model.scale)
            labels.append(data["y"][indices])
        return {**data,"x":np.concatenate(blocks),"y":np.concatenate(labels)}
    return data


def training_options(key, method, model, data):
    if key == "A" and method in ("balanced", "focus", "head_balanced", "augment"):
        weights = inverse_weights(data["y"])
        if method == "focus":
            p = model.predict(data["x"])[np.arange(len(data["y"])), data["y"]]
            weights *= 1 + np.minimum(2., -np.log(np.maximum(p, 1e-12)))
            weights /= weights.mean()
        return {"sample_weights": weights, "head_only": method == "head_balanced"}
    if key == "B":
        if method == "group":
            groups = bearing_groups(data["ids"])
            # Use only current public training labels. Fall back to label quantile groups
            # if device identifiers are unavailable in the projection.
            if groups is None:
                groups = np.searchsorted(np.quantile(data["y"], [.25,.5,.75]), data["y"])
                return {"sample_weights": inverse_weights(groups)}
            return {"sample_weights": inverse_weights(groups, power=1.5)}
        if method == "head":
            return {"head_only": True}
        if method in ("robust", "bearing_kernel"):
            return {"loss_mode": "robust"}
    if key == "C":
        if method in ("tail", "head_tail"):
            return {"loss_mode": "tail", "ridge_mode": "tail", "head_only": method == "head_tail"}
        if method == "mixed":
            return {"ridge_mode": "mixed"}
        if method == "robust":
            return {"loss_mode": "robust", "ridge_mode": "robust"}
        if method == "damped":
            return {"ridge_mode": "damped"}
    return {}


def diagnostics(key, model, data, prediction):
    y = data["y"]
    if key == "A":
        label = prediction.argmax(axis=1)
        classes = {}
        confusion = []
        for i, name in enumerate(model.meta["classes"]):
            mask = y == i
            n = int(mask.sum())
            if not n:
                continue
            tp = int(np.sum(mask & (label == i)))
            classes[name] = {"n": n, "f1": float(2*tp/max(1,n+int((label==i).sum()))), "recall": float(tp/n)}
            for j, other in enumerate(model.meta["classes"]):
                count = int(np.sum(mask & (label==j)))
                if i != j and count:
                    confusion.append([name,other,count])
        # Same deterministic small feature perturbations for parent and candidate.
        # Evaluation only: do not train on these validation rows.
        perturbation_scores=[]
        features=np.arange(data["x"].shape[1])
        directions=[np.sin(features+phase) for phase in (0.,1.7,3.4)]
        for seed in (71,73,79):
            directions.append(np.repeat(np.random.default_rng(seed).normal(0,1,(len(features)+7)//8),8)[:len(features)])
        for direction in directions:
            shifted=data["x"] + .35 * model.scale * direction
            guess=model.predict(shifted).argmax(axis=1)
            observed=np.unique(np.r_[y,guess])
            perturbation_scores.append(float(np.mean([
                2*np.sum((y==i)&(guess==i))/max(1,np.sum(y==i)+np.sum(guess==i)) for i in observed])))
        return {"classes": classes, "confusions": sorted(confusion,key=lambda x:-x[2])[:3],
                "stress_min_f1":min(perturbation_scores),"stress_mean_f1":float(np.mean(perturbation_scores))}
    error = prediction-y
    groups = bearing_groups(data["ids"]) if key=="B" else None
    if groups is None:
        # Groups by remaining-life interval, not a feature used for inference.
        groups = np.searchsorted(np.quantile(y,[.25,.5,.75]),y).astype(str)
    stats=[]
    for group in np.unique(groups):
        e=error[groups==group]
        if len(e):
            stats.append({"group":str(group),"n":len(e),"rmse":float(np.sqrt(np.mean(e**2)))})
    return {
        "groups":stats,
        "group_mean_rmse":float(np.mean([g["rmse"] for g in stats])),
        "worst_group_rmse":max(g["rmse"] for g in stats),
        "signed_error":float(error.mean()),"p99_absolute":float(np.quantile(abs(error),.99)),
        "overestimate_fraction":float(np.mean(error>0)),
    }


def signature(model, values):
    # Stable bounded distribution summary; no samples or labels retained in history.
    columns = np.linspace(0, values.shape[1]-1, min(128,values.shape[1]),dtype=int)
    rows = np.linspace(0,len(values)-1,min(512,len(values)),dtype=int)
    x = np.clip((values[np.ix_(rows,columns)]-model.mean[columns])/model.scale[columns],-10,10)
    return np.round(np.quantile(x,[.25,.5,.75],axis=0),4).tolist()


def cross_round(current, previous):
    if not previous:
        return None
    a,b=np.asarray(previous),np.asarray(current)
    if a.shape!=b.shape or not np.all(np.isfinite(a)):
        return None
    shift=np.max(abs(a-b),axis=0)/np.maximum(1.,a[2]-a[0])
    return {"p90":float(np.quantile(shift,.9)), "changed_fraction":float(np.mean(shift>.3))}


def safety_gate(key, before, after, parent_diag, child_diag, method="standard"):
    metric = "macro_f1" if key=="A" else "rmse"
    if not (after[metric]>before[metric] if key=="A" else after[metric]<before[metric]):
        return False, "primary metric did not improve"
    if key=="A":
        for name,row in parent_diag["classes"].items():
            if row["n"]>=20 and child_diag["classes"][name]["f1"] < row["f1"]-.08:
                return False, f"supported class {name} loses more than .08 F1"
        if method!="standard" and (after["macro_f1"]<before["macro_f1"]+.005 or child_diag["stress_min_f1"]<parent_diag["stress_min_f1"] or child_diag["stress_mean_f1"]<parent_diag["stress_mean_f1"]):
            return False, "experimental gas loss not robustly better"
        if child_diag["stress_min_f1"] < parent_diag["stress_min_f1"]-.015 or child_diag["stress_mean_f1"] < parent_diag["stress_mean_f1"]-.015:
            return False, "small public feature perturbation sensitivity regressed"
    else:
        if child_diag["worst_group_rmse"] > parent_diag["worst_group_rmse"]*1.03:
            return False, "worst group RMSE regressed"
        if child_diag["group_mean_rmse"] > parent_diag["group_mean_rmse"]*1.03:
            return False, "mean group RMSE regressed"
        if key=="C" and after["log_tail"] > before["log_tail"]+0.02:
            return False, "asymmetric tail penalty regressed"
    return True,"public primary and group/tail gates passed"


def ranked_recipes(key, round_index, severe, tail_spike, history):
    preferred = {
        "A": ["a_augment","a_fast","a_balanced","a_focus","a_gentle","a_head","a_standard"] if severe else
             ["a_augment","a_fast","a_balanced","a_focus","a_gentle","a_head","a_standard"],
        "B": ["b_balanced","b_large","b_group_large","b_head","b_fine","b_robust","b_gentle"] if round_index==1 else
             (["b_group_large","b_balanced","b_head","b_robust","b_fine","b_gentle","b_large"] if severe else ["b_gentle","b_balanced","b_head","b_fine","b_robust","b_group_large","b_large"]),
        "C": ["c_mixed","c_tail","c_fast","c_head_tail","c_robust","c_damped","c_standard"] if tail_spike else
             ["c_fast","c_mixed","c_standard","c_tail","c_robust","c_head_tail","c_damped"],
    }[key]
    # Preserve the priority of the known first round. On later rounds place repeatedly
    # rejected directions behind fresh experiments, but allow retry after data changes.
    if round_index==1 or key=="A" or severe or tail_spike:
        return preferred
    failures={}
    for item in history[-4:]:
        cfg=item.get("configuration",{})
        if cfg.get("accepted") is False and cfg.get("recipe_id"):
            failures[cfg["recipe_id"]]=failures.get(cfg["recipe_id"],0)+1
    return sorted(preferred,key=lambda name: failures.get(name,0))
