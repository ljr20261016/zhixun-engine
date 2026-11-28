"""Small NumPy prediction heads learned from the current public training projection."""
import re
import numpy as np


def design(z, omega):
    phase = z @ omega
    return np.column_stack((np.ones(len(z)), z, np.cos(phase), np.sin(phase)))


def solve(u, y, weights, penalty):
    wt = u.T * (weights / weights.sum())
    return np.linalg.solve(wt @ u + penalty*np.eye(u.shape[1]), wt @ y)


def regime(x):
    return np.round(x[:,21]).astype(int)


def fit_engine(x,y, width=.55, count=80, ids=None):
    risk=.12
    engine_groups=None
    if ids is not None and len(np.unique(regime(x))) <= 16:
        matches=[re.fullmatch(r"(fd\d+_train_u\d+)_c\d+",sample,re.I) for sample in ids]
        if matches and all(matches):
            engine_groups=np.array([match.group(1).lower() for match in matches])
            width,count,risk=.55,96,.04
    codes=regime(x)
    blocks={}
    for code in np.unique(codes):
        rows=codes==code
        xx=x[rows,:21]
        yy=y[rows]
        center=xx.mean(0)
        scale=np.maximum(xx.std(0),.0001)*np.sqrt(21)
        omega=np.random.default_rng(846).normal(size=(21,count))/width
        u=design(np.clip((xx-center)/scale,-7,7),omega)
        weights=np.ones(len(u))
        if engine_groups is not None:
            _,i,n=np.unique(engine_groups[rows],return_inverse=True,return_counts=True)
            weights=n[i].astype(float)**(-.5)
        beta=solve(u,yy,weights,.001)
        for _ in range(3):
            err=u@beta-yy
            severity=np.maximum(err/10,-err/13)
            risk_weights=1+risk*np.exp(np.minimum(severity,13)/3)
            beta=.5*beta+.5*solve(u,yy,weights*risk_weights,.001)
        blocks[str(code)]={k:v.tolist() for k,v in [('center',center),('scale',scale),('omega',omega),('coef',beta)]}
    return blocks


def fit_engine_pair(x,y,ids):
    primary=fit_engine(x,y)
    weighted=fit_engine(x,y,ids=ids)
    if len(primary)>16 or not all(len(block["coef"])>len(primary[code]["coef"]) for code,block in weighted.items()):
        return primary
    return {"unweighted":primary,"per_engine":weighted}


def engine_predict(x,blocks,parent):
    if "per_engine" in blocks:
        return .5*engine_predict(x,blocks["unweighted"],parent)+.5*engine_predict(x,blocks["per_engine"],parent)
    result=parent.copy()
    groups=regime(x)
    for code in np.unique(groups):
        block=blocks.get(str(code))
        if block is not None:
            rows=groups==code
            z=np.clip((x[rows,:21]-block['center'])/block['scale'],-7,7)
            new=design(z,block['omega'])@block['coef']
            result[rows]=.15*parent[rows]+.85*np.maximum(new,0)
    return result


def unpack(state):
    return {k:(unpack(value) if isinstance(value,dict) else np.asarray(value,dtype=float))
            for k,value in state.items()}


def count_params(state):
    return sum(count_params(v) if isinstance(v,dict) else np.size(v) for v in state.values())


def attach_head(model, train, validation, metrics, selection_guard=None):
    key = model.meta['profile']
    if key == 'A' and len(np.unique(train['y'])) != len(model.meta['classes']):
        return
    if key == 'C' and len(np.unique(regime(train['x']))) > 32:
        return
    old = model.meta.get('ac_head')
    if old is not None and model.meta.get('ac_train_sha256') == train['sha256']:
        return
    before = metrics(model, validation)
    if key == "A":
        model.ac_head = None
        plain = metrics(model,validation)
        if plain["macro_f1"] >= before["macro_f1"]:
            model.meta.pop("ac_head",None)
            model.meta["parameter_count"]=sum(a.size for a in model.params.values())
            before=plain
    from gas_discriminant import fit as fit_response
    from gas_relative_ridge import fit as fit_relative
    state = ({k:v.tolist() for k,v in fit_response(train['x'],train['y'],
                np.maximum(np.median(abs(train['x']),axis=0),1e-6),model.scale,.3,16).items()} if key=='A'
             else fit_engine_pair(train['x'],train['y'],train['ids']))
    model.ac_head = unpack(state)
    after = metrics(model, validation)
    if key == "A" and len(train["y"]) >= 550:
        from optimization import diagnostics, safety_gate
        original = diagnostics("A",model,validation,model.predict(validation["x"]))
        ridge=fit_relative(train["x"],train["y"])
        distribution=state
        candidate = {"ridge":ridge}
        model.ac_head = unpack(candidate)
        new = metrics(model,validation)
        check = diagnostics("A",model,validation,model.predict(validation["x"]))
        gate, _ = safety_gate("A",after,new,original,check,"augment")
        if gate:
            state, after = candidate, new
            original=check
        fused={"gas_pair":{"ridge":ridge,"density":distribution}}
        model.ac_head=unpack(fused)
        joined=metrics(model,validation)
        fused_diag=diagnostics("A",model,validation,model.predict(validation["x"]))
        paired,_=safety_gate("A",after,joined,original,fused_diag,"augment")
        if paired and joined["macro_f1"]-after["macro_f1"]>=.015 and (selection_guard is None or selection_guard(joined,fused_diag)):
            state, after = fused, joined
    improves = (after['macro_f1'] > before['macro_f1'] if key=='A' else
                after['rmse'] < before['rmse'] and after['log_tail'] <= before['log_tail']+.02)
    if improves:
        model.meta.update(ac_head=state, ac_train_sha256=train['sha256'],
                          parameter_count=sum(a.size for a in model.params.values())+count_params(state))
    model.validate()
