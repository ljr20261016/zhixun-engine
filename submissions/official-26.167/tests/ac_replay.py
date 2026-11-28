"""Paired ten-round runs and forward-only batch / out-of-engine tests on user archives."""
from bearing_harness_replay import LocalRound
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import zipfile

import numpy as np


def replace_with_windows_retry(source, target, replace=os.replace):
    # The local Windows runner can briefly lock freshly written checkpoint directories.
    for attempt in range(4):
        try:
            return replace(source, target)
        except PermissionError as error:
            if getattr(error, 'winerror', None) != 5 or Path(source).name != 'result' or attempt == 3:
                raise
            time.sleep(.25 * (attempt + 1))


def evaluate(model, x, y, key):
    pred=model.predict(x)
    if key=='A':
        labels=pred.argmax(1)
        classes=np.unique(np.r_[labels,y])
        return {'f1':float(np.mean([2*np.sum((labels==c)&(y==c))/np.sum((labels==c).astype(int)+(y==c)) for c in classes])),
                'acc':float(np.mean(labels==y))}
    err=pred-y
    return {'rmse':float(np.sqrt(np.mean(err**2))), 'mae':float(np.mean(abs(err))),
            'nasa':float(np.expm1(np.maximum(err/10,-err/13)).sum())}


def extra(model,key):
    out={}
    d=Path.home()/'Downloads'
    if key=='A':
        with zipfile.ZipFile(next(d.glob('gas+sensor*.zip'))) as z:
            for i in range(2,11):
                rows=[line.split() for line in z.read(f'Dataset/batch{i}.dat').splitlines() if line.strip()]
                y=np.array([int(row[0].split(b';')[0])-1 for row in rows])
                x=np.array([[float(v.split(b':')[1]) for v in row[1:]] for row in rows])
                out[str(i)]=evaluate(model,x,y,key)
    else:
        with zipfile.ZipFile(d/'CMAPSSData.zip') as z:
            all_x,all_y=[],[]
            for n in range(1,5):
                name=f'FD{n:03d}'
                rows=np.loadtxt(z.open(f'test_{name}.txt'))
                ends=np.r_[rows[:-1,0]!=rows[1:,0],True]
                x=np.column_stack((rows[ends,5:],rows[ends,2:5]))
                y=np.loadtxt(z.open(f'RUL_{name}.txt'))
                assert len(y)==len(x)
                out[name]=evaluate(model,x,y,key)
                all_x.append(x)
                all_y.append(y)
            out['pooled']=evaluate(model,np.vstack(all_x),np.concatenate(all_y),key)
    return out


def average_checkpoints(current, earlier):
    # Probe only. The weights are fixed before the held-out batches are scored.
    class HistoryBlend:
        def predict(self, x):
            prediction = current.predict(x)
            prior = earlier.predict(x)
            sorted_score = np.sort(prediction, axis=1)
            gap = sorted_score[:, -1] - sorted_score[:, -2]
            mix = .35 * np.maximum(0, 1-gap/.55)
            return (1-mix[:,None])*prediction+mix[:,None]*prior
    return HistoryBlend()


def gas_projection(z, batches, classes, dest, budget=None, seed=223):
    with dest.open('w',encoding='utf8') as stream:
        for batch in batches:
            rows=z.read(f'Dataset/batch{batch}.dat').splitlines()
            indices=np.arange(len(rows))
            if batch>1 and budget is not None and len(rows)>budget:
                indices=np.sort(np.random.default_rng(seed+batch).choice(len(rows),budget,replace=False))
            for i in indices:
                line=rows[i]
                fields=line.split()
                if fields:
                    values=[float(v.split(b':')[1]) for v in fields[1:]]
                    row={'id':f'gas_b{batch:02d}_{i+1:06d}','inputs':{'features':values},
                         'answer':classes[int(fields[0].split(b';')[0])-1]}
                    stream.write(json.dumps(row,separators=(',',':'))+'\n')


def run(lab,key,output,progressive=False,budget=None,alternate=False,seed=223,staggered=False,focus_round=None,history_probe=False,engine_shifts=False,decline_round=None):
    sys.path[:0]=[str(lab/'app'),str(lab/'sdk')]
    from contest_submission import train,backend,predict
    from types import SimpleNamespace
    model_api,data_api,train_api,_=backend(key)
    data=Path('experiments/.bearing-lab').resolve()/key.lower()
    result={}
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        w=Path(tmp)
        os.environ['CONTEST_WORK']=str(w)
        parent=data/'checkpoint.npz'
        initial=model_api.Model.load(parent)
        selected_paths=[parent]
        previous_val_path=None
        view=None
        history=[]
        result['rounds']=[]
        if engine_shifts == 'tail':
            original=(data/'public/validation.jsonl').read_text(encoding='utf8').splitlines()
            rows=[json.loads(line) for line in original]
            clip=np.quantile([r['answer'] for r in rows],.95)
            (w/'engine-tail-limited.jsonl').write_text('\n'.join(
                line for line,row in zip(original,rows,strict=True) if row['answer']<=clip)+'\n',encoding='utf8')
        elif engine_shifts:
            original=(data/'public/validation.jsonl').read_text(encoding='utf8').splitlines()
            for phase in (1,2):
                path=w/f'engine-{phase}.jsonl'
                selected=(line for line in original if int(json.loads(line)['id'][4])%2==phase%2)
                path.write_text('\n'.join(selected)+'\n',encoding='utf8')
        for i in range(1,11):
            train_path,val_path=data/'public/train.jsonl',data/'public/validation.jsonl'
            if engine_shifts == 'tail' and i <= 8:
                val_path=w/'engine-tail-limited.jsonl'
            elif engine_shifts in ('forward','reverse') and i in (4,5,6,9,10):
                phase=1 if i<=6 else 2
                if engine_shifts=='reverse':
                    phase=3-phase
                val_path=w/f'engine-{phase}.jsonl'
            if progressive:
                batch=([1,1,2,2,2,3,4,5,5,5][i-1] if staggered else 1+(i-1)//2)
                train_path,val_path=w/f'train-{batch}.jsonl',w/f'val-{batch}.jsonl'
                if not train_path.exists():
                    with zipfile.ZipFile(next((Path.home()/'Downloads').glob('gas+sensor*.zip'))) as z:
                        classes=model_api.Model.load(parent).meta['classes']
                        gas_projection(z,range(1,batch+1),classes,train_path,budget,seed)
                        gas_projection(z,[batch+1],classes,val_path)
            rnd=LocalRound(history,parent,train_path,val_path,w/f'{i}.npz')
            previous_checkpoint=parent
            rnd.dataset_key=key
            rnd.task={'task':'classification' if key=='A' else 'regression'}
            rnd.enable_sdk_checks()
            rnd.decline = i == decline_round
            if alternate:
                original_rpc=rnd._rpc
                def alternate_rpc(kind,expect,**fields):
                    receipt=original_rpc(kind,expect,**fields)
                    if 'tools' in fields:
                        allowed=fields['tools'][0]['function']['parameters']['properties']['choice']['enum']
                        recipes=[r for r in allowed if r!='keep'] or ['keep']
                        chosen=recipes[min(1,len(recipes)-1)] if i%2==0 else recipes[0]
                        if i==focus_round and 'a_focus' in recipes:
                            chosen='a_focus'
                        receipt['response']={'choices':[{'finish_reason':'tool_calls','message':{'tool_calls':[{
                            'id':'local-choice','type':'function','function':{'name':'write_training_recipe',
                            'arguments':json.dumps({'choice':chosen})}}]}}]}
                    return receipt
                rnd._rpc=alternate_rpc
            t=time.perf_counter()
            train(rnd)
            cfg=rnd.record['configuration']
            parent=Path(rnd.record['selected_artifact_id'])
            if parent != selected_paths[-1]:
                selected_paths.append(parent)
            if val_path != previous_val_path:
                old_view=view
                view=data_api.read_dataset(val_path,initial.meta['task'],initial.meta['classes'],initial.meta['paths'])
                previous_val_path=val_path
                baseline=train_api.metrics(initial,view)
            previous_model=model_api.Model.load(previous_checkpoint)
            current_model=model_api.Model.load(parent)
            main='macro_f1' if key=='A' else 'rmse'
            observed=cfg['candidate_metrics'] if cfg['accepted'] else cfg['parent_metrics']
            direction=1 if key=='A' else -1
            gain=direction*(observed[main]-baseline[main])/max(abs(baseline[main]),1e-9)
            retention=None
            if old_view is not None and parent != previous_checkpoint:
                old_score=train_api.metrics(previous_model,old_view)[main]
                new_score=train_api.metrics(current_model,old_view)[main]
                retention=direction*(new_score-old_score)/max(abs(old_score),1e-9)
            row={'round':i,'seconds':time.perf_counter()-t,'recipe':cfg['recipe_id'],'accepted':cfg['accepted'],
                 'metrics':cfg['candidate_metrics'] if cfg['accepted'] else cfg['parent_metrics'],
                 'reason':cfg.get('gate_reason'),'calls':len(rnd.call_ids),
                 'parent_metrics':cfg['parent_metrics'],'candidate_metrics':cfg.get('candidate_metrics'),
                 'submitted':rnd.submitted,'screen':cfg.get('local_probes',[]),
                 'planning_failures':len(cfg.get('planning_errors',[])),
                 'prediction_head':cfg.get('gas_prediction_head'),'gain_over_static':gain,
                 'previous_phase_gain':retention,'view':val_path.name,
                 'tail_spike':cfg.get('tail_spike'),'tail_recovery':cfg.get('tail_recovery')}
            result['rounds'].append(row)
            print(key,i,row['metrics'],row['reason'],flush=True)
            history.append({'round_index':i,'configuration':cfg})
        model=model_api.Model.load(parent)
        result['extra']=extra(model,key)
        if progressive:
            result['extra']={k:v for k,v in result['extra'].items() if int(k)>=7}
        if history_probe and key=='A' and len(selected_paths)>2:
            older=model_api.Model.load(selected_paths[-2])
            probe=average_checkpoints(model,older)
            result['history_probe']={k:v for k,v in extra(probe,key).items() if int(k)>=7}
            _, data_api, train_api, _ = backend(key)
            from optimization import diagnostics, safety_gate
            current_view=data_api.read_dataset(val_path,'classification',model.meta['classes'],model.meta['paths'])
            # Use the underlying checkpoint normalizer for the same stress scenarios.
            probe.scale=model.scale
            probe.meta=model.meta
            base_metrics=train_api.metrics(model,current_view)
            mixed_metrics=train_api.metrics(model,current_view,probe.predict(current_view['x']))
            base_diag=diagnostics(key,model,current_view,model.predict(current_view['x']))
            mixed_diag=diagnostics(key,probe,current_view,probe.predict(current_view['x']))
            result['history_public']={'before':base_metrics,'after':mixed_metrics,
                                     'gate':safety_gate(key,base_metrics,mixed_metrics,base_diag,mixed_diag,'standard')}
        with (data/'public/validation.jsonl').open() as stream:
            sample=json.loads(stream.readline())
        os.environ['CONTEST_ARTIFACT_PATH']=str(parent)
        result['sdk_prediction']=predict(SimpleNamespace(dataset_key=key,task=rnd.task['task'],inputs=sample['inputs']),w)
        result['head_present']='ac_head' in model.meta
    output.write_text(json.dumps(result,indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('lab',type=Path)
    p.add_argument('key',choices=['A','C'])
    p.add_argument('output',type=Path)
    p.add_argument('--progressive',action='store_true')
    p.add_argument('--budget',type=int)
    p.add_argument('--alternate',action='store_true')
    p.add_argument('--seed',type=int,default=223)
    p.add_argument('--staggered',action='store_true')
    p.add_argument('--focus-round',type=int)
    p.add_argument('--history-probe',action='store_true')
    p.add_argument('--engine-shifts',nargs='?',const='forward',choices=['forward','reverse','tail'])
    p.add_argument('--decline-round',type=int)
    args=p.parse_args()
    if os.name == 'nt':
        os.replace = replace_with_windows_retry
    run(args.lab.resolve(),args.key,args.output,args.progressive,args.budget,args.alternate,args.seed,args.staggered,args.focus_round,args.history_probe,args.engine_shifts,args.decline_round)
