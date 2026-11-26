"""Expanded auxiliary A/B/C simulations with whole-device RUL partitions.

Public TRAIN files only; fresh industrial model initializations. Does not replace
official checkpoint continuation or claim chronological industrial evaluation.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import statistics
import time
import numpy as np
from .baseline_adapter import BaselineBundle,digest
from .drift_tools import analyze_drift,DriftConfig,build_diagnosis
from .joint_detection import analyze_enhanced_drift,JointConfig
from .compare_detectors import detect
from .policies import assess_update,assess_candidate,metric_value
from .evaluation import prediction_metrics
from .simulate_stream import make_split,severity,sensor_offset,write_json
from records.experiment_recorder import ExperimentRecorder

STRATEGIES=('static','fixed_gated','random_gated','performance_only_gated',
            'ks_performance_gated','psi_performance_gated','enhanced_performance_gated')
SCENARIOS=('stationary','abrupt_offset','gradual_offset')


def group_vector(bundle):
    result=[]
    for line in (bundle.path/'public/train.jsonl').read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        meta=json.loads(line)['meta']
        result.append('batch:'+str(meta['source_batch']) if bundle.profile=='A' else
                      meta['bearing'] if bundle.profile=='B' else meta['source_subset']+':'+str(meta['unit']))
    if len(result)!=len(bundle.train['ids']): raise ValueError('group metadata mismatch')
    return result


def grouped_split(groups,seed,cap):
    unique=sorted(set(groups))
    if len(unique)<9: raise ValueError('need at least nine complete device groups')
    rng=np.random.default_rng(seed)
    order=rng.permutation(unique).tolist()
    ni,ng=max(3,int(.4*len(order))),max(2,int(.2*len(order)))
    remaining=order[ni+ng:]
    batches=min(5,len(remaining))
    if batches<2: raise ValueError('too few held-out stream devices')
    index={g:[] for g in unique}
    for i,g in enumerate(groups): index[g].append(i)
    def rows(selected):
        result=[]
        for g in selected:
            source=index[g]
            positions=np.unique(np.linspace(0,len(source)-1,min(cap,len(source)),dtype=int))
            result.extend(source[int(k)] for k in positions)
        return result
    return {'initial':rows(order[:ni]),'gate':rows(order[ni:ni+ng]),
            'stream':[rows(remaining[k::batches]) for k in range(batches)]}


def split_manifest(bundle,split,groups,seed):
    return {'profile':bundle.profile,'seed':seed,'source_sha256':bundle.train['sha256'],
        'initial_ids':[bundle.train['ids'][i] for i in split['initial']],
        'gate_ids':[bundle.train['ids'][i] for i in split['gate']],
        'stream_ids':[[bundle.train['ids'][i] for i in part] for part in split['stream']],
        'initial_groups':sorted({groups[i] for i in split['initial']}),
        'gate_groups':sorted({groups[i] for i in split['gate']}),
        'stream_groups':[sorted({groups[i] for i in part}) for part in split['stream']]}


def run_arm(bundle,initial,path,split,groups,seed,scenario,strategy,output,thresholds):
    x,y,ids=bundle.train['x'],bundle.train['y'],bundle.train['ids']
    model=copy.deepcopy(initial)
    selected=path
    poolx,pooly=x[split['initial']].copy(),y[split['initial']].copy()
    available=[ids[i] for i in split['initial']]
    available_groups={groups[i] for i in split['initial']}
    gate_ids=[ids[i] for i in split['gate']]
    gate_groups={groups[i] for i in split['gate']}
    reference=poolx.copy()
    anchor=None
    allpred,alltarget,rows=[],[],[]
    attempts,training_seconds,monitor_seconds=0,0.,0.
    steps=len(split['stream'])
    # Updates after the last scored batch cannot improve this evaluation.
    maximum=2
    random_rounds=sorted(np.random.default_rng(seed+5000).choice(np.arange(1,steps),size=min(maximum,steps-1),replace=False).tolist())
    output.mkdir(parents=True)
    with ExperimentRecorder(output/'events.jsonl') as recorder:
        for number,indices in enumerate(split['stream'],1):
            amount=severity(scenario,number,steps)
            current=sensor_offset(x[indices],initial.scale,amount)
            current_ids=[ids[i] for i in indices]
            if set(current_ids)&set(available): raise ValueError('future examples already trained')
            pred=model.predict(current)
            if bundle.profile=='A': pred=pred.argmax(axis=1)
            pred=pred.copy()
            before=digest(selected)
            pred_id=recorder.log({'phase':'prediction_frozen','batch':number,'model_sha256':before,
                                 'scored_ids':current_ids,'predictions':pred.tolist()})
            target=y[indices].copy()
            metrics=prediction_metrics(pred,target,bundle.profile)
            feedback_id=recorder.log({'phase':'feedback_released','batch':number,
                                     'prediction_record_id':pred_id,'metrics':metrics})
            allpred.extend(pred.tolist()); alltarget.extend(target.tolist())
            started=time.perf_counter()
            report={'status':'no_drift_detected','changed_columns':[],'drift_score':0.}
            if strategy=='ks_performance_gated':
                report=analyze_drift(reference,current,config=DriftConfig(min_ks_effect=thresholds['ks']))
            elif strategy=='psi_performance_gated':
                report=detect('psi',reference,current,thresholds.get('psi',.2))
            elif strategy=='enhanced_performance_gated':
                report=analyze_enhanced_drift(reference,current,config=DriftConfig(min_ks_effect=thresholds['enhanced']),
                                              joint_config=JointConfig(block_size=8))
            monitor_seconds+=time.perf_counter()-started
            advice=assess_update(report,metrics,reference_score=anchor,profile=bundle.profile,
                                  labels_available=True,budget={'rounds_remaining':maximum-attempts})
            train=(strategy=='fixed_gated' or strategy=='random_gated' and number in random_rounds or
                   strategy in ('performance_only_gated','ks_performance_gated','psi_performance_gated','enhanced_performance_gated') and advice['should_retrain'])
            train=bool(train and strategy!='static' and attempts<maximum and number<steps)
            poolx=np.concatenate([poolx,current]); pooly=np.concatenate([pooly,target])
            available.extend(current_ids); available_groups.update(groups[i] for i in indices)
            decision,gate,candidate_path='keep',None,None
            if train:
                attempts+=1
                candidate=copy.deepcopy(model)
                candidate.meta['learning_rate']=.003
                recorder.log({'phase':'training_started','batch':number,'feedback_record_id':feedback_id,
                              'gradient_ids':available.copy(),'gradient_groups':sorted(available_groups),
                              'parent_sha256':before,'epochs':1})
                started=time.perf_counter()
                candidate.fit(poolx,pooly,1)
                training_seconds+=time.perf_counter()-started
                gx=sensor_offset(x[split['gate']],initial.scale,amount)
                oldp,newp=model.predict(gx),candidate.predict(gx)
                if bundle.profile=='A': oldp,newp=oldp.argmax(axis=1),newp.argmax(axis=1)
                oldm=prediction_metrics(oldp,y[split['gate']],bundle.profile)
                newm=prediction_metrics(newp,y[split['gate']],bundle.profile)
                eid='gate:%d:%s:%d'%(seed,scenario,number)
                gate=assess_candidate(oldm,newm,profile=bundle.profile,
                    old_evaluation_id=eid,new_evaluation_id=eid,train_ids=available,validation_ids=gate_ids,
                    train_group_ids=available_groups if bundle.profile!='A' else None,
                    validation_group_ids=gate_groups if bundle.profile!='A' else None)
                candidate_path=output/('candidate-%02d.npz'%number)
                candidate.save(candidate_path)
                decision=gate['decision']
                if decision=='deploy':
                    model,selected=candidate,candidate_path
                    reference=current.copy()
            row={'phase':'batch_complete','batch':number,'metrics':metrics,'trained':train,
                 'decision':decision,'gate':gate,'model_before_sha256':before,
                 'candidate_sha256':digest(candidate_path) if candidate_path else None,
                 'selected_sha256':digest(selected),'drift_report':report,'advice':advice,
                 'diagnosis':build_diagnosis(report),'offset_std':amount}
            recorder.log(row); rows.append(row)
            if decision=='deploy': anchor=None
            elif anchor is None: anchor=metrics
    result={'profile':bundle.profile,'seed':seed,'scenario':scenario,'strategy':strategy,
            'initial_sha256':digest(path),'prequential_metrics':prediction_metrics(allpred,alltarget,bundle.profile),
            'worst_batch_primary':(min if bundle.profile=='A' else max)(metric_value(r['metrics'],bundle.profile)[1] for r in rows),
            'training_attempts':attempts,'maximum_training_attempts':maximum,'random_rounds':random_rounds,
            'training_seconds':training_seconds,'monitoring_seconds':monitor_seconds,'rows':rows}
    write_json(output/'result.json',result)
    return result


def run(output,*,profiles=('A','B','C'),seeds=(101,202,303,404,505),thresholds=None):
    output=Path(output)
    if output.exists(): raise ValueError('choose a new output directory')
    thresholds=thresholds or {'ks':.1,'enhanced':.1}
    output.mkdir(parents=True)
    plan={'version':'member3.expanded.v1','profiles':list(profiles),'seeds':list(seeds),
          'scenarios':list(SCENARIOS),'strategies':list(STRATEGIES),'thresholds':thresholds,
          'source':'public/train.jsonl ONLY; official validation not loaded',
          'initialization':'fresh model; no official trained weight initialization',
          'initial_epochs':20,'candidate_epochs':1,'learning_rate':.003,
          'device_cap_rows':{'B':64,'C':16},'maximum_updates':2,
          'last_batch_update':False,'driver_sha256':digest(__file__),
          'gate':'separate cohort transformed to current synthetic condition identically for every arm; optimistic synthetic oracle',
          'limitations':['A is stratified random split; B/C random whole-device split, not physical temporal order.',
             'RUL rows are uniformly thinned per device, not representative full-stream scoring.',
             'Caps are equal but actual attempted updates can differ; random schedule is fixed before feedback.',
             'Public data previously explored; no untouched external or hidden test; no official score.']}
    write_json(output/'plan.json',plan)
    results=[]
    for profile in profiles:
        bundle=BaselineBundle(profile,load_validation=False)
        groups=group_vector(bundle)
        for seed in seeds:
            split=make_split(bundle.train['y'],seed) if profile=='A' else grouped_split(groups,seed,plan['device_cap_rows'][profile])
            folder=output/profile/('seed-%d'%seed)
            write_json(folder/'split.json',split_manifest(bundle,split,groups,seed))
            initial=bundle.model_module.Model('classification' if profile=='A' else 'regression',
                bundle.train['paths'],bundle.initial_model.meta['classes'],bundle.train['x'][split['initial']],
                bundle.train['y'][split['initial']],hidden=32,seed=seed,learning_rate=.003,batch_size=128)
            initial.meta['profile']=profile
            initial.fit(bundle.train['x'][split['initial']],bundle.train['y'][split['initial']],20)
            path=folder/'initial.npz'; initial.save(path)
            for scenario in SCENARIOS:
                for strategy in STRATEGIES:
                    results.append(run_arm(bundle,initial,path,split,groups,seed,scenario,strategy,
                                           folder/scenario/strategy,thresholds))
            print(profile,seed,'complete',flush=True)
    summary={}
    for profile in profiles:
        summary[profile]={}
        for scenario in SCENARIOS:
            summary[profile][scenario]={}
            for strategy in STRATEGIES:
                selected=[r for r in results if r['profile']==profile and r['scenario']==scenario and r['strategy']==strategy]
                values=[metric_value(r['prequential_metrics'],profile)[1] for r in selected]
                summary[profile][scenario][strategy]={'primary_mean':statistics.mean(values),
                    'primary_min':min(values),'primary_max':max(values),
                    'mean_training_attempts':statistics.mean(r['training_attempts'] for r in selected),
                    'mean_training_seconds':statistics.mean(r['training_seconds'] for r in selected),
                    'mean_monitoring_seconds':statistics.mean(r['monitoring_seconds'] for r in selected)}
    write_json(output/'summary.json',{'plan':plan,'run_count':len(results),'results':summary})
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    p.add_argument('--profiles',default='A,B,C')
    p.add_argument('--seeds',default='101,202,303,404,505')
    p.add_argument('--calibration',type=Path)
    args=p.parse_args()
    thresholds=json.loads(args.calibration.read_text(encoding='utf-8'))['selected'] if args.calibration else None
    output=args.output or Path(__file__).resolve().parents[1]/'data/local_records/expanded'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    profiles=tuple(args.profiles.split(',')); seeds=tuple(int(s) for s in args.seeds.split(','))
    if not profiles or len(set(profiles))!=len(profiles) or any(s not in ('A','B','C') for s in profiles): p.error('distinct profiles A/B/C required')
    if not seeds or len(set(seeds))!=len(seeds) or any(s<0 or s>=2**32-5000 for s in seeds): p.error('distinct bounded nonnegative seeds required')
    run(output,profiles=profiles,seeds=seeds,thresholds=thresholds)
    print('expanded simulations:',output,flush=True)


if __name__=='__main__': main()
