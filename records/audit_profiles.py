"""Recompute expanded simulation predictions, partitions, gates and lineage."""
import argparse
import json
from pathlib import Path
import numpy as np
from drift.baseline_adapter import BaselineBundle,digest
from drift.simulate_profiles import group_vector,STRATEGIES,SCENARIOS
from drift.simulate_stream import severity,sensor_offset,write_json
from drift.evaluation import prediction_metrics
from drift.policies import assess_candidate
from records.experiment_recorder import read_records


def require(condition,message):
    if not condition: raise ValueError(message)


def close_metrics(actual,expected):
    require(actual.keys()==expected.keys(),'metric fields mismatch')
    for key in actual:
        require(np.isclose(actual[key],expected[key],rtol=1e-11,atol=1e-11),'metric mismatch: '+key)


def audit(root):
    root=Path(root)
    plan=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    summary=json.loads((root/'summary.json').read_text(encoding='utf-8'))
    runs,batches=0,0
    aggregate=[]
    for profile in plan['profiles']:
        bundle=BaselineBundle(profile,load_validation=False)
        lookup={name:i for i,name in enumerate(bundle.train['ids'])}
        group_list=group_vector(bundle)
        for seed in plan['seeds']:
            folder=root/profile/('seed-%d'%seed)
            split=json.loads((folder/'split.json').read_text(encoding='utf-8'))
            require(split['source_sha256']==bundle.train['sha256'],'source changed')
            parts=[split['initial_ids'],split['gate_ids'],*split['stream_ids']]
            for i,part in enumerate(parts):
                require(len(set(part))==len(part),'duplicate partition IDs')
                require(set(part)<=set(lookup),'partition outside allowed public train')
                for other in parts[:i]: require(not set(part)&set(other),'partition overlap')
            if profile!='A':
                group_sets=[{group_list[lookup[name]] for name in part} for part in parts]
                require(group_sets[0]==set(split['initial_groups']) and group_sets[1]==set(split['gate_groups']), 'declared device groups differ')
                require(group_sets[2:]==[set(g) for g in split['stream_groups']], 'stream device groups differ')
                for i,g in enumerate(group_sets):
                    for other in group_sets[:i]: require(not g&other,'whole-device split overlaps')
            initial_path=folder/'initial.npz'
            initial=bundle.load_model(initial_path)
            ix=[lookup[n] for n in split['initial_ids']]
            require(np.allclose(initial.mean,bundle.train['x'][ix].mean(axis=0)),'initial scaler used other data')
            if profile!='A': require(np.isclose(initial.meta['target_mean'],bundle.train['y'][ix].mean()),'target scaler leakage')
            for scenario in plan['scenarios']:
                for strategy in plan['strategies']:
                    output=folder/scenario/strategy
                    result=json.loads((output/'result.json').read_text(encoding='utf-8'))
                    events=[r['info'] for r in read_records(output/'events.jsonl')]
                    require(result['initial_sha256']==digest(initial_path),'arms have different initialization')
                    selected=initial_path
                    available=split['initial_ids'].copy()
                    predictions,targets=[],[]
                    used,training_attempts=0,0
                    for number,names in enumerate(split['stream_ids'],1):
                        row=result['rows'][number-1]
                        phases=['prediction_frozen','feedback_released']+(['training_started'] if row['trained'] else [])+['batch_complete']
                        batch_events=events[used:used+len(phases)]
                        require(all(e['batch']==number for e in batch_events),'batch events out of order')
                        require([e['phase'] for e in batch_events]==phases,'prediction/feedback/training order changed')
                        require(batch_events[-1]==row,'decision log and result row differ')
                        used+=len(batch_events)
                        require(not set(names)&set(available),'future batch previously used')
                        model=bundle.load_model(selected)
                        require(digest(selected)==row['model_before_sha256']==batch_events[0]['model_sha256'],'model lineage changed')
                        indices=[lookup[n] for n in names]
                        amount=severity(scenario,number,len(split['stream_ids']))
                        cx=sensor_offset(bundle.train['x'][indices],initial.scale,amount)
                        pred=model.predict(cx)
                        if profile=='A': pred=pred.argmax(axis=1)
                        cached = np.asarray(batch_events[0]['predictions'])
                        require(cached.shape==pred.shape and np.allclose(pred,cached,rtol=1e-12,atol=1e-12),'cached predictions differ')
                        require(batch_events[0]['scored_ids']==names,'scored cohort mismatch')
                        expected=prediction_metrics(pred,bundle.train['y'][indices],profile)
                        close_metrics(expected,row['metrics']); close_metrics(expected,batch_events[1]['metrics'])
                        predictions.extend(pred.tolist()); targets.extend(bundle.train['y'][indices].tolist())
                        available.extend(names)
                        if row['trained']:
                            require(number<len(split['stream_ids']),'useless final-batch update')
                            training_attempts+=1
                            training=batch_events[2]
                            require(training['gradient_ids']==available,'training used future, gate or missing released rows')
                            require(not set(available)&set(split['gate_ids']),'gate used in training')
                            if profile!='A':
                                actual_groups={group_list[lookup[n]] for n in available}
                                require(actual_groups==set(training['gradient_groups']),'training group report mismatch')
                                require(not actual_groups&set(split['gate_groups']),'gate device trained')
                            candidate_path=output/('candidate-%02d.npz'%number)
                            candidate=bundle.load_model(candidate_path)
                            require(digest(candidate_path)==row['candidate_sha256'],'candidate hash changed')
                            require(candidate.meta['epochs']==model.meta['epochs']+1,'not a one-epoch continuation')
                            require(candidate.meta['steps']==model.meta['steps']+int(np.ceil(len(available)/model.meta['batch_size'])), 'optimizer steps mismatch')
                            require(np.array_equal(candidate.mean,initial.mean) and np.array_equal(candidate.scale,initial.scale),'input scaler changed')
                            require(candidate.meta['target_mean']==initial.meta['target_mean'] and candidate.meta['target_scale']==initial.meta['target_scale'], 'target scaler changed')
                            gx=sensor_offset(bundle.train['x'][[lookup[n] for n in split['gate_ids']]],initial.scale,amount)
                            gy=bundle.train['y'][[lookup[n] for n in split['gate_ids']]]
                            oldp,newp=model.predict(gx),candidate.predict(gx)
                            if profile=='A': oldp,newp=oldp.argmax(axis=1),newp.argmax(axis=1)
                            eid='gate:%d:%s:%d'%(seed,scenario,number)
                            decision=assess_candidate(prediction_metrics(oldp,gy,profile),prediction_metrics(newp,gy,profile),
                                profile=profile,old_evaluation_id=eid,new_evaluation_id=eid,
                                train_ids=available,validation_ids=split['gate_ids'],
                                train_group_ids=set(training['gradient_groups']) if profile!='A' else None,
                                validation_group_ids=split['gate_groups'] if profile!='A' else None)
                            require(decision['decision']==row['decision'],'gate decision cannot be reproduced')
                            if row['decision']=='deploy': selected=candidate_path
                        else:
                            require(row['decision']=='keep' and row['candidate_sha256'] is None,'untrained candidate selected')
                        require(digest(selected)==row['selected_sha256'],'selected model mismatch')
                        batches+=1
                    require(used==len(events),'unexpected events')
                    require(training_attempts==result['training_attempts']<=plan['maximum_updates'],'update count mismatch')
                    close_metrics(prediction_metrics(predictions,targets,profile),result['prequential_metrics'])
                    aggregate.append(result)
                    runs+=1
    require(runs==summary['run_count'],'summary run count mismatch')
    for profile in plan['profiles']:
        metric='macro_f1' if profile=='A' else 'rmse'
        for scenario in plan['scenarios']:
            for strategy in plan['strategies']:
                rows=[r for r in aggregate if r['profile']==profile and r['scenario']==scenario and r['strategy']==strategy]
                expected=float(np.mean([r['prequential_metrics'][metric] for r in rows]))
                require(np.isclose(expected,summary['results'][profile][scenario][strategy]['primary_mean']),'summary score mismatch')
    outcome={'status':'passed','runs':runs,'batches':batches,'checks':['source and row/device isolation',
        'initial scaler','common initialization','prediction before feedback and training',
        'all cached predictions and scores recomputed','gradient-ID boundaries',
        'one-epoch lineage and gate decisions recomputed','no final-batch update','aggregate score recomputed'],
        'limits':['Does not certify real-world temporal validity, causal diagnosis, official protocol or absence of prior researcher exposure.',
                  'Does not replay gradient fitting; verifies declared gradient IDs, saved lineage and model predictions.']}
    write_json(root/'audit.json',outcome)
    return outcome


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    print(audit(p.parse_args().directory))


if __name__=='__main__': main()
