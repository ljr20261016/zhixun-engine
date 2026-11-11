"""Force one isolated public-data continuation through the repaired agent API.

Integration check only: current samples are public TRAIN examples already used
by the official initial checkpoint. This is not a novel stream experiment.
"""
import argparse
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
from .baseline_adapter import BaselineBundle,digest
from .simulate_profiles import group_vector
from .simulate_stream import write_json
from agent.run_cycle import make_initial_state,run_cycle
from records.experiment_recorder import ExperimentRecorder


def run_profile(profile,output):
    bundle=BaselineBundle(profile)
    train_groups=group_vector(bundle)
    validation_groups=[]
    for line in (bundle.path/'public/validation.jsonl').read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        meta=json.loads(line)['meta']
        validation_groups.append('batch:'+str(meta['source_batch']) if profile=='A' else meta['bearing'] if profile=='B' else meta['source_subset']+':'+str(meta['unit']))
    output.mkdir(parents=True)
    candidate_path=output/'candidate.npz'
    def predict(model,x):
        prediction=model.predict(x)
        return prediction.argmax(axis=1) if profile=='A' else prediction
    def fit(model,x,y,params):
        model.fit(x,y,1)
        model.save(candidate_path)
        return model
    def requested_trial(old,current):
        return {'status':'drift_detected','changed_columns':[0],'drift_score':.5,
                'feature_details':[],'test_only_forced_trial':True}
    with ExperimentRecorder(output/'events.jsonl'):
        state=make_initial_state(bundle.train['x'],bundle.train['y'],profile=profile,
            initial_model=copy.deepcopy(bundle.initial_model),predict_fn=predict,fit_candidate_fn=fit,
            train_ids=bundle.train['ids'],train_groups=train_groups,
            validation_data=bundle.validation['x'],validation_labels=bundle.validation['y'],
            validation_ids=bundle.validation['ids'],validation_groups=validation_groups,detector=requested_trial)
        result=run_cycle(state,bundle.train['x'][:64],bundle.train['y'][:64],
                         sample_ids=bundle.train['ids'][:64],group_ids=train_groups[:64])
    candidate=bundle.load_model(candidate_path)
    if (candidate.meta['epochs']!=bundle.initial_model.meta['epochs']+1 or
            candidate.meta['steps']!=bundle.initial_model.meta['steps']+1 or
            not (candidate.mean==bundle.initial_model.mean).all() or
            not (candidate.scale==bundle.initial_model.scale).all()):
        raise ValueError('official continuation state was not preserved')
    return {'profile':profile,'status':'passed','original_checkpoint_sha256':digest(bundle.initial_checkpoint),
        'original_epochs':bundle.initial_model.meta['epochs'],'candidate_epochs':candidate.meta['epochs'],
        'gate_decision':result['decision'],'scope':'forced public-data continuation API check; NOT unseen stream evidence'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles',default='A,B,C')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    profiles=args.profiles.split(',')
    if len(set(profiles))!=len(profiles) or any(p not in ('A','B','C') for p in profiles): parser.error('use distinct A/B/C profiles')
    output=args.output or Path(__file__).resolve().parents[1]/'data/local_records/cycle_bridge'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if output.exists(): raise ValueError('choose a new output directory')
    rows=[]
    for profile in profiles:
        rows.append(run_profile(profile,output/profile))
        print(profile,rows[-1]['status'],flush=True)
    write_json(output/'summary.json',rows)


if __name__=='__main__': main()
