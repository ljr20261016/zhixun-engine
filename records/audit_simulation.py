"""Audit cached pre-update predictions and simulation event/data boundaries."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from drift.baseline_adapter import BaselineBundle, digest
from drift.simulate_stream import STRATEGIES, SCENARIOS, classification_metrics, sensor_offset, severity
from .experiment_recorder import read_records


def audit_simulation(directory):
    root=Path(directory)
    plan=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    bundle=BaselineBundle('A',load_validation=False)
    if bundle.train['sha256']!=plan['source_sha256']:
        raise ValueError('source dataset changed')
    all_records=read_records(root/'experiments.jsonl')
    by_id={r['record_id']:(i,r['info']) for i,r in enumerate(all_records)}
    index={identity:i for i,identity in enumerate(bundle.train['ids'])}
    checked=0
    for seed in plan['seeds']:
        seed_dir=root/('seed-%d'%seed)
        split=json.loads((seed_dir/'split_manifest.json').read_text(encoding='utf-8'))
        parts=[set(split['initial_ids']),set(split['gate_ids']),*(set(x) for x in split['stream_ids'])]
        if any(parts[i]&parts[j] for i in range(len(parts)) for j in range(i)):
            raise ValueError('partition overlap')
        if set.union(*parts)!=set(bundle.train['ids']):
            raise ValueError('unexpected source IDs')
        initial_path=seed_dir/'fresh_initial.npz'
        initial=bundle.load_model(initial_path)
        expected_mean=bundle.train['x'][[index[i] for i in split['initial_ids']]].mean(axis=0)
        if not np.array_equal(initial.mean,expected_mean):
            raise ValueError('initial scaler is not based solely on initial partition')
        for scenario in SCENARIOS:
            for strategy in STRATEGIES:
                out=seed_dir/scenario/strategy
                result=json.loads((out/'result.json').read_text(encoding='utf-8'))
                if result['initial_checkpoint_sha256']!=digest(initial_path):
                    raise ValueError('strategies did not start at the same checkpoint')
                available=set(split['initial_ids'])
                selected=initial_path
                predictions,labels=[],[]
                for row in result['rows']:
                    batch=row['batch']
                    ids=split['stream_ids'][batch-1]
                    if row['scored_ids']!=ids or available&set(ids):
                        raise ValueError('future/current scored IDs already used')
                    ppos,pred=by_id[row['prediction_record_id']]
                    fpos,feedback=by_id[row['feedback_record_id']]
                    if ppos>=fpos or pred['phase']!='prediction_frozen' or feedback['phase']!='feedback_released':
                        raise ValueError('labels were not released after prediction')
                    current=bundle.load_model(selected)
                    x=sensor_offset(bundle.train['x'][[index[i] for i in ids]],initial.scale,
                                    severity(scenario,batch,plan['batches']))
                    actual=current.predict(x).argmax(axis=1).tolist()
                    if actual!=pred['predictions'] or digest(selected)!=pred['model_sha256']:
                        raise ValueError('stored pre-update predictions do not match saved model')
                    pred_hash=hashlib.sha256(json.dumps(actual,separators=(',',':')).encode()).hexdigest()
                    if pred_hash!=pred['prediction_sha256']:
                        raise ValueError('prediction digest mismatch')
                    y=bundle.train['y'][[index[i] for i in ids]].tolist()
                    if feedback['labels']!=y or row['pre_update_metrics']!=classification_metrics(actual,y):
                        raise ValueError('reported scores not based on fixed pre-update predictions')
                    available.update(ids)
                    if row['trained']:
                        training=[(i,r['info']) for i,r in enumerate(all_records) if
                                  r['info'].get('phase')=='simulation_training_started' and
                                  (r['info']['seed'],r['info']['scenario'],r['info']['strategy'],r['info']['batch'])==(seed,scenario,strategy,batch)]
                        if len(training)!=1 or training[0][0]<=fpos or set(training[0][1]['gradient_sample_ids'])!=available:
                            raise ValueError('training received unavailable examples')
                        if available&set(split['gate_ids']):
                            raise ValueError('gate examples entered training')
                        candidate=out/('candidate-%02d.npz'%batch)
                        if digest(candidate)!=row['candidate_sha256']:
                            raise ValueError('candidate file changed')
                        if row['decision']=='deploy': selected=candidate
                    if digest(selected)!=row['selected_model_sha256']:
                        raise ValueError('model selection does not match decision')
                    predictions.extend(actual);labels.extend(y)
                    checked+=1
                if classification_metrics(predictions,labels)!=result['prequential_metrics']:
                    raise ValueError('aggregate score mismatch')
    report={'status':'passed','runs':len(plan['seeds'])*len(SCENARIOS)*len(STRATEGIES),
            'batches_checked':checked,'predictions_recomputed_from_saved_checkpoints':True,
            'same_initial_checkpoint_per_seed':True,'scored_before_label_release':True,
            'no_future_or_gate_ids_in_gradient_records':True,
            'scope':'local consistency and source/score reproduction; not external generalization or platform certification'}
    (root/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit_simulation(args.directory),ensure_ascii=False))


if __name__=='__main__':
    main()
