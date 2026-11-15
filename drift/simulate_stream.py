"""Controlled A-task pilot. Auxiliary experiment, not official checkpoint continuation.

Uses ONLY the supplied public training file, fresh initial weights and an
explicitly synthetic sensor-offset schedule. Predictions on each never-trained
stream batch are fixed BEFORE its labels enter update decisions or training.
The development gate set is separate from all gradient updates. These are
small exploratory simulations, not an untouched external evaluation.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import copy
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import statistics
import time

import numpy as np
from .baseline_adapter import BaselineBundle, digest
from .drift_tools import analyze_drift, build_diagnosis
from .policies import assess_update, assess_candidate
from records.experiment_recorder import ExperimentRecorder
from records.log_experiment import log_experiment

STRATEGIES = ('static', 'fixed_gated', 'performance_only_gated', 'drift_performance_gated')
SCENARIOS = ('stationary', 'abrupt_offset', 'gradual_offset')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def make_split(labels, seed, batches=5):
    """Stratified RANDOM simulation partition, NOT an assertion of time order."""
    if batches < 2:
        raise ValueError('at least two stream batches are required')
    rng = np.random.default_rng(seed)
    initial, gate, stream = [], [], [[] for _ in range(batches)]
    for label in sorted(set(labels.tolist())):
        indices = rng.permutation(np.flatnonzero(labels == label))
        n_init, n_gate = int(len(indices) * .4), int(len(indices) * .2)
        if min(n_init, n_gate) < 1:
            raise ValueError('too few examples in a class')
        initial.extend(indices[:n_init].tolist())
        gate.extend(indices[n_init:n_init+n_gate].tolist())
        # Rotating start balances the small per-class remainder across batches.
        start = int(rng.integers(batches))
        for k, index in enumerate(indices[n_init+n_gate:]):
            stream[(start+k) % batches].append(int(index))
    for part in (initial, gate, *stream):
        rng.shuffle(part)
    partitions = [set(initial), set(gate), *(set(p) for p in stream)]
    if any(partitions[i] & partitions[j] for i in range(len(partitions)) for j in range(i)):
        raise ValueError('simulation partitions overlap')
    if set.union(*partitions) != set(range(len(labels))):
        raise ValueError('partition did not cover the permitted training data')
    if min(map(len, stream)) < 30:
        raise ValueError('stream batches too small for configured detector; reduce batch count')
    return {'initial': initial, 'gate': gate, 'stream': stream}


def severity(scenario, batch, batches):
    if scenario == 'stationary':
        return 0.0
    if scenario == 'abrupt_offset':
        return 0.0 if batch < 3 else 2.0
    if scenario == 'gradual_offset':
        return 2.0 * (batch-1) / (batches-1)
    raise ValueError('unknown scenario')


def sensor_offset(x, scale, amount):
    result = np.asarray(x, dtype=float).copy()
    width = min(16, result.shape[1])
    result[:, :width] += amount * scale[:width]
    return result


def classification_metrics(predictions, labels):
    predictions, labels = np.asarray(predictions), np.asarray(labels)
    if predictions.shape != labels.shape or not len(labels):
        raise ValueError('invalid scored predictions')
    classes = sorted(set(predictions.tolist()) | set(labels.tolist()))
    f1 = [2 * np.sum((predictions == c) & (labels == c)) /
          (np.sum(predictions == c) + np.sum(labels == c)) for c in classes]
    return {'accuracy': float(np.mean(predictions == labels)), 'macro_f1': float(np.mean(f1))}


def run_strategy(bundle, initial_model, initial_path, split, seed, scenario, strategy, output, record):
    x, y, ids = bundle.train['x'], bundle.train['y'], bundle.train['ids']
    model = copy.deepcopy(initial_model)
    initial_ids = [ids[i] for i in split['initial']]
    gate_ids = [ids[i] for i in split['gate']]
    train_x, train_y = x[split['initial']].copy(), y[split['initial']].copy()
    available_ids = initial_ids.copy()
    reference = train_x.copy()
    selected = initial_path
    previous_metrics = None
    predictions_all, targets_all, rows = [], [], []
    training_seconds, monitoring_seconds, attempts = 0.0, 0.0, 0
    output.mkdir(parents=True)
    for number, indices in enumerate(split['stream'], 1):
        stage_started = time.perf_counter()
        amount = severity(scenario, number, len(split['stream']))
        current_x = sensor_offset(x[indices], initial_model.scale, amount)
        batch_ids = [ids[i] for i in indices]
        if set(batch_ids) & set(available_ids):
            raise ValueError('current scored batch was already available for gradient updates')
        before_hash = digest(selected)
        # Model prediction receives only X. No fit or label-dependent decision
        # occurs between obtaining this batch and freezing its predictions.
        predicted = model.predict(current_x).argmax(axis=1).copy()
        prediction_id = record({'phase':'prediction_frozen','seed':seed,'scenario':scenario,
                                'strategy':strategy,'batch':number,'model_sha256':before_hash,
                                'scored_ids':batch_ids,'already_trained_current_ids':False,
                                'predictions':predicted.tolist(),
                                'prediction_sha256':hashlib.sha256(json.dumps(predicted.tolist(),separators=(',',':')).encode()).hexdigest()})
        # Simulation feedback release: labels become usable only after above event.
        current_y = y[indices].copy()
        score = classification_metrics(predicted, current_y)
        feedback_id = record({'phase':'feedback_released','seed':seed,'scenario':scenario,
                              'strategy':strategy,'batch':number,'prediction_record_id':prediction_id,
                              'labels':current_y.tolist(),'pre_update_metrics':score})
        predictions_all.extend(predicted.tolist()); targets_all.extend(current_y.tolist())
        report = {'status':'no_drift_detected','changed_columns':[],'insufficient_columns':[]}
        diagnosis = None
        watch_started = time.perf_counter()
        if strategy == 'drift_performance_gated':
            report = analyze_drift(reference, current_x, feature_names=bundle.feature_names)
            diagnosis = build_diagnosis(report)
        monitoring_seconds += time.perf_counter() - watch_started
        advice = assess_update(report, score, reference_score=previous_metrics, profile='A',
                               labels_available=True, budget={'rounds_remaining':len(split['stream'])-attempts})
        should_train = strategy == 'fixed_gated' or (strategy in ('performance_only_gated','drift_performance_gated') and advice['should_retrain'])
        if strategy == 'static':
            should_train = False
        # All arms get exactly the same released training examples, whether or
        # not they elect to spend a gradient-update attempt at this stage.
        train_x = np.concatenate([train_x, current_x])
        train_y = np.concatenate([train_y, current_y])
        available_ids.extend(batch_ids)
        decision, gate = 'keep', None
        candidate_metrics = None
        candidate_hash = None
        if should_train:
            attempts += 1
            candidate = copy.deepcopy(model)
            # Frozen before the run; no selection on prequential report scores.
            candidate.meta['learning_rate'] = .003
            record({'phase':'simulation_training_started','seed':seed,'scenario':scenario,
                    'strategy':strategy,'batch':number,'feedback_record_id':feedback_id,
                    'parent_checkpoint_sha256':before_hash,'gradient_sample_ids':available_ids.copy(),
                    'epochs':1,'learning_rate':.003})
            fit_started = time.perf_counter()
            candidate.fit(train_x, train_y, 1)
            training_seconds += time.perf_counter() - fit_started
            gate_x = sensor_offset(x[split['gate']], initial_model.scale, amount)
            gate_y = y[split['gate']]
            old_metrics = classification_metrics(model.predict(gate_x).argmax(axis=1), gate_y)
            candidate_metrics = classification_metrics(candidate.predict(gate_x).argmax(axis=1), gate_y)
            # The current-condition development gate is identical for every arm,
            # does not enter gradients, and is NOT the stream reporting cohort.
            evaluation_id = 'seed-%d-gate-condition-%.8f' % (seed, amount)
            gate = assess_candidate(old_metrics, candidate_metrics, profile='A',
                                    old_evaluation_id=evaluation_id,new_evaluation_id=evaluation_id,
                                    train_ids=available_ids,validation_ids=gate_ids)
            decision = gate['decision']
            candidate_path = output / ('candidate-%02d.npz' % number)
            candidate.save(candidate_path)
            candidate_hash = digest(candidate_path)
            if decision == 'deploy':
                model, selected = candidate, candidate_path
                reference = current_x.copy()
        row = {'phase':'simulation_batch_complete','seed':seed,'scenario':scenario,'strategy':strategy,
               'batch':number,'prediction_record_id':prediction_id,'feedback_record_id':feedback_id,'scored_ids':batch_ids,
               'pre_update_metrics':score,'trained':bool(should_train),'decision':decision,'gate':gate,
               'update_advice':advice,'model_before_sha256':before_hash,
               'candidate_sha256':candidate_hash,'selected_model_sha256':digest(selected),
               'candidate_gate_metrics':candidate_metrics,'drift_score':report.get('drift_score'),
               'changed_columns':report['changed_columns'],'diagnosis':diagnosis,
               'synthetic_offset_std':amount,'elapsed_seconds':time.perf_counter()-stage_started}
        record(row)
        rows.append(row)
        previous_metrics = score
    result = {'seed':seed,'scenario':scenario,'strategy':strategy,
              'initial_checkpoint_sha256':digest(initial_path),
              'prequential_metrics':classification_metrics(predictions_all,targets_all),
              'worst_batch_macro_f1':min(r['pre_update_metrics']['macro_f1'] for r in rows),
              'training_attempts':attempts,'maximum_training_attempts':len(split['stream']),
              'training_seconds':training_seconds,'monitoring_seconds':monitoring_seconds,
              'deployments':sum(r['decision']=='deploy' for r in rows),
              'rejected_candidates':sum(r['decision']=='rollback' for r in rows),
              'rows':rows}
    write_json(output/'result.json',result)
    return result


def run_experiment(output, *, seeds=(11,22,33), mode=None):
    output = Path(output)
    if output.exists():
        raise ValueError('choose a new output directory')
    bundle = BaselineBundle('A', load_validation=False)
    output.mkdir(parents=True)
    plan = {'version':'member3.simulation.v1','profile':'A','source':'official public/train.jsonl ONLY',
            'source_sha256':bundle.train['sha256'],'driver_sha256':digest(__file__),
            'initialization':'fresh model fitted only on initial partition; NOT official-checkpoint continuation',
            'partition':'seeded per-class 40% initial / 20% development gate / remainder stream',
            'batch_order':'random stratified simulation; not asserted to be physical time',
            'batches':5,'seeds':list(seeds),'strategies':list(STRATEGIES),'scenarios':list(SCENARIOS),
            'initial_epochs':20,'candidate_epochs':1,'learning_rate':.003,
            'offset':'first 16 features; 0 or up to +2 initial-training standard deviations',
            'label_protocol':'freeze current predictions, then release current labels for feedback/update',
            'gate':'separate development cohort; transformed to current synthetic condition for all arms',
            'reporting':'cached pre-update predictions on disjoint, once-released stream cohorts',
            'prior_exposure':'public data already explored; not an untouched external test',
            'limitations':['Small single-source gas pilot, synthetic offsets only.',
                           'No causal claim about real sensor drift, no hidden evaluation, no B/C extension yet.',
                           'Few seeds; summarize paired outcomes without significance claims.']}
    write_json(output/'plan.json',plan)  # freezes configuration before fitting any model
    results = []
    with ExperimentRecorder(output/'experiments.jsonl',mode=mode,project='zhixun-member3',
                            experiment_name='controlled-public-gas-pilot',config=plan) as recorder:
        for seed in seeds:
            split = make_split(bundle.train['y'],seed)
            seed_dir = output/('seed-%d'%seed)
            write_json(seed_dir/'split_manifest.json',{'seed':seed,
                'initial_ids':[bundle.train['ids'][i] for i in split['initial']],
                'gate_ids':[bundle.train['ids'][i] for i in split['gate']],
                'stream_ids':[[bundle.train['ids'][i] for i in part] for part in split['stream']]})
            initial = bundle.model_module.Model('classification',bundle.train['paths'],bundle.initial_model.meta['classes'],
                bundle.train['x'][split['initial']],bundle.train['y'][split['initial']],
                hidden=32,seed=seed,learning_rate=.003,batch_size=128)
            initial.meta['profile']='A'
            initial.fit(bundle.train['x'][split['initial']],bundle.train['y'][split['initial']],20)
            initial_path=seed_dir/'fresh_initial.npz'
            initial.save(initial_path)
            for scenario in SCENARIOS:
                for strategy in STRATEGIES:
                    result=run_strategy(bundle,initial,initial_path,split,seed,scenario,strategy,
                                        seed_dir/scenario/strategy,log_experiment)
                    results.append(result)
                    print(seed,scenario,strategy,result['prequential_metrics'],result['training_attempts'],flush=True)
    summary = {}
    for scenario in SCENARIOS:
        summary[scenario]={}
        for strategy in STRATEGIES:
            selected=[r for r in results if r['scenario']==scenario and r['strategy']==strategy]
            values=[r['prequential_metrics']['macro_f1'] for r in selected]
            summary[scenario][strategy]={'macro_f1_mean':statistics.mean(values),
                'macro_f1_min':min(values),'macro_f1_max':max(values),
                'mean_training_attempts':statistics.mean(r['training_attempts'] for r in selected),
                'mean_training_seconds':statistics.mean(r['training_seconds'] for r in selected)}
        paired=[]
        for seed in seeds:
            a=next(r for r in results if r['seed']==seed and r['scenario']==scenario and r['strategy']=='drift_performance_gated')
            b=next(r for r in results if r['seed']==seed and r['scenario']==scenario and r['strategy']=='performance_only_gated')
            paired.append({'seed':seed,'macro_f1_delta_adding_drift':a['prequential_metrics']['macro_f1']-b['prequential_metrics']['macro_f1'],
                           'additional_training_attempts':a['training_attempts']-b['training_attempts']})
        summary[scenario]['paired_drift_ablation']=paired
    write_json(output/'summary.json',{'plan':plan,'results':summary,'run_count':len(results),
                                     'evidence_level':'small_controlled_auxiliary_simulation_not_official_score'})
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--seeds',default='11,22,33')
    parser.add_argument('--swanlab-mode',choices=['disabled','offline'],default='disabled')
    args=parser.parse_args()
    seeds=tuple(int(s) for s in args.seeds.split(','))
    if not seeds or len(set(seeds))!=len(seeds) or any(s<0 or s>=2**32 for s in seeds):
        parser.error('use distinct unsigned 32-bit seeds')
    root=Path(__file__).resolve().parents[1]
    output=args.output or root/'data/local_records/controlled_stream'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_experiment(output,seeds=seeds,mode=None if args.swanlab_mode=='disabled' else 'offline')
    print('Controlled simulation completed:',output.resolve())


if __name__=='__main__':
    main()
