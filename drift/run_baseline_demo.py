"""Member-3 public-data integration demo, NOT the final competition Harness.

Uses frozen public train/validation sets, one real continuation epoch per
attempt, and locally recorded history-based parameter choices. No Qwen call,
hidden data, platform submission or cloud upload in the default offline mode.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from .baseline_adapter import BaselineBundle, digest
from .drift_tools import DriftConfig, analyze_drift, build_diagnosis
from .policies import assess_candidate, assess_update, metric_value
from records.experiment_recorder import ExperimentRecorder, read_records
from records.log_experiment import log_experiment


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def next_learning_rate(previous, base_lr):
    """An idle/keep round is not a failed experiment and must not shrink LR."""
    if previous is None:
        return base_lr
    rate = previous['learning_rate']
    if previous.get('trained', False) and previous['decision'] == 'rollback':
        return max(rate * 0.5, 1e-6)
    return rate


def run_profile(profile, output, rounds, mode):
    started = time.perf_counter()
    if output.exists():
        raise ValueError('Choose a NEW output directory; previous runs are never overwritten')
    bundle = BaselineBundle(profile)
    output.mkdir(parents=True)
    initialization_seconds = time.perf_counter() - started
    incumbent = bundle.initial_checkpoint
    initial = bundle.evaluate(bundle.initial_model)
    drift = analyze_drift(bundle.train['x'], bundle.validation['x'], feature_names=bundle.feature_names,
                          config=DriftConfig(max_samples=1024))
    diagnosis = build_diagnosis(drift)
    write_json(output / 'drift_report.json', drift)
    write_json(output / 'diagnosis.json', diagnosis)
    records = output / 'experiments.jsonl'
    results, training_total = [], 0.0
    provenance = {'profile': profile, 'dataset': bundle.path.name,
                  'train_sha256': bundle.train['sha256'], 'validation_sha256': bundle.validation['sha256'],
                  'evaluation_scope': 'fixed_public_validation', 'official_scoring_ready': False}
    with ExperimentRecorder(records, mode=mode, experiment_name='member3-public-' + profile,
                            config={**provenance, 'rounds': rounds, 'purpose': 'member3_integration_demo'}) as recorder:
        log_experiment({**provenance, 'phase': 'run_started', 'initial_metrics': initial,
                        'drift_score': drift['drift_score'], 'changed_features': len(drift['changed_columns'])})
        for number in range(1, rounds + 1):
            round_started = time.perf_counter()
            history = [r for r in read_records(records) if r['info'].get('phase') == 'round_complete']
            previous = history[-1]['info'] if history else None
            # Read actual history. After rejection reduce LR; after acceptance retain it.
            base_lr = bundle.initial_model.meta['learning_rate'] * 0.3
            lr = next_learning_rate(previous, base_lr)
            history_id = log_experiment({**provenance, 'phase': 'history_read', 'round': number,
                                        'previous_rounds': len(history), 'last_record_id': history[-1]['record_id'] if history else None,
                                        'selected_checkpoint_sha256': digest(incumbent), 'learning_rate': lr,
                                        'rationale': 'Reduce learning rate only after an actually trained, rejected candidate; keep unchanged after idle rounds.'})
            current = bundle.load_model(incumbent)
            old_metrics = bundle.evaluate(current)
            update = assess_update(drift, old_metrics, reference_score=initial, profile=profile,
                                   labels_available=True, budget={'rounds_remaining': rounds - number + 1})
            # An explicit three-attempt exploration schedule tests the full pipeline.
            # This is a local development policy, not an interpretation of hidden-stream rules.
            explore = number <= min(3, rounds)
            allowed = not drift['insufficient_columns'] and not drift['data_quality']['invalid_values']['current']
            do_train = allowed and (explore or update['should_retrain'])
            round_dir = output / ('round-%02d' % number)
            round_dir.mkdir()
            if not do_train:
                result = {**provenance, 'phase': 'round_complete', 'round': number,
                          'history_record_id': history_id, 'trained': False, 'learning_rate': lr,
                          'decision': 'keep', 'decision_reason': update['reason'], 'update_advice': update,
                          'selected_checkpoint': str(incumbent), 'current_metrics': old_metrics,
                          'elapsed_seconds': time.perf_counter() - round_started}
            else:
                candidate = bundle.load_model(incumbent)
                candidate.meta['learning_rate'] = lr
                initial_steps = candidate.meta['steps']
                initial_epochs = candidate.meta['epochs']
                parent = digest(incumbent)
                experiment_id = log_experiment({**provenance, 'phase': 'experiment_started', 'round': number,
                                                 'history_record_id': history_id, 'parent_checkpoint_sha256': parent,
                                                 'parameters': {'learning_rate': lr, 'epochs': 1, 'batch_size': candidate.meta['batch_size']},
                                                 'update_advice': update, 'exploration_schedule': explore})
                fit_started = time.perf_counter()
                loss = candidate.fit(bundle.train['x'], bundle.train['y'], 1)[0]
                train_seconds = time.perf_counter() - fit_started
                training_total += train_seconds
                eval_started = time.perf_counter()
                new_metrics = bundle.evaluate(candidate)
                evaluation_seconds = time.perf_counter() - eval_started
                checkpoint = round_dir / 'checkpoint.npz'
                candidate.save(checkpoint)
                gate = assess_candidate(old_metrics, new_metrics, profile=profile,
                                        old_evaluation_id=bundle.validation['sha256'], new_evaluation_id=bundle.validation['sha256'],
                                        train_ids=bundle.train['ids'], validation_ids=bundle.validation['ids'],
                                        train_group_ids=bundle.train_groups, validation_group_ids=bundle.validation_groups)
                if gate['decision'] == 'deploy':
                    incumbent = checkpoint
                result = {**provenance, 'phase': 'round_complete', 'round': number,
                          'history_record_id': history_id, 'experiment_record_id': experiment_id,
                          'trained': True, 'learning_rate': lr, 'epochs_this_attempt': 1,
                          'initial_steps': initial_steps, 'final_steps': candidate.meta['steps'],
                          'initial_epochs': initial_epochs, 'final_epochs': candidate.meta['epochs'],
                          'parent_checkpoint_sha256': parent, 'candidate_checkpoint_sha256': digest(checkpoint),
                          'selected_checkpoint': str(incumbent), 'selected_checkpoint_sha256': digest(incumbent),
                          'old_metrics': old_metrics, 'candidate_metrics': new_metrics,
                          'selected_metrics': new_metrics if gate['decision'] == 'deploy' else old_metrics,
                          'loss': loss, 'training_seconds': train_seconds, 'evaluation_seconds': evaluation_seconds,
                          'drift_score': drift['drift_score'], 'changed_features': len(drift['changed_columns']),
                          'update_advice': update, 'gate': gate, 'decision': gate['decision'], 'decision_reason': gate['reason'],
                          'elapsed_seconds': time.perf_counter() - round_started}
            record_id = log_experiment(result)
            write_json(round_dir / 'training.json', {**result, 'record_id': record_id})
            results.append({**result, 'record_id': record_id})
            print(profile, 'round', number, result['decision'], result.get('selected_metrics', old_metrics), flush=True)
        final = bundle.evaluate(bundle.load_model(incumbent))
        summary = {**provenance, 'initial_metrics': initial, 'final_metrics': final,
                   'requested_rounds': rounds, 'completed_rounds': len(results),
                   'actual_training_attempts': sum(r['trained'] for r in results),
                   'deployments': sum(r['decision'] == 'deploy' for r in results),
                   'rejected_candidates': sum(r['decision'] == 'rollback' for r in results),
                   'selected_checkpoint': str(incumbent), 'selected_checkpoint_sha256': digest(incumbent),
                   'training_seconds': training_total, 'initialization_seconds': initialization_seconds,
                   'seconds_before_log_flush': time.perf_counter() - started,
                   'record_file': str(records), 'swanlab_mode_requested': mode or 'disabled',
                   'drift_comparison': 'public train vs public validation, NOT a released hidden data stream',
                   'history_guard': 'not evaluated: no separate historical replay set supplied',
                   'evidence_level': 'integration_test_only_not_strategy_effectiveness',
                   'limitations': ['Fixed public validation is reused for development decisions; hidden generalization is untested.',
                                   'No fixed-retraining control or independent untouched evaluation set; improvement cannot be attributed to drift monitoring.',
                                   'The same train-vs-validation drift report is reused; these rounds are not a changing data stream.',
                                   'Local rule-based demo does not implement Qwen Harness or final platform protocol.']}
        log_experiment({**provenance, 'phase': 'run_completed', 'summary': summary})
    # SDK has flushed on context exit. This receipt is therefore written last.
    summary['total_seconds'] = time.perf_counter() - started
    summary['wall_time_scope'] = 'package/data loading through SwanLab finish; excludes outer interpreter startup'
    write_json(output / 'summary.json', summary)
    write_json(output / 'completed.json', {'status': 'completed', 'records': len(read_records(records)), 'profile': profile})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['A', 'B', 'C', 'all'], default='A')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--swanlab-mode', choices=['offline', 'online', 'disabled'], default='offline')
    args = parser.parse_args()
    if not 1 <= args.rounds <= 10:
        parser.error('rounds must be between 1 and 10')
    root = Path(__file__).resolve().parents[1]
    output = args.output or root / 'data/local_records/member3_runs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = output.resolve()
    if args.profile == 'all':
        if output.exists():
            parser.error('choose a new output directory')
        output.mkdir(parents=True)
        summaries = {}
        for profile in ('A', 'B', 'C'):
            subprocess.run([sys.executable, '-m', 'drift.run_baseline_demo', '--profile', profile,
                            '--rounds', str(args.rounds), '--output', str(output / profile),
                            '--swanlab-mode', args.swanlab_mode], check=True, cwd=root)
            summaries[profile] = json.loads((output / profile / 'summary.json').read_text(encoding='utf-8'))
        write_json(output / 'summary_all.json', summaries)
        print('All profiles completed:', output, flush=True)
    else:
        run_profile(args.profile, output, args.rounds, None if args.swanlab_mode == 'disabled' else args.swanlab_mode)


if __name__ == '__main__':
    main()
