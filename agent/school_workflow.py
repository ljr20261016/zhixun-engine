"""Public fixed-split development workflow; not an official evaluation transport.

Uses supplied checkpoints and the team's actual model, gate and recorder APIs.
Completed rounds can be resumed. Incomplete rounds stop for review rather than
silently retraining or resetting a candidate budget after a crash.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import tempfile

from agent.rule_strategy import plan_experiment
from drift.drift_tools import analyze_drift
from drift.evaluation import partition, assert_isolated
from drift.member2_bridge import Member2Bridge, TASK_PROFILE
from drift.policies import metric_value
from records.durable_selection import DurableSelection
from records.experiment_recorder import ExperimentRecorder, read_records, _file_lock
from records.log_experiment import log_experiment

SCOPE = 'public fixed-split development; not hidden-test or official stream evaluation'


def atomic_json(path, value):
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix='.summary-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class PublicTask:
    """Bind only the supplied public train/validation files, never hidden data."""
    def __init__(self, task, baseline_root):
        from drift.baseline_adapter import BaselineBundle, digest
        from models import model_module as model_api
        from models.model_module.model_utils import configure_baseline
        self.task, self.profile = task, TASK_PROFILE[task]
        self.bundle = BaselineBundle(self.profile, root=baseline_root)
        self.path = self.bundle.path
        configure_baseline(self.path)
        self.api = model_api
        self.initial = self.bundle.initial_checkpoint
        self.train_path = self.path / 'public/train.jsonl'
        self.validation_path = self.path / 'public/validation.jsonl'
        self.train, self.validation = self.bundle.train, self.bundle.validation
        self.train_groups = self._row_groups(self.train_path)
        self.validation_groups = self._row_groups(self.validation_path)
        a = partition(self.train['x'], self.train['y'], ids=self.train['ids'], groups=self.train_groups)
        b = partition(self.validation['x'], self.validation['y'], ids=self.validation['ids'],
                      groups=self.validation_groups)
        assert_isolated(a, b, self.profile)
        self.identity = {'task': task, 'profile': self.profile, 'scope': SCOPE,
            'package_root': str(self.path), 'initial_sha256': digest(self.initial),
            'train_sha256': digest(self.train_path), 'validation_sha256': digest(self.validation_path)}

    def _row_groups(self, path):
        values = []
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            meta = json.loads(line)['meta']
            if self.profile == 'A':
                values.append('batch:' + str(meta['source_batch']))
            elif self.profile == 'B':
                values.append(meta['bearing'])
            else:
                values.append(meta['source_subset'] + ':' + str(meta['unit']))
        return values

    def metrics(self, checkpoint):
        return self.api.evaluate_model(self.api.load_model(checkpoint), self.validation_path)

    def evidence(self):
        return analyze_drift(self.train['x'], self.validation['x'],
                             feature_names=self.bundle.feature_names)


def completed_history(rows):
    """Pair starts and finishes; stop on interrupted work before any new trial."""
    starts, done = {}, {}
    for row in rows:
        info = row['info']
        if info.get('phase') not in ('workflow_round_started', 'workflow_round_complete'):
            continue
        target = starts if info['phase'] == 'workflow_round_started' else done
        number = info['round']
        if type(number) is not int or number < 1 or number in target:
            raise ValueError('Invalid or duplicate workflow round')
        target[number] = (row['record_id'], info)
    if set(starts) != set(done):
        raise RuntimeError('Incomplete round detected. Keep this run directory; inspect events and '
                           'candidate attempts before continuing. Automatic retraining is disabled.')
    if sorted(done) != list(range(1, len(done) + 1)):
        raise ValueError('Workflow history is not contiguous')
    for n, (_, info) in done.items():
        if info.get('start_record_id') != starts[n][0]:
            raise ValueError('Round completion does not match its start record')
    return [done[n][1] for n in sorted(done)]


def run_workflow(context, output, *, rounds=3, local_attempt_limit=10, mode=None):
    if type(rounds) is not int or not 1 <= rounds <= 10:
        raise ValueError('rounds must be 1..10 local decision rounds')
    if type(local_attempt_limit) is not int or not 1 <= local_attempt_limit <= 10:
        raise ValueError('local_attempt_limit must be 1..10')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # One cooperating process owns all decisions and the candidate ledger.
    with _file_lock(output / 'workflow.lock'):
        manifest = {**context.identity, 'decision_rounds': rounds,
                    'local_attempt_limit': local_attempt_limit, 'record_mode': mode,
                    'strategy': 'school_rules_v1'}
        config_path, events = output / 'run.json', output / 'events.jsonl'
        if config_path.exists():
            if json.loads(config_path.read_text(encoding='utf-8')) != manifest:
                raise ValueError('Run inputs/config changed; refusing to reuse this state directory')
        else:
            if events.exists() or (output / 'selection').exists() or (output / 'attempts').exists():
                raise ValueError('Existing artifacts without run.json; refusing to reset run identity')
            atomic_json(config_path, manifest)
        history = completed_history(read_records(events))
        if len(history) > rounds:
            raise ValueError('History exceeds configured round count')
        manager = DurableSelection(output / 'selection', context.initial, profile=context.profile)
        bridge = Member2Bridge(context.api)
        baseline_metrics = context.metrics(context.initial)
        recorder = (ExperimentRecorder(events, mode=mode, project='zhixun-engine',
                    experiment_name='school-' + context.task, config=manifest,
                    logdir=output / 'swanlog') if len(history) < rounds else nullcontext())
        with recorder:
            if not read_records(events):
                log_experiment({'phase': 'baseline_reference', 'identity': context.identity,
                                'metrics': baseline_metrics, 'scope': SCOPE,
                                'source': 'supplied checkpoint evaluated on fixed public validation'})
            for number in range(len(history) + 1, rounds + 1):
                rows = read_records(events)
                current_history = completed_history(rows)
                summary_text = json.dumps(current_history, sort_keys=True, ensure_ascii=False)
                history_record = log_experiment({'phase': 'history_read', 'round': number,
                    'completed_rounds': len(current_history),
                    'source_record_ids': [r['record_id'] for r in rows
                                          if r['info'].get('phase') in
                                          ('baseline_reference', 'workflow_round_complete')],
                    'baseline_metrics': baseline_metrics,
                    'history_sha256': hashlib.sha256(summary_text.encode()).hexdigest()})
                parent = manager.recover()
                before = context.metrics(parent['checkpoint'])
                evidence = context.evidence()
                ledger = output / 'attempts' / context.task
                attempts = list(ledger.glob('attempt-*')) if ledger.exists() else []
                remaining = local_attempt_limit - len(attempts)
                plan = plan_experiment(evidence, before, current_history,
                                       profile=context.profile, remaining=remaining)
                start = log_experiment({'phase': 'workflow_round_started', 'round': number,
                    'history_record_id': history_record, 'parent_sha256': parent['sha256'],
                    'scope': SCOPE, 'plan': plan, 'drift': evidence,
                    'metrics_before': before, 'local_attempts_remaining': remaining})
                decision, trial = 'keep', None
                if plan['train']:
                    config = {**plan['params'], 'eval_data': context.validation_path,
                        'run_dir': output / 'attempts', 'round_limit': local_attempt_limit,
                        'batch': 'fixed-public-train', 'split': SCOPE}
                    trial = bridge.run_trial(context.task, context.train_path, config,
                        parent['checkpoint'], train_ids=context.train['ids'],
                        validation_ids=context.validation['ids'],
                        train_groups=sorted(set(context.train_groups)),
                        validation_groups=sorted(set(context.validation_groups)))
                    retained = manager.apply_trial(trial)
                    decision = trial['gate']['decision'] if trial['gate'] else 'failed'
                else:
                    retained = parent
                after = context.metrics(retained['checkpoint'])
                _, static_score, higher = metric_value(baseline_metrics, context.profile)
                _, selected_score, _ = metric_value(after, context.profile)
                if (higher and selected_score < static_score - 1e-12) or (
                        not higher and selected_score > static_score + 1e-12):
                    raise RuntimeError('Selected model is worse than the initial public baseline')
                done = {'phase': 'workflow_round_complete', 'round': number,
                    'start_record_id': start, 'history_record_id': history_record,
                    'plan': plan, 'decision': decision,
                    'selected_sha256': retained['sha256'], 'selected_checkpoint': retained['checkpoint'],
                    'static_metrics': baseline_metrics, 'selected_metrics': after,
                    'trial_record_id': trial.get('record_id') if trial else None,
                    'scope': SCOPE, 'production_service_deployed': False}
                log_experiment(done)
                history.append(done)
                print(json.dumps({'round': number, 'decision': decision, 'metrics': after}, ensure_ascii=True))
        selected = manager.recover()
        result = {'scope': SCOPE, 'task': context.task, 'completed_rounds': len(history),
            'experiment_rounds': sum(r['decision'] != 'keep' for r in history),
            'three_experiment_cycles_completed': sum(r['decision'] in ('deploy', 'rollback')
                                                     for r in history) >= 3,
            'official_evaluation_completed': False, 'llm_connected': False,
            'static_metrics': baseline_metrics, 'selected_metrics': context.metrics(selected['checkpoint']),
            'selected_checkpoint': selected['checkpoint'], 'rounds': history,
            'record_mode': mode or 'local-jsonl-only'}
        atomic_json(output / 'summary.json', result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-root', type=Path, required=True,
                        help='Parent directory of the extracted cpu-*-20261110-v1 packages')
    parser.add_argument('--task', choices=sorted(TASK_PROFILE), default='gas')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--local-attempt-limit', type=int, default=10)
    parser.add_argument('--swanlab-mode', choices=['none', 'offline', 'online'], default='none')
    parser.add_argument('--check-only', action='store_true', help='Read/evaluate baseline, never train')
    args = parser.parse_args()
    try:
        context = PublicTask(args.task, args.baseline_root)
        if args.check_only:
            print(json.dumps({'status': 'baseline-readable', 'identity': context.identity,
                              'metrics': context.metrics(context.initial)}, ensure_ascii=True, indent=2))
            return
        if args.output is None:
            parser.error('--output is required unless --check-only is used')
        run_workflow(context, args.output, rounds=args.rounds,
                     local_attempt_limit=args.local_attempt_limit,
                     mode=None if args.swanlab_mode == 'none' else args.swanlab_mode)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(2, str(exc) + '\n')


if __name__ == '__main__':
    main()
