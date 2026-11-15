"""Audit a local integration run: event ordering, parent/selected checkpoint lineage."""
import argparse
import hashlib
import json
from pathlib import Path

from .experiment_recorder import read_records


def _hash(path):
    return 'sha256:' + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_run(directory):
    directory = Path(directory)
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    complete = json.loads((directory / 'completed.json').read_text(encoding='utf-8'))
    records = read_records(directory / 'experiments.jsonl')
    if complete['status'] != 'completed' or complete['records'] != len(records):
        raise ValueError('run not completely flushed')
    by_id = {r['record_id']: (i, r['info']) for i, r in enumerate(records)}
    if len(by_id) != len(records):
        raise ValueError('duplicate record IDs')
    rounds = [r for r in records if r['info'].get('phase') == 'round_complete']
    if [r['info']['round'] for r in rounds] != list(range(1, summary['requested_rounds'] + 1)):
        raise ValueError('missing or reordered rounds')
    selected = None
    attempts = 0
    for row in rounds:
        position, result = by_id[row['record_id']]
        hpos, history = by_id[result['history_record_id']]
        if hpos >= position or history['phase'] != 'history_read' or history['round'] != result['round']:
            raise ValueError('invalid history-read lineage')
        parent = history['selected_checkpoint_sha256']
        if selected is not None and parent != selected:
            raise ValueError('attempt did not start from actually selected checkpoint')
        if result['trained']:
            attempts += 1
            epos, experiment = by_id[result['experiment_record_id']]
            if not hpos < epos < position or experiment['phase'] != 'experiment_started':
                raise ValueError('missing experiment phase')
            if result['parent_checkpoint_sha256'] != parent or experiment['parent_checkpoint_sha256'] != parent:
                raise ValueError('parent checkpoint mismatch')
            candidate = directory / ('round-%02d' % result['round']) / 'checkpoint.npz'
            if _hash(candidate) != result['candidate_checkpoint_sha256']:
                raise ValueError('candidate checkpoint has changed')
            if result['final_steps'] <= result['initial_steps'] or result['final_epochs'] <= result['initial_epochs']:
                raise ValueError('claimed continuation did not advance')
            if result['gate']['checks_scope'] != 'metrics_and_caller_supplied_validation_evidence':
                raise ValueError('missing gate evidence')
            if summary['profile'] in ('B', 'C') and not result['gate'].get('group_isolation_checked'):
                raise ValueError('missing whole-device isolation evidence')
            selected = result['candidate_checkpoint_sha256'] if result['decision'] == 'deploy' else parent
        else:
            selected = parent
        if _hash(result['selected_checkpoint']) != selected:
            raise ValueError('selected model differs from recorded decision')
        if result['validation_sha256'] != summary['validation_sha256']:
            raise ValueError('inconsistent evaluation dataset')
    if attempts != summary['actual_training_attempts'] or selected != summary['selected_checkpoint_sha256']:
        raise ValueError('summary/lineage mismatch')
    output = {'status': 'passed', 'profile': summary['profile'], 'rounds': len(rounds),
              'actual_attempts': attempts, 'records': len(records), 'checkpoint_lineage_verified': True,
              'scope': 'local event and artifact consistency, not an independent platform attestation'}
    (directory / 'audit.json').write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_run(args.directory), ensure_ascii=False))


if __name__ == '__main__':
    main()
