"""Local checkpoint selection, with recovery after process termination.

Serializes cooperating writers. This stores a selected checkpoint pointer, not
a running inference service. It does not implement official platform transport.
Power-loss durability and network filesystems have not been verified.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from drift.policies import metric_value
from records.experiment_recorder import _file_lock, append_record, read_records


def digest(path):
    return 'sha256:' + hashlib.sha256(Path(path).read_bytes()).hexdigest()


class DurableSelection:
    def __init__(self, directory, initial_checkpoint=None, *, profile):
        if profile not in ('A', 'B', 'C'):
            raise ValueError('Unknown task profile')
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.artifacts = self.directory / 'artifacts'
        self.artifacts.mkdir(exist_ok=True)
        self.pointer = self.directory / 'selected.json'
        self.initial = self.directory / 'initial.json'
        self.journal = self.directory / 'selection.jsonl'
        self.lock = self.directory / 'selection.lock'
        with _file_lock(self.lock):
            if not self.initial.exists():
                if self.pointer.exists() or (self.journal.exists() and self.journal.stat().st_size):
                    raise ValueError('Missing initial state; refusing to reset existing history')
                if initial_checkpoint is None:
                    raise ValueError('Initial checkpoint required on first use')
                checksum = digest(initial_checkpoint)
                self._cache(initial_checkpoint, checksum)
                state = {'schema_version': 1, 'profile': profile, 'sequence': 0,
                         'checkpoint': checksum[7:] + '.npz', 'sha256': checksum}
                self._atomic_write(self.initial, state)
            initial = self._read(self.initial)
            if initial['profile'] != profile:
                raise ValueError('Selection profile differs from requested profile')
            if initial_checkpoint is not None and digest(initial_checkpoint) != initial['sha256']:
                raise ValueError('Initial checkpoint changed')
            self._recover_unlocked()

    @staticmethod
    def _read(path):
        return json.loads(Path(path).read_text(encoding='utf-8'))

    def _atomic_write(self, path, value):
        descriptor, temporary = tempfile.mkstemp(prefix='.state-', dir=self.directory)
        try:
            with os.fdopen(descriptor, 'w', encoding='utf-8', newline='\n') as stream:
                json.dump(value, stream, ensure_ascii=False, allow_nan=False)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def _cache(self, source, checksum):
        payload = Path(source).read_bytes()
        if 'sha256:' + hashlib.sha256(payload).hexdigest() != checksum:
            raise ValueError('Candidate checksum differs from training record')
        destination = self.artifacts / (checksum[7:] + '.npz')
        if destination.exists():
            if digest(destination) != checksum:
                raise ValueError('Immutable checkpoint cache was corrupted')
            return destination
        descriptor, temporary = tempfile.mkstemp(prefix='.checkpoint-', dir=self.artifacts)
        try:
            with os.fdopen(descriptor, 'wb') as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return destination

    def _validate_state(self, state):
        checksum = state.get('sha256', '')
        if (state.get('schema_version') != 1 or state.get('profile') not in ('A', 'B', 'C')
                or type(state.get('sequence')) is not int or state['sequence'] < 0
                or not isinstance(checksum, str) or len(checksum) != 71
                or not checksum.startswith('sha256:')
                or any(c not in '0123456789abcdef' for c in checksum[7:])
                or state.get('checkpoint') != checksum[7:] + '.npz'):
            raise ValueError('Invalid selected state')
        if digest(self.artifacts / state['checkpoint']) != checksum:
            raise ValueError('Selected artifact checksum mismatch')

    def _recover_unlocked(self):
        base = self._read(self.initial)
        self._validate_state(base)
        if base['sequence'] != 0:
            raise ValueError('Initial state must have sequence zero')
        states = [base]
        for entry in read_records(self.journal):
            info = entry['info']
            if info.get('phase') == 'selection_authorized':
                previous, following = states[-1], info['next_state']
                self._validate_state(following)
                if (info['parent_sha256'] != previous['sha256']
                        or following['sequence'] != previous['sequence'] + 1
                        or following['profile'] != base['profile']):
                    raise ValueError('Selection journal chain is inconsistent')
                states.append(following)
            elif info.get('phase') not in ('candidate_rejected', 'trial_failed'):
                raise ValueError('Unexpected selection journal event')
        if self.pointer.exists():
            current = self._read(self.pointer)
            self._validate_state(current)
            if current['sequence'] >= len(states) or current != states[current['sequence']]:
                raise ValueError('Selected pointer is not authorized by the journal')
        else:
            current = None
        if current != states[-1]:
            self._atomic_write(self.pointer, states[-1])
        return self._public(states[-1])

    def _public(self, state):
        return {**state, 'checkpoint': str(self.artifacts / state['checkpoint'])}

    def current(self):
        with _file_lock(self.lock):
            state = self._read(self.pointer)
            self._validate_state(state)
            return self._public(state)

    def recover(self):
        with _file_lock(self.lock):
            return self._recover_unlocked()

    def apply_trial(self, trial):
        """Apply an already evaluated trial; never retrain during recovery.

        Gate evidence comes from Member2Bridge/the caller. Sample/group isolation
        must have been established there, before this storage layer is called.
        """
        with _file_lock(self.lock):
            current = self._recover_unlocked()
            training = trial['training']
            if (training['profile'] != current['profile']
                    or training['base_checkpoint_sha256'] != current['sha256']):
                raise ValueError('Trial belongs to a different task or stale parent')
            if training['status'] != 'success':
                append_record(self.journal, {'phase': 'trial_failed', 'parent_sha256': current['sha256'],
                                            'failure_reason': training.get('failure_reason')})
                return current
            gate = trial['gate']
            if gate.get('decision') not in ('deploy', 'rollback'):
                raise ValueError('Missing or unknown gate decision')
            if gate['decision'] == 'rollback':
                append_record(self.journal, {'phase': 'candidate_rejected', 'parent_sha256': current['sha256'],
                                            'candidate_sha256': training['checkpoint_sha256'], 'gate': gate})
                return current
            if gate.get('checks_scope') != 'metrics_and_caller_supplied_validation_evidence':
                raise ValueError('Gate must require validation isolation evidence')
            if current['profile'] in ('B', 'C') and not gate.get('group_isolation_checked'):
                raise ValueError('RUL gate did not check device isolation')
            name, old, higher = metric_value(training['metrics_before'], current['profile'])
            other, new, _ = metric_value(training['metrics'], current['profile'])
            threshold = gate.get('required_improvement', -1)
            if (name != other or gate.get('metric_name') != name
                    or gate.get('old_value') != old or gate.get('new_value') != new
                    or not isinstance(threshold, (int, float)) or not math.isfinite(threshold)
                    or threshold < 0 or (new - old if higher else old - new) <= max(threshold, 1e-12)):
                raise ValueError('Gate improvement contradicts recorded metrics')
            if Path(trial['selected_checkpoint']).resolve() != Path(training['checkpoint']).resolve():
                raise ValueError('Selected checkpoint differs from approved candidate')
            checksum = training['checkpoint_sha256']
            self._cache(training['checkpoint'], checksum)
            following = {'schema_version': 1, 'profile': current['profile'],
                         'sequence': current['sequence'] + 1,
                         'checkpoint': checksum[7:] + '.npz', 'sha256': checksum}
            self._validate_state(following)
            append_record(self.journal, {'phase': 'selection_authorized',
                'parent_sha256': current['sha256'], 'next_state': following,
                'trial_record_id': trial.get('record_id'), 'gate': gate})
            # A crash after authorization is recovered by replaying the journal.
            self._atomic_write(self.pointer, following)
            return self._public(following)
