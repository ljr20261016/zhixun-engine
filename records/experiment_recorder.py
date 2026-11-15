"""Durable local records with an explicitly selected optional SwanLab sink."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
import sys
from contextlib import ExitStack
from pathlib import Path
import threading

_THREAD_LOCK = threading.RLock()
_ACTIVE_RECORDER = None


@contextmanager
def swanlab_console():
    """Allow SDK greeting symbols on Windows pipes that use legacy encodings."""
    with ExitStack() as restore:
        if os.name == 'nt':
            for stream in (sys.stdout, sys.stderr):
                if not getattr(stream, 'encoding', None) or not hasattr(stream, 'reconfigure'):
                    continue
                try:
                    '💾'.encode(stream.encoding)
                except UnicodeEncodeError:
                    restore.callback(stream.reconfigure, errors=stream.errors)
                    stream.reconfigure(errors='backslashreplace')
        yield


def json_safe(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('nonfinite values cannot be recorded as valid metrics')
        return value
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise ValueError('record keys must be strings')
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    # NumPy scalars/arrays; no import needed for the legacy logger.
    if hasattr(value, 'tolist'):
        return json_safe(value.tolist())
    raise TypeError('unsupported record value: ' + type(value).__name__)


@contextmanager
def _file_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if stream.seek(0, 2) == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def read_records(path):
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with _THREAD_LOCK, _file_lock(Path(str(path) + '.lock')):
        for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict) or 'record_id' not in row or 'info' not in row:
                        raise ValueError('missing record fields')
                except (ValueError, TypeError) as exc:
                    raise ValueError('damaged local record at line %d' % number) from exc
                records.append(row)
    return records


def append_record(path, info):
    if not isinstance(info, dict):
        raise TypeError('experiment info must be a dictionary')
    safe = json_safe(info)  # validate before any append
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _THREAD_LOCK, _file_lock(Path(str(path) + '.lock')):
        existing = path.read_text(encoding='utf-8') if path.exists() else ''
        count = 0
        for number, line in enumerate(existing.splitlines(), 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict) or 'record_id' not in row or 'info' not in row:
                        raise ValueError('missing fields')
                except ValueError as exc:
                    raise ValueError('damaged local record at line %d; refusing to append' % number) from exc
                count += 1
        record = {'record_id': 'exp-%03d' % (count + 1), 'schema_version': 'member3.experiment.v1',
                  'recorded_at_utc': datetime.now(timezone.utc).isoformat(), 'info': safe}
        with path.open('a', encoding='utf-8', newline='\n') as stream:
            if existing and not existing.endswith('\n'):
                stream.write('\n')
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
    return record


def _numbers(value, prefix=''):
    result = {}
    if isinstance(value, dict):
        for key, child in value.items():
            result.update(_numbers(child, prefix + '/' + key if prefix else key))
    elif isinstance(value, (int, float, bool)) and math.isfinite(value):
        result[prefix] = int(value) if isinstance(value, bool) else value
    return result


class ExperimentRecorder:
    """One serial run per context. mode=None is JSONL only; cloud is opt-in.

    SDK failures are explicit after a durable local append. No silent claim of
    cloud success. Offline is the recommended integration/test mode.
    """
    def __init__(self, log_file, *, mode=None, project='zhixun-member3', experiment_name=None,
                 config=None, logdir=None):
        if mode not in (None, 'offline', 'online'):
            raise ValueError('mode must be None, offline or online')
        self.log_file = Path(log_file)
        self.mode = mode
        self.project, self.experiment_name = project, experiment_name
        self.config = json_safe(config or {})
        self.logdir = Path(logdir) if logdir else self.log_file.parent / 'swanlog'
        self._sdk = None
        self._previous = None
        self._step = 0
        self._entered = False

    def __enter__(self):
        global _ACTIVE_RECORDER
        if _ACTIVE_RECORDER is not None:
            raise RuntimeError('nested recorder sessions are not supported')
        if self.mode:
            import swanlab
            self.logdir.mkdir(parents=True, exist_ok=True)
            with swanlab_console():
                swanlab.init(project=self.project, experiment_name=self.experiment_name,
                             mode=self.mode, logdir=str(self.logdir), config=self.config)
            self._sdk = swanlab
        self._previous = _ACTIVE_RECORDER
        _ACTIVE_RECORDER = self
        self._entered = True
        return self

    def log(self, info):
        if not self._entered:
            raise RuntimeError('use ExperimentRecorder as a context manager')
        record = append_record(self.log_file, info)
        if self._sdk is not None:
            try:
                payload = _numbers(record['info'])
                payload['record/detail'] = self._sdk.Text(json.dumps(record, ensure_ascii=False, allow_nan=False))
                self._sdk.log(payload, step=self._step)
                self._step += 1
            except Exception as exc:
                append_record(self.log_file.parent / 'recording_errors.jsonl',
                              {'record_id': record['record_id'], 'error_type': type(exc).__name__, 'sink': self.mode})
                raise RuntimeError('SwanLab write failed; local record was saved') from None
        return record['record_id']

    def __exit__(self, exc_type, exc, traceback):
        global _ACTIVE_RECORDER
        _ACTIVE_RECORDER = self._previous
        self._entered = False
        if self._sdk is not None:
            with swanlab_console():
                self._sdk.finish()
        return False


def active_recorder():
    return _ACTIVE_RECORDER
