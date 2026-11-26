"""Score frozen predictions and validate caller-supplied data partitions."""
import hashlib
import json
import numpy as np


def feature_matrix(data):
    x = np.array(data, dtype=float, copy=True)
    if x.ndim != 2 or min(x.shape) == 0 or not np.all(np.isfinite(x)):
        raise ValueError('features must be a nonempty finite numeric matrix')
    return x


def prediction_vector(predictions, rows, *, profile=None):
    predicted = np.asarray(predictions)
    if predicted.shape != (rows,) or rows < 1:
        raise ValueError('predict callback must return exactly one scalar per feature row')
    if profile in ('B','C') and predicted.dtype.kind not in 'iuf':
        raise ValueError('RUL predictions must be real numeric values')
    if predicted.dtype.kind in 'biufc' and not np.all(np.isfinite(predicted)):
        raise ValueError('predictions must be finite')
    if any(value is None for value in predicted.tolist()):
        raise ValueError('predictions are missing')
    return predicted.copy()


def prediction_metrics(predictions, labels, profile):
    predicted, expected = np.asarray(predictions), np.asarray(labels)
    if predicted.ndim != 1 or predicted.shape != expected.shape or not len(expected):
        raise ValueError('predictions and labels must be nonempty matching vectors')
    for values in (predicted,expected):
        if values.dtype.kind in 'biufc' and not np.all(np.isfinite(values)):
            raise ValueError('nonfinite prediction or label')
        if any(value is None for value in values.tolist()):
            raise ValueError('missing prediction or label')
    if profile == 'A':
        classes = set(predicted.tolist()) | set(expected.tolist())
        f1 = [2 * np.sum((predicted == c) & (expected == c)) /
              (np.sum(predicted == c) + np.sum(expected == c)) for c in classes]
        return {'accuracy': float(np.mean(predicted == expected)), 'macro_f1': float(np.mean(f1))}
    if profile not in ('B', 'C'):
        raise ValueError('unknown profile')
    error = predicted.astype(float) - expected.astype(float)
    if not np.all(np.isfinite(error)):
        raise ValueError('nonfinite prediction or label')
    with np.errstate(over='raise',invalid='raise'):
        try:
            return {'rmse': float(np.sqrt(np.mean(error ** 2))), 'mae': float(np.mean(np.abs(error)))}
        except FloatingPointError as exc:
            raise ValueError('regression metric overflow') from exc


def partition(data, labels, *, ids=None, groups=None):
    if isinstance(ids,(str,bytes)) or isinstance(groups,(str,bytes)):
        raise ValueError('sample IDs and groups must be sequences, not one string')
    x, y = feature_matrix(data), np.array(labels,copy=True)
    if y.shape != (len(x),):
        raise ValueError('labels must match feature rows')
    if y.dtype.kind in 'biufc' and not np.all(np.isfinite(y)):
        raise ValueError('labels must be finite')
    if any(value is None for value in y.tolist()):
        raise ValueError('labels are missing')
    fingerprints = [hashlib.sha256(np.asarray(row, dtype='<f8').tobytes()).hexdigest() for row in x]
    names = list(ids) if ids is not None else ['row:' + f for f in fingerprints]
    if len(names) != len(x) or len(set(names)) != len(names) or any(not isinstance(s, str) or not s for s in names):
        raise ValueError('sample IDs must be unique nonempty strings matching rows')
    group_names = list(groups) if groups is not None else None
    if group_names is not None and (len(group_names) != len(x) or any(not isinstance(s, str) or not s for s in group_names)):
        raise ValueError('device groups must match rows')
    return {'x': x, 'y': y, 'ids': names, 'groups': group_names, 'fingerprints': fingerprints}


def assert_isolated(training, validation, profile):
    if training['x'].shape[1] != validation['x'].shape[1]:
        raise ValueError('training/validation feature schemas differ')
    if set(training['ids']) & set(validation['ids']):
        raise ValueError('training/validation sample IDs overlap')
    # Conservative guard: changing IDs cannot disguise an identical feature row.
    # Legitimate identical readings in different cohorts need a reviewed protocol.
    if set(training['fingerprints']) & set(validation['fingerprints']):
        raise ValueError('training/validation contain identical feature rows')
    if profile in ('B', 'C'):
        if training['groups'] is None or validation['groups'] is None:
            raise ValueError('RUL tasks require whole-device group evidence')
        if set(training['groups']) & set(validation['groups']):
            raise ValueError('training/validation device groups overlap')


def evaluation_id(data):
    body = {'ids': data['ids'], 'features': data['fingerprints'], 'labels': data['y'].tolist()}
    return 'sha256:' + hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()
