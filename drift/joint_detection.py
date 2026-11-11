"""Optional correlation screening with a block-permutation null approximation.

Not a universal time-series test: block size and stationarity assumptions need
task calibration. Uses a fixed subset of feature indices, not labels or test
scores, and a max statistic across tested pairs. The original KS path remains
available for comparison; this is not silently made the default.
"""
from dataclasses import dataclass, replace, asdict
import numpy as np
from .drift_tools import DriftConfig, analyze_drift, _matrix


@dataclass(frozen=True)
class JointConfig:
    alpha: float = .05
    min_correlation_change: float = .25
    block_size: int = 8
    permutations: int = 99
    max_rows: int = 256
    max_features: int = 32
    seed: int = 42

    def __post_init__(self):
        if not 0 < self.alpha < 1 or not 0 <= self.min_correlation_change <= 2:
            raise ValueError('invalid joint significance/effect threshold')
        for name in ('block_size', 'permutations', 'max_rows', 'max_features', 'seed'):
            if type(getattr(self, name)) is not int:
                raise ValueError('joint configuration integers required')
        if (self.block_size < 1 or self.permutations < 39 or self.max_rows < 4*self.block_size or
                self.max_features < 2 or not 0 <= self.seed < 2**32):
            raise ValueError('invalid joint resource limits')


def _correlation(x):
    centered = x - x.mean(axis=0)
    norm = np.sqrt(np.sum(centered * centered, axis=0))
    normalized = centered / np.maximum(norm, 1e-12)
    return np.clip(normalized.T @ normalized, -1., 1.)


def correlation_change(old_data, new_data, *, feature_names=None, config=None):
    cfg = config or JointConfig()
    a, b = _matrix(old_data, 'reference'), _matrix(new_data, 'current')
    if a.shape[1] != b.shape[1]:
        raise ValueError('feature counts differ')
    names = list(feature_names) if feature_names is not None else ['feature_%d'%i for i in range(a.shape[1])]
    if len(names) != a.shape[1]:
        raise ValueError('feature names do not match')
    result = {'status':'insufficient_data','changed':False,'pvalue':None,'effect':None,
              'pairs':[], 'configuration':asdict(cfg),
              'interpretation':'approximate block-permutation correlation screening, not physical causation'}
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        result['status'] = 'invalid_data'
        return result
    if a.shape[1] < 2:
        return result
    # Fixed index selection avoids selecting pairs after looking at their changes.
    columns = np.unique(np.linspace(0, a.shape[1]-1, min(cfg.max_features,a.shape[1]),dtype=int))
    na = min(len(a),cfg.max_rows)//cfg.block_size*cfg.block_size
    nb = min(len(b),cfg.max_rows)//cfg.block_size*cfg.block_size
    if min(na,nb) < 4*cfg.block_size:
        return result
    # Contiguous prefixes preserve within-block ordering; no random row thinning.
    a, b = a[:na,columns], b[:nb,columns]
    ca, cb = _correlation(a), _correlation(b)
    left,right = np.triu_indices(len(columns),1)
    differences = np.abs(ca[left,right]-cb[left,right])
    observed = float(differences.max())
    pooled = np.concatenate([a,b]).reshape(-1,cfg.block_size,len(columns))
    nref = na//cfg.block_size
    rng, exceed = np.random.default_rng(cfg.seed), 0
    for _ in range(cfg.permutations):
        order = rng.permutation(len(pooled))
        pa = pooled[order[:nref]].reshape(-1,len(columns))
        pb = pooled[order[nref:]].reshape(-1,len(columns))
        delta = np.abs((_correlation(pa)-_correlation(pb))[left,right]).max()
        exceed += bool(delta >= observed - 1e-12)
    pvalue = (1+exceed)/(cfg.permutations+1)
    for k in np.argsort(-differences)[:5]:
        i,j = int(left[k]),int(right[k])
        result['pairs'].append({'features':[names[columns[i]],names[columns[j]]],
            'reference_correlation':float(ca[i,j]),'current_correlation':float(cb[i,j]),
            'absolute_change':float(differences[k])})
    result.update(status='evaluated',pvalue=pvalue,effect=observed,
        changed=pvalue<=cfg.alpha and observed>=cfg.min_correlation_change,
        reference_rows=na,current_rows=nb,tested_columns=columns.tolist())
    return result


def analyze_enhanced_drift(old_data,new_data,*,feature_names=None,config=None,joint_config=None):
    """Allocate half the nominal alarm level to each screening family.

    This allocation does not repair invalid independence/exchangeability
    assumptions in either component. Missing/small samples are explicit.
    """
    base, joint = config or DriftConfig(), joint_config or JointConfig()
    report = analyze_drift(old_data,new_data,feature_names=feature_names,
                           config=replace(base,alpha=base.alpha/2))
    report['joint_drift'] = correlation_change(old_data,new_data,feature_names=feature_names,
                                              config=replace(joint,alpha=min(base.alpha,joint.alpha)/2))
    if report['joint_drift']['changed']:
        report['status'] = 'drift_detected'
    report['detector_kind'] = 'ks_holm_plus_block_correlation'
    report['limitations'].extend(['Joint screening tests a fixed bounded subset of feature pairs.',
        'Block permutations only approximate dependence; block-size sensitivity needs validation.'])
    return report
