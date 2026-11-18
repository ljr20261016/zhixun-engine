"""Member-3 distribution monitoring. Original call signatures remain available.

Report v1 adds evidence to the original three keys. column_scores/drift_score
now mean KS distances [0,1], not the prototype's standardized mean shift.
Thresholds are development defaults, not official contest rules.
"""
from dataclasses import asdict, dataclass
import math
import time
import numpy as np
from scipy.stats import ks_2samp

DRIFT_THRESHOLD = 0.10
SCORE_THRESHOLD = 0.70  # accuracy-only legacy fallback


@dataclass(frozen=True)
class DriftConfig:
    alpha: float = 0.05
    min_ks_effect: float = 0.10
    psi_threshold: float = 0.20
    bins: int = 10
    min_samples: int = 30
    max_samples: int = 2048
    missing_rate_change: float = 0.10

    def __post_init__(self):
        if not 0 < self.alpha < 1 or not 0 <= self.min_ks_effect <= 1:
            raise ValueError('invalid significance/effect threshold')
        if not math.isfinite(self.psi_threshold) or self.psi_threshold < 0:
            raise ValueError('invalid PSI threshold')
        if not 0 <= self.missing_rate_change <= 1:
            raise ValueError('invalid missing-rate threshold')
        if any(type(x) is not int for x in (self.bins, self.min_samples, self.max_samples)):
            raise ValueError('limits must be integers')
        if not 2 <= self.bins <= 100 or self.min_samples < 2 or self.max_samples < self.min_samples:
            raise ValueError('invalid limits')


def _matrix(data, name):
    try:
        result = np.asarray(data, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(name + ' must be a rectangular numeric matrix') from exc
    if result.ndim != 2 or min(result.shape) == 0:
        raise ValueError(name + ' must be a nonempty 2-D matrix')
    return result


def _bounded(values, limit):
    return values if len(values) <= limit else values[np.linspace(0, len(values) - 1, limit, dtype=int)]


def _psi(reference, current, bins):
    # Fit quantile edges on reference only. Include both tails.
    if np.min(reference) == np.max(reference):
        center = float(reference[0])
        epsilon = max(abs(center), 1.0) * 1e-9
        edges = np.array([-np.inf, center - epsilon, center + epsilon, np.inf])
    else:
        middle = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
        edges = np.r_[-np.inf, middle, np.inf]
    a = np.histogram(reference, edges)[0].astype(float) + 0.5
    b = np.histogram(current, edges)[0].astype(float) + 0.5
    a /= a.sum()
    b /= b.sum()
    return float(np.sum((b - a) * np.log(b / a)))


def _holm(pvalues):
    adjusted, previous = {}, 0.0
    ordered = sorted(pvalues.items(), key=lambda item: item[1])
    for rank, (index, pvalue) in enumerate(ordered):
        previous = max(previous, min(1.0, (len(ordered) - rank) * pvalue))
        adjusted[index] = previous
    return adjusted


def analyze_drift(old_data, new_data, *, feature_names=None, config=None):
    started = time.perf_counter()
    config = config or DriftConfig()
    old, new = _matrix(old_data, 'old_data'), _matrix(new_data, 'new_data')
    if old.shape[1] != new.shape[1]:
        raise ValueError('reference/current feature counts differ')
    names = list(feature_names) if feature_names is not None else ['feature_%d' % i for i in range(old.shape[1])]
    if len(names) != old.shape[1] or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        raise ValueError('feature names must be unique and match the matrix')
    details, pvalues, quality_columns = [], {}, []
    invalid = {'reference': 0, 'current': 0}
    for c, name in enumerate(names):
        a, b = old[:, c], new[:, c]
        good_a, good_b = np.isfinite(a), np.isfinite(b)
        rate_a, rate_b = 1 - float(good_a.mean()), 1 - float(good_b.mean())
        invalid['reference'] += int((~good_a).sum())
        invalid['current'] += int((~good_b).sum())
        if abs(rate_b - rate_a) >= config.missing_rate_change and rate_a != rate_b:
            quality_columns.append(c)
        a, b = _bounded(a[good_a], config.max_samples), _bounded(b[good_b], config.max_samples)
        item = {'column': c, 'feature': name, 'reference_samples': len(a), 'current_samples': len(b),
                'reference_invalid_rate': rate_a, 'current_invalid_rate': rate_b,
                'ks': None, 'pvalue': None, 'adjusted_pvalue': None, 'psi': None,
                'reference_mean': None, 'current_mean': None, 'mean_change': None,
                'reference_std': None, 'current_std': None, 'changed': False,
                'status': 'insufficient_data'}
        if min(len(a), len(b)) >= config.min_samples:
            stat = ks_2samp(a, b, method='asymp')
            item.update(ks=float(stat.statistic), pvalue=float(stat.pvalue), psi=_psi(a, b, config.bins),
                        reference_mean=float(a.mean()), current_mean=float(b.mean()),
                        mean_change=float(b.mean() - a.mean()), reference_std=float(a.std()),
                        current_std=float(b.std()), status='evaluated')
            if not all(math.isfinite(item[k]) for k in ('ks', 'pvalue', 'psi', 'reference_mean', 'current_mean', 'mean_change', 'reference_std', 'current_std')):
                raise ValueError('numeric overflow in feature ' + name)
            pvalues[c] = item['pvalue']
        details.append(item)
    adjusted = _holm(pvalues)
    for item in details:
        if item['column'] in adjusted:
            item['adjusted_pvalue'] = adjusted[item['column']]
            item['changed'] = item['adjusted_pvalue'] <= config.alpha and item['ks'] >= config.min_ks_effect
            item['psi_supports_change'] = item['psi'] >= config.psi_threshold
    scores = [d['ks'] if d['ks'] is not None else 0.0 for d in details]
    changed = [d['column'] for d in details if d['changed']]
    return {
        'drift_score': max(scores), 'changed_columns': changed, 'column_scores': scores,
        'schema_version': 'member3.drift.v1', 'score_kind': 'ks_distance_0_to_1',
        'status': 'insufficient_data' if not pvalues else ('drift_detected' if changed else 'no_drift_detected'),
        'reference_rows': len(old), 'current_rows': len(new), 'feature_count': old.shape[1],
        'evaluated_features': len(pvalues), 'insufficient_columns': [d['column'] for d in details if d['status'] != 'evaluated'],
        'changed_fraction': len(changed) / old.shape[1], 'feature_details': details,
        'data_quality': {'invalid_values': invalid, 'changed_invalid_rate_columns': quality_columns},
        'configuration': asdict(config), 'elapsed_seconds': time.perf_counter() - started,
        'limitations': ['KS p-values assume independent observations; for time series these are screening signals.',
                       'Marginal tests cannot detect all joint/input-label changes.',
                       'Distribution changes do not prove performance loss or physical causes.'],
    }


def check_drift(old_data, new_data):
    return analyze_drift(old_data, new_data)


def build_diagnosis(report, *, max_features=5):
    changed = set(report.get('changed_columns', []))
    ranking = 'psi' if report.get('detector_kind') == 'psi_only_calibrated' else 'ks'
    ranked = sorted((d for d in report.get('feature_details', []) if d['column'] in changed), key=lambda d: d[ranking], reverse=True)
    evidence = [{k: d[k] for k in ('column', 'feature', 'ks', 'psi', 'adjusted_pvalue', 'mean_change', 'reference_std', 'current_std')} for d in ranked[:max_features]]
    joint = report.get('joint_drift', {})
    patterns = []
    for item in evidence:
        scale = max(item['reference_std'], 1e-12)
        tags = []
        if abs(item['mean_change']) / scale >= .5:
            tags.append('均值上移' if item['mean_change'] > 0 else '均值下移')
        if item['reference_std'] > 1e-12:
            ratio = item['current_std'] / item['reference_std']
            if ratio >= 1.5:
                tags.append('波动增大')
            elif ratio <= 2/3:
                tags.append('波动减小')
        patterns.append({'feature':item['feature'],'patterns':tags or ['其他分布形状变化'],
                         'note':'描述性启发式标签，不是故障原因'})
    if joint.get('changed'):
        text = '检测到特征相关关系变化，另有 %d 个特征出现边际分布变化；尚不能认定物理原因。' % len(changed)
    elif changed:
        text = '检测到 %d 个特征的边际分布变化；尚不能据此认定模型性能下降。' % len(changed)
    elif report.get('status') == 'insufficient_data':
        text = '有效样本不足，不能把未报警解释为没有漂移。'
    else:
        text = '当前检验未发现明显边际分布变化，仍需监控模型表现。'
    return {'summary': text, 'evidence': evidence, 'patterns':patterns,
            'correlation_evidence':joint.get('pairs',[]) if joint.get('changed') else [],
            'causal_claim': False,
            'hypotheses': ['工况、设备群体、采样或正常退化可能改变分布，物理原因需额外证据。'] if changed or joint.get('changed') else [],
            'data_quality': report.get('data_quality', {})}


def diagnose(report, score_change):
    text = build_diagnosis(report)['summary']
    if score_change is not None:
        value = float(score_change)
        if not math.isfinite(value):
            raise ValueError('score_change must be finite or None')
        text += ' 指标原始变化 %+.4f（好坏取决于指标方向）。' % value
    return text


def should_retrain(report, current_score):
    """Legacy suggestion. No labels/budget/history arguments: use assess_update for integration."""
    from .policies import metric_value
    try:
        metric, value, _ = metric_value(current_score)
    except (ValueError, TypeError):
        return False, '指标未知或无效，等待有效反馈。'
    if report.get('status') == 'insufficient_data' or report.get('insufficient_columns'):
        return False, '检测样本不足，先收集有效数据。'
    if report.get('data_quality', {}).get('invalid_values', {}).get('current', 0):
        return False, '存在非有限值，先处理数据质量。'
    if metric in ('accuracy', 'macro_f1') and value < SCORE_THRESHOLD:
        return True, '分类分数较低，建议有限预算内验证候选；不是强制重训。'
    if report.get('changed_columns'):
        return True, '发现分布变化，建议检查性能并验证候选；不代表必须更新。'
    return False, '未发现足够更新证据，保留当前模型。'


def gate_decision(old_score, new_score):
    """Legacy metrics-only check, not a certificate of train/validation isolation."""
    from .policies import assess_candidate
    result = assess_candidate(old_score, new_score, require_evidence=False)
    return result['decision'], result['reason']

