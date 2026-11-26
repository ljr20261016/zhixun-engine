"""Auditable recommendations and candidate checks. No model state is changed."""
import math

DIRECTIONS = {'accuracy': True, 'macro_f1': True, 'rmse': False, 'mae': False, 'nasa_score': False}


def metric_value(score, profile=None):
    if profile not in (None, 'A', 'B', 'C'):
        raise ValueError('unknown profile')
    if isinstance(score, dict):
        if 'metric_name' in score:
            name, value = score['metric_name'], score.get('value')
        else:
            preferred = 'macro_f1' if profile == 'A' else ('rmse' if profile in ('B', 'C') else None)
            if preferred:
                if preferred not in score:
                    raise ValueError('missing primary metric')
                name = preferred
            elif 'macro_f1' in score and 'rmse' not in score:
                name = 'macro_f1'
            elif 'rmse' in score and 'macro_f1' not in score and 'accuracy' not in score:
                name = 'rmse'
            elif 'accuracy' in score and 'rmse' not in score:
                name = 'accuracy'
            elif set(score).intersection(DIRECTIONS) == {'mae'}:
                name = 'mae'
            else:
                raise ValueError('ambiguous or missing metric')
            value = score[name]
        if name not in DIRECTIONS:
            raise ValueError('unsupported metric')
        if 'higher_is_better' in score and score['higher_is_better'] is not DIRECTIONS[name]:
            raise ValueError('metric direction contradicts definition')
    else:
        if profile is not None:
            raise ValueError('profile metrics must be named')
        name, value = 'accuracy', score
    if isinstance(value, bool) or value is None:
        raise ValueError('invalid metric value')
    value = float(value)
    if not math.isfinite(value) or value < 0 or (name in ('accuracy', 'macro_f1') and value > 1):
        raise ValueError('metric outside range')
    if (profile == 'A' and name != 'macro_f1') or (profile in ('B', 'C') and name != 'rmse'):
        raise ValueError('wrong primary metric for profile')
    return name, value, DIRECTIONS[name]


def assess_update(report, current_score, *, reference_score=None, profile=None,
                  labels_available=False, budget=None, min_relative_drop=0.10, min_absolute_drop=0.02):
    """Recommend an experiment. Defaults are heuristics, not contest rules.

    Budget fields: rounds_remaining, training_seconds_remaining,
    estimated_training_seconds. Missing fields are not enforced.
    Across-window score differences are signals, not causal comparisons.
    """
    if min_relative_drop < 0 or min_absolute_drop < 0 or not math.isfinite(min_relative_drop + min_absolute_drop):
        raise ValueError('invalid drop thresholds')
    reasons, budget = [], dict(budget or {})
    result = {'should_retrain': False, 'reason': '', 'signals': [],
              'budget_fields_checked': sorted(budget), 'role': 'recommendation_only', 'profile': profile}
    def stop(text):
        result['reason'] = text
        return result
    if not labels_available:
        return stop('没有当前允许训练的标签，保留模型并继续观察。')
    if report.get('status') == 'insufficient_data' or report.get('insufficient_columns'):
        return stop('有效样本不足，先完善数据。')
    if report.get('data_quality', {}).get('invalid_values', {}).get('current', 0):
        return stop('当前数据有非有限值，先处理数据质量。')
    for key, value in budget.items():
        if key not in {'rounds_remaining', 'training_seconds_remaining', 'estimated_training_seconds'}:
            raise ValueError('unsupported budget field: ' + key)
        if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError('invalid budget value')
    if budget.get('rounds_remaining', 1) <= 0:
        return stop('剩余优化轮数不足。')
    if 'training_seconds_remaining' in budget and (budget['training_seconds_remaining'] <= 0 or budget.get('estimated_training_seconds', 0) > budget['training_seconds_remaining']):
        return stop('训练时间预算不足。')
    try:
        name, current, higher = metric_value(current_score, profile)
        result['metric_name'] = name
        if reference_score is not None:
            old_name, reference, _ = metric_value(reference_score, profile)
            if old_name != name:
                return stop('前后指标不同，不能比较。')
            drop = reference - current if higher else current - reference
            floor = min_absolute_drop if higher else 0.0
            if drop > max(floor, abs(reference) * min_relative_drop, 1e-12):
                reasons.append('近期%s表现下降，建议验证候选模型' % name)
                result['signals'].append('performance_drop')
    except (ValueError, TypeError):
        return stop('缺少有效主指标，等待可用反馈。')
    if report.get('changed_columns'):
        reasons.append('存在特征分布变化，但变化本身不证明模型失效')
        result['signals'].append('feature_distribution_change')
    if report.get('joint_drift', {}).get('changed'):
        reasons.append('存在特征相关关系变化，建议验证模型是否受影响')
        result['signals'].append('feature_relationship_change')
    result['should_retrain'] = bool(reasons)
    return stop('；'.join(reasons) if reasons else '没有足够更新证据，保留当前模型。')


def assess_candidate(old_score, new_score, *, profile=None, old_evaluation_id=None,
                     new_evaluation_id=None, train_ids=None, validation_ids=None,
                     train_group_ids=None, validation_group_ids=None,
                     min_absolute_gain=0.0, min_relative_gain=0.0,
                     historical_old=None, historical_new=None, max_history_relative_drop=0.05,
                     require_evidence=True):
    """Fail closed by default. 'rollback' rejects candidate, not an executed rollback.

    Evidence is caller-supplied, not an independent proof. Historical scores,
    when supplied, must concern the same caller-controlled replay set.
    """
    for value in (min_absolute_gain, min_relative_gain, max_history_relative_drop):
        if not math.isfinite(value) or value < 0:
            raise ValueError('invalid gate threshold')
    result = {'decision': 'rollback', 'reason': '', 'checks_scope': 'metrics_only', 'group_isolation_checked': False,
              'history_checked': False, 'action_executed': False}
    def stop(text):
        result['reason'] = text
        return result
    try:
        name, old, higher = metric_value(old_score, profile)
        other, new, _ = metric_value(new_score, profile)
    except (ValueError, TypeError):
        return stop('候选或旧模型指标无效，保留旧模型。')
    if name != other:
        return stop('新旧指标不一致，禁止替换。')
    evidence = all(v is not None for v in (old_evaluation_id, new_evaluation_id, train_ids, validation_ids))
    if require_evidence and not evidence:
        return stop('缺少同一验证集及训练隔离证据，禁止替换。')
    if old_evaluation_id is not None or new_evaluation_id is not None:
        if not isinstance(old_evaluation_id, str) or not old_evaluation_id or old_evaluation_id != new_evaluation_id:
            return stop('新旧模型不在同一验证集比较，禁止替换。')
    if train_ids is not None and validation_ids is not None:
        if isinstance(train_ids, (str, bytes)) or isinstance(validation_ids, (str, bytes)):
            return stop('样本编号应为编号列表，禁止替换。')
        training, validation = set(train_ids), set(validation_ids)
        if not training or not validation or any(not isinstance(x, str) or not x for x in training | validation) or training.intersection(validation):
            return stop('训练与验证样本为空或重叠，禁止替换。')
    if require_evidence and profile in ('B', 'C') and (train_group_ids is None or validation_group_ids is None):
        return stop('寿命任务缺少整台设备隔离证据，禁止替换。')
    if train_group_ids is not None or validation_group_ids is not None:
        if train_group_ids is None or validation_group_ids is None or isinstance(train_group_ids, (str, bytes)) or isinstance(validation_group_ids, (str, bytes)):
            return stop('设备分组证据不完整，禁止替换。')
        a, b = set(train_group_ids), set(validation_group_ids)
        if not a or not b or any(not isinstance(x, str) or not x for x in a | b) or a.intersection(b):
            return stop('同一设备或批次跨越训练与验证，禁止替换。')
        result['group_isolation_checked'] = True
    if evidence:
        result['checks_scope'] = 'metrics_and_caller_supplied_validation_evidence'
    if (historical_old is None) != (historical_new is None):
        return stop('历史集成绩不完整，禁止替换。')
    if historical_old is not None:
        try:
            hn, a, _ = metric_value(historical_old, profile)
            hm, b, _ = metric_value(historical_new, profile)
        except (ValueError, TypeError):
            return stop('历史集指标无效，禁止替换。')
        if hn != name or hm != name:
            return stop('历史集指标口径不同，禁止替换。')
        result['history_checked'] = True
        if (a - b if higher else b - a) > max(abs(a) * max_history_relative_drop, 1e-12):
            return stop('历史验证集退化超过门限，保留旧模型。')
    gain = new - old if higher else old - new
    threshold = max(min_absolute_gain, abs(old) * min_relative_gain, 1e-12)
    result.update(metric_name=name, old_value=old, new_value=new, improvement=gain,
                  required_improvement=threshold, higher_is_better=higher)
    if gain <= threshold:
        return stop('%s没有严格超过改善门限，保留旧模型。' % name)
    result['decision'] = 'deploy'
    scope = '已提供的验证隔离检查通过' if evidence else '仅指标比较通过，尚未核验数据隔离'
    return stop('%s改善 %.6g，%s，建议采用候选。' % (name, gain, scope))
