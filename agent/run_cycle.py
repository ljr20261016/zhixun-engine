# -*- coding: utf-8 -*-
"""Safe local orchestration; official transport and Qwen integration remain external.

Default backend is the team's toy classifier. RUL/official continuation requires
an initial model and explicit predict_fn / fit_candidate_fn callbacks. A callback
receives a deep copy of the incumbent so rejected trials cannot mutate it.
"""
import copy
from models.modeling import train_model, predict_model
from drift.drift_tools import analyze_drift, build_diagnosis
from drift.evaluation import (partition, assert_isolated, prediction_metrics, evaluation_id,
                              feature_matrix, prediction_vector)
from drift.policies import assess_update, assess_candidate, metric_value
from records.log_experiment import log_experiment


def _toy_fit(incumbent, x, y, params):
    return train_model(x.tolist(), y.tolist(), params)


def make_initial_state(train_data, train_labels, params=None, *, profile='A',
                       initial_model=None, predict_fn=None, fit_candidate_fn=None,
                       train_ids=None, train_groups=None, validation_data=None,
                       validation_labels=None, validation_ids=None, validation_groups=None,
                       detector=None):
    if profile not in ('A', 'B', 'C'):
        raise ValueError('unknown task profile')
    custom_backend = any(item is not None for item in (initial_model, predict_fn, fit_candidate_fn))
    if custom_backend and any(item is None for item in (initial_model, predict_fn, fit_candidate_fn)):
        raise ValueError('custom backend requires initial model, prediction and continuation callbacks together')
    if custom_backend and (not callable(predict_fn) or not callable(fit_candidate_fn)):
        raise ValueError('prediction and continuation callbacks must be callable')
    if detector is not None and not callable(detector):
        raise ValueError('detector must be callable')
    if profile != 'A' and (initial_model is None or predict_fn is None or fit_candidate_fn is None):
        raise ValueError('RUL needs a real initial model and explicit prediction/continuation callbacks')
    train = partition(train_data, train_labels, ids=train_ids, groups=train_groups)
    validation = None
    if validation_data is not None:
        validation = partition(validation_data, validation_labels, ids=validation_ids, groups=validation_groups)
        assert_isolated(train, validation, profile)
    elif validation_labels is not None or validation_ids is not None or validation_groups is not None:
        raise ValueError('validation features are missing')
    if initial_model is None:
        initial_model = train_model(train['x'].tolist(), train['y'].tolist(), params)
    predict = predict_fn or predict_model
    metrics = prediction_metrics(predict(initial_model, validation['x']), validation['y'], profile) if validation else None
    return {'model': initial_model, 'profile': profile, 'predict_fn': predict,
            'fit_candidate_fn': fit_candidate_fn or _toy_fit, 'detector': detector or analyze_drift,
            'reference_data': train['x'], 'reference_labels': train['y'],
            'gradient_data': train, 'validation': validation,
            'current_score': metric_value(metrics, profile)[1] if metrics else None,
            'current_metrics': metrics, 'performance_reference': None, 'round': 0}


def run_cycle(state, new_data, new_labels=None, *, sample_ids=None, group_ids=None,
              budget=None, params=None):
    """Predict before update; candidates are scored only on the separate gate.

    No independent gate => keep incumbent and explicitly report why. Predictions
    used for batch reporting are never recomputed after training.
    """
    model, profile, predict = state['model'], state['profile'], state['predict_fn']
    current_x = feature_matrix(new_data)
    if current_x.shape[1] != state['gradient_data']['x'].shape[1]:
        raise ValueError('current feature schema differs from initialized schema')
    predictions = prediction_vector(predict(model, current_x), len(current_x), profile=profile).tolist()
    report = state['detector'](state['reference_data'], current_x)
    metrics = prediction_metrics(predictions, new_labels, profile) if new_labels is not None else None
    advice = assess_update(report, metrics, reference_score=state['performance_reference'],
                           profile=profile, labels_available=new_labels is not None, budget=budget)
    diagnosis = build_diagnosis(report)
    need = advice['should_retrain']
    decision, reason, candidate_metrics, gate = 'keep', advice['reason'], None, None
    trained = False
    # Stage changes until the decision record returns successfully. A rejected
    # trial, callback failure or logging failure must not change the incumbent.
    pending = dict(state)
    if need and state['validation'] is None:
        reason = '缺少独立验证集，只报告变化和建议，不训练或替换候选。'
    if need and state['validation'] is not None:
        current = partition(current_x, new_labels, ids=sample_ids, groups=group_ids)
        validation = state['validation']
        assert_isolated(current, validation, profile)
        historical = state['gradient_data']
        assert_isolated(historical, validation, profile)
        ids = sorted(set(historical['ids']) | set(current['ids']))
        train_groups = sorted(set(historical['groups'] or []) | set(current['groups'] or []))
        old_metrics = prediction_metrics(predict(model, validation['x']), validation['y'], profile)
        log_experiment({'phase': 'experiment_started', 'round': state['round'] + 1,
                        'profile': profile, 'training_ids': current['ids'],
                        'validation_id': evaluation_id(validation)})
        candidate = state['fit_candidate_fn'](copy.deepcopy(model), current['x'], current['y'], params or {})
        trained = True
        candidate_metrics = prediction_metrics(predict(candidate, validation['x']), validation['y'], profile)
        gate_id = evaluation_id(validation)
        gate = assess_candidate(old_metrics, candidate_metrics, profile=profile,
                                old_evaluation_id=gate_id, new_evaluation_id=gate_id,
                                train_ids=ids, validation_ids=validation['ids'],
                                train_group_ids=train_groups if profile != 'A' else None,
                                validation_group_ids=validation['groups'] if profile != 'A' else None)
        decision, reason = gate['decision'], gate['reason']
        pending['gradient_data'] = {**historical, 'ids':ids,
            'fingerprints':sorted(set(historical['fingerprints']) | set(current['fingerprints']))}
        if profile != 'A':
            pending['gradient_data']['groups'] = train_groups
        if decision == 'deploy':
            pending['model'], pending['reference_data'] = candidate, current['x']
            pending['reference_labels'] = current['y']
            pending['current_metrics'] = copy.deepcopy(candidate_metrics)
            pending['current_score'] = metric_value(candidate_metrics, profile)[1]
    # Anchor a model's first observed batch rather than only the adjacent batch.
    if decision == 'deploy':
        pending['performance_reference'] = None
    elif state['performance_reference'] is None and metrics is not None:
        pending['performance_reference'] = copy.deepcopy(metrics)
    pending['round'] = state['round'] + 1
    batch_score = metric_value(metrics, profile)[1] if metrics else None
    record_id = log_experiment({'phase': 'round_complete', 'round': pending['round'], 'profile': profile,
        'record_scope':'decision; in-memory state commit follows successful log return',
        'action_executed':False,
        'predictions_before_update': predictions, 'batch_metrics': metrics,
        'drift_score': report['drift_score'], 'changed_columns': report['changed_columns'],
        'diagnosis': diagnosis, 'update_advice': advice, 'trained': trained,
        'candidate_gate_metrics': candidate_metrics, 'gate': gate, 'decision': decision, 'decision_reason': reason})
    state.update(pending)
    return {'predictions': predictions, 'drift_report': report, 'diagnosis': diagnosis['summary'],
            'batch_score': batch_score, 'batch_metrics': metrics, 'retrain': trained,
            'update_advice': advice, 'decision': decision, 'decision_reason': reason,
            'record_id': record_id, 'state_applied':True}
