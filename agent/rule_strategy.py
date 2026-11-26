"""School-stage deterministic experiment planner. Not an LLM or contest rule."""
from drift.policies import assess_update


def plan_experiment(report, metrics, history, *, profile, remaining):
    """Read completed results to select the next bounded learning-rate trial."""
    advice = assess_update(report, metrics, profile=profile,
                           labels_available=True, budget={'rounds_remaining': remaining})
    if remaining <= 0:
        return {'train': False, 'reason': 'Local candidate budget exhausted', 'advice': advice}
    trials = [row for row in history if row['plan']['train']]
    if not trials:
        # A declared initial exploration, never represented as detected drift.
        rate = 0.0003
        reason = 'First public-split calibration trial; no prior experiment exists'
    else:
        if not advice['should_retrain']:
            return {'train': False, 'reason': 'No current drift/performance evidence for another trial',
                    'advice': advice}
        previous = trials[-1]
        last_rate = previous['plan']['params']['learning_rate']
        if previous['decision'] == 'deploy':
            rate = last_rate
            reason = 'Previous trial improved the gate; continue conservatively at the same rate'
        else:
            rate = last_rate / 3
            reason = 'Previous trial was rejected; reduce learning rate to limit update size'
    return {'train': True, 'reason': reason, 'advice': advice,
            'params': {'learning_rate': max(1e-6, min(rate, 0.05)),
                       'epochs': 1, 'batch_size': 128},
            'strategy': 'school_rules_v1'}
