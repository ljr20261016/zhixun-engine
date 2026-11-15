"""Controlled detector sanity benchmark; not industrial/hidden-test accuracy."""
import argparse
import json
from pathlib import Path
import statistics
import numpy as np
from .drift_tools import analyze_drift


def benchmark(repeats=10):
    results = []
    for seed in range(repeats):
        rng = np.random.default_rng(seed + 900)
        old = rng.normal(size=(512, 24))
        current = rng.normal(size=(512, 24))
        for scenario in ('stationary', 'mean_shift', 'variance_shift'):
            data = current.copy()
            if scenario == 'mean_shift':
                data[:, 0] += .8
            elif scenario == 'variance_shift':
                data[:, 0] *= 3
            report = analyze_drift(old, data)
            results.append({'seed': seed, 'scenario': scenario,
                            'changed_columns': report['changed_columns'],
                            'elapsed_seconds': report['elapsed_seconds']})
    summary = {}
    for scenario in ('stationary', 'mean_shift', 'variance_shift'):
        subset = [r for r in results if r['scenario'] == scenario]
        summary[scenario] = {'runs': len(subset),
                             'any_alarm_runs': sum(bool(r['changed_columns']) for r in subset),
                             'target_feature_detected_runs': sum(0 in r['changed_columns'] for r in subset),
                             'mean_seconds': statistics.mean(r['elapsed_seconds'] for r in subset)}
    return {'scope': 'synthetic independent samples only; not tuned on hidden data',
            'settings': {'rows_per_window':512,'features':24,'mean_shift':.8,'variance_scale':3,'repeats':repeats},
            'summary': summary, 'runs': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/local_records/member3_synthetic_benchmark.json'))
    args = parser.parse_args()
    result = benchmark()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(result['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
