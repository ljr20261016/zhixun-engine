"""Generate an agent-readable baseline monitoring report without training."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import json
from pathlib import Path
from .baseline_adapter import BaselineBundle
from .drift_tools import analyze_drift, build_diagnosis
from .policies import assess_update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['A', 'B', 'C'], default='A')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    bundle = BaselineBundle(args.profile)
    drift = analyze_drift(bundle.train['x'], bundle.validation['x'], feature_names=bundle.feature_names)
    current = bundle.evaluate(bundle.initial_model)
    report = {
        'profile': args.profile, 'scope': 'public_train_vs_validation_development_only',
        'drift': drift, 'diagnosis': build_diagnosis(drift), 'metrics': current,
        'update_advice': assess_update(drift, current, profile=args.profile, labels_available=True),
        'input_schema': bundle.feature_names, 'validation_id': bundle.validation['sha256'],
        'official_scoring_ready': False,
    }
    raw = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(raw, encoding='utf-8')
        print(args.output.resolve())
    else:
        print(raw)


if __name__ == '__main__':
    main()
