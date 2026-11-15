"""Separate calibration/evaluation seeds for synthetic detector screening.

This checks alarm behavior, not contest scores. Autocorrelated nulls and pure
correlation changes are included to expose weaknesses of marginal KS/PSI.
"""
import argparse
from pathlib import Path
import time
import numpy as np
from .drift_tools import DriftConfig, analyze_drift
from .joint_detection import analyze_enhanced_drift, JointConfig
from .simulate_stream import write_json

CASES=('independent_null','correlated_null','mean_shift','scale_shift','correlation_flip')


def sample_case(seed,case,n=256,d=6):
    rng=np.random.default_rng(seed)
    a,b=rng.normal(size=(n,d)),rng.normal(size=(n,d))
    if case=='correlated_null':
        for data in (a,b):
            for t in range(1,n): data[t]=.85*data[t-1]+np.sqrt(1-.85**2)*data[t]
    elif case=='mean_shift': b[:,0]+=1.
    elif case=='scale_shift': b[:,0]*=2.5
    elif case=='correlation_flip':
        a[:,1]=.95*a[:,0]+.1*a[:,1]
        b[:,1]=-.95*b[:,0]+.1*b[:,1]
    elif case!='independent_null': raise ValueError('unknown case')
    return a,b


def detect(kind,a,b,threshold):
    if kind=='enhanced':
        return analyze_enhanced_drift(a,b,config=DriftConfig(min_ks_effect=threshold),
                                      joint_config=JointConfig(block_size=8))
    if kind not in ('ks','psi'):
        raise ValueError('unknown detector')
    config = DriftConfig(psi_threshold=threshold) if kind=='psi' else DriftConfig(min_ks_effect=threshold)
    report=analyze_drift(a,b,config=config)
    if kind=='psi':
        for detail in report['feature_details']:
            detail['changed'] = detail.get('psi_supports_change', False)
        changed = [d['column'] for d in report['feature_details'] if d['changed']]
        report['changed_columns'] = changed
        report['changed_fraction'] = len(changed) / report['feature_count']
        if report['evaluated_features']:
            report['status'] = 'drift_detected' if changed else 'no_drift_detected'
        report['detector_kind']='psi_only_calibrated'
        report['psi_threshold_selected']=threshold
    return report


def evaluate(kind,threshold,seeds):
    rows=[]
    for case in CASES:
        for seed in seeds:
            a,b=sample_case(seed,case)
            started=time.perf_counter()
            report=detect(kind,a,b,threshold)
            rows.append({'case':case,'seed':seed,'alarm':report['status']=='drift_detected',
                         'seconds':time.perf_counter()-started})
    return rows


def summarize(rows):
    return {case:{'alarms':sum(r['alarm'] for r in rows if r['case']==case),
                  'runs':sum(r['case']==case for r in rows),
                  'alarm_rate':float(np.mean([r['alarm'] for r in rows if r['case']==case]))}
            for case in CASES}


def run(output):
    output=Path(output)
    if output.exists(): raise ValueError('choose a new directory')
    output.mkdir(parents=True)
    plan={'calibration_seeds':list(range(10,20)),'evaluation_seeds':list(range(110,140)),
          'cases':list(CASES),'grids':{'ks':[.1,.2,.3,.4],'psi':[.2,.4,.8,1.2],
                                    'enhanced':[.1,.2,.3,.4]},
          'selection':'highest average calibration positive alarm rate among candidates with <=10% alarm rate on EACH null; if none, minimum worst-null alarm rate then highest positive rate',
          'evidence':'synthetic development calibration then disjoint random-seed evaluation, not industrial guarantee'}
    write_json(output/'plan.json',plan)
    calibration,chosen={},{}
    for kind,grid in plan['grids'].items():
        calibration[kind]=[]
        for threshold in grid:
            rows=evaluate(kind,threshold,plan['calibration_seeds'])
            stats=summarize(rows)
            worst=max(stats[c]['alarm_rate'] for c in CASES[:2])
            power=float(np.mean([stats[c]['alarm_rate'] for c in CASES[2:]]))
            calibration[kind].append({'threshold':threshold,'worst_null_rate':worst,
                                      'positive_rate':power,'cases':stats})
        candidates=calibration[kind]
        eligible=[r for r in candidates if r['worst_null_rate']<=.1]
        selected=min(eligible,key=lambda r:(-r['positive_rate'],r['threshold'])) if eligible else min(candidates,key=lambda r:(r['worst_null_rate'],-r['positive_rate'],r['threshold']))
        chosen[kind]=selected['threshold']
    write_json(output/'calibration.json',{'results':calibration,'selected':chosen})
    # Freeze selection before generating any evaluation observations.
    evaluations={}
    for kind,threshold in chosen.items():
        rows=evaluate(kind,threshold,plan['evaluation_seeds'])
        evaluations[kind]={'threshold':threshold,'cases':summarize(rows),'rows':rows,
            'mean_seconds':float(np.mean([r['seconds'] for r in rows]))}
    write_json(output/'evaluation.json',{'plan':plan,'results':evaluations})
    print('selected',chosen,flush=True)
    for kind,row in evaluations.items(): print(kind,row['cases'],flush=True)
    return chosen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    run(args.output)


if __name__=='__main__': main()
