import importlib
import json
from pathlib import Path
import tempfile
from concurrent.futures import ThreadPoolExecutor
import unittest

import numpy as np
from drift.drift_tools import DriftConfig, analyze_drift, check_drift, diagnose, gate_decision, should_retrain
from drift.policies import assess_candidate, assess_update, metric_value
from records.experiment_recorder import ExperimentRecorder, append_record, read_records
from records.log_experiment import log_experiment


class DriftTests(unittest.TestCase):
    def setUp(self):
        self.old = np.random.default_rng(10).normal(size=(500, 4))

    def test_identical_data_is_not_flagged(self):
        report = check_drift(self.old.tolist(), self.old.tolist())
        self.assertEqual(report['changed_columns'], [])
        self.assertEqual(report['drift_score'], 0)
        json.dumps(report, allow_nan=False)

    def test_single_feature_location_shift_and_names(self):
        current = self.old.copy()
        current[:, 2] += 3
        report = analyze_drift(self.old, current, feature_names=['a','b','c','d'])
        self.assertEqual(report['changed_columns'], [2])
        self.assertEqual(report['feature_details'][2]['feature'], 'c')
        self.assertGreater(report['feature_details'][2]['psi'], .2)
        self.assertNotIn('确定是传感器老化', diagnose(report, -.2))

    def test_equal_mean_variance_shift_was_missed_by_prototype(self):
        old = np.array([[-1.], [1.]] * 200)
        new = old * 10
        self.assertEqual(float(old.mean()), float(new.mean()))
        self.assertEqual(check_drift(old, new)['changed_columns'], [0])

    def test_constant_features_and_out_of_reference_range(self):
        report = check_drift(np.zeros((100, 2)), np.c_[np.ones(100), np.zeros(100)])
        self.assertEqual(report['changed_columns'], [0])
        self.assertGreater(report['feature_details'][0]['psi'], 0)
        json.dumps(report, allow_nan=False)

    def test_small_sample_is_unknown_not_no_drift(self):
        report = check_drift([[0]] * 4, [[100]] * 4)
        self.assertEqual(report['status'], 'insufficient_data')
        self.assertFalse(should_retrain(report, .1)[0])

    def test_missing_data_report_remains_json_safe_and_blocks_training(self):
        current = self.old.copy()
        current[:100, 0] = np.nan
        current[100, 0] = np.inf
        report = check_drift(self.old, current)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report['data_quality']['invalid_values']['current'], 101)
        self.assertIn(0, report['data_quality']['changed_invalid_rate_columns'])
        self.assertFalse(assess_update(report, {'macro_f1': .5}, labels_available=True)['should_retrain'])

    def test_all_invalid_column_is_insufficient(self):
        current = np.full((100, 1), np.nan)
        report = check_drift(np.ones((100, 1)), current)
        self.assertEqual(report['status'], 'insufficient_data')
        self.assertEqual(report['insufficient_columns'], [0])

    def test_sample_cap_is_enforced(self):
        report = analyze_drift(self.old, self.old, config=DriftConfig(max_samples=64))
        self.assertEqual(report['feature_details'][0]['reference_samples'], 64)

    def test_invalid_shapes_and_schema_fail_explicitly(self):
        for old, new in [([], []), ([[1,2]], [[1]]), ([[1], [1,2]], [[1]])]:
            with self.assertRaises(ValueError):
                check_drift(old, new)
        with self.assertRaises(ValueError):
            analyze_drift(self.old, self.old, feature_names=['same'] * 4)

    def test_invalid_configuration_is_rejected(self):
        for kwargs in [{'min_samples':1}, {'max_samples':2}, {'alpha':0}, {'bins':1}]:
            with self.assertRaises(ValueError):
                DriftConfig(**kwargs)

    def test_multiple_testing_adjustment_and_effect_size_are_both_applied(self):
        report = analyze_drift(self.old, self.old + .01)
        for d in report['feature_details']:
            self.assertGreaterEqual(d['adjusted_pvalue'], d['pvalue'])
        self.assertEqual(report['changed_columns'], [])


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.quiet = {'changed_columns': [], 'status':'no_drift_detected', 'insufficient_columns': []}
        self.changed = {'changed_columns':[0], 'status':'drift_detected', 'insufficient_columns': []}
        self.evidence = dict(old_evaluation_id='same-validation-hash',new_evaluation_id='same-validation-hash',train_ids=['t1','t2'],validation_ids=['v1'],train_group_ids=['device1'],validation_group_ids=['device2'])

    def test_metric_primary_direction(self):
        self.assertEqual(metric_value({'accuracy':.9,'macro_f1':.7}, 'A'), ('macro_f1', .7, True))
        self.assertEqual(metric_value({'mae':2,'rmse':3}, 'B'), ('rmse', 3., False))
        with self.assertRaises(ValueError):
            metric_value(3., 'B')
        with self.assertRaises(ValueError):
            metric_value({'metric_name':'rmse','value':3,'higher_is_better':True})

    def test_f1_and_rmse_gates(self):
        self.assertEqual(gate_decision({'macro_f1':.7},{'macro_f1':.8})[0], 'deploy')
        self.assertEqual(gate_decision({'rmse':10},{'rmse':8})[0], 'deploy')
        self.assertEqual(gate_decision({'rmse':10},{'rmse':12})[0], 'rollback')

    def test_equal_score_is_not_a_reason_to_replace(self):
        self.assertEqual(gate_decision(.8, .8)[0], 'rollback')
        self.assertIn('尚未核验数据隔离',gate_decision(.7,.8)[1])

    def test_invalid_or_mismatched_scores_fail_closed(self):
        for old, new in [(.8, float('nan')), (.8, float('inf')), (.8, True), ({'rmse':10},{'accuracy':.9}), ({'rmse':10},{'rmse':-1})]:
            self.assertEqual(gate_decision(old, new)[0], 'rollback')

    def test_gate_requires_comparable_validation_and_isolation(self):
        self.assertEqual(assess_candidate(.7,.8)['decision'], 'rollback')
        self.assertEqual(assess_candidate(.7,.8,**self.evidence)['decision'], 'deploy')
        evidence={**self.evidence,'new_evaluation_id':'different'}
        self.assertEqual(assess_candidate(.7,.8,**evidence)['decision'], 'rollback')
        evidence={**self.evidence,'validation_ids':['t1']}
        self.assertEqual(assess_candidate(.7,.8,**evidence)['decision'], 'rollback')

    def test_history_degradation_can_veto_new_window_gain(self):
        result=assess_candidate({'rmse':10},{'rmse':8},profile='B',historical_old={'rmse':10},historical_new={'rmse':12},**self.evidence)
        self.assertEqual(result['decision'], 'rollback')
        self.assertTrue(result['history_checked'])

    def test_minimum_gain_is_enforced(self):
        result=assess_candidate(.7,.71,min_absolute_gain=.02,**self.evidence)
        self.assertEqual(result['decision'], 'rollback')

    def test_same_device_different_samples_still_cannot_cross_splits(self):
        evidence = {**self.evidence, 'validation_group_ids':['device1']}
        self.assertEqual(assess_candidate({'rmse':10},{'rmse':8},profile='B',**evidence)['decision'],'rollback')
        evidence = {k:v for k,v in self.evidence.items() if not k.endswith('group_ids')}
        self.assertEqual(assess_candidate({'rmse':10},{'rmse':8},profile='B',**evidence)['decision'],'rollback')

    def test_ids_must_be_lists_not_a_single_string(self):
        evidence = {**self.evidence, 'train_ids':'t1'}
        self.assertEqual(assess_candidate(.7,.8,**evidence)['decision'],'rollback')

    def test_no_labels_or_no_budget_prevents_attempt(self):
        self.assertFalse(assess_update(self.changed, .5)['should_retrain'])
        self.assertFalse(assess_update(self.changed,.5,labels_available=True,budget={'rounds_remaining':0})['should_retrain'])
        self.assertFalse(assess_update(self.changed,.5,labels_available=True,budget={'training_seconds_remaining':1,'estimated_training_seconds':2})['should_retrain'])

    def test_regression_deterioration_without_feature_shift(self):
        result=assess_update(self.quiet,{'rmse':130},reference_score={'rmse':100},profile='C',labels_available=True)
        self.assertTrue(result['should_retrain'])
        self.assertIn('performance_drop',result['signals'])

    def test_stable_metrics_and_features_keep_model(self):
        self.assertFalse(assess_update(self.quiet,{'macro_f1':.8},reference_score={'macro_f1':.8},profile='A',labels_available=True)['should_retrain'])

    def test_unknown_and_mixed_metrics_do_not_trigger_retraining(self):
        self.assertFalse(assess_update(self.changed,None,labels_available=True)['should_retrain'])
        self.assertFalse(assess_update(self.changed,{'rmse':3},reference_score={'accuracy':.7},labels_available=True)['should_retrain'])


class RecordTests(unittest.TestCase):
    def test_legacy_interface_and_unicode_numpy(self):
        module=importlib.import_module('records.log_experiment')
        previous=module._LOG_FILE
        try:
            with tempfile.TemporaryDirectory() as d:
                module._LOG_FILE=str(Path(d)/'log.jsonl')
                self.assertEqual(log_experiment({'reason':'保留','value':np.float64(.3)}),'exp-001')
                self.assertEqual(log_experiment({'value':np.array([1,2])}),'exp-002')
                records=read_records(module._LOG_FILE)
                self.assertEqual(records[0]['info']['reason'],'保留')
                self.assertIn('recorded_at_utc',records[0])
        finally:
            module._LOG_FILE=previous

    def test_concurrent_appends_have_unique_ids(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'log.jsonl'
            with ThreadPoolExecutor(max_workers=4) as pool:
                ids=list(pool.map(lambda n:append_record(p,{'n':n})['record_id'],range(20)))
            self.assertEqual(len(set(ids)),20)
            self.assertEqual(len(read_records(p)),20)

    def test_bad_record_does_not_partially_append(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'log.jsonl'
            append_record(p,{'ok':1})
            before=p.read_bytes()
            with self.assertRaises(ValueError):
                append_record(p,{'bad':float('nan')})
            self.assertEqual(p.read_bytes(),before)

    def test_corrupt_existing_log_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'log.jsonl'
            p.write_text('{bad',encoding='utf-8')
            with self.assertRaises(ValueError):
                append_record(p,{'ok':1})

    def test_valid_last_line_without_newline_is_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'log.jsonl'
            p.write_text('{"record_id":"exp-001","info":{}}',encoding='utf-8')
            append_record(p,{'n':2})
            self.assertEqual(len(read_records(p)),2)

    def test_context_routes_existing_log_function(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'log.jsonl'
            with ExperimentRecorder(p):
                self.assertEqual(log_experiment({'phase':'history_read'}),'exp-001')
            self.assertEqual(read_records(p)[0]['info']['phase'],'history_read')

    def test_fake_sdk_failure_is_not_silenced(self):
        class Broken:
            def Text(self,value): return value
            def log(self,*args,**kwargs): raise RuntimeError('backend unavailable')
        with tempfile.TemporaryDirectory() as d:
            recorder=ExperimentRecorder(Path(d)/'log.jsonl')
            recorder._entered=True
            recorder._sdk=Broken()
            with self.assertRaises(RuntimeError):
                recorder.log({'phase':'experiment'})
            self.assertEqual(len(read_records(recorder.log_file)),1)
            self.assertTrue((Path(d)/'recording_errors.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
