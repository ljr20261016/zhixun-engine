"""Orchestration contract tests with explicitly synthetic model fixtures.

These verify bookkeeping, real team gate/recorder/selection integration and
recovery behavior. They do not establish official model accuracy or training.
"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent.school_workflow import run_workflow, completed_history
from records.experiment_recorder import read_records, append_record
from records.durable_selection import digest


class SyntheticAPI:
    def __init__(self, context, scores):
        self.context, self.scores, self.calls = context, scores, []

    def load_model(self, path):
        return json.loads(Path(path).read_text())

    def evaluate_model(self, model, data):
        if data != self.context.validation_path:
            raise AssertionError('wrong evaluation file')
        return ({'macro_f1': model['score'], 'accuracy': model['score']}
                if self.context.profile == 'A' else {'rmse': model['score'], 'mae': model['score']})

    def train_model(self, task, train_path, config, checkpoint):
        if train_path != self.context.train_path or config['eval_data'] != self.context.validation_path:
            raise AssertionError('training and validation files were mixed')
        root = Path(config['run_dir']) / task
        root.mkdir(parents=True, exist_ok=True)
        from models.model_module.train import _reserve_attempt
        n, output = _reserve_attempt(root, config['round_limit'])
        self.calls.append({'parent': digest(checkpoint), 'config': dict(config)})
        parent = self.load_model(checkpoint)
        candidate = output / 'checkpoint.npz'
        candidate.write_text(json.dumps({'score': self.scores[n-1]}))
        return {'status': 'success', 'profile': self.context.profile, 'checkpoint': str(candidate),
                'checkpoint_sha256': digest(candidate), 'base_checkpoint_sha256': digest(checkpoint),
                'validation_sha256': 'synthetic-validation-file',
                'metrics_before': self.evaluate_model(parent, config['eval_data']),
                'metrics': self.evaluate_model(self.load_model(candidate), config['eval_data'])}


class SyntheticContext:
    task, profile = 'gas', 'A'

    def __init__(self, root, scores=(.6, .4, .65), changed=True):
        self.initial = root / 'synthetic-initial.npz'
        self.initial.write_text(json.dumps({'score': .5}))
        self.train_path, self.validation_path = root/'train.jsonl', root/'validation.jsonl'
        self.train = {'ids': ['training-1']}
        self.validation = {'ids': ['gate-1']}
        self.train_groups, self.validation_groups = ['train-batch'], ['gate-batch']
        self.identity = {'scope': 'synthetic fixture, NOT an official package',
                         'task': 'gas', 'initial_sha256': digest(self.initial)}
        self.api = SyntheticAPI(self, scores)
        self.changed = changed

    def metrics(self, checkpoint):
        return self.api.evaluate_model(self.api.load_model(checkpoint), self.validation_path)

    def evidence(self):
        return {'status': 'drift_detected' if self.changed else 'no_drift_detected',
                'changed_columns': [0] if self.changed else [], 'drift_score': .4 if self.changed else 0.}


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.context = SyntheticContext(self.root)
        self.output = self.root / 'run'

    def tearDown(self):
        self.temp.cleanup()

    def test_full_bridge_gate_records_and_history_dependent_parameters(self):
        result = run_workflow(self.context, self.output)
        self.assertEqual([r['decision'] for r in result['rounds']], ['deploy', 'rollback', 'deploy'])
        self.assertAlmostEqual(result['selected_metrics']['macro_f1'], .65)
        self.assertEqual(result['static_metrics']['macro_f1'], .5)
        self.assertTrue(result['three_experiment_cycles_completed'])
        self.assertFalse(result['official_evaluation_completed'])
        self.assertEqual(self.context.api.calls[2]['parent'], self.context.api.calls[1]['parent'])
        rates = [r['plan']['params']['learning_rate'] for r in result['rounds']]
        self.assertAlmostEqual(rates[0], .0003)
        self.assertAlmostEqual(rates[1], .0003)
        self.assertAlmostEqual(rates[2], .0001)
        events = read_records(self.output/'events.jsonl')
        reads = [r['info'] for r in events if r['info']['phase']=='history_read']
        self.assertEqual([r['completed_rounds'] for r in reads], [0,1,2])
        self.assertEqual([len(r['source_record_ids']) for r in reads], [1,2,3])

    def test_rul_direction_and_device_evidence_use_the_real_gate(self):
        for task, profile in [('bearing','B'), ('cmapss','C')]:
            with self.subTest(task=task):
                context = SyntheticContext(self.root, scores=(8.,12.,7.))
                context.task, context.profile = task, profile
                context.initial.write_text(json.dumps({'score':10.}))
                context.identity.update(task=task, initial_sha256=digest(context.initial))
                result = run_workflow(context, self.root/task)
                self.assertEqual([r['decision'] for r in result['rounds']], ['deploy','rollback','deploy'])
                self.assertEqual(result['static_metrics']['rmse'], 10.)
                self.assertEqual(result['selected_metrics']['rmse'], 7.)

    def test_completed_restart_does_not_train_again_or_reset_budget(self):
        original = run_workflow(self.context, self.output)
        result = run_workflow(self.context, self.output)
        self.assertEqual(len(self.context.api.calls), 3)
        self.assertEqual(result['selected_checkpoint'], original['selected_checkpoint'])
        self.assertEqual(len(list((self.output/'attempts/gas').glob('attempt-*'))), 3)

    def test_completed_restart_does_not_open_an_empty_recorder_session(self):
        run_workflow(self.context, self.output)
        before=(self.output/'events.jsonl').read_bytes()
        with patch('agent.school_workflow.ExperimentRecorder',
                   side_effect=AssertionError('Completed run must not create a recorder or SDK session')):
            result=run_workflow(self.context,self.output)
        self.assertEqual(result['completed_rounds'],3)
        self.assertEqual(len(self.context.api.calls),3)
        self.assertEqual((self.output/'events.jsonl').read_bytes(),before)

    def test_candidate_budget_exhaustion_keeps_model(self):
        result = run_workflow(self.context, self.output, rounds=4, local_attempt_limit=2)
        self.assertEqual(len(self.context.api.calls), 2)
        self.assertEqual([r['decision'] for r in result['rounds']], ['deploy','rollback','keep','keep'])
        self.assertFalse(result['three_experiment_cycles_completed'])

    def test_no_evidence_after_initial_exploration_skips_further_training(self):
        self.context.changed = False
        result = run_workflow(self.context, self.output, rounds=4)
        self.assertEqual(len(self.context.api.calls), 1)
        self.assertEqual(result['experiment_rounds'], 1)
        self.assertFalse(result['three_experiment_cycles_completed'])

    def test_failed_training_result_is_not_a_completed_experiment(self):
        from records.durable_selection import digest
        def fail(task, data, config, parent):
            return {'profile':'A', 'status':'failed', 'base_checkpoint_sha256':digest(parent),
                    'failure_reason':'synthetic numerical failure'}
        with patch.object(self.context.api, 'train_model', side_effect=fail):
            result = run_workflow(self.context, self.output)
        self.assertEqual([r['decision'] for r in result['rounds']], ['failed']*3)
        self.assertFalse(result['three_experiment_cycles_completed'])

    def test_changed_run_identity_cannot_reset_state(self):
        run_workflow(self.context, self.output)
        self.context.identity['task'] = 'different'
        with self.assertRaisesRegex(ValueError, 'inputs/config changed'):
            run_workflow(self.context, self.output)
        self.assertEqual(len(self.context.api.calls), 3)

    def test_training_failure_stops_restart_without_duplicate_training(self):
        with patch.object(self.context.api, 'train_model', side_effect=OSError('fixture failure')):
            with self.assertRaises(OSError):
                run_workflow(self.context, self.output)
        with self.assertRaisesRegex(RuntimeError, 'Incomplete round'):
            run_workflow(self.context, self.output)
        self.assertEqual(len(self.context.api.calls), 0)

    def test_partial_artifacts_without_manifest_are_not_treated_as_new_run(self):
        self.output.mkdir()
        append_record(self.output/'events.jsonl', {'phase':'test'})
        with self.assertRaisesRegex(ValueError, 'Existing artifacts'):
            run_workflow(self.context, self.output)

    def test_orphan_or_duplicate_rounds_are_rejected(self):
        with self.assertRaises(RuntimeError):
            completed_history([{'record_id':'one','info':{'phase':'workflow_round_started','round':1}}])
        rows = [{'record_id':'s','info':{'phase':'workflow_round_started','round':1}},
                {'record_id':'d','info':{'phase':'workflow_round_complete','round':1,'start_record_id':'wrong'}}]
        with self.assertRaisesRegex(ValueError, 'does not match'):
            completed_history(rows)

    def test_round_count_and_budget_are_bounded(self):
        for kwargs in ({'rounds':11}, {'rounds':True}, {'local_attempt_limit':0}):
            with self.assertRaises(ValueError):
                run_workflow(self.context, self.output, **kwargs)


if __name__ == '__main__':
    unittest.main()
