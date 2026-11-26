import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from agent.run_cycle import make_initial_state, run_cycle
from drift.evaluation import prediction_metrics,partition
from records.experiment_recorder import ExperimentRecorder


def changed(a,b):
    return {'status':'drift_detected','changed_columns':[0],'drift_score':.5,'feature_details':[]}


def quiet(a,b):
    return {'status':'no_drift_detected','changed_columns':[],'drift_score':0.,'feature_details':[]}


class SafeCycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.recorder = ExperimentRecorder(Path(self.tmp.name)/'log.jsonl')
        self.recorder.__enter__()
        self.x = np.arange(40.)[:,None]
        self.gate = np.arange(100.,140.)[:,None]
        self.new = np.arange(200.,240.)[:,None]

    def tearDown(self):
        self.recorder.__exit__(None,None,None)
        self.tmp.cleanup()

    def state(self,profile='A',better=False,gate=True):
        def predict(model,x): return [model['value']]*len(x)
        def fit(model,x,y,params):
            model['value'] = 0 if better else (1 if profile=='A' else 20)
            return model
        return make_initial_state(self.x,np.zeros(40),profile=profile,
            initial_model={'value':0 if profile=='A' else 10}, predict_fn=predict,
            fit_candidate_fn=fit, train_groups=['initial']*40, detector=changed,
            validation_data=self.gate if gate else None,
            validation_labels=np.zeros(40) if gate else None,
            validation_groups=['gate']*40 if gate else None)

    def test_memorizing_current_batch_cannot_pass_separate_gate(self):
        state=self.state()
        result=run_cycle(state,self.new,np.ones(40))
        self.assertEqual(result['batch_metrics']['accuracy'],0.)
        self.assertEqual(result['decision'],'rollback')
        self.assertEqual(state['model']['value'],0)

    def test_rul_rmse_and_preupdate_predictions_survive_deployment(self):
        for profile in ('B','C'):
            state=self.state(profile,better=True)
            result=run_cycle(state,self.new,np.zeros(40),group_ids=['new']*40)
            self.assertEqual(result['decision'],'deploy')
            self.assertEqual(result['batch_score'],10.)
            self.assertEqual(result['predictions'],[10]*40)
            self.assertEqual(state['current_metrics']['rmse'],0.)

    def test_rejected_inplace_callback_cannot_mutate_incumbent(self):
        state=self.state('B')
        run_cycle(state,self.new,np.zeros(40),group_ids=['new']*40)
        self.assertEqual(state['model']['value'],10)

    def test_decision_record_failure_cannot_apply_model_or_round(self):
        state=self.state('B',better=True)
        original=state['model']
        original_ids=state['gradient_data']['ids'].copy()
        calls=[]
        def logger(info):
            calls.append(info)
            if info['phase']=='round_complete': raise OSError('simulated log failure')
            return 'started'
        with patch('agent.run_cycle.log_experiment',side_effect=logger):
            with self.assertRaises(OSError):
                run_cycle(state,self.new,np.zeros(40),group_ids=['new']*40)
        self.assertIs(state['model'],original)
        self.assertEqual(state['model']['value'],10)
        self.assertEqual(state['round'],0)
        self.assertEqual(state['gradient_data']['ids'],original_ids)
        self.assertIsNone(state['performance_reference'])
        self.assertFalse(calls[-1]['action_executed'])

    def test_initial_record_failure_prevents_training(self):
        state=self.state('B',better=True)
        state['fit_candidate_fn']=lambda *args:self.fail('no training before start record')
        with patch('agent.run_cycle.log_experiment',side_effect=OSError('disk unavailable')):
            with self.assertRaises(OSError):
                run_cycle(state,self.new,np.zeros(40),group_ids=['new']*40)
        self.assertEqual(state['round'],0)

    def test_failing_callback_cannot_mutate_incumbent(self):
        state=self.state('B')
        def failing(model,*args):
            model['value']=999
            raise RuntimeError('training failed')
        state['fit_candidate_fn']=failing
        with self.assertRaises(RuntimeError):
            run_cycle(state,self.new,np.zeros(40),group_ids=['new']*40)
        self.assertEqual(state['model']['value'],10)
        self.assertEqual(state['round'],0)

    def test_partial_custom_backend_cannot_fall_back_to_toy_retraining(self):
        with self.assertRaises(ValueError):
            make_initial_state(self.x,np.zeros(40),initial_model={'value':0},predict_fn=lambda m,x:[0]*len(x))

    def test_unlabeled_batch_requires_one_finite_scalar_prediction_per_row(self):
        for output in ([0],[[0,1]]*40,[float('nan')]*40):
            state=self.state(gate=False)
            state['predict_fn']=lambda m,x:output
            with self.assertRaises(ValueError): run_cycle(state,self.new)
            self.assertEqual(state['round'],0)

    def test_unlabeled_batch_schema_checked_even_with_custom_detector(self):
        state=self.state(gate=False)
        with self.assertRaises(ValueError): run_cycle(state,np.zeros((40,2)))

    def test_unlabeled_rul_cannot_submit_nonnumeric_predictions(self):
        state=self.state('B',gate=False)
        state['predict_fn']=lambda m,x:['invalid']*len(x)
        with self.assertRaises(ValueError): run_cycle(state,self.new)

    def test_success_commits_only_after_decision_record_returns(self):
        state=self.state('B',better=True)
        def logger(info):
            self.assertEqual(state['model']['value'],10)
            self.assertEqual(state['round'],0)
            return 'saved'
        with patch('agent.run_cycle.log_experiment',side_effect=logger):
            result=run_cycle(state,self.new,np.zeros(40),group_ids=['new']*40)
        self.assertTrue(result['state_applied'])
        self.assertEqual(state['model']['value'],0)
        self.assertEqual(state['round'],1)

    def test_returned_metrics_cannot_modify_internal_performance_anchor(self):
        state=self.state(gate=False)
        result=run_cycle(state,self.new,np.ones(40))
        expected=state['performance_reference'].copy()
        result['batch_metrics']['macro_f1']=999
        self.assertEqual(state['performance_reference'],expected)

    def test_missing_validation_does_not_train_or_claim_initial_score(self):
        state=self.state(gate=False)
        state['fit_candidate_fn']=lambda *args:self.fail('must not train without a gate')
        self.assertIsNone(state['current_score'])
        result=run_cycle(state,self.new,np.ones(40))
        self.assertFalse(result['retrain'])
        self.assertEqual(result['decision'],'keep')

    def test_identical_validation_rows_cannot_be_disguised_by_new_ids(self):
        state=self.state()
        with self.assertRaises(ValueError):
            run_cycle(state,self.gate.copy(),np.zeros(40),sample_ids=['new%d'%i for i in range(40)])

    def test_same_device_is_blocked_even_with_different_feature_rows(self):
        state=self.state('C')
        with self.assertRaises(ValueError):
            run_cycle(state,self.new,np.zeros(40),group_ids=['gate']*40)

    def test_rul_does_not_silently_use_toy_classifier(self):
        with self.assertRaises(ValueError): make_initial_state(self.x,np.zeros(40),profile='B')

    def test_initial_gate_cannot_overlap_training(self):
        with self.assertRaises(ValueError):
            make_initial_state(self.x,np.zeros(40),validation_data=self.x.copy(),validation_labels=np.zeros(40))

    def test_anchor_detects_cumulative_drop_that_adjacent_comparison_misses(self):
        state=self.state('B',gate=False)
        state['model']['value']=0
        state['detector']=quiet
        answers=[]
        for i,error in enumerate((10.,10.6,11.2)):
            answers.append(run_cycle(state,self.new+100*i,np.full(40,error),group_ids=['n%d'%i]*40))
        self.assertFalse(answers[1]['update_advice']['should_retrain'])
        self.assertTrue(answers[2]['update_advice']['should_retrain'])

    def test_metric_mismatch_or_nan_is_not_silently_scored(self):
        with self.assertRaises(ValueError): prediction_metrics([1],[1,2],'B')
        with self.assertRaises(ValueError): prediction_metrics([float('nan')],[0],'B')
        with self.assertRaises(ValueError): prediction_metrics([float('nan')],[0],'A')
        with self.assertRaises(ValueError): prediction_metrics([1e200],[0],'C')

    def test_one_string_is_not_a_sequence_of_sample_ids(self):
        with self.assertRaises(ValueError): partition([[1],[2]],[0,1],ids='ab')

    def test_bad_labels_are_rejected_before_initial_training(self):
        with self.assertRaises(ValueError): make_initial_state([[1],[2]],[0,float('nan')])

    def test_saved_validation_is_not_an_external_mutable_view(self):
        x=self.gate.copy(); y=np.zeros(40)
        state=make_initial_state(self.x,np.zeros(40),validation_data=x,validation_labels=y)
        x[:]=999; y[:]=1
        self.assertFalse(np.any(state['validation']['x']==999))
        self.assertFalse(np.any(state['validation']['y']==1))


if __name__=='__main__': unittest.main()
