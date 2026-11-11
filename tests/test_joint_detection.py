import unittest
import numpy as np
from drift.joint_detection import JointConfig, analyze_enhanced_drift, correlation_change
from drift.drift_tools import analyze_drift, build_diagnosis
from drift.policies import assess_update


class JointDetectionTests(unittest.TestCase):
    def test_correlation_flip_is_detected_with_identical_marginals(self):
        z=np.random.default_rng(123).normal(size=256)
        a=np.c_[z,z]
        b=np.c_[z,-z]
        # Exact marginal equality, not merely a random nonsignificant KS outcome.
        b[:,1]=np.sort(z)[np.argsort(np.argsort(-z))]
        marginal=analyze_drift(a,b)
        self.assertEqual(marginal['changed_columns'],[])
        enhanced=analyze_enhanced_drift(a,b)
        self.assertTrue(enhanced['joint_drift']['changed'])
        self.assertIn('相关关系',build_diagnosis(enhanced)['summary'])
        advice=assess_update(enhanced,{'macro_f1':.8},profile='A',labels_available=True)
        self.assertIn('feature_relationship_change',advice['signals'])

    def test_identical_and_constant_inputs_are_not_joint_drift(self):
        for a in (np.ones((128,3)),np.random.default_rng(1).normal(size=(128,3))):
            self.assertFalse(correlation_change(a,a)['changed'])

    def test_resource_caps_and_determinism(self):
        a=np.random.default_rng(2).normal(size=(600,20))
        cfg=JointConfig(max_rows=64,max_features=4,block_size=4,permutations=39)
        first=correlation_change(a,a+1,config=cfg)
        self.assertEqual(first,correlation_change(a,a+1,config=cfg))
        self.assertEqual(first['reference_rows'],64)
        self.assertEqual(len(first['tested_columns']),4)

    def test_missing_and_tiny_samples_are_unknown(self):
        self.assertEqual(correlation_change(np.ones((8,2)),np.ones((8,2)))['status'],'insufficient_data')
        self.assertEqual(correlation_change(np.ones((80,2)),np.full((80,2),np.nan))['status'],'invalid_data')

    def test_diagnosis_has_descriptive_patterns_without_claiming_causation(self):
        a=np.random.default_rng(4).normal(size=(200,3))
        report=analyze_drift(a,a+3)
        diagnosis=build_diagnosis(report)
        self.assertFalse(diagnosis['causal_claim'])
        self.assertIn('均值上移',diagnosis['patterns'][0]['patterns'])

    def test_bad_joint_configuration_is_rejected(self):
        for args in ({'permutations':1},{'block_size':0},{'max_features':1},{'seed':-1}):
            with self.assertRaises(ValueError): JointConfig(**args)


if __name__=='__main__': unittest.main()
