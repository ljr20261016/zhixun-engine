import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
import numpy as np
from drift.simulate_profiles import grouped_split,group_vector
from drift.baseline_adapter import BaselineBundle
from drift.compare_detectors import sample_case, detect


class ProfileSimulationTests(unittest.TestCase):
    def test_psi_report_agrees_with_its_selected_threshold(self):
        a,b=sample_case(111,'mean_shift')
        report=detect('psi',a,b,100.)
        self.assertEqual(report['changed_columns'],[])
        self.assertEqual(report['changed_fraction'],0.)
        self.assertFalse(any(d['changed'] for d in report['feature_details']))
        self.assertEqual(report['configuration']['psi_threshold'],100.)

    def test_psi_insufficient_samples_remain_unknown(self):
        a=np.ones((5,2))
        self.assertEqual(detect('psi',a,a,.2)['status'],'insufficient_data')

    def test_whole_device_isolation_and_cap(self):
        groups=['d%d'%i for i in range(12) for _ in range(100)]
        split=grouped_split(groups,123,16)
        parts=[split['initial'],split['gate'],*split['stream']]
        seen=set()
        for part in parts:
            devices={groups[i] for i in part}
            self.assertFalse(devices&seen)
            seen|=devices
            for device in devices: self.assertLessEqual(sum(groups[i]==device for i in part),16)
        self.assertEqual(seen,set(groups))
        self.assertEqual(split,grouped_split(groups,123,16))

    def test_cannot_randomly_split_a_few_devices_into_fake_independent_cohorts(self):
        with self.assertRaises(ValueError): grouped_split(['a']*100+['b']*100,1,20)

    def test_synthetic_cases_reproducible_and_shape_valid(self):
        for case in ('independent_null','correlated_null','mean_shift','scale_shift','correlation_flip'):
            a,b=sample_case(111,case)
            aa,bb=sample_case(111,case)
            np.testing.assert_array_equal(a,aa); np.testing.assert_array_equal(b,bb)
            self.assertEqual(a.shape,(256,6))

    @unittest.skipUnless(Path('baseline/cpu-b-rul-20261110-v1/checkpoint.npz').exists(),'baseline not present')
    def test_rul_groups_come_only_from_training_file(self):
        original=Path.open
        def guarded(path,*args,**kwargs):
            if path.name=='validation.jsonl': raise AssertionError('official validation opened')
            return original(path,*args,**kwargs)
        with patch.object(Path,'open',guarded):
            bundle=BaselineBundle('B',load_validation=False)
            groups=group_vector(bundle)
        self.assertEqual(len(groups),len(bundle.train['ids']))
        self.assertEqual(len(set(groups)),9)


if __name__=='__main__': unittest.main()
