import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from drift.simulate_stream import make_split, sensor_offset, severity, classification_metrics
from drift.baseline_adapter import BaselineBundle


class StreamProtocolTests(unittest.TestCase):
    def test_disjoint_source_partitions_cover_only_permitted_rows(self):
        labels=np.repeat(np.arange(6),100)
        split=make_split(labels,11)
        parts=[set(split['initial']),set(split['gate']),*(set(p) for p in split['stream'])]
        self.assertEqual(set.union(*parts),set(range(600)))
        for i in range(len(parts)):
            for j in range(i): self.assertFalse(parts[i]&parts[j])
        self.assertGreaterEqual(min(map(len,split['stream'])),30)

    def test_partition_reproducibility(self):
        labels=np.repeat(np.arange(6),100)
        self.assertEqual(make_split(labels,11),make_split(labels,11))
        self.assertNotEqual(make_split(labels,11),make_split(labels,22))

    def test_small_data_is_not_silently_turned_into_ten_tiny_batches(self):
        with self.assertRaises(ValueError): make_split(np.repeat(np.arange(6),10),11)

    def test_synthetic_offsets_are_declared_and_do_not_mutate_original(self):
        original=np.ones((50,24))
        shifted=sensor_offset(original,np.ones(24),2.)
        np.testing.assert_array_equal(original,np.ones((50,24)))
        np.testing.assert_array_equal(shifted[:,:16],np.full((50,16),3.))
        np.testing.assert_array_equal(shifted[:,16:],original[:,16:])

    def test_change_schedule_is_fixed(self):
        self.assertEqual([severity('abrupt_offset',i,5) for i in range(1,6)],[0.,0.,2.,2.,2.])
        self.assertEqual([severity('gradual_offset',i,5) for i in range(1,6)],[0.,.5,1.,1.5,2.])

    def test_report_scores_use_supplied_frozen_predictions(self):
        self.assertEqual(classification_metrics([0,1],[0,1])['macro_f1'],1.)
        self.assertEqual(classification_metrics([1,0],[0,1])['macro_f1'],0.)

    @unittest.skipUnless(Path('baseline/cpu-a-guide-20261110-v1/checkpoint.npz').exists(),'baseline not present')
    def test_simulation_does_not_read_official_validation(self):
        original=Path.read_bytes
        def guarded(path):
            if path.name=='validation.jsonl':
                raise AssertionError('simulation touched official validation')
            return original(path)
        with patch.object(Path,'read_bytes',guarded):
            bundle=BaselineBundle('A',load_validation=False)
        self.assertIsNone(bundle.validation)
        with self.assertRaises(ValueError): bundle.evaluate(bundle.initial_model)


if __name__=='__main__':
    unittest.main()
