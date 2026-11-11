"""Optional real-package contract tests; skip when baseline files are not installed."""
from pathlib import Path
import unittest

from drift.baseline_adapter import BaselineBundle

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT/'baseline/cpu-a-guide-20261110-v1/checkpoint.npz').exists() and
                     (ROOT/'baseline/cpu-b-rul-20261110-v1/checkpoint.npz').exists(), 'official baseline packages not present')
class BaselineAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = BaselineBundle('A')
        cls.b = BaselineBundle('B')

    def test_b_regression_is_not_cached_legacy_classification(self):
        self.assertEqual(self.b.initial_model.meta['task'], 'regression')
        self.assertEqual(self.b.initial_model.meta['target_unit'], 'minutes')
        self.assertNotEqual(self.a.model_module.__name__, self.b.model_module.__name__)

    def test_original_validation_metrics_match(self):
        self.assertAlmostEqual(self.a.evaluate(self.a.initial_model)['macro_f1'], .7140297220788709)
        self.assertAlmostEqual(self.b.evaluate(self.b.initial_model)['rmse'], 681.1598326043113)

    def test_feature_names_follow_checkpoint_schema(self):
        self.assertEqual(self.a.feature_names[0], 'inputs.features[0]')
        self.assertEqual(len(self.b.feature_names), 34)
        self.assertEqual(self.b.feature_names[0], 'inputs.features.horizontal.band1_energy_0_2k')

    def test_inputs_only_does_not_require_or_use_answers(self):
        import json
        row = json.loads((self.a.path/'public/validation.jsonl').read_text(encoding='utf-8').splitlines()[0])
        matrix = self.a.input_matrix([{'inputs':row['inputs']}])
        self.assertEqual(matrix.shape, (1,128))
        self.assertEqual(matrix.tolist()[0], row['inputs']['features'])

    def test_devices_and_sample_ids_do_not_cross_splits(self):
        self.assertFalse(self.b.train_groups & self.b.validation_groups)
        self.assertFalse(set(self.b.train['ids']) & set(self.b.validation['ids']))


if __name__ == '__main__':
    unittest.main()
