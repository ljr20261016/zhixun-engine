import unittest
from drift.run_baseline_demo import next_learning_rate


class HistoryPolicyTests(unittest.TestCase):
    def test_initial_rate(self):
        self.assertEqual(next_learning_rate(None,.001),.001)

    def test_rejected_trained_candidate_reduces_rate(self):
        self.assertEqual(next_learning_rate({'trained':True,'decision':'rollback','learning_rate':.001},.1),.0005)

    def test_idle_round_does_not_reduce_rate(self):
        self.assertEqual(next_learning_rate({'trained':False,'decision':'keep','learning_rate':.001},.1),.001)

    def test_accepted_candidate_keeps_rate(self):
        self.assertEqual(next_learning_rate({'trained':True,'decision':'deploy','learning_rate':.001},.1),.001)

    def test_lower_bound(self):
        self.assertEqual(next_learning_rate({'trained':True,'decision':'rollback','learning_rate':1e-6},.1),1e-6)


if __name__=='__main__':
    unittest.main()
