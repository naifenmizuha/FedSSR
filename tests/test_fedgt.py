import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import TensorDataset
import toml

from src.mozi.aggregation import (
    aggregate, fedgt_assignment, fedgt_decode, fedgt_group_tests,
)
from src.mozi.experiment import Experiment, ExperimentConfig


class FedGTTests(unittest.TestCase):
    def test_design_and_single_attacker_recovery(self):
        matrix = fedgt_assignment()
        np.testing.assert_array_equal(matrix.sum(axis=1), np.full(8, 4))
        for attacker in range(15):
            keep, count, llrs = fedgt_decode(matrix[:, attacker])
            # The authors' lookup depends on the number of negative pools.
            expected = [5, 5, 5, 4, 3, 3, 2, 1, 0][int((matrix[:, attacker] == 0).sum())]
            self.assertEqual(count, expected)
            self.assertIn(attacker, np.flatnonzero(~keep))
            self.assertEqual((~keep).sum(), count)
            self.assertTrue(np.isfinite(llrs).all())

    def test_posterior_matches_direct_probability_sum(self):
        tests = np.array([1, 0, 1, 1, 0, 1, 0, 0])
        keep, count, llrs = fedgt_decode(tests)
        mass0, mass1 = np.zeros(15), np.zeros(15)
        matrix = fedgt_assignment()
        for pattern in range(2**15):
            bits = np.array([(pattern >> i) & 1 for i in range(15)])
            errors = np.count_nonzero(((matrix @ bits) > 0) != tests)
            prob = ((count / 15)**bits.sum() * (1-count/15)**(15-bits.sum())
                    * 0.05**errors * 0.95**(8-errors))
            mass0 += prob * (1-bits)
            mass1 += prob * bits
        np.testing.assert_allclose(llrs, np.log(mass0 / mass1), atol=1e-10)
        self.assertEqual((~keep).sum(), count)

    def test_clustering_identical_and_separated_groups(self):
        np.testing.assert_array_equal(fedgt_group_tests(np.ones(8), np.ones((8, 2))), np.zeros(8))
        tests = fedgt_assignment()[:, 3]
        utilities = 0.9 - tests * 0.6
        features = np.column_stack([tests * 10., tests * 5.])
        np.testing.assert_array_equal(fedgt_group_tests(utilities, features), tests)

    def test_aggregate_and_persistent_exclusion(self):
        grads = torch.zeros(15, 2, dtype=torch.float64)
        grads[3] = 100
        original = grads.clone()
        state = {}
        calls = []
        def evaluate(update):
            calls.append(update)
            return (0.1 if update[0] else 0.9), update.numpy()
        result = aggregate(grads, 'fedgt', evaluate_group=evaluate, state=state)
        torch.testing.assert_close(result, torch.zeros(2, dtype=grads.dtype))
        self.assertEqual(len(calls), 8)
        torch.testing.assert_close(grads, original)
        torch.testing.assert_close(aggregate(grads, 'fedgt', state=state), result)
        self.assertEqual(len(calls), 8)
        clean = aggregate(torch.ones(15, 3), 'fedgt',
                          evaluate_group=lambda u: (0.5, u.numpy()))
        torch.testing.assert_close(clean, torch.ones(3))

    def test_errors(self):
        with self.assertRaises(ValueError):
            fedgt_assignment(4)
        with self.assertRaises(ValueError):
            fedgt_decode(np.zeros(8), crossover=0)
        with self.assertRaises(ValueError):
            aggregate(torch.ones(15, 2), 'fedgt')
        with self.assertRaises(ValueError):
            aggregate(torch.full((15, 2), float('nan')), 'fedgt')

    def test_single_matrix_at_paper_client_counts(self):
        for n in (5, 10, 15, 20, 30, 31, 50, 100):
            matrix = fedgt_assignment(n)
            self.assertEqual(matrix.shape[1], n)
            self.assertTrue(matrix.any(axis=0).all())
            self.assertEqual(len(np.unique(matrix.T, axis=0)), n)
            keep, count, llrs = fedgt_decode(matrix[:, n // 2], size=n)
            self.assertEqual(len(llrs), n)
            self.assertEqual((~keep).sum(), count)
        matrix = fedgt_assignment(30)
        np.testing.assert_array_equal(matrix.sum(axis=1), np.full(12, 6))
        np.testing.assert_array_equal(np.flatnonzero(matrix[0]), [0, 4, 6, 12, 14, 18])

    def test_training_integration(self):
        config = toml.load('conf/fedgt.toml')
        config.update(n_round=2, fedgt_test_round=1, clean_data=10,
                      batch_size=16, datapath='/unused', device='cpu')
        dataset = TensorDataset(torch.randn(100, 2), torch.arange(100) % 2)
        dataset.targets = torch.arange(100) % 2
        testset = TensorDataset(torch.randn(20, 2), torch.arange(20) % 2)
        with tempfile.TemporaryDirectory() as directory, \
             patch('src.mozi.experiment.base.fetch_dataset', return_value=(dataset, testset)), \
             patch('src.mozi.experiment.base.fetch_model', side_effect=lambda _: torch.nn.Linear(2, 2)):
            exp = Experiment(ExperimentConfig(exp_name='fedgt_unittest', **config))
            exp.output_file = str(Path(directory) / 'results.parquet')
            root = set(exp.root_subset.indices)
            self.assertTrue(all(not root.intersection(s.indices) for s in exp.train_subsets))
            old = exp.clients[0].state.clone()
            exp.handler.evaluate_group(torch.ones_like(old) * 0.01)
            torch.testing.assert_close(old, exp.clients[0].state)
            exp.run()
            self.assertEqual(len(exp.handler.state['tests']), 8)
            self.assertTrue(Path(exp.output_file).exists())
            for client in exp.clients:
                torch.testing.assert_close(client.state, exp.clients[0].state)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
