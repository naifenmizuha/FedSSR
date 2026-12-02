import json
import os
import tempfile
import unittest
from subprocess import CompletedProcess
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import polars as pl
import toml
import torch
from torch.utils.data import TensorDataset

from aion_batch import worker
from aion_run import main
from src.mozi.aggregation import aggregate
from src.mozi.experiment import Experiment, ExperimentConfig


ROOT = Path(__file__).resolve().parents[1]


class AionRunTests(unittest.TestCase):
    def test_config_matches_fedgt_training_setup(self):
        aion = toml.load(ROOT / 'conf/aion.toml')
        fedgt = toml.load(ROOT / 'conf/fedgt.toml')
        for key in ('model', 'dataset', 'split', 'clean_data', 'seed', 'n_client',
                    'm_client', 'n_server', 'm_server', 'n_round', 'n_epoch',
                    'learning_rate', 'batch_size', 'num_workers', 'attack'):
            self.assertEqual(aion[key], fedgt[key], key)

    def test_config_rejected_before_loading_data(self):
        config = ExperimentConfig(exp_name='invalid', **toml.load(ROOT / 'conf/aion.toml'))
        for changes in ({'n_server': 2}, {'m_server': 1}, {'aion_beta': 1},
                        {'aion_initial_bound': 0}, {'aion_initial_linf': 0},
                        {'aion_decimal_places': -1}, {'selection_fraction': .5}):
            with self.subTest(changes=changes), \
                 patch('src.mozi.experiment.base.fetch_dataset') as fetch:
                with self.assertRaises(ValueError):
                    Experiment(replace(config, **changes))
                fetch.assert_not_called()

    def test_comparison_runner_training_artifacts_and_rng_isolation(self):
        data = toml.load(ROOT / 'conf/aion.toml')
        data.update(n_round=3, clean_data=10, batch_size=16, device='cpu',
                    datapath='/unused', aion_initial_bound=100)
        generator = torch.Generator().manual_seed(9)
        dataset = TensorDataset(torch.randn(100, 2, generator=generator), torch.arange(100) % 2)
        dataset.targets = torch.arange(100) % 2
        testset = TensorDataset(torch.randn(20, 2, generator=generator), torch.arange(20) % 2)
        calls = []

        def checked_aggregate(updates, method, **kwargs):
            before = torch.random.get_rng_state().clone()
            result = aggregate(updates, method, **kwargs)
            torch.testing.assert_close(torch.random.get_rng_state(), before)
            calls.append(kwargs['state']['round'])
            self.assertEqual(updates.shape[0], 15)  # Train/reconsider all clients each round.
            return result

        def run_worker(command, *, cwd, **kwargs):
            previous = Path.cwd()
            try:
                os.chdir(cwd)
                worker(cwd)
            finally:
                os.chdir(previous)
            return CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as directory, \
             patch('src.mozi.experiment.base.fetch_dataset', return_value=(dataset, testset)), \
             patch('src.mozi.experiment.base.fetch_model', side_effect=lambda _: torch.nn.Linear(2, 2)), \
             patch('src.mozi.experiment.aion.aggregate', side_effect=checked_aggregate), \
             patch('aion_batch.subprocess.run', side_effect=run_worker) as launch:
            output = Path(directory) / 'batch'
            config = Path(directory) / 'tiny.toml'
            config.write_text(toml.dumps(data))
            args = ['--config', str(config), '--output', str(output), '--compare', '--threads', '1']

            self.assertEqual(main([*args, '--dry-run']), 0)
            launch.assert_not_called()
            jobs = {method: output / 'runs' / f'tiny_seed42_{method}'
                    for method in ('fedavg', 'aion')}
            for job in jobs.values():
                self.assertEqual(json.loads((job / 'status.json').read_text())['status'], 'planned')

            self.assertEqual(main([*args, '--resume']), 0)
            summary = pl.read_csv(output / 'summary.csv')
            self.assertEqual(set(summary['aggregation']), {'fedavg', 'aion'})
            self.assertEqual(summary['status'].to_list(), ['success', 'success'])
            self.assertEqual(pl.read_parquet(output / 'rounds.parquet').height, 6)
            for job in jobs.values():
                self.assertEqual(pl.read_parquet(job / 'rounds.parquet')['round'].to_list(), [1, 2, 3])
                self.assertEqual(toml.load(job / 'config.toml')['seed'], 42)
                self.assertTrue((job / 'console.log').exists())
                self.assertTrue((job / 'experiment.log').exists())
            self.assertFalse((jobs['fedavg'] / 'detection.jsonl').exists())
            records = [json.loads(line) for line in
                       (jobs['aion'] / 'detection.jsonl').read_text().splitlines()]
            self.assertEqual([row['round'] for row in records], [1, 2, 3])
            self.assertTrue(all(len(row['masked_norms']) == 15 for row in records))
            self.assertGreater(records[0]['alpha'], 0)
            self.assertAlmostEqual(records[2]['bound'],
                                   records[1]['bound'] * records[1]['score'] / records[0]['score'])
            self.assertEqual(calls, [1, 2, 3])

            # Recollect partial results, then rerun only the unfinished job.
            job = jobs['aion']
            history = job / 'rounds.parquet'
            pl.read_parquet(history).head(1).write_parquet(history)
            (job / 'status.json').write_text(json.dumps({'status': 'failed', 'returncode': 1}))
            self.assertEqual(main(['--collect-only', '--output', str(output)]), 0)
            self.assertEqual(pl.read_csv(output / 'rounds.csv').height, 4)
            self.assertEqual(main([*args, '--resume']), 0)
            self.assertEqual(launch.call_count, 3)
            self.assertEqual(calls, [1, 2, 3, 1, 2, 3])
            self.assertEqual(pl.read_csv(output / 'rounds.csv').height, 6)
            [previous] = list(job.glob('attempt_*/rounds.parquet'))
            self.assertEqual(pl.read_parquet(previous).height, 1)
            with self.assertRaises(SystemExit):
                main([*args, '--resume', '--n-round', '2'])


if __name__ == '__main__':
    unittest.main()
