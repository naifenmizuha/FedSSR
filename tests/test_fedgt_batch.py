import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl
import toml
import torch
from torch.utils.data import TensorDataset

from fedgt_batch import ROOT, collect, paper_cases, worker, write_json
from src.mozi.training.trainer import Trainer


class BatchTests(unittest.TestCase):
    def test_all_template_attacks_preserved(self):
        originals = sorted((ROOT / 'conf/template').glob('*.toml'))
        self.assertEqual(len(originals), 6)
        for source in originals:
            old = toml.load(source)
            new = toml.load(ROOT / 'conf/fedgt_templates' / f'fedgt_{source.name}')
            for key in ('attack', 'model', 'dataset', 'n_round', 'n_epoch',
                        'learning_rate', 'm_client', 'split', 'device'):
                self.assertEqual(old[key], new[key])
            self.assertEqual(new['aggregation'], 'fedgt')
            self.assertEqual(new['n_client'], 15)

    def test_batchnorm_scalar_survives_update(self):
        model = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Linear(2, 2))
        data = TensorDataset(torch.randn(4, 2), torch.tensor([0, 1, 0, 1]))
        trainer = Trainer(model, model.state_dict(), data, data, 4, 0, .01, 'cpu', 1)
        trainer.local_train(1)
        counter = model[0].num_batches_tracked.clone()
        trainer.set_grad(trainer.get_grad())
        torch.testing.assert_close(model[0].num_batches_tracked, counter)
        self.assertIn('0.num_batches_tracked', trainer.unflat(trainer.state, trainer.shapes))

    def test_worker_and_unified_collection(self):
        dataset = TensorDataset(torch.randn(100, 2), torch.arange(100) % 2)
        dataset.targets = np.arange(100) % 2
        config = toml.load(ROOT / 'conf/fedgt_templates/fedgt_ascent.toml')
        config.update(device='cpu', n_round=2, n_epoch=1, num_workers=0,
                      clean_data=10, fedgt_test_round=1, seed=42, batch_size=8)
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            job = output / 'runs' / 'ascent_seed42'
            job.mkdir(parents=True)
            (job / 'config.toml').write_text(toml.dumps(config))
            try:
                os.chdir(job)
                with patch('src.mozi.experiment.base.fetch_dataset', return_value=(dataset, dataset)), \
                     patch('src.mozi.experiment.base.fetch_model', side_effect=lambda _: torch.nn.Linear(2, 2)):
                    worker(job)
            finally:
                os.chdir(cwd)
            write_json(job / 'status.json', {'status': 'success', 'returncode': 0})
            # A failed job with one completed round must remain visible as partial.
            failed = output / 'runs' / 'failed'
            failed.mkdir()
            (failed / 'config.toml').write_text(toml.dumps(config))
            pl.read_parquet(job / 'rounds.parquet').head(1).write_parquet(failed / 'rounds.parquet')
            write_json(failed / 'status.json', {'status': 'failed', 'returncode': 1})
            summary = collect(output)
            self.assertEqual(summary['completed_rounds'].to_list(), [2, 1])
            self.assertEqual(pl.read_csv(output / 'rounds.csv').height, 3)
            self.assertEqual(pl.read_parquet(output / 'rounds.parquet').height, 3)
            self.assertIn('excluded_clients', json.loads((job / 'detection.json').read_text()))
            collect(output)  # Recollection must not duplicate rounds.
            self.assertEqual(pl.read_csv(output / 'rounds.csv').height, 3)

    def test_paper_export_rejects_duplicate_rounds(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            cases = list(paper_cases((ROOT / 'conf/fedgt_templates').glob('*.toml'),
                                     [3, 5, 6], 'min-max-std'))
            self.assertEqual([sum(case[0] == table for case in cases) for table in (3, 5, 6)], [24, 4, 5])
            config = cases[-5][3]
            config['n_round'] = 1
            run_ids = ['seed42', 'seed43']
            write_json(output / 'paper_plan.json', {'6': [{'n_client': 5, 'run_ids': run_ids}]})
            for run_id, acc in zip(run_ids, (0.30, 0.40)):
                job = output / 'runs' / run_id
                job.mkdir(parents=True)
                (job / 'config.toml').write_text(toml.dumps(config))
                write_json(job / 'status.json', {'status': 'success'})
                frame = pl.DataFrame({'rnd': [0], 'round': [1], 'loss': [1.0],
                                      'acc': [acc], 'top5_acc': [acc + 0.50]})
                frame.write_parquet(job / 'rounds.parquet')
            table_path = output / 'table6_fedgt.csv'
            collect(output)
            with table_path.open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row['FedGT Top-5'], '85.00 (7.07)')
            self.assertEqual(row['FedGT Top-1'], '35.00 (7.07)')

            pl.concat([frame, frame]).write_parquet(job / 'rounds.parquet')
            collect(output)
            with table_path.open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row['n_valid'], '1')
            self.assertEqual(row['FedGT Top-5'], '')


if __name__ == '__main__':
    unittest.main()
