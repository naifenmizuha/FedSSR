"""Run matched-seed FedAvg and FedGT experiments with one command."""
import argparse
from dataclasses import replace
from pathlib import Path

import polars as pl
import toml
from loguru import logger

from src.mozi.experiment import Experiment, ExperimentConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='conf/fedgt.toml')
    parser.add_argument('--device', default=None)
    parser.add_argument('--datapath', default=None)
    args = parser.parse_args()
    data = toml.load(args.config)
    for key in ('device', 'datapath'):
        if getattr(args, key) is not None:
            data[key] = getattr(args, key)
    # data.setdefault('seed', 42)
    config = ExperimentConfig(exp_name=Path(args.config).stem, **data)
    summaries = []
    for aggregation in ('fedavg', 'fedgt'):
        run = replace(config, exp_name=f'{config.exp_name}_{aggregation}', aggregation=aggregation)
        Path('log').mkdir(exist_ok=True)
        sink = logger.add(f'log/{run.exp_name}.log')
        try:
            experiment = Experiment(run)
            experiment.run()
            frame = pl.read_parquet(experiment.output_file)
            summaries.append({'aggregation': aggregation, 'final_acc': frame['acc'][-1],
                              'best_acc': frame['acc'].max(), 'final_loss': frame['loss'][-1]})
            del experiment
        finally:
            logger.remove(sink)
    result = pl.DataFrame(summaries)
    result.write_csv(f'log/{config.exp_name}_comparison.csv')
    print(result)


if __name__ == '__main__':
    main()
