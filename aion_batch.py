"""Run isolated Aion experiments and collect FedGT-style artifacts."""

import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import polars as pl
import toml


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ('status.json', 'console.log', 'experiment.log', 'rounds.parquet',
             'detection.jsonl')
ROUND_SCHEMA = {'rnd': pl.Int64, 'round': pl.Int64, 'loss': pl.Float64, 'acc': pl.Float64}
RUN_SCHEMA = {'run_id': pl.String, 'aggregation': pl.String, 'attack': pl.String,
              'dataset': pl.String, 'model': pl.String, 'seed': pl.Int64,
              'n_client': pl.Int64, 'm_client': pl.Int64}
SUMMARY_SCHEMA = dict(
    RUN_SCHEMA, status=pl.String, returncode=pl.Int64, elapsed_seconds=pl.Float64,
    completed_rounds=pl.Int64, expected_rounds=pl.Int64, final_acc=pl.Float64,
    best_acc=pl.Float64, final_loss=pl.Float64, final_bound=pl.Float64,
    final_retained_clients=pl.Int64, final_excluded_clients=pl.String,
)


def write_status(job, status):
    temporary = job / 'status.tmp'
    temporary.write_text(json.dumps(status, indent=2) + '\n')
    temporary.replace(job / 'status.json')


def collect(output):
    """Rebuild both tables using only each job's current attempt."""
    summaries, rounds = [], []
    for job in sorted((output / 'runs').iterdir()):
        if not (job / 'status.json').is_file():
            continue
        config = toml.load(job / 'config.toml')
        state = json.loads((job / 'status.json').read_text())
        meta = {'run_id': job.name, **{key: config.get(key) for key in RUN_SCHEMA
                                       if key != 'run_id'}}
        row = dict(meta, status=state['status'], returncode=state.get('returncode'),
                   elapsed_seconds=state.get('elapsed_seconds'), completed_rounds=0,
                   expected_rounds=config['n_round'])
        if (path := job / 'rounds.parquet').is_file():
            frame = pl.read_parquet(path).sort('rnd')
            if frame.height:
                row.update(completed_rounds=frame.height, final_acc=frame['acc'][-1],
                           best_acc=frame['acc'].max(), final_loss=frame['loss'][-1])
                rounds.append(frame.with_columns(
                    pl.lit(value, dtype=RUN_SCHEMA[key]).alias(key)
                    for key, value in meta.items()
                ))
        if (path := job / 'detection.jsonl').is_file():
            with path.open() as stream:
                for line in stream:
                    if not line.endswith('\n'):  # An interrupted write may leave a partial line.
                        break
                    record = json.loads(line)
                    if record['round'] == row['completed_rounds']:
                        row.update(final_bound=record['bound'],
                                   final_retained_clients=record['accepted_count'],
                                   final_excluded_clients=json.dumps(record['excluded_clients']))
                        break
        summaries.append(row)
    summary = pl.DataFrame(summaries, schema=SUMMARY_SCHEMA)
    history = pl.concat(rounds) if rounds else pl.DataFrame(schema=ROUND_SCHEMA | RUN_SCHEMA)
    for name, frame in (('summary', summary), ('rounds', history)):
        frame.write_csv(output / f'{name}.tmp.csv')
        (output / f'{name}.tmp.csv').replace(output / f'{name}.csv')
        frame.write_parquet(output / f'{name}.tmp.parquet')
        (output / f'{name}.tmp.parquet').replace(output / f'{name}.parquet')
    return summary


def worker(job):
    from loguru import logger
    from src.mozi.experiment import Experiment, ExperimentConfig

    config = ExperimentConfig(**toml.load(job / 'config.toml'))
    sink = logger.add(job / 'experiment.log')
    try:
        experiment = Experiment(config)
        if config.aggregation == 'aion':
            experiment.handler.detection_path = job / 'detection.jsonl'
        path = job / 'rounds.parquet'
        history = pl.DataFrame(schema=ROUND_SCHEMA)
        for rnd in range(config.n_round):
            loss, acc = map(float, experiment.handler.run_round(rnd))
            valid_loss = math.isfinite(loss)
            valid_acc = math.isfinite(acc) and 0 <= acc <= 1
            history.extend(pl.DataFrame({
                'rnd': [rnd], 'round': [rnd + 1],
                'loss': [loss if valid_loss else None], 'acc': [acc if valid_acc else None],
            }, schema=ROUND_SCHEMA))
            temporary = path.with_suffix('.tmp.parquet')
            history.write_parquet(temporary)
            temporary.replace(path)
            if not (valid_loss and valid_acc):
                raise ValueError(f'Invalid metrics in round {rnd + 1}: loss={loss}, acc={acc}')
    finally:
        logger.remove(sink)


def plan_jobs(args, sources, output):
    from src.mozi.experiment import ExperimentConfig
    from src.mozi.experiment.aion import validate_aion_config

    jobs = []
    run_ids = set()
    for source in sources:
        original = toml.load(source)
        prefix = original.pop('exp_name', source.stem)
        if not isinstance(prefix, str) or not prefix or Path(prefix).name != prefix:
            raise ValueError(f'Invalid exp_name in {source}: {prefix!r}')
        for key in ('device', 'datapath', 'n_round', 'n_epoch', 'num_workers'):
            if getattr(args, key) is not None:
                original[key] = getattr(args, key)
        original['datapath'] = str(Path(original['datapath']).resolve())
        for key in ('initial_bound', 'initial_linf', 'beta', 'hmax', 'decimal_places'):
            if getattr(args, key) is not None:
                original[f'aion_{key}'] = getattr(args, key)
        original['aggregation'] = 'aion'
        seeds = dict.fromkeys(args.seeds or [original.get('seed', 42)])
        for seed in seeds:
            name = f'{prefix}_seed{seed}'
            aion = ExperimentConfig(**dict(original, exp_name=name, seed=seed))
            validate_aion_config(aion)
            for method in (('fedavg', 'aion') if args.compare else ('aion',)):
                config = asdict(aion)
                config['aggregation'] = method
                config['exp_name'] = f'{name}_{method}' if args.compare else name
                run_id = config['exp_name']
                if run_id in run_ids:
                    raise ValueError(f'Duplicate run ID: {run_id}')
                run_ids.add(run_id)
                job = output / 'runs' / run_id
                content = toml.dumps({k: v for k, v in config.items() if v is not None})
                status = {'status': 'planned', 'source': str(source.resolve()),
                          'config_sha256': hashlib.sha256(content.encode()).hexdigest()}
                jobs.append((job, content, status))
    return jobs


def run_job(job, status, threads, lock_fd):
    previous = json.loads((job / 'status.json').read_text())
    if previous['status'] == 'success':
        print(f'SKIP {job.name}', flush=True)
        return 0
    if previous['status'] != 'planned' or any((job / name).exists() for name in ARTIFACTS[1:]):
        archive = job / f'attempt_{uuid.uuid4().hex[:8]}'
        archive.mkdir()
        for name in ARTIFACTS:
            if (path := job / name).exists():
                path.rename(archive / name)
    status.update(status='running', started_at=datetime.now().astimezone().isoformat(),
                  threads=threads)
    write_status(job, status)
    start = time.monotonic()
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))
    print(f'RUN {job.name} -> {job / "console.log"}', flush=True)
    try:
        with (job / 'console.log').open('w') as stream:
            code = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), '--worker', str(job)],
                cwd=job, env=env, stdout=stream, stderr=subprocess.STDOUT,
                pass_fds=(lock_fd,),  # Keep the batch locked if the parent exits first.
            ).returncode
        status.update(status='success' if code == 0 else 'failed', returncode=code)
    except KeyboardInterrupt:
        status.update(status='interrupted', returncode=130)
    except OSError as error:
        status.update(status='failed', returncode=1, error=str(error))
    finally:
        status['elapsed_seconds'] = time.monotonic() - start
        write_status(job, status)
    return status['returncode']


def main(argv=None, *, single=False):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--config', type=Path)
    if not single:
        source.add_argument('--config-dir', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--compare', action='store_true',
                        help='Run matched-seed FedAvg and Aion for each configuration')
    parser.add_argument('--dry-run', action='store_true',
                        help='Write resolved configurations and planned status without training')
    parser.add_argument('--resume', action='store_true',
                        help='Skip successful runs and restart unfinished runs from round 1')
    parser.add_argument('--collect-only', action='store_true',
                        help='Rebuild batch tables without training')
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument('--seed', type=int, nargs=1, dest='seeds')
    seeds.add_argument('--seeds', type=int, nargs='+', dest='seeds')
    for name in ('device', 'datapath'):
        parser.add_argument(f'--{name}')
    for name in ('n-round', 'n-epoch', 'num-workers', 'hmax', 'decimal-places'):
        parser.add_argument(f'--{name}', type=int)
    for name in ('initial-bound', 'initial-linf', 'beta'):
        parser.add_argument(f'--{name}', type=float)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        worker(args.worker.resolve())
        return 0
    if args.threads < 1:
        parser.error('--threads must be positive')
    if (args.resume or args.collect_only) and args.output is None:
        parser.error('--resume/--collect-only requires --output')
    if args.collect_only and (args.resume or args.dry_run):
        parser.error('--collect-only cannot be combined with --resume or --dry-run')
    output = (args.output or ROOT / 'output' / f'aion_{uuid.uuid4().hex[:10]}').resolve()
    lock_path = output / '.aion.lock'
    if (args.collect_only or args.resume) and not lock_path.is_file():
        parser.error(f'No Aion batch found under {output}')
    if args.collect_only:
        jobs = []
    else:
        configs = [args.config or ROOT / 'conf/aion.toml'] if (args.config or single) else sorted(
            (args.config_dir or ROOT / 'conf/aion_templates').glob('*.toml')
        )
        if not configs:
            parser.error('No TOML configurations found')
        try:
            jobs = plan_jobs(args, configs, output)
        except (KeyError, OSError, TypeError, ValueError) as error:
            parser.error(str(error))
        try:
            output.mkdir(parents=True, exist_ok=args.resume)
        except FileExistsError:
            parser.error('Output already exists; choose a new directory or use --resume')

    import fcntl

    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'Batch directory is already in use: {output}')
        for job, content, _ in jobs:
            saved = job / 'config.toml'
            if saved.exists() and saved.read_text() != content:
                parser.error(f'Configuration changed for {job.name}; use a new output directory')
        for job, content, status in jobs:
            job.mkdir(parents=True, exist_ok=True)
            saved = job / 'config.toml'
            if not saved.exists():
                temporary = job / 'config.tmp'
                temporary.write_text(content)
                temporary.replace(saved)
            if not (job / 'status.json').exists():
                write_status(job, status)
        if args.dry_run:
            for job, _, _ in jobs:
                print(f'PLAN {job.name}')
            print(f'Artifacts: {output}')
            return 0
        failed = False
        summary = None
        for job, _, status in jobs:
            code = run_job(job, status, args.threads, lock.fileno())
            summary = collect(output)
            if code == 130:
                return 130
            failed |= code != 0
        print(collect(output) if summary is None else summary)
        print(f'Artifacts: {output}')
        return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
