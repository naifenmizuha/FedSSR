"""Sequential FedGT suite with isolated artifacts, resumable jobs and unified tables."""
import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from statistics import mean, stdev
import sys
import time
import uuid

import polars as pl
import toml

ROOT = Path(__file__).resolve().parent
PAPER_SEEDS = [42, 43, 44]


def paper_cases(templates, tables, sweep_attack):
    """Return the paper's rows and their resolved FedGT experiment settings."""
    by_attack = {config['attack']: config for config in map(toml.load, templates)}
    attacks = ('ascent', 'lie', 'min-max-std', 'min-sum-std', 'ss-max', 'ss-sum')
    scenarios = (('resnet', 'cifar100', 'ResNet'),
                 ('shufflenet-x0-5', 'cifar10', 'ShuffleNet'))
    if 3 in tables:
        for model, dataset, label in scenarios:
            for split in ('iid', 'dir'):
                for attack in attacks:
                    yield 3, f'{model}_{split}_{attack}', f'{label} ({split.upper() if split == "iid" else "Dir"})', dict(
                        by_attack[attack], model=model, dataset=dataset, split=split,
                        dir_alpha=1.0 if split == 'dir' else float('nan'),
                        n_client=20, m_client=4, fedgt_shuffle_assignment=True, random_root=True)
    for table, pairs in ((5, [(20, m) for m in (2, 4, 6, 8)]),
                         (6, [(n, n // 5) for n in (5, 10, 20, 50, 100)])):
        if table in tables:
            for n, m in pairs:
                yield table, f'n{n}_m{m}', 'ShuffleNet (IID)', dict(
                    by_attack[sweep_attack], model='shufflenet-x0-5', dataset='cifar10',
                    split='iid', dir_alpha=float('nan'), n_client=n, m_client=m,
                    fedgt_shuffle_assignment=True, random_root=True)


def collect_paper(output, summaries):
    plan_path = output / 'paper_plan.json'
    if not plan_path.exists():
        return
    by_run = {row['run_id']: row for row in summaries}
    for table, cases in json.loads(plan_path.read_text()).items():
        rows = []
        for case in cases:
            runs = [by_run.get(run_id) for run_id in case['run_ids']]
            valid = [run for run in runs if run and run['status'] == 'success'
                     and run['rounds_complete'] and run['final_top5_acc'] is not None
                     and all(math.isfinite(run[key]) for key in ('final_loss', 'final_top5_acc', 'final_acc'))]
            row = {key: value for key, value in case.items() if key != 'run_ids'}
            row.update(n_valid=len(valid), n_expected=len(runs))
            for title, key in (('Top-5', 'final_top5_acc'), ('Top-1', 'final_acc')):
                values = [run[key] * 100 for run in valid]
                avg = sd = None
                cell = ''
                if values and len(values) == len(runs):
                    avg = mean(values)
                    sd = stdev(values) if len(values) > 1 else None
                    cell = f'{avg:.2f} ({sd:.2f})' if sd is not None else f'{avg:.2f}'
                row[f'{title} mean (%)'] = avg
                row[f'{title} sample SD (pp)'] = sd
                row[f'FedGT {title}'] = cell
            rows.append(row)
        path = output / f'table{table}_fedgt.csv'
        tmp = path.with_suffix('.tmp')
        with tmp.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def collect(output):
    """Rebuild tables from job artifacts; failed jobs retain their partial rounds."""
    summaries, frames = [], []
    for job in sorted((output / 'runs').iterdir()):
        if not (job / 'status.json').exists():
            continue
        status = json.loads((job / 'status.json').read_text())
        config = toml.load(job / 'config.toml')
        meta = dict(run_id=job.name, attack=config['attack'], dataset=config['dataset'],
                    model=config['model'], seed=config.get('seed'), split=config['split'],
                    fedgt_shuffle_assignment=config.get('fedgt_shuffle_assignment', False),
                    n_client=config['n_client'], m_client=config['m_client'])
        row = dict(**meta, status=status['status'], returncode=status.get('returncode'),
                   elapsed_seconds=status.get('elapsed_seconds'), completed_rounds=0,
                   expected_rounds=config['n_round'], final_acc=None, best_acc=None,
                   rounds_complete=False, final_top5_acc=None, best_top5_acc=None,
                   final_loss=None, estimated_malicious=None, excluded_clients=None,
                   detected_attackers=None, false_positives=None)
        path = job / 'rounds.parquet'
        if path.exists():
            frame = pl.read_parquet(path).sort('rnd')
            if frame.height:
                row.update(completed_rounds=frame.height, final_acc=frame['acc'][-1],
                           best_acc=frame['acc'].max(), final_loss=frame['loss'][-1],
                           rounds_complete=frame['rnd'].to_list() == list(range(config['n_round'])))
                if 'top5_acc' in frame.columns:
                    row.update(final_top5_acc=frame['top5_acc'][-1],
                               best_top5_acc=frame['top5_acc'].max())
                frames.append(frame.with_columns(**{k: pl.lit(v) for k, v in meta.items()}))
        detection_path = job / 'detection.json'
        if detection_path.exists():
            detection = json.loads(detection_path.read_text())
            excluded = detection['excluded_clients']
            row.update(estimated_malicious=detection['estimated_malicious'],
                       excluded_clients=json.dumps(excluded),
                       detected_attackers=sum(i < config['m_client'] for i in excluded),
                       false_positives=sum(i >= config['m_client'] for i in excluded))
        summaries.append(row)
    if summaries:
        summary = pl.DataFrame(summaries, infer_schema_length=None)
        summary.write_csv(output / 'summary.csv')
        summary.write_parquet(output / 'summary.parquet')
        rounds = (pl.concat(frames, how='diagonal_relaxed') if frames else
                  pl.DataFrame(schema={'rnd': pl.Int64, 'round': pl.Int64,
                                       'loss': pl.Float64, 'acc': pl.Float64, 'run_id': pl.String}))
        rounds.write_csv(output / 'rounds.csv')
        rounds.write_parquet(output / 'rounds.parquet')
        collect_paper(output, summaries)
        return summary
    return None


def worker(job):
    # A fresh process per job releases GPU memory and isolates random state.
    from loguru import logger
    import numpy as np
    from src.mozi.aggregation import fedgt_assignment, fedgt_design
    from src.mozi.experiment import Experiment, ExperimentConfig

    path = job / 'rounds.parquet'
    if path.exists():
        raise FileExistsError(f'Archive existing rounds before restarting {job}')
    config = toml.load(job / 'config.toml')
    logger.add(job / 'experiment.log')
    exp = Experiment(ExperimentConfig(exp_name=job.name, **config))
    # Experiment's cwd/log is also contained in this job directory.
    for r in range(exp.n_round):
        loss, acc, top5 = exp.handler.run_round(r, include_top5=True)
        row = pl.DataFrame({'rnd': [r], 'round': [r + 1], 'loss': [loss], 'acc': [acc],
                            'top5_acc': [top5]})
        frame = pl.concat([pl.read_parquet(path), row]) if path.exists() else row
        tmp = job / 'rounds.tmp.parquet'
        frame.write_parquet(tmp)
        tmp.replace(path)
        state = exp.handler.state
        if 'keep' in state:
            matrix = fedgt_assignment(exp.n_client)
            attackers = np.array(state['client_order']) < exp.m_client
            write_json(job / 'detection.json', {
                'test_round': config['fedgt_test_round'],
                'assignment': fedgt_design(exp.n_client),
                'pool_sizes': matrix.sum(axis=1).tolist(),
                'actual_clean_pools': int((~matrix[:, attackers].any(axis=1)).sum()),
                'estimated_malicious': state['estimated_malicious'],
                'excluded_clients': np.flatnonzero(~state['keep']).tolist(),
                'tests': state['tests'].tolist(), 'utilities': state['utilities'],
                'client_order': state['client_order'],
                # JSON has no infinity; all-negative tests produce infinite LLRs.
                'llrs': [float(x) if np.isfinite(x) else None for x in state['llrs']],
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper-tables', nargs='+', type=int, choices=(3, 5, 6),
                        help='Plan FedGT rows for the selected FedSSR paper tables')
    parser.add_argument('--sweep-attack', default='min-max-std',
                        help='Attack for Tables 5 and 6 (default: min-max-std)')
    parser.add_argument('--config-dir', type=Path, default=ROOT / 'conf/fedgt_templates')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', help='Override all template devices, e.g. cuda:0 or cpu')
    parser.add_argument('--datapath', type=Path)
    parser.add_argument('--seeds', nargs='+', type=int, help='Repeat each attack for these seeds')
    parser.add_argument('--n-round', type=int)
    parser.add_argument('--n-epoch', type=int)
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--test-round', type=int)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--dry-run', action='store_true', help='Write resolved configs and planned status only')
    parser.add_argument('--resume', action='store_true', help='Skip successful jobs; restart unfinished jobs from round 1')
    parser.add_argument('--collect-only', action='store_true', help='Rebuild unified tables without training')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker.resolve())
        return 0
    if (args.resume or args.collect_only) and args.output is None:
        parser.error('--resume/--collect-only requires --output')
    output = (args.output or ROOT / 'output' / ('fedgt_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])).resolve()
    if args.collect_only:
        if not (output / 'runs').is_dir():
            parser.error(f'No runs directory in {output}')
        lock = lock_batch(output, parser)
        print(collect(output))
        return 0
    configs = sorted(args.config_dir.glob('*.toml'))
    if not configs:
        parser.error('No TOML configurations found')
    if args.threads < 1:
        parser.error('--threads must be positive')
    if output.exists() and not args.resume:
        parser.error('Output already exists; choose a new directory or use --resume')
    # Validate the complete suite before starting any expensive training.
    from src.mozi.experiment import ExperimentConfig
    from src.mozi.aggregation import fedgt_design
    jobs = []
    paper_plan = {}
    if args.paper_tables:
        sources = {toml.load(source)['attack']: source for source in configs}
        try:
            cases = list(paper_cases(configs, args.paper_tables, args.sweep_attack))
        except KeyError as error:
            parser.error(f'No template for attack {error.args[0]}')
    else:
        cases = [(None, source.stem, None, toml.load(source)) for source in configs]
    for table, stem, scenario, original in cases:
        source = sources[original['attack']] if table else args.config_dir / f'{stem}.toml'
        seeds = args.seeds or (PAPER_SEEDS if table else [original.get('seed')])
        run_ids = []
        for seed in dict.fromkeys(seeds):
            config = dict(original)
            for key in ('device', 'n_round', 'n_epoch', 'num_workers'):
                if getattr(args, key) is not None:
                    config[key] = getattr(args, key)
            if args.datapath is not None:
                config['datapath'] = str(args.datapath.resolve())
            else:
                config['datapath'] = str(Path(config['datapath']).resolve())
            if seed is not None:
                config['seed'] = seed
            if args.test_round is not None:
                config['fedgt_test_round'] = args.test_round
            prefix = f'table{table}_{stem}' if table else stem
            name = prefix + (f'_seed{seed}' if seed is not None else '')
            ExperimentConfig(exp_name=name, **config)
            if not (config['aggregation'] == 'fedgt' and config['method'] == 'baseline'
                    and config['n_server'] == 1 and config['m_server'] == 0
                    and config['clean_data'] > 0 and 0 <= config['m_client'] < config['n_client']
                    and config['n_epoch'] > 0 and 1 <= config['fedgt_test_round'] <= config['n_round']):
                parser.error(f'Invalid FedGT configuration: {source}')
            content = toml.dumps(config)
            job = output / 'runs' / name
            digest = hashlib.sha256(content.encode()).hexdigest()
            jobs.append((job, content, digest, source))
            run_ids.append(name)
        if table:
            n, m = original['n_client'], original['m_client']
            paper_plan.setdefault(str(table), []).append(dict(
                scenario=scenario, attack=original['attack'], n_client=n, m_client=m,
                malicious_pct=100 * m / n, final_round=config['n_round'],
                fedgt_variant=fedgt_design(n), run_ids=run_ids))
    output.mkdir(parents=True, exist_ok=args.resume)
    lock = lock_batch(output, parser)
    for job, content, _, _ in jobs:
        snapshot = job / 'config.toml'
        if snapshot.exists() and snapshot.read_text() != content:
            parser.error(f'Configuration changed for {job.name}; use a new output directory')
    plan_path = output / 'paper_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != paper_plan:
        parser.error('Paper plan changed; resume with the original tables, attack and seeds')
    if not plan_path.exists() and paper_plan:
        if (output / 'runs').exists() and any((output / 'runs').iterdir()):
            parser.error('Use a new output directory for the paper suite')
        write_json(plan_path, paper_plan)
    # Record the entire plan so interrupted suites still show pending jobs.
    for job, content, digest, source in jobs:
        job.mkdir(parents=True, exist_ok=True)
        (job / 'config.toml').write_text(content)
        if not (job / 'status.json').exists():
            write_json(job / 'status.json', dict(status='planned', source=str(source.resolve()),
                                               config_sha256=digest))
    failures = 0
    for job, content, digest, source in jobs:
        job.mkdir(parents=True, exist_ok=True)
        (job / 'config.toml').write_text(content)
        status_path = job / 'status.json'
        previous = json.loads(status_path.read_text()) if status_path.exists() else {}
        if args.resume and previous.get('status') == 'success':
            print(f'SKIP {job.name}', flush=True)
            continue
        status = dict(status='planned', source=str(source.resolve()), config_sha256=digest)
        if args.dry_run:
            if not previous:
                write_json(status_path, status)
            print(f'PLAN {job.name}', flush=True)
            continue
        # Archive partial attempts instead of mixing rounds from separate runs.
        if (job / 'rounds.parquet').exists() or previous.get('status') in ('failed', 'running', 'interrupted'):
            archive = job / ('attempt_' + uuid.uuid4().hex[:8])
            archive.mkdir()
            for filename in ('rounds.parquet', 'detection.json', 'status.json', 'console.log', 'experiment.log'):
                path = job / filename
                if path.exists():
                    path.rename(archive / filename)
        status.update(status='running', started_at=datetime.now().astimezone().isoformat())
        write_json(status_path, status)
        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads))
        env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
        start = time.monotonic()
        print(f'RUN {job.name} -> {job / "console.log"}', flush=True)
        interrupted = False
        try:
            with (job / 'console.log').open('w') as stream:
                code = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker', str(job)],
                                      cwd=job, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                      pass_fds=(lock.fileno(),)).returncode
            status.update(status='success' if code == 0 else 'failed', returncode=code)
            failures += code != 0
        except OSError as error:
            status.update(status='failed', returncode=-1, error=str(error))
            failures += 1
        except KeyboardInterrupt:
            status.update(status='interrupted', returncode=130)
            interrupted = True
        finally:
            status['elapsed_seconds'] = time.monotonic() - start
            write_json(status_path, status)
            collect(output)
        if interrupted:
            return 130
    print(collect(output))
    print(f'Artifacts: {output}', flush=True)
    return 1 if failures else 0


def lock_batch(output, parser):
    lock = (output / '.batch.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        parser.error(f'Another batch process is using {output}')
    return lock


if __name__ == '__main__':
    raise SystemExit(main())
