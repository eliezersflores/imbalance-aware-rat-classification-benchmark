'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Driver that runs the full benchmark: every backbone of the registry, under
every imbalance-aware treatment, trained and then evaluated on the test
partition.

Each configuration runs in its own subprocess. This is deliberate: it
guarantees that the GPU memory and the TensorFlow graph of one backbone cannot
affect the next, and it means a failure in one configuration does not abort the
remaining ones. Runs are sequential, so the measured training times remain
comparable.

Usage:
    python run_benchmark.py                     # everything, skipping finished runs
    python run_benchmark.py --weighting none class+rec
    python run_benchmark.py --backbone resnet50 --force
'''

import argparse
import os
import subprocess
import sys
import time

import common
from backbones import BACKBONE_ORDER, BACKBONES


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        '--backbone',
        nargs='+',
        choices=sorted(BACKBONES),
        default=BACKBONE_ORDER,
    )
    parser.add_argument(
        '--weighting',
        nargs='+',
        choices=list(common.WEIGHTINGS),
        default=list(common.WEIGHTINGS),
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Re-run configurations that already have results.',
    )
    parser.add_argument(
        '--log-dir',
        default='./results/logs',
        help='Where the per-run stdout/stderr logs are written.',
    )

    return parser.parse_args()


def run_step(script, backbone, weighting, log_path, force):
    cmd = [
        sys.executable, script,
        '--backbone', backbone,
        '--weighting', weighting,
    ]

    if not force:
        cmd.append('--skip-existing')

    with open(log_path, 'w', encoding='utf-8') as log:
        proc = subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )

    return proc.returncode


def main():
    args = parse_args()

    os.makedirs(args.log_dir, exist_ok=True)

    configs = [(b, w) for b in args.backbone for w in args.weighting]

    print(f'Benchmark: {len(configs)} configuration(s)\n')

    failures = []
    t_start = time.perf_counter()

    for i, (backbone, weighting) in enumerate(configs, start=1):
        tag = common.run_tag(backbone, weighting)
        print(f'[{i}/{len(configs)}] {tag}', flush=True)

        t0 = time.perf_counter()

        for script in ('train.py', 'test.py'):
            log_path = os.path.join(
                args.log_dir, f'{tag}_{script.replace(".py", "")}.log'
            )

            code = run_step(script, backbone, weighting, log_path, args.force)

            if code != 0:
                print(f'    FAILED {script} (exit {code}); see {log_path}', flush=True)
                failures.append((tag, script, log_path))
                break

            print(f'    {script} ok', flush=True)

        print(f'    elapsed: {(time.perf_counter() - t0) / 60:.1f} min', flush=True)

    total = (time.perf_counter() - t_start) / 60
    print(f'\nBenchmark finished in {total:.1f} min')

    if failures:
        print(f'{len(failures)} failure(s):')
        for tag, script, log_path in failures:
            print(f'  {tag} / {script}: {log_path}')
        sys.exit(1)

    print('All configurations completed.')


if __name__ == '__main__':
    main()
