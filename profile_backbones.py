'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Measures the computational cost of every backbone of the benchmark: parameter
counts, multiply-accumulate operations (MACs) per inference, on-disk model
size, and measured inference latency and throughput on both GPU and CPU.

This closes a gap of the conference version, which claimed computational
efficiency without ever measuring it. The numbers produced here are what
populates the cost table of the journal paper, so that the accuracy of each
backbone can be read against its actual deployment cost rather than against
its reputation.

Latency is reported at batch size 1, which is the relevant figure for a sensor
classifying segments as they arrive, and throughput at batch size 32, which is
the relevant figure for batch reprocessing of archived spectrum data. Both are
measured on the complete model, head included, and after a warm-up phase, so
that graph tracing and kernel autotuning are not counted.

CPU and GPU latency are measured in separate invocations. Placing a model on
the CPU while a GPU is visible does not work reliably: Keras keeps the
variables on the GPU, and architectures whose blocks compile into
StatefulPartitionedCall, such as ConvNeXt, then fail outright instead of
falling back. Hiding the accelerator altogether is the only way to obtain a
CPU measurement of the same model, so --device cpu re-executes the script with
CUDA_VISIBLE_DEVICES emptied and merges the result into the same file.

Usage:
    python profile_backbones.py                  # GPU pass, then CPU pass
    python profile_backbones.py --device gpu     # GPU only
    python profile_backbones.py --device cpu     # CPU only
    python profile_backbones.py --backbone mobilenetv3_small

Results are written to results/cost/cost_profile.json and .csv.
'''

import argparse
import csv
import json
import os
import time

import numpy as np
import tensorflow as tf

import common
from backbones import BACKBONE_ORDER, BACKBONES, build_backbone

# MEASUREMENT SETTINGS
#
# WARMUP_RUNS are discarded: the first calls pay for graph tracing, memory
# allocation and, on GPU, kernel autotuning. The median of TIMED_RUNS is
# reported rather than the mean, so that an occasional scheduling hiccup does
# not inflate the result.

WARMUP_RUNS = 20
TIMED_RUNS = 100
THROUGHPUT_BATCH = 32
THROUGHPUT_RUNS = 20

# CPU inference is two to three orders of magnitude slower, so fewer
# repetitions are used there to keep the measurement tractable.
CPU_TIMED_RUNS = 20

COST_RESULTS_DIR = './results/cost'


def iter_layers(layer):
    '''Yields every layer of a model, descending into nested submodels.

    The backbones are attached as a single nested layer, so a flat walk over
    model.layers would see one opaque node instead of the convolutions inside
    it.
    '''
    yield layer

    for sublayer in getattr(layer, 'layers', []):
        yield from iter_layers(sublayer)


def _spatial_size(shape):
    '''Returns the number of output positions of a feature map.'''
    dims = [d for d in shape[1:-1] if d is not None]
    size = 1

    for d in dims:
        size *= int(d)

    return size


def count_macs(model):
    '''Counts multiply-accumulate operations for a single 224x224x3 input.

    The count is analytic: it walks the layer graph and accumulates the
    multiply-accumulate operations of the layer types that dominate the cost of
    these architectures, namely convolutions, depthwise convolutions and dense
    layers. Everything else -- normalization, activation, pooling, residual
    additions -- contributes a number of operations proportional to the feature
    map size rather than to its product with the kernel, and is therefore
    negligible at this scale; this is the same convention under which the MAC
    counts of these architectures are usually published.

    An analytic count is used in preference to the TensorFlow graph profiler
    because the latter silently skips operations whose shapes it cannot infer.
    On ConvNeXt it reported 0.016 GMACs for a 28 M-parameter network, which is
    not a number that can be put in a table.
    '''
    macs = 0

    for layer in iter_layers(model):
        cls = type(layer).__name__

        try:
            if cls == 'DepthwiseConv2D':
                kh, kw = layer.kernel_size
                channels = int(layer.input.shape[-1])
                macs += _spatial_size(layer.output.shape) * channels * kh * kw

            elif cls in ('Conv2D', 'SeparableConv2D'):
                kh, kw = layer.kernel_size
                c_in = int(layer.input.shape[-1])
                c_out = int(layer.output.shape[-1])
                groups = int(getattr(layer, 'groups', 1) or 1)

                positions = _spatial_size(layer.output.shape)

                if cls == 'SeparableConv2D':
                    # Depthwise stage followed by a pointwise stage.
                    macs += positions * c_in * kh * kw
                    macs += positions * c_in * c_out
                else:
                    macs += positions * (c_in // groups) * c_out * kh * kw

            elif cls == 'Dense':
                c_in = int(layer.input.shape[-1])
                c_out = int(layer.output.shape[-1])

                # A dense layer applied to a rank-4 tensor acts independently
                # on every spatial position, which is how the pointwise stages
                # of the ConvNeXt blocks are implemented in Keras. Ignoring
                # those positions undercounts that family by an order of
                # magnitude.
                macs += _spatial_size(layer.output.shape) * c_in * c_out

        except (AttributeError, TypeError, ValueError) as exc:
            print(f'  [warn] skipped {cls} in MAC count: '
                  f'{type(exc).__name__}: {exc}')

    return int(macs)


def measure_latency(model, device, batch_size, warmup, runs):
    '''Returns the median wall-clock time of one forward pass, in milliseconds.'''
    shape = (batch_size, common.IMG_SIZE[0], common.IMG_SIZE[1], 3)

    with tf.device(device):
        x = tf.random.uniform(shape, minval=0.0, maxval=255.0, dtype=tf.float32)

        predict = tf.function(
            lambda t: model(t, training=False),
            reduce_retracing=True,
        )

        for _ in range(warmup):
            predict(x)

        # Force completion of any queued asynchronous work before timing.
        _ = predict(x).numpy()

        samples = []

        for _ in range(runs):
            t0 = time.perf_counter()
            _ = predict(x).numpy()
            samples.append((time.perf_counter() - t0) * 1000.0)

    return float(np.median(samples)), float(np.percentile(samples, 95))


def model_size_mb(model, tmp_path):
    '''Serialized size of the model in MiB, as it would be shipped to a sensor.'''
    model.save(tmp_path)
    size = os.path.getsize(tmp_path) / (1024.0 ** 2)
    os.remove(tmp_path)
    return float(size)


def profile_one(name, num_classes, device):
    print(f'Profiling {BACKBONES[name]["label"]} on {device.upper()} ...')

    backbone, preprocess = build_backbone(name, common.IMG_SIZE)
    model = common.build_model(backbone, preprocess, num_classes, f'{name}_profile')

    record = {
        'backbone': name,
        'label': BACKBONES[name]['label'],
        'family': BACKBONES[name]['family'],
    }

    if device == 'gpu':
        # The static counters are collected in the GPU pass only, since they
        # do not depend on the execution device.
        record.update({
            'total_params': int(model.count_params()),
            'trainable_params': int(
                sum(np.prod(w.shape) for w in model.trainable_weights)
            ),
            'backbone_params': int(backbone.count_params()),
            'macs': count_macs(model),
        })

        os.makedirs(COST_RESULTS_DIR, exist_ok=True)
        record['model_size_mb'] = model_size_mb(
            model, os.path.join(COST_RESULTS_DIR, f'_tmp_{name}.keras')
        )

        lat, lat_p95 = measure_latency(
            model, '/GPU:0', 1, WARMUP_RUNS, TIMED_RUNS,
        )
        thr, _ = measure_latency(
            model, '/GPU:0', THROUGHPUT_BATCH, WARMUP_RUNS, THROUGHPUT_RUNS,
        )

        record['gpu_latency_ms'] = lat
        record['gpu_latency_p95_ms'] = lat_p95
        record['gpu_throughput_img_s'] = THROUGHPUT_BATCH / (thr / 1000.0)

    else:
        lat, lat_p95 = measure_latency(
            model, '/CPU:0', 1, 5, CPU_TIMED_RUNS,
        )
        record['cpu_latency_ms'] = lat
        record['cpu_latency_p95_ms'] = lat_p95

    tf.keras.backend.clear_session()

    return record


def merge_records(existing, new):
    '''Merges a new pass into the stored profile, keyed by backbone.'''
    merged = {r['backbone']: dict(r) for r in existing}

    for r in new:
        merged.setdefault(r['backbone'], {}).update(r)

    return [merged[b] for b in BACKBONE_ORDER if b in merged]


def save(records):
    os.makedirs(COST_RESULTS_DIR, exist_ok=True)

    json_path = os.path.join(COST_RESULTS_DIR, 'cost_profile.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(records, f, indent=2)

    csv_path = os.path.join(COST_RESULTS_DIR, 'cost_profile.csv')
    fields = sorted({k for r in records for k in r})

    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval='')
        writer.writeheader()
        writer.writerows(records)

    return json_path, csv_path


def load_existing():
    json_path = os.path.join(COST_RESULTS_DIR, 'cost_profile.json')

    if not os.path.isfile(json_path):
        return []

    with open(json_path, encoding='utf-8') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--backbone',
        action='append',
        choices=sorted(BACKBONES),
        help='Profile only the given backbone (may be repeated).',
    )
    parser.add_argument(
        '--device',
        choices=['gpu', 'cpu', 'both'],
        default='both',
        help='Which pass to run (default: both, as two subprocesses).',
    )
    args = parser.parse_args()

    names = args.backbone or BACKBONE_ORDER

    if args.device == 'both':
        # Re-execute one pass per device. The CPU pass needs the accelerator
        # hidden before TensorFlow initializes, which cannot be undone within
        # a live process.
        import subprocess
        import sys

        for device in ('gpu', 'cpu'):
            env = dict(os.environ)
            if device == 'cpu':
                env['CUDA_VISIBLE_DEVICES'] = ''

            cmd = [sys.executable, __file__, '--device', device]
            for n in names:
                cmd += ['--backbone', n]

            print(f'\n=== {device.upper()} pass ===', flush=True)
            proc = subprocess.run(cmd, env=env, check=False)

            if proc.returncode != 0:
                raise SystemExit(f'{device} pass failed (exit {proc.returncode})')

        records = load_existing()

        print('\nCost profile:')
        for r in records:
            macs = f'{r["macs"] / 1e9:.3f}G' if r.get('macs') else 'n/a'
            print(f'  {r["label"]:<20} '
                  f'params={r.get("total_params", 0) / 1e6:6.2f}M  '
                  f'MACs={macs:>8}  '
                  f'GPU={r.get("gpu_latency_ms", float("nan")):6.2f}ms  '
                  f'CPU={r.get("cpu_latency_ms", float("nan")):6.1f}ms')
        return

    common.setup_runtime()

    has_gpu = bool(tf.config.list_physical_devices('GPU'))

    if args.device == 'gpu' and not has_gpu:
        raise SystemExit('No GPU visible; cannot run the GPU pass.')

    if args.device == 'cpu' and has_gpu:
        print('[warn] A GPU is still visible during the CPU pass; variables '
              'may be placed on it. Run with CUDA_VISIBLE_DEVICES="".')

    _, _, _, class_names = common.list_crops(common.DATA_DIR)
    num_classes = len(class_names)

    records = [profile_one(n, num_classes, args.device) for n in names]

    json_path, csv_path = save(merge_records(load_existing(), records))

    print(f'\nSaved {args.device.upper()} pass to {json_path} and {csv_path}')


if __name__ == '__main__':
    main()
