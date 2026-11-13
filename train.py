'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Trains one (backbone, weighting) configuration of the benchmark on the
training-validation partition of the ElectroSense PSD Spectrum Dataset.

The training/validation partition is performed at the RECORDING level (i.e.,
grouped by the source .npy spectrum matrix that originated each spectrogram
crop), which prevents the data leakage that occurs when crops extracted from
the same recording are scattered across the training and validation subsets.
The split is driven by a fixed seed and is therefore identical for every
backbone, so the comparison is paired.

Usage:
    python train.py --backbone mobilenetv3_small --weighting class+rec

Training and validation metrics, confusion matrices, plots and trained model
weights are saved to results/trainval/<backbone>_<weighting>/.
'''

import argparse
import json
import os
import time

import numpy as np
from tensorflow import keras

import common
from backbones import BACKBONES, build_backbone


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        '--backbone',
        required=True,
        choices=sorted(BACKBONES),
        help='Feature extractor to train.',
    )
    parser.add_argument(
        '--weighting',
        default='class+rec',
        choices=list(common.WEIGHTINGS),
        help=(
            'Imbalance-aware treatment: '
            '"none" for the plain baseline, '
            '"class" for inverse-frequency class weights only, '
            '"class+rec" for class weights plus recording weights and the '
            'resampling cap (default).'
        ),
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=common.EPOCHS,
        help=f'Maximum number of epochs (default: {common.EPOCHS}).',
    )
    parser.add_argument(
        '--split-seed',
        type=int,
        default=None,
        help='Resampled-partition seed; omit for the original materialized split.',
    )
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='Return immediately if the run directory already holds a model.',
    )

    return parser.parse_args()


def main():
    args = parse_args()

    tag = common.run_tag(args.backbone, args.weighting, args.split_seed)
    out_dir = os.path.join(common.TRAINVAL_RESULTS_DIR, tag)
    os.makedirs(out_dir, exist_ok=True)

    model_path = os.path.join(out_dir, 'model.keras')

    if args.skip_existing and os.path.isfile(model_path):
        print(f'[skip] {tag}: model.keras already exists.')
        return

    common.setup_runtime()

    # DATASET PREPARATION

    if args.split_seed is None:
        file_paths, labels, groups, class_names = common.list_crops(common.DATA_DIR)
        num_classes = len(class_names)
        is_val, rng = common.build_split(labels, groups, num_classes)
    else:
        file_paths, labels, groups, class_names = common.list_all_crops()
        num_classes = len(class_names)
        is_test, is_val, rng = common.build_three_way_split(
            labels, groups, num_classes, args.split_seed)
        keep = ~is_test
        file_paths, labels, groups = file_paths[keep], labels[keep], groups[keep]
        is_val = is_val[keep]

    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]

    train_paths, train_labels, train_groups = (
        file_paths[train_idx], labels[train_idx], groups[train_idx]
    )
    val_paths, val_labels, val_groups = (
        file_paths[val_idx], labels[val_idx], groups[val_idx]
    )

    # Data leakage guard: no recording may contribute crops to both subsets.
    leaked = set(train_groups) & set(val_groups)
    assert not leaked, f'Data leakage detected in {len(leaked)} recording(s).'

    max_crops = (common.MAX_CROPS_PER_RECORDING
                 if args.weighting in ('class+rec', 'class+cap') else 0)

    train_paths, train_labels, train_groups = common.apply_recording_cap(
        train_paths, train_labels, train_groups, rng, max_crops,
    )

    sample_weights, class_counts, class_weights = common.compute_sample_weights(
        train_labels, train_groups, num_classes, args.weighting,
    )

    print(f'Run: {tag}')
    print(f'Weighting: {args.weighting} (max crops per recording: {max_crops})')
    print(f'Recordings: {len(set(groups))} '
          f'(train: {len(set(train_groups))}, val: {len(set(val_groups))})')
    print(f'Crops: {len(file_paths)} '
          f'(train: {len(train_paths)}, val: {len(val_paths)})')

    for i, name in enumerate(class_names):
        print(f'  {name}: train={int(class_counts[i])} crops, '
              f'val={int(np.sum(val_labels == i))} crops, '
              f'weight={class_weights[i]:.4f}')

    with open(os.path.join(out_dir, 'split_summary.txt'), 'w', encoding='utf-8') as f:
        f.write(f'Run: {tag}\n')
        f.write(f'Backbone: {args.backbone}\n')
        f.write(f'Weighting: {args.weighting}\n')
        f.write(f'Max crops per recording (train): {max_crops}\n')
        f.write(f'Augmentation: {common.USE_AUGMENTATION} '
                f'(contrast={common.AUG_CONTRAST}, '
                f'brightness={common.AUG_BRIGHTNESS})\n')
        f.write('Split: stratified group split by recording (no crop-level leakage)\n')
        f.write(f'Seed: {common.SEED}\n')
        f.write(f'Validation fraction (target): {common.VAL_SPLIT}\n\n')
        f.write(f'Recordings: total={len(set(groups))}, '
                f'train={len(set(train_groups))}, val={len(set(val_groups))}\n')
        f.write(f'Crops: total={len(file_paths)}, '
                f'train={len(train_paths)}, val={len(val_paths)}\n\n')
        f.write('Per-class:\n')

        for i, name in enumerate(class_names):
            n_train_g = len({g for g, y in zip(train_groups, train_labels) if y == i})
            n_val_g = len({g for g, y in zip(val_groups, val_labels) if y == i})
            f.write(
                f'{name}\t'
                f'train_recordings={n_train_g}\tval_recordings={n_val_g}\t'
                f'train_crops={int(class_counts[i])}\t'
                f'val_crops={int(np.sum(val_labels == i))}\t'
                f'weight={class_weights[i]:.6f}\n'
            )

        f.write('\nValidation recordings:\n')
        for g in sorted(set(val_groups)):
            f.write(f'{g}\n')

    # MODEL

    train_ds = common.make_ds(
        train_paths, train_labels, training=True, weights=sample_weights,
    )
    val_ds = common.make_ds(val_paths, val_labels, training=False)

    backbone, preprocess = build_backbone(args.backbone, common.IMG_SIZE)
    model = common.build_model(backbone, preprocess, num_classes, tag)

    model.compile(
        optimizer=keras.optimizers.AdamW(
            learning_rate=common.LR,
            weight_decay=common.WEIGHT_DECAY,
        ),
        loss=(common.sparse_focal_loss(
                  [class_weights[i] for i in range(num_classes)])
              if args.weighting == 'focal'
              else keras.losses.SparseCategoricalCrossentropy()),
        metrics=['accuracy'],
    )

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=common.RLRP_FACTOR,
            patience=common.RLRP_PATIENCE,
            min_lr=common.MIN_LR,
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=common.EARLYSTOP_PATIENCE,
            restore_best_weights=True,
        ),
        keras.callbacks.CSVLogger(os.path.join(out_dir, 'history.csv'), append=False),
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(out_dir, 'best.weights.h5'),
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=True,
        ),
    ]

    # The weights computed above already carry both weighting levels, so they
    # are passed through the dataset as sample weights rather than via
    # class_weight.
    t0 = time.perf_counter()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )

    train_seconds = time.perf_counter() - t0

    model.save_weights(os.path.join(out_dir, 'final.weights.h5'))
    model.load_weights(os.path.join(out_dir, 'best.weights.h5'))

    val_loss, _ = model.evaluate(val_ds, verbose=0)

    common.plot_history(history, out_dir)
    metrics = common.evaluate_full(
        model, val_ds, class_names, out_dir, val_loss, 'Validation',
    )

    metrics.update({
        'run_tag': tag,
        'backbone': args.backbone,
        'weighting': args.weighting,
        'epochs_run': len(history.history['loss']),
        'train_seconds': train_seconds,
        'total_params': int(model.count_params()),
        'trainable_params': int(
            sum(np.prod(w.shape) for w in model.trainable_weights)
        ),
    })

    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    model.save(model_path)

    print(f'Saved outputs to: {out_dir}')
    print(f'Validation macro-F1: {metrics["macro_f1"]:.4f} '
          f'({metrics["epochs_run"]} epochs, {train_seconds / 60:.1f} min)')


if __name__ == '__main__':
    main()
