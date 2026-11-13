'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Evaluates one trained (backbone, weighting) configuration on the held-out test
partition. The test partition is built at the recording level by
split_dataset.py, so no recording contributes crops to both the
training-validation and the test subsets.

Besides the segment-level metrics, this script also reports the
spectrogram-level metrics obtained by majority voting over the segments of
each recording, which is how the model is meant to be used in deployment.

Usage:
    python test.py --backbone mobilenetv3_small --weighting class+rec

Test metrics, confusion matrices and evaluation reports are saved to
results/test/<backbone>_<weighting>/.
'''

import argparse
import collections
import json
import os

import numpy as np
from tensorflow import keras

import common
from backbones import BACKBONES


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('--backbone', required=True, choices=sorted(BACKBONES))
    parser.add_argument(
        '--weighting',
        default='class+rec',
        choices=list(common.WEIGHTINGS),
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
        help='Return immediately if the run has already been evaluated.',
    )

    return parser.parse_args()


def majority_vote_metrics(y_true, y_pred, groups, class_names):
    '''Aggregates segment predictions into one prediction per spectrogram.

    In deployment a full spectrogram is labeled by majority voting over its
    segments, so this is the operating point that actually matters. Ties are
    broken by the lowest class index, which is deterministic and, given how
    rarely ties occur, immaterial to the reported numbers.
    '''
    num_classes = len(class_names)

    votes = collections.defaultdict(list)
    truth = {}

    for yt, yp, g in zip(y_true, y_pred, groups):
        votes[g].append(int(yp))
        truth[g] = int(yt)

    rec_true = []
    rec_pred = []

    for g in sorted(votes):
        counts = np.bincount(votes[g], minlength=num_classes)
        rec_true.append(truth[g])
        rec_pred.append(int(np.argmax(counts)))

    rec_true = np.array(rec_true, dtype=np.int64)
    rec_pred = np.array(rec_pred, dtype=np.int64)

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for yt, yp in zip(rec_true, rec_pred):
        cm[yt, yp] += 1

    tp = np.diag(cm).astype(np.float64)
    fp = (cm.sum(axis=0) - tp).astype(np.float64)
    fn = (cm.sum(axis=1) - tp).astype(np.float64)

    precision = tp / np.maximum(tp + fp, 1.0)
    recall = tp / np.maximum(tp + fn, 1.0)
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-12)

    return {
        'n_spectrograms': int(len(rec_true)),
        'accuracy': float((rec_true == rec_pred).mean()),
        'macro_precision': float(np.mean(precision)),
        'macro_recall': float(np.mean(recall)),
        'macro_f1': float(np.mean(f1)),
        'per_class_recall': recall.tolist(),
        'confusion_matrix': cm.tolist(),
    }, cm


def main():
    args = parse_args()

    tag = common.run_tag(args.backbone, args.weighting, args.split_seed)

    model_dir = os.path.join(common.TRAINVAL_RESULTS_DIR, tag)
    out_dir = os.path.join(common.TEST_RESULTS_DIR, tag)
    os.makedirs(out_dir, exist_ok=True)

    metrics_path = os.path.join(out_dir, 'metrics.json')

    if args.skip_existing and os.path.isfile(metrics_path):
        print(f'[skip] {tag}: already evaluated.')
        return

    model_path = os.path.join(model_dir, 'model.keras')

    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f'Trained model not found: {model_path}. Run train.py first.'
        )

    common.setup_runtime()

    if args.split_seed is None:
        file_paths, labels, groups, class_names = common.list_crops(common.TEST_DIR)
    else:
        file_paths, labels, groups, class_names = common.list_all_crops()
        is_test, _, _ = common.build_three_way_split(
            labels, groups, len(class_names), args.split_seed)
        file_paths, labels, groups = (
            file_paths[is_test], labels[is_test], groups[is_test])

    test_ds = common.make_ds(file_paths, labels, training=False)

    # compile=False: inference does not need the training loss, and the
    # focal variant uses a custom loss function that load_model cannot
    # deserialize without it.
    model = keras.models.load_model(
        model_path,
        custom_objects={'PerCropMinMax': common.PerCropMinMax},
        compile=False,
    )
    # Recompiled with the plain cross-entropy: the reported test loss is
    # informational only; every table metric is computed from predictions.
    model.compile(loss=keras.losses.SparseCategoricalCrossentropy(),
                  metrics=['accuracy'])

    test_loss, _ = model.evaluate(test_ds, verbose=0)

    metrics = common.evaluate_full(
        model, test_ds, class_names, out_dir, test_loss, 'Test',
    )

    # Spectrogram-level evaluation by majority voting over segments.
    probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(probs, axis=1).astype(np.int64)

    vote_metrics, vote_cm = majority_vote_metrics(
        labels, y_pred, groups, class_names,
    )

    np.savetxt(
        os.path.join(out_dir, 'confusion_matrix_vote.csv'),
        vote_cm, fmt='%d', delimiter=',',
    )

    vote_cm_norm = (
        vote_cm.astype(np.float64)
        / np.maximum(vote_cm.sum(axis=1, keepdims=True), 1.0)
    )
    common.save_cm(vote_cm_norm, class_names, out_dir, 'cm_vote_norm', '.2f')

    metrics.update({
        'run_tag': tag,
        'backbone': args.backbone,
        'weighting': args.weighting,
        'majority_vote': vote_metrics,
    })

    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(out_dir, 'metrics.txt'), 'a', encoding='utf-8') as f:
        f.write('\nSpectrogram-level (majority voting over segments):\n')
        f.write(f'Spectrograms: {vote_metrics["n_spectrograms"]}\n')
        f.write(f'Accuracy:        {vote_metrics["accuracy"]:.6f}\n')
        f.write(f'Macro precision: {vote_metrics["macro_precision"]:.6f}\n')
        f.write(f'Macro recall:    {vote_metrics["macro_recall"]:.6f}\n')
        f.write(f'Macro F1:        {vote_metrics["macro_f1"]:.6f}\n')

    print(f'Saved test outputs to: {out_dir}')
    print(f'Segment-level macro-F1: {metrics["macro_f1"]:.4f} | '
          f'mean per-class recall: {metrics["macro_recall"]:.4f}')
    print(f'Spectrogram-level macro-F1: {vote_metrics["macro_f1"]:.4f} | '
          f'accuracy: {vote_metrics["accuracy"]:.4f}')


if __name__ == '__main__':
    main()
