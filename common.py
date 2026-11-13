'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Shared configuration, data handling, metrics and plotting code for the
backbone benchmark. Everything that has to be identical across the compared
architectures lives here, so that the only thing that changes from one run to
the next is the backbone itself and the imbalance-aware treatment.

The recording-level split, the per-sample weighting scheme and the input
preprocessing are ported unchanged from the SBrT 2026 version of this work
(https://github.com/eliezersflores/imbalance-aware-rat-spectrogram-classification),
so that the MobileNetV3-Small rows of the benchmark reproduce the numbers
reported there.
'''

import collections
import os
import re

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

# STRUCTURAL HYPERPARAMETERS
#
# Shared by every backbone: the classification head and the input resolution
# are kept fixed so that differences in the results can be attributed to the
# feature extractor rather than to the head or to the input size.

IMG_SIZE = (224, 224)
DENSE_UNITS = 300

# REGULARIZATION HYPERPARAMETERS

DROPOUT_IN = 0.2
DROPOUT_HEAD = 0.3
WEIGHT_DECAY = 1e-4

# OPTIMIZATION HYPERPARAMETERS

BATCH_SIZE = 32
EPOCHS = 100
LR = 3e-4

# EARLY STOPPING AND LR SCHEDULER HYPERPARAMETERS

RLRP_FACTOR = 0.5
RLRP_PATIENCE = 10
EARLYSTOP_PATIENCE = 25
MIN_LR = 1e-6

# DATA AUGMENTATION
#
# Electrosense receivers differ mainly in gain and noise floor, which on the dB
# scale of the spectrogram is an affine transformation, i.e. a change of
# contrast and brightness. Jittering both emulates unseen sensors and is the
# only augmentation applied.

USE_AUGMENTATION = True
AUG_CONTRAST = 0.3
AUG_BRIGHTNESS = 0.3

# VALIDATION SPLIT SETTINGS
#
# The validation subset is obtained with a stratified GROUP split: all crops
# extracted from a given recording are kept together, either in the training
# subset or in the validation subset, but never in both. See
# select_val_groups() for why a randomized search is used instead of a plain
# GroupKFold.

VAL_SPLIT = 0.2
SPLIT_TRIALS = 4000

# REPRODUCIBILITY
#
# The seed drives the split, the weight initialization of the head and the
# augmentation, so the same value is used for every backbone: all models are
# therefore trained and validated on exactly the same recordings.

SEED = 5

# PATHS

DATA_DIR = './images/trainval'
TEST_DIR = './images/test'
TRAINVAL_RESULTS_DIR = './results/trainval'
TEST_RESULTS_DIR = './results/test'

# WEIGHTING VARIANTS
#
# 'none'      : plain, imbalance-agnostic baseline.
# 'class'     : class weights only, i.e. the usual inverse-frequency scheme.
# 'class+rec' : class weights plus recording weights, plus the resampling cap,
#               which is the imbalance-aware treatment proposed in the SBrT
#               version of this work and the default here.
#
# The intermediate 'class' variant is new with respect to the conference paper
# and makes it possible to tell how much of the gain comes from equalizing the
# classes and how much from equalizing the recordings inside each class.

# Ablation variants of the proposed DBCE ('class+rec'):
# 'class+recw' : class + recording weights, WITHOUT the resampling cap.
# 'class+cap'  : class weights + resampling cap, WITHOUT recording weights.
# 'focal'      : focal loss (gamma=2, inverse-frequency alpha), a competitive
#                imbalance-aware baseline from the literature.
WEIGHTINGS = ('none', 'class', 'class+rec', 'class+recw', 'class+cap', 'focal')

MAX_CROPS_PER_RECORDING = 60


class PerCropMinMax(keras.layers.Layer):
    '''Rescales each crop of the batch to the full 0-255 range.

    build_images_trainval.py maps every spectrum to grayscale with a single
    global dB range, so each receiver keeps its own gain and noise floor in the
    image. Rescaling each crop removes that sensor-dependent offset. It is a
    layer rather than a preprocessing step so that the exact same operation is
    applied at training and at inference time.
    '''

    def call(self, inputs):
        lo = tf.reduce_min(inputs, axis=[1, 2], keepdims=True)
        hi = tf.reduce_max(inputs, axis=[1, 2], keepdims=True)
        return 255.0 * (inputs - lo) / tf.maximum(hi - lo, 1e-6)

    def compute_output_shape(self, input_shape):
        return input_shape


def sparse_focal_loss(alpha, gamma=2.0):
    '''Sparse-label focal loss (Lin et al., 2017) with per-class alpha.

    alpha is the inverse-frequency class weight vector, so this is the
    standard class-balanced focal baseline.
    '''
    alpha = tf.constant(alpha, dtype=tf.float32)

    def loss(y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        p = tf.gather(y_pred, y_true, batch_dims=1)
        p = tf.clip_by_value(p, 1e-7, 1.0)
        a = tf.gather(alpha, y_true)
        return -a * tf.pow(1.0 - p, gamma) * tf.math.log(p)

    return loss


def setup_runtime():
    '''Fixes the seeds and enables GPU memory growth.'''
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()

    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)


def run_tag(backbone, weighting, split_seed=None):
    '''Canonical identifier of a (backbone, weighting) run.'''
    if weighting not in WEIGHTINGS:
        raise ValueError(
            f'Unknown weighting {weighting!r}. Available: {", ".join(WEIGHTINGS)}'
        )

    suffix = {
        'none': 'without_weighting',
        'class': 'class_weighting',
        'class+rec': 'with_weighting',
        'class+recw': 'class_rec_weights',
        'class+cap': 'class_cap',
        'focal': 'focal',
    }[weighting]

    tag = f'{backbone}_{suffix}'
    if split_seed is not None:
        tag += f'_seed{split_seed}'
    return tag


# DATA LOADING
#
# Crops produced by build_images_trainval.py are named '<source_id>_k<NN>.png',
# where <source_id> identifies the recording (.npy spectrum matrix) they were
# extracted from. Stripping the '_k<NN>' suffix therefore recovers the group.

CROP_SUFFIX_RE = re.compile(r'_k\d+$')


def source_id_of(file_path):
    stem = os.path.splitext(os.path.basename(file_path))[0]
    return CROP_SUFFIX_RE.sub('', stem)


def list_crops(data_dir):
    '''Collects crop paths, integer labels, class names and recording groups.'''
    class_names = sorted(
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    )

    class_to_idx = {name: i for i, name in enumerate(class_names)}

    file_paths = []
    labels = []
    groups = []

    for cname in class_names:
        cdir = os.path.join(data_dir, cname)

        for root, _, files in os.walk(cdir):
            for file in sorted(files):
                if file.endswith('.png'):
                    fp = os.path.join(root, file)
                    file_paths.append(fp)
                    labels.append(class_to_idx[cname])
                    groups.append(f'{cname}/{source_id_of(fp)}')

    return (
        np.array(file_paths, dtype=np.str_),
        np.array(labels, dtype=np.int32),
        np.array(groups, dtype=np.str_),
        class_names,
    )


def select_val_groups(labels, groups, class_idx, rng):
    '''Picks the validation recordings of one class by randomized search.

    The number of validation recordings is fixed to VAL_SPLIT of the recordings
    of the class, and among random subsets of that size the one whose crop
    fraction is closest to VAL_SPLIT is kept. Recording sizes are extremely
    skewed in this dataset (a single 'dab' recording accounts for about 76% of
    the crops of its class), so targeting the recording count rather than the
    crop count is what keeps the huge recordings in the training subset, which
    gives validation a per-class profile similar to the test partition. At
    least one recording is always left in the training subset.
    '''
    counts = collections.Counter(groups[labels == class_idx])
    group_ids = sorted(counts)

    n_groups = len(group_ids)
    n_crops = sum(counts.values())

    n_val_groups = min(max(2, int(round(VAL_SPLIT * n_groups))), n_groups - 1)

    best_score = None
    best_chosen = None

    for _ in range(SPLIT_TRIALS):
        chosen = [group_ids[j] for j in rng.permutation(n_groups)[:n_val_groups]]
        cum = sum(counts[g] for g in chosen)

        score = abs(cum / n_crops - VAL_SPLIT)

        if best_score is None or score < best_score:
            best_score = score
            best_chosen = chosen

    return set(best_chosen)


def select_test_groups(labels, groups, class_idx, rng):
    '''Picks the test recordings of one class: a plain stratified 20% of its
    recordings, mirroring the construction of the original materialized
    partition. At least two recordings are always left outside the test set.'''
    ids = sorted(set(groups[labels == class_idx]))
    n = len(ids)
    n_test = min(max(1, int(round(0.2 * n))), n - 2)
    return {ids[j] for j in rng.permutation(n)[:n_test]}


def build_three_way_split(labels, groups, num_classes, split_seed):
    '''Recording-level train/val/test masks of one resampled partition.

    Used by the repeated-partition evaluation: the union of the materialized
    trainval and test images is re-split with a seed-specific generator, test
    first (stratified by recording count) and validation afterwards (the same
    segment-balanced randomized search used by build_split).
    '''
    rng = np.random.default_rng(1000 + split_seed)

    test_ids = set()
    for i in range(num_classes):
        test_ids |= select_test_groups(labels, groups, i, rng)
    is_test = np.array([g in test_ids for g in groups])

    rem = ~is_test
    val_ids = set()
    for i in range(num_classes):
        val_ids |= select_val_groups(labels[rem], groups[rem], i, rng)
    is_val = np.array([g in val_ids for g in groups]) & rem

    return is_test, is_val, rng


def list_all_crops():
    '''Union of the materialized trainval and test partitions.'''
    p1, l1, g1, c1 = list_crops(DATA_DIR)
    p2, l2, g2, c2 = list_crops(TEST_DIR)
    assert c1 == c2
    return (np.concatenate([p1, p2]), np.concatenate([l1, l2]),
            np.concatenate([g1, g2]), c1)


def build_split(labels, groups, num_classes):
    '''Returns the boolean validation mask of the recording-level split.'''
    rng = np.random.default_rng(SEED)

    val_group_ids = set()
    for i in range(num_classes):
        val_group_ids |= select_val_groups(labels, groups, i, rng)

    return np.array([g in val_group_ids for g in groups]), rng


def apply_recording_cap(train_paths, train_labels, train_groups, rng, max_crops):
    '''Caps how many training crops any single recording may contribute.

    This is the resampling counterpart of the recording weights: it bounds the
    influence of the dominant recordings before the weights are even applied.
    Validation is left untouched, so validation metrics keep reflecting the
    natural crop distribution.
    '''
    if max_crops <= 0:
        return train_paths, train_labels, train_groups

    keep = []

    for g in sorted(set(train_groups)):
        idx = np.where(train_groups == g)[0]
        if len(idx) > max_crops:
            idx = rng.choice(idx, max_crops, replace=False)
        keep.extend(idx.tolist())

    keep = np.sort(np.array(keep))

    return train_paths[keep], train_labels[keep], train_groups[keep]


def compute_sample_weights(train_labels, train_groups, num_classes, weighting):
    '''Folds the requested weighting levels into one per-sample weight vector.

    Keras does not accept class_weight and sample_weight simultaneously, so
    both levels are combined here. Recording weighting makes every recording of
    a class contribute the same total weight; class weighting then makes every
    class contribute the same total weight.
    '''
    class_counts = np.bincount(train_labels, minlength=num_classes)

    class_weights = {
        i: len(train_labels) / (num_classes * max(int(class_counts[i]), 1))
        for i in range(num_classes)
    }

    sample_weights = np.ones(len(train_labels), dtype=np.float64)

    if weighting in ('class+rec', 'class+recw'):
        group_counts = collections.Counter(train_groups)
        sample_weights = np.array(
            [1.0 / group_counts[g] for g in train_groups],
            dtype=np.float64,
        )

        for i in range(num_classes):
            mask = train_labels == i
            if mask.sum():
                sample_weights[mask] *= mask.sum() / sample_weights[mask].sum()

    if weighting in ('class', 'class+rec', 'class+recw', 'class+cap'):
        sample_weights *= np.array(
            [class_weights[c] for c in train_labels],
            dtype=np.float64,
        )

    return sample_weights, class_counts, class_weights


# TF.DATA PIPELINES

def load_and_preprocess(path, label):
    b = tf.io.read_file(path)
    img = tf.image.decode_png(b, channels=3)
    img = tf.image.resize(img, IMG_SIZE, antialias=True)
    img = tf.cast(img, tf.float32)
    return img, tf.cast(label, tf.int32)


def load_and_preprocess_weighted(path, label, weight):
    img, lab = load_and_preprocess(path, label)
    return img, lab, tf.cast(weight, tf.float32)


def make_ds(paths, labels, training=False, weights=None):
    tensors = [
        tf.convert_to_tensor(paths, dtype=tf.string),
        tf.convert_to_tensor(labels, dtype=tf.int32),
    ]

    if weights is not None:
        tensors.append(tf.convert_to_tensor(weights, dtype=tf.float32))

    ds = tf.data.Dataset.from_tensor_slices(tuple(tensors))

    if training:
        ds = ds.shuffle(
            buffer_size=min(len(paths), 8192),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    mapper = load_and_preprocess_weighted if weights is not None else load_and_preprocess

    ds = ds.map(mapper, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE, drop_remainder=False)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


# MODEL ASSEMBLY

def build_model(backbone, preprocess, num_classes, name):
    '''Attaches the shared classification head to a frozen backbone.

    The head is the one of the conference paper: global average pooling, batch
    normalization, dropout, a 300-unit ReLU layer, dropout again and a softmax
    output. Augmentation is applied inside the model, so it is active only
    during training and is automatically bypassed at inference time.
    '''
    augment = keras.Sequential(
        [
            keras.layers.RandomContrast(AUG_CONTRAST),
            keras.layers.RandomBrightness(AUG_BRIGHTNESS, value_range=(0.0, 255.0)),
        ],
        name='augment',
    )

    inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = PerCropMinMax(name='input_prep')(inputs)
    x = augment(x) if USE_AUGMENTATION else x
    x = preprocess(x)
    x = backbone(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Dropout(DROPOUT_IN)(x)
    x = keras.layers.Dense(DENSE_UNITS, activation='relu')(x)
    x = keras.layers.Dropout(DROPOUT_HEAD)(x)

    outputs = keras.layers.Dense(num_classes, activation='softmax')(x)

    return keras.Model(inputs, outputs, name=name)


# PLOTS AND METRICS

def plot_history(hist, out_dir):
    h = hist.history

    for key, ylabel, fname in (
        ('accuracy', 'Accuracy', 'acc'),
        ('loss', 'Loss', 'loss'),
    ):
        plt.figure()
        plt.plot(h[key], marker='o', markersize=4, linewidth=2)
        plt.plot(h[f'val_{key}'], marker='o', markersize=4, linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel(ylabel)
        plt.legend(['train', 'val'])
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'{fname}.png'), dpi=300)
        plt.savefig(os.path.join(out_dir, f'{fname}.pdf'))
        plt.close()


def save_cm(cm_to_plot, class_names, out_dir, fname_base, fmt):
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm_to_plot, interpolation='nearest', cmap=plt.cm.Blues)
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=11)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel='True label',
        xlabel='Predicted label',
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')

    thresh = cm_to_plot.max() * 0.55 if cm_to_plot.size else 0.0

    for i in range(cm_to_plot.shape[0]):
        for j in range(cm_to_plot.shape[1]):
            v = cm_to_plot[i, j]
            ax.text(
                j, i, format(v, fmt),
                ha='center', va='center',
                color='white' if v > thresh else 'black',
                fontsize=12, fontweight='bold',
            )

    ax.set_xticks(np.arange(cm_to_plot.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(cm_to_plot.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which='minor', linestyle='-', linewidth=0.7, alpha=0.25)
    ax.tick_params(which='minor', bottom=False, left=False)

    fig.tight_layout()
    plt.savefig(os.path.join(out_dir, f'{fname_base}.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(out_dir, f'{fname_base}.pdf'), bbox_inches='tight')
    plt.close()


def evaluate_full(model, ds, class_names, out_dir, loss_value, split_name):
    '''Computes and stores the confusion matrices and the per-class metrics.

    Per-class recall is the quantity reported as 'per-class accuracy' in the
    conference paper, i.e. the diagonal of the row-normalized confusion matrix.
    Precision and F1 are also stored here, since macro-F1 is the metric used to
    rank the backbones in the journal version.
    '''
    y_true = []
    y_pred = []

    for xb, yb in ds:
        probs = model.predict(xb, verbose=0)
        yp = np.argmax(probs, axis=1).astype(np.int32)
        y_true.append(yb.numpy().astype(np.int32).ravel())
        y_pred.append(yp.ravel())

    y_true = np.concatenate(y_true, axis=0)
    y_pred = np.concatenate(y_pred, axis=0)

    cm = tf.math.confusion_matrix(
        y_true, y_pred, num_classes=len(class_names),
    ).numpy().astype(np.int64)

    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)

    np.savetxt(os.path.join(out_dir, 'confusion_matrix_raw.csv'), cm, fmt='%d', delimiter=',')
    np.savetxt(os.path.join(out_dir, 'confusion_matrix_norm.csv'), cm_norm, fmt='%.6f', delimiter=',')

    tp = np.diag(cm).astype(np.float64)
    fp = (cm.sum(axis=0) - tp).astype(np.float64)
    fn = (cm.sum(axis=1) - tp).astype(np.float64)

    precision = tp / np.maximum(tp + fp, 1.0)
    recall = tp / np.maximum(tp + fn, 1.0)
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-12)
    support = cm.sum(axis=1).astype(np.int64)

    metrics = {
        'accuracy': float((y_true == y_pred).mean()),
        'loss': float(loss_value),
        'macro_precision': float(np.mean(precision)),
        'macro_recall': float(np.mean(recall)),
        'macro_f1': float(np.mean(f1)),
        'per_class_recall': recall.tolist(),
        'per_class_precision': precision.tolist(),
        'per_class_f1': f1.tolist(),
        'support': support.tolist(),
        'class_names': list(class_names),
    }

    with open(os.path.join(out_dir, 'metrics.txt'), 'w', encoding='utf-8') as f:
        f.write(f'{split_name} accuracy: {metrics["accuracy"]:.6f}\n')
        f.write(f'{split_name} loss: {metrics["loss"]:.6f}\n')
        f.write(f'Macro precision: {metrics["macro_precision"]:.6f}\n')
        f.write(f'Macro recall:    {metrics["macro_recall"]:.6f}\n')
        f.write(f'Macro F1:        {metrics["macro_f1"]:.6f}\n\n')
        f.write('Per-class:\n')

        for i, name in enumerate(class_names):
            f.write(
                f'{name}\t'
                f'P={precision[i]:.6f}\tR={recall[i]:.6f}\t'
                f'F1={f1[i]:.6f}\tSupport={support[i]}\n'
            )

    save_cm(cm, class_names, out_dir, 'cm_raw', 'd')
    save_cm(cm_norm, class_names, out_dir, 'cm_norm', '.2f')

    return metrics
