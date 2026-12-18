'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Builds the grayscale spectrogram segments consumed by the benchmark from the
raw ElectroSense spectrum matrices (.npy).

Each matrix is mapped to 8-bit grayscale with a single global intensity range,
so that intensities remain comparable across recordings, and is divided along
the time axis into consecutive non-overlapping segments of 215 columns, the
width adopted by Scalingi et al. (INFOCOM 2023) for this dataset. Trailing
columns that do not fill a segment are discarded; a recording narrower than one
segment yields none. Segments are written as

    <out_dir>/<subset>/<label>/<recording>_k<NN>.png

where <recording> is the path of the matrix relative to the dataset root, with
separators replaced by underscores, and <subset> is 'test' for the recordings
of the reference test partition and 'trainval' otherwise. The reference test
partition, listed in results/dataset/reference_test_recordings.txt, is a
stratified 80/20 split of the recordings drawn with seed 42; it is stored
explicitly because the draw depends on the order in which the file system
lists the matrices. The four resampled partitions of the paper are drawn later,
from the pooled segments, by common.py.

The resizing to 224 x 224 pixels and the per-segment normalization are applied
inside the input pipeline (common.py), not here.

Usage:
    python build_segments.py [--spectra-dir ./spectrum_bands_2] [--out-dir ./images]
'''

import argparse
import os

import cv2
import numpy as np

# Global intensity range of the dataset (dB), used for the grayscale mapping.
MIN_VAL = -92.20828
MAX_VAL = -0.2926007

# Segment width, in columns.
SEGMENT_WIDTH = 215

LABELS = ('dab', 'dvbt', 'fm', 'gsm', 'lte', 'tetra')

REFERENCE_TEST_LIST = './results/dataset/reference_test_recordings.txt'


def label_of(filename):
    '''Returns the technology token found in a file name, or None.

    The token is searched among the underscore-separated fields rather than
    read from a fixed position, since the dataset uses more than one naming
    convention.
    '''
    for field in os.path.splitext(filename)[0].split('_'):
        if field.lower() in LABELS:
            return field.lower()
    return None


def to_uint8_gray(mat):
    gray = 255.0 * ((mat - MIN_VAL) / (MAX_VAL - MIN_VAL))
    return np.clip(gray, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spectra-dir', default='./spectrum_bands_2')
    parser.add_argument('--out-dir', default='./images')
    args = parser.parse_args()

    with open(REFERENCE_TEST_LIST, encoding='utf-8') as f:
        test_recordings = {line.strip() for line in f if line.strip()}

    n_rec = n_seg = 0

    for dirpath, _, filenames in os.walk(args.spectra_dir, followlinks=True):
        for filename in sorted(filenames):
            if not filename.endswith('.npy'):
                continue

            label = label_of(filename)
            mat = np.load(os.path.join(dirpath, filename))

            if label is None or mat.ndim != 2 or min(mat.shape) == 0:
                continue

            recording = os.path.relpath(
                os.path.join(dirpath, filename[:-4]), args.spectra_dir
            ).replace(os.sep, '_')
            subset = 'test' if recording in test_recordings else 'trainval'

            out = os.path.join(args.out_dir, subset, label)
            os.makedirs(out, exist_ok=True)

            gray = to_uint8_gray(mat)
            n_segments = gray.shape[1] // SEGMENT_WIDTH

            for k in range(n_segments):
                cv2.imwrite(
                    os.path.join(out, f'{recording}_k{k:02d}.png'),
                    gray[:, k * SEGMENT_WIDTH:(k + 1) * SEGMENT_WIDTH],
                )

            n_rec += 1
            n_seg += n_segments

    print(f'{n_rec} recordings, {n_seg} segments written to {args.out_dir}')


if __name__ == '__main__':
    main()
