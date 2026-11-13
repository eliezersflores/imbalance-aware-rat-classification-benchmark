'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Characterizes the ElectroSense PSD Spectrum Dataset and produces the dataset
figures and statistics quoted in the paper.

The conference version reported the variability of the spectrogram dimensions
through four summary statistics. Those statistics hide the shape of the
distribution, which is what actually justifies the partitioning strategy: the
width is heavy-tailed over almost four orders of magnitude, so no single
resize factor can serve the whole dataset. This script makes that explicit.

It also quantifies the imbalance across recordings inside each class, which is
the motivation for the recording-level weighting, and is reported in the paper
as a concentration figure rather than as an anecdote.

Outputs, written to results/dataset/:
  metadata.csv                 one row per source recording
  dataset_stats.json           the statistics quoted in the text
  fig_dimensions.pdf           histograms of spectrogram height and width
  fig_imbalance.pdf            crop counts per class and per recording
  table_dataset.tex            per-class recording, crop and size summary

Usage:
    python characterize_dataset.py
    python characterize_dataset.py --spectra /path/to/spectrum_bands_2
'''

import argparse
import collections
import json
import os

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np

import jcis_style

import common

# The raw spectrum matrices live in the conference-version repository, next to
# this one. Only their shapes are needed here, so they are memory-mapped.
DEFAULT_SPECTRA_DIR = '../imbalance-aware-rat-spectrogram-classification/spectrum_bands_2'

DATASET_RESULTS_DIR = './results/dataset'

CLASS_LABELS = {
    'dab': 'DAB',
    'dvbt': 'DVB-T',
    'fm': 'FM',
    'gsm': 'GSM',
    'lte': 'LTE',
    'tetra': 'TETRA',
}

# Width of the horizontal segments, in columns, as adopted in the conference
# paper and kept here.
SEGMENT_WIDTH = 215


def label_of(filename):
    '''Extracts the radio access technology encoded in a file name.

    The conference-version pipeline read the label from the fourth
    underscore-separated field. That works for the usual
    'SpectrumBands_<f1>_<f2>_<label>_<site>_...' names, but not for the
    sixteen recordings of the alcorcon1 sensor distributed as
    'alcorcon_Feb_2_21SpectrumBands_...', where the fourth field is
    '21SpectrumBands'. Those recordings were consequently dropped from
    metadata.csv, which is why the dimension statistics of the conference
    paper describe 213 recordings while the spectrogram crops were generated
    from 228.

    Searching the name for a known technology token instead is robust to both
    naming conventions, and recovers the full population.
    '''
    fields = os.path.splitext(filename)[0].split('_')

    for field in fields:
        if field.lower() in CLASS_LABELS:
            return field.lower()

    return None


def scan_spectra(spectra_dir):
    '''Collects the shape of every usable .npy spectrum matrix.

    A recording is usable when its name identifies a technology and its matrix
    is two-dimensional and non-degenerate. Files failing either condition are
    counted and returned separately, so that the paper can state the size of
    the population it describes rather than leave it implicit.
    '''
    rows = []
    discarded = []

    for dirpath, _, filenames in os.walk(spectra_dir):
        for filename in sorted(filenames):
            if not filename.endswith('.npy'):
                continue

            path = os.path.join(dirpath, filename)

            label = label_of(filename)

            if label is None:
                discarded.append({'filename': filename, 'reason': 'no label'})
                continue

            # mmap_mode avoids loading the 168,013-column matrices into RAM.
            data = np.load(path, mmap_mode='r')

            if data.ndim != 2 or min(data.shape) <= 0:
                discarded.append({'filename': filename, 'reason': 'degenerate'})
                continue

            n_rows, n_cols = data.shape

            rows.append({
                'filename': filename,
                'label': label,
                'path': dirpath,
                'n_rows': int(n_rows),
                'n_cols': int(n_cols),
                'n_segments': int(n_cols // SEGMENT_WIDTH),
            })

    return rows, discarded


def write_metadata(rows, out_dir):
    import csv

    path = os.path.join(out_dir, 'metadata.csv')

    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f'Wrote {path} ({len(rows)} recordings)')


def plot_dimensions(rows, out_dir):
    '''Histograms of spectrogram height and width.

    The width is plotted on a logarithmic axis because it spans almost four
    orders of magnitude; on a linear axis the whole dataset collapses into the
    first bin and the figure says nothing.
    '''
    heights = np.array([r['n_rows'] for r in rows], dtype=np.float64)
    widths = np.array([r['n_cols'] for r in rows], dtype=np.float64)

    jcis_style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.7))

    axes[0].hist(heights, bins=30, color=jcis_style.BLUE, edgecolor='black')
    axes[0].set_xlabel('Height (frequency bins)')
    axes[0].set_ylabel('Recordings')
    axes[0].grid(True)
    axes[0].set_axisbelow(True)

    log_bins = np.logspace(
        np.log10(max(widths.min(), 1.0)), np.log10(widths.max()), 30,
    )
    axes[1].hist(widths, bins=log_bins, color=jcis_style.RED, edgecolor='black')
    axes[1].set_xscale('log')
    axes[1].set_xlabel('Width (time frames)')
    axes[1].set_ylabel('Recordings')
    axes[1].grid(True)
    axes[1].set_axisbelow(True)

    fig.tight_layout()

    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'fig_dimensions.{ext}'),
                    dpi=300, bbox_inches='tight')

    plt.close(fig)
    print(f'Wrote {os.path.join(out_dir, "fig_dimensions.pdf")}')


def crop_counts_by_recording():
    '''Counts the generated crops per class and per source recording.'''
    counts = collections.defaultdict(collections.Counter)

    for split_dir in (common.DATA_DIR, common.TEST_DIR):
        if not os.path.isdir(split_dir):
            continue

        _, labels, groups, class_names = common.list_crops(split_dir)

        for label, group in zip(labels, groups):
            cname = class_names[label]
            counts[cname][group] += 1

    return counts


def plot_imbalance(counts, out_dir):
    '''Crops per class, and the share of the largest recording of each class.

    The second panel is what motivates the recording-level weighting: in
    several classes a single recording dominates, so equalizing classes alone
    still lets the model memorize one recording per technology.
    '''
    if not counts:
        return None

    classes = sorted(counts)
    totals = [sum(counts[c].values()) for c in classes]
    shares = [
        max(counts[c].values()) / sum(counts[c].values())
        for c in classes
    ]

    jcis_style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.7))

    labels = [CLASS_LABELS.get(c, c.upper()) for c in classes]

    axes[0].bar(labels, totals, color=jcis_style.BLUE, edgecolor='black')
    axes[0].set_ylabel('Segments')
    axes[0].grid(True, axis='y')
    axes[0].set_axisbelow(True)
    axes[0].tick_params(axis='x', rotation=30)

    axes[1].bar(labels, [100 * s for s in shares],
                color=jcis_style.RED, edgecolor='black')
    axes[1].set_ylabel('Share of largest\nrecording (%)')
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, axis='y')
    axes[1].set_axisbelow(True)
    axes[1].tick_params(axis='x', rotation=30)

    fig.tight_layout()

    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'fig_imbalance.{ext}'),
                    dpi=300, bbox_inches='tight')

    plt.close(fig)
    print(f'Wrote {os.path.join(out_dir, "fig_imbalance.pdf")}')

    return dict(zip(classes, shares))


def write_table_dataset(rows, counts, out_dir):
    '''Per-class summary of recordings, segments and spectrogram widths.'''
    by_class = collections.defaultdict(list)
    for r in rows:
        by_class[r['label']].append(r)

    classes = sorted(by_class)

    lines = [
        '% Generated by characterize_dataset.py; do not edit by hand.',
        '\\begin{table}[!t]',
        '\\centering',
        '\\caption{Composition of the ElectroSense PSD Spectrum Dataset used '
        'in this work. Widths are the number of time frames of the source '
        'spectrograms; segments are the $215$-column partitions actually fed '
        'to the classifiers. The last column is the fraction of the segments '
        'of the class contributed by its single largest recording.}',
        '\\label{tab:dataset}',
        '\\begin{tabular}{lccccc}',
        '\\toprule',
        '& & \\multicolumn{3}{c}{Width (time frames)} & Largest \\\\',
        '\\cmidrule(lr){3-5}',
        'Class & Rec. & Min & Median & Max & rec. (\\%) \\\\',
        '\\midrule',
    ]

    for c in classes:
        widths = np.array([r['n_cols'] for r in by_class[c]])

        share = ''
        if c in counts and sum(counts[c].values()):
            share = (f'{100 * max(counts[c].values()) / sum(counts[c].values()):.0f}')
        else:
            share = '--'

        lines.append(
            f'{CLASS_LABELS.get(c, c.upper())} & {len(by_class[c])} & '
            f'{int(widths.min())} & {int(np.median(widths))} & '
            f'{int(widths.max())} & {share} \\\\'
        )

    all_widths = np.array([r['n_cols'] for r in rows])

    lines += [
        '\\midrule',
        f'All & {len(rows)} & {int(all_widths.min())} & '
        f'{int(np.median(all_widths))} & {int(all_widths.max())} & -- \\\\',
        '\\bottomrule',
        '\\end{tabular}',
        '\\end{table}',
    ]

    path = os.path.join(out_dir, 'table_dataset.tex')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print(f'Wrote {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spectra', default=DEFAULT_SPECTRA_DIR)
    args = parser.parse_args()

    os.makedirs(DATASET_RESULTS_DIR, exist_ok=True)

    if not os.path.isdir(args.spectra):
        raise FileNotFoundError(
            f'Spectrum directory not found: {args.spectra}. '
            'Pass --spectra with the location of spectrum_bands_2.'
        )

    rows, discarded = scan_spectra(args.spectra)

    if not rows:
        raise RuntimeError(f'No .npy spectrum matrices found under {args.spectra}')

    if discarded:
        print(f'Discarded {len(discarded)} unusable file(s): '
              + ', '.join(sorted({d['reason'] for d in discarded})))

    write_metadata(rows, DATASET_RESULTS_DIR)
    plot_dimensions(rows, DATASET_RESULTS_DIR)

    counts = crop_counts_by_recording()
    shares = plot_imbalance(counts, DATASET_RESULTS_DIR)
    write_table_dataset(rows, counts, DATASET_RESULTS_DIR)

    heights = np.array([r['n_rows'] for r in rows], dtype=np.float64)
    widths = np.array([r['n_cols'] for r in rows], dtype=np.float64)

    stats = {
        'n_recordings': len(rows),
        'n_discarded': len(discarded),
        'n_recordings_with_segments': int(
            sum(1 for r in rows if r['n_segments'] > 0)
        ),
        'height': {
            'mean': float(heights.mean()), 'std': float(heights.std(ddof=1)),
            'min': int(heights.min()), 'max': int(heights.max()),
            'median': float(np.median(heights)),
        },
        'width': {
            'mean': float(widths.mean()), 'std': float(widths.std(ddof=1)),
            'min': int(widths.min()), 'max': int(widths.max()),
            'median': float(np.median(widths)),
            'p95': float(np.percentile(widths, 95)),
        },
        'segments_per_class': {
            c: sum(v.values()) for c, v in sorted(counts.items())
        },
        'recordings_per_class': dict(
            sorted(collections.Counter(r['label'] for r in rows).items())
        ),
        'largest_recording_share': shares,
        'segment_width': SEGMENT_WIDTH,
    }

    path = os.path.join(DATASET_RESULTS_DIR, 'dataset_stats.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)

    print(f'Wrote {path}')
    print(f'\nRecordings: {stats["n_recordings"]}')
    print(f'Height: mean={stats["height"]["mean"]:.2f} '
          f'std={stats["height"]["std"]:.2f} '
          f'range=[{stats["height"]["min"]}, {stats["height"]["max"]}]')
    print(f'Width:  mean={stats["width"]["mean"]:.2f} '
          f'std={stats["width"]["std"]:.2f} '
          f'median={stats["width"]["median"]:.0f} '
          f'range=[{stats["width"]["min"]}, {stats["width"]["max"]}]')

    if shares:
        worst = max(shares, key=shares.get)
        print(f'Most concentrated class: {worst} '
              f'({100 * shares[worst]:.0f}% of its segments from one recording)')


if __name__ == '__main__':
    main()
