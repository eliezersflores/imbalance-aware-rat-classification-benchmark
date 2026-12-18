'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Aggregates the per-run result files into the tables and figures of the paper.

Everything the paper reports about the benchmark is generated here, from the
JSON files written by test.py and profile_backbones.py. Nothing is transcribed
by hand, so the manuscript and the experiments cannot drift apart.

Outputs, written to results/tables/:
  summary.csv                 every run, every metric, one row per run
  table_backbones.tex         test performance of each backbone (main table)
  table_weighting.tex         mean per-class recall under each objective
  table_cost.tex              parameters, MACs and measured latency
  table_perclass.tex          per-class recall of every backbone, all objectives
  fig_accuracy_vs_cost.pdf    macro-F1 against inference latency

Usage:
    python make_tables.py
'''

import csv
import json
import os

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np

import common
import jcis_style
from backbones import BACKBONE_ORDER, BACKBONES

TABLES_DIR = './results/tables'
COST_PATH = './results/cost/cost_profile.json'

# Weighting variants as they appear in the tables.
WEIGHTING_LABELS = {
    'none': 'CE',
    'class': 'WCE',
    'focal': 'FL',
    'class+rec': 'DBCE (proposed)',
}

# Objectives compared in the main tables, in column/row order.
OBJECTIVES = ('none', 'class', 'focal', 'class+rec')

CLASS_LABELS = {
    'dab': 'DAB',
    'dvbt': 'DVB-T',
    'fm': 'FM',
    'gsm': 'GSM',
    'lte': 'LTE',
    'tetra': 'TETRA',
}


def load_runs():
    '''Loads every available test-set result, keyed by (backbone, weighting).'''
    runs = {}

    for backbone in BACKBONE_ORDER:
        for weighting in common.WEIGHTINGS:
            tag = common.run_tag(backbone, weighting)
            path = os.path.join(common.TEST_RESULTS_DIR, tag, 'metrics.json')

            if not os.path.isfile(path):
                continue

            with open(path, encoding='utf-8') as f:
                runs[(backbone, weighting)] = json.load(f)

    if not runs:
        raise FileNotFoundError(
            'No test results found. Run run_benchmark.py first.'
        )

    return runs


def load_cost():
    if not os.path.isfile(COST_PATH):
        print(f'[warn] {COST_PATH} not found; cost table will be skipped.')
        return {}

    with open(COST_PATH, encoding='utf-8') as f:
        return {r['backbone']: r for r in json.load(f)}


def load_trainval(backbone, weighting):
    tag = common.run_tag(backbone, weighting)
    path = os.path.join(common.TRAINVAL_RESULTS_DIR, tag, 'metrics.json')

    if not os.path.isfile(path):
        return {}

    with open(path, encoding='utf-8') as f:
        return json.load(f)


def write_summary_csv(runs, cost):
    rows = []

    for (backbone, weighting), m in sorted(runs.items()):
        tv = load_trainval(backbone, weighting)
        c = cost.get(backbone, {})
        vote = m.get('majority_vote', {})

        rows.append({
            'backbone': backbone,
            'label': BACKBONES[backbone]['label'],
            'family': BACKBONES[backbone]['family'],
            'weighting': weighting,
            'seg_accuracy': m['accuracy'],
            'seg_macro_recall': m['macro_recall'],
            'seg_macro_precision': m['macro_precision'],
            'seg_macro_f1': m['macro_f1'],
            'spec_accuracy': vote.get('accuracy'),
            'spec_macro_f1': vote.get('macro_f1'),
            'val_macro_f1': tv.get('macro_f1'),
            'epochs_run': tv.get('epochs_run'),
            'train_seconds': tv.get('train_seconds'),
            'total_params': c.get('total_params'),
            'trainable_params': c.get('trainable_params'),
            'macs': c.get('macs'),
            'gpu_latency_ms': c.get('gpu_latency_ms'),
            'cpu_latency_ms': c.get('cpu_latency_ms'),
            'model_size_mb': c.get('model_size_mb'),
        })

    os.makedirs(TABLES_DIR, exist_ok=True)
    path = os.path.join(TABLES_DIR, 'summary.csv')

    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f'Wrote {path} ({len(rows)} runs)')
    return rows


def fmt(value, digits=1, scale=100.0):
    '''Formats a metric as a percentage, or as a dash when unavailable.'''
    if value is None:
        return '--'
    return f'{scale * value:.{digits}f}'


def bold_best(values, digits=1):
    '''Formats a list of metrics, bolding the largest one.'''
    best = max((v for v in values if v is not None), default=None)
    out = []

    for v in values:
        s = fmt(v, digits)
        if v is not None and best is not None and abs(v - best) < 1e-12:
            s = f'\\textbf{{{s}}}'
        out.append(s)

    return out


def write_table_backbones(runs):
    '''Main table: test performance of each backbone under the proposed scheme.'''
    weighting = 'class+rec'

    available = [b for b in BACKBONE_ORDER if (b, weighting) in runs]

    seg_f1 = [runs[(b, weighting)]['macro_f1'] for b in available]
    seg_rec = [runs[(b, weighting)]['macro_recall'] for b in available]
    seg_prec = [runs[(b, weighting)]['macro_precision'] for b in available]
    spec_f1 = [
        runs[(b, weighting)].get('majority_vote', {}).get('macro_f1')
        for b in available
    ]
    spec_acc = [
        runs[(b, weighting)].get('majority_vote', {}).get('accuracy')
        for b in available
    ]

    seg_f1_s = bold_best(seg_f1)
    seg_rec_s = bold_best(seg_rec)
    seg_prec_s = bold_best(seg_prec)
    spec_f1_s = bold_best(spec_f1)
    spec_acc_s = bold_best(spec_acc)

    lines = [
        '% Generated by make_tables.py; do not edit by hand.',
        '\\begin{table*}[!t]',
        '\\centering',
        '\\caption{Test-set performance of the compared backbones under the '
        'proposed doubly balanced cross-entropy (DBCE) on the reference '
        'partition. Segment-level metrics are macro-averaged over the six '
        'radio access technologies; spectrogram-level metrics are obtained by '
        'majority voting over the segments of each recording. The last two '
        'rows are the heavier reference models. Best value of each column in '
        'bold.}',
        '\\label{tab:backbones}',
        '\\begin{tabular}{lccccc}',
        '\\toprule',
        '& \\multicolumn{3}{c}{Segment level (\\%)} & '
        '\\multicolumn{2}{c}{Spectrogram level (\\%)} \\\\',
        '\\cmidrule(lr){2-4} \\cmidrule(lr){5-6}',
        'Backbone & Precision & Recall & F1 & Accuracy & F1 \\\\',
        '\\midrule',
    ]

    for i, b in enumerate(available):
        if i > 0 and BACKBONES[available[i - 1]]['family'] != BACKBONES[b]['family']:
            lines.append('\\midrule')

        lines.append(
            f'{BACKBONES[b]["label"]} & '
            f'{seg_prec_s[i]} & {seg_rec_s[i]} & {seg_f1_s[i]} & '
            f'{spec_acc_s[i]} & {spec_f1_s[i]} \\\\'
        )

    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']

    path = os.path.join(TABLES_DIR, 'table_backbones.tex')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print(f'Wrote {path}')


def write_table_weighting(runs):
    '''Ablation of the imbalance-aware treatment across backbones.'''
    lines = [
        '% Generated by make_tables.py; do not edit by hand.',
        '\\begin{table}[!t]',
        '\\centering',
        '\\caption{Effect of the training objective on the test-set mean '
        'per-class recall (\\%) on the reference partition. CE, WCE, FL, and '
        'DBCE denote the objectives of \\eqref{eq:plain_loss}, '
        '\\eqref{eq:class_loss}, \\eqref{eq:focal_loss}, and '
        '\\eqref{eq:full_loss}, respectively.}',
        '\\label{tab:weighting}',
        '\\begin{tabular}{lcccc}',
        '\\toprule',
        'Backbone & ' + ' & '.join(WEIGHTING_LABELS[w] for w in OBJECTIVES)
        + ' \\\\',
        '\\midrule',
    ]

    for b in BACKBONE_ORDER:
        values = [
            runs[(b, w)]['macro_recall'] if (b, w) in runs else None
            for w in OBJECTIVES
        ]

        if all(v is None for v in values):
            continue

        cells = bold_best(values)
        lines.append(f'{BACKBONES[b]["label"]} & ' + ' & '.join(cells) + ' \\\\')

    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']

    path = os.path.join(TABLES_DIR, 'table_weighting.tex')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print(f'Wrote {path}')


def write_table_cost(cost):
    '''Computational cost of each backbone.'''
    if not cost:
        return

    lines = [
        '% Generated by make_tables.py; do not edit by hand.',
        '\\begin{table}[!t]',
        '\\centering',
        '\\caption{Computational cost of the compared backbones, with the '
        'shared classification head included. MACs are multiply-accumulate '
        'operations for one $224 \\times 224$ segment. Size is that of the '
        'serialized model file. Latency is the median '
        'of 100 single-segment inferences on an NVIDIA RTX 4090 and on an AMD '
        'Ryzen 9 5900X.}',
        '\\label{tab:cost}',
        '\\begin{tabular}{lccccc}',
        '\\toprule',
        '& Params & MACs & Size & GPU & CPU \\\\',
        'Backbone & (M) & (G) & (MB) & (ms) & (ms) \\\\',
        '\\midrule',
    ]

    for b in BACKBONE_ORDER:
        if b not in cost:
            continue

        c = cost[b]
        macs = f'{c["macs"] / 1e9:.3f}' if c.get('macs') else '--'
        size = (f'{c["model_size_mb"]:.1f}'
                if c.get('model_size_mb') is not None else '--')
        gpu = (f'{c["gpu_latency_ms"]:.2f}'
               if c.get('gpu_latency_ms') is not None else '--')
        cpu = (f'{c["cpu_latency_ms"]:.1f}'
               if c.get('cpu_latency_ms') is not None else '--')

        lines.append(
            f'{c["label"]} & {c["total_params"] / 1e6:.2f} & {macs} & {size} & '
            f'{gpu} & {cpu} \\\\'
        )

    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']

    path = os.path.join(TABLES_DIR, 'table_cost.tex')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print(f'Wrote {path}')


def write_table_perclass(runs):
    '''Per-class recall of every backbone under the four objectives.'''
    rows = []

    for b in BACKBONE_ORDER:
        for w in OBJECTIVES:
            if (b, w) in runs:
                rows.append((b, w, runs[(b, w)]))

    if not rows:
        return

    class_names = rows[0][2]['class_names']
    headers = ' & '.join(CLASS_LABELS.get(c, c.upper()) for c in class_names)

    lines = [
        '% Generated by make_tables.py; do not edit by hand.',
        '\\begin{table*}[!t]',
        '\\centering',
        '\\caption{Per-class test recall (\\%) at the segment level on the '
        'reference partition. For each backbone, the rows correspond to the '
        'CE, WCE, FL, and proposed DBCE objectives. The rightmost column is '
        'the mean over the six technologies. Best value per backbone and '
        'column in bold.}',
        '\\label{tab:perclass}',
        '\\begin{tabular}{ll' + 'c' * (len(class_names) + 1) + '}',
        '\\toprule',
        f'Backbone & Objective & {headers} & Mean \\\\',
        '\\midrule',
    ]

    for i, b in enumerate(dict.fromkeys(r[0] for r in rows)):
        block = [(w, m) for bb, w, m in rows if bb == b]

        if i > 0:
            lines.append('\\midrule')

        # Each row: the per-class recalls followed by their mean, rounded as
        # printed; the best value of each column within the backbone is bold,
        # ties included.
        values = [
            [round(100 * r, 1) for r in m['per_class_recall']]
            + [round(100 * m['macro_recall'], 1)]
            for _, m in block
        ]
        best = [max(col) for col in zip(*values)]

        for j, (w, _) in enumerate(block):
            cells = ' & '.join(
                f'\\textbf{{{v:.1f}}}' if v == best[k] else f'{v:.1f}'
                for k, v in enumerate(values[j])
            )
            label = BACKBONES[b]['label'] if j == 0 else ''
            lines.append(f'{label} & {WEIGHTING_LABELS[w]} & {cells} \\\\')

    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']

    path = os.path.join(TABLES_DIR, 'table_perclass.tex')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print(f'Wrote {path}')


def plot_accuracy_vs_cost(runs, cost):
    '''Macro-F1 against measured latency, on the GPU and on the CPU.

    Two panels rather than one, because the contrast between them is itself a
    result. On the GPU the models collapse into a single cluster: at this size
    inference is dominated by per-layer launch overhead, so the measurement
    does not discriminate between architectures that differ by two orders of
    magnitude in arithmetic. On the CPU, which is what a distributed sensing
    node actually runs, the same models spread over a factor of thirty and
    order themselves meaningfully. A single-panel figure would show one of
    these and quietly imply it was the whole story.

    The CPU axis is logarithmic because of that spread; the GPU axis is left
    linear so that the clustering is visible rather than stretched away.
    '''
    if not cost:
        return

    weighting = 'class+rec'

    rows = []

    for b in BACKBONE_ORDER:
        if (b, weighting) not in runs or b not in cost:
            continue

        rows.append({
            'gpu': cost[b].get('gpu_latency_ms'),
            'cpu': cost[b].get('cpu_latency_ms'),
            'f1': 100.0 * runs[(b, weighting)]['macro_f1'],
            'label': BACKBONES[b]['label'],
            'family': BACKBONES[b]['family'],
        })

    if not rows:
        return

    # Points are identified by index rather than by name. Spelling the names
    # out collides badly in the GPU panel, where the whole point is that the
    # models sit on top of one another; a shared index also lets the reader
    # follow one model across the two panels.
    for i, r in enumerate(rows, start=1):
        r['index'] = i

    jcis_style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.2), sharey=True)

    panels = (
        (axes[0], 'gpu', 'GPU latency per segment (ms)', False),
        (axes[1], 'cpu', 'CPU latency per segment (ms)', True),
    )

    for ax, key, xlabel, log in panels:
        present = [r for r in rows if r.get(key) is not None]
        if not present:
            continue

        for family, marker, color in (
            ('lightweight', 'o', jcis_style.BLUE),
            ('reference', 's', jcis_style.RED),
        ):
            sel = [r for r in present if r['family'] == family]
            if not sel:
                continue

            ax.scatter([r[key] for r in sel], [r['f1'] for r in sel],
                       marker=marker, s=16, facecolors='white', edgecolors=color,
                       linewidths=0.8, zorder=3)

        for r in present:
            ax.annotate(str(r['index']), (r[key], r['f1']),
                        textcoords='offset points', xytext=(4, -2),
                        fontsize=6, zorder=4)

        if log:
            ax.set_xscale('log')

        ax.set_xlabel(xlabel)
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.margins(x=0.20, y=0.20)

    axes[0].set_ylabel('Test macro-F1 (%)')

    # Key: one entry per model, drawn with its family marker.
    handles = [
        plt.Line2D(
            [], [], linestyle='none',
            marker='o' if r['family'] == 'lightweight' else 's',
            color=jcis_style.BLUE if r['family'] == 'lightweight' else jcis_style.RED,
            markerfacecolor='white', markeredgewidth=0.8,
            markersize=5, label=f'{r["index"]}. {r["label"]}',
        )
        for r in rows
    ]

    fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=6,
               bbox_to_anchor=(0.5, -0.28), handletextpad=0.3,
               columnspacing=1.0, labelspacing=0.3)

    fig.tight_layout()

    for ext in ('pdf', 'png'):
        path = os.path.join(TABLES_DIR, f'fig_accuracy_vs_cost.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')

    plt.close(fig)
    print(f'Wrote {os.path.join(TABLES_DIR, "fig_accuracy_vs_cost.pdf")}')


def print_highlights(runs):
    '''Prints the figures that the text of the paper quotes directly.'''
    print('\n--- Highlights for the manuscript ---')

    weighting = 'class+rec'
    ranked = sorted(
        ((b, m) for (b, w), m in runs.items() if w == weighting),
        key=lambda kv: -kv[1]['macro_f1'],
    )

    print(f'Ranking by segment macro-F1 ({weighting}):')
    for b, m in ranked:
        vote = m.get('majority_vote', {})
        print(f'  {BACKBONES[b]["label"]:<20} '
              f'F1={100 * m["macro_f1"]:5.1f}  '
              f'recall={100 * m["macro_recall"]:5.1f}  '
              f'spec-acc={100 * vote.get("accuracy", float("nan")):5.1f}')

    print('\nGain of the proposed treatment (mean per-class recall, pp):')
    for b in BACKBONE_ORDER:
        if (b, 'none') in runs and (b, 'class+rec') in runs:
            d = 100 * (
                runs[(b, 'class+rec')]['macro_recall']
                - runs[(b, 'none')]['macro_recall']
            )
            print(f'  {BACKBONES[b]["label"]:<20} {d:+5.1f}')


def main():
    os.makedirs(TABLES_DIR, exist_ok=True)

    runs = load_runs()
    cost = load_cost()

    write_summary_csv(runs, cost)
    write_table_backbones(runs)
    write_table_weighting(runs)
    write_table_cost(cost)
    write_table_perclass(runs)
    plot_accuracy_vs_cost(runs, cost)
    print_highlights(runs)


if __name__ == '__main__':
    main()
