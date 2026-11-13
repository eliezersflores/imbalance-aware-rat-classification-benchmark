'''
Figure style matching the engineering papers published in JCIS: serif fonts
matching the IEEEtran body text, boxed axes with inward ticks, a light dotted
grid, framed legends, and MATLAB default colors. Figures are sized at the
actual column width (3.5 in), so fonts print at their nominal size.
'''

import matplotlib.pyplot as plt

BLUE = '#0072BD'
RED = '#A2142F'


def apply():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Nimbus Roman', 'Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 7,
        'axes.linewidth': 0.6,
        'axes.labelsize': 7,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'xtick.labelsize': 6.5,
        'ytick.labelsize': 6.5,
        'legend.frameon': True,
        'legend.edgecolor': 'black',
        'legend.fancybox': False,
        'legend.framealpha': 1.0,
        'legend.fontsize': 6,
        'lines.linewidth': 0.9,
        'patch.linewidth': 0.4,
        'grid.linestyle': ':',
        'grid.linewidth': 0.4,
        'grid.color': '0.75',
        'pdf.fonttype': 42,
    })
