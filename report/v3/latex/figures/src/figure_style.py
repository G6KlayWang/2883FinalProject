"""Shared editable vector style. No experiment/model imports."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1]
COLORS = {'df': '#28628E', 'lewm': '#137D74', 'reference': '#454545'}
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 8,
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
})

def save(fig, name):
    # Preserve declared physical canvas size; no bbox-tight expansion.
    for suffix in ('pdf', 'svg', 'png'):
        fig.savefig(OUT / f'{name}.{suffix}', dpi=180)
    plt.close(fig)
