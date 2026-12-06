"""Figure 1 and complete appendix companion, from the bundled exact source-data excerpt."""
import argparse
import json
from pathlib import Path
import numpy as np
from figure_style import plt, OUT, COLORS, save

DEFAULT = OUT / 'data' / 'selection-summary.json'
ARMS = ['A', 'B', 'C', 'D', 'E', 'G']  # archived run keys; arm G is labelled F in the report
ARM_LABELS = ['A', 'B', 'C', 'D†', 'E', 'F']
METHODS = [
    ('reference', 'True-feature reference', 's', 'true_feature_selection_among_63'),
    ('df', 'DF 200k, 8-draw mean', 'o', 'DF_200k_reference.predicted_selection_among_63'),
    ('lewm', 'LEWM', '^', 'predicted_selection_among_63'),
]

def read_values(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    assert data['status'] == 'completed' and data['parity_passed'] is True
    rows = []
    for horizon in ('1', '2', '5'):
        for arm in ARMS:
            group = data['runs'][f'{arm}-seed0']['ranking'][horizon]
            assert group['tasks'] == 54 and group['families'] == 9
            for method, label, marker, field in METHODS:
                value = group
                for key in field.split('.'):
                    value = value[key]
                assert value['tasks'] == 54
                count = value['success_count']
                assert isinstance(count, int) and 0 <= count <= 54
                rows.append({'arm': arm, 'horizon_blocks': int(horizon),
                             'method': method, 'success_count': count, 'tasks': 54,
                             'field': f'runs.{arm}-seed0.ranking.{horizon}.{field}.success_count'})
    return rows

def panel(ax, rows, horizon, *, labels=True):
    offsets = [-0.22, 0.0, 0.22]
    for (method, label, marker, field), offset in zip(METHODS, offsets):
        counts = [next(r['success_count'] for r in rows if r['arm'] == arm
                       and r['horizon_blocks'] == horizon and r['method'] == method) for arm in ARMS]
        ax.scatter(counts, np.arange(6) + offset, marker=marker, s=24,
                   color=COLORS[method], label=label, linewidths=0.8,
                   facecolors='none' if method == 'reference' else COLORS[method], zorder=3)
    ax.set_yticks(range(6), ARM_LABELS if labels else [])
    ax.set_ylim(5.6, -0.6)
    ax.set_xlim(0, 54)
    ax.set_xticks([0, 18, 36, 54])
    ax.grid(axis='x', color='#E4E4E4', linewidth=0.6)
    ax.tick_params(axis='both', length=2)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#888888')
    ax.set_xlabel('Goal-reaching selections / 54')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', type=Path, default=DEFAULT)
    args = ap.parse_args()
    rows = read_values(args.summary)
    fig, ax = plt.subplots(figsize=(85/25.4, 48/25.4))
    fig.subplots_adjust(left=.10, right=.98, bottom=.23, top=.75)
    panel(ax, rows, 1)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.52, 1.015),
               frameon=False, ncol=2, fontsize=7.3, columnspacing=.9,
               handletextpad=.35, handlelength=1, labelspacing=.35)
    save(fig, 'fixed_pool_selection')

    fig, axes = plt.subplots(1, 3, figsize=(178/25.4, 61/25.4))
    fig.subplots_adjust(left=.045, right=.99, bottom=.22, top=.76, wspace=.18)
    for ax, horizon in zip(axes, [1, 2, 5]):
        panel(ax, rows, horizon)
        ax.text(.5, 1.035, f'{horizon} block' + ('s' if horizon != 1 else ''),
                transform=ax.transAxes, ha='center', fontsize=8)
    fig.legend(handles, labels, loc='upper center', frameon=False, ncol=3,
               fontsize=8, handletextpad=.4, handlelength=1)
    save(fig, 'fixed_pool_selection_all_horizons')

if __name__ == '__main__':
    main()
