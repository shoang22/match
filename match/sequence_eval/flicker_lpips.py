"""Flicker against LPIPS for the texture filter's sweep over sigma (#84): per-frame MATCH, smoothed by more and more.

    python -m match.sequence_eval.flicker_lpips --out <prefix> <run folder> [<run folder> ...]

Each run folder is one sequence evaluation (eval_sequence.out_dir) of per-frame MATCH, with or without the texture
filter; plain per-frame MATCH is the curve's sigma 0 end. Writes <prefix>.json (one point per run, plus the mean over
the sequences of every sigma that all of them have) and <prefix>.png: one column per sequence and, for several, one for the mean,
LPIPS on the held-out cameras against raw flicker (top row) and against flow-aligned error (bottom row), with the real
footage's value as a dashed line. Lower left is better on both axes.
"""
import argparse
import json
import statistics
from pathlib import Path

from match.sequence_eval.table import run_row

VALUES = ['lpips', 'raw_flicker', 'real_raw_flicker', 'flow_aligned_error', 'real_flow_aligned_error']
FLICKER = [('raw_flicker', 'raw flicker'), ('flow_aligned_error', 'flow-aligned error')]
CURVE_COLOUR = '#257de0'
REFERENCE_COLOUR = '#666666'


def run_point(metrics: dict) -> dict:
    """One run's point: its sequence, texture filter sigma (0 for plain per-frame MATCH), LPIPS averaged over the
    held-out cameras, and the prediction's and the real footage's raw flicker and flow-aligned error."""
    row = run_row(metrics)
    raw, aligned = row['raw flicker (real)'] or (None, None), row['flow-aligned error (real)'] or (None, None)
    return {'sequence': row['sequence'], 'sigma': float(row['texture filter sigma'] or 0.0), 'lpips': row['LPIPS'],
            'raw_flicker': raw[0], 'real_raw_flicker': raw[1],
            'flow_aligned_error': aligned[0], 'real_flow_aligned_error': aligned[1]}


def mean_over_sequences(points: list[dict]) -> list[dict]:
    """Per sigma, every value averaged over the sequences; only the sigmas that every sequence has a run of."""
    sequences = sorted({p['sequence'] for p in points})
    by_sigma = {}
    for p in points:
        by_sigma.setdefault(p['sigma'], {})[p['sequence']] = p
    mean = []
    for sigma in sorted(by_sigma):
        runs = by_sigma[sigma]
        if sorted(runs) != sequences:
            continue
        point = {'sequence': f'mean of {len(sequences)} sequences', 'sigma': sigma}
        for key in VALUES:
            values = [runs[s][key] for s in sequences]
            point[key] = None if None in values else statistics.fmean(values)
        mean.append(point)
    return mean


def _sigma_label(sigma):
    return 'per-frame' if sigma == 0 else f'σ {sigma:g}'


def plot(points: list[dict], mean: list[dict], path):
    """The flicker-against-LPIPS grid: a column per sequence and one for the mean, a row per flicker measure."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    columns = [(s.split(' ')[0], [p for p in points if p['sequence'] == s])  # titled by subject
               for s in sorted({p['sequence'] for p in points})]
    if mean and len(columns) > 1:
        columns.append((mean[0]['sequence'], mean))
    fig, axes = plt.subplots(len(FLICKER), len(columns), figsize=(3.6 * len(columns), 6.4), squeeze=False)
    for col, (title, column) in enumerate(columns):
        column = sorted(column, key=lambda p: p['sigma'])
        for row, (key, name) in enumerate(FLICKER):
            ax = axes[row][col]
            curve = [p for p in column if p[key] is not None and p['lpips'] is not None]
            ax.plot([p[key] for p in curve], [p['lpips'] for p in curve], '-o', color=CURVE_COLOUR, lw=2, ms=6,
                    label='per-frame MATCH + texture filter')
            for p in curve:
                ax.annotate(_sigma_label(p['sigma']), (p[key], p['lpips']), textcoords='offset points', xytext=(5, 4),
                            fontsize=8, color='#191919')
            real = [p[f'real_{key}'] for p in column if p[f'real_{key}'] is not None]
            if real:
                ax.axvline(statistics.fmean(real), color=REFERENCE_COLOUR, ls='--', lw=1, label='real footage')
            ax.set_xlabel(name)
            ax.set_ylabel('LPIPS, held-out cameras')
            ax.grid(color='#e5e5e5', lw=0.5)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            if row == 0:
                ax.set_title(title, fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc='lower center', ncol=len(labels))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True, help='output prefix: writes <out>.json and <out>.png')
    parser.add_argument('runs', nargs='+', help='run folders (eval_sequence.out_dir), each with a metrics.json')
    args = parser.parse_args(argv)
    points = [dict(run_point(json.loads((Path(run) / 'metrics.json').read_text())), run=str(run))
              for run in args.runs]
    mean = mean_over_sequences(points)
    Path(f'{args.out}.json').write_text(json.dumps({'runs': points, 'mean': mean}, indent=1))
    plot(points, mean, f'{args.out}.png')


if __name__ == '__main__':
    main()
