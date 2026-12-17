"""A Markdown table comparing sequence evaluation runs, one row per run folder's metrics.json (#79):

    python -m match.sequence_eval.table <run folder> [<run folder> ...]

Columns: the texture filter's sigma in frames (empty for plain per-frame MATCH), image quality on the held-out
cameras (mean over cameras of each camera's mean over frames), the share of the mask the Gaussians don't cover and the
PSNR where they do (metrics.ImageCoverage), the number of held-out views it could not score (blank frames,
metrics.ImageMetrics), the frames with a blank input view (metrics.BlankViews), flicker and flow-aligned error of the
prediction with the real footage's in brackets, geometric jitter (final), correspondence error on the face skin and its
frame-to-frame motion error, and the run's wall time and peak allocated GPU memory.
A cell is empty where the run has no such section (no registered meshes, a flicker-only run, older code).
"""
import argparse
import json
import statistics
from pathlib import Path

COLUMNS = ['sequence', 'frames', 'texture filter sigma', 'PSNR', 'SSIM', 'LPIPS', 'uncovered', 'PSNR covered',
           'unscored views', 'frames with blank inputs',
           'raw flicker (real)', 'flow-aligned error (real)', 'jitter mm', 'correspondence error, skin mm',
           'its motion error, skin mm', 'wall time min', 'peak GPU GiB']
FORMATS = {'PSNR': '{:.2f}', 'SSIM': '{:.3f}', 'LPIPS': '{:.3f}', 'uncovered': '{:.1%}', 'PSNR covered': '{:.2f}',
           'jitter mm': '{:.2f}', 'correspondence error, skin mm': '{:.2f}', 'its motion error, skin mm': '{:.3f}',
           'wall time min': '{:.1f}', 'peak GPU GiB': '{:.1f}'}
PAIR_FORMAT = '{:.4f} ({:.4f})'


def _get(section, *keys):
    for key in keys:
        if not isinstance(section, dict) or key not in section:
            return None
        section = section[key]
    return section


def run_row(metrics: dict) -> dict:
    """The table row of one run's metrics.json, keyed by COLUMNS; None where the run has no value."""
    row = dict.fromkeys(COLUMNS)
    row['sequence'] = ' '.join([metrics['subject'], *metrics['segments']])
    row['frames'] = len(metrics['frames'])
    row['texture filter sigma'] = _get(metrics, 'texture_filter', 'sigma')
    cameras = [c for c in metrics.get('heldout_cameras', []) if _get(metrics, 'summary', c) is not None]
    for column, key in [('PSNR', 'psnr'), ('SSIM', 'ssim'), ('LPIPS', 'lpips')]:
        if cameras:
            row[column] = statistics.fmean(metrics['summary'][c][key]['mean'] for c in cameras)
    coverage = _get(metrics, 'coverage', 'summary') or {}
    covered_cameras = [c for c in coverage if c in metrics.get('heldout_cameras', [])]
    for column, key in [('uncovered', 'uncovered'), ('PSNR covered', 'psnr_covered')]:
        if covered_cameras:
            row[column] = statistics.fmean(coverage[c][key]['mean'] for c in covered_cameras)
    if 'unscored_views' in metrics:
        row['unscored views'] = len(metrics['unscored_views'])
    row['frames with blank inputs'] = _get(metrics, 'blank_views', 'frames_with_blank_inputs')
    temporal = _get(metrics, 'temporal', 'summary')
    for column, key in [('raw flicker (real)', 'raw_flicker'), ('flow-aligned error (real)', 'flow_aligned_error')]:
        prediction, real = _get(temporal, 'prediction', key, 'mean'), _get(temporal, 'real', key, 'mean')
        if prediction is not None:
            row[column] = (prediction, real)
    row['jitter mm'] = _get(metrics, 'jitter', 'summary', 'final', 'mean')
    row['correspondence error, skin mm'] = _get(metrics, 'correspondence_error', 'summary', 'skin', 'mean')
    row['its motion error, skin mm'] = _get(metrics, 'correspondence_error', 'motion', 'summary', 'skin', 'median_mm')
    wall = _get(metrics, 'resources', 'wall_time_s')
    row['wall time min'] = None if wall is None else wall / 60
    row['peak GPU GiB'] = _get(metrics, 'resources', 'peak_allocated_gib')
    return row


def _cell(column, value):
    if value is None:
        return ''
    if isinstance(value, tuple):
        return PAIR_FORMAT.format(*value)
    return FORMATS.get(column, '{}').format(value)


def markdown_table(rows: list[dict]) -> str:
    lines = ['| ' + ' | '.join(COLUMNS) + ' |', '|' + '---|' * len(COLUMNS)]
    lines += ['| ' + ' | '.join(_cell(c, row[c]) for c in COLUMNS) + ' |' for row in rows]
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', help='run folders (eval_sequence.out_dir), each with a metrics.json')
    args = parser.parse_args(argv)
    rows = [run_row(json.loads((Path(run) / 'metrics.json').read_text())) for run in args.runs]
    print(markdown_table(rows))


if __name__ == '__main__':
    main()
