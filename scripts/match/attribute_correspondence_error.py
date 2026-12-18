"""Correspondence-error attribution (#99): is per-frame MATCH's correspondence error on Multiface inherited from the
TEMPEH coarse mesh, or added by MATCH's offset?

A texel's final position is the TEMPEH surface point at the texel (its TEMPEH part) plus MATCH's predicted offset. Runs
per-frame MATCH once on every frame of the configured sequence and scores both positions against the registered-mesh
position of the spot the texel is assigned to (metrics.CorrespondenceError, in each texel's registered-mesh triangle
frame, so the error splits into tangential, sliding, and normal, depth), per region. Also the geometric jitter of the
TEMPEH part, the offset and the final position (metrics.GeometricJitter) per region, and a texel-by-texel comparison:
how many texels the offset brings closer to their spot. No rendering, no training.

Regions: the canonical-appearance probe's (probe_canonical_appearance.probe_regions: mouth interior, eye openings,
eyelids, other skin), the whole face skin as the sequence evaluation scores it ('skin', fitting_region_skin: other skin,
eyelids and lips), and the template's ears, neck and scalp vertex groups.

Writes to out_dir: metrics.json and table.md, plus copies of the gin configs. Configs and run command:
configs/match/attribute_correspondence_error_multiface_*.gin.
"""
import os

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')  # before anything imports pyrender

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import gin
import torch
import tqdm

from match.options import Options
from match.runner import MatchRunner
from match.sequence_eval import metrics as seq_metrics
from match.sequence_eval import outputs as seq_outputs
from match.sequence_eval import predictors as seq_predictors
from match.sequence_eval.context import FrameContext


def _script_module(name):
    """A sibling script as a module, its gin configurables registered so the included configs parse."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f'{name}.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


eval_sequence = _script_module('eval_sequence')
probe = _script_module('probe_canonical_appearance')

EXTRA_GROUPS = {'skin': 'fitting_region_skin', 'ears': 'ears', 'neck': 'neck', 'scalp': 'scalp'}
POSITIONS = {'tempeh': ('tempeh_xyz', 'correspondence_error_tempeh'), 'final': ('xyz', 'correspondence_error')}


def regions(model, eye_region_masks) -> list[seq_metrics.TexelRegion]:
    texels = probe.probe_regions(model, eye_region_masks)
    texels.update({name: model.texels_in_vertex_group(group) for name, group in EXTRA_GROUPS.items()
                   if group in model.template_vertex_group_names})
    return [seq_metrics.TexelRegion(name, t.cpu()) for name, t in texels.items() if t.any()]


class Renamed:
    """A collector whose single section is written under another key (several GeometricJitter, one per region)."""

    def __init__(self, collector, key):
        self.collector, self.key = collector, key

    def add_frame(self, ctx):
        self.collector.add_frame(ctx)

    def finish(self):
        (section,) = self.collector.finish().values()
        return {self.key: section}


def offset_effect(tempeh: seq_metrics.CorrespondenceError, final: seq_metrics.CorrespondenceError, areas) -> dict:
    """{area: texel-by-texel comparison of each texel's distance averaged over the frames}: medians over the area's
    texels of the TEMPEH part's and the final position's distance and of their difference (final minus TEMPEH,
    negative where the offset brings the texel closer), and the share of texels the offset brings closer."""
    t, f = tempeh.mean_distance_per_texel(), final.mean_distance_per_texel()
    out = {}
    for area in areas:
        a, b = t[area.texels], f[area.texels]
        out[area.name] = {'tempeh_median_mm': a.median().item(), 'final_median_mm': b.median().item(),
                          'change_median_mm': (b - a).median().item(),
                          'share_closer': (b < a).double().mean().item()}
    return out


def write_table(path, metrics, area_names):
    ce = {k: metrics[POSITIONS[k][1]] for k in POSITIONS}
    effect = metrics['offset_effect']
    lines = [f"# Correspondence-error attribution: {metrics['subject']} {metrics['segments']}", '',
             f"{len(metrics['frames'])} frames. Correspondence error (mm) against the registered mesh, mean over the "
             "region's texels and the frames; tangential and normal are the mean |error| along the surface and the "
             "normal of the texel's registered-mesh triangle. Bias is the mean over texels of |mean over frames of "
             "the error|.", '',
             '| region | texels | TEMPEH | final | final - TEMPEH | texels closer | TEMPEH tang / normal | '
             'final tang / normal | TEMPEH bias tang / normal | final bias tang / normal |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for name in area_names:
        t, f = ce['tempeh'], ce['final']
        ts, fs = t['summary_split'][name], f['summary_split'][name]
        tb, fb = t['bias_and_jitter'][name], f['bias_and_jitter'][name]
        tm, fm = t['summary'][name]['mean'], f['summary'][name]['mean']
        lines.append(f"| {name} | {t['areas'][name]['n_texels']} | {tm:.2f} | {fm:.2f} | {fm - tm:+.2f} | "
                     f"{100 * effect[name]['share_closer']:.0f}% | {ts['tangential_mm']:.2f} / {ts['normal_mm']:.2f} | "
                     f"{fs['tangential_mm']:.2f} / {fs['normal_mm']:.2f} | "
                     f"{tb['tangential_bias_mm']:.2f} / {tb['normal_bias_mm']:.2f} | "
                     f"{fb['tangential_bias_mm']:.2f} / {fb['normal_bias_mm']:.2f} |")
    lines += ['', 'Geometric jitter (mm, mean over frames of the mean over texels of |x[t+1] - 2x[t] + x[t-1]|):', '',
              '| region | TEMPEH part | offset | final |', '|---|---|---|---|']
    for name in area_names:
        j = metrics[f'jitter_{name}']['summary']
        lines.append(f"| {name} | {j['tempeh']['mean']:.3f} | {j['offset']['mean']:.3f} | {j['final']['mean']:.3f} |")
    lines += ['', 'Motion error (mm, median over pairs of the median over texels of the per-frame change of the '
              'error vector, tangential / normal), consecutive frames:', '',
              '| region | TEMPEH tang / normal | final tang / normal |', '|---|---|---|']
    for name in area_names:
        tm, fm = ce['tempeh']['motion']['summary'][name], ce['final']['motion']['summary'][name]
        lines.append(f"| {name} | {tm['tangential_median_mm']:.2f} / {tm['normal_median_mm']:.2f} | "
                     f"{fm['tangential_median_mm']:.2f} / {fm['normal_median_mm']:.2f} |")
    Path(path).write_text('\n'.join(lines) + '\n')


@gin.configurable()
def attribute_correspondence_error(opt: Options, out_dir: str = None, heldout_camera_ids: list = None,
                                   eye_region_masks: str = 'assets/ava256/vertex_masks2_ava.npz',
                                   store_config_files: list = ()):
    """See the module docstring. heldout_camera_ids: as the sequence evaluation's; their images are loaded with each
    frame but not used."""
    if not out_dir:
        raise ValueError('attribute_correspondence_error.out_dir must be set in the config')
    cameras = [str(c) for c in heldout_camera_ids or []]
    sequence = eval_sequence.load_sequence(opt, cameras)
    capture = sequence.capture
    missing = capture.missing_registered_meshes()
    if missing:
        raise ValueError(f'No correspondence error without registered meshes: {missing}')

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_outputs.copy_configs(out_dir, store_config_files)

    runner = MatchRunner(opt)
    runner.logger.info(f'Attributing correspondence error on {len(sequence)} frames of {capture.dir} into [{out_dir}]')
    runner.val_loaders = []
    runner.accelerate_prepare()
    runner.eval()
    model = runner.get_unwrapped_model()
    areas = regions(model, eye_region_masks)
    positions = eval_sequence.registered_texel_positions(model)
    frames = eval_sequence.registered_texel_frames(model)
    errors = {name: seq_metrics.CorrespondenceError(positions, areas, registered_frames=frames, position_key=key,
                                                    section=section)
              for name, (key, section) in POSITIONS.items()}
    collectors = list(errors.values()) + [Renamed(seq_metrics.GeometricJitter(area), f'jitter_{area.name}')
                                          for area in areas]
    forward = seq_predictors.frame_forward(runner)

    with torch.autocast('cuda', dtype=torch.float16), torch.no_grad():
        for i, batch in enumerate(tqdm.tqdm(eval_sequence.load_batches(runner, sequence), desc='Frames',
                                            total=len(sequence))):
            ctx = FrameContext(runner=runner, frame_index=i, frame_id=batch['frame'][0], batch=batch,
                               gaussians=forward(batch), heldout={}, fixed_view_camera=None, output_frame_indices=[])
            for collector in collectors:
                collector.add_frame(ctx)

    metrics = {'model': {'path': opt.load_pretrained_model, 'checkpoint': runner.pretrained_model_iter},
               'subject': capture.sid, 'segments': eval_sequence.segment_ids(capture),
               'frames': sequence.frame_ids,
               'regions': {a.name: int(a.texels.sum()) for a in areas},
               'region_notes': {**probe.REGION_NOTES, **{k: f'vertex group {g!r}' for k, g in EXTRA_GROUPS.items()}}}
    for collector in collectors:
        metrics.update(collector.finish())
    metrics['offset_effect'] = offset_effect(errors['tempeh'], errors['final'], areas)
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=1))
    write_table(out_dir / 'table.md', metrics, [a.name for a in areas])
    runner.logger.info(f'Wrote {out_dir / "metrics.json"} and {out_dir / "table.md"}')
    runner.graceful_exit(0)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--gin_configs', action='append', default=[])
    parser.add_argument('--gin_bindings', action='append', default=[])
    FLAGS = parser.parse_args(argv)
    gin.parse_config_files_and_bindings(config_files=FLAGS.gin_configs, bindings=FLAGS.gin_bindings,
                                        skip_unknown=True)
    attribute_correspondence_error(Options(), store_config_files=FLAGS.gin_configs)


if __name__ == '__main__':
    main()
