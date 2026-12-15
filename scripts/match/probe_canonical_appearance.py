"""Canonical-appearance probe (#95): how much replay quality per-frame MATCH loses when a Gaussian attribute is made
time-independent over a take.

Runs per-frame MATCH once on every frame of the configured sequence, takes each texel's mean colour, opacity and scale
over the take, and renders five variants from the held-out cameras: unmodified per-frame MATCH ('per_frame'), colour,
opacity or scale frozen to its take mean, and all three frozen ('all'). Position and rotation stay per frame. No
training.

Each variant is scored against the real held-out images (masked PSNR, SSIM, LPIPS VGG and Alex, as the sequence
evaluation) and against the per-frame render (the same scores, the per-frame render taking the place of the real
image, so only the freeze's own effect counts), per region: overall (the foreground mask), covered (the mask the render
covers), mouth interior, eye openings, eyelids and other skin (match/sequence_eval/take_mean.py, `probe_regions`).
JOD (FovVideoVDP, NeRSemble's setting: standard_4k, not foveated, the take's true frame rate, both videos composited
onto white with the mask) is scored per variant and held-out camera, against the real footage and against the
per-frame render, when pyfvvdp is importable.

Writes to out_dir: metrics.json (protocol, regions, per-frame scores, summary, JOD, per-region attribute variation over
the take), table.md (the summary as tables) and frames_<camera>.png (variants side by side on two frames), plus copies
of the gin configs. Config and run command: configs/match/probe_canonical_appearance_multiface_SEN_a_good_morrow.gin.
"""
import os

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')  # before anything imports pyrender

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import gin
import numpy as np
import torch
import tqdm

from match.options import Options
from match.runner import MatchRunner
from match.sequence_eval import outputs as seq_outputs
from match.sequence_eval import predictors as seq_predictors
from match.sequence_eval import take_mean
from match.sequence_eval.frame_pairs import RENDERED_KEYS


def _eval_sequence_module():
    """scripts/match/eval_sequence.py as a module: its sequence loading, and its gin configurables registered so the
    included sequence-evaluation config parses."""
    name = 'eval_sequence'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name('eval_sequence.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


eval_sequence = _eval_sequence_module()

# Region name -> how its texels are chosen. The template's vertex groups have no eyelid group; the eyelids are the
# texels of the template's eye regions (vertex_masks2_ava.npz: left_eye_region, right_eye_region, the skin within
# ~11 mm of the eye opening, the opening included) outside the 'eyes' group (the eye openings).
REGION_NOTES = {
    'overall': 'the foreground mask (the sequence evaluation masked scores)',
    'covered': f'the foreground pixels the per-frame render covers (alpha >= {take_mean.ALPHA_MIN})',
    'mouth_interior': "vertex group 'mouth': the inner lip line and the faces spanning the mouth opening",
    'eye_openings': "vertex group 'eyes': the faces spanning the eye openings",
    'eyelids': 'left_eye_region and right_eye_region of vertex_masks2_ava.npz minus the eye openings: skin within '
               '~11 mm of the eye opening',
    'other_skin': "vertex group 'fitting_region_skin' minus the eyelids (lips included)",
}


def probe_regions(model, eye_region_masks: str) -> dict:
    """{name: (L,) bool over the masked texels} for the texel regions (see REGION_NOTES)."""
    n_vertices = model.template_vertex_group_weights.shape[1]
    masks = np.load(eye_region_masks)
    if int(masks['vertex_count']) != n_vertices:
        raise ValueError(f'{eye_region_masks} is for a {int(masks["vertex_count"])}-vertex template, the model\'s '
                         f'has {n_vertices}')
    in_eye_region = torch.zeros(n_vertices, dtype=torch.bool, device=model.uv_grid_vert_ids_filtered.device)
    in_eye_region[torch.from_numpy(np.concatenate([masks['left_eye_region'], masks['right_eye_region']]))] = True
    eye_region = in_eye_region[model.uv_grid_vert_ids_filtered].all(dim=1)
    mouth = model.texels_in_vertex_group('mouth')
    eyes = model.texels_in_vertex_group('eyes')
    eyelids = eye_region & ~eyes
    skin = model.texels_in_vertex_group('fitting_region_skin') & ~eyelids & ~eyes & ~mouth
    return {'mouth_interior': mouth, 'eye_openings': eyes, 'eyelids': eyelids, 'other_skin': skin}


def nanmean(values):
    finite = [v for v in values if v is not None and math.isfinite(v)]
    return sum(finite) / len(finite) if finite else float('nan')


def summarize(per_frame: dict, variants, cameras, regions, metric_names) -> dict:
    """{variant: {region: {metric: mean over frames and cameras, 'delta_<metric>': mean of (variant - per_frame)
    over the same frames and cameras, 'n_views': views scored}}} from per_frame[frame][camera][variant][region]."""
    out = {}
    for variant in variants:
        out[variant] = {}
        for region in regions:
            entry, n = {}, 0
            for metric in metric_names:
                values, deltas = [], []
                for frame in per_frame.values():
                    for camera in cameras:
                        v = frame[camera][variant][region][metric]
                        b = frame[camera]['per_frame'][region][metric]
                        if math.isfinite(v):
                            values.append(v)
                            if math.isfinite(b):
                                deltas.append(v - b)
                entry[metric] = nanmean(values)
                entry[f'delta_{metric}'] = nanmean(deltas)
                n = max(n, len(values))
            entry['n_views'] = n
            out[variant][region] = entry
    return out


def attribute_variation(std: dict, mean: dict, texel_regions: dict) -> dict:
    """{region: {attribute: mean over the region's texels of the temporal std (channels averaged)}, plus the
    region's mean opacity and its texel count}."""
    out = {}
    for name, texels in texel_regions.items():
        t = texels.cpu()
        entry = {f'std_{k}': v[0, 0, :, :, 0].mean(dim=0)[t].mean().item() for k, v in std.items()}
        entry['mean_opacity'] = mean['opacity'][0, 0, 0, :, 0][t].mean().item()
        entry['n_texels'] = int(t.sum())
        out[name] = entry
    return out


def sequence_fps(frame_ids, capture_fps) -> float:
    """Frames per second of the take: capture_fps (frame IDs per second) over the median frame-ID step."""
    steps = np.diff([int(f) for f in frame_ids])
    return capture_fps / float(np.median(steps))


def jod_scores(videos: dict, real: dict, cameras, variants, fps: float, device) -> dict:
    """{'vs_real': {variant: {camera: JOD, 'mean': ...}}, 'vs_per_frame': {...}, 'setting': {...}}, or a note if
    pyfvvdp is not importable. videos[variant][camera] and real[camera]: (T, H, W, 3) uint8, composited on white."""
    try:
        import pyfvvdp
    except ImportError:
        return {'note': 'not computed: pyfvvdp is not importable'}
    metric = pyfvvdp.fvvdp(display_name='standard_4k', foveated=False, device=device)

    def jod(test, reference):
        t = torch.from_numpy(test).to(device).float() / 255
        r = torch.from_numpy(reference).to(device).float() / 255
        return float(metric.predict(t, r, dim_order='FHWC', frames_per_second=fps)[0])

    from importlib.metadata import version
    out = {'setting': {'package': f'pyfvvdp {version("pyfvvdp")}', 'display': 'standard_4k',
                       'foveated': False, 'fps': fps, 'composite': 'onto white with the foreground mask'}}
    for name, reference_of in (('vs_real', lambda c: real[c]), ('vs_per_frame', lambda c: videos['per_frame'][c])):
        out[name] = {}
        for variant in variants:
            if name == 'vs_per_frame' and variant == 'per_frame':
                continue
            scores = {c: jod(videos[variant][c], reference_of(c)) for c in cameras}
            out[name][variant] = {**scores, 'mean': sum(scores.values()) / len(scores)}
    return out


def to_uint8(image: torch.Tensor) -> np.ndarray:
    """(3, H, W) in [0, 1] -> (H, W, 3) uint8."""
    return (image.clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()


def write_frame_grid(path, rows: list, labels: list):
    """rows: per frame, a list of (H, W, 3) uint8 images (real first, then the variants); labels: column names."""
    import imageio.v3 as iio
    from PIL import Image, ImageDraw
    grid = np.concatenate([np.concatenate(row, axis=1) for row in rows], axis=0)
    image = Image.fromarray(grid)
    draw = ImageDraw.Draw(image)
    w = rows[0][0].shape[1]
    for i, label in enumerate(labels):
        draw.text((i * w + 6, 6), label, fill=(0, 0, 0))
    iio.imwrite(path, np.asarray(image))


REGION_COLOURS = {'mouth_interior': (1.0, 0.0, 0.0), 'eye_openings': (0.0, 0.3, 1.0), 'eyelids': (0.0, 0.9, 0.0),
                  'other_skin': (1.0, 0.85, 0.0)}


def region_overlay(real: torch.Tensor, regions: 'take_mean.RegionPixels') -> np.ndarray:
    """(H, W, 3) uint8: the real image with each region's pixels tinted (REGION_COLOURS); the covered foreground
    outside every region keeps its colour, the rest is greyed."""
    out = real.clone()
    out[:, ~regions.masks['covered']] = 0.5 * out[:, ~regions.masks['covered']] + 0.25
    for name, colour in REGION_COLOURS.items():
        m = regions.masks[name]
        tint = torch.tensor(colour, device=real.device)[:, None]
        out[:, m] = 0.5 * out[:, m] + 0.5 * tint
    return to_uint8(out)


def write_table(path, summary, vs_per_frame, jod, attr, regions, variants):
    lines = ['# Canonical-appearance probe', '',
             'Scores against the real held-out images: mean over frames and held-out cameras; the change from '
             'per-frame MATCH in brackets.', '']
    for region in regions:
        lines += [f'## {region}', '', '| variant | PSNR | SSIM | LPIPS VGG | LPIPS Alex | views |', '|---|---|---|---|---|---|']
        for variant in variants:
            s = summary[variant][region]
            cell = lambda m, f: (f'{s[m]:{f}}' if variant == 'per_frame'
                                 else f'{s[m]:{f}} ({s["delta_" + m]:+{f}})')
            lines.append(f'| {variant} | {cell("psnr", ".2f")} | {cell("ssim", ".4f")} | {cell("lpips_vgg", ".4f")} | '
                         f'{cell("lpips_alex", ".4f")} | {s["n_views"]} |')
        lines.append('')
    lines += ['## Against the per-frame render', '',
              'Each variant scored with the per-frame render as the reference (PSNR / LPIPS Alex).', '',
              '| variant | ' + ' | '.join(regions) + ' |', '|---|' + '---|' * len(regions)]
    for variant in variants[1:]:
        lines.append(f'| {variant} | ' + ' | '.join(
            f'{vs_per_frame[variant][r]["psnr"]:.2f} / {vs_per_frame[variant][r]["lpips_alex"]:.4f}' for r in regions)
                     + ' |')
    lines.append('')
    if 'vs_real' in jod:
        lines += ['## JOD', '', f'{jod["setting"]}', '', '| variant | vs real (mean) | vs per-frame render (mean) |',
                  '|---|---|---|']
        for variant in variants:
            vp = jod['vs_per_frame'].get(variant, {}).get('mean')
            lines.append(f'| {variant} | {jod["vs_real"][variant]["mean"]:.3f} | '
                         f'{"" if vp is None else f"{vp:.3f}"} |')
        lines.append('')
    else:
        lines += ['## JOD', '', jod['note'], '']
    lines += ['## Attribute variation over the take', '',
              'Mean over the region\'s texels of each attribute\'s standard deviation over frames.', '',
              '| region | texels | mean opacity | std opacity | std rgb | std scale |', '|---|---|---|---|---|---|']
    for name, a in attr.items():
        lines.append(f'| {name} | {a["n_texels"]} | {a["mean_opacity"]:.3f} | {a["std_opacity"]:.4f} | '
                     f'{a["std_rgb"]:.4f} | {a["std_scale"]:.6f} |')
    Path(path).write_text('\n'.join(lines) + '\n')


@gin.configurable()
def probe_canonical_appearance(opt: Options, out_dir: str = None, heldout_camera_ids: list = None,
                               eye_region_masks: str = 'assets/ava256/vertex_masks2_ava.npz',
                               lpips_nets=('vgg', 'alex'), jod: bool = True, store_config_files: list = ()):
    """See the module docstring. heldout_camera_ids: the cameras to render and score (never inputs)."""
    if not out_dir:
        raise ValueError('probe_canonical_appearance.out_dir must be set in the config')
    if not heldout_camera_ids:
        raise ValueError('probe_canonical_appearance.heldout_camera_ids must list the held-out cameras')
    cameras = [str(c) for c in heldout_camera_ids]
    sequence = eval_sequence.load_sequence(opt, cameras)
    capture = sequence.capture
    capture_fps = eval_sequence.resolve_capture_fps(capture, None)
    fps = sequence_fps(sequence.frame_ids, capture_fps)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_outputs.copy_configs(out_dir, store_config_files)

    runner = MatchRunner(opt)
    runner.logger.info(f'Probing {len(sequence)} frames of {capture.dir} into [{out_dir}]')
    runner.val_loaders = []
    runner.accelerate_prepare()
    runner.eval()
    model = runner.get_unwrapped_model()
    texel_regions = probe_regions(model, eye_region_masks)
    region_names = list(texel_regions)
    region_features = torch.stack([texel_regions[n] for n in region_names]).float()[None, None, :, :, None]
    forward = seq_predictors.frame_forward(runner)
    renderer = model.gs_renderer
    variants = list(take_mean.VARIANTS)

    # Pass 1: per-frame MATCH on every frame, and the take mean
    held, acc = [], take_mean.TakeMean()
    with torch.autocast('cuda', dtype=torch.float16), torch.no_grad():
        for batch in tqdm.tqdm(eval_sequence.load_batches(runner, sequence), desc='Forward', total=len(sequence)):
            gaussians = forward(batch)
            acc.add(gaussians)
            held.append({'frame': batch['frame'][0],
                         'gaussians': {k: gaussians[k].cpu() for k in RENDERED_KEYS},
                         'C2W': batch['extra_C2W'][0].cpu(), 'fxfycxcy': batch['extra_fxfycxcy'][0].cpu(),
                         'real': batch['extra_image'][0].float().cpu(), 'mask': batch['extra_mask'][0].float().cpu(),
                         'blank_inputs': int(batch['blank'][0].sum()) if 'blank' in batch else 0})
    means, std = acc.mean(), acc.std()
    device = runner.device
    means_dev = {k: v.to(device) for k, v in means.items()}

    # Pass 2: render every variant from the held-out cameras and score it per region
    per_frame, videos, real_videos, region_pixels = {}, {v: {c: [] for c in cameras} for v in variants}, \
        {c: [] for c in cameras}, {}
    fixed = eval_sequence.closest_to_frontal(capture, cameras)
    middle = sequence.frame_ids[len(sequence) // 2]
    grid_frames, open_mouth = {}, (-1, None)  # the frame with the most mouth-interior pixels on the fixed camera
    with torch.autocast('cuda', dtype=torch.float16), torch.no_grad():
        for f in tqdm.tqdm(held, desc='Render and score'):
            g = {k: v.to(device) for k, v in f['gaussians'].items()}
            C2W, K = f['C2W'].to(device)[None], f['fxfycxcy'].to(device)[None]
            real, mask = f['real'].to(device), f['mask'].to(device)
            H, W = real.shape[-2:]
            base = renderer.render(g, C2W, K, H, W, bg_color=(1.0, 1.0, 1.0),
                                   features=region_features.to(device).expand(1, 1, -1, -1, -1))
            weights, alpha = base['features'][0].float(), base['alpha'][0].float()
            regions = {c: take_mean.region_pixels(weights[v], alpha[v], mask[v], region_names)
                       for v, c in enumerate(cameras)}
            region_pixels[f['frame']] = {c: r.counts() for c, r in regions.items()}
            renders = {}
            for variant, keys in take_mean.VARIANTS.items():
                gv = take_mean.freeze(g, means_dev, keys)
                renders[variant] = renderer.render(gv, C2W, K, H, W, bg_color=(1.0, 1.0, 1.0))['image'][0] \
                    .float().clamp(0, 1)
            scores = {}
            for v, c in enumerate(cameras):
                scores[c] = {}
                for variant in variants:
                    pred = renders[variant][v]
                    scores[c][variant] = take_mean.scores_by_region(pred, real[v], mask[v], regions[c], lpips_nets)
                    if variant != 'per_frame':
                        scores[c][f'{variant}_vs_per_frame'] = take_mean.scores_by_region(
                            pred, renders['per_frame'][v], mask[v], regions[c], lpips_nets)
                    if jod:
                        videos[variant][c].append(to_uint8(take_mean.composite_on_white(pred, mask[v])))
                if jod:
                    real_videos[c].append(to_uint8(take_mean.composite_on_white(real[v], mask[v])))
            per_frame[f['frame']] = scores
            n_mouth = region_pixels[f['frame']][fixed]['mouth_interior']
            if n_mouth > open_mouth[0] or f['frame'] == middle:
                grid = {c: [to_uint8(real[v] * mask[v] + (1 - mask[v]))] +
                           [to_uint8(renders[variant][v]) for variant in variants] +
                           [region_overlay(real[v], regions[c])] for v, c in enumerate(cameras)}
                if f['frame'] == middle:
                    grid_frames['middle'] = grid
                if n_mouth > open_mouth[0]:
                    open_mouth = (n_mouth, f['frame'])
                    grid_frames['open_mouth'] = grid
            del g, base, renders

    metric_names = ['psnr', 'ssim'] + [f'lpips_{n}' for n in lpips_nets]
    all_regions = ['overall', 'covered'] + region_names
    summary = summarize(per_frame, variants, cameras, all_regions, metric_names)
    vs_per_frame = {v: {r: {m: nanmean([per_frame[fr][c][f'{v}_vs_per_frame'][r][m]
                                        for fr in per_frame for c in cameras])
                            for m in metric_names} for r in all_regions}
                    for v in variants[1:]}
    per_camera = {c: summarize({fr: {c: s[c]} for fr, s in per_frame.items()}, variants, [c], all_regions,
                               metric_names) for c in cameras}
    jod_section = jod_scores({v: {c: np.stack(x) for c, x in d.items()} for v, d in videos.items()},
                             {c: np.stack(x) for c, x in real_videos.items()}, cameras, variants, fps,
                             device) if jod else {'note': 'not computed: jod = False'}
    attr = attribute_variation(std, means, texel_regions)

    open_mouth = open_mouth[1]
    for c in cameras:
        write_frame_grid(out_dir / f'frames_{c}.png', [grid_frames['open_mouth'][c], grid_frames['middle'][c]],
                         ['real'] + variants + ['regions'])

    metrics = {
        'model': {'path': opt.load_pretrained_model, 'checkpoint': runner.pretrained_model_iter},
        'subject': capture.sid, 'segments': eval_sequence.segment_ids(capture), 'frames': sequence.frame_ids,
        'heldout_cameras': cameras, 'fps': fps,
        'protocol': {
            'variants': {v: list(k) for v, k in take_mean.VARIANTS.items()},
            'kept_per_frame': ['xyz', 'rotation'],
            'take_mean': 'arithmetic mean per texel and channel of the activated attribute over every frame',
            'regions': REGION_NOTES, 'region_weight_min': take_mean.REGION_WEIGHT_MIN,
            'alpha_min': take_mean.ALPHA_MIN, 'min_region_pixels': take_mean.MIN_REGION_PIXELS,
            'region_pixels_from': 'the per-frame render, the same pixels for every variant',
            'masked_scores': 'SSIM and LPIPS maps over the foreground (background painted black), averaged over '
                             'the region; PSNR from the MSE over the region',
            'frames_with_blank_inputs': [f['frame'] for f in held if f['blank_inputs']],
        },
        'summary': summary, 'summary_per_camera': per_camera, 'vs_per_frame': vs_per_frame, 'jod': jod_section,
        'attribute_variation': attr,
        'grid_frames': {'open_mouth': open_mouth, 'middle': middle, 'fixed_camera': fixed,
                        'columns': ['real'] + variants + ['regions'],
                        'region_colours': REGION_COLOURS},
        'region_pixels': region_pixels, 'per_frame': per_frame,
    }
    seq_outputs.write_metrics_json(out_dir, metrics)
    write_table(out_dir / 'table.md', summary, vs_per_frame, jod_section, attr, all_regions, variants)
    runner.logger.info(f'Wrote {out_dir}')
    runner.graceful_exit(0)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--gin_configs', action='append', default=[])
    parser.add_argument('--gin_bindings', action='append', default=[])
    FLAGS = parser.parse_args(argv)
    gin.parse_config_files_and_bindings(config_files=FLAGS.gin_configs, bindings=FLAGS.gin_bindings,
                                        skip_unknown=True)
    probe_canonical_appearance(Options(), store_config_files=FLAGS.gin_configs)


if __name__ == '__main__':
    main()
