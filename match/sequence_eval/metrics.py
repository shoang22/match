"""Metric collectors of the sequence evaluation run.

A collector sees every source frame (`add_frame(ctx)`, in frame order) and returns its sections of the
metrics JSON from `finish()`, as a dict of top-level keys. Sections of different collectors must not
share keys. To add metrics, write a collector here (or in its own module, like the RAFT accuracy check in
flow_check.py) and add it to `build_metric_collectors` in scripts/match/eval_sequence.py.
"""
import math
from typing import Callable, NamedTuple, Protocol

import torch

from match.sequence_eval.context import FrameContext
from match.utils import metric_util
from match.utils.math_util import MM_PER_WORLD_UNIT


class ImageMetric(NamedTuple):
    fn: Callable  # (pred, real, mask) -> float, see match/utils/metric_util.py
    higher_is_better: bool
    label: str  # plot title


class TemporalScore(NamedTuple):
    fn: Callable  # (frames (T,3,H,W), masks (T,1,H,W), flow from raft_flow) -> metric_util.TemporalScores
    label: str  # plot title; every temporal score is a change, lower is better


def _raw_flicker(frames, masks, flow):
    return metric_util.raw_flicker(frames, masks)


def _flow_aligned_error(frames, masks, flow):
    return metric_util.flow_aligned_error(frames, masks, flow=flow)


# Adding a metric here adds it to metrics.json, its summary and the plots.
IMAGE_METRICS = {
    'psnr': ImageMetric(metric_util.masked_psnr, True, 'Masked PSNR (dB, higher is better)'),
    'ssim': ImageMetric(metric_util.masked_ssim, True, 'Masked SSIM (higher is better)'),
    'lpips': ImageMetric(metric_util.masked_lpips, False, 'Masked LPIPS (lower is better)'),
}
# Temporal scores, computed on each fixed-view sequence in TEMPORAL_SOURCES.
TEMPORAL_SCORES = {
    'raw_flicker': TemporalScore(_raw_flicker, 'Raw flicker (lower is better)'),
    'flow_aligned_error': TemporalScore(_flow_aligned_error, 'Flow-aligned error (lower is better)'),
}
TEMPORAL_SOURCES = ('prediction', 'real')
# Sources of the geometric jitter: the parts of each texel's predicted position, final = TEMPEH part + offset.
JITTER_SOURCES = {
    'tempeh': 'TEMPEH part (coarse surface at the texel)',
    'offset': 'MATCH offset (final minus TEMPEH part)',
    'final': 'Final position',
}
N_WORST_FRAMES = 3


class MetricCollector(Protocol):
    """Sees every source frame, in frame order, and returns its top-level sections of metrics.json."""

    def add_frame(self, ctx: FrameContext) -> None: ...

    def finish(self) -> dict: ...


def summarize(values_by_frame, higher_is_better, n_worst=N_WORST_FRAMES):
    """Mean over the frames, and the n_worst frames (worst first) as [{'frame', 'value'}].

    Non-finite values (inf PSNR for identical images, nan for no valid pixels) are left out of both.
    """
    finite = {f: v for f, v in values_by_frame.items() if math.isfinite(v)}
    worst = sorted(finite.items(), key=lambda fv: fv[1], reverse=not higher_is_better)[:n_worst]
    return {
        'mean': sum(finite.values()) / len(finite) if finite else math.nan,
        'worst_frames': [{'frame': f, 'value': v} for f, v in worst],
    }


NO_FOREGROUND = 'the mask has no foreground pixels'


def has_foreground(view) -> bool:
    """False for a held-out view whose mask is empty, e.g. a blank frame of the Multiface release, whose mask the
    dataset empties (#89): the image scores can't be computed there."""
    return bool((view.mask > 0.5).any())


class ImageMetrics:
    """Masked PSNR, SSIM and LPIPS of the prediction against the real image, per frame and held-out camera.

    A view whose mask has no foreground (e.g. a blank frame of the Multiface release, whose dark pixels the dataset
    takes out of the mask) can't be scored: its scores are nan, which the summary leaves out, and it is listed.

    JSON sections:
      'per_frame': {frame_id: {camera_id: {'psnr', 'ssim', 'lpips'}}}
      'summary': {camera_id: {metric: {'mean', 'worst_frames'}}}
      'unscored_views': [{'frame', 'camera', 'reason'}]
    """

    def __init__(self):
        self.per_frame = {}
        self.unscored = []

    def add_frame(self, ctx):
        scores = {}
        for camera, view in ctx.heldout.items():
            if not has_foreground(view):
                self.unscored.append({'frame': ctx.frame_id, 'camera': camera, 'reason': NO_FOREGROUND})
                scores[camera] = {name: math.nan for name in IMAGE_METRICS}
                continue
            scores[camera] = {name: m.fn(view.pred, view.real, view.mask) for name, m in IMAGE_METRICS.items()}
        self.per_frame[ctx.frame_id] = scores

    def finish(self):
        cameras = list(next(iter(self.per_frame.values())).keys()) if self.per_frame else []
        summary = {}
        for camera in cameras:
            summary[camera] = {
                name: summarize({f: s[camera][name] for f, s in self.per_frame.items()}, m.higher_is_better)
                for name, m in IMAGE_METRICS.items()
            }
        return {'per_frame': self.per_frame, 'summary': summary, 'unscored_views': self.unscored}


class BlankViews:
    """The views whose image is blank, a view that saw nothing (the Multiface release's all-black images, #89).

    The dataset zeroes a blank input's UV map, so MATCH takes the texels' colours from the other inputs; a blank
    held-out view has an empty mask, so ImageMetrics and ImageCoverage list it as unscored. Every frame is evaluated:
    this section says which frames had fewer real inputs. It reads the batch's 'blank' and 'extra_blank' flags
    (frames.SequenceFrames); a batch without them has no blank views.

    JSON section 'blank_views':
      'frames': frames evaluated; 'frames_with_blank_inputs': how many of them had a blank input view
      'inputs': {frame_id: [camera_id]} blank input views; 'heldout': {frame_id: [camera_id]} blank held-out views
    """

    def __init__(self):
        self.frames = 0
        self.inputs, self.heldout = {}, {}

    @staticmethod
    def _blank_cameras(batch, prefix):
        if prefix + 'blank' not in batch:
            return []
        cameras = [str(c) for c in batch[prefix + 'camera'][0].tolist()]
        return [c for c, blank in zip(cameras, batch[prefix + 'blank'][0].tolist()) if blank]

    def add_frame(self, ctx):
        self.frames += 1
        for listed, prefix in [(self.inputs, ''), (self.heldout, 'extra_')]:
            blank = self._blank_cameras(ctx.batch, prefix)
            if blank:
                listed[ctx.frame_id] = blank

    def finish(self):
        return {'blank_views': {'frames': self.frames, 'frames_with_blank_inputs': len(self.inputs),
                                'inputs': self.inputs, 'heldout': self.heldout}}


class ImageCoverage:
    """How much of each held-out view's mask MATCH's Gaussians cover, and the image quality where they do (#80).

    A mask pixel is covered where the render's opacity is at least COVERED_OPACITY. Uncovered mask pixels show the
    white render background against whatever the real image has there (shoulders, hair beyond the head, studio
    background inside the mask), so they cost nearly the full error whatever the Gaussians look like. Read the masked
    image quality (ImageMetrics) of two checkpoints together with this split: a change in `uncovered` is a change in
    what the Gaussians reach, a change in `psnr_covered` one in how they render what they reach.

    JSON section 'coverage':
      'covered_opacity': the threshold
      'per_frame': {frame_id: {camera_id: {'uncovered', 'uncovered_error_share', 'psnr_covered'}}}
        uncovered: fraction of the mask's pixels that are not covered
        uncovered_error_share: their share of the masked squared error (0 if there is no error)
        psnr_covered: masked PSNR over the covered mask pixels (nan if none)
      'summary': {camera_id: {score: {'mean', 'worst_frames'}}}
      'unscored_views': [{'frame', 'camera', 'reason'}]: views with an empty mask, whose scores are nan (as in
        ImageMetrics)
    """
    COVERED_OPACITY = 0.5
    HIGHER_IS_BETTER = {'uncovered': False, 'uncovered_error_share': False, 'psnr_covered': True}

    def __init__(self):
        self.per_frame = {}
        self.unscored = []

    def _scores(self, view):
        if view.alpha is None:
            raise ValueError(f'Held-out view of camera {view.camera_id} has no rendered opacity (HeldOutView.alpha)')
        mask = view.mask.float().reshape(view.alpha.shape) > 0.5
        covered = view.alpha >= self.COVERED_OPACITY
        squared_error = ((view.pred.float() - view.real.float()) ** 2).mean(dim=0, keepdim=True)
        uncovered = mask & ~covered
        total_error = squared_error[mask].sum().item()
        scores = {
            'uncovered': uncovered.sum().item() / mask.sum().item(),
            'uncovered_error_share': squared_error[uncovered].sum().item() / total_error if total_error else 0.0,
        }
        covered_error = squared_error[mask & covered]
        mse = covered_error.mean().item() if covered_error.numel() else math.nan
        scores['psnr_covered'] = math.inf if mse == 0 else -10.0 * math.log10(mse) if math.isfinite(mse) else math.nan
        return scores

    def add_frame(self, ctx):
        scores = {}
        for camera, view in ctx.heldout.items():
            if not has_foreground(view):
                self.unscored.append({'frame': ctx.frame_id, 'camera': camera, 'reason': NO_FOREGROUND})
                scores[camera] = {name: math.nan for name in self.HIGHER_IS_BETTER}
                continue
            scores[camera] = self._scores(view)
        self.per_frame[ctx.frame_id] = scores

    def finish(self):
        cameras = list(next(iter(self.per_frame.values())).keys()) if self.per_frame else []
        summary = {camera: {name: summarize({f: s[camera][name] for f, s in self.per_frame.items()}, higher)
                            for name, higher in self.HIGHER_IS_BETTER.items()}
                   for camera in cameras}
        return {'coverage': {'covered_opacity': self.COVERED_OPACITY, 'per_frame': self.per_frame,
                             'summary': summary, 'unscored_views': self.unscored}}


class TemporalMetrics:
    """Frame-to-frame change at the fixed novel viewpoint, for the MATCH prediction and the real footage.

    Both sequences use the real foreground masks. Optical flow is estimated once with RAFT on the real
    frames and reused for the prediction, so both are aligned with the same motion. Frames are kept on
    the CPU until finish(), where RAFT runs on `device`.

    JSON section 'temporal':
      'camera': the fixed-view camera ID
      'per_pair': {frame_id: {'previous_frame': frame_id,
                              'prediction': {'raw_flicker', 'flow_aligned_error'},
                              'real': {'raw_flicker', 'flow_aligned_error'}}}
        keyed by the later frame of each consecutive pair of source frames
      'summary': {'prediction'|'real': {score: {'mean', 'worst_frames'}}}, worst_frames keyed like per_pair,
        highest change first
    """

    def __init__(self, raft_size='large', raft_batch_size=8, device='cpu'):
        self.raft_size = raft_size
        self.raft_batch_size = raft_batch_size
        self.device = device
        self.fixed_view_camera = None
        self.frame_ids, self.pred, self.real, self.mask = [], [], [], []

    def add_frame(self, ctx):
        view = ctx.fixed_view
        self.fixed_view_camera = ctx.fixed_view_camera
        self.frame_ids.append(ctx.frame_id)
        self.pred.append(view.pred.detach().float().cpu())
        self.real.append(view.real.detach().float().cpu())
        self.mask.append(view.mask.detach().float().cpu())

    def _per_pair_scores(self):
        """{source: {score: [value per consecutive pair]}}."""
        pred, real, mask = (torch.stack(x).to(self.device) for x in (self.pred, self.real, self.mask))
        flow = metric_util.raft_flow(real, self.raft_size, self.raft_batch_size)
        frames = {'prediction': pred, 'real': real}
        return {
            source: {name: score.fn(frames[source], mask, flow).per_pair for name, score in TEMPORAL_SCORES.items()}
            for source in TEMPORAL_SOURCES
        }

    def finish(self):
        pair_frames = self.frame_ids[1:]
        if pair_frames:
            scores = self._per_pair_scores()
        else:
            scores = {source: {name: [] for name in TEMPORAL_SCORES} for source in TEMPORAL_SOURCES}
        per_pair = {}
        for t, (previous, frame) in enumerate(zip(self.frame_ids, pair_frames)):
            per_pair[frame] = {'previous_frame': previous}
            for source, by_score in scores.items():
                per_pair[frame][source] = {name: values[t] for name, values in by_score.items()}
        summary = {
            source: {name: summarize(dict(zip(pair_frames, values)), higher_is_better=False)
                     for name, values in by_score.items()}
            for source, by_score in scores.items()
        }
        return {'temporal': {'camera': self.fixed_view_camera, 'per_pair': per_pair, 'summary': summary}}



class ImageQualityNotComputed:
    """Stands in for ImageMetrics in a flicker-only run: no scores, only a note in metrics.json that image quality
    was not computed and why (at an input camera it would be no novel-view result).

    JSON section 'quality_scores': 'not computed: ...'
    """

    def __init__(self, fixed_view_camera):
        self.fixed_view_camera = fixed_view_camera

    def add_frame(self, ctx):
        pass

    def finish(self):
        return {'quality_scores': f'not computed: no held-out cameras; the fixed view (cam {self.fixed_view_camera}) '
                                  'is an input camera'}

class TexelRegion(NamedTuple):
    """The texels a score averages over: a name for metrics.json and a (L,) bool mask over the masked texels."""
    name: str
    texels: torch.Tensor


class GeometricJitter:
    """Frame-to-frame jitter of the predicted texel positions, split into the TEMPEH part and MATCH's offset.

    A texel's final position is the TEMPEH surface point at the texel ('tempeh_xyz' in the Gaussians, see
    MatchModel.forward_gaussians(return_tempeh_xyz=True)) plus the predicted offset. For each of the three,
    the jitter of consecutive frames (t-1, t, t+1) is the mean over the region's texels of
    |x[t+1] - 2 x[t] + x[t-1]| in mm (metric_util.geometric_jitter). The masked Gaussians hold the whole UV
    grid (face, ears, eyes, mouth interior and, in the pretrained model's topology, neck and scalp), so the
    sequence evaluation passes the face skin as the region (scripts/match/eval_sequence.py); without a region
    every masked texel counts. Only the last three frames are kept, on the CPU.

    JSON section 'jitter':
      'units': 'mm'
      'texels': {'region': name ('all' without a region), 'n_texels': texels averaged over, 'n_masked_texels'}
      'per_frame': {frame_id: {'previous_frame', 'next_frame', 'tempeh', 'offset', 'final'}}, keyed by the
        middle frame of each triple of consecutive source frames
      'summary': {'tempeh'|'offset'|'final': {'mean', 'worst_frames'}}, highest jitter first
    """

    def __init__(self, region: TexelRegion = None):
        self.region = region
        self.n_masked_texels = None
        self.window = []  # [(frame_id, {source: (3, L) positions in mm})], the last three frames
        self.per_frame = {}

    def add_frame(self, ctx):
        final = ctx.gaussians['xyz'][0, 0, :, :, 0].detach().float().cpu() * MM_PER_WORLD_UNIT
        tempeh = ctx.gaussians['tempeh_xyz'][0, 0, :, :, 0].detach().float().cpu() * MM_PER_WORLD_UNIT
        self.n_masked_texels = final.shape[-1]
        if self.region is not None:
            texels = self.region.texels.cpu()
            if texels.shape != (self.n_masked_texels,):
                raise ValueError(f'The {self.region.name} texel mask has shape {tuple(texels.shape)}, the masked '
                                 f'Gaussians hold {self.n_masked_texels} texels')
            final, tempeh = final[:, texels], tempeh[:, texels]
        self.window = self.window[-2:] + [(ctx.frame_id, {'tempeh': tempeh, 'offset': final - tempeh,
                                                          'final': final})]
        if len(self.window) < 3:
            return
        (previous, _), (frame, _), (following, _) = self.window
        entry = {'previous_frame': previous, 'next_frame': following}
        for source in JITTER_SOURCES:
            (entry[source],) = metric_util.geometric_jitter(torch.stack([p[source] for _, p in self.window]))
        self.per_frame[frame] = entry

    def finish(self):
        summary = {
            source: summarize({f: e[source] for f, e in self.per_frame.items()}, higher_is_better=False)
            for source in JITTER_SOURCES
        }
        texels = {'region': 'all', 'n_texels': self.n_masked_texels, 'n_masked_texels': self.n_masked_texels}
        if self.region is not None:
            texels.update(region=self.region.name, n_texels=int(self.region.texels.sum()))
        return {'jitter': {'units': 'mm', 'texels': texels, 'per_frame': self.per_frame, 'summary': summary}}


CORRESPONDENCE_DRIFT_METRIC = (
    "Accumulated drift against the registered mesh is our own metric, not one from the literature: per texel, the "
    "sum over the clip's pairs of the change in its error vector (predicted minus registered-mesh position), which is "
    "its last error minus its first, in mm. drift_mm is the mean over the area's texels of its size; random_walk_mm is "
    "the mean of sqrt(sum over pairs of |step|^2), what a random walk of the same steps reaches on average; "
    "drift_over_random_walk is about 1 for independent per-pair noise, below 1 for per-frame errors that cancel from "
    "pair to pair, and up to sqrt(n_pairs) for steady creep. The registered mesh is Ava-256's kinematic tracking, which "
    "is not exact: its own frame-to-frame error counts here too.")


MOTION_STEPS = (1, 2, 3)  # frame steps of CorrespondenceError's motion error


class CorrespondenceError:
    """Distance between each texel's predicted position and the registered-mesh position of the spot it is assigned
    to (GLOSSARY.md), per frame, averaged over the texels of each face area. Sliding can't see a texel that
    faithfully follows the wrong spot; this can, where the subject has registered meshes.

    Frame to frame, each texel's error vector e_t = predicted - registered (mm) also says whether the texel's motion
    matches the registered mesh's: a fixed e is a bias carried along, a changing e is motion error. Frames must come
    in clip order; each pair is a frame and the one before it.

    With registered_frames, e is expressed in each texel's registered-mesh triangle frame (two tangents, then the
    normal) instead of world coordinates. A fixed offset then stays fixed when the head turns, where in world
    coordinates it would turn with the head and count as motion error, and motion error splits into sliding along the
    surface (tangential) and moving off it (normal).

    registered_positions: (ctx) -> (L, 3) registered-mesh position of every masked texel at the frame, in metres, in
      the Gaussians' coordinates (in the run: the frame's registered mesh interpolated at each texel's triangle and
      barycentrics, scripts/match/eval_sequence.py).
    areas: the face areas to average over, each a (L,) texel mask.
    registered_frames: optional (ctx) -> (L, 3, 3) orthonormal frame of every masked texel's registered-mesh
      triangle at the frame, rows (tangent 1, tangent 2, normal) in the Gaussians' coordinates.
    position_key: the Gaussians' key of the position scored: 'xyz', the final position, or 'tempeh_xyz', its TEMPEH
      part (the coarse surface point at the texel, MatchModel.forward_gaussians(return_tempeh_xyz=True)), to tell the
      coarse mesh's error from what MATCH's offset adds (#99).
    section: the metrics.json key of the section, so collectors of different positions can run side by side.

    JSON section `section` ('correspondence_error' by default):
      'units': 'mm'
      'position': position_key
      'frame': 'local' (with registered_frames) or 'world', the coordinates e is taken in
      'areas': {area: {'n_texels'}}
      'per_frame': {frame_id: {area: mean distance}}
      'summary': {area: {'mean', 'worst_frames'}}, highest error first
      'per_frame_split', local frame only: {frame_id: {area: {'tangential_mm': mean over the area's texels of |e|
        along the surface, 'normal_mm': mean of |e| along the normal, 'median_mm': median distance}}}
      'summary_split', local frame only: {area: {'tangential_mm', 'normal_mm', 'median_mm'}}, means over the frames
      'motion': per pair, |e_t - e_{t-1}| over the area's texels: MATCH's motion minus the registered mesh's, in 3D
        {'per_pair': {frame_id: {'previous_frame', 'areas': {area: {'median_mm', 'mean_mm'}}}},
         'summary': {area: {'median_mm': median over pairs of each pair's median, 'mean_mm': mean of the means}}}
        In the local frame each area also has 'tangential_median_mm' and 'normal_median_mm', the same for the step's
        part along the surface and along the normal. 'registered_motion_median_mm' is the median over the area's
        texels of how far the registered mesh moved between the two frames.
      'motion_by_step': {'1'|'2'|'3': the same as 'motion' between each frame and the one STEPS frames before it}:
        at 7.5 fps steps 1, 2 and 3 are 7.5, 3.75 and 2.5 fps. Error drawn afresh each frame is the same size at
        every step; error that follows the face grows with how far it moved.
      'drift': {'metric': CORRESPONDENCE_DRIFT_METRIC, 'n_pairs',
                'summary': {area: {'drift_mm', 'random_walk_mm', 'drift_over_random_walk'}}}
      'bias_and_jitter': {area: {'bias_mm': mean over texels of |mean over frames of e|,
                                 'jitter_mm': mean over texels of the RMS of e about that mean}}
        In the local frame also 'tangential_jitter_mm' and 'normal_jitter_mm', and 'tangential_bias_mm' and
        'normal_bias_mm', the bias's parts along the surface and along the normal.
    """

    def __init__(self, registered_positions: Callable, areas: list, registered_frames: Callable = None,
                 position_key: str = 'xyz', section: str = 'correspondence_error'):
        self.registered_positions = registered_positions
        self.registered_frames = registered_frames
        self.areas = areas
        self.position_key = position_key
        self.section = section
        self.per_frame = {}
        self.per_frame_split = {}
        self.distance_sum = None  # (L,), each texel's distance summed over the frames
        self.per_pair_by_step = {step: {} for step in MOTION_STEPS}
        self.per_pair = self.per_pair_by_step[1]
        self.n_frames = 0
        self.history = []  # the last max(MOTION_STEPS) frames, oldest first: (frame_id, (L, 3) error, (L, 3) registered mm)
        self.previous = None  # (frame_id, (L, 3) error in mm)
        self.first = None
        self.error_sum = None  # (L, 3), for the bias
        self.square_sum = None  # (L, 3), e^2 per component summed, for the jitter
        self.step_square_sum = None  # (L,), |e_t - e_{t-1}|^2 summed, for the random walk

    def add_frame(self, ctx):
        predicted = ctx.gaussians[self.position_key][0, 0, :, :, 0].detach().float().cpu().T  # (L, 3)
        registered = self.registered_positions(ctx).detach().float().cpu()
        if registered.shape != predicted.shape:
            raise ValueError(f'The registered-mesh positions have shape {tuple(registered.shape)}, the masked '
                             f'Gaussians hold {tuple(predicted.shape)}')
        error = (predicted - registered).double() * MM_PER_WORLD_UNIT  # (L, 3) mm
        distance = error.norm(dim=1)
        self.per_frame[ctx.frame_id] = {area.name: distance[area.texels.cpu()].mean().item() for area in self.areas}
        self.distance_sum = distance if self.distance_sum is None else self.distance_sum + distance
        if self.registered_frames is not None:
            frames = self.registered_frames(ctx).detach().double().cpu()
            if frames.shape != (error.shape[0], 3, 3):
                raise ValueError(f'The registered-mesh frames have shape {tuple(frames.shape)}, expected '
                                 f'({error.shape[0]}, 3, 3)')
            error = torch.einsum('lij,lj->li', frames, error)
            tangential, normal = error[:, :2].norm(dim=1), error[:, 2].abs()
            self.per_frame_split[ctx.frame_id] = {
                area.name: {'tangential_mm': tangential[area.texels.cpu()].mean().item(),
                            'normal_mm': normal[area.texels.cpu()].mean().item(),
                            'median_mm': distance[area.texels.cpu()].median().item()}
                for area in self.areas}

        registered_mm = registered * MM_PER_WORLD_UNIT
        if self.previous is None:
            self.first = error
            self.error_sum = torch.zeros_like(error)
            self.square_sum = torch.zeros_like(error)
            self.step_square_sum = torch.zeros_like(distance)
        for steps in MOTION_STEPS:
            if len(self.history) < steps:
                continue
            previous_id, previous_error, previous_registered = self.history[-steps]
            step_vector = error - previous_error
            step = step_vector.norm(dim=1)
            if steps == 1:
                self.step_square_sum += step ** 2
            parts = {'': step}
            if self.registered_frames is not None:
                parts.update({'tangential_': step_vector[:, :2].norm(dim=1), 'normal_': step_vector[:, 2].abs()})
            parts['registered_motion_'] = (registered_mm - previous_registered).norm(dim=1)
            areas = {}
            for area in self.areas:
                texels = area.texels.cpu()
                areas[area.name] = {f'{part}median_mm': values[texels].median().item() for part, values in parts.items()}
                areas[area.name]['mean_mm'] = step[texels].mean().item()
            self.per_pair_by_step[steps][ctx.frame_id] = {'previous_frame': previous_id, 'areas': areas}
        self.error_sum += error
        self.square_sum += error ** 2
        self.n_frames += 1
        self.previous = (ctx.frame_id, error)
        self.history = (self.history + [(ctx.frame_id, error, registered_mm)])[-max(MOTION_STEPS):]

    def _motion_summary(self, per_pair):
        keys = ['median_mm', 'registered_motion_median_mm']
        if self.registered_frames is not None:
            keys += ['tangential_median_mm', 'normal_median_mm']
        summary = {}
        for area in self.areas:
            pairs = [p['areas'][area.name] for p in per_pair.values()]
            summary[area.name] = {key: torch.tensor([p[key] for p in pairs]).median().item() if pairs else math.nan
                                  for key in keys}
            summary[area.name]['mean_mm'] = sum(p['mean_mm'] for p in pairs) / len(pairs) if pairs else math.nan
        return summary

    def _drift_and_jitter(self):
        if self.previous is None:
            empty = {area.name: math.nan for area in self.areas}
            return ({a: {'drift_mm': v, 'random_walk_mm': v, 'drift_over_random_walk': v} for a, v in empty.items()},
                    {a: {'bias_mm': v, 'jitter_mm': v} for a, v in empty.items()})
        drift = (self.previous[1] - self.first).norm(dim=1)
        random_walk = self.step_square_sum.sqrt()
        mean_error = self.error_sum / self.n_frames
        biases = {'': mean_error.norm(dim=1)}
        if self.registered_frames is not None:
            biases.update({'tangential_': mean_error[:, :2].norm(dim=1), 'normal_': mean_error[:, 2].abs()})
        variance = (self.square_sum / self.n_frames - mean_error ** 2).clamp(min=0)  # (L, 3) per component
        jitters = {'': variance.sum(1).sqrt()}
        if self.registered_frames is not None:
            jitters.update({'tangential_': variance[:, :2].sum(1).sqrt(), 'normal_': variance[:, 2].sqrt()})
        drift_summary, bias_and_jitter = {}, {}
        for area in self.areas:
            texels = area.texels.cpu()
            d, w = drift[texels].mean().item(), random_walk[texels].mean().item()
            drift_summary[area.name] = {'drift_mm': d, 'random_walk_mm': w,
                                        'drift_over_random_walk': d / w if w > 0 else math.nan}
            bias_and_jitter[area.name] = {f'{part}bias_mm': values[texels].mean().item()
                                          for part, values in biases.items()}
            bias_and_jitter[area.name].update({f'{part}jitter_mm': values[texels].mean().item()
                                               for part, values in jitters.items()})
        return drift_summary, bias_and_jitter

    def mean_distance_per_texel(self) -> torch.Tensor:
        """(L,) each texel's distance in mm averaged over the frames seen, for comparing two collectors texel by
        texel (e.g. the TEMPEH part against the final position)."""
        if self.distance_sum is None:
            raise ValueError('No frames were added')
        return self.distance_sum / self.n_frames

    def _split_summary(self):
        frames = list(self.per_frame_split.values())
        return {area.name: {key: sum(f[area.name][key] for f in frames) / len(frames) if frames else math.nan
                            for key in ('tangential_mm', 'normal_mm', 'median_mm')}
                for area in self.areas}

    def finish(self):
        summary = {area.name: summarize({f: e[area.name] for f, e in self.per_frame.items()}, higher_is_better=False)
                   for area in self.areas}
        areas = {area.name: {'n_texels': int(area.texels.sum())} for area in self.areas}
        drift, bias_and_jitter = self._drift_and_jitter()
        split = {}
        if self.registered_frames is not None:
            split = {'per_frame_split': self.per_frame_split, 'summary_split': self._split_summary()}
        return {self.section: {
            'units': 'mm', 'position': self.position_key,
            'frame': 'world' if self.registered_frames is None else 'local', 'areas': areas,
            'per_frame': self.per_frame, 'summary': summary, **split,
            'motion': {'per_pair': self.per_pair, 'summary': self._motion_summary(self.per_pair)},
            'motion_by_step': {str(steps): {'per_pair': pairs, 'summary': self._motion_summary(pairs)}
                               for steps, pairs in self.per_pair_by_step.items()},
            'drift': {'metric': CORRESPONDENCE_DRIFT_METRIC, 'n_pairs': len(self.per_pair), 'summary': drift},
            'bias_and_jitter': bias_and_jitter}}


class CorrespondenceErrorNotComputed:
    """Stands in for CorrespondenceError when the capture has no registered meshes: no scores, only a note in
    metrics.json saying why.

    JSON section 'correspondence_error': 'not computed: <reason>'
    """

    def __init__(self, reason: str):
        self.reason = reason

    def add_frame(self, ctx):
        pass

    def finish(self):
        return {'correspondence_error': f'not computed: {self.reason}'}
