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


class ImageMetrics:
    """Masked PSNR, SSIM and LPIPS of the prediction against the real image, per frame and held-out camera.

    JSON sections:
      'per_frame': {frame_id: {camera_id: {'psnr', 'ssim', 'lpips'}}}
      'summary': {camera_id: {metric: {'mean', 'worst_frames'}}}
    """

    def __init__(self):
        self.per_frame = {}

    def add_frame(self, ctx):
        scores = {}
        for camera, view in ctx.heldout.items():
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
        return {'per_frame': self.per_frame, 'summary': summary}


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


class CorrespondenceError:
    """Distance between each texel's predicted position and the registered-mesh position of the spot it is assigned
    to (GLOSSARY.md), per frame, averaged over the texels of each face area. Sliding can't see a texel that
    faithfully follows the wrong spot; this can, where the subject has registered meshes.

    registered_positions: (ctx) -> (L, 3) registered-mesh position of every masked texel at the frame, in metres, in
      the Gaussians' coordinates (in the run: the frame's registered mesh interpolated at each texel's triangle and
      barycentrics, scripts/match/eval_sequence.py).
    areas: the face areas to average over, each a (L,) texel mask.

    JSON section 'correspondence_error':
      'units': 'mm'
      'areas': {area: {'n_texels'}}
      'per_frame': {frame_id: {area: mean distance}}
      'summary': {area: {'mean', 'worst_frames'}}, highest error first
    """

    def __init__(self, registered_positions: Callable, areas: list):
        self.registered_positions = registered_positions
        self.areas = areas
        self.per_frame = {}

    def add_frame(self, ctx):
        predicted = ctx.gaussians['xyz'][0, 0, :, :, 0].detach().float().cpu().T  # (L, 3)
        registered = self.registered_positions(ctx).detach().float().cpu()
        if registered.shape != predicted.shape:
            raise ValueError(f'The registered-mesh positions have shape {tuple(registered.shape)}, the masked '
                             f'Gaussians hold {tuple(predicted.shape)}')
        distance = (predicted - registered).norm(dim=1) * MM_PER_WORLD_UNIT
        self.per_frame[ctx.frame_id] = {area.name: distance[area.texels.cpu()].mean().item() for area in self.areas}

    def finish(self):
        summary = {area.name: summarize({f: e[area.name] for f, e in self.per_frame.items()}, higher_is_better=False)
                   for area in self.areas}
        areas = {area.name: {'n_texels': int(area.texels.sum())} for area in self.areas}
        return {'correspondence_error': {'units': 'mm', 'areas': areas, 'per_frame': self.per_frame,
                                         'summary': summary}}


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
