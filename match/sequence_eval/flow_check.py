"""The RAFT accuracy check (stage 1 of spec #47): how accurately RAFT measures motion on MATCH's rendered faces.

MATCH's prediction is rendered from the held-out cameras, so its video's motion is known exactly: the answer key
is the true per-pixel motion of every visible texel between consecutive frames (render_motion in
match/models/gsplat_renderer/motion.py). RAFT runs on the rendered video and is scored against it, on skin, only on
near-opaque pixels away from motion edges, where the answer key is unambiguous. Errors are converted from pixels to
mm with the rendered depth: at depth z a pixel spans z / fx mm.
"""
import math
from dataclasses import dataclass
from typing import Callable, NamedTuple

import torch
import torch.nn.functional as tF

from match.models.gsplat_renderer.motion import MotionTarget, render_motion
from match.sequence_eval.context import FrameContext
from match.sequence_eval.metrics import TexelRegion, summarize
from match.utils import metric_util
from match.utils.math_util import MM_PER_WORLD_UNIT

# The Gaussian keys the renderer draws; a frame keeps only these.
RENDERED_KEYS = ('xyz', 'rgb', 'scale', 'rotation', 'opacity', 'uv')
# A pixel belongs to a region when at least this fraction of its blending weight is on the region's texels.
REGION_WEIGHT_MIN = 0.5


@dataclass
class MotionFrame:
    """What a pair-wise motion score keeps of one source frame (on the CPU) until the next frame arrives."""
    frame_id: str
    gaussians: dict  # masked Gaussians (1, 1, C, L, 1), RENDERED_KEYS only
    cameras: list  # held-out camera IDs, in config order
    C2W: torch.Tensor  # (V, 4, 4)
    fxfycxcy: torch.Tensor  # (V, 4), normalised by the crop's W, H
    images: torch.Tensor  # (V, 3, H, W) MATCH's render on white, in [0, 1]

    @classmethod
    def from_context(cls, ctx: FrameContext):
        views = list(ctx.heldout.values())
        return cls(
            frame_id=ctx.frame_id,
            gaussians={k: v.detach().cpu() for k, v in ctx.gaussians.items() if k in RENDERED_KEYS},
            cameras=list(ctx.heldout),
            C2W=torch.stack([v.C2W for v in views]).detach().float().cpu(),
            fxfycxcy=torch.stack([v.fxfycxcy for v in views]).detach().float().cpu(),
            images=torch.stack([v.pred for v in views]).detach().float().cpu(),
        )

    @property
    def height(self):
        return self.images.shape[-2]

    @property
    def width(self):
        return self.images.shape[-1]


class AnswerKey(NamedTuple):
    """The true motion of the rendered texels from frame t to t+1, on frame t's pixels, per held-out camera."""
    flow: torch.Tensor  # (V, 2, H, W) px (dx, dy)
    alpha: torch.Tensor  # (V, 1, H, W) rendered opacity
    depth_mm: torch.Tensor  # (V, 1, H, W) camera-space depth of the drawn texels
    regions: torch.Tensor  # (V, R, H, W) fraction of each pixel's blending weight on texels of each region


def render_answer_key(renderer, earlier: MotionFrame, later: MotionFrame, regions: torch.Tensor,
                      device='cuda') -> AnswerKey:
    """Renders frame t (earlier) from its held-out cameras with each texel's motion into frame t+1 (later).

    regions: (R, L) bool, the texels of each region, rendered as one channel each.
    """
    gaussians = {k: v.to(device) for k, v in earlier.gaussians.items()}
    target = MotionTarget(later.gaussians['xyz'].to(device), later.C2W[None].to(device),
                          later.fxfycxcy[None].to(device))
    out = render_motion(renderer, gaussians, earlier.C2W[None].to(device), earlier.fxfycxcy[None].to(device),
                        earlier.height, earlier.width, targets=[target],
                        features=regions.to(device, torch.float32)[None, None, :, :, None])
    return AnswerKey(flow=out['flow'][0][0].cpu(), alpha=out['alpha'][0].cpu(),
                     depth_mm=out['depth'][0].cpu() * MM_PER_WORLD_UNIT, regions=out['features'][0].cpu())


def raft_forward_flow(first, second, size='large', batch_size=8, device='cpu'):
    """RAFT flow from first to second (N, 3, H, W) in [0, 1], on `device`: (N, 2, H, W) px on first's pixels."""
    return metric_util.raft_pair_flow(first.to(device), second.to(device), size, batch_size).cpu()


def motion_edges(flow, radius):
    """(V, 1, H, W) bool: pixels within `radius` px (Chebyshev) of a motion boundary of flow (V, 2, H, W)."""
    edges = metric_util._motion_boundary(flow).float()
    # The boundary test flags only the pixel before a jump; grow it to both sides.
    return tF.max_pool2d(edges, 2 * radius + 1, stride=1, padding=radius) > 0


def _median(x):
    """The median (the mean of the middle two for an even count), nan for no values."""
    return float(x.float().quantile(0.5)) if x.numel() else math.nan


class RaftAccuracyCheck:
    """RAFT's end-point error against the answer key on skin, per consecutive pair of source frames.

    For each pair (t, t+1) and held-out camera, RAFT's forward flow on MATCH's rendered video (white background)
    is compared with the answer key. A pixel is scored where the answer key is unambiguous and it is skin:
      - near-opaque: rendered opacity above opacity_min, so texels don't blend with the background;
      - away from motion edges: more than motion_edge_radius px from a motion boundary of the answer key
        (metric_util._motion_boundary), where texels at different depths blend and RAFT blurs the jump;
      - skin: most of its blending weight on the region's texels.
    Per pixel, the end-point error |flow - answer| in px is converted to mm with the rendered
    depth z: px * z / fx.

    answer_key: (earlier, later: MotionFrame, regions (R, L) bool) -> AnswerKey; default: render_answer_key with
      the model's renderer (ctx.runner).
    flow_estimator: (first, second: (V, 3, H, W)) -> (V, 2, H, W) forward flow; default: RAFT-large on the CPU.

    JSON section 'raft_check':
      'region': the region scored, 'cameras': the held-out cameras
      'per_pair': {frame_id: {'previous_frame', 'median_px', 'median_mm', 'n_pixels', 'n_opaque_region_pixels',
                              'per_camera': {camera_id: {'median_px', 'median_mm', 'n_pixels'}}}},
        keyed by the later frame of each pair; the medians pool the scored pixels of all cameras;
        n_opaque_region_pixels counts the near-opaque region pixels before motion edges are left out
      'summary': {'median_px', 'median_mm'}: the median over pairs of the per-pair medians, and
        'worst_pairs' (by mm) as in summarize()
      'scored_pixels': {'opacity_min', 'motion_edge_radius_px', 'region_weight_min'}
      'threshold_mm', 'pass': whether summary median_mm <= threshold_mm (False without any scored pair)
    """

    def __init__(self, region: TexelRegion, threshold_mm: float = 1.0, opacity_min: float = 0.99,
                 motion_edge_radius: int = 2, answer_key: Callable = None, flow_estimator: Callable = None):
        self.region = region
        self.threshold_mm = threshold_mm
        self.opacity_min = opacity_min
        self.motion_edge_radius = motion_edge_radius
        self.answer_key = answer_key
        self.flow_estimator = flow_estimator or raft_forward_flow
        self.previous = None
        self.cameras = []
        self.per_pair = {}

    def add_frame(self, ctx):
        if self.answer_key is None:
            renderer = ctx.runner.get_unwrapped_model().gs_renderer
            self.answer_key = lambda earlier, later, regions: render_answer_key(renderer, earlier, later, regions)
        current = MotionFrame.from_context(ctx)
        self.cameras = current.cameras
        if self.previous is not None:
            self.per_pair[current.frame_id] = self._score_pair(self.previous, current)
        self.previous = current

    def _score_pair(self, earlier, later):
        key = self.answer_key(earlier, later, self.region.texels[None].cpu())
        flow = self.flow_estimator(earlier.images, later.images)
        error_px = (flow - key.flow).norm(dim=1, keepdim=True)  # (V, 1, H, W)
        fx_px = earlier.fxfycxcy[:, 0] * earlier.width
        error_mm = error_px * key.depth_mm / fx_px[:, None, None, None]
        opaque_region = (key.alpha > self.opacity_min) & (key.regions[:, :1] >= REGION_WEIGHT_MIN)
        scored = opaque_region & ~motion_edges(key.flow, self.motion_edge_radius)
        per_camera = {}
        for v, camera in enumerate(earlier.cameras):
            px, mm = error_px[v][scored[v]], error_mm[v][scored[v]]
            per_camera[camera] = {'median_px': _median(px), 'median_mm': _median(mm), 'n_pixels': int(px.numel())}
        return {'previous_frame': earlier.frame_id, 'median_px': _median(error_px[scored]),
                'median_mm': _median(error_mm[scored]), 'n_pixels': int(scored.sum()),
                'n_opaque_region_pixels': int(opaque_region.sum()), 'per_camera': per_camera}

    def finish(self):
        def median_over_pairs(key):
            values = [p[key] for p in self.per_pair.values() if math.isfinite(p[key])]
            return _median(torch.tensor(values))

        summary = {'median_px': median_over_pairs('median_px'), 'median_mm': median_over_pairs('median_mm'),
                   'worst_pairs': summarize({f: p['median_mm'] for f, p in self.per_pair.items()},
                                            higher_is_better=False)['worst_frames']}
        return {'raft_check': {
            'region': self.region.name, 'cameras': self.cameras, 'per_pair': self.per_pair, 'summary': summary,
            'scored_pixels': {'opacity_min': self.opacity_min, 'motion_edge_radius_px': self.motion_edge_radius,
                              'region_weight_min': REGION_WEIGHT_MIN},
            'threshold_mm': self.threshold_mm,
            'pass': bool(summary['median_mm'] <= self.threshold_mm),
        }}
