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
# Edges of the bins of the true motion's size, in px; the last bin is open.
MOTION_BIN_EDGES_PX = (0, 1, 2, 4, 8, 16)


@dataclass
class MotionFrame:
    """What a pair-wise motion score keeps of one source frame (on the CPU) until the next frame arrives."""
    frame_id: str
    gaussians: dict  # masked Gaussians (1, 1, C, L, 1), RENDERED_KEYS only
    cameras: list  # held-out camera IDs, in config order
    C2W: torch.Tensor  # (V, 4, 4)
    fxfycxcy: torch.Tensor  # (V, 4), normalised by the crop's W, H
    images: torch.Tensor  # (V, 3, H, W) MATCH's render on white, in [0, 1]
    real: torch.Tensor = None  # (V, 3, H, W) the real footage, background as captured (None if the context has none)
    masks: torch.Tensor = None  # (V, 1, H, W) the real foreground masks in [0, 1] (None if the context has none)

    @classmethod
    def from_context(cls, ctx: FrameContext):
        views = list(ctx.heldout.values())

        def stacked(images):
            return None if any(x is None for x in images) else torch.stack(images).detach().float().cpu()

        return cls(
            frame_id=ctx.frame_id,
            gaussians={k: v.detach().cpu() for k, v in ctx.gaussians.items() if k in RENDERED_KEYS},
            cameras=list(ctx.heldout),
            C2W=torch.stack([v.C2W for v in views]).detach().float().cpu(),
            fxfycxcy=torch.stack([v.fxfycxcy for v in views]).detach().float().cpu(),
            images=torch.stack([v.pred for v in views]).detach().float().cpu(),
            real=stacked([v.real for v in views]),
            masks=stacked([v.mask for v in views]),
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


def _grow(mask, radius):
    """(V, 1, H, W) bool: pixels within `radius` px (Chebyshev) of a True pixel of mask."""
    return tF.max_pool2d(mask.float(), 2 * radius + 1, stride=1, padding=radius) > 0


def motion_edges(flow, radius):
    """(V, 1, H, W) bool: pixels within `radius` px of a motion boundary of flow (V, 2, H, W) by Ruder et al.'s test."""
    # The boundary test flags only the pixel before a jump; grow it to both sides.
    return _grow(metric_util.motion_boundary(flow), radius)


def flow_jumps(flow, jump_px, radius):
    """(V, 1, H, W) bool: pixels within `radius` px of a jump of flow (V, 2, H, W): the flow differs from its right or
    lower neighbour's by more than jump_px (the norm of the forward differences, as in Ruder et al.'s test)."""
    dx = torch.diff(flow, dim=-1, append=flow[..., -1:])
    dy = torch.diff(flow, dim=-2, append=flow[..., -1:, :])
    return _grow((dx.pow(2) + dy.pow(2)).sum(1, keepdim=True) > jump_px ** 2, radius)


def _median(x):
    """The median (the mean of the middle two for an even count), nan for no values."""
    return float(x.float().quantile(0.5)) if x.numel() else math.nan


# Where the lips are: the face areas come from the template's vertex groups, and the lips are not their own group.
LIPS = ("The lips are in 'skin' (vertex group fitting_region_skin). The template's 'mouth' vertex group is only the "
        "inner lip line and the faces spanning the mouth opening, so 'mouth' scores what shows between the lips.")


def _scores(error_px, error_mm, scored, cameras):
    """Medians of the scored pixels' errors, pooled over the cameras and per camera."""
    per_camera = {camera: {'median_px': _median(error_px[v][scored[v]]), 'median_mm': _median(error_mm[v][scored[v]]),
                           'n_pixels': int(scored[v].sum())}
                  for v, camera in enumerate(cameras)}
    return {'median_px': _median(error_px[scored]), 'median_mm': _median(error_mm[scored]),
            'n_pixels': int(scored.sum()), 'per_camera': per_camera}


class RaftAccuracyCheck:
    """RAFT's end-point error against the answer key per face area, for pairs of source frames 1, 2, ... apart.

    For each pair (t - s, t), each frame step s in frame_steps, and each held-out camera, RAFT's forward flow on
    MATCH's rendered video (white background) is compared with the answer key. Skipping frames this way shows RAFT
    at lower frame rates (7.5, 3.75 and 2.5 fps for steps 1, 2, 3 of a 7.5 fps segment). A pixel is scored where the
    answer key is unambiguous, by each of the masks, all of which keep only near-opaque pixels (rendered opacity
    above opacity_min, so texels don't blend with the background):
      - 'near_opaque': nothing more;
      - 'motion_edges': more than motion_edge_radius px from a motion boundary of the answer key by Ruder et al.'s
        test (metric_util.motion_boundary), the test the sliding diagnostic uses on RAFT's own flow; it is tuned
        for noisy estimated flow, and on MATCH's renders it flags most skin with sub-pixel motion (see below);
      - 'exact_key' (the gate's): the texel is visible in the later frame, i.e. the exact forward and backward keys
        pass the forward-backward test (metric_util.forward_backward_consistent, Sundaram et al.; it also fails
        texels that leave the image), and it is more than motion_edge_radius px from a jump of the answer key
        larger than jump_px per px, where texels at different depths blend and RAFT blurs the jump.
    A pixel belongs to a face area when most of its blending weight is on the area's texels. Per pixel, the
    end-point error |flow - answer| in px is converted to mm with the rendered depth z: px * z / fx.

    Why the gate does not use Ruder's test: the answer key is exact, but MATCH's neighbouring texels don't move
    exactly alike, so on TCE049's skin it varies by about 0.1 px from pixel to pixel (median). Ruder's test flags a
    flow gradient above sqrt(0.01 |flow|^2 + 0.002) px per px, 0.045 at rest, so it flags almost every pixel with
    sub-pixel motion and keeps mostly the fast-moving ones: about a fifth of the skin, not chosen for being
    unambiguous. A real motion edge in the exact key is a jump far above that pixel-to-pixel variation.

    areas: the face areas (TexelRegion), rendered as one channel each in the answer key's render.
    gate_area: the area whose median at frame step 1 decides pass or fail.
    capture_fps: frame IDs per second, to give each frame step's frame rate.
    answer_key: (earlier, later: MotionFrame, regions (R, L) bool) -> AnswerKey; default: render_answer_key with
      the model's renderer (ctx.runner). Called for each pair both ways round: the backward key gives visibility.
    flow_estimator: (first, second: (V, 3, H, W)) -> (V, 2, H, W) forward flow; default: RAFT-large on the CPU.

    JSON section 'raft_check':
      'areas': {area: n_texels}, 'lips': which area the lips are in, 'cameras': the held-out cameras
      'masks': {mask: its parameters}, each also with 'opacity_min' and 'region_weight_min'
      'steps': {frame_step: {
          'fps': the frame rate of its pairs,
          'per_pair': {frame_id: {'previous_frame', 'n_opaque': {area: near-opaque pixels before the masks},
                                  'masks': {mask: {area: {'median_px', 'median_mm', 'n_pixels',
                                                          'per_camera': {camera_id: {...}}}}}}},
            keyed by the later frame of each pair; the medians pool the scored pixels of all cameras
          'summary': {mask: {area: {'median_px', 'median_mm': the median over pairs of the per-pair medians,
                                    'n_pairs', 'worst_pairs' (by mm) as in summarize()}}},
          'motion_size': {mask: {area: [{'min_px', 'max_px' (None for the open last bin), 'median_px', 'median_mm',
                                         'n_pixels', 'n_opaque'}]}}: by the size of the true motion |answer| in
            px (MOTION_BIN_EDGES_PX), the medians of the scored pixels pooled over all pairs, the scored pixels, and
            the near-opaque pixels of the area before the masks}}
      'gate': {'area', 'frame_step', 'mask', 'median_px', 'median_mm', 'threshold_mm'}
      'pass': whether the gate's median_mm <= threshold_mm (False without any scored pair)
    """

    GATE_MASK = 'exact_key'

    def __init__(self, areas: list[TexelRegion], gate_area: str = 'skin', frame_steps=(1, 2, 3),
                 capture_fps: float = 90, threshold_mm: float = 1.0, opacity_min: float = 0.99,
                 motion_edge_radius: int = 2, jump_px: float = 1.0, answer_key: Callable = None,
                 flow_estimator: Callable = None):
        if gate_area not in [a.name for a in areas]:
            raise ValueError(f'The gate area {gate_area!r} is not one of the areas {[a.name for a in areas]}')
        if 1 not in frame_steps:
            raise ValueError(f'The gate scores frame step 1, which frame_steps {frame_steps} leaves out')
        self.areas = areas
        self.gate_area = gate_area
        self.frame_steps = tuple(frame_steps)
        self.capture_fps = capture_fps
        self.threshold_mm = threshold_mm
        self.opacity_min = opacity_min
        self.motion_edge_radius = motion_edge_radius
        self.jump_px = jump_px
        self.answer_key = answer_key
        self.flow_estimator = flow_estimator or raft_forward_flow
        self.window = []  # the last max(frame_steps) frames
        self.cameras = []
        self.per_pair = {s: {} for s in self.frame_steps}
        # (step, mask, area) -> the scored pixels' (motion bin, error px, error mm), one entry per pair
        self.pooled = {}
        # (step, area) -> near-opaque pixels per motion bin
        self.opaque_per_bin = {}

    @property
    def masks(self):
        common = {'opacity_min': self.opacity_min, 'region_weight_min': REGION_WEIGHT_MIN}
        return {'near_opaque': common,
                'motion_edges': {'motion_edge_radius_px': self.motion_edge_radius, **common},
                'exact_key': {'motion_edge_radius_px': self.motion_edge_radius, 'jump_px_per_px': self.jump_px,
                              'visible_in_later_frame': 'forward-backward test of the exact keys', **common}}

    def add_frame(self, ctx):
        if self.answer_key is None:
            renderer = ctx.runner.get_unwrapped_model().gs_renderer
            self.answer_key = lambda earlier, later, regions: render_answer_key(renderer, earlier, later, regions)
        current = MotionFrame.from_context(ctx)
        self.cameras = current.cameras
        for s in self.frame_steps:
            if len(self.window) >= s:
                self.per_pair[s][current.frame_id] = self._score_pair(self.window[-s], current, s)
        self.window = (self.window + [current])[-max(self.frame_steps):]

    def _score_pair(self, earlier, later, step):
        regions = torch.stack([a.texels.cpu() for a in self.areas])
        key = self.answer_key(earlier, later, regions)
        backward = self.answer_key(later, earlier, regions)
        flow = self.flow_estimator(earlier.images, later.images)
        error_px = (flow - key.flow).norm(dim=1, keepdim=True)  # (V, 1, H, W)
        fx_px = earlier.fxfycxcy[:, 0] * earlier.width
        error_mm = error_px * key.depth_mm / fx_px[:, None, None, None]
        opaque = key.alpha > self.opacity_min
        # The forward-backward test runs on the later frame's grid; with the keys swapped it runs on the earlier's.
        visible = metric_util.forward_backward_consistent(backward.flow, key.flow)
        masks = {'near_opaque': opaque,
                 'motion_edges': opaque & ~motion_edges(key.flow, self.motion_edge_radius),
                 'exact_key': opaque & visible & ~flow_jumps(key.flow, self.jump_px, self.motion_edge_radius)}
        in_area = {a.name: key.regions[:, i:i + 1] >= REGION_WEIGHT_MIN for i, a in enumerate(self.areas)}
        motion_bin = torch.bucketize(key.flow.norm(dim=1, keepdim=True),
                                     torch.tensor(MOTION_BIN_EDGES_PX[1:], dtype=key.flow.dtype), right=True)
        n_bins = len(MOTION_BIN_EDGES_PX)
        for area, pixels in in_area.items():
            opaque_bins = torch.bincount(motion_bin[opaque & pixels], minlength=n_bins)
            self.opaque_per_bin[step, area] = self.opaque_per_bin.get((step, area), 0) + opaque_bins
            for name, mask in masks.items():
                scored = mask & pixels
                # float16 keeps the pooled errors of a 40-frame run in a few hundred MB
                self.pooled.setdefault((step, name, area), []).append(
                    (motion_bin[scored].to(torch.int8), error_px[scored].half(), error_mm[scored].half()))
        return {
            'previous_frame': earlier.frame_id,
            'n_opaque': {area: int((opaque & pixels).sum()) for area, pixels in in_area.items()},
            'masks': {name: {area: _scores(error_px, error_mm, mask & pixels, earlier.cameras)
                             for area, pixels in in_area.items()}
                      for name, mask in masks.items()},
        }

    def _fps(self, per_pair):
        """The frame rate of the pairs, from the frame IDs' median gap; None for non-numeric IDs or no pairs."""
        try:
            gaps = [int(later) - int(p['previous_frame']) for later, p in per_pair.items()]
        except ValueError:
            return None
        return self.capture_fps / _median(torch.tensor(gaps, dtype=torch.float64)) if gaps else None

    def _summary(self, per_pair):
        summary = {}
        for name in self.masks:
            summary[name] = {}
            for area in self.areas:
                pairs = {f: p['masks'][name][area.name] for f, p in per_pair.items()}

                def median_over_pairs(key):
                    return _median(torch.tensor([s[key] for s in pairs.values() if math.isfinite(s[key])]))

                summary[name][area.name] = {
                    'median_px': median_over_pairs('median_px'), 'median_mm': median_over_pairs('median_mm'),
                    'n_pairs': sum(math.isfinite(s['median_mm']) for s in pairs.values()),
                    'worst_pairs': summarize({f: s['median_mm'] for f, s in pairs.items()},
                                             higher_is_better=False)['worst_frames']}
        return summary

    def _motion_size(self, step):
        edges = list(MOTION_BIN_EDGES_PX) + [None]
        breakdown = {}
        for name in self.masks:
            breakdown[name] = {}
            for area in self.areas:
                pooled = self.pooled.get((step, name, area.name), [])
                bins, px, mm = (torch.cat(column) for column in zip(*pooled)) if pooled else (torch.zeros(0),) * 3
                opaque = self.opaque_per_bin.get((step, area.name), torch.zeros(len(edges) - 1, dtype=torch.long))
                breakdown[name][area.name] = [
                    {'min_px': edges[b], 'max_px': edges[b + 1], 'median_px': _median(px[bins == b]),
                     'median_mm': _median(mm[bins == b]), 'n_pixels': int((bins == b).sum()),
                     'n_opaque': int(opaque[b])}
                    for b in range(len(edges) - 1)]
        return breakdown

    def gate(self) -> dict:
        """The gate's number over the pairs so far: {'area', 'frame_step', 'mask', 'median_px', 'median_mm',
        'threshold_mm'}, RAFT's median error on the gate area at frame step 1 under GATE_MASK. The sliding diagnostic
        of the same run reads it as RAFT's measured error (its go condition's noise floor)."""
        gated = self._summary(self.per_pair[1])[self.GATE_MASK][self.gate_area]
        return {'area': self.gate_area, 'frame_step': 1, 'mask': self.GATE_MASK, 'median_px': gated['median_px'],
                'median_mm': gated['median_mm'], 'threshold_mm': self.threshold_mm}

    def finish(self):
        steps = {str(s): {'fps': self._fps(per_pair), 'per_pair': per_pair, 'summary': self._summary(per_pair),
                          'motion_size': self._motion_size(s)}
                 for s, per_pair in self.per_pair.items()}
        gate = self.gate()
        return {'raft_check': {
            'areas': {a.name: int(a.texels.sum()) for a in self.areas}, 'lips': LIPS, 'cameras': self.cameras,
            'masks': self.masks, 'steps': steps, 'gate': gate,
            'pass': bool(gate['median_mm'] <= self.threshold_mm),
        }}
