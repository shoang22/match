"""The RAFT accuracy check (stage 1 of spec #47): how accurately RAFT measures motion on MATCH's rendered faces.

MATCH's prediction is rendered from the held-out cameras, so its video's motion is known exactly: the answer key
is the true per-pixel motion of every visible texel between consecutive frames (render_motion in
match/models/gsplat_renderer/motion.py). RAFT runs on the rendered video and is scored against it, on skin, only on
near-opaque pixels away from motion edges, where the answer key is unambiguous. Errors are converted from pixels to
mm with the rendered depth: at depth z a pixel spans z / fx mm.
"""
from typing import Callable

import torch
import torch.nn.functional as tF

from match.sequence_eval.frame_pairs import (LIPS, MOTION_BIN_EDGES_PX, REGION_WEIGHT_MIN, MotionFrame, by_motion_size,
                                             median, model_renderer, model_uv_mask, motion_bin, pair_fps,
                                             render_answer_key, summarize_pairs, with_smoothed_motion)
from match.sequence_eval.metrics import TexelRegion
from match.utils import metric_util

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


def _scores(error_px, error_mm, scored, cameras):
    """Medians of the scored pixels' errors, pooled over the cameras and per camera."""
    per_camera = {camera: {'median_px': median(error_px[v][scored[v]]), 'median_mm': median(error_mm[v][scored[v]]),
                           'n_pixels': int(scored[v].sum())}
                  for v, camera in enumerate(cameras)}
    return {'median_px': median(error_px[scored]), 'median_mm': median(error_mm[scored]),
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
    motion_smoothing: UV neighbourhood sizes n (odd); for each, pairs at frame step 1 are also scored on the gate mask against MATCH's motion averaged
      over each texel's n x n UV neighbourhood within its face area (frame_pairs.uv_smoothed). RAFT's flow is smooth, so
      motion that differs from one texel to the next counts as error against the exact motion; against the smoothed
      motion it doesn't. uv_mask: the masked texels' UV cells (default: the run's model's).
      Per pair at step 1: 'smoothed': {n: {area: scores}}; per step: 'smoothed_summary': {n: {area: summary}};
      in the gate: 'smoothed': {n: median_mm on the gate area}.
    gate_area: the area whose median at frame step 1 decides pass or fail.
    capture_fps: frame IDs per second, to give each frame step's frame rate.
    answer_key: (earlier, later: MotionFrame, regions (R, L) bool) -> AnswerKey; default: render_answer_key with
      the model's renderer (ctx.runner). Called for each pair both ways round: the backward key gives visibility.
    flow_estimator: (first, second: (V, 3, H, W)) -> (V, 2, H, W) forward flow; default:
      metric_util.raft_pair_flow, RAFT-large on the CPU, where the frames are kept.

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
                 flow_estimator: Callable = None, motion_smoothing=(), uv_mask: torch.Tensor = None):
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
        self.flow_estimator = flow_estimator or metric_util.raft_pair_flow
        self.motion_smoothing = tuple(motion_smoothing)
        self.uv_mask = uv_mask
        self.window = []  # the last max(frame_steps) frames
        self.camera_ids = []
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
            renderer = model_renderer(ctx)
            self.answer_key = lambda earlier, later, regions: render_answer_key(renderer, earlier, later, regions)
        if self.motion_smoothing and self.uv_mask is None:
            self.uv_mask = model_uv_mask(ctx)
        current = MotionFrame.from_context(ctx)
        self.camera_ids = current.camera_ids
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
        error_mm = error_px * key.depth_mm / earlier.fx_px[:, None, None, None]
        opaque = key.alpha > self.opacity_min
        # The forward-backward test runs on the later frame's grid; with the keys swapped it runs on the earlier's.
        visible = metric_util.forward_backward_consistent(backward.flow, key.flow)
        masks = {'near_opaque': opaque,
                 'motion_edges': opaque & ~motion_edges(key.flow, self.motion_edge_radius),
                 'exact_key': opaque & visible & ~flow_jumps(key.flow, self.jump_px, self.motion_edge_radius)}
        in_area = {a.name: key.regions[:, i:i + 1] >= REGION_WEIGHT_MIN for i, a in enumerate(self.areas)}
        bins = motion_bin(key.flow)
        for area, pixels in in_area.items():
            opaque_bins = torch.bincount(bins[opaque & pixels], minlength=len(MOTION_BIN_EDGES_PX))
            self.opaque_per_bin[step, area] = self.opaque_per_bin.get((step, area), 0) + opaque_bins
            for name, mask in masks.items():
                scored = mask & pixels
                # float16 keeps the pooled errors of a 40-frame run in a few hundred MB
                self.pooled.setdefault((step, name, area), []).append(
                    (bins[scored].to(torch.int8), error_px[scored].half(), error_mm[scored].half()))
        smoothed = {}
        for n in (self.motion_smoothing if step == 1 else ()):
            smoothed_later = with_smoothed_motion(earlier, later, self.uv_mask, n, [a.texels for a in self.areas])
            smoothed_px = (flow - self.answer_key(earlier, smoothed_later, regions).flow).norm(dim=1, keepdim=True)
            smoothed_mm = smoothed_px * key.depth_mm / earlier.fx_px[:, None, None, None]
            smoothed[str(n)] = {area: _scores(smoothed_px, smoothed_mm, masks[self.GATE_MASK] & pixels,
                                              earlier.camera_ids) for area, pixels in in_area.items()}
        return {
            'previous_frame': earlier.frame_id,
            'smoothed': smoothed,
            'n_opaque': {area: int((opaque & pixels).sum()) for area, pixels in in_area.items()},
            'masks': {name: {area: _scores(error_px, error_mm, mask & pixels, earlier.camera_ids)
                             for area, pixels in in_area.items()}
                      for name, mask in masks.items()},
        }

    def _summary(self, per_pair):
        return {name: {area.name: summarize_pairs({f: p['masks'][name][area.name] for f, p in per_pair.items()},
                                                  ('median_px', 'median_mm'), by='median_mm')
                       for area in self.areas}
                for name in self.masks}

    def _motion_size(self, step):
        breakdown = {}
        for name in self.masks:
            breakdown[name] = {}
            for area in self.areas:
                bins = by_motion_size(self.pooled.get((step, name, area.name), []), ('median_px', 'median_mm'))
                opaque = self.opaque_per_bin.get((step, area.name), torch.zeros(len(bins), dtype=torch.long))
                breakdown[name][area.name] = [dict(b, n_opaque=int(opaque[i])) for i, b in enumerate(bins)]
        return breakdown

    def gate(self) -> dict:
        """The gate's number over the pairs so far: {'area', 'frame_step', 'mask', 'median_px', 'median_mm',
        'threshold_mm'}, RAFT's median error on the gate area at frame step 1 under GATE_MASK. The sliding diagnostic
        of the same run reads it as RAFT's measured error (its go condition's noise floor)."""
        gated = self._summary(self.per_pair[1])[self.GATE_MASK][self.gate_area]
        smoothed = self._smoothed_summary(self.per_pair[1])
        return {'area': self.gate_area, 'frame_step': 1, 'mask': self.GATE_MASK, 'median_px': gated['median_px'],
                'median_mm': gated['median_mm'], 'threshold_mm': self.threshold_mm,
                'smoothed': {n: areas[self.gate_area]['median_mm'] for n, areas in smoothed.items()}}

    def _smoothed_summary(self, per_pair):
        """{n: {area: summary}} of the pairs' errors against the motion smoothed over n x n UV neighbourhoods."""
        return {str(n): {area.name: summarize_pairs({f: p['smoothed'][str(n)][area.name] for f, p in per_pair.items()
                                                     if str(n) in p['smoothed']},
                                                    ('median_px', 'median_mm'), by='median_mm')
                         for area in self.areas}
                for n in self.motion_smoothing}

    def finish(self):
        steps = {str(s): {'fps': pair_fps(per_pair, self.capture_fps), 'per_pair': per_pair,
                          'summary': self._summary(per_pair),
                          'smoothed_summary': self._smoothed_summary(per_pair) if s == 1 else {},
                          'motion_size': self._motion_size(s)}
                 for s, per_pair in self.per_pair.items()}
        gate = self.gate()
        return {'raft_check': {
            'areas': {a.name: int(a.texels.sum()) for a in self.areas}, 'lips': LIPS, 'cameras': self.camera_ids,
            'masks': self.masks, 'steps': steps, 'gate': gate,
            'pass': bool(gate['median_mm'] <= self.threshold_mm),
        }}
