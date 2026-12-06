"""The RAFT accuracy check in 3D (#64, spec #47): how accurately RAFT's flow on the 12 input cameras, triangulated per
texel as the sliding diagnostic's 3D view does it, measures MATCH's 3D motion.

MATCH's prediction is rendered from each frame's input cameras (with the frame's own head crop), so the true 3D
motion of every texel between two frames is known exactly: X_t - X_{t-s}, its drawn positions. RAFT runs on the
rendered views, and each texel's motion is triangulated from that flow exactly as the 3D view does it on the real
footage (sliding_3d.triangulate_pair): the same reliability mask, with the rendered opacity as the foreground; the same
depth visibility; the same outlier rejection and at least 3 agreeing cameras. The triangulated motion is scored
against the exact motion, in mm. This is the 3D counterpart of the RAFT accuracy check (flow_check.py): it says how
much of the 3D view's difference on real footage RAFT's own error would explain.

Unlike the 2D check, no pixel is dropped for being less than near-opaque (metric_util.flow_reliability_mask's alpha):
the real run has no rendered opacity to test, and the mask is kept the same in both runs so that their errors
compare. The rendered opacity is only the foreground (above 0.5), as the real foreground masks are.
"""
import math
from dataclasses import replace
from typing import Callable, NamedTuple

import torch

from match.sequence_eval.frame_pairs import LIPS, model_renderer, model_uv_mask, pair_fps, uv_smoothed
from match.sequence_eval.metrics import TexelRegion
from match.sequence_eval.sliding_3d import (TRIANGULATION, VISIBILITY, InputFrame, area_scores, summarize_area,
                                            triangulate_pair)
from match.utils import metric_util, scene_flow_util
from match.utils.math_util import MM_PER_WORLD_UNIT


class InputRender(NamedTuple):
    """MATCH's texels rendered from a frame's input cameras."""
    images: torch.Tensor  # (V, 3, H, W) on white, in [0, 1]
    alpha: torch.Tensor  # (V, 1, H, W) rendered opacity
    visible: torch.Tensor  # (V, L) bool, which cameras see each texel (depth visibility against this render)


def render_input_views(renderer, gaussians: dict, frame: InputFrame) -> InputRender:
    """Renders masked Gaussians (1, 1, C, L, 1) from the frame's input cameras at the size of its footage, with
    each texel's visibility as the 3D view gets it (scene_flow_util.render_with_visibility with VISIBILITY).
    Renders on the Gaussians' device and returns CPU tensors."""
    out, visible = scene_flow_util.render_with_visibility(renderer, gaussians, frame.cameras,
                                                          *frame.images.shape[-2:], **VISIBILITY)
    return InputRender(out['image'][0].float().clamp(0, 1).cpu(), out['alpha'][0].float().cpu(), visible)


class RaftAccuracyCheck3D:
    """RAFT's triangulated 3D motion against MATCH's exact 3D motion per face area, for pairs of source frames 1, 2,
    ... apart.

    For each pair (t - s, t) and each frame step s in frame_steps: both frames rendered from their own input cameras
    (`render`); RAFT's forward and backward flow on the rendered views; each texel's motion triangulated from the
    forward flow at X_{t-s} (sliding_3d.triangulate_pair with `triangulation`, the 3D view's), from the cameras that
    see it in the render and where its pixel passes the reliability mask (the rendered opacity as the foreground of
    both frames); and, for every texel with nonzero confidence (at least 3 agreeing cameras), the error
    |triangulated - (X_t - X_{t-s})| in mm. Skipping frames shows RAFT at lower frame rates (7.5, 3.75 and 2.5 fps
    for steps 1, 2, 3 of a 7.5 fps segment).

    areas: the face areas (TexelRegion).
    capture_fps: frame IDs per second, to give each frame step's frame rate.
    render: (gaussians: masked (1, 1, C, L, 1), frame: InputFrame) -> InputRender, the frame's texels rendered from
      its input cameras; default: render_input_views with the model's renderer (ctx.runner).
    flow_estimator: (first, second: (V, 3, H, W)) -> (V, 2, H, W) forward flow; default:
      metric_util.raft_pair_flow, RAFT-large on the CPU, where the frames are kept.
    triangulation: keyword arguments of triangulate_scene_flow (default sliding_3d.TRIANGULATION).
    chunk: texels triangulated at once (bounds the memory). device: where to triangulate.
    motion_smoothing: UV neighbourhood sizes n (odd); for each, the pair is also scored against MATCH's motion averaged
      over each texel's n x n UV neighbourhood within its face area (frame_pairs.uv_smoothed). RAFT's flow is smooth, so
      motion that differs from one texel to the next counts as error against the exact motion; against the smoothed
      motion it doesn't. uv_mask: the masked texels' UV cells (default: the run's model's).
      Each area's pair scores and summary then also have 'error_mm_smoothed_<n>' and 'removed_motion_mm_<n>' (the
      median size of what the smoothing took out of the exact motion).

    JSON section 'raft_check_3d':
      'units', 'cameras': the input cameras, 'areas': {area: n_texels}, 'lips', 'triangulation', 'visibility', 'mask'
      'steps': {frame_step: {
          'fps': the frame rate of its pairs,
          'per_pair': {frame_id: {'previous_frame', 'n_texels_triangulated',
                                  'areas': {area: {'n_texels': texels with nonzero confidence,
                                                   'triangulated_fraction': n_texels / the area's texels,
                                                   'visible_cameras', 'agreeing_cameras': means over the area's texels,
                                                   'error_mm', 'exact_motion_mm', 'triangulated_motion_mm',
                                                   'residual_px': medians over the triangulated texels,
                                                   'error_mm_weighted': confidence-weighted mean}}}},
            keyed by the later frame of each pair
          'summary': {area: {'error_mm', 'exact_motion_mm', 'triangulated_motion_mm', 'residual_px': medians over
                             pairs of the per-pair medians, 'agreeing_cameras', 'triangulated_fraction': means over
                             pairs, 'n_pairs', 'worst_pairs' (by error_mm)}}}}
    """

    PAIR_MEDIANS = ('error_mm', 'exact_motion_mm', 'triangulated_motion_mm', 'residual_px')

    def __init__(self, areas: list[TexelRegion], frame_steps=(1, 2, 3), capture_fps: float = 90,
                 render: Callable = None, flow_estimator: Callable = None, triangulation: dict = None,
                 chunk: int = 2 ** 18, device='cpu', motion_smoothing=(), uv_mask: torch.Tensor = None):
        self.areas = areas
        self.motion_smoothing = tuple(motion_smoothing)
        self.uv_mask = uv_mask
        self.pair_medians = self.PAIR_MEDIANS + tuple(name for n in self.motion_smoothing
                                                      for name in (f'error_mm_smoothed_{n}', f'removed_motion_mm_{n}'))
        self.texel_errors_smoothed = {n: {} for n in self.motion_smoothing}
        self.frame_steps = tuple(frame_steps)
        self.capture_fps = capture_fps
        self.render = render
        self.flow_estimator = flow_estimator or metric_util.raft_pair_flow
        self.triangulation = {**TRIANGULATION, **(triangulation or {})}
        self.chunk = chunk
        self.device = device
        self.window = []  # the last max(frame_steps) frames, rendered
        self.camera_ids = []
        self.per_pair = {s: {} for s in self.frame_steps}
        # pairs of consecutive frames: later frame ID -> (earlier frame ID, (L,) float16 error mm, nan where not
        # triangulated); float16 keeps a 40-frame run's in under 100 MB
        self.texel_errors = {}

    def add_frame(self, ctx):
        if self.render is None:
            renderer = model_renderer(ctx)
            self.render = lambda gaussians, frame: render_input_views(renderer, gaussians, frame)
        if self.motion_smoothing and self.uv_mask is None:
            self.uv_mask = model_uv_mask(ctx)
        frame = InputFrame.from_context(ctx)
        current = rendered_frame(frame, self.render(ctx.gaussians, frame))
        for s in self.frame_steps:
            if len(self.window) >= s:
                self.per_pair[s][current.frame_id] = self._score_pair(self.window[-s], current, s)
        self.window = (self.window + [current])[-max(self.frame_steps):]

    def _score_pair(self, earlier, later, step):
        pair = triangulate_pair(earlier, later, self.flow_estimator, self.triangulation, self.chunk, self.device)
        self.camera_ids = pair.camera_ids
        exact = later.xyz - earlier.xyz
        error_mm = torch.where(pair.triangulated, (pair.motion - exact).norm(dim=-1) * MM_PER_WORLD_UNIT, 0.0)
        if step == 1:
            self.texel_errors[later.frame_id] = (earlier.frame_id,
                                                 torch.where(pair.triangulated, error_mm, math.nan).half())
        per_texel = {'error_mm': error_mm, 'exact_motion_mm': exact.norm(dim=-1) * MM_PER_WORLD_UNIT,
                     'triangulated_motion_mm': pair.motion.norm(dim=-1) * MM_PER_WORLD_UNIT,
                     'residual_px': pair.residual_px}
        for n in self.motion_smoothing:
            smoothed = uv_smoothed(exact, self.uv_mask, n, [a.texels for a in self.areas])
            smoothed_error = torch.where(pair.triangulated,
                                         (pair.motion - smoothed).norm(dim=-1) * MM_PER_WORLD_UNIT, 0.0)
            per_texel[f'error_mm_smoothed_{n}'] = smoothed_error
            per_texel[f'removed_motion_mm_{n}'] = (exact - smoothed).norm(dim=-1) * MM_PER_WORLD_UNIT
            if step == 1:
                self.texel_errors_smoothed[n][later.frame_id] = (
                    earlier.frame_id, torch.where(pair.triangulated, smoothed_error, math.nan).half())
        return {'previous_frame': earlier.frame_id, 'n_texels_triangulated': int(pair.triangulated.sum()),
                'areas': {area.name: area_scores(area.texels.cpu(), pair, per_texel, weighted='error_mm')
                          for area in self.areas}}

    def texel_error(self, earlier: str, later: str, smoothing: int = None):
        """(L,) float32: each texel's 3D error in mm on the pair of consecutive frames (earlier, later frame ID), nan
        where it wasn't triangulated; None unless that pair was scored at frame step 1. With smoothing n, the error
        against the exact motion smoothed over n x n UV neighbourhoods (None unless n is in motion_smoothing). The
        3D view of the same run (Sliding3D's raft_error_3d) reads it to compare like with like."""
        errors = self.texel_errors if smoothing is None else self.texel_errors_smoothed.get(smoothing, {})
        previous, error = errors.get(later, (None, None))
        return error.float() if previous == earlier else None

    def _summary(self, per_pair):
        return {area.name: summarize_area({f: p['areas'][area.name] for f, p in per_pair.items()}, self.pair_medians,
                                          by='error_mm')
                for area in self.areas}

    def finish(self):
        steps = {str(s): {'fps': pair_fps(per_pair, self.capture_fps), 'per_pair': per_pair,
                          'summary': self._summary(per_pair)}
                 for s, per_pair in self.per_pair.items()}
        return {'raft_check_3d': {
            'units': "mm (3D error and motion); px (reprojection residual)",
            'cameras': self.camera_ids, 'areas': {a.name: int(a.texels.sum()) for a in self.areas}, 'lips': LIPS,
            'triangulation': self.triangulation, 'visibility': VISIBILITY,
            'mask': {**metric_util.RELIABILITY, 'foreground': "MATCH's rendered opacity in both frames"},
            'steps': steps,
        }}


def rendered_frame(frame: InputFrame, render: InputRender) -> InputFrame:
    """The frame with MATCH's render in place of its footage: the rendered views as its images, the rendered opacity
    as its foreground masks, and the render's visibility."""
    return replace(frame, images=render.images, masks=render.alpha, visible=render.visible)
