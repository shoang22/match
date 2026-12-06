"""The sliding diagnostic (stage 2 of spec #47): how far pretrained MATCH's texels move unlike the skin they are on.

For each pair of consecutive source frames and each held-out camera, MATCH's rendered motion (each pixel's texel
motion from the earlier frame to the later one, render_answer_key in frame_pairs.py, the RAFT accuracy check's answer
key) is compared with RAFT's optical flow on the real footage, as end-point error. RAFT's own error from the
forward-backward round trip is reported next to it as the round-trip floor, one estimate of RAFT's noise floor
(GLOSSARY.md): end-point error near that floor is flow noise, not sliding. Only pixels where the flow is reliable are
scored (metric_util.flow_reliability_mask). Each pixel's error is credited back to the texels that drew it, weighted
by their blending weights, which gives a sliding per texel and one average per face area.
"""
import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from match.sequence_eval.frame_pairs import (LIPS, REGION_WEIGHT_MIN, MotionFrame, by_motion_size, median,
                                             model_renderer, model_uv_mask, motion_bin, n_texels, render_answer_key,
                                             summarize_pairs, with_smoothed_motion, write_texel_arrays)
from match.sequence_eval.metrics import TexelRegion
from match.sequence_eval.uv_maps import write_uv_heatmaps
from match.utils import metric_util

TEXELS_FILE = 'sliding_texels.npz'
HEATMAP_FILE = 'sliding_heatmap.png'
RATIO_PANEL = 'Accumulated drift / random walk of the same steps\n(about 1: noise; up to sqrt(n_pairs): steady creep)'
DRIFT_METRIC = ("Accumulated drift is our own metric, not one from the literature: per texel and held-out camera, the "
                "sum over the clip's pairs of the texel's signed difference between MATCH's rendered motion and RAFT's "
                "forward flow (mm), so steady creep smaller than per-pair noise adds up. drift_mm is the credit-weighted "
                "mean over the area's texels of each texel's drift size; random_walk_mm is what a random walk of the "
                "same per-pair steps would reach on average, so drift_over_random_walk is about 1 for noise and up to "
                "sqrt(n_pairs) for steady creep.")
GO_AREA = 'skin'
GO_FACTOR = 1.5
GO_CONDITION = (f"Go (build the training losses) if the {GO_AREA} end-point error is at least {GO_FACTOR}x RAFT's noise "
                "floor, or if the heatmap shows a clear hotspot of sliding (spec #47, stage 2).")
NOISE_FLOORS = {
    'round_trip': "The round-trip floor: RAFT's forward-backward round-trip error on the real footage. A lower bound: "
                  "an error the two directions share (e.g. both too short) doesn't show.",
    'raft_accuracy_check': "RAFT's error against the exact motion on MATCH's rendered video of the same frames and "
                           "held-out cameras: the RAFT accuracy check's gate number (raft_check.gate, stage 1).",
}
LIKE_FOR_LIKE = ("Not like for like: the end-point error is scored on the pixels metric_util.flow_reliability_mask keeps "
                 "on the real footage, whose motion-boundary test (Ruder et al.) keeps mostly fast-moving skin, and "
                 "RAFT's measured error on the RAFT check's 'exact_key' pixels, which keep the skin whatever its speed, "
                 "most of it slow. RAFT's error grows with motion, so the ratio leans towards go; 'motion_size' in both "
                 "sections compares them by motion size.")
VERDICT_REASON = {
    'raft_accuracy_check': "RAFT's error measured against the exact motion is the error the end-point error actually "
                           "contains; the round trip hides the part of it both directions share, so on its own it "
                           "would read flow noise as sliding.",
    'round_trip': "The RAFT accuracy check didn't run with this evaluation, so only the round-trip floor is known; it "
                  "is a lower bound, so a go on it alone is optimistic.",
}


def credit_to_texels(renderer, frame: MotionFrame, values: torch.Tensor, device='cuda') -> torch.Tensor:
    """(L, K): each texel's share of per-pixel values (V, K, H, W) on frame's held-out cameras,
    sum over cameras v and pixels p of w_i(p) * values[v, k, p], where w_i(p) is texel i's blending weight at p.

    The transpose of rendering: K zero channels are rendered per texel and the gradient of
    sum_p alpha(p) values(p) features(p) with respect to them is taken (the renderer divides the features by alpha,
    so d features(p) / d c_i = w_i(p) / alpha(p)).
    """
    gaussians = {k: v.to(device) for k, v in frame.gaussians.items()}
    n_texels = gaussians['xyz'].shape[-2]
    channels = torch.zeros(1, 1, values.shape[1], n_texels, 1, device=device, requires_grad=True)
    with torch.enable_grad():
        out = renderer.render(gaussians, *frame.batched_cameras(device), frame.height, frame.width,
                              features=channels)
        weighted = out['features'][0].float() * (out['alpha'][0].detach().float() * values.to(device).float())
        (grad,) = torch.autograd.grad(weighted.sum(), channels)
    return grad[0, 0, :, :, 0].T.cpu()


class SlidingDiagnostic:
    """End-point error between MATCH's rendered motion and RAFT on the real footage, per pair, face area and texel.

    For each pair of consecutive frames (t-1, t) and each held-out camera, on frame t-1's pixels:
      - end-point error: |MATCH's motion - RAFT's forward flow| in px; mm with MATCH's rendered depth z: px * z / fx;
      - round-trip floor: RAFT's round-trip error |forward(p) + backward(p + forward(p))|
        (metric_util.round_trip_error),
        in px and mm likewise. It is the sum of two flows' errors, so for independent errors in the two directions it
        is about sqrt(2) times one flow's error, and an error both directions share (e.g. both too short) doesn't
        show. The forward-backward test of the reliability mask caps it (at about 0.7 px for small motion), so
        'round_trip_floor_unchecked_*' also gives it on the pixels that pass every other part of the mask.
        It is a lower bound: on TCE049's skin it is 0.11 px, while the RAFT accuracy check (flow_check.py) measured
        RAFT's error on MATCH's rendered video of the same segment at 0.75 px.
    Scored pixels pass metric_util.flow_reliability_mask: RAFT's forward-backward test, not on a motion boundary of
    RAFT's forward flow, foreground in the real mask at t-1 and landing on foreground at t, and MATCH's rendered
    opacity above opacity_min. A pixel belongs to a face area when most of its blending weight is on the area's
    texels (REGION_WEIGHT_MIN).

    Per texel, each scored pixel's error is credited to the texels that drew it with their blending weights:
    texel i's sliding is sum_p w_i(p) error(p) / sum_p w_i(p) over the scored pixels of all cameras (and, pooled,
    of all pairs). A face area's texel average is sum over its texels of w_i(p) error(p) over the sum of w_i(p): the
    credit-weighted mean, so a texel only barely showing behind another counts for little.

    areas: the face areas (TexelRegion), rendered as one channel each.
    motion: (earlier, later: MotionFrame, regions (R, L) bool) -> AnswerKey, MATCH's rendered motion; default:
      render_answer_key with the model's renderer (ctx.runner).
    credit: (frame: MotionFrame, values (V, K, H, W)) -> (L, K), credit_to_texels; default: with the model's renderer.
    flow_estimator: (first, second: (V, 3, H, W)) -> (V, 2, H, W) forward flow; default:
      metric_util.raft_pair_flow, RAFT-large on the CPU, where the frames are kept.
    out_dir: if set, finish() writes the per-texel sliding and drift there (TEXELS_FILE, see texel_sliding() and
      texel_drift(), with the UV grid's mask 'uv_mask') and their UV heatmap (HEATMAP_FILE).
    uv_mask: (uv_res, uv_res) bool, the texels' cells of the UV grid (MatchModel.uv_grid_mask[..., 0]); default: the
      model's (ctx.runner), when out_dir is set.
    raft_error: () -> {'median_mm', 'median_px'}, RAFT's own error measured against the exact motion by the RAFT
      accuracy check of the same run (RaftAccuracyCheck.gate), the noise floor the go condition is judged against;
      None if the check doesn't run, and the go condition falls back on the round-trip floor.
    heatmap_neighbourhood, heatmap_min_weight: the heatmap shows, at each texel, the credit-weighted mean over the
      heatmap_neighbourhood x heatmap_neighbourhood texels around it in the UV grid (a held-out pixel covers several
      texels of the 1024 x 1024 grid, so single texels are noisy and many get no credit), and no data where those
      texels were credited with less blending weight than heatmap_min_weight over the whole run (in pixels).
    clear_hotspot, hotspot_judgement: the hotspot half of the go condition, a researcher's judgement of the heatmap
      (and the 3D view's maps), not computed: whether they show a clear hotspot of sliding (None: not judged yet),
      and who judged it and where it is recorded. Set them to record a judgement made on an earlier run.

    Accumulated drift (our own metric, not one from the literature; texel_drift()): per texel and camera, the sum
    over pairs of its credit-weighted signed difference between MATCH's motion and RAFT's flow, so steady creep
    smaller than per-pair noise adds up while noise that changes sign cancels.

    JSON section 'sliding':
      'units', 'cameras', 'areas': {area: n_texels}, 'lips', 'mask': the reliability mask's thresholds
      'per_pair': {frame_id: {'previous_frame',
                              'n_pixels_kept': {mask part | 'all': pixels passing it, all cameras},
                              'areas': {area: {'epe_px', 'epe_mm', 'round_trip_floor_px', 'round_trip_floor_mm':
                                               medians of the scored pixels of all cameras,
                                               'round_trip_floor_unchecked_px', 'round_trip_floor_unchecked_mm',
                                               'n_pixels': scored, 'n_opaque': near-opaque before the mask,
                                               'texel_epe_mm', 'texel_round_trip_floor_mm': credit-weighted means}}}}
        keyed by the later frame of each pair
      'summary': {area: {'epe_px', 'epe_mm', 'round_trip_floor_px', 'round_trip_floor_mm',
                         'round_trip_floor_unchecked_px', 'round_trip_floor_unchecked_mm': medians over pairs of the
                         per-pair medians,
                         'epe_over_round_trip_floor': epe_mm / round_trip_floor_mm,
                         'texel_epe_mm', 'texel_round_trip_floor_mm': credit-weighted means over all pairs,
                         'n_texels_scored': texels with any credit, 'n_pairs', 'worst_pairs' (by epe_mm)}}
      'drift': {'metric': DRIFT_METRIC, which says it is our own,
                'summary': {area: {'drift_mm', 'random_walk_mm': credit-weighted means over the area's texels of
                                   texel_drift()'s 'drift_size_mm' and 'random_walk_mm', 'drift_over_random_walk',
                                   'n_texels': texels with any credit}}}
      'motion_size': {'binned_by', 'areas': {area: [{'min_px', 'max_px' (None for the open last bin), 'epe_px',
                                                    'epe_mm', 'round_trip_floor_px', 'round_trip_floor_mm',
                                                    'n_pixels'}]}}:
        by the size of RAFT's forward flow (MOTION_BIN_EDGES_PX), medians of the scored pixels pooled over all pairs
      'texels_file', 'heatmap_file': TEXELS_FILE and HEATMAP_FILE in out_dir, or None
      'go_condition': {'condition': GO_CONDITION, 'area': GO_AREA, 'factor': GO_FACTOR,
                       'epe_mm': the area's summary epe_mm,
                       'noise_floors': {'round_trip', 'raft_accuracy_check' (None without raft_error):
                                        {'noise_floor_mm', 'noise_floor_px', 'epe_over_noise_floor',
                                         'met': epe_over_noise_floor >= factor, 'what'}},
                       'verdict_uses': the noise floor the verdict is judged against ('raft_accuracy_check' when it
                                       ran, else 'round_trip'), 'reason',
                       'caveat': LIKE_FOR_LIKE when judged against the RAFT accuracy check's error, else None,
                       'error_condition_met',
                       'hotspot': {'clear_hotspot', 'judgement': clear_hotspot and hotspot_judgement as given,
                                   'heatmap_file', 'note'},
                       'go': True if error_condition_met, else clear_hotspot: True or False once a researcher has
                             judged the heatmap, None until then}
    """

    # the per-pixel scores pooled over pairs for the motion-size breakdown, and all of them
    POOLED_SCORES = ('epe_px', 'epe_mm', 'round_trip_floor_px', 'round_trip_floor_mm')
    PIXEL_SCORES = POOLED_SCORES + ('round_trip_floor_unchecked_px', 'round_trip_floor_unchecked_mm')
    # The channels credited to the texels per pair: the texel sums (blending weight, then the weighted end-point
    # error and round-trip floor in mm; WEIGHT is the first), then _per_camera_differences' channels for the drift.
    TEXEL_SUMS = slice(0, 3)
    WEIGHT = 0
    DRIFT_CHANNELS = slice(3, None)

    def __init__(self, areas: list[TexelRegion], opacity_min: float = metric_util.RELIABILITY['opacity_min'],
                 motion: Callable = None, credit: Callable = None, flow_estimator: Callable = None,
                 out_dir=None, uv_mask: torch.Tensor = None, heatmap_neighbourhood: int = 9,
                 heatmap_min_weight: float = 1.0, raft_error: Callable = None, clear_hotspot: bool = None,
                 hotspot_judgement: str = None, motion_smoothing=()):
        self.areas = areas
        self.motion_smoothing = tuple(motion_smoothing)
        self.pixel_scores = self.PIXEL_SCORES + tuple(f'epe_{unit}_smoothed_{n}' for n in self.motion_smoothing
                                                      for unit in ('px', 'mm'))
        self.raft_error = raft_error
        self.clear_hotspot = clear_hotspot
        self.hotspot_judgement = hotspot_judgement
        self.opacity_min = opacity_min
        self.motion = motion
        self.credit = credit
        self.flow_estimator = flow_estimator or metric_util.raft_pair_flow
        self.out_dir = out_dir
        self.uv_mask = uv_mask
        self.heatmap_neighbourhood = heatmap_neighbourhood
        self.heatmap_min_weight = heatmap_min_weight
        self.previous = None
        self.camera_ids = []
        self.per_pair = {}
        # per texel, over all pairs: the TEXEL_SUMS channels
        self.texel_sums = None
        # per texel and camera, over all pairs: the sum of signed differences (mm, x and y), of their squared sizes,
        # the credited weight and the number of pairs credited (see texel_drift())
        self.drift_sums = self.drift_squares = self.drift_weight = self.drift_pairs = None
        # area -> the scored pixels' (motion bin, *POOLED_SCORES) per pair, for the motion-size breakdown
        self.pooled = {}

    def add_frame(self, ctx):
        if self.motion is None or self.credit is None:
            renderer = model_renderer(ctx)
            self.motion = self.motion or (lambda earlier, later, regions: render_answer_key(renderer, earlier, later,
                                                                                            regions))
            self.credit = self.credit or (lambda frame, values: credit_to_texels(renderer, frame, values))
        if (self.out_dir is not None or self.motion_smoothing) and self.uv_mask is None:
            self.uv_mask = model_uv_mask(ctx)
        current = MotionFrame.from_context(ctx)
        if current.real is None or current.masks is None:
            raise ValueError('The sliding diagnostic compares with the real footage of the held-out cameras; frame '
                             f'{current.frame_id} has none')
        self.camera_ids = current.camera_ids
        if self.previous is not None:
            self.per_pair[current.frame_id] = self._score_pair(self.previous, current)
        self.previous = current

    def _score_pair(self, earlier, later):
        regions = torch.stack([a.texels.cpu() for a in self.areas])
        motion = self.motion(earlier, later, regions)
        forward = self.flow_estimator(earlier.real, later.real)
        backward = self.flow_estimator(later.real, earlier.real)
        mm_per_px = motion.depth_mm / earlier.fx_px[:, None, None, None]
        epe_px = (motion.flow - forward).norm(dim=1, keepdim=True)
        round_trip_px = metric_util.round_trip_error(forward, backward)
        pixel_scores = {'epe_px': epe_px, 'epe_mm': epe_px * mm_per_px,
                        'round_trip_floor_px': round_trip_px, 'round_trip_floor_mm': round_trip_px * mm_per_px}
        for n in self.motion_smoothing:
            smoothed_later = with_smoothed_motion(earlier, later, self.uv_mask, n, [a.texels for a in self.areas])
            smoothed_px = (self.motion(earlier, smoothed_later, regions).flow - forward).norm(dim=1, keepdim=True)
            pixel_scores[f'epe_px_smoothed_{n}'] = smoothed_px
            pixel_scores[f'epe_mm_smoothed_{n}'] = smoothed_px * mm_per_px

        reliability = (forward, backward, earlier.masks, later.masks, motion.alpha, self.opacity_min)
        scored = metric_util.flow_reliability_mask(*reliability)
        # the parts, to count what each keeps and to give the round-trip floor without the forward-backward test's cap
        parts = metric_util.flow_reliability_parts(*reliability)
        unchecked = parts['off_boundary'] & parts['foreground'] & parts['near_opaque']

        def where_scored(x):
            return torch.where(scored, x, 0.0)

        credited = self.credit(earlier, torch.cat([scored.float(), where_scored(pixel_scores['epe_mm']),
                                                   where_scored(pixel_scores['round_trip_floor_mm']),
                                                   self._per_camera_differences(scored, motion.flow - forward,
                                                                                mm_per_px)], dim=1)).double()
        self._add_drift(credited[:, self.DRIFT_CHANNELS])
        credited = credited[:, self.TEXEL_SUMS]
        self.texel_sums = credited if self.texel_sums is None else self.texel_sums + credited

        bins = motion_bin(forward)
        areas = {}
        for i, area in enumerate(self.areas):
            pixels = motion.regions[:, i:i + 1] >= REGION_WEIGHT_MIN
            # float16 keeps the pooled scores of a 40-frame run in a few hundred MB
            self.pooled.setdefault(area.name, []).append(
                (bins[scored & pixels].to(torch.int8),
                 *(pixel_scores[name][scored & pixels].half() for name in self.POOLED_SCORES)))
            scores = {name: median(values[scored & pixels]) for name, values in pixel_scores.items()}
            scores['round_trip_floor_unchecked_px'] = median(round_trip_px[unchecked & pixels])
            scores['round_trip_floor_unchecked_mm'] = median(
                pixel_scores['round_trip_floor_mm'][unchecked & pixels])
            scores['n_pixels'] = int((scored & pixels).sum())
            scores['n_opaque'] = int((parts['near_opaque'] & pixels).sum())
            scores.update(self._texel_means(credited, area))
            areas[area.name] = scores
        kept = {name: int(part.sum()) for name, part in parts.items()}
        kept['all'] = int(scored.sum())
        return {'previous_frame': earlier.frame_id, 'n_pixels_kept': kept, 'areas': areas}

    @staticmethod
    def _per_camera_differences(scored, difference_px, mm_per_px):
        """(V, 3V, H, W): for each camera v, channels 3v..3v+2 are [scored, scored * dx_mm, scored * dy_mm] on camera
        v's pixels and zero on the others', so crediting them gives each texel's weight and signed difference per
        camera (image directions differ between cameras, so the signed differences can't be summed over them)."""
        n_cameras = scored.shape[0]
        signed = torch.cat([scored.float(), torch.where(scored, difference_px * mm_per_px, 0.0)], dim=1)
        channels = torch.zeros(n_cameras, n_cameras, 3, *scored.shape[-2:], dtype=signed.dtype)
        channels[torch.arange(n_cameras), torch.arange(n_cameras)] = signed
        return channels.flatten(1, 2)

    def _add_drift(self, credited):
        """Adds one pair's signed difference per texel and camera (credited: (L, 3V), from _per_camera_differences):
        the credit-weighted mean of MATCH's motion minus RAFT's flow over the texel's scored pixels in that camera."""
        credited = credited.unflatten(1, (-1, 3))
        weight, signed = credited[..., 0], credited[..., 1:]
        seen = weight > 0
        step = torch.where(seen[..., None], signed / weight.clamp_min(1e-300)[..., None], 0.0)
        if self.drift_sums is None:
            self.drift_sums = torch.zeros_like(step)
            self.drift_squares = torch.zeros_like(weight)
            self.drift_weight = torch.zeros_like(weight)
            self.drift_pairs = torch.zeros_like(weight, dtype=torch.long)
        self.drift_sums += step
        self.drift_squares += step.pow(2).sum(-1)
        self.drift_weight += weight
        self.drift_pairs += seen

    def texel_drift(self) -> dict:
        """Accumulated drift (our own metric, not one from the literature), per texel over all pairs so far.

        In each pair and held-out camera, a texel's signed difference is the credit-weighted mean of MATCH's rendered
        motion minus RAFT's forward flow (mm, in the camera's image directions) over the scored pixels it drew; its
        drift in that camera is the sum of those over the pairs in which it drew a scored pixel. Slow creep in a
        steady direction adds up, flow noise that changes sign from pair to pair cancels.

        Returns 'cameras' and:
          'drift_mm': (L, V, 2) float64, the drift per camera (x right, y down);
          'random_walk_mm': (L,) the distance a random walk of the same steps would reach on average,
            sqrt(sum over pairs of |step|^2) per camera: drift near it is what independent noise gives, and steady
            creep over n pairs reaches sqrt(n) times it;
          'drift_size_mm': (L,) |drift| per camera, averaged over cameras weighted by the texel's credited weight
            in each ('random_walk_mm' likewise); nan for a texel with no credit;
          'weight': (L, V) the credited weight per camera; 'n_pairs': (L, V) the pairs in which it was credited.
        """
        if self.drift_sums is None:
            empty = torch.zeros(n_texels(self.areas), len(self.camera_ids), dtype=torch.float64)
            return {'cameras': list(self.camera_ids), 'drift_mm': torch.zeros(*empty.shape, 2, dtype=torch.float64),
                    'drift_size_mm': empty[:, 0] + math.nan, 'random_walk_mm': empty[:, 0] + math.nan,
                    'weight': empty, 'n_pairs': empty.long()}
        weight = self.drift_weight
        total = weight.sum(1)
        seen = total > 0

        def over_cameras(per_camera):
            return torch.where(seen, (per_camera * weight).sum(1) / total.clamp_min(1e-300), math.nan)

        return {'cameras': list(self.camera_ids), 'drift_mm': self.drift_sums,
                'drift_size_mm': over_cameras(self.drift_sums.norm(dim=-1)),
                'random_walk_mm': over_cameras(self.drift_squares.sqrt()),
                'weight': weight, 'n_pairs': self.drift_pairs}

    @staticmethod
    def _texel_means(credited, area):
        weight, epe, round_trip = credited[area.texels.cpu()].sum(0).tolist()
        return {'texel_epe_mm': epe / weight if weight > 0 else math.nan,
                'texel_round_trip_floor_mm': round_trip / weight if weight > 0 else math.nan}

    def texel_sliding(self) -> dict:
        """Per texel, over all pairs so far, (L,) float64 tensors: 'weight', the blending weight credited to it from
        scored pixels; 'epe_mm' and 'round_trip_floor_mm', the credit-weighted means of its end-point error and
        round-trip floor (nan for a texel with no credit)."""
        if self.texel_sums is None:
            empty = torch.zeros(n_texels(self.areas), dtype=torch.float64)
            return {'weight': empty, 'epe_mm': empty + math.nan, 'round_trip_floor_mm': empty + math.nan}
        weight, epe, round_trip = self.texel_sums.unbind(1)
        safe = weight.clamp_min(1e-300)
        return {'weight': weight, 'epe_mm': torch.where(weight > 0, epe / safe, math.nan),
                'round_trip_floor_mm': torch.where(weight > 0, round_trip / safe, math.nan)}

    def _summary(self):
        summary = {}
        for area in self.areas:
            entry = summarize_pairs({f: p['areas'][area.name] for f, p in self.per_pair.items()}, self.pixel_scores,
                                    by='epe_mm')
            entry['epe_over_round_trip_floor'] = (entry['epe_mm'] / entry['round_trip_floor_mm']
                                                  if entry['round_trip_floor_mm'] > 0 else math.nan)
            if self.texel_sums is None:
                entry.update(texel_epe_mm=math.nan, texel_round_trip_floor_mm=math.nan)
                entry['n_texels_scored'] = 0
            else:
                entry.update(self._texel_means(self.texel_sums, area))
                entry['n_texels_scored'] = int((self.texel_sums[area.texels.cpu(), self.WEIGHT] > 0).sum())
            summary[area.name] = entry
        return summary

    def _motion_size(self):
        areas = {area.name: by_motion_size(self.pooled.get(area.name, []), self.POOLED_SCORES)
                 for area in self.areas}
        return {'binned_by': "the size of RAFT's forward flow at the pixel, px (the motion the camera saw)",
                'areas': areas}

    def _drift_summary(self):
        drift = self.texel_drift()
        weight = drift['weight'].sum(1)
        summary = {}
        for area in self.areas:
            texels = area.texels.cpu() & (weight > 0)
            w = weight[texels]
            entry = {name: float((drift[name][texels] * w).sum() / w.sum()) if w.sum() > 0 else math.nan
                     for name in ('drift_size_mm', 'random_walk_mm')}
            summary[area.name] = {'drift_mm': entry['drift_size_mm'], 'random_walk_mm': entry['random_walk_mm'],
                                  'drift_over_random_walk': (entry['drift_size_mm'] / entry['random_walk_mm']
                                                             if entry['random_walk_mm'] > 0 else math.nan),
                                  'n_texels': int(texels.sum())}
        return {'metric': DRIFT_METRIC, 'summary': summary}

    def _write_texels(self):
        if self.out_dir is None:
            return None
        texels, drift = self.texel_sliding(), self.texel_drift()
        arrays = {**{k: v.numpy().astype(np.float32) for k, v in texels.items()},
                  **{k: drift[k].numpy().astype(np.float32) for k in ('drift_mm', 'drift_size_mm', 'random_walk_mm')},
                  'drift_weight': drift['weight'].numpy().astype(np.float32),
                  'drift_n_pairs': drift['n_pairs'].numpy().astype(np.int16)}
        write_texel_arrays(Path(self.out_dir) / TEXELS_FILE, arrays, self.areas, drift['cameras'], len(self.per_pair),
                           self.uv_mask)
        return TEXELS_FILE

    def _write_heatmap(self):
        """The UV heatmap of each texel's sliding and drift (see heatmap_neighbourhood)."""
        if self.out_dir is None:
            return None
        texels, drift = self.texel_sliding(), self.texel_drift()
        panels = {"End-point error between MATCH's motion and RAFT, mm": texels['epe_mm'],
                  "RAFT's round-trip floor, mm": texels['round_trip_floor_mm'],
                  'Accumulated drift (our own metric), mm\n|sum over pairs of the signed difference|':
                  drift['drift_size_mm'],
                  RATIO_PANEL: drift['drift_size_mm'] / drift['random_walk_mm']}
        n = self.heatmap_neighbourhood
        write_uv_heatmaps(Path(self.out_dir) / HEATMAP_FILE, panels, self.uv_mask, weight=texels['weight'],
                          neighbourhood=n, min_weight=self.heatmap_min_weight,
                          areas={a.name: a.texels for a in self.areas},
                          vmax={RATIO_PANEL: math.sqrt(max(len(self.per_pair), 1))},
                          title=f'Sliding per texel over {len(self.per_pair)} pairs, cameras {", ".join(self.camera_ids)}: '
                                f'credit-weighted mean over {n} x {n} texels')
        return HEATMAP_FILE

    def _go_condition(self, summary, heatmap_file):
        """Whether the area's end-point error is at least GO_FACTOR times RAFT's noise floor, judged against RAFT's
        measured error when the RAFT accuracy check ran (see VERDICT_REASON), with the round-trip floor next to it."""
        area = summary.get(GO_AREA, {})
        epe_mm = area.get('epe_mm', math.nan)

        def against(noise_floor_mm, noise_floor_px, what):
            ratio = epe_mm / noise_floor_mm if noise_floor_mm > 0 else math.nan
            return {'noise_floor_mm': noise_floor_mm, 'noise_floor_px': noise_floor_px, 'epe_over_noise_floor': ratio,
                    'met': bool(ratio >= GO_FACTOR), 'what': what}

        floors = {'round_trip': against(area.get('round_trip_floor_mm', math.nan),
                                        area.get('round_trip_floor_px', math.nan), NOISE_FLOORS['round_trip']),
                  'raft_accuracy_check': None}
        if self.raft_error is not None:
            measured = self.raft_error()
            floors['raft_accuracy_check'] = against(measured['median_mm'], measured['median_px'],
                                                    NOISE_FLOORS['raft_accuracy_check'])
        uses = 'raft_accuracy_check' if floors['raft_accuracy_check'] is not None else 'round_trip'
        met = floors[uses]['met']
        return {'condition': GO_CONDITION, 'area': GO_AREA, 'factor': GO_FACTOR, 'epe_mm': epe_mm,
                'noise_floors': floors, 'verdict_uses': uses, 'reason': VERDICT_REASON[uses],
                'caveat': LIKE_FOR_LIKE if uses == 'raft_accuracy_check' else None,
                'error_condition_met': met,
                'hotspot': {'clear_hotspot': self.clear_hotspot, 'judgement': self.hotspot_judgement,
                            'heatmap_file': heatmap_file,
                            'note': "A researcher's judgement from the heatmap (and the 3D view's maps), not computed."},
                'go': True if met else self.clear_hotspot}

    def finish(self):
        summary, heatmap_file = self._summary(), self._write_heatmap()
        return {'sliding': {
            'units': "px and mm (px converted with MATCH's rendered depth)",
            'cameras': self.camera_ids, 'areas': {a.name: int(a.texels.sum()) for a in self.areas}, 'lips': LIPS,
            'mask': {**metric_util.RELIABILITY, 'opacity_min': self.opacity_min,
                     'region_weight_min': REGION_WEIGHT_MIN},
            'per_pair': self.per_pair, 'summary': summary, 'drift': self._drift_summary(),
            'motion_size': self._motion_size(),
            'texels_file': self._write_texels(), 'heatmap_file': heatmap_file,
            'go_condition': self._go_condition(summary, heatmap_file),
        }}
