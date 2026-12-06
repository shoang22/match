"""The sliding diagnostic's 3D view (stage 2 of spec #47): MATCH's 3D texel motion against the motion triangulated
from the 12 input cameras' optical flow.

For each pair of consecutive source frames, RAFT runs on every input camera's real footage both ways, and each
texel's 3D motion is triangulated from the forward flow (match/utils/scene_flow_util.py) at MATCH's position of the
texel in the earlier frame. The triangulated motion is compared with MATCH's own motion of the texel between the two
frames, in mm. Unlike the end-point error on the held-out cameras (sliding.py) this doesn't depend on one camera's
view; it needs the texel seen by at least 3 input cameras whose flow agrees, and the number of agreeing cameras per
texel shows where 3D motion can be recovered at all.

A camera takes part in a texel's triangulation when it sees the texel (its depth agrees with a depth render of the
same model in that camera, scene_flow_util.depth_visibility) and the texel's pixel passes the reliability mask on that
camera's flow (metric_util.flow_reliability_mask: forward-backward test, not on a motion boundary, foreground in both
frames).
"""
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import torch

from match.models.gsplat_renderer.motion import drawn_xyz
from match.sequence_eval import uv_maps
from match.sequence_eval.frame_pairs import (median, model_renderer, model_uv_mask, n_texels, summarize_pairs,
                                             uv_smoothed, write_texel_arrays)
from match.sequence_eval.metrics import TexelRegion
from match.utils import metric_util, scene_flow_util
from match.utils.math_util import MM_PER_WORLD_UNIT

TEXELS_FILE = 'sliding_3d_texels.npz'
AGREEING_CAMERAS_MAP = 'sliding_3d_agreeing_cameras.png'
DIFFERENCE_MAP = 'sliding_3d_difference_mm.png'
DIFFERENCE_NEIGHBOURHOOD = 9  # UV cells, as sliding.py's heatmap

# Triangulation settings from the RAFT accuracy check (#52): RAFT's median end-point error on TCE049's skin is
# 0.75 px at 7.5 fps. For a 2D error with that median (Rayleigh, sigma 0.64 px) 99% of errors are below 2 px, so a
# camera is dropped as an outlier above 2 px, and the residual's scale in the confidence is RAFT's median error.
TRIANGULATION = {'inlier_threshold_px': 2.0, 'residual_scale_px': 0.75, 'min_inliers': 3}
# Depth visibility (scene_flow_util.depth_visibility), in MATCH's world units (metres) and rendered opacity.
VISIBILITY = {'tolerance': 0.005, 'alpha_min': 0.5}


@dataclass
class InputFrame:
    """What the 3D view keeps of one source frame (on the CPU) until the next frame arrives."""
    frame_id: str
    camera_ids: list  # input camera IDs
    xyz: torch.Tensor  # (L, 3) MATCH's texel positions, world units
    cameras: scene_flow_util.Cameras  # (V, 4, 4) and (V, 4), normalised by the crop's W, H
    images: torch.Tensor  # (V, 3, H, W) the real footage in [0, 1]
    masks: torch.Tensor  # (V, 1, H, W) foreground masks in [0, 1]
    visible: torch.Tensor = None  # (V, L) bool, which cameras see each texel (depth visibility)

    @classmethod
    def from_context(cls, ctx):
        batch = ctx.batch
        return cls(frame_id=ctx.frame_id, camera_ids=[str(c) for c in batch['camera'][0].tolist()],
                   xyz=drawn_xyz(ctx.gaussians)[0, 0, :, :, 0].T.detach().float().cpu(),
                   cameras=scene_flow_util.Cameras(batch['C2W'][0].detach().float().cpu(),
                                                   batch['fxfycxcy'][0].detach().float().cpu()),
                   images=batch['image'][0].detach().float().cpu(), masks=batch['mask'][0].detach().float().cpu())

    def select(self, camera_ids):
        """The frame seen by those cameras only (IDs, in that order)."""
        index = torch.tensor([self.camera_ids.index(c) for c in camera_ids])
        return InputFrame(self.frame_id, list(camera_ids), self.xyz,
                          scene_flow_util.Cameras(*(x[index] for x in self.cameras)), self.images[index],
                          self.masks[index], None if self.visible is None else self.visible[index])


# What the 3D view's ratio to RAFT's 3D error compares.
RAFT_ERROR_RATIO = (
    "'raft_check_3d' in each area: the 3D difference on the real footage next to RAFT's 3D error on MATCH's rendered "
    "input views of the same pair (the 3D RAFT accuracy check, metrics.json's 'raft_check_3d' at frame step 1), both "
    "on the texels triangulated in both runs, and their ratio. A ratio near 1 means RAFT's own error explains the "
    "difference; MATCH's motion would then not be measurably off.")


class PairMotion(NamedTuple):
    """Each texel's motion between two frames, triangulated from the input cameras' flow (triangulate_pair)."""
    camera_ids: list  # the input cameras of both frames, in the earlier frame's order; V of them
    visible: torch.Tensor  # (V, L) bool: the camera sees the texel and its flow passes the reliability mask there
    motion: torch.Tensor  # (L, 3) world units; zero where confidence is zero
    confidence: torch.Tensor  # (L,) in [0, 1]; zero below the minimum of agreeing cameras
    inliers: torch.Tensor  # (V, L) bool, the agreeing cameras
    residual_px: torch.Tensor  # (L,) RMS reprojection error over the agreeing cameras

    @property
    def triangulated(self):
        """(L,) bool: the texels whose motion was recovered (nonzero confidence)."""
        return self.confidence > 0

    @property
    def agreeing(self):
        """(L,) long: each texel's number of agreeing cameras."""
        return self.inliers.sum(0)


def _triangulate(earlier, later, forward, visible, triangulation, chunk, device):
    """triangulate_scene_flow over the texels seen by enough cameras, in chunks; the rest get zero confidence and no
    agreeing cameras."""
    n_cameras, n_texels = visible.shape
    motion = torch.zeros(n_texels, 3)
    confidence, residual_px = torch.zeros(n_texels), torch.zeros(n_texels)
    inliers = torch.zeros_like(visible)
    candidates = (visible.sum(0) >= triangulation['min_inliers']).nonzero()[:, 0]
    for part in candidates.split(chunk):
        result = scene_flow_util.triangulate_scene_flow(
            earlier.xyz[part].to(device), earlier.cameras, later.cameras, forward.to(device),
            visible[:, part].to(device), **triangulation)
        motion[part], confidence[part] = result.motion.cpu(), result.confidence.cpu()
        inliers[:, part], residual_px[part] = result.inliers.cpu(), result.residual_px.cpu()
    return motion, confidence, inliers, residual_px


def triangulate_pair(earlier: InputFrame, later: InputFrame, flow_estimator: Callable, triangulation: dict,
                     chunk: int = 2 ** 18, device='cpu') -> PairMotion:
    """Each texel's motion from the earlier frame to the later, triangulated at its earlier position from the flow
    on the frames' images, over the input cameras both frames have. A camera takes part where it sees the texel
    (earlier.visible) and the texel's pixel passes the reliability mask (metric_util.flow_reliability_mask on the
    forward and backward flow, the frames' masks as the foreground).

    The sliding diagnostic's 3D view runs it on the real footage, the 3D RAFT accuracy check (flow_check_3d.py) on
    MATCH's rendered views.
    flow_estimator: (first, second: (V, 3, H, W)) -> (V, 2, H, W) forward flow. triangulation: keyword arguments
    of triangulate_scene_flow. chunk: texels triangulated at once. device: where to triangulate.
    """
    camera_ids = [c for c in earlier.camera_ids if c in later.camera_ids]
    earlier, later = earlier.select(camera_ids), later.select(camera_ids)
    forward = flow_estimator(earlier.images, later.images)
    backward = flow_estimator(later.images, earlier.images)
    reliable = metric_util.flow_reliability_mask(forward, backward, earlier.masks, later.masks)
    on_reliable, _, _ = scene_flow_util.sample_at_points(reliable.float(), earlier.xyz, earlier.cameras)
    visible = earlier.visible & (on_reliable[..., 0] > 0.5)
    motion, confidence, inliers, residual_px = _triangulate(earlier, later, forward, visible, triangulation, chunk,
                                                            device)
    return PairMotion(camera_ids, visible, motion, confidence, inliers, residual_px)


def area_scores(texels: torch.Tensor, pair: PairMotion, per_texel: dict, weighted: str) -> dict:
    """One face area's scores in a pair. texels: (L,) bool, the area's texels; per_texel: {name: (L,) values}.

    'n_texels': the area's triangulated texels; 'triangulated_fraction': n_texels / the area's texels;
    'visible_cameras', 'agreeing_cameras': means over the area's texels; per name of per_texel, the median over the
    triangulated texels; and '<weighted>_weighted': per_texel[weighted]'s confidence-weighted mean over them.
    """
    scored = texels & pair.triangulated
    n_area = int(texels.sum())
    scores = {'n_texels': int(scored.sum()),
              'triangulated_fraction': int(scored.sum()) / n_area if n_area else math.nan,
              'visible_cameras': float(pair.visible[:, texels].sum(0).float().mean()) if n_area else math.nan,
              'agreeing_cameras': float(pair.agreeing[texels].double().mean()) if n_area else math.nan}
    scores.update({name: median(values[scored]) for name, values in per_texel.items()})
    weight = float(pair.confidence[scored].sum())
    scores[f'{weighted}_weighted'] = (float((pair.confidence * per_texel[weighted])[scored].sum()) / weight
                                      if weight > 0 else math.nan)
    return scores


def summarize_area(pairs: dict, medians, by: str) -> dict:
    """One face area's area_scores per pair {frame_id: scores} over the pairs: summarize_pairs of the medians (by
    `by`), and the means over pairs of 'agreeing_cameras' and 'triangulated_fraction'."""
    entry = summarize_pairs(pairs, medians, by=by)
    for name in ('agreeing_cameras', 'triangulated_fraction'):
        values = [s[name] for s in pairs.values() if math.isfinite(s[name])]
        entry[name] = sum(values) / len(values) if values else math.nan
    return entry


def like_for_like(difference_mm: torch.Tensor, raft_error_mm: torch.Tensor, triangulated: torch.Tensor) -> dict:
    """The 3D difference (L,) next to RAFT's 3D error (L,), nan where its run triangulated nothing, on the texels
    `triangulated` (L,) bool here that its run triangulated too: {'n_texels', 'difference_mm', 'raft_error_mm':
    medians, 'difference_over_raft_error'}."""
    both = triangulated & raft_error_mm.isfinite()
    difference, error = median(difference_mm[both]), median(raft_error_mm[both])
    return {'n_texels': int(both.sum()), 'difference_mm': difference, 'raft_error_mm': error,
            'difference_over_raft_error': _ratio(difference, error)}


def summarize_like_for_like(pairs: list) -> dict:
    """like_for_like over pairs (None where a pair had no RAFT error): the medians over pairs of the per-pair
    medians where both are finite, their ratio and 'n_pairs'."""
    scored = [p for p in pairs if p is not None
              and math.isfinite(p['difference_mm']) and math.isfinite(p['raft_error_mm'])]
    difference = median(torch.tensor([p['difference_mm'] for p in scored]))
    error = median(torch.tensor([p['raft_error_mm'] for p in scored]))
    return {'difference_mm': difference, 'raft_error_mm': error,
            'difference_over_raft_error': _ratio(difference, error), 'n_pairs': len(scored)}


def _ratio(difference, error):
    return difference / error if error > 0 else math.nan


class Sliding3D:
    """MATCH's 3D texel motion against the motion triangulated from the input cameras' RAFT flow, per pair, face area
    and texel.

    For each pair of consecutive frames (t-1, t): RAFT's forward and backward flow on every input camera's footage;
    each texel's motion triangulated (scene_flow_util.triangulate_scene_flow with `triangulation`) at its position
    X_{t-1}, from the cameras that see it (`visibility`) where its pixel passes the reliability mask; and, for every
    texel with nonzero confidence (at least 3 agreeing cameras), the 3D difference |triangulated - (X_t - X_{t-1})|
    in mm.

    areas: the face areas (TexelRegion).
    flow_estimator: (first, second: (V, 3, H, W)) -> (V, 2, H, W) forward flow; default:
      metric_util.raft_pair_flow, RAFT-large on the CPU, where the frames are kept.
    visibility: (frame: InputFrame) -> (V, L) bool, which input cameras see each texel of the frame; default:
      scene_flow_util.rendered_visibility with the model's renderer (ctx.runner) and VISIBILITY.
    uv_mask: (uv_res, uv_res) bool, where the masked texels sit on the UV grid (row-major); default: the model's
      uv_grid_mask (read only with out_dir). Needed only for the UV maps.
    triangulation: keyword arguments of triangulate_scene_flow (default TRIANGULATION).
    chunk: texels triangulated at once (bounds the memory). device: where to triangulate.
    out_dir: if set, finish() writes there the per-texel arrays (TEXELS_FILE) and the UV maps of the agreeing
      cameras (AGREEING_CAMERAS_MAP) and of the 3D difference (DIFFERENCE_MAP).
    raft_error_3d: (earlier, later frame ID) -> (L,) RAFT's 3D error in mm per texel on the same pair, nan where its
      rendered run triangulated nothing, or None if it has no such pair (RaftAccuracyCheck3D.texel_error, in the
      same run); with it, each area's difference is reported next to RAFT's error as a ratio (RAFT_ERROR_RATIO).

    JSON section 'sliding_3d':
      'units', 'cameras': the input cameras, 'areas': {area: n_texels}, 'triangulation', 'visibility', 'mask'
      'per_pair': {frame_id: {'previous_frame', 'n_texels_triangulated',
                              'areas': {area: {'n_texels': texels with nonzero confidence,
                                               'triangulated_fraction': n_texels / the area's texels,
                                               'visible_cameras', 'agreeing_cameras': means over the area's texels,
                                               'difference_mm', 'match_motion_mm', 'triangulated_motion_mm',
                                               'residual_px': medians over the triangulated texels,
                                               'difference_mm_weighted': confidence-weighted mean,
                                               'raft_check_3d': {'n_texels': texels triangulated here and in the
                                                                 3D RAFT check's rendered run, 'difference_mm',
                                                                 'raft_error_mm': medians over them,
                                                                 'difference_over_raft_error'}
                                                 or None without raft_error_3d or its pair}}}}
        keyed by the later frame of each pair
      'summary': {area: {'difference_mm', 'match_motion_mm', 'triangulated_motion_mm', 'residual_px': medians over
                         pairs of the per-pair medians, 'texel_difference_mm': confidence-weighted mean over all
                         pairs and texels, 'agreeing_cameras', 'triangulated_fraction': means over pairs, 'n_pairs',
                         'worst_pairs' (by difference_mm), 'raft_check_3d': {'difference_mm', 'raft_error_mm':
                         medians over pairs of the per-pair medians, 'difference_over_raft_error': their ratio,
                         'n_pairs'} or None without raft_error_3d}}
      'raft_error_ratio': RAFT_ERROR_RATIO with raft_error_3d, else None
      'files': {'texels', 'agreeing_cameras_map', 'difference_map'}: file names in out_dir, or None
    """

    PAIR_MEDIANS = ('difference_mm', 'match_motion_mm', 'triangulated_motion_mm', 'residual_px')
    # self.texel_sums' columns: agreeing cameras, triangulated (0 or 1), then CONFIDENCE_SUMS: the confidence and the
    # confidence-weighted 3D difference (mm)
    CONFIDENCE_SUMS = slice(2, 4)

    def __init__(self, areas: list[TexelRegion], flow_estimator: Callable = None, visibility: Callable = None,
                 uv_mask: torch.Tensor = None, triangulation: dict = None, chunk: int = 2 ** 18, device='cpu',
                 out_dir=None, raft_error_3d: Callable = None, motion_smoothing=()):
        """motion_smoothing: UV neighbourhood sizes n (odd); for each, MATCH's motion is also compared after averaging
        it over each texel's n x n UV neighbourhood within its face area (frame_pairs.uv_smoothed): each area's pair
        scores and summary get 'difference_mm_smoothed_<n>' and, next to the 3D RAFT check (raft_error_3d called
        with smoothing=n), 'raft_check_3d_smoothed': {n: like for like}."""
        self.areas = areas
        self.motion_smoothing = tuple(motion_smoothing)
        self.pair_medians = self.PAIR_MEDIANS + tuple(f'difference_mm_smoothed_{n}' for n in self.motion_smoothing)
        self.raft_error_3d = raft_error_3d
        self.flow_estimator = flow_estimator or metric_util.raft_pair_flow
        self.visibility = visibility
        self.uv_mask = uv_mask
        self.triangulation = {**TRIANGULATION, **(triangulation or {})}
        self.chunk = chunk
        self.device = device
        self.out_dir = out_dir
        self.previous = None
        self.camera_ids = []
        self.per_pair = {}
        # per texel, over all pairs: agreeing cameras, pairs triangulated, confidence, confidence * difference (mm)
        self.texel_sums = None

    def add_frame(self, ctx):
        if self.uv_mask is None and (self.out_dir is not None or self.motion_smoothing):
            self.uv_mask = model_uv_mask(ctx)
        current = InputFrame.from_context(ctx)
        if self.visibility is not None:
            current.visible = self.visibility(current).cpu()
        else:
            current.visible = scene_flow_util.rendered_visibility(
                model_renderer(ctx), ctx.gaussians, current.cameras,
                *current.images.shape[-2:], **VISIBILITY)
        if self.previous is not None:
            self.per_pair[current.frame_id] = self._score_pair(self.previous, current)
        self.previous = current

    def _score_pair(self, earlier, later):
        pair = triangulate_pair(earlier, later, self.flow_estimator, self.triangulation, self.chunk, self.device)
        self.camera_ids = pair.camera_ids
        triangulated, confidence = pair.triangulated, pair.confidence
        match_motion = later.xyz - earlier.xyz
        difference_mm = (pair.motion - match_motion).norm(dim=-1) * MM_PER_WORLD_UNIT
        difference_mm = torch.where(triangulated, difference_mm, 0.0)

        sums = torch.stack([pair.agreeing.double(), triangulated.double(), confidence.double(),
                            (confidence * difference_mm).double()], dim=1)
        self.texel_sums = sums if self.texel_sums is None else self.texel_sums + sums

        per_texel = {'difference_mm': difference_mm,
                     'match_motion_mm': match_motion.norm(dim=-1) * MM_PER_WORLD_UNIT,
                     'triangulated_motion_mm': pair.motion.norm(dim=-1) * MM_PER_WORLD_UNIT,
                     'residual_px': pair.residual_px}
        raft_error_mm = (None if self.raft_error_3d is None
                         else self.raft_error_3d(earlier.frame_id, later.frame_id))
        smoothed_differences, smoothed_raft_errors = {}, {}
        for n in self.motion_smoothing:
            smoothed = uv_smoothed(match_motion, self.uv_mask, n, [a.texels for a in self.areas])
            smoothed_differences[n] = torch.where(triangulated,
                                                  (pair.motion - smoothed).norm(dim=-1) * MM_PER_WORLD_UNIT, 0.0)
            per_texel[f'difference_mm_smoothed_{n}'] = smoothed_differences[n]
            smoothed_raft_errors[n] = (None if self.raft_error_3d is None
                                       else self.raft_error_3d(earlier.frame_id, later.frame_id, smoothing=n))
        areas = {}
        for area in self.areas:
            texels = area.texels.cpu()
            areas[area.name] = area_scores(texels, pair, per_texel, weighted='difference_mm')
            areas[area.name]['raft_check_3d'] = (
                None if raft_error_mm is None
                else like_for_like(difference_mm, raft_error_mm.cpu().float(), texels & triangulated))
            if self.motion_smoothing:
                areas[area.name]['raft_check_3d_smoothed'] = {
                    str(n): (None if smoothed_raft_errors[n] is None else
                             like_for_like(smoothed_differences[n], smoothed_raft_errors[n].cpu().float(),
                                           texels & triangulated))
                    for n in self.motion_smoothing}
        return {'previous_frame': earlier.frame_id, 'n_texels_triangulated': int(triangulated.sum()), 'areas': areas}

    def texel_triangulation(self) -> dict:
        """Per texel, over all pairs so far, (L,) float64 tensors: 'agreeing_cameras', the mean number of agreeing
        cameras per pair; 'triangulated_fraction', the fraction of pairs with nonzero confidence; 'confidence', the
        mean confidence; 'difference_mm', the confidence-weighted mean 3D difference (nan where never triangulated)."""
        n_pairs = max(len(self.per_pair), 1)
        if self.texel_sums is None:
            empty = torch.zeros(n_texels(self.areas), dtype=torch.float64)
            return {'agreeing_cameras': empty, 'triangulated_fraction': empty, 'confidence': empty,
                    'difference_mm': empty + math.nan}
        agreeing, triangulated, confidence, weighted = self.texel_sums.unbind(1)
        return {'agreeing_cameras': agreeing / n_pairs, 'triangulated_fraction': triangulated / n_pairs,
                'confidence': confidence / n_pairs,
                'difference_mm': torch.where(confidence > 0, weighted / confidence.clamp_min(1e-300), math.nan)}

    def _summary(self):
        summary = {}
        for area in self.areas:
            entry = summarize_area({f: p['areas'][area.name] for f, p in self.per_pair.items()}, self.pair_medians,
                                   by='difference_mm')
            if self.texel_sums is None:
                entry['texel_difference_mm'] = math.nan
            else:
                confidence, weighted = self.texel_sums[area.texels.cpu(), self.CONFIDENCE_SUMS].sum(0).tolist()
                entry['texel_difference_mm'] = weighted / confidence if confidence > 0 else math.nan
            entry['raft_check_3d'] = None if self.raft_error_3d is None else summarize_like_for_like(
                [p['areas'][area.name]['raft_check_3d'] for p in self.per_pair.values()])
            if self.motion_smoothing:
                entry['raft_check_3d_smoothed'] = {
                    str(n): summarize_like_for_like([p['areas'][area.name]['raft_check_3d_smoothed'][str(n)]
                                                     for p in self.per_pair.values()])
                    for n in self.motion_smoothing}
            summary[area.name] = entry
        return summary

    def _write_files(self):
        if self.out_dir is None:
            return {'texels': None, 'agreeing_cameras_map': None, 'difference_map': None}
        out_dir = Path(self.out_dir)
        texels = self.texel_triangulation()
        write_texel_arrays(out_dir / TEXELS_FILE, {k: v.numpy().astype(np.float32) for k, v in texels.items()},
                           self.areas, self.camera_ids, len(self.per_pair), self.uv_mask)
        files = {'texels': TEXELS_FILE, 'agreeing_cameras_map': None, 'difference_map': None}
        if self.uv_mask is not None:
            write_maps(out_dir, self.uv_mask, texels, len(self.camera_ids),
                       {a.name: a.texels.cpu() for a in self.areas})
            files.update(agreeing_cameras_map=AGREEING_CAMERAS_MAP, difference_map=DIFFERENCE_MAP)
        return files

    def finish(self):
        return {'sliding_3d': {
            'units': "mm (3D motion); px (reprojection residual)",
            'cameras': self.camera_ids, 'areas': {a.name: int(a.texels.sum()) for a in self.areas},
            'triangulation': self.triangulation, 'visibility': VISIBILITY, 'mask': metric_util.RELIABILITY,
            'per_pair': self.per_pair, 'summary': self._summary(),
            'raft_error_ratio': None if self.raft_error_3d is None else RAFT_ERROR_RATIO,
            'files': self._write_files(),
        }}



def write_maps(out_dir, uv_mask, texels: dict, n_cameras: int, areas: dict):
    """The UV maps of texel_triangulation()'s arrays (L,): the agreeing cameras (AGREEING_CAMERAS_MAP) and the 3D
    difference (DIFFERENCE_MAP), with the face areas {name: (L,) bool} outlined. The difference map shows each
    texel's confidence-weighted mean over its DIFFERENCE_NEIGHBOURHOOD x DIFFERENCE_NEIGHBOURHOOD UV neighbourhood,
    as the 2D sliding heatmap does: a single texel's triangulation is noisy."""
    out_dir = Path(out_dir)
    agreeing = 'Agreeing input cameras per texel (mean over pairs)'
    uv_maps.write_uv_heatmaps(out_dir / AGREEING_CAMERAS_MAP, {agreeing: texels['agreeing_cameras']}, uv_mask,
                              areas=areas, vmax={agreeing: max(n_cameras, 1)})
    uv_maps.write_uv_heatmaps(
        out_dir / DIFFERENCE_MAP,
        {"3D difference, triangulated vs MATCH's motion (mm)": texels['difference_mm']}, uv_mask,
        weight=texels['confidence'], neighbourhood=DIFFERENCE_NEIGHBOURHOOD, areas=areas)
