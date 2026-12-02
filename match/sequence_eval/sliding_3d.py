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
from typing import Callable

import numpy as np
import torch

from match.sequence_eval import uv_maps
from match.sequence_eval.flow_check import _median
from match.sequence_eval.metrics import TexelRegion, summarize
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
    cameras: list  # input camera IDs
    xyz: torch.Tensor  # (L, 3) MATCH's texel positions, world units
    C2W: torch.Tensor  # (V, 4, 4)
    fxfycxcy: torch.Tensor  # (V, 4), normalised by the crop's W, H
    images: torch.Tensor  # (V, 3, H, W) the real footage in [0, 1]
    masks: torch.Tensor  # (V, 1, H, W) foreground masks in [0, 1]
    visible: torch.Tensor = None  # (V, L) bool, which cameras see each texel (depth visibility)

    @classmethod
    def from_context(cls, ctx):
        batch = ctx.batch
        xyz = ctx.gaussians['xyz']
        if 'offset' in ctx.gaussians:
            xyz = xyz + ctx.gaussians['offset']
        return cls(frame_id=ctx.frame_id, cameras=[str(c) for c in batch['camera'][0].tolist()],
                   xyz=xyz[0, 0, :, :, 0].T.detach().float().cpu(),
                   C2W=batch['C2W'][0].detach().float().cpu(), fxfycxcy=batch['fxfycxcy'][0].detach().float().cpu(),
                   images=batch['image'][0].detach().float().cpu(), masks=batch['mask'][0].detach().float().cpu())

    @property
    def camera_set(self):
        return scene_flow_util.Cameras(self.C2W, self.fxfycxcy)

    def select(self, cameras):
        """The frame seen by `cameras` only (IDs, in that order)."""
        index = torch.tensor([self.cameras.index(c) for c in cameras])
        return InputFrame(self.frame_id, list(cameras), self.xyz, self.C2W[index], self.fxfycxcy[index],
                          self.images[index], self.masks[index],
                          None if self.visible is None else self.visible[index])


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

    JSON section 'sliding_3d':
      'units', 'cameras': the input cameras, 'areas': {area: n_texels}, 'triangulation', 'visibility', 'mask'
      'per_pair': {frame_id: {'previous_frame', 'n_texels_triangulated',
                              'areas': {area: {'n_texels': texels with nonzero confidence,
                                               'triangulated_fraction': n_texels / the area's texels,
                                               'visible_cameras', 'agreeing_cameras': means over the area's texels,
                                               'difference_mm', 'match_motion_mm', 'triangulated_motion_mm',
                                               'residual_px': medians over the triangulated texels,
                                               'difference_mm_weighted': confidence-weighted mean}}}}
        keyed by the later frame of each pair
      'summary': {area: {'difference_mm', 'match_motion_mm', 'triangulated_motion_mm', 'residual_px': medians over
                         pairs of the per-pair medians, 'texel_difference_mm': confidence-weighted mean over all
                         pairs and texels, 'agreeing_cameras', 'triangulated_fraction': means over pairs, 'n_pairs',
                         'worst_pairs' (by difference_mm)}}
      'files': {'texels', 'agreeing_cameras_map', 'difference_map'}: file names in out_dir, or None
    """

    PAIR_MEDIANS = ('difference_mm', 'match_motion_mm', 'triangulated_motion_mm', 'residual_px')

    def __init__(self, areas: list[TexelRegion], flow_estimator: Callable = None, visibility: Callable = None,
                 uv_mask: torch.Tensor = None, triangulation: dict = None, chunk: int = 2 ** 18, device='cpu',
                 out_dir=None):
        self.areas = areas
        self.flow_estimator = flow_estimator or metric_util.raft_pair_flow
        self.visibility = visibility
        self.uv_mask = uv_mask
        self.triangulation = {**TRIANGULATION, **(triangulation or {})}
        self.chunk = chunk
        self.device = device
        self.out_dir = out_dir
        self.previous = None
        self.cameras = []
        self.per_pair = {}
        # per texel, over all pairs: agreeing cameras, pairs triangulated, confidence, confidence * difference (mm)
        self.texel_sums = None

    def add_frame(self, ctx):
        if self.uv_mask is None and self.out_dir is not None:
            self.uv_mask = ctx.runner.get_unwrapped_model().uv_grid_mask[..., 0].cpu()
        current = InputFrame.from_context(ctx)
        if self.visibility is not None:
            current.visible = self.visibility(current).cpu()
        else:
            current.visible = scene_flow_util.rendered_visibility(
                ctx.runner.get_unwrapped_model().gs_renderer, ctx.gaussians, current.camera_set,
                *current.images.shape[-2:], **VISIBILITY)
        if self.previous is not None:
            self.per_pair[current.frame_id] = self._score_pair(self.previous, current)
        self.previous = current

    def _triangulate(self, earlier, later, forward, visible):
        """triangulate_scene_flow over the texels seen by enough cameras, in chunks; the rest get zero confidence."""
        n_cameras, n_texels = visible.shape
        motion = torch.zeros(n_texels, 3)
        confidence, residual_px = torch.zeros(n_texels), torch.zeros(n_texels)
        inliers = visible.clone()
        candidates = (visible.sum(0) >= self.triangulation['min_inliers']).nonzero()[:, 0]
        for chunk in candidates.split(self.chunk):
            result = scene_flow_util.triangulate_scene_flow(
                earlier.xyz[chunk].to(self.device), earlier.camera_set, later.camera_set, forward.to(self.device),
                visible[:, chunk].to(self.device), **self.triangulation)
            motion[chunk], confidence[chunk] = result.motion.cpu(), result.confidence.cpu()
            inliers[:, chunk], residual_px[chunk] = result.inliers.cpu(), result.residual_px.cpu()
        return motion, confidence, inliers, residual_px

    def _score_pair(self, earlier, later):
        cameras = [c for c in earlier.cameras if c in later.cameras]
        earlier, later = earlier.select(cameras), later.select(cameras)
        self.cameras = cameras
        forward = self.flow_estimator(earlier.images, later.images)
        backward = self.flow_estimator(later.images, earlier.images)
        reliable = metric_util.flow_reliability_mask(forward, backward, earlier.masks, later.masks)
        on_reliable, _, _ = scene_flow_util.sample_at_points(reliable.float(), earlier.xyz, earlier.camera_set)
        visible = earlier.visible & (on_reliable[..., 0] > 0.5)

        motion, confidence, inliers, residual_px = self._triangulate(earlier, later, forward, visible)
        triangulated = confidence > 0
        match_motion = later.xyz - earlier.xyz
        difference_mm = (motion - match_motion).norm(dim=-1) * MM_PER_WORLD_UNIT
        difference_mm = torch.where(triangulated, difference_mm, 0.0)
        agreeing = inliers.sum(0).double()

        sums = torch.stack([agreeing, triangulated.double(), confidence.double(),
                            (confidence * difference_mm).double()], dim=1)
        self.texel_sums = sums if self.texel_sums is None else self.texel_sums + sums

        per_texel = {'difference_mm': difference_mm,
                     'match_motion_mm': match_motion.norm(dim=-1) * MM_PER_WORLD_UNIT,
                     'triangulated_motion_mm': motion.norm(dim=-1) * MM_PER_WORLD_UNIT,
                     'residual_px': residual_px}
        areas = {}
        for area in self.areas:
            texels = area.texels.cpu()
            scored = texels & triangulated
            n_area = int(texels.sum())
            scores = {'n_texels': int(scored.sum()),
                      'triangulated_fraction': int(scored.sum()) / n_area if n_area else math.nan,
                      'visible_cameras': float(visible[:, texels].sum(0).float().mean()) if n_area else math.nan,
                      'agreeing_cameras': float(agreeing[texels].mean()) if n_area else math.nan}
            scores.update({name: _median(values[scored]) for name, values in per_texel.items()})
            weight = float(confidence[scored].sum())
            scores['difference_mm_weighted'] = (float((confidence * difference_mm)[scored].sum()) / weight
                                                if weight > 0 else math.nan)
            areas[area.name] = scores
        return {'previous_frame': earlier.frame_id, 'n_texels_triangulated': int(triangulated.sum()), 'areas': areas}

    def texel_triangulation(self) -> dict:
        """Per texel, over all pairs so far, (L,) float64 tensors: 'agreeing_cameras', the mean number of agreeing
        cameras per pair; 'triangulated_fraction', the fraction of pairs with nonzero confidence; 'confidence', the
        mean confidence; 'difference_mm', the confidence-weighted mean 3D difference (nan where never triangulated)."""
        n_pairs = max(len(self.per_pair), 1)
        if self.texel_sums is None:
            n_texels = self.areas[0].texels.numel() if self.areas else 0
            empty = torch.zeros(n_texels, dtype=torch.float64)
            return {'agreeing_cameras': empty, 'triangulated_fraction': empty, 'confidence': empty,
                    'difference_mm': empty + math.nan}
        agreeing, triangulated, confidence, weighted = self.texel_sums.unbind(1)
        return {'agreeing_cameras': agreeing / n_pairs, 'triangulated_fraction': triangulated / n_pairs,
                'confidence': confidence / n_pairs,
                'difference_mm': torch.where(confidence > 0, weighted / confidence.clamp_min(1e-300), math.nan)}

    def _summary(self):
        summary = {}
        for area in self.areas:
            pairs = {f: p['areas'][area.name] for f, p in self.per_pair.items()}
            entry = {name: _median(torch.tensor([s[name] for s in pairs.values() if math.isfinite(s[name])]))
                     for name in self.PAIR_MEDIANS}
            if self.texel_sums is None:
                entry['texel_difference_mm'] = math.nan
            else:
                confidence, weighted = self.texel_sums[area.texels.cpu(), 2:].sum(0).tolist()
                entry['texel_difference_mm'] = weighted / confidence if confidence > 0 else math.nan
            for name in ('agreeing_cameras', 'triangulated_fraction'):
                values = [s[name] for s in pairs.values() if math.isfinite(s[name])]
                entry[name] = sum(values) / len(values) if values else math.nan
            entry['n_pairs'] = sum(math.isfinite(s['difference_mm']) for s in pairs.values())
            entry['worst_pairs'] = summarize({f: s['difference_mm'] for f, s in pairs.items()},
                                             higher_is_better=False)['worst_frames']
            summary[area.name] = entry
        return summary

    def _write_files(self):
        if self.out_dir is None:
            return {'texels': None, 'agreeing_cameras_map': None, 'difference_map': None}
        out_dir = Path(self.out_dir)
        texels = self.texel_triangulation()
        np.savez_compressed(out_dir / TEXELS_FILE, n_pairs=len(self.per_pair),
                            **{k: v.numpy().astype(np.float32) for k, v in texels.items()},
                            **{f'area_{a.name}': a.texels.cpu().numpy() for a in self.areas},
                            cameras=np.array(self.cameras),
                            **({} if self.uv_mask is None else {'uv_mask': self.uv_mask.cpu().numpy()}))
        files = {'texels': TEXELS_FILE, 'agreeing_cameras_map': None, 'difference_map': None}
        if self.uv_mask is not None:
            write_maps(out_dir, self.uv_mask, texels, len(self.cameras),
                       {a.name: a.texels.cpu() for a in self.areas})
            files.update(agreeing_cameras_map=AGREEING_CAMERAS_MAP, difference_map=DIFFERENCE_MAP)
        return files

    def finish(self):
        return {'sliding_3d': {
            'units': "mm (3D motion); px (reprojection residual)",
            'cameras': self.cameras, 'areas': {a.name: int(a.texels.sum()) for a in self.areas},
            'triangulation': self.triangulation, 'visibility': VISIBILITY, 'mask': metric_util.RELIABILITY,
            'per_pair': self.per_pair, 'summary': self._summary(), 'files': self._write_files(),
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
