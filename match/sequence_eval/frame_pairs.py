"""What the collectors that score motion between pairs of source frames share: the RAFT accuracy check
(flow_check.py), the sliding diagnostic (sliding.py) and its 3D view (sliding_3d.py).

MotionFrame is what a pair-wise score keeps of a source frame until the next one arrives, and render_answer_key
renders MATCH's motion between two of them: the true per-pixel motion of every visible texel (render_motion in
match/models/gsplat_renderer/motion.py), the RAFT accuracy check's answer key and the sliding diagnostic's rendered
motion.
"""
import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as tF

from match.models.gsplat_renderer.motion import MotionTarget, render_motion
from match.sequence_eval.context import FrameContext
from match.sequence_eval.metrics import TexelRegion, summarize
from match.utils.math_util import MM_PER_WORLD_UNIT
from match.utils.scene_flow_util import Cameras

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
    camera_ids: list  # held-out camera IDs, in config order
    cameras: Cameras  # (V, 4, 4) and (V, 4), normalised by the crop's W, H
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
            camera_ids=list(ctx.heldout),
            cameras=Cameras(torch.stack([v.C2W for v in views]).detach().float().cpu(),
                            torch.stack([v.fxfycxcy for v in views]).detach().float().cpu()),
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

    @property
    def fx_px(self):
        """(V,) each camera's focal length in pixels along x."""
        return self.cameras.fxfycxcy[:, 0] * self.width

    def batched_cameras(self, device):
        """The cameras as one batch (1, V, ...) on device, as the renderer takes them."""
        return Cameras(*(x[None].to(device) for x in self.cameras))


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
    target = MotionTarget(later.gaussians['xyz'].to(device), later.batched_cameras(device))
    out = render_motion(renderer, gaussians, earlier.batched_cameras(device), earlier.height, earlier.width,
                        target=target, features=regions.to(device, torch.float32)[None, None, :, :, None])
    return AnswerKey(flow=out['flow'][0].cpu(), alpha=out['alpha'][0].cpu(),
                     depth_mm=out['depth'][0].cpu() * MM_PER_WORLD_UNIT, regions=out['features'][0].cpu())


def uv_smoothed(values: torch.Tensor, uv_mask: torch.Tensor, neighbourhood: int, groups: list = None) -> torch.Tensor:
    """(L, C) values, each texel's replaced by the mean over the texels in the neighbourhood x neighbourhood UV cells
    around it (odd neighbourhood; 1 leaves the values as they are).

    The masked texels are uv_mask's True cells (uv_res, uv_res) in row-major order. groups: disjoint (L,) bool masks,
    e.g. the face areas' texels; a texel is averaged only over texels of its own group, and the texels in no group
    form one more group, so that motion doesn't blend across the edge of an area (lips and teeth).
    """
    if neighbourhood <= 1:
        return values
    if neighbourhood % 2 == 0:
        raise ValueError(f'The neighbourhood must be odd, got {neighbourhood}')
    uv_mask = uv_mask.cpu()
    values64 = values.cpu().double()
    groups = [g.cpu() for g in (groups or [])]
    rest = ~torch.stack(groups).any(0) if groups else torch.ones(values.shape[0], dtype=torch.bool)
    out = values64.clone()
    for group in groups + [rest]:
        if not group.any():
            continue
        grid = torch.zeros(values64.shape[1] + 1, *uv_mask.shape, dtype=torch.float64)
        grid[:-1][:, uv_mask] = torch.where(group[:, None], values64, 0.0).T
        grid[-1][uv_mask] = group.double()
        pooled = tF.avg_pool2d(grid[None], neighbourhood, stride=1, padding=neighbourhood // 2)[0]
        sums, weight = pooled[:-1][:, uv_mask].T, pooled[-1][uv_mask]
        out[group] = sums[group] / weight[group, None]
    return out.to(values.dtype).to(values.device)


def with_smoothed_motion(earlier: MotionFrame, later: MotionFrame, uv_mask: torch.Tensor, neighbourhood: int,
                         groups: list = None) -> MotionFrame:
    """The later frame with each texel at its earlier position plus its motion smoothed over its UV neighbourhood
    (uv_smoothed), so that the motion rendered between the two frames carries no texel-to-texel jitter."""
    first, second = (f.gaussians['xyz'][0, 0, :, :, 0].T for f in (earlier, later))
    moved = first + uv_smoothed((second - first).double(), uv_mask, neighbourhood, groups).to(first.dtype)
    return replace(later, gaussians={**later.gaussians, 'xyz': moved.T[None, None, :, :, None]})


def median(x):
    """The median (the mean of the middle two for an even count), nan for no values."""
    return float(x.float().quantile(0.5)) if x.numel() else math.nan


def pair_fps(per_pair: dict, capture_fps: float):
    """The frame rate of pairs {later frame ID: {'previous_frame': ID, ...}}, from the frame IDs' median gap and
    capture_fps (frame IDs per second); None for non-numeric IDs or no pairs."""
    try:
        gaps = [int(later) - int(p['previous_frame']) for later, p in per_pair.items()]
    except ValueError:
        return None
    return capture_fps / median(torch.tensor(gaps, dtype=torch.float64)) if gaps else None


# Where the lips are: the face areas come from the template's vertex groups, and the lips are not their own group.
LIPS = ("The lips are in 'skin' (vertex group fitting_region_skin). The template's 'mouth' vertex group is only the "
        "inner lip line and the faces spanning the mouth opening, so 'mouth' scores what shows between the lips.")


def model_renderer(ctx: FrameContext):
    """The run's Gaussian renderer, the collectors' default for rendering MATCH's frames."""
    return ctx.runner.get_unwrapped_model().gs_renderer


def model_uv_mask(ctx: FrameContext) -> torch.Tensor:
    """(uv_res, uv_res) bool on the CPU: the masked texels' cells of the run's UV grid (MatchModel.uv_grid_mask)."""
    return ctx.runner.get_unwrapped_model().uv_grid_mask[..., 0].cpu()


def n_texels(areas: list[TexelRegion]) -> int:
    """The number of masked texels, from the face areas' masks (0 without areas)."""
    return areas[0].texels.numel() if areas else 0


def summarize_pairs(per_pair: dict, names, by: str) -> dict:
    """Scores per pair {frame_id: {name: value}} summarised over the pairs: each name's median over the pairs where it
    is finite, 'n_pairs': the pairs where `by` is finite, and 'worst_pairs': the highest `by` first, as summarize()."""
    summary = {name: median(torch.tensor([s[name] for s in per_pair.values() if math.isfinite(s[name])]))
               for name in names}
    summary['n_pairs'] = sum(math.isfinite(s[by]) for s in per_pair.values())
    summary['worst_pairs'] = summarize({f: s[by] for f, s in per_pair.items()}, higher_is_better=False)['worst_frames']
    return summary


def motion_bin(flow: torch.Tensor) -> torch.Tensor:
    """(V, 1, H, W) long: each pixel's bin of MOTION_BIN_EDGES_PX by the size of flow (V, 2, H, W) in px."""
    return torch.bucketize(flow.norm(dim=1, keepdim=True),
                           torch.tensor(MOTION_BIN_EDGES_PX[1:], dtype=flow.dtype), right=True)


def by_motion_size(pooled: list, names) -> list:
    """pooled: per pair, the scored pixels' (motion bin, then one value per name). Per bin of MOTION_BIN_EDGES_PX:
    {'min_px', 'max_px' (None for the open last bin), name: the median of the bin's values, 'n_pixels'}."""
    edges = list(MOTION_BIN_EDGES_PX) + [None]
    bins, *values = ((torch.cat(column) for column in zip(*pooled)) if pooled
                     else (torch.zeros(0),) * (len(names) + 1))
    return [{'min_px': edges[b], 'max_px': edges[b + 1],
             **{name: median(v[bins == b]) for name, v in zip(names, values)},
             'n_pixels': int((bins == b).sum())}
            for b in range(len(edges) - 1)]


def write_texel_arrays(path, arrays: dict, areas: list[TexelRegion], camera_ids: list, n_pairs: int,
                       uv_mask: torch.Tensor = None):
    """Writes per-texel arrays {name: numpy array} (masked texel order) into an .npz file at path, with the number of
    pairs ('n_pairs'), the camera IDs ('cameras'), each area's texels ('area_<name>') and, if given, the UV grid's
    mask ('uv_mask')."""
    np.savez_compressed(path, n_pairs=n_pairs, **arrays, cameras=np.array(camera_ids),
                        **{f'area_{a.name}': a.texels.cpu().numpy() for a in areas},
                        **({} if uv_mask is None else {'uv_mask': uv_mask.cpu().numpy()}))
