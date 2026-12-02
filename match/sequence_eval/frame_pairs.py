"""What the collectors that score motion between pairs of source frames share: the RAFT accuracy check
(flow_check.py), the sliding diagnostic (sliding.py) and its 3D view (sliding_3d.py).

MotionFrame is what a pair-wise score keeps of a source frame until the next one arrives, and render_answer_key
renders MATCH's motion between two of them: the true per-pixel motion of every visible texel (render_motion in
match/models/gsplat_renderer/motion.py), the RAFT accuracy check's answer key and the sliding diagnostic's rendered
motion.
"""
import math
from dataclasses import dataclass
from typing import NamedTuple

import torch

from match.models.gsplat_renderer.motion import MotionTarget, render_motion
from match.sequence_eval.context import FrameContext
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


def median(x):
    """The median (the mean of the middle two for an even count), nan for no values."""
    return float(x.float().quantile(0.5)) if x.numel() else math.nan


# Where the lips are: the face areas come from the template's vertex groups, and the lips are not their own group.
LIPS = ("The lips are in 'skin' (vertex group fitting_region_skin). The template's 'mouth' vertex group is only the "
        "inner lip line and the faces spanning the mouth opening, so 'mouth' scores what shows between the lips.")
