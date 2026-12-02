"""Rendering each texel's motion between two frames, as per-pixel optical flow on the earlier frame's pixels.

Frame t's Gaussians are rendered once, with every texel's 3D position at frame t and at each target frame as extra
channels (GSplatRenderer.render(features=...): zero background, divided by the rendered alpha). A pixel p thus gets
X_t(p) and X_target(p), the blending-weighted means of its texels' positions under frame t's blending weights.
Its motion is

    flow(p) = proj_target(X_target(p)) - proj_t(X_t(p)),

each point projected with its own frame's cameras (the head crop moves per frame, so the intrinsics differ while the
extrinsics stay), like RAFT's forward flow from frame t, which is defined on frame t's pixels. It is the motion of the
texels' centres (each surfel moves its footprint with its centre, GaussianFlow's mean-only approximation). It
subtracts proj_t(X_t(p)) rather than p because a surfel's centre is not on the ray through every pixel it covers:
subtracting p would add that static offset to the flow.

The answer key of the RAFT accuracy check (match/sequence_eval/flow_check.py) is this flow; where texels at different
depths blend (silhouettes, motion edges) it is ambiguous, so scores keep only near-opaque pixels away from motion edges.
"""
from typing import NamedTuple, Sequence

import torch
from torch import Tensor

from match.utils.scene_flow_util import Cameras, project


class MotionTarget(NamedTuple):
    """The frame a texel's motion goes to: its positions there and that frame's cameras."""
    xyz: Tensor  # each texel's position at the target frame, laid out like the Gaussians' 'xyz'
    C2W: Tensor  # (B, V, 4, 4) the target frame's camera-to-world transforms (OpenCV axes)
    fxfycxcy: Tensor  # (B, V, 4) the target frame's intrinsics, normalised by the image W, H


def project_to_pixels(points: Tensor, C2W: Tensor, fxfycxcy: Tensor, height: int, width: int):
    """Projects per-pixel world points (B, V, 3, H, W) into each view's camera.

    Returns (pixels (B, V, 2, H, W), depth (B, V, 1, H, W)): pixel coordinates (x, y) in the renderer's convention
    (the top-left pixel's centre is (0.5, 0.5)) and the camera-space z, in world units. Points at z <= 0 project to 0.
    """
    B, V = points.shape[:2]
    with torch.autocast(points.device.type, enabled=False):
        per_view = points.float().flatten(3).transpose(-1, -2).flatten(0, 1)  # (B V, H W, 3)
        pixels, cam = project(per_view, Cameras(C2W.float().flatten(0, 1), fxfycxcy.float().flatten(0, 1)),
                              height, width)
        pixels, cam = (x.transpose(-1, -2).unflatten(0, (B, V)).unflatten(-1, (height, width)) for x in (pixels, cam))
        z = cam[:, :, 2:3]
        pixels = torch.where(z > 0, pixels, torch.zeros_like(pixels))
    return pixels, z


def drawn_xyz(gaussians: dict) -> Tensor:
    """The Gaussians' positions as the renderer draws them: 'xyz' plus 'offset' where there is one."""
    return gaussians['xyz'] + gaussians['offset'] if 'offset' in gaussians else gaussians['xyz']


def render_motion(renderer, gaussians: dict, C2W: Tensor, fxfycxcy: Tensor, height: int, width: int,
                  targets: Sequence[MotionTarget], bg_color=(1.0, 1.0, 1.0), features: Tensor = None) -> dict:
    """Renders frame t's Gaussians from cameras (C2W, fxfycxcy) together with each texel's motion into each target.

    Args:
      renderer: a GSplatRenderer.
      gaussians: masked Gaussians of frame t, (B, V, C, L, 1) each (the layout of MatchModel.mask_gaussians).
      C2W, fxfycxcy: frame t's cameras, (B, V, 4, 4) and (B, V, 4) normalised by width, height.
      targets: the frames to render motion into (e.g. t+1 for forward flow, t-1 for backward flow).
      bg_color: background of the image only; motion is never blended with a background.
      features: further per-texel channels to render in the same pass, laid out like the Gaussians' 'xyz'.

    Returns the renderer's outputs (image on bg_color, alpha, normal, and 'features' if given) plus
      'flow': one (B, V, 2, H, W) per target, in pixels (dx, dy) on frame t's pixels, 0 where no texel is drawn;
      'depth': (B, V, 1, H, W) camera-space z of X_t(p) in world units, 0 where no texel is drawn.
    """
    channels = [drawn_xyz(gaussians)] + [target.xyz for target in targets] + ([features] if features is not None else [])
    out = renderer.render(gaussians, C2W, fxfycxcy, height, width, bg_color=bg_color,
                          features=torch.cat(channels, dim=2))
    blended = out.pop('features')
    drawn = out['alpha'] > 0

    pixels, depth = project_to_pixels(blended[:, :, :3], C2W, fxfycxcy, height, width)
    flows = []
    for k, target in enumerate(targets):
        point = blended[:, :, 3 * (k + 1):3 * (k + 2)]
        target_pixels, _ = project_to_pixels(point, target.C2W, target.fxfycxcy, height, width)
        flows.append(torch.where(drawn, target_pixels - pixels, 0.0))
    if features is not None:
        out['features'] = blended[:, :, 3 * (len(targets) + 1):]
    out['flow'] = flows
    out['depth'] = torch.where(drawn, depth, 0.0)
    return out
