"""Scene-flow triangulation: a 3D motion per position from several calibrated cameras' 2D optical flow.

Used by the sliding diagnostic's 3D view (spec #47, match/sequence_eval/sliding_3d.py) and the 3D RAFT accuracy check
(flow_check_3d.py). Every position is solved independently, all at once, in torch: a position seen by a camera projects
to pixel p at frame t, the camera's flow moves it to p + flow(p) at frame t+1, and the motion is the 3D displacement
whose projections best match those moved pixels over the cameras that agree.

Conventions, those of MATCH's clip batch:
    Cameras: camera-to-world `C2W` (V, 4, 4) with OpenCV axes, and `fxfycxcy` (V, 4) normalised by the image
        width and height, with the centre of the top-left pixel at (0.5, 0.5). Normalised intrinsics fit flow
        at any resolution. Pass each frame's own cameras: the head crop moves between frames, and RAFT run on
        the crops sees that shift as motion too.
    Flow: (V, 2, H, W) in pixels, channels (dx, dy), from frame t to frame t+1 on frame t's pixel grid, i.e.
        `metric_util.raft_flow`'s forward flow. Index [:, j, i] is the pixel whose centre is (i + 0.5, j + 0.5).
    Positions and motion are in world units (metres in MATCH); nothing here depends on the unit.

Positions are independent, so callers can split them into chunks freely. All of them go through in one call:
computed in float32 (also under autocast), 1M positions with 12 cameras take about 1 s and 3.2 GB peak on an
RTX 4090, or 2 s on the CPU.
"""
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from match.utils.geo_util import invert_c2w


class Cameras(NamedTuple):
    """Calibrated cameras in the conventions above; (B, V, ...) where a batch of them is rendered."""
    C2W: Tensor       # (V, 4, 4) camera to world
    fxfycxcy: Tensor  # (V, 4) normalised by width and height


class SceneFlow(NamedTuple):
    motion: Tensor       # (N, 3) motion from frame t to t+1; zero wherever confidence is zero
    confidence: Tensor   # (N,) in [0, 1]; zero below `min_inliers` agreeing cameras
    inliers: Tensor      # (V, N) bool, the agreeing cameras: those the motion was solved from
    residual_px: Tensor  # (N,) RMS reprojection error over the agreeing cameras, in pixels


class _Projection(NamedTuple):
    pixels: Tensor     # (V, N, 2)
    depth: Tensor      # (V, N)
    jacobian: Tensor   # (V, N, 2, 3) d pixels / d world position


def project(points: Tensor, cameras: Cameras, height: int, width: int) -> tuple[Tensor, Tensor]:
    """Pinhole projection of each camera's own world points (V, N, 3) into that camera (V of them), in the
    conventions above; pass points.expand(V, -1, -1) to project the same points into every camera.

    Returns (pixels (V, N, 2), the points in camera space (V, N, 3)). Pixels of points at z <= 0 are meaningless
    (or not finite); callers mask them by the camera-space z.
    """
    w2c = invert_c2w(cameras.C2W)
    cam = torch.einsum('vij,vnj->vni', w2c[:, :3, :3], points) + w2c[:, None, :3, 3]
    x, y, z = cam.unbind(-1)
    fx, fy, cx, cy = (cameras.fxfycxcy * cameras.fxfycxcy.new_tensor([width, height, width, height])).T[..., None]
    return torch.stack([fx * x / z + cx, fy * y / z + cy], dim=-1), cam


def _project(points: Tensor, cameras: Cameras, height: int, width: int) -> _Projection:
    """The same points (N, 3) projected into every camera, with the projection's Jacobian."""
    pixels, cam = project(points.expand(cameras.C2W.shape[0], -1, -1), cameras, height, width)
    x, y, z = cam.unbind(-1)
    fx, fy = (cameras.fxfycxcy[:, :2] * cameras.fxfycxcy.new_tensor([width, height])).T[..., None]
    R = cameras.C2W[:, :3, :3].transpose(-1, -2)  # world to camera
    zero = torch.zeros_like(z)
    d_pixels_d_cam = torch.stack([
        torch.stack([fx / z, zero, -fx * x / z ** 2], dim=-1),
        torch.stack([zero, fy / z, -fy * y / z ** 2], dim=-1),
    ], dim=-2)
    return _Projection(pixels, z, d_pixels_d_cam @ R[:, None])


def _sample(flow: Tensor, pixels: Tensor) -> Tensor:
    """Bilinear samples of (V, 2, H, W) flow at (V, N, 2) pixel coordinates -> (V, N, 2)."""
    height, width = flow.shape[-2:]
    grid = torch.stack([2 * pixels[..., 0] / width - 1, 2 * pixels[..., 1] / height - 1], dim=-1)
    sampled = F.grid_sample(flow, grid[:, :, None], mode='bilinear', padding_mode='border', align_corners=False)
    return sampled[..., 0].transpose(1, 2)


def _solve_motion(points, next_cameras, targets, weights, height, width, iterations):
    """Gauss-Newton on the weighted squared reprojection error at frame t+1 -> motion (N, 3), residual (V, N)."""
    motion = torch.zeros_like(points)
    eye = torch.eye(3, dtype=points.dtype, device=points.device)
    for _ in range(iterations):
        projection = _project(points + motion, next_cameras, height, width)
        residual = targets - projection.pixels
        J = projection.jacobian
        JtW = J.transpose(-1, -2) * weights[..., None, None]
        A = (JtW @ J).sum(0)
        b = (JtW @ residual[..., None]).sum(0)[..., 0]
        # A tiny ridge keeps A invertible for positions with too few cameras; their weights then give b = 0.
        ridge = 1e-9 * A.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)
        motion = motion + torch.linalg.solve(A + ridge[:, None, None] * eye, b)
    residual = (targets - _project(points + motion, next_cameras, height, width).pixels).norm(dim=-1)
    return motion, residual


def _widest_ray_angle(points: Tensor, cameras: Cameras, mask: Tensor) -> Tensor:
    """(N,) widest angle in radians between rays from the masked cameras' centres to each point."""
    rays = F.normalize(points[None] - cameras.C2W[:, None, :3, 3], dim=-1)  # (V, N, 3)
    min_cos = torch.ones(points.shape[0], dtype=points.dtype, device=points.device)
    for v in range(rays.shape[0]):
        cos = (rays[v][None] * rays).sum(-1)
        cos = torch.where(mask[v][None] & mask, cos, torch.ones_like(cos))
        min_cos = torch.minimum(min_cos, cos.min(0).values)
    return torch.arccos(min_cos.clamp(-1, 1))


@torch.autocast('cuda', enabled=False)
def triangulate_scene_flow(points: Tensor, cameras: Cameras, next_cameras: Cameras, flow: Tensor,
                           visible: Tensor, *, inlier_threshold_px: float = 1.0, min_inliers: int = 3,
                           full_confidence_inliers: int = 6, residual_scale_px: float = 0.5, full_confidence_angle_deg: float = 30.0,
                           iterations: int = 3) -> SceneFlow:
    """Triangulates each position's 3D motion from frame t to t+1 out of each camera's 2D flow.

    Args:
        points: (N, 3) reference positions at frame t.
        cameras, next_cameras: the V cameras at frames t and t+1.
        flow: (V, 2, H, W) each camera's flow from frame t to t+1, in pixels.
        visible: (V, N) bool, whether each camera sees each position. Cameras that don't, and positions that
            project behind a camera or outside its image, are left out of that position's triangulation.
        inlier_threshold_px: outlier rejection across cameras. The motion is solved from all cameras left in,
            and the camera with the largest reprojection error is dropped while that error exceeds this.
        min_inliers: confidence is zero with fewer agreeing cameras than this.
        full_confidence_inliers, residual_scale_px, full_confidence_angle_deg: confidence is the product of
            min(1, (inliers - 2) / (full_confidence_inliers - 2)), exp(-(residual / residual_scale_px)^2 / 2)
            and min(1, widest ray angle / full_confidence_angle_deg).
        iterations: Gauss-Newton steps; projection is nearly linear over one frame pair's motion.
    """
    dtype = torch.float32
    points = points.to(dtype)
    cameras = Cameras(*(x.to(dtype=dtype, device=points.device) for x in cameras))
    next_cameras = Cameras(*(x.to(dtype=dtype, device=points.device) for x in next_cameras))
    flow = flow.to(dtype=dtype, device=points.device)
    height, width = flow.shape[-2:]

    start = _project(points, cameras, height, width)
    in_image = ((start.depth > 0) & (start.pixels[..., 0] >= 0) & (start.pixels[..., 0] <= width)
                & (start.pixels[..., 1] >= 0) & (start.pixels[..., 1] <= height))
    inliers = visible.to(points.device) & in_image
    targets = start.pixels + _sample(flow, start.pixels)

    # Each position drops at most one camera per pass and, once it drops none, keeps its solution, so V + 1
    # passes always end on a solve from the final agreeing cameras.
    for _ in range(inliers.shape[0] + 1):
        motion, residual = _solve_motion(points, next_cameras, targets, inliers.to(dtype), height, width,
                                         iterations)
        worst_residual, worst_camera = torch.where(inliers, residual, torch.zeros_like(residual)).max(0)
        drop = (worst_residual > inlier_threshold_px) & (inliers.sum(0) >= min_inliers)
        if not drop.any():
            break
        inliers[worst_camera[drop], drop.nonzero()[:, 0]] = False

    count = inliers.sum(0)
    residual_px = ((residual ** 2 * inliers).sum(0) / count.clamp_min(1)).sqrt()
    angle = _widest_ray_angle(points + motion, next_cameras, inliers)
    confidence = (((count - 2) / (full_confidence_inliers - 2)).clamp(0, 1)
                  * torch.exp(-0.5 * (residual_px / residual_scale_px) ** 2)
                  * (angle / math.radians(full_confidence_angle_deg)).clamp(max=1))
    confidence = torch.where(count >= min_inliers, confidence, torch.zeros_like(confidence))
    motion = torch.where(confidence[:, None] > 0, motion, torch.zeros_like(motion))
    return SceneFlow(motion, confidence, inliers, residual_px)


def sample_at_points(maps: Tensor, points: Tensor, cameras: Cameras):
    """Each camera's per-pixel map (V, C, H, W) read at the pixel each position (N, 3) projects into.

    Nearest pixel, so no value mixes two surfaces across an edge. Returns (values (V, N, C), depth (V, N): the
    positions' camera-space z, in_image (V, N) bool: in front of the camera and inside its image; values are 0
    elsewhere).
    """
    height, width = maps.shape[-2:]
    cameras = Cameras(*(x.to(dtype=points.dtype, device=points.device) for x in cameras))
    projection = _project(points, cameras, height, width)
    column, row = projection.pixels.floor().long().unbind(-1)
    in_image = (projection.depth > 0) & (column >= 0) & (column < width) & (row >= 0) & (row < height)
    index = (row.clamp(0, height - 1) * width + column.clamp(0, width - 1))  # (V, N)
    flat = maps.to(points.device).flatten(2)  # (V, C, H*W)
    values = torch.gather(flat, 2, index[:, None].expand(-1, flat.shape[1], -1)).transpose(1, 2)
    values = torch.where(in_image[..., None], values, torch.zeros_like(values))
    return values, projection.depth, in_image


def depth_visibility(points: Tensor, cameras: Cameras, depth: Tensor, alpha: Tensor, *,
                     tolerance: float = 0.005, alpha_min: float = 0.5) -> Tensor:
    """(V, N) bool: whether each camera sees each position, by comparing its depth with a depth render.

    A camera sees a position when the position projects into its image onto a drawn pixel (rendered alpha above
    alpha_min) whose rendered depth is within `tolerance` of the position's own depth, either way: a position
    behind the drawn surface is hidden by it, and one well in front of it is too transparent to have drawn it.

    points: (N, 3) at the rendered frame, in world units. cameras: the V cameras the depth was rendered from.
    depth: (V, 1, H, W) camera-space z of the drawn surface, world units (e.g. render_motion's 'depth').
    alpha: (V, 1, H, W) the render's opacity. tolerance: in world units (default 5 mm in MATCH's metres).
    """
    with torch.autocast('cuda', enabled=False):
        points = points.float()
        values, point_depth, in_image = sample_at_points(torch.cat([depth, alpha], 1).float(), points, cameras)
        surface_depth, surface_alpha = values.unbind(-1)
        return in_image & (surface_alpha > alpha_min) & ((point_depth - surface_depth).abs() <= tolerance)


def render_with_visibility(renderer, gaussians: dict, cameras: Cameras, height: int, width: int, *,
                           tolerance: float = 0.005, alpha_min: float = 0.5) -> tuple[dict, Tensor]:
    """Masked Gaussians (1, 1, C, L, 1) rendered from the cameras (H x W pixels, on white), and which of the cameras
    see each texel, by depth_visibility against that render's depth.

    Returns (render_motion's outputs (1, V, ...) on the Gaussians' device, visible (V, L) bool on the CPU).
    """
    from match.models.gsplat_renderer.motion import drawn_xyz, render_motion

    device = gaussians['xyz'].device
    cameras = Cameras(*(x.to(device=device, dtype=torch.float32) for x in cameras))
    out = render_motion(renderer, gaussians, Cameras(*(x[None] for x in cameras)), height, width)
    points = drawn_xyz(gaussians)[0, 0, :, :, 0].T
    visible = depth_visibility(points, cameras, out['depth'][0], out['alpha'][0], tolerance=tolerance,
                               alpha_min=alpha_min)
    return out, visible.cpu()


def rendered_visibility(renderer, gaussians: dict, cameras: Cameras, height: int, width: int, *,
                        tolerance: float = 0.005, alpha_min: float = 0.5) -> Tensor:
    """(V, L) bool on the CPU: which of the cameras see each texel of masked Gaussians (1, 1, C, L, 1), by
    depth_visibility against a depth render of the same Gaussians from those cameras (H x W pixels)."""
    return render_with_visibility(renderer, gaussians, cameras, height, width, tolerance=tolerance,
                                  alpha_min=alpha_min)[1]
