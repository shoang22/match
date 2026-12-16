"""A scene whose motion is known without the renderer: a plane of opaque surfels facing a pinhole camera at depth Z.

Shifting every texel by (dx, dy, 0) moves its image by (fx dx / Z, fy dy / Z) pixels; a head crop that moves by
(sx, sy) pixels between the frames adds (-sx, -sy) to that. Shared by the motion-rendering and RAFT-check tests.
"""
import torch

H, W = 48, 64
Z = 1.0  # plane depth, world units (metres)
FXFYCXCY = (1.0, 1.25, 0.5, 0.5)  # normalised by W, H: fx = fy = 64 px, principal point at the image centre
SPACING = 0.01  # surfel spacing on the plane; one pixel is 1/64 world units at Z = 1


def plane(x_range=(-0.7, 0.7), y_range=(-0.6, 0.6), colour=(0.2, 0.5, 0.8)):
    """Opaque surfels on the plane z = Z facing the camera, as masked Gaussians (1, 1, C, L, 1) on CUDA."""
    xs = torch.arange(x_range[0], x_range[1] + 1e-9, SPACING)
    ys = torch.arange(y_range[0], y_range[1] + 1e-9, SPACING)
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    n = gx.numel()
    xyz = torch.stack([gx.flatten(), gy.flatten(), torch.full((n,), Z)])
    params = {
        'xyz': xyz,
        'rgb': torch.tensor(colour)[:, None].expand(3, n),
        'scale': torch.tensor([SPACING, SPACING, 1e-4])[:, None].expand(3, n),
        'rotation': torch.tensor([1.0, 0.0, 0.0, 0.0])[:, None].expand(4, n),
        'opacity': torch.ones(1, n),
        'uv': torch.zeros(2, n),
    }
    return {k: v.contiguous()[None, None, :, :, None].cuda() for k, v in params.items()}


def camera(crop_shift_px=(0.0, 0.0)):
    """C2W (1, 1, 4, 4) at the origin looking down +z, and fxfycxcy (1, 1, 4) of a crop moved by crop_shift_px."""
    fx, fy, cx, cy = FXFYCXCY
    fxfycxcy = torch.tensor([fx, fy, cx - crop_shift_px[0] / W, cy - crop_shift_px[1] / H])
    return torch.eye(4)[None, None].cuda(), fxfycxcy[None, None].cuda()
