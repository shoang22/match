"""Motion rendering with the Gaussian renderer: extra per-texel channels and the per-pixel motion of each texel.

CUDA tests on a synthetic scene whose answer is known without the renderer: a plane of opaque surfels facing a
pinhole camera, at depth Z. Shifting every texel by (dx, dy, 0) moves its image by (fx dx / Z, fy dy / Z) pixels;
a head crop that moves by (sx, sy) pixels between the frames adds (-sx, -sy) to that.
"""
import pytest
import torch

from match.models.gsplat_renderer.gsplat_renderer import GSplatRenderer
from match.models.gsplat_renderer.motion import MotionTarget, render_motion

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='the Gaussian rasterizer needs CUDA')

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


def render(gaussians, bg_color=(1.0, 1.0, 1.0), **kwargs):
    C2W, fxfycxcy = camera()
    return GSplatRenderer(twoDgs=True).render(gaussians, C2W, fxfycxcy, H, W, bg_color=bg_color, **kwargs)


def opaque(out, threshold=0.99):
    return out['alpha'][0, 0, 0] > threshold


def test_extra_channels_leave_the_image_alpha_and_normal_unchanged():
    gaussians = plane(x_range=(-0.7, 0.0))  # left half of the image only, so the background shows
    features = torch.randn(1, 1, 5, gaussians['xyz'].shape[-2], 1, device='cuda')

    plain, with_features = render(gaussians), render(gaussians, features=features)

    for key in ('image', 'alpha', 'normal'):
        torch.testing.assert_close(with_features[key], plain[key], atol=1e-6, rtol=0)
    assert 'features' not in plain
    assert with_features['features'].shape == (1, 1, 5, H, W)


@pytest.mark.parametrize('bg_color', [(1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (0.3, 0.9, 0.1)])
def test_extra_channels_are_divided_by_opacity_on_a_zero_background(bg_color):
    gaussians = plane(x_range=(-0.7, 0.0))
    value = torch.tensor([2.0, -3.0, 0.5], device='cuda')
    features = value[None, None, :, None, None].expand(1, 1, 3, gaussians['xyz'].shape[-2], 1)

    out = render(gaussians, bg_color=bg_color, features=features)

    alpha, rendered = out['alpha'][0, 0, 0], out['features'][0, 0]
    covered, empty = alpha > 0.05, alpha < 1e-4
    assert covered.sum() > 100 and empty.sum() > 100
    # Wherever a texel contributes, even partly (the plane's edge), the channel is the texels' value: the
    # background never leaks in and the partial coverage is divided out.
    torch.testing.assert_close(rendered[:, covered], value[:, None].expand(3, int(covered.sum())),
                               atol=1e-4, rtol=1e-4)
    assert rendered[:, empty].abs().max() == 0


def shifted(gaussians, shift):
    """The texels' positions moved by shift (dx, dy, dz) world units, in the layout of gaussians['xyz']."""
    return gaussians['xyz'] + torch.tensor(shift, device='cuda')[None, None, :, None, None]


def motion(gaussians, xyz_next, crop_shift_px=(0.0, 0.0)):
    """Renders frame t's Gaussians with the texels' motion into frame t+1, whose head crop moved by crop_shift_px."""
    C2W, fxfycxcy = camera()
    C2W_next, fxfycxcy_next = camera(crop_shift_px)
    return render_motion(GSplatRenderer(twoDgs=True), gaussians, C2W, fxfycxcy, H, W,
                         targets=[MotionTarget(xyz_next, C2W_next, fxfycxcy_next)])


@pytest.mark.parametrize('shift, crop_shift_px', [
    ((0.03, 0.0, 0.0), (0.0, 0.0)),
    ((-0.02, 0.05, 0.0), (0.0, 0.0)),
    ((0.03, -0.01, 0.0), (7.0, -4.0)),
])
def test_every_texel_shifted_sideways_renders_as_the_shift_projected_into_the_camera(shift, crop_shift_px):
    gaussians = plane()
    fx_px, fy_px = FXFYCXCY[0] * W, FXFYCXCY[1] * H  # 64, 60

    out = motion(gaussians, shifted(gaussians, shift), crop_shift_px)

    (flow,) = out['flow']
    assert flow.shape == (1, 1, 2, H, W)
    on_plane = opaque(out)
    assert on_plane.all()  # the plane fills the image
    expected = (fx_px * shift[0] / Z - crop_shift_px[0], fy_px * shift[1] / Z - crop_shift_px[1])
    for c in range(2):
        torch.testing.assert_close(flow[0, 0, c], torch.full((H, W), expected[c], device='cuda'),
                                   atol=1e-3, rtol=0)
    torch.testing.assert_close(out['depth'][0, 0, 0], torch.full((H, W), Z, device='cuda'), atol=1e-5, rtol=0)


def test_texels_moving_away_from_the_camera_shrink_towards_the_principal_point():
    gaussians = plane()
    dz = 0.1
    fx, fy, cx, cy = FXFYCXCY[0] * W, FXFYCXCY[1] * H, FXFYCXCY[2] * W, FXFYCXCY[3] * H

    out = motion(gaussians, shifted(gaussians, (0.0, 0.0, dz)))

    # A plane point that projects to (u, v) at depth Z projects to c + ((u, v) - c) Z / (Z + dz) at Z + dz.
    # (u, v) is where the pixel's texel centres project, not the pixel centre: where surfels at one depth
    # overlap, the first in the rasterizer's order hides the rest, so the centres sit off the pixel centre.
    centre = render(gaussians, features=gaussians['xyz'])['features'][0, 0]
    u, v = cx + fx * centre[0] / centre[2], cy + fy * centre[1] / centre[2]
    shrink = Z / (Z + dz) - 1
    (flow,) = out['flow']
    torch.testing.assert_close(flow[0, 0, 0], (u - cx) * shrink, atol=1e-3, rtol=0)
    torch.testing.assert_close(flow[0, 0, 1], (v - cy) * shrink, atol=1e-3, rtol=0)


def test_motion_is_zero_where_no_texel_is_drawn():
    gaussians = plane(x_range=(-0.7, 0.0))

    out = motion(gaussians, shifted(gaussians, (0.03, 0.0, 0.0)))

    empty = out['alpha'][0, 0, 0] < 1e-4
    assert empty.sum() > 100
    (flow,) = out['flow']
    assert torch.isfinite(flow).all() and torch.isfinite(out['depth']).all()
    assert flow[0, 0][:, empty].abs().max() == 0
