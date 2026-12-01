"""Motion rendering with the Gaussian renderer: extra per-texel channels and the per-pixel motion of each texel.

CUDA tests on the surfel plane (tests/surfel_plane.py), whose motion is known without the renderer.
"""
import pytest
import torch

from match.models.gsplat_renderer.gsplat_renderer import GSplatRenderer
from match.models.gsplat_renderer.motion import MotionTarget, render_motion
from surfel_plane import FXFYCXCY, H, W, Z, camera, plane

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='the Gaussian rasterizer needs CUDA')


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
