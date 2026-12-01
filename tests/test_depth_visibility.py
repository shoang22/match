"""Which cameras see which texels, by comparing each texel's depth with a depth render (spec #47, ticket #55).

The sliding diagnostic's 3D view and the scene-flow target build from pretrained MATCH both leave a camera out of a
texel's triangulation when the camera doesn't see it. Visibility comes from the texel's depth against a depth render
of the same model from that camera.
"""
import pytest
import torch

from match.utils.scene_flow_util import Cameras, depth_visibility, rendered_visibility

H, W = 48, 64
FXFYCXCY = torch.tensor([1.0, 1.25, 0.5, 0.5])  # fx = fy = 64 px, principal point at the image centre


def camera_at(x):
    C2W = torch.eye(4)
    C2W[0, 3] = x
    return C2W


def test_a_camera_sees_points_on_its_drawn_surface_only():
    # One camera at the origin looking down +z at a surface drawn at depth 1 everywhere but the left 8 columns.
    cameras = Cameras(camera_at(0.0)[None], FXFYCXCY[None])
    depth = torch.ones(1, 1, H, W)
    alpha = torch.ones(1, 1, H, W)
    alpha[..., :8] = 0.0
    points = torch.tensor([
        [0.0, 0.0, 1.0],      # on the surface
        [0.1, -0.1, 1.004],   # 4 mm behind it: within the tolerance
        [0.0, 0.0, 1.02],     # 2 cm behind it: hidden
        [0.0, 0.0, 0.9],      # 10 cm in front of it: it would have drawn the surface
        [-0.4, 0.0, 1.0],     # on the undrawn left columns (pixel x = 6.4)
        [0.6, 0.0, 1.0],      # outside the image
        [0.0, 0.0, -1.0],     # behind the camera
    ])

    visible = depth_visibility(points, cameras, depth, alpha, tolerance=0.005)

    assert visible.tolist() == [[True, True, False, False, False, False, False]]


def test_each_camera_compares_with_its_own_depth_render():
    # Camera 1 is 0.5 m to the right and its render shows a surface at depth 2: only it sees the far point.
    cameras = Cameras(torch.stack([camera_at(0.0), camera_at(0.5)]), FXFYCXCY.expand(2, 4))
    depth = torch.stack([torch.ones(1, H, W), torch.full((1, H, W), 2.0)])
    points = torch.tensor([[0.2, 0.0, 1.0], [0.2, 0.0, 2.0]])

    visible = depth_visibility(points, cameras, depth, torch.ones(2, 1, H, W))

    assert visible.tolist() == [[True, False], [False, True]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the Gaussian rasterizer needs CUDA')
def test_texels_hidden_behind_a_nearer_surface_are_not_visible():
    import surfel_plane
    from match.models.gsplat_renderer.gsplat_renderer import GSplatRenderer

    # The surfel plane at z = 1 and a small square of surfels in front of it at z = 0.9, |x|, |y| <= 0.2, seen by
    # a camera at the origin and one 0.5 m to its right.
    back = surfel_plane.plane()
    front = surfel_plane.plane(x_range=(-0.2, 0.2), y_range=(-0.2, 0.2))
    front['xyz'] = front['xyz'] - torch.tensor([0.0, 0.0, 0.1], device='cuda')[None, None, :, None, None]
    gaussians = {k: torch.cat([back[k], front[k]], dim=3) for k in back}
    n_back = back['xyz'].shape[3]
    cameras = Cameras(torch.stack([camera_at(0.0), camera_at(0.5)]), FXFYCXCY.expand(2, 4))

    visible = rendered_visibility(GSplatRenderer(twoDgs=True), gaussians, cameras, H, W)

    xyz = gaussians['xyz'][0, 0, :, :, 0].T.cpu()
    x, y, z = xyz.unbind(1)
    for v, centre in enumerate((0.0, 0.5)):
        # Where each texel's ray from camera v crosses z = 0.9; behind the square there for a back texel.
        x_at_front, y_at_front = centre + 0.9 * (x - centre), 0.9 * y
        in_image = ((x - centre).abs() / z < 0.5 - 0.03) & (y.abs() / z < 0.4 - 0.03)  # half the field of view
        clearly_behind = (x_at_front.abs() < 0.2 - 0.03) & (y_at_front.abs() < 0.2 - 0.03)
        clearly_beside = (x_at_front.abs() > 0.2 + 0.03) | (y_at_front.abs() > 0.2 + 0.03)
        is_back = torch.arange(len(xyz)) < n_back
        hidden = is_back & clearly_behind & in_image
        seen = (is_back & clearly_beside & in_image) | (~is_back & in_image)
        assert hidden.sum() > 100 and seen.sum() > 1000
        assert not visible[v][hidden].any()
        assert visible[v][seen].all()
