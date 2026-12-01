"""Scene-flow triangulation on the synthetic calibrated capture's 12-camera rig (seam 3 of spec #47).

The scene is a patch of a plane facing the rig that moves rigidly between two frames. Each camera's dense 2D
flow is computed from that motion independently of the module: for every pixel, intersect its ray with the
plane, move the hit point, and project it into the camera at the next frame. Positions and motion are in the
rig's calibration units (mm); flow is in pixels; the module must not care about either.
"""
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from match.utils import scene_flow_util
from tests.synthetic_capture import HEAD_CENTER_MM, NATIVE_HEIGHT, NATIVE_WIDTH, make_rig

N = 400
V = 12
# A head-like motion between two frames at 7.5 fps: 3 degrees about a tilted axis through the patch, plus 4 mm.
MOTION_ROTATION = Rotation.from_rotvec(np.deg2rad(3.0) * np.array([0.3, 0.9, 0.3]) / np.linalg.norm([0.3, 0.9, 0.3]))
MOTION_TRANSLATION = np.array([2.5, -1.5, 3.0])
# The head crop moves between frames, so each camera's principal point at the next frame is shifted.
CROP_SHIFT_PX = np.array([3.0, -2.0])
PLANE_Z = HEAD_CENTER_MM[2]  # the plane z = PLANE_Z faces every camera of the rig


def move(points):
    return MOTION_ROTATION.apply(points - HEAD_CENTER_MM) + HEAD_CENTER_MM + MOTION_TRANSLATION


def patch_points(seed=0):
    """(N, 3) points on the plane within 33 mm of the head center, inside every camera's image, and at least
    3 mm left or right of it so that flow sampled at a point never straddles the patch's two halves."""
    xy = np.random.default_rng(seed).uniform(-30, 30, size=(N, 2))
    xy[:, 0] += 3 * np.sign(xy[:, 0])
    return np.concatenate([xy + HEAD_CENTER_MM[:2], np.full((N, 1), PLANE_Z)], axis=1)


def on_left(points):
    return points[..., 0] < HEAD_CENTER_MM[0]


def shifted(camera):
    K = camera.K.copy()
    K[:2, 2] += CROP_SHIFT_PX
    return type(camera)(K=K, R=camera.R, t=camera.t, aspect_ratio=camera.aspect_ratio, dist=camera.dist)


def dense_flow(camera, next_camera, motion=move):
    """(2, H, W) flow in pixels from frame t to t+1, for the pixel with OpenCV centre (i, j) at index [:, j, i]."""
    i, j = np.meshgrid(np.arange(NATIVE_WIDTH), np.arange(NATIVE_HEIGHT))
    pixels = np.stack([i, j, np.ones_like(i)], axis=-1).reshape(-1, 3).astype(np.float64)
    rays = pixels @ np.linalg.inv(camera.K).T @ camera.R  # world-space directions
    center = camera.center
    hit = center + rays * ((PLANE_Z - center[2]) / rays[:, 2])[:, None]
    flow = next_camera.project(motion(hit)) - pixels[:, :2]
    return flow.reshape(NATIVE_HEIGHT, NATIVE_WIDTH, 2).transpose(2, 0, 1)


def match_cameras(cameras):
    """The rig in MATCH's batch format: camera-to-world (V, 4, 4) and fx, fy, cx, cy normalised by W, H, with
    the top-left pixel's centre at 0.5 (OpenCV puts it at 0)."""
    C2W, fxfycxcy = [], []
    for i in range(V):
        cam = cameras[i]
        w2c = np.eye(4)
        w2c[:3, :3], w2c[:3, 3] = cam.R, cam.t
        C2W.append(np.linalg.inv(w2c))
        fxfycxcy.append([cam.K[0, 0] / NATIVE_WIDTH, cam.K[1, 1] / NATIVE_HEIGHT,
                         (cam.K[0, 2] + 0.5) / NATIVE_WIDTH, (cam.K[1, 2] + 0.5) / NATIVE_HEIGHT])
    return scene_flow_util.Cameras(C2W=torch.tensor(np.stack(C2W), dtype=torch.float32),
                                   fxfycxcy=torch.tensor(fxfycxcy, dtype=torch.float32))


class Capture:
    """Two frames of the synthetic rig looking at the moving patch."""

    def __init__(self):
        self.rig = make_rig()
        self.next_rig = {i: shifted(cam) for i, cam in self.rig.items()}
        self.cameras = match_cameras(self.rig)
        self.next_cameras = match_cameras(self.next_rig)
        self.flow = self.flow_seeing(lambda camera: move)
        points = patch_points()
        self.points = torch.tensor(points, dtype=torch.float32)
        self.true_motion = torch.tensor(move(points) - points, dtype=torch.float32)
        self.visible = torch.ones(V, N, dtype=torch.bool)

    def flow_seeing(self, motion_of_camera):
        """(V, 2, H, W) flow where camera v sees the patch move by `motion_of_camera(v)`."""
        return torch.tensor(np.stack([dense_flow(self.rig[v], self.next_rig[v], motion_of_camera(v))
                                      for v in range(V)]), dtype=torch.float32)

    def triangulate(self, flow=None, visible=None):
        return scene_flow_util.triangulate_scene_flow(
            self.points, self.cameras, self.next_cameras,
            self.flow if flow is None else flow,
            self.visible if visible is None else visible)


@pytest.fixture(scope='module')
def capture():
    return Capture()


def test_recovers_a_known_3d_motion(capture):
    result = capture.triangulate()

    error_mm = (result.motion - capture.true_motion).norm(dim=-1)
    assert capture.true_motion.norm(dim=-1).min() > 2.0  # the motion is not trivially small
    assert error_mm.max() < 0.01
    assert result.inliers.all()
    assert (result.confidence > 0.5).all()


def test_ignores_one_deliberately_corrupted_camera(capture):
    corrupted = 4
    flow = capture.flow.clone()
    flow[corrupted] += torch.tensor([6.0, -4.0])[:, None, None]  # a bad flow: off by 7 px everywhere

    result = capture.triangulate(flow=flow)

    error_mm = (result.motion - capture.true_motion).norm(dim=-1)
    assert error_mm.max() < 0.01
    assert not result.inliers[corrupted].any()
    assert result.inliers[[v for v in range(V) if v != corrupted]].all()
    assert (result.confidence > 0.5).all()


def only(cameras):
    visible = torch.zeros(V, N, dtype=torch.bool)
    visible[list(cameras)] = True
    return visible


def test_three_agreeing_cameras_are_enough(capture):
    result = capture.triangulate(visible=only([0, 3, 6]))

    assert (result.motion - capture.true_motion).norm(dim=-1).max() < 0.01
    assert (result.confidence > 0).all()


def test_returns_zero_confidence_with_fewer_than_3_agreeing_cameras(capture):
    two_cameras = capture.triangulate(visible=only([0, 3]))
    assert (two_cameras.confidence == 0).all()
    assert (two_cameras.motion == 0).all()

    # Five cameras see the patch, but three of them each have a different bad flow, so only two agree.
    flow = capture.flow.clone()
    for camera, offset in [(1, [6.0, 0.0]), (2, [0.0, -6.0]), (5, [-5.0, 5.0])]:
        flow[camera] += torch.tensor(offset)[:, None, None]
    two_agree = capture.triangulate(flow=flow, visible=only([0, 1, 2, 3, 5]))
    assert (two_agree.confidence == 0).all()
    assert (two_agree.inliers.sum(0) < 3).all()


def test_skips_cameras_marked_as_not_seeing_the_point(capture):
    # Each half of the patch is seen by its own four cameras. Every other camera sees that half make a
    # different motion, consistent across those eight cameras, so outlier rejection alone would side with them.
    sees_left, sees_right = [0, 2, 5, 6], [1, 3, 4, 8]

    def wrong(points):
        return points + np.array([-4.0, 3.0, -2.0])

    def motion_of_camera(v):
        def motion(points):
            seen = on_left(points) if v in sees_left else ~on_left(points) if v in sees_right else False
            return np.where(np.asarray(seen)[..., None], move(points), wrong(points))
        return motion

    left = on_left(capture.points)
    visible = torch.zeros(V, N, dtype=torch.bool)
    visible[np.ix_(sees_left, left.numpy())] = True
    visible[np.ix_(sees_right, (~left).numpy())] = True

    result = capture.triangulate(flow=capture.flow_seeing(motion_of_camera), visible=visible)

    assert 0 < left.sum() < N
    assert (result.motion - capture.true_motion).norm(dim=-1).max() < 0.01
    assert torch.equal(result.inliers, visible)
    assert (result.confidence > 0).all()
