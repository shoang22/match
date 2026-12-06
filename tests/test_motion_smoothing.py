"""Smoothing each texel's motion over its UV neighbourhood (frame_pairs.uv_smoothed and with_smoothed_motion).

The RAFT accuracy checks score RAFT against MATCH's exact per-texel motion. RAFT's flow is smooth, so motion that
differs from one texel to the next (MATCH's texel-level jitter) counts as RAFT's error there. Scoring against the
motion averaged over a few texels takes that jitter out of the score. Averaging stays within each face area, so lip
and teeth motion don't mix.
Run: CUDA_VISIBLE_DEVICES= conda run -n match python -m pytest -q tests/test_motion_smoothing.py
"""
import pytest
import torch

from match.sequence_eval.frame_pairs import MotionFrame, uv_smoothed, with_smoothed_motion
from match.utils.scene_flow_util import Cameras

H = W = 8
UV_MASK = torch.ones(H, W, dtype=torch.bool)
L = H * W
ROWS, COLS = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
ROWS, COLS = ROWS.flatten(), COLS.flatten()  # each texel's UV cell, row-major like the masked texels
INTERIOR = (ROWS > 0) & (ROWS < H - 1) & (COLS > 0) & (COLS < W - 1)
CHECKER = ((ROWS + COLS) % 2 * 2 - 1).double()  # +1 and -1 alternating between UV neighbours


def test_a_neighbourhood_of_one_leaves_the_motion_as_it_is():
    values = torch.randn(L, 3, dtype=torch.float64)
    assert torch.equal(uv_smoothed(values, UV_MASK, 1), values)


def test_motion_that_is_the_same_or_changes_linearly_across_the_uv_grid_is_kept():
    constant = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64).expand(L, 3)
    linear = torch.stack([ROWS * 0.3, COLS * -0.2, ROWS + COLS], dim=1).double()

    assert torch.allclose(uv_smoothed(constant, UV_MASK, 3), constant)
    assert torch.allclose(uv_smoothed(linear, UV_MASK, 3)[INTERIOR], linear[INTERIOR])


def test_motion_that_alternates_between_neighbouring_texels_mostly_averages_out():
    values = torch.stack([1.0 + 0.5 * CHECKER, torch.zeros(L), torch.zeros(L)], dim=1)

    smoothed = uv_smoothed(values, UV_MASK, 3)

    # 5 of a 3 x 3 neighbourhood share the centre's sign, 4 have the other: the alternation shrinks to 1/9 of itself
    assert torch.allclose(smoothed[INTERIOR, 0], 1.0 + 0.5 * CHECKER[INTERIOR] / 9)


def test_cells_without_a_texel_dont_count():
    uv_mask = UV_MASK.clone()
    uv_mask[0, 0] = False  # the corner cell has no texel; the texel at (0, 1) averages its 5 present neighbours
    values = torch.zeros(L - 1, 1, dtype=torch.float64)
    values[0] = 6.0  # the texel at (0, 1), the first masked cell

    smoothed = uv_smoothed(values, uv_mask, 3)

    assert smoothed[0, 0] == pytest.approx(6.0 / 5)


def test_each_face_area_is_averaged_over_its_own_texels():
    left = COLS < W // 2
    values = torch.where(left, 1.0, 5.0)[:, None].double()

    smoothed = uv_smoothed(values, UV_MASK, 3, groups=[left])

    assert torch.allclose(smoothed, values)  # neither side borrows from the other, the texels in no area included


def test_the_later_frame_gets_the_earlier_positions_plus_the_smoothed_motion():
    earlier_xyz = torch.randn(L, 3)
    motion = torch.stack([0.01 + 0.002 * CHECKER, torch.zeros(L), torch.zeros(L)], dim=1).float()
    cameras = Cameras(torch.eye(4)[None], torch.tensor([[1.0, 1.0, 0.5, 0.5]]))

    def frame(frame_id, xyz):
        return MotionFrame(frame_id=frame_id, gaussians={'xyz': xyz.T[None, None, :, :, None], 'rgb': torch.ones(1)},
                           camera_ids=['1'], cameras=cameras, images=torch.zeros(1, 3, 4, 4))

    earlier, later = frame('1', earlier_xyz), frame('2', earlier_xyz + motion)

    smoothed = with_smoothed_motion(earlier, later, UV_MASK, 3)

    moved = smoothed.gaussians['xyz'][0, 0, :, :, 0].T - earlier_xyz
    assert torch.allclose(moved, uv_smoothed(motion.double(), UV_MASK, 3).float(), atol=1e-6)
    assert smoothed.frame_id == '2' and smoothed.gaussians['rgb'] is later.gaussians['rgb']
    assert torch.equal(later.gaussians['xyz'][0, 0, :, :, 0].T, earlier_xyz + motion)  # the frame itself unchanged
