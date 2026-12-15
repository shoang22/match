"""The canonical-appearance probe's take mean, freezing and per-region scores (#95). CPU, no data.
Run: CUDA_VISIBLE_DEVICES= conda run -n match python -m pytest -q tests/test_take_mean.py
"""
import math

import pytest
import torch

from match.sequence_eval import take_mean
from match.utils import metric_util


def frame(value, L=4):
    return {'xyz': torch.full((1, 1, 3, L, 1), float(value)), 'rgb': torch.full((1, 1, 3, L, 1), float(value)),
            'scale': torch.full((1, 1, 3, L, 1), 2.0 * value), 'opacity': torch.full((1, 1, 1, L, 1), 0.1 * value),
            'rotation': torch.ones(1, 1, 4, L, 1)}


def test_take_mean_and_std_over_frames():
    acc = take_mean.TakeMean()
    for v in (1, 2, 3):
        acc.add(frame(v))
    mean, std = acc.mean(), acc.std()
    assert torch.allclose(mean['rgb'], torch.full_like(mean['rgb'], 2.0))
    assert torch.allclose(mean['opacity'], torch.full_like(mean['opacity'], 0.2))
    assert torch.allclose(std['scale'], torch.full_like(std['scale'], 2.0 * math.sqrt(2 / 3)))
    assert set(mean) == set(take_mean.FREEZABLE)


def test_take_mean_refuses_a_frame_of_another_shape():
    acc = take_mean.TakeMean()
    acc.add(frame(1, L=4))
    with pytest.raises(ValueError):
        acc.add(frame(1, L=5))


def test_freeze_replaces_only_the_named_attributes():
    acc = take_mean.TakeMean()
    for v in (1, 3):
        acc.add(frame(v))
    f = frame(3)
    frozen = take_mean.freeze(f, acc.mean(), ('opacity',))
    assert torch.allclose(frozen['opacity'], torch.full_like(f['opacity'], 0.2))
    for key in ('xyz', 'rgb', 'scale', 'rotation'):
        assert frozen[key] is f[key]
    assert f['opacity'].max() == pytest.approx(0.3)  # the frame itself is untouched


def test_every_variant_freezes_known_attributes():
    assert take_mean.VARIANTS['per_frame'] == ()
    for keys in take_mean.VARIANTS.values():
        assert set(keys) <= set(take_mean.FREEZABLE)


def test_region_pixels_need_weight_coverage_and_foreground():
    weights = torch.tensor([[[0.9, 0.9], [0.2, 0.9]]])  # one region
    alpha = torch.tensor([[[1.0, 0.3], [1.0, 1.0]]])
    foreground = torch.tensor([[[1.0, 1.0], [1.0, 0.0]]])
    regions = take_mean.region_pixels(weights, alpha, foreground, ['mouth'])
    assert regions.masks['overall'].tolist() == [[True, True], [True, False]]
    assert regions.masks['covered'].tolist() == [[True, False], [True, False]]
    assert regions.masks['mouth'].tolist() == [[True, False], [False, False]]


def test_scores_by_region_match_the_masked_scores_on_the_whole_foreground():
    g = torch.Generator().manual_seed(0)
    real = torch.rand(3, 32, 32, generator=g)
    pred = (real + 0.05 * torch.randn(3, 32, 32, generator=g)).clamp(0, 1)
    fg = torch.zeros(1, 32, 32)
    fg[:, 4:28, 4:28] = 1
    regions = take_mean.RegionPixels({'overall': fg[0] > 0.5, 'tiny': torch.zeros(32, 32, dtype=torch.bool)})
    scores = take_mean.scores_by_region(pred, real, fg, regions, lpips_nets=())
    assert scores['overall']['psnr'] == pytest.approx(metric_util.masked_psnr(pred, real, fg), rel=1e-5)
    assert scores['overall']['ssim'] == pytest.approx(metric_util.masked_ssim(pred, real, fg), rel=1e-5)
    assert scores['overall']['n_pixels'] == 24 * 24
    assert math.isnan(scores['tiny']['psnr']) and scores['tiny']['n_pixels'] == 0


def test_composite_on_white():
    image = torch.zeros(3, 2, 2)
    fg = torch.tensor([[[1.0, 0.0], [0.5, 1.0]]])
    out = take_mean.composite_on_white(image, fg)
    assert out[0].tolist() == [[0.0, 1.0], [0.5, 0.0]]
