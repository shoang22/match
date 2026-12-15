"""Canonical-appearance probe (#95): per-frame MATCH with some Gaussian attributes frozen to their take mean.

A variant replaces each texel's colour, opacity or scale, or all three, with that texel's mean over every frame of
the take, and keeps the per-frame position and rotation. Rendering a variant from the held-out cameras shows how much
replay quality a representation would lose by making those attributes time-independent.

The scores are split by face region. A pixel belongs to a region where at least REGION_WEIGHT_MIN of its blending
weight in the unmodified per-frame render falls on the region's texels, so every variant of a frame is scored on the
same pixels.
"""
from typing import NamedTuple

import torch

from match.utils import metric_util

FREEZABLE = ('rgb', 'opacity', 'scale')
# variant name -> the attributes it freezes to their take mean ('per_frame' is unmodified per-frame MATCH)
VARIANTS = {
    'per_frame': (),
    'rgb': ('rgb',),
    'opacity': ('opacity',),
    'scale': ('scale',),
    'all': ('rgb', 'opacity', 'scale'),
}
# A pixel is in a region when at least this fraction of its blending weight lies on the region's texels, as in the
# sequence evaluation's face areas (match/sequence_eval/frame_pairs.py), and the render covers it (alpha).
REGION_WEIGHT_MIN = 0.5
ALPHA_MIN = 0.5
# Fewer region pixels than this on a frame and camera: no score for that region there (e.g. a closed mouth).
MIN_REGION_PIXELS = 50


class TakeMean:
    """Running per-texel mean and standard deviation over frames of the FREEZABLE attributes, in float64."""

    def __init__(self, keys=FREEZABLE):
        self.keys, self.n, self._sum, self._sumsq = tuple(keys), 0, {}, {}

    def add(self, gaussians: dict):
        for key in self.keys:
            x = gaussians[key].detach().double()
            if key not in self._sum:
                self._sum[key], self._sumsq[key] = torch.zeros_like(x), torch.zeros_like(x)
            elif x.shape != self._sum[key].shape:
                raise ValueError(f'{key} has shape {tuple(x.shape)}, earlier frames {tuple(self._sum[key].shape)}')
            self._sum[key] += x
            self._sumsq[key] += x * x
        self.n += 1

    def mean(self) -> dict:
        if not self.n:
            raise ValueError('No frames added')
        return {key: (s / self.n).float() for key, s in self._sum.items()}

    def std(self) -> dict:
        """Population standard deviation over the frames, per texel and channel."""
        if not self.n:
            raise ValueError('No frames added')
        return {key: (self._sumsq[key] / self.n - (s / self.n) ** 2).clamp_min(0).sqrt().float()
                for key, s in self._sum.items()}


def freeze(gaussians: dict, means: dict, keys) -> dict:
    """A copy of the frame's Gaussians with `keys` replaced by their take means (same dtype and device)."""
    out = dict(gaussians)
    for key in keys:
        out[key] = means[key].to(gaussians[key].device, gaussians[key].dtype).expand_as(gaussians[key])
    return out


class RegionPixels(NamedTuple):
    """The pixels of each region in one view: {name: (H, W) bool}."""
    masks: dict

    def counts(self) -> dict:
        return {name: int(m.sum()) for name, m in self.masks.items()}


def region_pixels(weights: torch.Tensor, alpha: torch.Tensor, foreground: torch.Tensor, names,
                  weight_min=REGION_WEIGHT_MIN, alpha_min=ALPHA_MIN) -> RegionPixels:
    """Each region's pixels in one view.

    weights: (R, H, W) the blending-weighted mean of each region's texel indicator (the renderer's `features`).
    alpha: (1, H, W) or (H, W) rendered opacity. foreground: (1, H, W) or (H, W) mask, > 0.5 is foreground.
    names: R region names. Returns also 'overall' (the foreground) and 'covered' (foreground the render covers).
    """
    fg = foreground.reshape(foreground.shape[-2:]) > 0.5
    covered = fg & (alpha.reshape(alpha.shape[-2:]) >= alpha_min)
    masks = {'overall': fg, 'covered': covered}
    for name, w in zip(names, weights):
        masks[name] = covered & (w >= weight_min)
    return RegionPixels(masks)


def scores_by_region(pred: torch.Tensor, real: torch.Tensor, foreground: torch.Tensor, regions: RegionPixels,
                     lpips_nets=('vgg', 'alex'), min_pixels=MIN_REGION_PIXELS) -> dict:
    """{region: {psnr, ssim, lpips_<net>..., n_pixels}} of pred against real (3, H, W) in [0, 1].

    The SSIM and LPIPS maps are computed once over the whole foreground (background painted black, as the sequence
    evaluation's masked scores) and averaged over each region's pixels, so a region's score sees the same image
    context as the overall score. PSNR is -10 log10 of the MSE over the region's pixels. Regions with fewer than
    min_pixels pixels get NaN scores.
    """
    fg = foreground.reshape(1, *foreground.shape[-2:])
    maps = {'ssim': metric_util.ssim_map(pred, real, fg)}
    for net in lpips_nets:
        maps[f'lpips_{net}'] = metric_util.lpips_map(pred, real, fg, net=net)
    sq_err = ((pred.float() - real.float()) ** 2).mean(dim=0)
    out = {}
    for name, m in regions.masks.items():
        n = int(m.sum())
        if n < min_pixels:
            out[name] = {'psnr': float('nan'), **{k: float('nan') for k in maps}, 'n_pixels': n}
            continue
        mse = sq_err[m].mean().item()
        out[name] = {'psnr': float('inf') if mse == 0 else -10.0 * torch.log10(torch.tensor(mse)).item(),
                     **{k: v[m].mean().item() for k, v in maps.items()}, 'n_pixels': n}
    return out


def composite_on_white(image: torch.Tensor, foreground: torch.Tensor) -> torch.Tensor:
    """(3, H, W) image with everything outside the foreground (soft mask, (1, H, W)) painted white: how
    NeRSemble scores JOD (#92)."""
    return image * foreground + (1 - foreground)
