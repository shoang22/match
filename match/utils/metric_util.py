"""Masked image-quality (PSNR, SSIM, LPIPS) and temporal-consistency metrics.

Plain functions with no dependence on the runner, dataset or model, so they run
on CPU in tests. Keep imports light here: torch, plus lpips and torchvision
imported lazily where needed.

Conventions for every image metric:
    pred, real: float tensors in [0, 1], shape (3, H, W) or (1, 3, H, W).
    mask: foreground mask, shape (H, W), (1, H, W) or (1, 1, H, W). Bool, or float
        where values > 0.5 count as foreground.
    Returns a Python float.
"""

import functools
import math
from typing import NamedTuple

import torch

from match.utils import math_util


def _prepare(pred: torch.Tensor, real: torch.Tensor, mask: torch.Tensor):
    """Return pred, real as (1, C, H, W) float and mask as (1, 1, H, W) bool."""
    if pred.shape != real.shape:
        raise ValueError(f'pred {tuple(pred.shape)} and real {tuple(real.shape)} differ')
    if pred.dim() == 3:
        pred, real = pred[None], real[None]
    if pred.dim() != 4 or pred.shape[0] != 1:
        raise ValueError(f'expected (C, H, W) or (1, C, H, W), got {tuple(pred.shape)}')
    h, w = pred.shape[-2:]
    if mask.dtype != torch.bool:
        mask = mask > 0.5
    mask = mask.reshape(1, 1, *mask.shape[-2:])
    if mask.shape[-2:] != (h, w):
        raise ValueError(f'mask {tuple(mask.shape[-2:])} does not match image {(h, w)}')
    if not mask.any():
        raise ValueError('mask has no foreground pixels')
    return pred.float(), real.float(), mask.to(pred.device)


def masked_psnr(pred: torch.Tensor, real: torch.Tensor, mask: torch.Tensor) -> float:
    """PSNR in dB over the foreground pixels (all channels), peak value 1.

    Returns math.inf when pred and real are identical inside the mask (no cap).
    """
    mse = masked_l2(pred, real, mask)
    if mse == 0:
        return math.inf
    return -10.0 * math.log10(mse)



def masked_l1(pred: torch.Tensor, real: torch.Tensor, mask: torch.Tensor) -> float:
    """Mean absolute error over the foreground pixels (all channels), for images in [0, 1]."""
    pred, real, mask = _prepare(pred, real, mask)
    m = mask.expand_as(pred)
    return (pred[m] - real[m]).abs().mean().item()


def masked_l2(pred: torch.Tensor, real: torch.Tensor, mask: torch.Tensor) -> float:
    """Mean squared error over the foreground pixels (all channels), for images in [0, 1]; masked_psnr is
    -10 log10 of it."""
    pred, real, mask = _prepare(pred, real, mask)
    m = mask.expand_as(pred)
    return ((pred[m] - real[m]) ** 2).mean().item()

def _fill_background(pred, real, mask, background: float):
    """Paint the same colour over the background of both images."""
    fill = torch.full_like(pred, background)
    return torch.where(mask, pred, fill), torch.where(mask, real, fill)


def _gaussian_window(size: int, sigma: float, channels: int) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    window = g[:, None] * g[None, :]
    return window.expand(channels, 1, size, size).contiguous()


def ssim_map(pred: torch.Tensor, real: torch.Tensor, mask: torch.Tensor, background: float = 0.0) -> torch.Tensor:
    """(H, W) SSIM per pixel, averaged over the channels, of the images with `background` painted outside the mask.

    The standard SSIM map: 11x11 Gaussian window, sigma 1.5, peak 1, reflect padding so the map matches the image
    size. Windows near the mask edge see the shared fill colour, which is identical in both images. Average it over
    any pixels of the mask (masked_ssim: all of them).
    """
    pred, real, mask = _prepare(pred, real, mask)
    pred, real = _fill_background(pred, real, mask, background)
    c = pred.shape[1]
    size, sigma = 11, 1.5
    window = _gaussian_window(size, sigma, c).to(pred.device)

    def blur(x):
        x = torch.nn.functional.pad(x, [size // 2] * 4, mode='reflect')
        return torch.nn.functional.conv2d(x, window, groups=c)

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_p, mu_r = blur(pred), blur(real)
    var_p = blur(pred * pred) - mu_p ** 2
    var_r = blur(real * real) - mu_r ** 2
    cov = blur(pred * real) - mu_p * mu_r
    ssim = ((2 * mu_p * mu_r + c1) * (2 * cov + c2)) / (
        (mu_p ** 2 + mu_r ** 2 + c1) * (var_p + var_r + c2))
    return ssim[0].mean(dim=0)


def masked_ssim(pred: torch.Tensor, real: torch.Tensor, mask: torch.Tensor,
                background: float = 0.0) -> float:
    """SSIM averaged over the foreground pixels: `ssim_map` averaged over the mask."""
    _, _, m = _prepare(pred, real, mask)
    return ssim_map(pred, real, mask, background)[m[0, 0]].mean().item()


@functools.lru_cache(maxsize=None)
def _lpips_model(net: str):
    import lpips
    return lpips.LPIPS(net=net, spatial=True, verbose=False).eval().requires_grad_(False)


def lpips_map(pred: torch.Tensor, real: torch.Tensor, mask: torch.Tensor, background: float = 0.0,
              net: str = 'vgg') -> torch.Tensor:
    """(H, W) spatial LPIPS of the images with `background` painted outside the mask (lower is better).

    `net='vgg'` matches the runner's training loss (`MatchRunner.init_lpips`); 'alex' is the backbone most 4D
    benchmarks report. The torchvision backbone weights are downloaded on first use if not cached; the
    linear-layer weights ship with the lpips package.
    """
    pred, real, mask = _prepare(pred, real, mask)
    pred, real = _fill_background(pred, real, mask, background)
    model = _lpips_model(net).to(pred.device)
    with torch.no_grad():
        return model(pred, real, normalize=True)[0, 0]  # inputs in [0, 1]


def masked_lpips(pred: torch.Tensor, real: torch.Tensor, mask: torch.Tensor,
                 background: float = 0.0, net: str = 'vgg') -> float:
    """LPIPS averaged over the foreground pixels (lower is better, 0 = identical): `lpips_map` averaged over the
    mask."""
    _, _, m = _prepare(pred, real, mask)
    return lpips_map(pred, real, mask, background, net)[m[0, 0]].mean().item()


# --- Temporal consistency -----------------------------------------------------
#
# Conventions for every temporal metric:
#   frames: float tensor in [0, 1], shape (T, 3, H, W), T >= 2.
#   masks: foreground masks, shape (T, H, W) or (T, 1, H, W). Bool, or float
#     where values > 0.5 count as foreground.
#   Pair t compares frames t and t + 1.


class TemporalScores(NamedTuple):
    """per_pair[t] scores frames (t, t + 1); mean is over the finite values."""
    per_pair: list
    mean: float


def _prepare_sequence(frames: torch.Tensor, masks: torch.Tensor):
    """Return frames as (T, C, H, W) float and masks as (T, 1, H, W) bool."""
    if frames.dim() != 4 or frames.shape[0] < 2:
        raise ValueError(f'expected frames (T >= 2, C, H, W), got {tuple(frames.shape)}')
    t, _, h, w = frames.shape
    if masks.dtype != torch.bool:
        masks = masks > 0.5
    if masks.dim() == 3:
        masks = masks[:, None]
    if tuple(masks.shape) != (t, 1, h, w):
        raise ValueError(f'masks {tuple(masks.shape)} do not match frames {tuple(frames.shape)}')
    return frames.float(), masks.to(frames.device)


def _masked_mean_abs(a: torch.Tensor, b: torch.Tensor, valid: torch.Tensor) -> float:
    """Mean |a - b| over the valid pixels (all channels); nan if none are valid."""
    m = valid.expand_as(a)
    if not m.any():
        return math.nan
    return (a[m] - b[m]).abs().mean().item()


def _scores(per_pair) -> TemporalScores:
    finite = [v for v in per_pair if math.isfinite(v)]
    return TemporalScores(per_pair, sum(finite) / len(finite) if finite else math.nan)


def raw_flicker(frames: torch.Tensor, masks: torch.Tensor) -> TemporalScores:
    """Mean absolute change between consecutive frames, inside the mask.

    Pair t averages |frame[t+1] - frame[t]| over all channels of the pixels that
    are foreground in both frames. A pair with no such pixels scores nan.
    """
    frames, masks = _prepare_sequence(frames, masks)
    return _scores([
        _masked_mean_abs(frames[i + 1], frames[i], masks[i] & masks[i + 1])
        for i in range(frames.shape[0] - 1)
    ])


@functools.lru_cache(maxsize=None)
def _raft_model(size: str):
    from torchvision.models import optical_flow
    if size == 'large':
        model = optical_flow.raft_large(weights=optical_flow.Raft_Large_Weights.DEFAULT)
    elif size == 'small':
        model = optical_flow.raft_small(weights=optical_flow.Raft_Small_Weights.DEFAULT)
    else:
        raise ValueError(f"size must be 'large' or 'small', got {size!r}")
    return model.eval().requires_grad_(False)


def _raft(img1: torch.Tensor, img2: torch.Tensor, size: str, batch_size: int) -> torch.Tensor:
    """RAFT flow from img1 to img2 (N, 3, H, W) in [0, 1]; returns (N, 2, H, W)."""
    model = _raft_model(size).to(img1.device)
    h, w = img1.shape[-2:]
    # RAFT needs H and W divisible by 8 and at least 128.
    pad = [0, max(128, w + (-w) % 8) - w, 0, max(128, h + (-h) % 8) - h]
    out = []
    with torch.no_grad():
        for i in range(0, img1.shape[0], batch_size):
            a, b = (torch.nn.functional.pad(x[i:i + batch_size] * 2 - 1, pad, mode='replicate')
                    for x in (img1, img2))
            out.append(model(a, b)[-1][..., :h, :w])
    return torch.cat(out)


def raft_flow(frames: torch.Tensor, size: str = 'large', batch_size: int = 8):
    """Estimate optical flow between consecutive frames with torchvision RAFT.

    Args:
        frames: (T, 3, H, W) float in [0, 1].
        size: 'large' or 'small' RAFT. Standard weights download on first use.
        batch_size: frame pairs per RAFT call (lower it if memory is tight).

    Returns:
        (forward, backward), each (T - 1, 2, H, W) in pixels, channels (dx, dy).
        forward[t] maps frame t to frame t + 1: pixel p of frame t moves to
        p + forward[t](p). backward[t] maps frame t + 1 back to frame t.
    """
    frames = frames.float()
    first, second = frames[:-1], frames[1:]
    flows = _raft(torch.cat([first, second]), torch.cat([second, first]), size, batch_size)
    return flows[:len(first)], flows[len(first):]


def raft_pair_flow(first: torch.Tensor, second: torch.Tensor, size: str = 'large', batch_size: int = 8):
    """RAFT flow from each image of first to the matching image of second, (N, 3, H, W) float in [0, 1].

    Returns (N, 2, H, W) in pixels, channels (dx, dy), on first's pixels: pixel p of first[i] moves to p + flow[i](p).
    """
    return _raft(first.float(), second.float(), size, batch_size)


def _warp(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Sample x (N, C, H, W) at p + flow(p) for each pixel p, bilinear, zeros outside."""
    _, _, h, w = x.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype),
                            torch.arange(w, device=x.device, dtype=x.dtype), indexing='ij')
    gx = (xs + flow[:, 0]) * (2 / max(w - 1, 1)) - 1
    gy = (ys + flow[:, 1]) * (2 / max(h - 1, 1)) - 1
    return torch.nn.functional.grid_sample(
        x, torch.stack([gx, gy], dim=-1), mode='bilinear', padding_mode='zeros',
        align_corners=True)


def forward_backward_consistent(forward: torch.Tensor, backward: torch.Tensor,
                alpha1: float = 0.01, alpha2: float = 0.5) -> torch.Tensor:
    """Forward-backward check on the frame t + 1 grid (Sundaram et al. 2010).

    Pixel p of frame t + 1 lands at q = p + backward(p) in frame t. The flow is
    reliable there if following forward(q) brings it back near p:
        |forward(q) + backward(p)|^2 < alpha1 (|forward(q)|^2 + |backward(p)|^2) + alpha2
    Returns (N, 1, H, W) bool.
    """
    fwd_at_q = _warp(forward, backward)
    lhs = (fwd_at_q + backward).pow(2).sum(1, keepdim=True)
    rhs = alpha1 * (fwd_at_q.pow(2).sum(1, keepdim=True)
                    + backward.pow(2).sum(1, keepdim=True)) + alpha2
    return lhs < rhs


def motion_boundary(flow: torch.Tensor, beta1: float = 0.01, beta2: float = 0.002) -> torch.Tensor:
    """Motion-boundary test (Ruder et al. 2016, Eq. 6) for flow (N, 2, H, W) = (u, v).

    A pixel is on a motion boundary, where flow is unreliable, if
        |grad u|^2 + |grad v|^2 > beta1 (u^2 + v^2) + beta2
    i.e. the squared Frobenius norm of the flow's Jacobian is large next to the flow
    itself. Gradients are forward differences (neighbour - here, right and below), 0 on
    the last column / row, as in Lai et al. 2018's evaluation code
    (fast_blind_video_consistency, utils.compute_flow_gradients), so only the pixel
    before a jump is flagged. Returns (N, 1, H, W) bool, True on a boundary.
    """
    dx = torch.diff(flow, dim=-1, append=flow[..., -1:])
    dy = torch.diff(flow, dim=-2, append=flow[..., -1:, :])
    grad_sq = (dx.pow(2) + dy.pow(2)).sum(1, keepdim=True)
    return grad_sq > beta1 * flow.pow(2).sum(1, keepdim=True) + beta2


def round_trip_error(flow: torch.Tensor, reverse: torch.Tensor) -> torch.Tensor:
    """(N, 1, H, W) px: how far pixel p ends up from itself after following flow (N, 2, H, W) to the other frame
    and reverse back, |flow(p) + reverse(p + flow(p))|, on flow's grid. 0 for perfectly consistent flows."""
    return (flow + _warp(reverse, flow)).norm(dim=1, keepdim=True)


# The reliability mask's thresholds: Sundaram et al.'s forward-backward test, Ruder et al.'s motion-boundary test
# (both as in Lai et al. 2018's evaluation code), the foreground masks and the rendered opacity.
RELIABILITY = {'consistency_alpha1': 0.01, 'consistency_alpha2': 0.5, 'boundary_beta1': 0.01,
               'boundary_beta2': 0.002, 'foreground_min': 0.5, 'warped_foreground_min': 0.999, 'opacity_min': 0.99}


def flow_reliability_parts(flow: torch.Tensor, reverse: torch.Tensor, foreground: torch.Tensor,
                           target_foreground: torch.Tensor, alpha: torch.Tensor = None,
                           opacity_min: float = RELIABILITY['opacity_min']) -> dict:
    """The parts of flow_reliability_mask, each (N, 1, H, W) bool on flow's grid, True where the pixel passes:
    'consistent', 'off_boundary', 'foreground' and, if alpha is given, 'near_opaque'."""
    parts = {
        'consistent': forward_backward_consistent(reverse, flow, RELIABILITY['consistency_alpha1'],
                                                  RELIABILITY['consistency_alpha2']),
        'off_boundary': ~motion_boundary(flow, RELIABILITY['boundary_beta1'], RELIABILITY['boundary_beta2']),
        'foreground': ((foreground > RELIABILITY['foreground_min'])
                       & (_warp((target_foreground > RELIABILITY['foreground_min']).float(), flow)
                          > RELIABILITY['warped_foreground_min'])),
    }
    if alpha is not None:
        parts['near_opaque'] = alpha > opacity_min
    return parts


def flow_reliability_mask(flow: torch.Tensor, reverse: torch.Tensor, foreground: torch.Tensor,
                          target_foreground: torch.Tensor, alpha: torch.Tensor = None,
                          opacity_min: float = RELIABILITY['opacity_min']) -> torch.Tensor:
    """(N, 1, H, W) bool: the pixels of flow's grid where estimated optical flow is reliable enough to score or train
    against (spec #47; research note section 5.3). A pixel p is kept when
      - flow passes the forward-backward test against reverse (Sundaram et al.: following flow(p) and then reverse
        comes back near p; it fails where p is hidden in the other frame or leaves the image),
      - it is not on a motion boundary of flow (Ruder et al.'s test, `motion_boundary`),
      - it is foreground (foreground > 0.5) and lands on foreground of the other frame (target_foreground warped by
        flow, every bilinear tap foreground),
      - if alpha is given, the rendered opacity there is above opacity_min, so no texels blend with the background.

    flow: (N, 2, H, W) px from this frame to the other, e.g. RAFT's forward flow; reverse: (N, 2, H, W) from the
      other frame back, on the other frame's grid. foreground, target_foreground: (N, 1, H, W) masks in [0, 1] of
      this and the other frame. For the backward direction swap the flows and the masks.
    """
    parts = flow_reliability_parts(flow, reverse, foreground, target_foreground, alpha, opacity_min)
    return functools.reduce(torch.logical_and, parts.values())


def flow_aligned_error(frames: torch.Tensor, masks: torch.Tensor, flow=None,
                       reference: torch.Tensor = None, raft_size: str = 'large',
                       raft_batch_size: int = 8) -> TemporalScores:
    """Mean absolute error left after warping each frame onto the next with flow.

    For pair t, frame t is backward-warped onto frame t + 1 and |frame[t+1] -
    warped frame[t]| is averaged over all channels of the valid pixels. A pixel p
    of frame t + 1 is valid when it is foreground in mask t + 1, every pixel of
    frame t that the bilinear warp reads from is foreground in mask t (and inside
    the image), the flow passes the forward-backward consistency check, and the
    backward flow is not on a motion boundary (`motion_boundary`). Both flow tests
    follow Lai et al. 2018's evaluation code. A pair with no valid pixels scores nan.

    The flow comes from, in order of precedence:
        flow: (forward, backward) as returned by `raft_flow`, e.g. estimated once on
            the real footage and reused for the prediction so both are aligned with
            the same motion.
        reference: a (T, 3, H, W) sequence to estimate flow on with RAFT.
        otherwise RAFT on `frames` itself.
    Pixels outside the mask never enter the error. They can only change the score
    through the flow, when the flow is estimated from these same frames.
    """
    frames, masks = _prepare_sequence(frames, masks)
    if flow is None:
        flow = raft_flow(frames if reference is None else reference.to(frames.device),
                         raft_size, raft_batch_size)
    forward, backward = (f.to(frames.device).float() for f in flow)
    n = frames.shape[0] - 1
    expected = (n, 2, *frames.shape[-2:])
    if tuple(forward.shape) != expected or tuple(backward.shape) != expected:
        raise ValueError(f'flow {tuple(forward.shape)}, {tuple(backward.shape)} '
                         f'does not match {expected}')

    warped = _warp(frames[:-1], backward)
    # A warped mask of 1 means every bilinear tap with non-zero weight was foreground.
    warped_mask = _warp(masks[:-1].float(), backward) > 0.999
    valid = (masks[1:] & warped_mask & forward_backward_consistent(forward, backward)
             & ~motion_boundary(backward))
    return _scores([_masked_mean_abs(frames[i + 1], warped[i], valid[i]) for i in range(n)])


# --- Geometric jitter ---------------------------------------------------------


def geometric_jitter(positions: torch.Tensor, valid: torch.Tensor = None) -> list:
    """Size of the second difference of each texel's position, averaged over the valid texels.

    positions: (T, 3, N) per-texel positions over T consecutive frames.
    valid: (N,) bool, the texels to average over; all of them if None.
    Returns T - 2 floats, entry t for frames (t, t + 1, t + 2), i.e. keyed by the middle frame t + 1:
    the mean over valid texels of |x[t+2] - 2 x[t+1] + x[t]|, in the units of `positions`. Constant and
    linear motion score 0. With no valid texels an entry is nan; with T < 3 the list is empty.
    """
    if positions.dim() != 3 or positions.shape[1] != 3:
        raise ValueError(f'expected positions (T, 3, N), got {tuple(positions.shape)}')
    if valid is not None:
        positions = positions[:, :, valid.to(positions.device)]
    if positions.shape[-1] == 0:
        return [math.nan] * max(positions.shape[0] - 2, 0)
    second_diff = math_util.second_difference(positions, dim=0)  # (T-2, 3, N)
    return second_diff.norm(dim=1).mean(dim=1).tolist()
