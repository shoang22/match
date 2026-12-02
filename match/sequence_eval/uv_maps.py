"""Per-texel values drawn as images of MATCH's UV grid, so it is visible where on the face they concentrate.

The masked texels are the True cells of MatchModel.uv_grid_mask[..., 0] (uv_res, uv_res) in row-major order; row 0 is
the top of the UV image.
"""
import math

import matplotlib

matplotlib.use('Agg')  # offscreen; must precede pyplot
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as tF  # noqa: E402

NO_DATA = '#b0b0b0'  # texels with no value: mid gray, apart from the light end of the sequential ramp
OUTLINE = '#303030'


def uv_image(values: torch.Tensor, uv_mask: torch.Tensor, weight: torch.Tensor = None,
             neighbourhood: int = 1, min_weight: float = 0.0) -> torch.Tensor:
    """(uv_res, uv_res) float64: values (L,) at their texels' cells of the UV grid, nan in the cells without a texel.

    With weight (L,): each texel's cell shows the weighted mean of the values over the texels in the
    neighbourhood x neighbourhood cells around it (nan where their weight adds up to no more than min_weight, or
    to zero). A held-out camera's pixel covers
    several texels of a fine UV grid, so single texels are noisy and many get no weight at all.
    """
    uv_mask = uv_mask.cpu()
    image = torch.full(uv_mask.shape, math.nan, dtype=torch.float64)
    if weight is None:
        image[uv_mask] = values.cpu().double()
        return image
    weight = weight.cpu().double()
    sums = torch.zeros(2, *uv_mask.shape, dtype=torch.float64)
    sums[0][uv_mask] = torch.where(weight > 0, values.cpu().double() * weight, 0.0)
    sums[1][uv_mask] = weight
    sums = tF.avg_pool2d(sums[None], neighbourhood, stride=1, padding=neighbourhood // 2,
                         count_include_pad=True)[0]
    weighted, total = sums
    enough = (total > 0) & (total * neighbourhood ** 2 >= min_weight)
    image[uv_mask] = torch.where(enough, weighted / total.clamp_min(1e-300), math.nan)[uv_mask]
    return image


def write_uv_heatmaps(path, panels: dict, uv_mask: torch.Tensor, weight: torch.Tensor = None, neighbourhood: int = 1,
                      min_weight: float = 0.0, areas: dict = None, quantile: float = 0.99, title: str = None,
                      vmax: dict = None):
    """Writes one figure with a UV heatmap per panel into path (PNG).

    panels: {title: (L,) values}; nan is drawn as no data. With weight (L,), each cell shows the weighted mean over
      its neighbourhood (uv_image). Each panel's colour scale runs from 0 to the `quantile` of
      its finite values, so a few extreme texels don't wash out the rest, or to vmax[title] where given; values above
      are drawn at the top colour.
    areas: {name: (L,) bool}, outlined on every panel and named in the legend, so a hotspot can be placed on the face.
    """
    n = len(panels)
    columns = min(n, 2)
    rows = math.ceil(n / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(7.5 * columns, 7 * rows), squeeze=False)
    cmap = matplotlib.colormaps['Blues'].copy()
    cmap.set_bad(NO_DATA)
    outlines = {name: uv_image(texels.float(), uv_mask).nan_to_num(0.0).numpy() for name, texels in
                (areas or {}).items()}
    styles = ['solid', 'dashed', 'dotted', 'dashdot']
    for ax, (panel, values) in zip(axes.flat, panels.items()):
        image = uv_image(values, uv_mask, weight, neighbourhood, min_weight).numpy()
        finite = image[np.isfinite(image)]
        top = (vmax or {}).get(panel) or (float(np.quantile(finite, quantile)) if finite.size else 1.0)
        shown = ax.imshow(image, cmap=cmap, vmin=0.0, vmax=top if top > 0 else 1.0, interpolation='nearest')
        figure.colorbar(shown, ax=ax, fraction=0.046, pad=0.02, extend='max')
        handles = []
        for (name, outline), style in zip(outlines.items(), styles * len(outlines)):
            ax.contour(outline, levels=[0.5], colors=OUTLINE, linewidths=0.6, linestyles=style)
            handles.append(matplotlib.lines.Line2D([], [], color=OUTLINE, linewidth=0.8, linestyle=style, label=name))
        if handles:
            ax.legend(handles=handles, loc='lower left', fontsize='small', framealpha=0.8)
        ax.set_title(panel, fontsize='medium')
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in list(axes.flat)[n:]:
        ax.axis('off')
    if title:
        figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)
