"""Ava-256's framing, which Multiface's cameras are zoomed to (match/data/multiface_dataset.py).

scripts/sapiens/segment_multiface.py zooms its images the same way before Sapiens sees them. That script runs in the
sapiens_lite env, outside the `match` package, and loads this file by path, so it imports nothing but numpy.
"""
import numpy as np

# Ava-256's cameras: f = 1937 to 1954 px in MATCH's 786-row Ava images
AVA_FOCAL_PER_IMAGE_HEIGHT = 1950 / 786


def ava_zoom(K: np.ndarray, image_height: int) -> tuple:
    """(zoom, cx, cy): the zoom about the principal point (cx, cy) that gives a camera with intrinsics K, in images of
    `image_height` rows, Ava-256's focal length in image heights."""
    return AVA_FOCAL_PER_IMAGE_HEIGHT * image_height / ((K[0, 0] + K[1, 1]) / 2), K[0, 2], K[1, 2]


def zoom_matrix(zoom: float, cx: float, cy: float) -> np.ndarray:
    """The zoom by `zoom` about the point (cx, cy) (pixel centers at +0.5) as a 2x3 affine map on pixel indices."""
    return np.array([[zoom, 0, (1 - zoom) * (cx - 0.5)], [0, zoom, (1 - zoom) * (cy - 0.5)]], dtype=np.float64)
