"""Find the all-black views of the Multiface subset (#79, #81).

Some images of the Multiface release are all black (#79). The `multiface` dataset's studio-background rule then
empties the view's mask, and TEMPEH and MATCH see the camera without an image.

Two kinds of trees can be scanned, both laid out by capture folder, sequence, camera and frame:
  images: the release's <root>/<capture folder>/images/<sequence>/<camera>/<frame>.png. A view is blank when its
          mean brightness is below 1 (of 255), read at 1/8 size.
  masks:  the Sapiens masks, <root>/<capture folder>/<sequence>/<camera>/<frame>.png (data/sapiens_masks/multiface).
          A view is blank when its mask has no foreground pixel. Use it where the images are not on disk: Sapiens
          labels an all-black image as background everywhere (checked against the images in #81).

  PYTHONPATH=$(pwd) conda run -n match python scripts/data/multiface_black_images.py masks data/sapiens_masks/multiface
  PYTHONPATH=$(pwd) conda run -n match python scripts/data/multiface_black_images.py images data/multiface
prints a Markdown table: per subject, sequence and camera, the number of blank views and their frames.
"""
import argparse
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

# Mean brightness (0..255) below which an image counts as all black (#79's rule)
BLACK_MEAN = 1.0

View = Tuple[str, str, str, str]  # subject, sequence, camera, frame


def _is_blank(task) -> bool:
    path, kind = task
    image = Image.open(path)
    if kind == 'images':
        image.draft('RGB', (image.width // 8, image.height // 8))
        return float(np.asarray(image.reduce(8)).mean()) < BLACK_MEAN
    return not np.asarray(image).any()


def _views(root: Path, kind: str) -> List[Tuple[View, Path]]:
    views = []
    for capture in sorted(Path(root).glob('m--*--GHS')):
        subject = capture.name.split('--')[3]
        tree = capture / 'images' if kind == 'images' else capture
        for path in sorted(tree.glob('*/*/*.png')):
            if path.name.startswith('.'):
                continue
            views.append(((subject, path.parent.parent.name, path.parent.name, path.stem), path))
    return views


def find_blank_views(root: Path, kind: str, processes: int = 1) -> List[View]:
    """(subject, sequence, camera, frame) of every blank view under root. kind: 'images' or 'masks'."""
    if kind not in ('images', 'masks'):
        raise ValueError(f'kind must be images or masks, not {kind}')
    views = _views(root, kind)
    tasks = [(path, kind) for _, path in views]
    if processes > 1:
        with Pool(processes) as pool:
            blank = pool.map(_is_blank, tasks, chunksize=64)
    else:
        blank = list(map(_is_blank, tasks))
    return [view for (view, _), b in zip(views, blank) if b]


def count_by_view(views: List[View]) -> List[Dict]:
    """Blank views per subject, sequence and camera (sorted), with their frames."""
    groups = defaultdict(list)
    for subject, sequence, camera, frame in views:
        groups[(subject, sequence, camera)].append(frame)
    return [dict(subject=s, sequence=q, camera=c, blank=len(f), frames=', '.join(sorted(f)))
            for (s, q, c), f in sorted(groups.items())]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('kind', choices=['images', 'masks'])
    parser.add_argument('root')
    parser.add_argument('--processes', type=int, default=12)
    args = parser.parse_args(argv)
    views = _views(Path(args.root), args.kind)
    rows = count_by_view(find_blank_views(Path(args.root), args.kind, args.processes))
    print(f'{len(views)} views scanned, {sum(r["blank"] for r in rows)} blank\n')
    print('| subject | sequence | camera | blank | frames |\n|---|---|---|---|---|')
    for r in rows:
        print(f'| {r["subject"]} | {r["sequence"]} | {r["camera"]} | {r["blank"]} | {r["frames"]} |')


if __name__ == '__main__':
    main()
