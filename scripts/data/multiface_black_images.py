"""Find the all-black views of the Multiface subset (#79, #81).

Some images of the Multiface release are all black (#79). The `multiface` dataset's studio-background rule then
empties the view's mask, and TEMPEH and MATCH see the camera without an image.

A view is blank when its image's mean brightness is below 1 (of 255), read at 1/8 size. The Sapiens masks can't
stand in for the images: Sapiens labels about half of an all-black image as foreground (#81).

Images on disk, laid out as the release (<root>/<capture folder>/images/<sequence>/<camera>/<frame>.png):
  PYTHONPATH=$(pwd) conda run -n match python scripts/data/multiface_black_images.py images data/multiface
The subset straight from the release, without storing it: each image archive of configs/data/multiface_subset.json
is read as a stream. Per-archive results are kept in --cache, so a rerun resumes:
  PYTHONPATH=$(pwd) conda run -n match python scripts/data/multiface_black_images.py release \
      configs/data/multiface_subset.json --cache experiments/multiface_black_images
Both print a Markdown table: per subject, sequence and camera, the number of blank views and their frames.
"""
import argparse
import importlib.util
import io
import json
import logging
import tarfile
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path, PurePosixPath
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

# Mean brightness (0..255) below which an image counts as all black (#79's rule)
BLACK_MEAN = 1.0

View = Tuple[str, str, str, str]  # subject, sequence, camera, frame


def _is_blank(image_file) -> bool:
    image = Image.open(image_file)
    image.draft('RGB', (image.width // 8, image.height // 8))
    return float(np.asarray(image.reduce(8)).mean()) < BLACK_MEAN


def _view_of(path: PurePosixPath) -> View:
    """.../m--<date>--<time>--<subject>--GHS/images/<sequence>/<camera>/<frame>.png -> the view"""
    capture = next(part for part in path.parts if part.startswith('m--'))
    return capture.split('--')[3], path.parent.parent.name, path.parent.name, path.stem


def _views(root: Path) -> List[Tuple[View, Path]]:
    return [(_view_of(PurePosixPath(path.as_posix())), path)
            for path in sorted(Path(root).glob('m--*--GHS/images/*/*/*.png')) if not path.name.startswith('.')]


def find_blank_views(root: Path, processes: int = 1) -> List[View]:
    """(subject, sequence, camera, frame) of every blank image under root, laid out as the release."""
    views = _views(root)
    paths = [path for _, path in views]
    if processes > 1:
        with Pool(processes) as pool:
            blank = pool.map(_is_blank, paths, chunksize=64)
    else:
        blank = list(map(_is_blank, paths))
    return [view for (view, _), b in zip(views, blank) if b]


def scan_archive(fileobj) -> Tuple[List[View], int]:
    """Blank views in a release image archive read as a stream (tar), and the number of images in it."""
    blank, scanned = [], 0
    with tarfile.open(fileobj=fileobj, mode='r|') as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith('.png'):
                continue
            scanned += 1
            if _is_blank(io.BytesIO(tar.extractfile(member).read())):
                blank.append(_view_of(PurePosixPath(member.name)))
    return blank, scanned


def scan_release(subset_path: str, cache: Path, threads: int = 4) -> Tuple[List[View], int]:
    """Every image archive of the subset, streamed from the release; results cached per archive in `cache`."""
    spec = importlib.util.spec_from_file_location('download_multiface', 'scripts/data/download_multiface.py')
    download = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(download)
    subset = json.loads(Path(subset_path).read_text())['subjects']
    jobs = []
    for subject, selection in subset.items():
        names = download.select_archives(download.list_archives(subject), selection['sequences'], ['image'],
                                         selection.get('cameras'))
        jobs += [(subject, name) for name in names]

    def run(job):
        subject, name = job
        out = Path(cache) / subject / f'{name}.json'
        if not out.exists():
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(download.subject_url(subject, name), timeout=120) as response:
                        blank, scanned = scan_archive(response)
                    break
                except OSError as error:
                    logging.warning(f'{subject}/{name}: {error}; attempt {attempt + 1} of 3')
            else:
                raise RuntimeError(f'{subject}/{name}: could not be read')
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(dict(blank=blank, scanned=scanned)))
            logging.info(f'{subject}/{name}: {scanned} images, {len(blank)} blank')
        result = json.loads(out.read_text())
        return [tuple(v) for v in result['blank']], result['scanned']

    with ThreadPoolExecutor(threads) as pool:
        results = list(pool.map(run, jobs))
    return [v for blank, _ in results for v in blank], sum(scanned for _, scanned in results)


def count_by_view(views: List[View]) -> List[Dict]:
    """Blank views per subject, sequence and camera (sorted), with their frames."""
    groups = defaultdict(list)
    for subject, sequence, camera, frame in views:
        groups[(subject, sequence, camera)].append(frame)
    return [dict(subject=s, sequence=q, camera=c, blank=len(f), frames=', '.join(sorted(f)))
            for (s, q, c), f in sorted(groups.items())]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('kind', choices=['images', 'release'])
    parser.add_argument('root', help='images: the folder of capture folders; release: the subset JSON')
    parser.add_argument('--processes', type=int, default=12, help='images: worker processes')
    parser.add_argument('--threads', type=int, default=4, help='release: archives read at once')
    parser.add_argument('--cache', default='experiments/multiface_black_images', help='release: per-archive results')
    args = parser.parse_args(argv)
    if args.kind == 'images':
        blank, scanned = find_blank_views(Path(args.root), args.processes), len(_views(Path(args.root)))
    else:
        blank, scanned = scan_release(args.root, Path(args.cache), args.threads)
    rows = count_by_view(blank)
    print(f'{scanned} views scanned, {len(blank)} blank\n')
    print('| subject | sequence | camera | blank | frames |\n|---|---|---|---|---|')
    for r in rows:
        print(f'| {r["subject"]} | {r["sequence"]} | {r["camera"]} | {r["blank"]} | {r["frames"]} |')


if __name__ == '__main__':
    logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s', level=logging.INFO)
    main()
