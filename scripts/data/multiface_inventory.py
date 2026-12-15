"""Inventory of Multiface takes (#94): what the release has, and what a data folder holds, one row per take.

A take is one sequence of a subject: an expression (E0xx_* on the 40-camera rig, EXP_* on both rigs), a gaze take
(GAZ_*) or a sentence (SEN_*).

Release mode reads each subject's index page and metadata.tar (frame_list.txt, KRT) straight from the release, about
1.5 MB per subject, and writes a CSV row per take: the frames released (frame_list.txt rows), the step between
consecutive frame ids, the cameras in KRT, whether its images are split per camera (and if so, which cameras have an
archive), whether it has tracked-mesh and texture archives, and the size of its image archives. A take whose images
come in one archive doesn't name its cameras in the listing; --scan-whole N reads the tar headers of N such archives
per subject over HTTP range requests (no image data) and records the cameras and frames each holds.
  python scripts/data/multiface_inventory.py release --cache experiments/multiface_inventory/release \
      --out experiments/multiface_inventory/release_takes.csv --scan-whole 1

Local mode walks capture folders laid out as the release (<root>/m--<date>--<time>--<subject>--GHS/...) and the
derived data (Sapiens masks and segmentations, TEMPEH predictions), and writes a CSV row per (root, subject, take):
the cameras with images and the fewest and most frames any of them has, the frames with a tracked mesh, and the
frames with masks, segmentations and TEMPEH predictions. It uses only the standard library, so it runs as is on
Hopper over $SCRATCH/match/data:
  python scripts/data/multiface_inventory.py local --data data --out experiments/multiface_inventory/local_takes.csv
--out - writes the CSV to stdout, so Hopper's scratch can be read without writing there or checking the script out:
  (echo "python3 - local --data /scratch/<user>/match/data --out - <<'PY'"; cat scripts/data/multiface_inventory.py;
   echo PY) | hop run -
"""
import argparse
import collections
import contextlib
import csv
import functools
import importlib.util
import io
import logging
import os
import re
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s', level=logging.INFO)

_ARCHIVE = re.compile(r'^(?P<prefix>[a-z_0-9]+)--(?P<take>.+?)(?:_cam(?P<camera>\d+))?\.tar$')

# Under --data: folders of capture folders laid out as the release, and the derived data's roots
CAPTURE_ROOTS = ['multiface', 'multiface_images_t81', 'multiface_images_t81_full', 'multiface_meshes_t81',
                 'multiface_ticket84', 'multiface_ticket84b']
MASK_ROOTS = ['sapiens_masks/multiface', 'sapiens_masks_t81_meshclip']
SEGMENTATION_ROOTS = ['sapiens_segmentations/multiface/sapiens_1b']
TEMPEH_ROOT = 'tempeh_predictions/multiface/subset_stride1/multiface'


def take_kind(take: str) -> str:
    if take.startswith('SEN_'):
        return 'sentence'
    if take.startswith('GAZ_'):
        return 'gaze'
    if take.startswith('EXP_ROM'):
        return 'range of motion'
    return 'expression'


def parse_frame_list(text: str) -> Dict[str, List[int]]:
    """take -> its frame ids, sorted"""
    frames = collections.defaultdict(list)
    for line in text.splitlines():
        if line.strip():
            take, frame = line.split()
            frames[take].append(int(frame))
    return {take: sorted(ids) for take, ids in frames.items()}


def krt_cameras(text: str) -> List[str]:
    """Camera ids in a KRT file: blocks of a name line, 3 K rows, a distortion row and 3 extrinsic rows."""
    lines = [line.strip() for line in text.splitlines()]
    return [line for i, line in enumerate(lines) if line and (i == 0 or not lines[i - 1]) and len(line.split()) == 1]


def frame_steps(ids: List[int]) -> collections.Counter:
    return collections.Counter(b - a for a, b in zip(ids, ids[1:]))


@functools.lru_cache(maxsize=None)
def sibling(name: str):
    """A script of scripts/data as a module. Release mode only, since local mode runs piped to Hopper without them."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def release_takes(subject: str, listing: Dict[str, int], frame_list: str, krt: str) -> List[dict]:
    """One row per take of a subject: from its index listing (archive name -> bytes), frame_list.txt and KRT."""
    frames = parse_frame_list(frame_list)
    cameras = krt_cameras(krt)
    archives = collections.defaultdict(lambda: collections.defaultdict(dict))  # take -> prefix -> camera -> bytes
    for name, size in listing.items():
        match = _ARCHIVE.match(name)
        if match:
            archives[match['take']][match['prefix']][match['camera']] = size
    rows = []
    for take in sorted(set(frames) | set(archives)):
        ids = frames.get(take, [])
        steps = frame_steps(ids)
        step = steps.most_common(1)[0][0] if steps else None
        images = archives[take].get('images', {})
        split = [camera for camera in images if camera is not None]
        rows.append(dict(
            subject=subject,
            rig_cameras=len(cameras),
            take=take,
            kind=take_kind(take),
            frames=len(ids),
            first_frame=ids[0] if ids else '',
            last_frame=ids[-1] if ids else '',
            frame_step=step or '',
            other_steps=' '.join(f'{s}x{n}' for s, n in sorted(steps.items()) if s != step),
            # at 90 fps, a take that releases every third frame spans this many captured frames
            captured_frames_90fps=ids[-1] - ids[0] + 1 if step == 3 else '',
            images=('per camera' if split else 'one archive') if images else 'none',
            image_cameras=len(split) if split else '',
            image_camera_ids=' '.join(sorted(split)),
            image_gb=round(sum(images.values()) / 1e9, 3),
            tracked_mesh='yes' if 'tracked_mesh' in archives[take] else 'no',
            texture=('per camera' if any(c is not None for c in archives[take]['unwrapped_uv_1024'])
                     else 'one archive') if 'unwrapped_uv_1024' in archives[take] else 'none',
        ))
    return rows


def fetch(url: str, retries: int = 5) -> bytes:
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except OSError as error:
            if attempt == retries:
                raise
            logging.warning(f'{url}: {error}; retrying')
            time.sleep(2 ** attempt)


def list_archives(html: str) -> Dict[str, int]:
    """File name -> size in bytes, for every file on a subject's index page."""
    return {href.rsplit('/', 1)[-1]: int(size)
            for size, href in re.findall(r'<td>(\d+)</td>\s*<td><a href="([^"]+)"', html)}


def cached(cache: Path, name: str, url: str) -> bytes:
    path = cache / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fetch(url))
    return path.read_bytes()


def read_metadata(tar_bytes: bytes) -> Dict[str, str]:
    """frame_list.txt and KRT from a subject's metadata.tar."""
    out = {}
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
        for member in tar:
            base = member.name.rsplit('/', 1)[-1]
            if member.isfile() and base in ('frame_list.txt', 'KRT'):
                out[base] = tar.extractfile(member).read().decode()
    return out


def scan_archive_cameras(url: str) -> Dict[str, int]:
    """camera -> images, from the tar headers of a release image archive (range requests, no image data)."""
    counts = collections.Counter()
    # multiface_black_images needs numpy and PIL, so only a scan loads it
    reader = sibling('multiface_black_images').HttpRangeReader(url)
    with reader, tarfile.open(fileobj=reader, mode='r:') as tar:
        for member in tar:
            if member.isfile() and member.name.endswith('.png'):
                counts[member.name.split('/')[-2]] += 1
    return dict(counts)


def release_inventory(cache: Path, scan_whole: int) -> List[dict]:
    """Rows of every subject's takes (release_takes). Per subject and take kind, the scan_whole smallest takes whose
    images come in one archive get their cameras from the archive's tar headers."""
    subjects = sibling('download_multiface').SUBJECTS
    with ThreadPoolExecutor(len(subjects)) as pool:
        per_subject = list(pool.map(lambda subject: release_subject(cache, subject, scan_whole), subjects))
    return [row for rows in per_subject for row in rows]


def release_subject(cache: Path, subject: str, scan_whole: int) -> List[dict]:
    """A subject's rows of the release inventory; scan_whole as release_inventory's."""
    url = functools.partial(sibling('download_multiface').subject_url, subject)
    html = cached(cache, f'{subject}/index.html', url('index.html')).decode()
    metadata = read_metadata(cached(cache, f'{subject}/metadata.tar', url('metadata.tar')))
    listing = list_archives(html)
    rows = release_takes(subject, listing, metadata['frame_list.txt'], metadata['KRT'])
    # the scanned takes are the smallest one-archive image takes of each kind, so a scan stays a few minutes
    by_kind = collections.defaultdict(list)
    for row in sorted((r for r in rows if r['images'] == 'one archive'), key=lambda r: r['image_gb']):
        by_kind[row['kind']].append(row)
    for kind_rows in by_kind.values():
        for row in kind_rows[:scan_whole]:
            name = f'images--{row["take"]}.tar'
            logging.info(f'{subject}/{name}: reading tar headers')
            counts = scan_archive_cameras(url(name))
            row['image_cameras'] = len(counts)
            row['image_camera_ids'] = ' '.join(sorted(counts))
            row['scanned_frames_per_camera'] = f'{min(counts.values())}-{max(counts.values())}' if counts else ''
    logging.info(f'{subject}: {len(rows)} takes, {sum(listing.values()) / 1e12:.2f} TB')
    return rows


def _count(path: str, suffix: str) -> int:
    try:
        return sum(1 for entry in os.scandir(path) if entry.name.endswith(suffix) and not entry.name.startswith('.'))
    except FileNotFoundError:
        return 0


def _subdirs(path: str) -> List[str]:
    try:
        return sorted(entry.name for entry in os.scandir(path) if entry.is_dir() and not entry.name.startswith('.'))
    except FileNotFoundError:
        return []


def _per_camera_frames(root: str) -> Dict[str, int]:
    """<root>/<camera>/<frame>.png -> camera -> frames"""
    return {camera: _count(os.path.join(root, camera), '.png') for camera in _subdirs(root)}


def _fullest_root(roots: Iterable[str], folder: str, take: str) -> Dict[str, int]:
    """camera -> frames, of the root holding the most of a take's frames: <root>/<capture folder>/<take>/<camera>/"""
    best = {}
    for root in roots:
        found = _per_camera_frames(os.path.join(root, folder, take))
        if sum(found.values()) > sum(best.values()):
            best = found
    return best


def local_takes(capture: str, mask_roots: Iterable[str], segmentation_roots: Iterable[str],
                tempeh_root: str) -> List[dict]:
    """One row per take found under a capture folder (<root>/m--<date>--<time>--<subject>--GHS): its images per camera,
    its tracked meshes, and the masks, segmentations and TEMPEH predictions made for it."""
    folder = os.path.basename(capture.rstrip('/'))
    subject = folder.split('--')[3]
    frame_list = os.path.join(capture, 'frame_list.txt')
    released = (parse_frame_list(Path(frame_list).read_text()) if os.path.exists(frame_list) else {})
    takes = set(_subdirs(os.path.join(capture, 'images'))) | set(_subdirs(os.path.join(capture, 'tracked_mesh')))
    rows = []
    for take in sorted(takes):
        images = _per_camera_frames(os.path.join(capture, 'images', take))
        masks = _fullest_root(mask_roots, folder, take)
        segmentations = _fullest_root(segmentation_roots, folder, take)
        tempeh = sum(1 for frame in _subdirs(os.path.join(tempeh_root, subject, take))
                     if os.path.exists(os.path.join(tempeh_root, subject, take, frame, 'verts.npy')))
        rows.append(dict(
            subject=subject,
            take=take,
            frames_released=len(released.get(take, [])),
            image_cameras=len([c for c, n in images.items() if n]),
            image_camera_ids=' '.join(c for c, n in images.items() if n),
            image_frames_min=min((n for n in images.values() if n), default=0),
            image_frames_max=max(images.values(), default=0),
            mesh_frames=_count(os.path.join(capture, 'tracked_mesh', take), '.bin'),
            audio='yes' if os.path.exists(os.path.join(capture, 'audio', f'{take}.wav')) else 'no',
            mask_cameras=len([n for n in masks.values() if n]),
            mask_frames_max=max(masks.values(), default=0),
            segmentation_cameras=len([n for n in segmentations.values() if n]),
            segmentation_frames_max=max(segmentations.values(), default=0),
            tempeh_frames=tempeh,
        ))
    return rows


def local_inventory(data: str) -> List[dict]:
    mask_roots = [os.path.join(data, r) for r in MASK_ROOTS]
    segmentation_roots = [os.path.join(data, r) for r in SEGMENTATION_ROOTS]
    rows = []
    for root in CAPTURE_ROOTS:
        for folder in _subdirs(os.path.join(data, root)):
            if not folder.startswith('m--'):
                continue
            for row in local_takes(os.path.join(data, root, folder), mask_roots, segmentation_roots,
                                   os.path.join(data, TEMPEH_ROOT)):
                rows.append(dict(root=root, **row))
            logging.info(f'{root}/{folder}: scanned')
    return rows


def write_csv(rows: List[dict], out: str):
    """rows to a CSV file, or to stdout if out is '-'"""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    if out != '-':
        Path(out).parent.mkdir(parents=True, exist_ok=True)
    with (contextlib.nullcontext(sys.stdout) if out == '-' else open(out, 'w', newline='')) as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    logging.info(f'{len(rows)} rows -> {out}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest='mode', required=True)
    release = modes.add_parser('release', help='takes of the whole release')
    release.add_argument('--cache', default='experiments/multiface_inventory/release',
                         help='index pages and metadata.tar per subject, kept for reruns')
    release.add_argument('--scan-whole', type=int, default=0,
                         help='per subject and take kind, read the tar headers of this many one-archive image takes')
    release.add_argument('--out', default='experiments/multiface_inventory/release_takes.csv')
    local = modes.add_parser('local', help='takes in a data folder')
    local.add_argument('--data', default='data')
    local.add_argument('--out', default='experiments/multiface_inventory/local_takes.csv')
    args = parser.parse_args(argv)
    if args.mode == 'release':
        write_csv(release_inventory(Path(args.cache), args.scan_whole), args.out)
    else:
        write_csv(local_inventory(args.data), args.out)


if __name__ == '__main__':
    main()
