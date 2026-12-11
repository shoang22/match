"""Download a selection of the Multiface release (subjects, sequences, assets, cameras).

The release serves one tar archive per subject, asset and sequence, listed on the subject's index page:
  <RELEASE_ROOT>/<subject>/index.html
Subject-level archives are `metadata.tar` (camera calibration, frame list, vertex mean and variance) and `audio.tar`.
Per-sequence archives are `<asset>--<sequence>.tar`, where <asset> is `images`, `tracked_mesh` or
`unwrapped_uv_1024`. For long sequences, `images` and `unwrapped_uv_1024` are split per camera into
`<asset>--<sequence>_cam<camera>.tar`; only those can be narrowed to some cameras.

Archives are checked against the subject's CHECKSUM (md5) and extracted into --dest, which keeps the release's
own folder layout (m--<date>--<time>--<subject>--GHS/...). Extracted files get the current time as modification
time, so scratch purges that go by age (Hopper's) don't take them. A marker per extracted archive lets a rerun skip
it. Nothing is fetched if the selection would leave less than --min-free-gb free in --dest. After fetching, every
frame (frame_list.txt row) of every selected sequence is checked for its tracked mesh, head pose and an image per
selected camera, and every selected camera for its calibration in KRT; any gap stops the run with IncompleteSubset.

The fine-tuning subset (#68), with per-subject sequences and cameras, is a JSON file:
  python scripts/data/download_multiface.py --subset configs/data/multiface_subset.json --dest data/multiface
Ad-hoc selection, e.g. the topology check of #67 (one subject's metadata and one sequence's meshes, ~40 MB):
  python scripts/data/download_multiface.py --subjects 6795937 --sequences E001_Neutral_Eyes_Open \
      --assets metadata mesh --dest data/multiface
Add --dry-run to list the selected archives and their sizes without downloading.
"""
import argparse
import hashlib
import json
import logging
import re
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s', level=logging.INFO)

RELEASE_ROOT = 'https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/MugsyDataRelease/v0.0/identities'

# The subjects of the release, as listed in the Multiface repo's download_config.json.
SUBJECTS = [
    '002645310', '002643814', '002539136', '7889059', '002757580', '2183941', '5372021', '8870559', '6674443',
    '5067077', '002914589', '6795937', '002421669',
]

# Asset name on the command line -> archive name prefix in the release.
SEQUENCE_ASSETS = {'image': 'images', 'mesh': 'tracked_mesh', 'texture': 'unwrapped_uv_1024'}
SUBJECT_ASSETS = {'metadata': 'metadata', 'audio': 'audio'}
ASSETS = [*SUBJECT_ASSETS, *SEQUENCE_ASSETS]

_SEQUENCE_ARCHIVE = re.compile(r'^(?P<prefix>[a-z_0-9]+)--(?P<sequence>.+?)(?:_cam(?P<camera>\d+))?\.tar$')


def select_archives(names: Iterable[str], sequences: List[str], assets: List[str],
                    cameras: Optional[List[str]] = None) -> List[str]:
    """The archives of a subject's index listing that the selection fetches, sorted by name.

    Sequence names match whole names. A camera selection narrows only per-camera archives; a sequence packed in
    one archive is fetched whole.
    """
    unknown = set(assets) - set(ASSETS)
    if unknown:
        raise ValueError(f'unknown assets {sorted(unknown)}; choose from {ASSETS}')
    subject_archives = {f'{SUBJECT_ASSETS[a]}.tar' for a in assets if a in SUBJECT_ASSETS}
    prefixes = {SEQUENCE_ASSETS[a] for a in assets if a in SEQUENCE_ASSETS}
    selected = []
    for name in names:
        if name in subject_archives:
            selected.append(name)
            continue
        match = _SEQUENCE_ARCHIVE.match(name)
        if match is None or match['prefix'] not in prefixes or match['sequence'] not in sequences:
            continue
        if cameras and match['camera'] is not None and match['camera'] not in cameras:
            continue
        selected.append(name)
    return sorted(selected)


def subject_url(subject: str, name: str) -> str:
    return f'{RELEASE_ROOT}/{subject}/{name}'


def list_archives(subject: str) -> Dict[str, int]:
    """File name -> size in bytes, for every file on a subject's index page."""
    with urllib.request.urlopen(subject_url(subject, 'index.html')) as response:
        html = response.read().decode()
    return {href.rsplit('/', 1)[-1]: int(size)
            for size, href in re.findall(r'<td>(\d+)</td>\s*<td><a href="([^"]+)"', html)}


def read_checksums(subject: str) -> dict:
    with urllib.request.urlopen(subject_url(subject, 'CHECKSUM')) as response:
        lines = response.read().decode().splitlines()
    return {line.split()[-1]: line.split()[0] for line in lines if line.strip()}


def extracted_marker(dest: Path, subject: str, name: str) -> Path:
    return dest / '.extracted' / subject / name


def fetch_archive(subject: str, name: str, md5: str, dest: Path):
    """Download one archive, check its md5 and extract it into dest. Skips archives a previous run extracted."""
    marker = extracted_marker(dest, subject, name)
    if marker.exists():
        logging.info(f'{subject}/{name}: already extracted, skipping')
        return
    download_dir = dest / '.download' / subject
    download_dir.mkdir(parents=True, exist_ok=True)
    tar_path = download_dir / name
    logging.info(f'{subject}/{name}: downloading')
    digest = hashlib.md5()
    # A stalled connection raises after the timeout instead of hanging; a rerun resumes at this archive.
    with urllib.request.urlopen(subject_url(subject, name), timeout=120) as response, open(tar_path, 'wb') as f:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            f.write(chunk)
    if digest.hexdigest() != md5:
        tar_path.unlink()
        raise RuntimeError(f'{subject}/{name}: md5 {digest.hexdigest()} does not match CHECKSUM {md5}')
    logging.info(f'{subject}/{name}: extracting into {dest}')
    now = time.time()

    def fresh(member, path):
        # Hopper's scratch purges files unmodified for 90 days; the release's own dates are from 2019-2021.
        return tarfile.data_filter(member, path).replace(mtime=now, deep=False)

    with tarfile.open(tar_path) as tar:
        tar.extractall(dest, filter=fresh)
    tar_path.unlink()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()


class NotEnoughDiskSpace(RuntimeError):
    """The selection would leave less free space than the margin."""


class IncompleteSubset(RuntimeError):
    """A frame of a selected sequence lacks a file the selection should have put on disk."""


def read_krt_cameras(path: Path) -> List[str]:
    """Camera ids in a KRT file: blocks of a name line, 3 K rows, a distortion row and 3 extrinsic rows."""
    lines = [line.strip() for line in path.read_text().splitlines()]
    return [line for i, line in enumerate(lines) if line and (i == 0 or not lines[i - 1]) and len(line.split()) == 1]


def missing_files(dest: Path, subject: str, sequences: List[str], assets: List[str],
                  cameras: Optional[List[str]] = None) -> List[str]:
    """Files that every frame of the selected sequences needs and that are not on disk, relative to dest.

    The frames of a sequence are the subject's frame_list.txt rows. A frame needs a tracked mesh (`<frame>.bin`) and
    head pose (`<frame>_transform.txt`) when meshes are selected, and an image per camera when images are selected.
    Every selected camera needs calibration in KRT. Without a camera selection, the cameras are KRT's.
    """
    folders = sorted(dest.glob(f'm--*--{subject}--GHS'))
    if not folders or not (folders[0] / 'frame_list.txt').exists():
        return [f'<{subject} folder>/frame_list.txt (select the metadata asset)']
    folder = folders[0]
    krt_cameras = read_krt_cameras(folder / 'KRT') if (folder / 'KRT').exists() else []
    cameras = cameras or krt_cameras
    missing = [f'{folder.name}/KRT: camera {camera}' for camera in cameras if camera not in krt_cameras]
    wanted = set(sequences)
    for line in (folder / 'frame_list.txt').read_text().splitlines():
        if not line.strip():
            continue
        sequence, frame = line.split()
        if sequence not in wanted:
            continue
        paths = []
        if 'mesh' in assets:
            paths += [f'tracked_mesh/{sequence}/{frame}.bin', f'tracked_mesh/{sequence}/{frame}_transform.txt']
        if 'image' in assets:
            paths += [f'images/{sequence}/{camera}/{frame}.png' for camera in cameras]
        missing += [f'{folder.name}/{p}' for p in paths if not (folder / p).exists()]
    return missing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--subset', help='JSON file naming per subject its sequences and cameras, and the assets '
                                         '(configs/data/multiface_subset.json). Replaces --subjects, --sequences '
                                         'and --cameras; --assets, if given, overrides its assets.')
    parser.add_argument('--subjects', nargs='+', choices=SUBJECTS)
    parser.add_argument('--sequences', nargs='*', default=[],
                        help='Whole sequence names, e.g. E001_Neutral_Eyes_Open or SEN_<sentence>.')
    parser.add_argument('--assets', nargs='+', choices=ASSETS)
    parser.add_argument('--cameras', nargs='*', default=None,
                        help='Camera ids (e.g. 400004). Narrows only per-camera archives. Default: all cameras.')
    parser.add_argument('--dest', default='data/multiface')
    parser.add_argument('--dry-run', action='store_true', help='List the selected archives and sizes; fetch nothing.')
    parser.add_argument('--min-free-gb', type=float, default=100,
                        help='Fetch nothing if the selection would leave less free space than this in --dest.')
    args = parser.parse_args(argv)

    if args.subset:
        subset = json.loads(Path(args.subset).read_text())
        assets = args.assets or subset['assets']
        selections = [(subject, s['sequences'], s.get('cameras')) for subject, s in subset['subjects'].items()]
    elif args.subjects and args.assets:
        assets = args.assets
        selections = [(subject, args.sequences, args.cameras) for subject in args.subjects]
    else:
        parser.error('give --subset, or --subjects and --assets')

    dest = Path(args.dest)
    plan = []  # (subject, sequences, cameras, {archive: size})
    for subject, sequences, cameras in selections:
        listing = list_archives(subject)
        archives = {name: listing[name] for name in select_archives(listing, sequences, assets, cameras)}
        if not archives:
            logging.warning(f'{subject}: the selection matches no archive')
        plan.append((subject, sequences, cameras, archives))

    total = sum(size for *_, archives in plan for size in archives.values())
    to_fetch = [size for subject, *_, archives in plan for name, size in archives.items()
                if not extracted_marker(dest, subject, name).exists()]
    if args.dry_run:
        for subject, _, _, archives in plan:
            for name, size in archives.items():
                print(f'{subject}/{name}\t{size / 1e6:.1f} MB')
            print(f'{subject}: {len(archives)} archives, {sum(archives.values()) / 1e9:.2f} GB')
        print(f'total: {total / 1e9:.1f} GB, of which {sum(to_fetch) / 1e9:.1f} GB not yet extracted in {dest}')
        return
    dest.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest).free
    # Extracted files take about the archive's size, and each archive sits on disk until it is extracted.
    needed = sum(to_fetch) + max(to_fetch, default=0)
    if free - needed < args.min_free_gb * 1e9:
        raise NotEnoughDiskSpace(f'the selection needs {needed / 1e9:.1f} GB in {dest}, which has {free / 1e9:.1f} GB '
                                 f'free; at least {args.min_free_gb} GB must stay free (--min-free-gb)')

    missing = []
    for subject, sequences, cameras, archives in plan:
        if not archives:
            continue
        checksums = read_checksums(subject)
        for name in archives:
            fetch_archive(subject, name, checksums[name], dest)
        if sequences and ('mesh' in assets or 'image' in assets):
            subject_missing = missing_files(dest, subject, sequences, assets, cameras)
            logging.info(f'{subject}: {len(subject_missing)} files missing from the selected sequences')
            missing += subject_missing
    if missing:
        raise IncompleteSubset(f'{len(missing)} files missing, e.g.\n' + '\n'.join(missing[:20]))


if __name__ == '__main__':
    main()
