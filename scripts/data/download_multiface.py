"""Download a selection of the Multiface release (subjects, sequences, assets, cameras).

The release serves one tar archive per subject, asset and sequence, listed on the subject's index page:
  <RELEASE_ROOT>/<subject>/index.html
Subject-level archives are `metadata.tar` (camera calibration, frame list, vertex mean and variance) and `audio.tar`.
Per-sequence archives are `<asset>--<sequence>.tar`, where <asset> is `images`, `tracked_mesh` or
`unwrapped_uv_1024`. For long sequences, `images` and `unwrapped_uv_1024` are split per camera into
`<asset>--<sequence>_cam<camera>.tar`; only those can be narrowed to some cameras.

Archives are checked against the subject's CHECKSUM (md5) and extracted into --dest, which keeps the release's
own folder layout (m--<date>--<time>--<subject>--GHS/...). A marker per extracted archive lets a rerun skip it.

Example (the topology check of #67: one subject's metadata and the tracked meshes of one sequence, ~40 MB):
  python scripts/data/download_multiface.py --subjects 6795937 --sequences E001_Neutral_Eyes_Open \
      --assets metadata mesh --dest data/multiface
Add --dry-run to list the selected archives and their sizes without downloading.
"""
import argparse
import hashlib
import logging
import re
import tarfile
import urllib.request
from pathlib import Path
from typing import Iterable, List, Optional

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


def list_archives(subject: str) -> List[str]:
    """Archive names on a subject's index page."""
    with urllib.request.urlopen(subject_url(subject, 'index.html')) as response:
        html = response.read().decode()
    return [href.rsplit('/', 1)[-1] for href in re.findall(r'href="([^"]+)"', html)]


def read_checksums(subject: str) -> dict:
    with urllib.request.urlopen(subject_url(subject, 'CHECKSUM')) as response:
        lines = response.read().decode().splitlines()
    return {line.split()[-1]: line.split()[0] for line in lines if line.strip()}


def archive_size(subject: str, name: str) -> int:
    request = urllib.request.Request(subject_url(subject, name), method='HEAD')
    with urllib.request.urlopen(request) as response:
        return int(response.headers['Content-Length'])


def fetch_archive(subject: str, name: str, md5: str, dest: Path):
    """Download one archive, check its md5 and extract it into dest. Skips archives a previous run extracted."""
    marker = dest / '.extracted' / subject / name
    if marker.exists():
        logging.info(f'{subject}/{name}: already extracted, skipping')
        return
    download_dir = dest / '.download' / subject
    download_dir.mkdir(parents=True, exist_ok=True)
    tar_path = download_dir / name
    logging.info(f'{subject}/{name}: downloading')
    digest = hashlib.md5()
    with urllib.request.urlopen(subject_url(subject, name)) as response, open(tar_path, 'wb') as f:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            f.write(chunk)
    if digest.hexdigest() != md5:
        tar_path.unlink()
        raise RuntimeError(f'{subject}/{name}: md5 {digest.hexdigest()} does not match CHECKSUM {md5}')
    logging.info(f'{subject}/{name}: extracting into {dest}')
    with tarfile.open(tar_path) as tar:
        tar.extractall(dest, filter='data')
    tar_path.unlink()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--subjects', nargs='+', required=True, choices=SUBJECTS)
    parser.add_argument('--sequences', nargs='*', default=[],
                        help='Whole sequence names, e.g. E001_Neutral_Eyes_Open or SEN_<sentence>.')
    parser.add_argument('--assets', nargs='+', required=True, choices=ASSETS)
    parser.add_argument('--cameras', nargs='*', default=None,
                        help='Camera ids (e.g. 400004). Narrows only per-camera archives. Default: all cameras.')
    parser.add_argument('--dest', default='data/multiface')
    parser.add_argument('--dry-run', action='store_true', help='List the selected archives and sizes; fetch nothing.')
    args = parser.parse_args(argv)

    dest = Path(args.dest)
    for subject in args.subjects:
        archives = select_archives(list_archives(subject), args.sequences, args.assets, args.cameras)
        if not archives:
            logging.warning(f'{subject}: the selection matches no archive')
            continue
        if args.dry_run:
            sizes = {name: archive_size(subject, name) for name in archives}
            for name, size in sizes.items():
                print(f'{subject}/{name}\t{size / 1e6:.1f} MB')
            print(f'{subject}: {len(archives)} archives, {sum(sizes.values()) / 1e6:.1f} MB')
            continue
        checksums = read_checksums(subject)
        for name in archives:
            fetch_archive(subject, name, checksums[name], dest)


if __name__ == '__main__':
    main()
