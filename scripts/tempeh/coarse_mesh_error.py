"""How far TEMPEH's coarse mesh is from Multiface's registered (tracked) mesh, per frame (#81).

TEMPEH's predictions (configs/tempeh/save_predictions_multiface.yml) are <prediction_dir>/<subject>/<sequence>/
<frame>/verts.npy: the 5741 cleaned template vertices in the capture's world frame (mm). The registered mesh is the
release's tracked_mesh/<sequence>/<frame>.bin (7306 vertices, head coordinates) moved to world by
<frame>_transform.txt and reduced to the cleaned vertices, as the `multiface` dataset loads it. Only the capture
folder's tracked meshes are needed, not its images.

Per frame: the per-vertex distance (median, mean, 90th percentile), and its split into a rigid part and the rest. The
rigid part is the best rotation and translation of the coarse mesh onto the registered one (Kabsch): its rotation
angle and the offset between the two meshes' centroids. `rigid_median_mm` is the median distance left after it, the
error in the mesh's shape.

Run over the Multiface subset (configs/data/multiface_subset.json), writing one CSV row per frame and printing the
summaries per subject and per sequence. --captures needs only the subset's metadata and tracked meshes:
  python scripts/data/download_multiface.py --subset configs/data/multiface_subset.json --assets metadata mesh \\
      --dest data/multiface_meshes_t81
  PYTHONPATH=$(pwd) conda run -n match python scripts/tempeh/coarse_mesh_error.py \
      --captures data/multiface_meshes_t81 --predictions data/tempeh_predictions/multiface/subset_stride1/multiface \
      --out experiments/coarse_mesh_error/frames.csv
"""
import argparse
import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

CLEANED_VERT_MAPPING_PATH = 'assets/ava256/original_2_cleaned_vertmapping.npy'
NUM_TRACKED_VERTS = 7306


def subject_of(capture_dir: Path) -> str:
    """m--<date>--<time>--<subject>--GHS -> <subject>"""
    return Path(capture_dir).name.split('--')[3]


def tracked_frames(capture_dir: Path, sequences: Optional[List[str]] = None) -> List[tuple]:
    """(sequence, frame) in frame_list.txt order, for the sequences with a tracked_mesh folder (or the given ones)."""
    capture_dir = Path(capture_dir)
    frames = []
    for line in (capture_dir / 'frame_list.txt').read_text().splitlines():
        if not line.strip():
            continue
        sequence, frame = line.split()
        wanted = sequence in sequences if sequences is not None else (capture_dir / 'tracked_mesh' / sequence).is_dir()
        if wanted:
            frames.append((sequence, frame))
    return frames


def registered_mesh(capture_dir: Path, sequence: str, frame: str, mapping: np.ndarray) -> tuple:
    """(head pose 4x4 head -> world, cleaned vertices in world mm)"""
    mesh_dir = Path(capture_dir) / 'tracked_mesh' / sequence
    pose = np.eye(4)
    pose[:3] = np.loadtxt(mesh_dir / f'{frame}_transform.txt')
    verts = np.fromfile(mesh_dir / f'{frame}.bin', np.float32).reshape(NUM_TRACKED_VERTS, 3)[mapping]
    return pose, verts.astype(np.float64) @ pose[:3, :3].T + pose[:3, 3]


def kabsch(source: np.ndarray, target: np.ndarray) -> tuple:
    """Rotation R and translation t minimising |R source + t - target|."""
    mu_s, mu_t = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - mu_s).T @ (target - mu_t))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1, 1, d]) @ u.T
    return rotation, mu_t - rotation @ mu_s


def frame_errors(capture_dir: Path, prediction_dir: Path, sequences: Optional[List[str]] = None) -> List[Dict]:
    """One row per frame of the capture's tracked sequences that has a prediction. See the module docstring."""
    capture_dir, subject = Path(capture_dir), subject_of(capture_dir)
    mapping = np.load(CLEANED_VERT_MAPPING_PATH)
    rows = []
    for sequence, frame in tracked_frames(capture_dir, sequences):
        prediction = Path(prediction_dir) / subject / sequence / frame / 'verts.npy'
        if not prediction.exists():
            logging.warning(f'{subject} {sequence} {frame}: no TEMPEH prediction')
            continue
        coarse = np.load(prediction).astype(np.float64)
        pose, registered = registered_mesh(capture_dir, sequence, frame, mapping)
        error = np.linalg.norm(coarse - registered, axis=1)
        rotation, translation = kabsch(coarse, registered)
        rigid_error = np.linalg.norm(coarse @ rotation.T + translation - registered, axis=1)
        rows.append(dict(
            subject=subject, sequence=sequence, frame=frame,
            median_mm=float(np.median(error)), mean_mm=float(error.mean()),
            p90_mm=float(np.percentile(error, 90)),
            rigid_median_mm=float(np.median(rigid_error)),
            rigid_translation_mm=float(np.linalg.norm(coarse.mean(0) - registered.mean(0))),
            rigid_rotation_deg=float(np.rad2deg(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))),
        ))
    return rows


def summarize(rows: List[Dict], by=('subject',)) -> List[Dict]:
    """The median over frames of every numeric column, per group of `by` columns, in first-seen order."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in by), []).append(row)
    numeric = [k for k, v in rows[0].items() if isinstance(v, float)]
    return [dict(zip(by, key), frames=len(group), **{k: float(np.median([r[k] for r in group])) for k in numeric})
            for key, group in groups.items()]


def markdown_table(rows: List[Dict]) -> str:
    cells = [[f'{v:.1f}' if isinstance(v, float) else str(v) for v in row.values()] for row in rows]
    return '\n'.join(['| ' + ' | '.join(rows[0]) + ' |', '|' + '---|' * len(rows[0])] +
                     ['| ' + ' | '.join(c) + ' |' for c in cells])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--captures', required=True, help='Folder holding the m--*--GHS capture folders.')
    parser.add_argument('--predictions', required=True, help="TEMPEH's <out_dir>/multiface.")
    parser.add_argument('--subset', default='configs/data/multiface_subset.json')
    parser.add_argument('--out', required=True, help='CSV, one row per frame.')
    args = parser.parse_args(argv)

    import json
    subset = json.loads(Path(args.subset).read_text())['subjects']
    rows = []
    for subject, selection in subset.items():
        capture_dir = next(Path(args.captures).glob(f'm--*--{subject}--GHS'))
        rows += frame_errors(capture_dir, args.predictions, selection['sequences'])
        logging.info(f'{subject}: {sum(r["subject"] == subject for r in rows)} frames')
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(markdown_table(summarize(rows)))
    print()
    print(markdown_table(summarize(rows, by=('subject', 'sequence'))))


if __name__ == '__main__':
    logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s', level=logging.INFO)
    main()
