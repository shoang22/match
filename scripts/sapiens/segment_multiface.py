"""Foreground masks and Sapiens part segmentations for the Multiface subset (#70).

The Multiface release has no foreground masks. This script runs the Sapiens 1B Goliath segmentation checkpoint,
the model and 28-class label set of Ava-256's part segmentations, once over every image of the subset's
sequences and cameras, and writes two single-channel PNGs per image, at the image's raw size:

  SEGMENTATION_DIR/<capture folder>/<sequence>/<camera>/<frame>.png   class index per pixel
  MASK_DIR/<capture folder>/<sequence>/<camera>/<frame>.png           255 where the class is not Background

That is the layout the `multiface` dataset reads (`sapiens_segmentation_directory`, `mask_directory`). Images are
preprocessed as for Ava-256's segmentations (vis_seg_ava.py): gamma 2.2 on the linear PNGs, squashed to 1024x768.
Before that, each camera's image is zoomed out to Ava-256's focal length about its principal point, as the dataset
zooms it, so the head is framed as in Ava-256; the labels are mapped back to the raw framing. In Multiface's own
tighter framing Sapiens labels up to a fifth of the face as arms, legs and shoes, classes the image losses skip.

Per subject, a subject is processed only once every image the subset selects for it is on disk; otherwise it is
skipped and reported, so a subject still downloading is left for a rerun. Images that already have both outputs
are skipped, and outputs are written through temporary files, so an interrupted run can be rerun as is. A finished
subject gets two contact sheets of the middle frame of its first sequence across its cameras, to check quality:
  MASK_DIR/contact_sheets/<capture folder>.png            mask overlay (foreground red, green outline)
  SEGMENTATION_DIR/contact_sheets/<capture folder>.png    part labels in Sapiens' colours

Run it in the sapiens_lite conda env (scripts/sapiens/install_environment.sh) from the repo root, or through
configs/sapiens/segment_multiface.gin:

  conda run --no-capture-output -n sapiens_lite python scripts/sapiens/segment_multiface.py \\
      data/multiface data/sapiens_masks/multiface data/sapiens_segmentations/multiface/sapiens_1b \\
      --subset configs/data/multiface_subset.json [--subjects 6795937 ...]
"""

import argparse
import functools
import importlib.util
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_masks import SapiensSegmenter, _overlay, foreground_mask  # noqa: E402  (same folder; runs outside `match`)

# Ava-256's segmentation preprocessing (third_party/sapiens/lite/demo/zip_image_dataset.py, gamma_correction_cv):
# a gamma of 2.2 on the linear images, through a lookup table that truncates to uint8
GAMMA = 2.2
GAMMA_LUT = (((np.arange(256) / 255.0) ** (1.0 / GAMMA)) * 255).astype(np.uint8)


# Ava-256's cameras: f = 1937 to 1954 px in MATCH's 786-row Ava images (as match/data/multiface_dataset.py)
AVA_FOCAL_PER_IMAGE_HEIGHT = 1950 / 786


def _zoom_matrix(zoom, cx, cy):
    """The dataset's zoom about the principal point (cx, cy), as an affine map on pixel indices."""
    return np.array([[zoom, 0, (1 - zoom) * (cx - 0.5)], [0, zoom, (1 - zoom) * (cy - 0.5)]], dtype=np.float64)


class AvaSegmenter(SapiensSegmenter):
    """Runs a Sapiens segmentation module on linear images, preprocessed as for Ava-256's segmentations.

    As in vis_seg_ava.py: gamma 2.2, then a resize to the model input that does not keep the aspect ratio
    (Multiface's 1334x2048 images have Ava-256's aspect ratio, so the squash is the same as Ava's), Sapiens
    mean/std, and the logits upsampled to the raw image size before the argmax. The upsampling runs on the model's
    device. Returns uint8 class maps.

    `zooms` gives per image (zoom, cx, cy): the image is first zoomed about (cx, cy) as the `multiface` dataset
    zooms it to Ava-256's focal length (black padding), so Sapiens sees the head framed as in Ava-256. Segmented in
    Multiface's own, 1.5x tighter framing, it labels patches of face as arms, legs and shoes. The logits are then
    sampled back at the raw image's pixels, so the class maps are in the raw framing the dataset expects.
    """

    MIN_BATCH = 2

    def __call__(self, images, zooms=None):
        import torch
        import torch.nn.functional as F

        zooms = zooms or [(1.0, 0.0, 0.0)] * len(images)
        in_h, in_w = self.input_shape
        inputs = []
        for img, zoom in zip(images, zooms):
            h, w = img.shape[:2]
            if zoom[0] != 1.0:
                img = cv2.warpAffine(img, _zoom_matrix(*zoom), (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            inputs.append(self._normalize(cv2.resize(GAMMA_LUT[img], (in_w, in_h), interpolation=cv2.INTER_LINEAR)))
        batch = torch.stack(inputs)
        if len(batch) < self.MIN_BATCH:  # the exported checkpoint's batch dimension starts at 2
            batch = torch.cat([batch, batch[:1].expand(self.MIN_BATCH - len(batch), -1, -1, -1)])
        class_maps = []
        with torch.no_grad():
            logits = self.model(batch.to(self.device, self.dtype))
            for img, zoom, img_logits in zip(images, zooms, logits):
                h, w = img.shape[:2]
                # each raw pixel's centre in the zoomed image, normalized for grid_sample (align_corners=False,
                # which samples the logits as a bilinear upsampling to the zoomed image's size would)
                M = torch.tensor(_zoom_matrix(*zoom), dtype=torch.float32, device=img_logits.device)
                v, u = torch.meshgrid(torch.arange(h, device=M.device, dtype=torch.float32),
                                      torch.arange(w, device=M.device, dtype=torch.float32), indexing='ij')
                x = M[0, 0] * u + M[0, 2]
                y = M[1, 1] * v + M[1, 2]
                grid = torch.stack([(x + 0.5) / w * 2 - 1, (y + 0.5) / h * 2 - 1], dim=-1)[None]
                up = F.grid_sample(img_logits[None].float(), grid, mode='bilinear', align_corners=False)
                class_maps.append(up[0].argmax(dim=0).to(torch.uint8).cpu().numpy())
        return class_maps


def _read_image(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f'could not read image {path}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _write_png(path, array):
    """Writes through a temporary file, so an interrupted run never leaves a truncated PNG that a rerun would
    take for a finished one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.stem}.tmp.png')
    if not cv2.imwrite(str(tmp), np.asarray(array, dtype=np.uint8)):
        raise IOError(f'could not write {tmp}')
    os.replace(tmp, path)


def _capture_folder(data_dir, subject):
    folders = [p for p in Path(data_dir).iterdir() if p.is_dir() and p.name.split('--')[3:4] == [subject]]
    if len(folders) != 1:
        raise FileNotFoundError(f'expected one capture folder m--<date>--<time>--{subject}--GHS in {data_dir}, '
                                f'found {[p.name for p in folders]}')
    return folders[0]


def _intrinsics(capture_dir):
    """Camera id -> 3x3 K, from the capture's KRT (8 non-blank lines per camera: id, K, distortion, [R|t])."""
    lines = [line.strip() for line in (capture_dir / 'KRT').read_text().splitlines() if line.strip()]
    return {lines[i]: np.array([[float(v) for v in lines[i + j].split()] for j in (1, 2, 3)])
            for i in range(0, len(lines), 8)}


def ava_zoom(K, image_height):
    """(zoom, cx, cy) that gives a camera Ava-256's focal length in image heights, about its principal point: the
    zoom the `multiface` dataset applies to its images."""
    return AVA_FOCAL_PER_IMAGE_HEIGHT * image_height / ((K[0, 0] + K[1, 1]) / 2), K[0, 2], K[1, 2]


def _subject_images(capture_dir, sequences, cameras):
    """(sequence, camera, frame) of every image the subset selects, in frame_list.txt's order."""
    wanted = set(sequences)
    rows = [line.split() for line in (capture_dir / 'frame_list.txt').read_text().splitlines() if line.strip()]
    return [(seq, cam, frame) for seq, frame in rows if seq in wanted for cam in cameras]


REPO_ROOT = Path(__file__).resolve().parents[2]


def _goliath_palette():
    """The 28 class colours of Sapiens' own visualisations (vis_seg_ava.py's `_vis.jpg`)."""
    path = REPO_ROOT / 'third_party/sapiens/lite/demo/classes_and_palettes.py'
    spec = importlib.util.spec_from_file_location('classes_and_palettes', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return np.array(module.GOLIATH_PALETTE, dtype=np.float32)


def _mask_tile(rgb, class_map):
    return _overlay(rgb, foreground_mask(class_map))


def _segmentation_tile(rgb, class_map):
    """The class colours over the image at half opacity, as in Sapiens' visualisations."""
    return (0.5 * rgb + 0.5 * _goliath_palette()[class_map]).astype(np.uint8)


def _contact_sheet(tiles, labels, path, tile_width=400):
    columns = int(np.ceil(np.sqrt(len(tiles))))
    rows = int(np.ceil(len(tiles) / columns))
    h, w = tiles[0].shape[:2]
    tile_height = round(tile_width * h / w)
    sheet = np.zeros((rows * tile_height, columns * tile_width, 3), dtype=np.uint8)
    scale = tile_width / 512
    for i, (tile, label) in enumerate(zip(tiles, labels)):
        tile = cv2.resize(tile, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, label, (round(8 * scale), round(28 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), max(1, round(2 * scale)))
        r, c = divmod(i, columns)
        sheet[r * tile_height:(r + 1) * tile_height, c * tile_width:(c + 1) * tile_width] = tile
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)):
        raise IOError(f'could not write {path}')
    return path


def write_contact_sheets(capture_dir, sequence, frame, cameras, mask_dir, segmentation_dir):
    """Every camera's image of one frame with its mask overlaid (MASK_DIR/contact_sheets/<capture folder>.png) and
    with its part labels coloured (SEGMENTATION_DIR/contact_sheets/<capture folder>.png). Images are shown with the
    gamma the model saw."""
    rgbs, class_maps = [], []
    for cam in cameras:
        rgbs.append(GAMMA_LUT[_read_image(capture_dir / 'images' / sequence / cam / f'{frame}.png')])
        seg_path = Path(segmentation_dir) / capture_dir.name / sequence / cam / f'{frame}.png'
        class_maps.append(cv2.imread(str(seg_path), cv2.IMREAD_GRAYSCALE))
    labels = [f'cam{cam}' for cam in cameras]
    name = f'{capture_dir.name}.png'
    return [
        _contact_sheet([_mask_tile(r, m) for r, m in zip(rgbs, class_maps)], labels,
                       Path(mask_dir) / 'contact_sheets' / name),
        _contact_sheet([_segmentation_tile(r, m) for r, m in zip(rgbs, class_maps)], labels,
                       Path(segmentation_dir) / 'contact_sheets' / name),
    ]


@dataclass
class SubjectResult:
    capture_folder: str
    images: int = 0       # images the subset selects for the subject
    segmented: int = 0    # images segmented by this run (the others already had both outputs)
    missing: list = field(default_factory=list)  # selected images not on disk; the subject is then skipped
    contact_sheets: list = field(default_factory=list)  # [mask sheet, segmentation sheet] of a finished subject


def generate(data_dir, mask_dir, segmentation_dir, segment, subset_path, subjects=None, batch_size=8,
             log=functools.partial(print, flush=True)):
    """Writes the mask and segmentation of every image of the subset under data_dir. Returns {subject: SubjectResult}.

    A subject is processed only once all its selected images are on disk, so a subject still downloading is
    skipped whole (and reported) and done by a rerun. Images that already have both outputs are skipped.
    """
    subset = json.loads(Path(subset_path).read_text())
    results = {}
    for subject, selection in subset['subjects'].items():
        if subjects is not None and subject not in subjects:
            continue
        capture_dir = _capture_folder(data_dir, subject)
        items = _subject_images(capture_dir, selection['sequences'], selection['cameras'])
        result = results[subject] = SubjectResult(capture_dir.name, images=len(items))
        image_path = {(s, c, f): capture_dir / 'images' / s / c / f'{f}.png' for s, c, f in items}
        intrinsics = _intrinsics(capture_dir)
        result.missing = [p for p in image_path.values() if not p.is_file()]
        if result.missing:
            log(f'{subject}: skipped, {len(result.missing)} of {len(items)} images are not on disk '
                f'(first: {result.missing[0]})')
            continue
        todo = [(s, c, f) for s, c, f in items
                if not all((Path(d) / capture_dir.name / s / c / f'{f}.png').is_file()
                           for d in (mask_dir, segmentation_dir))]
        batches = [todo[start:start + batch_size] for start in range(0, len(todo), batch_size)]

        def write(item, class_map):
            rel = Path(capture_dir.name) / item[0] / item[1] / f'{item[2]}.png'
            _write_png(Path(segmentation_dir) / rel, class_map)
            _write_png(Path(mask_dir) / rel, foreground_mask(class_map))

        # reading and writing PNGs overlap with the model: the next batch is read while this one is segmented
        with ThreadPoolExecutor(max_workers=2 * batch_size) as pool:
            def read(batch):
                return [pool.submit(_read_image, image_path[item]) for item in batch]

            reads = read(batches[0]) if batches else []
            writes = []
            for i, batch in enumerate(batches):
                images = [r.result() for r in reads]
                reads = read(batches[i + 1]) if i + 1 < len(batches) else []
                zooms = [ava_zoom(intrinsics[cam], img.shape[0]) for (_, cam, _), img in zip(batch, images)]
                writes += [pool.submit(write, item, m) for item, m in zip(batch, segment(images, zooms=zooms))]
                result.segmented += len(batch)
                if (i + 1) % 50 == 0 or i + 1 == len(batches):
                    log(f'{subject}: {result.segmented}/{len(todo)} images')
            for w in writes:
                w.result()
        log(f'{subject}: {result.segmented} images segmented, {len(items) - result.segmented} already done')
        sequence = selection['sequences'][0]
        frames = [f for s, c, f in items if s == sequence and c == selection['cameras'][0]]
        result.contact_sheets = write_contact_sheets(capture_dir, sequence, frames[len(frames) // 2],
                                                     selection['cameras'], mask_dir, segmentation_dir)
        log(f'{subject}: contact sheets {", ".join(map(str, result.contact_sheets))}')
    return results


DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / 'assets/sapiens/checkpoints/bfloat16/seg/checkpoints/sapiens_1b'
    / 'sapiens_1b_goliath_best_goliath_mIoU_7994_epoch_151_bfloat16.pt2'
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data_dir', type=Path, help='folder holding the Multiface capture folders (data/multiface)')
    parser.add_argument('mask_dir', type=Path, help='root to write the foreground masks to')
    parser.add_argument('segmentation_dir', type=Path, help='root to write the part segmentations to')
    parser.add_argument('--subset', type=Path, required=True,
                        help='subset file listing each subject\'s sequences and cameras '
                             '(configs/data/multiface_subset.json)')
    parser.add_argument('--subjects', nargs='+', default=None, help='only these subjects (default: all of the subset)')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT,
                        help='Sapiens segmentation checkpoint (default: the repo\'s sapiens_1b bfloat16 .pt2)')
    parser.add_argument('--device', default='cuda:0', help='torch device (default: cuda:0)')
    parser.add_argument('--dtype', choices=['bfloat16', 'float16', 'float32'], default='bfloat16',
                        help='inference dtype for .pt2 checkpoints (default: bfloat16, as for Ava-256)')
    parser.add_argument('--batch-size', type=int, default=8, help='images per forward pass (default: 8)')
    parser.add_argument('--shape', type=int, nargs=2, default=[1024, 768], metavar=('H', 'W'),
                        help='model input size (default: 1024 768, as for Ava-256)')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    import torch

    from capture_masks import load_model

    model, dtype = load_model(args.checkpoint, args.device, getattr(torch, args.dtype))
    segment = AvaSegmenter(model, input_shape=args.shape, device=args.device, dtype=dtype)
    results = generate(args.data_dir, args.mask_dir, args.segmentation_dir, segment, subset_path=args.subset,
                       subjects=args.subjects, batch_size=args.batch_size)
    done = [s for s, r in results.items() if not r.missing]
    skipped = [s for s, r in results.items() if r.missing]
    print(f'done: {" ".join(done) or "none"}; skipped (images not all on disk, rerun later): '
          f'{" ".join(skipped) or "none"}')


if __name__ == '__main__':
    main()
