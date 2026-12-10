"""Multiface captures (registry name `multiface`).

A capture folder of the Multiface release, `m--<date>--<time>--<subject>--GHS`, contains:
    KRT                                             per camera: id, K (3 rows), distortion, [R|t] world->camera (mm)
    frame_list.txt                                  '<sequence> <frame>' per line, for every sequence of the subject
    images/<sequence>/<camera>/<frame>.png          linear colour, as Ava-256's images
    tracked_mesh/<sequence>/<frame>.bin             float32 (7306, 3), head coordinates (mm)
    tracked_mesh/<sequence>/<frame>_transform.txt   3x4 head pose [R|t], head -> world (mm)

Only the sequences with an `images/<sequence>` folder are used, since a downloaded subset holds a few of the
listed sequences. One sequence is one sequence for clip building.

The release has no foreground masks; they come from `mask_directory`, with the image tree's layout:
`<mask_directory>/<capture folder>/<sequence>/<camera>/<frame>.png`. Segmentations, if
`sapiens_segmentation_directory` is given, use the same layout.

Multiface comes from the same Mugsy capture setup as Ava-256 and keeps its conventions: calibration (K as
stored, undistorted images), the head pose, the tracked mesh's 7306 vertices in the template's order (mapped to
the 5741 cleaned vertices as Ava-256's are, #75) and the images' colour correction.

Framing: most of Multiface's cameras have longer lenses than Ava-256's (f about 3.8 image heights against Ava's
2.48), so at Ava's image size and head crop the head would be 1.5x larger and cut off. Each camera's images,
masks and segmentations are therefore zoomed about its principal point to Ava's focal length (in image heights),
padding with zeros, and its K is scaled to match. The base class's resize and head crop then frame the head as in
an Ava-256 crop. In `sg_parts` the padding is labelled PADDING_SEGMENTATION_CLASS, a class in the training
configs' `noloss_masks`, so the image losses ignore it (a config whose `noloss_masks` lacks that class would
supervise the padding as black background).

TEMPEH's UV maps (`uv_directory`, #71) are read as they are, not zoomed: TEMPEH renders them with the cameras of
its own samples from this dataset, which are already zoomed (configs/tempeh/save_predictions_multiface.yml).
"""
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from match.data import ava256_dataset, base_dataset

logger = logging.getLogger(__name__)

asset_dir = 'assets'
VALIDATION_IDS_PATH = f'{asset_dir}/multiface/validation_ids.json'
NUM_TRACKED_VERTS = 7306
# Multiface's cameras run at 30 fps (arXiv 2207.11243). Checked against the release's audio (#74): subject 8870559's
# 50 sentence sequences have 29.8-30.0 frames per second of their audio track, and SEN_a_good_morrow_to_you_my_boy
# has 123 frames in 4.100 s.
CAMERA_FPS = 30
# Ava-256's cameras: f = 1937 to 1954 px in MATCH's 786-row Ava images
AVA_FOCAL_PER_IMAGE_HEIGHT = 1950 / 786
# The Sapiens class that labels the zoom's padding in `sg_parts`: one of the classes the training configs list in
# `noloss_masks` (the pretrained uv_res_1024 config, train_match.gin), so the image losses ignore the padding
SEGMENTATION_LABELS_PATH = f'{asset_dir}/sapiens/segmentation_labels.json'
PADDING_SEGMENTATION_CLASS = 'Torso'


def load_validation_ids(path: str = VALIDATION_IDS_PATH) -> List[str]:
    """The held-out subjects (a JSON list of subject ids)."""
    if not Path(path).is_file():
        raise FileNotFoundError(f'The Multiface validation-ids asset {path} is missing; it lists the held-out '
                                f'subjects (`heldout_subjects` of configs/data/multiface_subset.json) as a JSON list.')
    with open(path, 'r') as f:
        return [str(s) for s in json.load(f)]


class MultifaceCapture(base_dataset.MugsyCapture):
    """A Multiface capture folder, `m--<mcd>--<mct>--<sid>--GHS`."""

    def __init__(self, folder: str):
        _, mcd, mct, sid, _ = folder.split('--')
        super().__init__(mcd=mcd, mct=mct, sid=sid)
        self.folder = folder

    def folder_name(self) -> str:
        return self.folder

    @staticmethod
    def is_capture_folder(name: str) -> bool:
        parts = name.split('--')
        return len(parts) == 5 and parts[0] == 'm'


class MultifaceSingleCaptureDataset(base_dataset.BaseSingleCaptureDataset):
    """One Multiface capture (one subject).

    World normalization: mm to m, then the median head position of the subjects in
    configs/data/multiface_subset.json is subtracted, so heads sit at the origin as Ava-256's do.

    Args (besides the base class's):
        mask_directory: root of the foreground masks, see the module docstring. Required.
        sapiens_segmentation_directory: root of the Sapiens part segmentations, same layout. Optional.
        segment: if given, keep only the frames of this sequence (as Ava-256's `segment`), before frame_stride.
    """

    SCALE_FACTOR = np.array(1. / 1000, dtype=np.float32)
    SCENE_CENTER = np.array([0.0108, 0.0094, 1.0068], dtype=np.float32)

    def __init__(self, capture: MultifaceCapture, mask_directory: Optional[str] = None,
                 sapiens_segmentation_directory: str = '', segment: Optional[str] = None, **kwargs):
        if not mask_directory:
            raise ValueError('The Multiface dataset requires `mask_directory`: the release has no foreground masks '
                             '(see match/data/multiface_dataset.py for the layout).')
        self.mask_dir = Path(mask_directory) / capture.folder_name()
        self.segmentation_dir = (Path(sapiens_segmentation_directory) / capture.folder_name()
                                 if sapiens_segmentation_directory else None)
        self.segment = segment  # set before super().__init__, which calls load_metadata
        self.original2cleaned_vert_mapping = np.load(f'{asset_dir}/ava256/original_2_cleaned_vertmapping.npy')
        with open(SEGMENTATION_LABELS_PATH, 'r') as f:
            self.segmentation_labels = json.load(f)
        super().__init__(capture=capture, **kwargs)

    # --- metadata ---

    def load_metadata(self):
        self._load_frame_list()
        self.krt_dict = self._load_krt()
        self._flag_missing_files()
        self._read_native_size()
        self._zoom_to_ava_focal_length()

    def _load_frame_list(self):
        downloaded = {p.name for p in (self.dir / 'images').iterdir() if p.is_dir()} \
            if (self.dir / 'images').is_dir() else set()
        rows = []
        self.sequence_frame_ids = defaultdict(list)  # every listed frame of each downloaded sequence, before filters
        with open(self.dir / 'frame_list.txt', 'r') as f:
            for line in f:
                if line.strip():
                    sequence, frame_id = line.split()
                    if sequence in downloaded:
                        rows.append((sequence, frame_id))
                        self.sequence_frame_ids[sequence].append(frame_id)
        if self.segment is not None:
            if self.segment not in self.sequence_frame_ids:
                raise ValueError(f"Segment '{self.segment}' has no images under {self.dir / 'images'}; downloaded "
                                 f'sequences: {sorted(self.sequence_frame_ids)}')
            rows = [r for r in rows if r[0] == self.segment]
        rows = rows[::self.frame_stride]
        rows = [r for r in rows if not any(r[0].startswith(s) for s in self.skip_sequences)]
        if self.nframes is not None and self.nframes > 0:
            rows = rows[:self.nframes]
        self.frame_ids = [frame_id for _, frame_id in rows]
        self.frame_sequence = {frame_id: sequence for sequence, frame_id in rows}

    def _load_krt(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Cameras of the KRT file that have images in any of the used sequences."""
        with open(self.dir / 'KRT', 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
        sequences = set(self.frame_sequence.values())
        cameras = {}
        self.calibrated_camera_ids = set()
        for i in range(0, len(lines), 8):
            camera_id = lines[i]
            self.calibrated_camera_ids.add(camera_id)
            K = np.array([[float(v) for v in lines[i + j].split()] for j in (1, 2, 3)])
            dist = np.array([float(v) for v in lines[i + 4].split()])
            extrin = np.array([[float(v) for v in lines[i + j].split()] for j in (5, 6, 7)])
            if not np.allclose(dist, 0):
                raise ValueError(f'{self.dir}/KRT: camera {camera_id} has non-zero distortion {dist.tolist()}; '
                                 f'Multiface images are expected to be undistorted.')
            if any((self.dir / 'images' / s / camera_id).is_dir() for s in sequences):
                cameras[camera_id] = dict(intrin=K, extrin=extrin, dist=np.zeros(5))
        return cameras

    def _flag_missing_files(self):
        """Marks frame/camera pairs without an image or a mask invalid, so the base class skips them."""
        frames_by_sequence = defaultdict(list)
        for frame_id in self.frame_ids:
            frames_by_sequence[self.frame_sequence[frame_id]].append(frame_id)
        for sequence, frame_ids in frames_by_sequence.items():
            for camera_id in self.krt_dict:
                for kind, folder in (('image', self.dir / 'images'), ('mask', self.mask_dir)):
                    camera_dir = folder / sequence / camera_id
                    on_disk = {p.stem for p in camera_dir.iterdir()} if camera_dir.is_dir() else set()
                    missing = [f for f in frame_ids if f not in on_disk]
                    for frame_id in missing:
                        self.invalid_frame_cameras[frame_id].append(camera_id)
                    if missing:
                        logger.warning(f'{self.dir}: camera {camera_id} has a missing {kind} in {len(missing)} of '
                                       f'{len(frame_ids)} frames of {sequence} (frame(s) {", ".join(missing[:5])}'
                                       f'{", ..." if len(missing) > 5 else ""}); these frame/camera pairs are skipped.')

    def _read_native_size(self):
        """The images' size, from one image of each camera (only the header is read)."""
        sizes = {}
        for camera_id in self.krt_dict:
            for frame_id in self.frame_ids:
                if camera_id not in self.invalid_frame_cameras[frame_id]:
                    with Image.open(self.image_path(frame_id, camera_id)) as img:
                        sizes[camera_id] = img.size
                    break
        if len(set(sizes.values())) > 1:
            raise ValueError(f'All cameras of a capture must share one image size; {self.dir} has '
                             f'{sorted(set(sizes.values()))}')
        self.native_width, self.native_height = sizes.popitem()[1] if sizes else (0, 0)

    def _zoom_to_ava_focal_length(self):
        """Per camera, the zoom that gives it Ava-256's focal length in image heights; K is scaled to match.

        The zoom is about the principal point, which therefore stays where it is.
        """
        self.zoom = {}
        for camera_id, krt in self.krt_dict.items():
            K = krt['intrin'].copy()
            focal = (K[0, 0] + K[1, 1]) / 2
            zoom = AVA_FOCAL_PER_IMAGE_HEIGHT * self.native_height / focal
            K[0, 0] *= zoom
            K[1, 1] *= zoom
            krt['intrin'] = K
            self.zoom[camera_id] = (zoom, K[0, 2], K[1, 2])

    def _zoomed(self, img: np.ndarray, camera_id: str, interpolation, border_value: int = 0) -> np.ndarray:
        """`img` (HxWxC, at any resolution of the camera's full image) zoomed by the camera's zoom about its
        principal point, padded with `border_value`."""
        zoom, cx, cy = self.zoom[camera_id]
        H, W = img.shape[:2]
        # principal point in this image's pixels (pixel centers at +0.5), then the affine map on pixel indices
        cx, cy = cx * W / self.native_width, cy * H / self.native_height
        M = np.array([[zoom, 0, (1 - zoom) * (cx - 0.5)], [0, zoom, (1 - zoom) * (cy - 0.5)]], dtype=np.float64)
        out = cv2.warpAffine(img, M, (W, H), flags=interpolation, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=border_value)
        return out.reshape(img.shape)

    def get_krt_dict(self):
        return self.krt_dict

    @property
    def height_original(self) -> int:
        return self.native_height

    @property
    def width_original(self) -> int:
        return self.native_width

    def get_frameid(self, idx: int) -> str:
        return self.frame_ids[idx]

    def num_frames(self) -> int:
        return len(self.frame_ids)

    def get_sequenceid(self, frame_id: str) -> str:
        return self.frame_sequence[frame_id]

    @property
    def frame_ids_per_second(self) -> int:
        """How many frame IDs pass per second of capture: CAMERA_FPS times the step between consecutive frame IDs of
        the used sequences in frame_list.txt (the step that most of a sequence's frames take, so a dropped frame
        doesn't count). Raises if the used sequences step differently.

        The v1 captures' sentence sequences step by 3, so 90 frame IDs pass per second, as on Ava-256's clock.
        """
        steps = {}
        for sequence in set(self.frame_sequence.values()):
            ids = [int(f) for f in self.sequence_frame_ids[sequence]]
            gaps = Counter(b - a for a, b in zip(ids, ids[1:]))
            if gaps:
                steps[sequence] = gaps.most_common(1)[0][0]
        if len(set(steps.values())) != 1:
            raise ValueError(f'{self.dir}/frame_list.txt: the used sequences step their frame IDs differently '
                             f'({steps}), so they have no one frame rate; evaluate one sequence at a time.')
        return CAMERA_FPS * steps.popitem()[1]

    def get_vertex_groups(self):
        return ava256_dataset.AVA_VERTEX_GROUPS

    def missing_camera_files(self, camera_id: str, frames: List[str]) -> List[base_dataset.MissingCameraFiles]:
        """What the capture lacks of a camera for `frames`: its KRT entry, and its image and mask per frame, per
        sequence. Empty if the camera is complete."""
        camera_id = str(camera_id)
        missing = []
        if camera_id not in self.calibrated_camera_ids:
            missing.append(base_dataset.MissingCameraFiles('calibration', str(self.dir / 'KRT'), list(frames)))
        frames_by_sequence = defaultdict(list)
        for frame_id in frames:
            frames_by_sequence[self.get_sequenceid(frame_id)].append(frame_id)
        for sequence, sequence_frames in frames_by_sequence.items():
            for asset, folder in (('image', self.dir / 'images'), ('mask', self.mask_dir)):
                camera_dir = folder / sequence / camera_id
                absent = [f for f in sequence_frames if not (camera_dir / f'{f}.png').is_file()]
                if absent:
                    missing.append(base_dataset.MissingCameraFiles(asset, str(camera_dir), absent))
        return missing

    # --- registered meshes (the sequence evaluation's correspondence error) ---

    def tracked_mesh_path(self, frame_id: str) -> Path:
        return self.dir / 'tracked_mesh' / self.get_sequenceid(frame_id) / f'{frame_id}.bin'

    def missing_registered_meshes(self) -> Optional[str]:
        """Why some frame of the frame list has no tracked mesh on disk (naming the first missing file), or None if
        every frame has one. The sequence evaluation scores correspondence error only on captures that answer None.
        """
        missing = [path for path in map(self.tracked_mesh_path, self.frame_ids) if not path.is_file()]
        if missing:
            return (f'no registered meshes on disk: {missing[0]} is missing ({len(missing)} of {len(self.frame_ids)} '
                    'frames; scripts/data/download_multiface.py --assets mesh)')
        return None

    # --- per frame ---

    def load_headpose_and_verts(self, frame_id: str) -> Tuple[np.ndarray, np.ndarray]:
        """Head pose (4x4, head -> world) and the cleaned 5741 tracked vertices in world coordinates (mm)."""
        mesh_dir = self.dir / 'tracked_mesh' / self.get_sequenceid(frame_id)
        headpose = np.eye(4, dtype=np.float32)
        headpose[:3] = np.loadtxt(mesh_dir / f'{frame_id}_transform.txt', dtype=np.float32)
        verts_path = self.tracked_mesh_path(frame_id)
        if not verts_path.exists() and not self.require_verts:
            verts = np.zeros((NUM_TRACKED_VERTS, 3), dtype=np.float32)
        else:
            verts = np.fromfile(verts_path, dtype=np.float32).reshape(NUM_TRACKED_VERTS, 3)
        verts = verts[self.original2cleaned_vert_mapping]
        verts = (headpose[:3, :3] @ verts.T).T + headpose[:3, -1][None]
        return headpose, verts.astype(np.float32)

    def image_path(self, frame_id: str, camera_id: str) -> Path:
        return self.dir / 'images' / self.get_sequenceid(frame_id) / camera_id / f'{frame_id}.png'

    def get_image_path(self, frame_id: str, camera_id: str) -> str:
        return str(self.image_path(frame_id, camera_id))

    def check_image(self, frame_id: str, camera_id: str):
        if not self.image_path(frame_id, camera_id).exists():
            raise FileNotFoundError(f'{self.image_path(frame_id, camera_id)} does not exist')

    def load_image(self, frame_id: str, camera_id: str) -> np.ndarray:
        """HxWx3 uint8, with Ava-256's colour correction (Multiface images are linear, as Ava-256's are) and
        zoomed to Ava-256's focal length."""
        with Image.open(self.image_path(frame_id, camera_id)) as img:
            img = np.asarray(img.convert('RGB')).astype(np.float32) / 255
        img = ava256_dataset.ava256_linear2srgb(img, dim=-1)
        img = np.clip(np.round(img * 255), 0, 255).astype(np.uint8)
        return self._zoomed(img, camera_id, cv2.INTER_LINEAR)

    def _read_single_channel(self, path: Path, camera_id: str, border_value: int = 0) -> np.ndarray:
        with Image.open(path) as img:
            if img.mode == 'P':
                img = img.convert('L')
            arr = np.asarray(img)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return self._zoomed(np.ascontiguousarray(arr[..., None]), camera_id, cv2.INTER_NEAREST, border_value)

    def load_fg_mask(self, frame_id: str, camera_id: str) -> np.ndarray:
        return self._read_single_channel(
            self.mask_dir / self.get_sequenceid(frame_id) / camera_id / f'{frame_id}.png', camera_id)

    def load_sg(self, frame_id: str, camera_id: str) -> Optional[np.ndarray]:
        """Sapiens part labels, zoomed like the image, with the zoom's padding labelled PADDING_SEGMENTATION_CLASS so
        the image losses ignore it. Without a segmentation directory: Background, with the padding labelled, unless
        segmentations are required (then None, and the base class raises)."""
        padding_label = self.segmentation_labels[PADDING_SEGMENTATION_CLASS]
        if self.segmentation_dir is None:
            if self.require_segmentation:
                return None
            background = np.zeros((self.native_height, self.native_width, 1), dtype=np.uint8)
            return self._zoomed(background, camera_id, cv2.INTER_NEAREST, border_value=padding_label)
        return self._read_single_channel(
            self.segmentation_dir / self.get_sequenceid(frame_id) / camera_id / f'{frame_id}.png', camera_id,
            border_value=padding_label)


class MultifaceMultiCaptureDataset(base_dataset.BaseMultiCaptureDataset):
    """The Multiface captures under `root_path`, one per subject.

    `training=True` drops the held-out subjects of the validation-ids asset (assets/multiface/validation_ids.json),
    `training=False` keeps only them, and `None` keeps all.
    """
    SINGLE_CAPTURE_DATASET_CLS = MultifaceSingleCaptureDataset

    @staticmethod
    def folder_parser(base_dir, training: bool | None = None) -> Tuple[List[MultifaceCapture], List[Path]]:
        heldout = load_validation_ids() if training is not None else []
        captures, dirs = [], []
        for path in sorted(Path(base_dir).iterdir()):
            if not (path.is_dir() and MultifaceCapture.is_capture_folder(path.name)):
                continue
            capture = MultifaceCapture(path.name)
            if training is not None and (capture.sid in heldout) == training:
                continue
            captures.append(capture)
            dirs.append(str(path))
        return captures, dirs


class MultifaceDataLoader(base_dataset.ParentDataLoader):
    DATASET_CLS = MultifaceMultiCaptureDataset
