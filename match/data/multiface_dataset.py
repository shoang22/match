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
an Ava-256 crop. In `sg_parts` the padding is labelled NOLOSS_SEGMENTATION_CLASS, a class in the training
configs' `noloss_masks`, so the image losses ignore it (a config whose `noloss_masks` lacks that class would
supervise the padding as black background).

Studio background inside the masks (#76): Multiface's studio background is near black, and the Sapiens masks take
some of it in, between hair strands, along the hair outline and beside the neck. MATCH renders no Gaussians there,
so each such pixel would cost nearly the full error in the image losses and the image metrics (Ava-256's light
backgrounds make the same pixels cheap). `studio_background` finds them in each view, and the dataset takes them out
of `mask` and labels them NOLOSS_SEGMENTATION_CLASS in `sg_parts`, as it does the zoom's padding: the image losses
skip them through `noloss_masks`, and the sequence evaluation's image metrics, which average over `mask`, skip them
too. `remove_studio_background=False` reads the masks as they are on disk, as TEMPEH's stored predictions saw them
(configs/tempeh/save_predictions_multiface.yml).

TEMPEH's UV maps (`uv_directory`, #71) are read as they are, not zoomed: TEMPEH renders them with the cameras of
its own samples from this dataset, which are already zoomed (configs/tempeh/save_predictions_multiface.yml).

UV maps in the zoom's padding (#80): TEMPEH's UV maps cover the head wherever the zoomed camera sees it, the padding
included (about 10% of a held-out subject's UV map pixels lie there). MATCH matches texels to image patches through
the UV maps, and the padding is outside the mask, so MATCH's white input background stands there: those texels would
take white as their colour and the predicted head would fade wherever an input camera's image ends (the face's edge,
the neck, the back of the head). The dataset therefore zeroes the UV maps where the camera has no image, which is how
MATCH reads a view that doesn't see a texel. `drop_uv_in_padding=False` reads them as TEMPEH wrote them.

Blank views (#89): some images of the release are all black (#81: 96 of the subset's 76,410 images, most in a
sentence's last frames; on held-out 002645310 in runs of 8-10 frames mid-sentence). The camera saw nothing there, so
the dataset treats such a view as a view that sees nothing, as it treats the zoom's padding: as an input, its UV map
is zeroed (MATCH gives it no correspondence, and the texels take their colour from the other views); as a render
target, its mask is empty and every pixel of `sg_parts` is labelled NOLOSS_SEGMENTATION_CLASS, so it is never scored.
Frames and cameras stay as they are: no frame is skipped and no camera swapped. A view is blank when its image's mean
brightness (`is_blank_image`) is below BLANK_IMAGE_MAX_MEAN. The masks can't tell: Sapiens labels about half of an
all-black image as foreground (#81). `is_blank_view` answers for one view.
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
from match.data.ava_framing import ava_zoom, zoom_matrix

logger = logging.getLogger(__name__)

asset_dir = 'assets'
VALIDATION_IDS_PATH = f'{asset_dir}/multiface/validation_ids.json'
NUM_TRACKED_VERTS = 7306
# Multiface's cameras run at 30 fps (arXiv 2207.11243). Checked against the release's audio (#74): subject 8870559's
# 50 sentence sequences have 29.8-30.0 frames per second of their audio track, and SEN_a_good_morrow_to_you_my_boy
# has 123 frames in 4.100 s. tests/test_multiface_frame_rate.py repeats the check where the audio is on disk.
CAMERA_FPS = 30
# The Sapiens class that labels the zoom's padding and the studio background inside the masks in `sg_parts`: one of
# the classes the training configs list in `noloss_masks` (the pretrained uv_res_1024 config, train_match.gin), so
# the image losses ignore those pixels
SEGMENTATION_LABELS_PATH = f'{asset_dir}/sapiens/segmentation_labels.json'
NOLOSS_SEGMENTATION_CLASS = 'Torso'
# Studio background (see `studio_background`): dark means every channel below this, after the colour correction
# (sRGB in [0, 1]). The background is at the sensor's black level, 0.06 after the correction.
STUDIO_BACKGROUND_MAX_BRIGHTNESS = 0.1
# The radius of the disk that must fit in a dark patch for it to count as background, in image heights: 8 px in the
# v1 rig's 2048-row images. Dark hair is lit strand by strand, with darker gaps a few pixels wide between strands
# (checked on the black-haired subjects 002757580, 002645310 and 5372021 in #76).
STUDIO_BACKGROUND_MIN_RADIUS = 8 / 2048
# A view is blank (all black) when its image's mean brightness, in the release's 8-bit values before the colour
# correction, is below this (#79, #81). An all-black release image is 0 everywhere; a lit one is far above.
BLANK_IMAGE_MAX_MEAN = 1.0


def load_validation_ids(path: str = VALIDATION_IDS_PATH) -> List[str]:
    """The held-out subjects (a JSON list of subject ids)."""
    if not Path(path).is_file():
        raise FileNotFoundError(f'The Multiface validation-ids asset {path} is missing; it lists the held-out '
                                f'subjects (`heldout_subjects` of configs/data/multiface_subset.json) as a JSON list. '
                                f'Write it with scripts/data/write_multiface_validation_ids.py.')
    with open(path, 'r') as f:
        return [str(s) for s in json.load(f)]


def is_blank_image(pixels: np.ndarray) -> bool:
    """True for an all-black image: `pixels` (any shape, 8-bit values as stored in the release) average below
    BLANK_IMAGE_MAX_MEAN."""
    return float(np.mean(pixels)) < BLANK_IMAGE_MAX_MEAN


def studio_background(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The pixels of `mask` that show the dark studio background (HxW bool).

    image: HxWx3 uint8, colour-corrected (sRGB). mask: HxW bool, the foreground mask.

    A pixel is studio background when it lies in a dark patch (every channel below STUDIO_BACKGROUND_MAX_BRIGHTNESS)
    that a disk of STUDIO_BACKGROUND_MIN_RADIUS fits in, and that patch joins the dark background outside the mask.
    Dark hair has lit strands closer together than the disk; pupils, nostrils and an open mouth are dark but enclosed
    by the face. Reaching the image border is not enough: black-haired subjects' hair in deep shadow, cut off by the
    image border, holds such patches (002757580, #76).
    """
    brightest = cv2.max(cv2.max(image[..., 0], image[..., 1]), image[..., 2])  # numpy's max over axis -1 is slow
    dark = (brightest < STUDIO_BACKGROUND_MAX_BRIGHTNESS * 255).astype(np.uint8)
    radius = max(1, round(STUDIO_BACKGROUND_MIN_RADIUS * image.shape[0]))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    patches = cv2.morphologyEx(dark, cv2.MORPH_OPEN, disk).astype(bool)
    n, labels = cv2.connectedComponents(patches.astype(np.uint8), connectivity=8)
    joins_background = np.zeros(n, bool)
    joins_background[np.unique(labels[patches & ~mask])] = True
    joins_background[0] = False  # the label of the pixels that are no patch
    return mask & joins_background[labels]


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
        remove_studio_background: take the studio background inside the masks out of `mask` and out of the image
            losses (#76, see the module docstring). False reads the masks as they are on disk.
        drop_uv_in_padding: zero TEMPEH's UV maps in the zoom's padding (#80, see the module docstring). False reads
            them as TEMPEH wrote them.
    """

    SCALE_FACTOR = np.array(1. / 1000, dtype=np.float32)
    SCENE_CENTER = np.array([0.0108, 0.0094, 1.0068], dtype=np.float32)

    def __init__(self, capture: MultifaceCapture, mask_directory: Optional[str] = None,
                 sapiens_segmentation_directory: str = '', segment: Optional[str] = None,
                 remove_studio_background: bool = True, drop_uv_in_padding: bool = True, **kwargs):
        if not mask_directory:
            raise ValueError('The Multiface dataset requires `mask_directory`: the release has no foreground masks '
                             '(see match/data/multiface_dataset.py for the layout).')
        self.mask_dir = Path(mask_directory) / capture.folder_name()
        self.segmentation_dir = (Path(sapiens_segmentation_directory) / capture.folder_name()
                                 if sapiens_segmentation_directory else None)
        self.segment = segment  # set before super().__init__, which calls load_metadata
        self.remove_studio_background = remove_studio_background
        self.drop_uv_in_padding = drop_uv_in_padding
        self._last_view = {}
        self._blank = {}  # (frame_id, camera_id) -> whether the view's image is blank, for every view read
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
        downloaded = {p.name for p in self.image_dir.iterdir() if p.is_dir()} if self.image_dir.is_dir() else set()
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
                raise ValueError(f"Segment '{self.segment}' has no images under {self.image_dir}; downloaded "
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
            if any((self.image_dir / s / camera_id).is_dir() for s in sequences):
                cameras[camera_id] = dict(intrin=K, extrin=extrin, dist=np.zeros(5))
        return cameras

    def _flag_missing_files(self):
        """Marks frame/camera pairs without an image or a mask invalid, so the base class skips them."""
        for camera_id in self.krt_dict:
            for asset, camera_dir, missing in self._missing_views(camera_id, self.frame_ids):
                for frame_id in missing:
                    self.invalid_frame_cameras[frame_id].append(camera_id)
                logger.warning(f'{self.dir}: camera {camera_id} has a missing {asset} in {len(missing)} frame(s) '
                               f'under {camera_dir} (frame(s) {", ".join(missing[:5])}'
                               f'{", ..." if len(missing) > 5 else ""}); these frame/camera pairs are skipped.')

    def _missing_views(self, camera_id: str, frames: List[str]) -> List[base_dataset.MissingCameraFiles]:
        """The camera's images and masks that are not on disk for `frames`, per sequence, from one listing of each
        of the camera's folders."""
        frames_by_sequence = defaultdict(list)
        for frame_id in frames:
            frames_by_sequence[self.get_sequenceid(frame_id)].append(frame_id)
        missing = []
        for sequence_frames in frames_by_sequence.values():
            for asset, root in ((base_dataset.CameraAsset.IMAGE, self.image_dir),
                                (base_dataset.CameraAsset.MASK, self.mask_dir)):
                paths = [self._view_path(root, f, camera_id) for f in sequence_frames]
                camera_dir = paths[0].parent
                on_disk = {p.name for p in camera_dir.iterdir()} if camera_dir.is_dir() else set()
                absent = [f for f, path in zip(sequence_frames, paths) if path.name not in on_disk]
                if absent:
                    missing.append(base_dataset.MissingCameraFiles(asset, str(camera_dir), absent))
        return missing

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
            zoom, cx, cy = ava_zoom(K, self.native_height)
            self.zoom[camera_id] = (zoom, cx, cy)
            K[0, 0] *= zoom
            K[1, 1] *= zoom
            krt['intrin'] = K

    def _zoomed(self, img: np.ndarray, camera_id: str, interpolation, border_value: int = 0) -> np.ndarray:
        """`img` (HxWxC, at any resolution of the camera's full image) zoomed by the camera's zoom about its
        principal point, padded with `border_value`."""
        zoom, cx, cy = self.zoom[camera_id]
        H, W = img.shape[:2]
        # principal point in this image's pixels
        cx, cy = cx * W / self.native_width, cy * H / self.native_height
        out = cv2.warpAffine(img, zoom_matrix(zoom, cx, cy), (W, H), flags=interpolation,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=border_value)
        return out.reshape(img.shape)

    @property
    def image_dir(self) -> Path:
        return self.dir / 'images'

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
            missing.append(base_dataset.MissingCameraFiles(base_dataset.CameraAsset.CALIBRATION, str(self.dir / 'KRT'),
                                                           list(frames)))
        return missing + self._missing_views(camera_id, frames)

    # --- registered meshes (the sequence evaluation's correspondence error) ---

    def _tracked_mesh_path(self, frame_id: str, suffix: str) -> Path:
        """tracked_mesh/<sequence>/<frame><suffix>: the mesh ('.bin') or the head pose ('_transform.txt')."""
        return self.dir / 'tracked_mesh' / self.get_sequenceid(frame_id) / f'{frame_id}{suffix}'

    def tracked_mesh_path(self, frame_id: str) -> Path:
        return self._tracked_mesh_path(frame_id, '.bin')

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
        headpose = np.eye(4, dtype=np.float32)
        headpose[:3] = np.loadtxt(self._tracked_mesh_path(frame_id, '_transform.txt'), dtype=np.float32)
        verts_path = self.tracked_mesh_path(frame_id)
        if not verts_path.exists() and not self.require_verts:
            verts = np.zeros((NUM_TRACKED_VERTS, 3), dtype=np.float32)
        else:
            verts = np.fromfile(verts_path, dtype=np.float32).reshape(NUM_TRACKED_VERTS, 3)
        verts = verts[self.original2cleaned_vert_mapping]
        verts = (headpose[:3, :3] @ verts.T).T + headpose[:3, -1][None]
        return headpose, verts.astype(np.float32)

    def _view_path(self, root: Path, frame_id: str, camera_id: str) -> Path:
        """<root>/<sequence>/<camera>/<frame>.png: the layout of the images, the masks and the segmentations."""
        return root / self.get_sequenceid(frame_id) / camera_id / f'{frame_id}.png'

    def image_path(self, frame_id: str, camera_id: str) -> Path:
        return self._view_path(self.image_dir, frame_id, camera_id)

    def get_image_path(self, frame_id: str, camera_id: str) -> str:
        return str(self.image_path(frame_id, camera_id))

    def check_image(self, frame_id: str, camera_id: str):
        if not self.image_path(frame_id, camera_id).exists():
            raise FileNotFoundError(f'{self.image_path(frame_id, camera_id)} does not exist')

    def _view(self, frame_id: str, camera_id: str) -> dict:
        """What load_image, load_sg and load_fg_mask share of one view (the base class calls them one after the
        other per view), kept for the last view only."""
        if self._last_view.get('key') != (frame_id, camera_id):
            self._last_view = {'key': (frame_id, camera_id)}
        return self._last_view

    def _native_image(self, frame_id: str, camera_id: str) -> np.ndarray:
        """HxWx3 uint8 with Ava-256's colour correction (Multiface images are linear, as Ava-256's are), in the
        camera's own framing."""
        view = self._view(frame_id, camera_id)
        if 'image' not in view:
            with Image.open(self.image_path(frame_id, camera_id)) as img:
                img = np.asarray(img.convert('RGB'))
            self._blank[(frame_id, camera_id)] = is_blank_image(img)
            img = img.astype(np.float32) / 255
            img = ava256_dataset.ava256_linear2srgb(img, dim=-1)
            view['image'] = np.clip(np.round(img * 255), 0, 255).astype(np.uint8)
        return view['image']

    def is_blank_view(self, frame_id: str, camera_id: str) -> bool:
        """Whether the view's image is all black (see the module docstring), read once per view."""
        key = (frame_id, str(camera_id))
        if key not in self._blank:
            self._native_image(*key)
        return self._blank[key]

    def load_image(self, frame_id: str, camera_id: str) -> np.ndarray:
        """HxWx3 uint8, colour-corrected and zoomed to Ava-256's focal length."""
        return self._zoomed(self._native_image(frame_id, camera_id), camera_id, cv2.INTER_LINEAR)

    @staticmethod
    def _read_single_channel(path: Path) -> np.ndarray:
        with Image.open(path) as img:
            if img.mode == 'P':
                img = img.convert('L')
            arr = np.asarray(img)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return np.array(arr)

    def _mask_path(self, frame_id: str, camera_id: str) -> Path:
        return self._view_path(self.mask_dir, frame_id, camera_id)

    def _studio_background(self, frame_id: str, camera_id: str, shape: Tuple[int, int]) -> np.ndarray:
        """The view's studio background inside the mask (`studio_background`), HxW bool at `shape`; none if the
        dataset keeps it (`remove_studio_background=False`)."""
        if not self.remove_studio_background:
            return np.zeros(shape, bool)
        view = self._view(frame_id, camera_id)
        if 'studio_background' not in view:
            image = self._native_image(frame_id, camera_id)
            mask = self._read_single_channel(self._mask_path(frame_id, camera_id)) > 0
            if mask.shape != image.shape[:2]:
                mask = cv2.resize(mask.astype(np.uint8), image.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
            view['studio_background'] = studio_background(image, mask)
        background = view['studio_background']
        if background.shape != tuple(shape):
            background = cv2.resize(background.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        return background

    def load_uv(self, frame_id: str, camera_id: str) -> Optional[np.ndarray]:
        """TEMPEH's UV map (rendered with the zoomed camera, so not zoomed here), zeroed in the zoom's padding unless
        the dataset keeps it there (`drop_uv_in_padding`); all zero for a blank view, which sees nothing."""
        uv = super().load_uv(frame_id, camera_id)
        if uv is None:
            return uv
        if self.is_blank_view(frame_id, camera_id):
            return np.zeros_like(uv)
        if not self.drop_uv_in_padding:
            return uv
        uv = np.array(uv)
        in_image = self._zoomed(np.ones((*uv.shape[:2], 1), np.uint8), camera_id, cv2.INTER_NEAREST)[..., 0]
        uv[in_image == 0] = 0
        return uv

    def _zoomed_single_channel(self, arr: np.ndarray, camera_id: str, border_value: int = 0) -> np.ndarray:
        return self._zoomed(np.ascontiguousarray(arr[..., None]), camera_id, cv2.INTER_NEAREST, border_value)

    def load_fg_mask(self, frame_id: str, camera_id: str) -> np.ndarray:
        """The foreground mask without the studio background it took in (unless the dataset keeps it), zoomed like
        the image; empty for a blank view."""
        mask = self._read_single_channel(self._mask_path(frame_id, camera_id))
        if self.is_blank_view(frame_id, camera_id):
            mask[:] = 0
        mask[self._studio_background(frame_id, camera_id, mask.shape)] = 0
        return self._zoomed_single_channel(mask, camera_id)

    def load_sg(self, frame_id: str, camera_id: str) -> Optional[np.ndarray]:
        """Sapiens part labels, zoomed like the image, with the zoom's padding and the studio background inside the
        mask labelled NOLOSS_SEGMENTATION_CLASS so the image losses ignore them; a blank view is labelled so all over.
        Without a segmentation directory:
        Background, with those pixels labelled, unless segmentations are required (then None, and the base class
        raises)."""
        noloss_label = self.segmentation_labels[NOLOSS_SEGMENTATION_CLASS]
        if self.segmentation_dir is None:
            if self.require_segmentation:
                return None
            sg = np.zeros((self.native_height, self.native_width), dtype=np.uint8)
        else:
            sg = self._read_single_channel(self._view_path(self.segmentation_dir, frame_id, camera_id))
        sg[self._studio_background(frame_id, camera_id, sg.shape)] = noloss_label
        if self.is_blank_view(frame_id, camera_id):
            sg[:] = noloss_label
        return self._zoomed_single_channel(sg, camera_id, border_value=noloss_label)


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
