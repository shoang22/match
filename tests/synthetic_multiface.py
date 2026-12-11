"""Writes a tiny capture in the Multiface release layout to disk, for the `multiface` dataset tests.

    <root>/m--<date>--0000--<subject>--GHS/
        KRT                                     per camera: id, 3 K rows, distortion row, 3 rows [R|t] world->camera
        frame_list.txt                          '<sequence> <frame>' per line
        images/<sequence>/<camera>/<frame>.png
        tracked_mesh/<sequence>/<frame>.bin     float32 (7306, 3), head coordinates (mm)
        tracked_mesh/<sequence>/<frame>_transform.txt   3x4 head pose [R|t], head -> world (mm)
    <mask_dir>/m--<date>--0000--<subject>--GHS/<sequence>/<camera>/<frame>.png

The 15 cameras sit at the directions the real subject 6795937's cameras have from its head
(configs/data/multiface_subset.json): 12 for MATCH's camera-angle slots, then 3 for the extra angles. The head is
at the median head position of the subset's subjects. All values here are ground truth, chosen independently of
the dataset code. K is written as Multiface's KRT stores it (no conversion of the pixel convention).
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

NATIVE_WIDTH, NATIVE_HEIGHT = 104, 160  # portrait, as Multiface's 1334x2048 images
NUM_VERTS = 7306
CLEANED_VERT_MAPPING_PATH = 'assets/ava256/original_2_cleaned_vertmapping.npy'

# Median of head_center_mm over the subjects of configs/data/multiface_subset.json, per axis (mm)
HEAD_CENTER_MM = np.array([10.8, 9.4, 1006.8])

# MATCH's 12 camera-angle slots [az, el] and the subset's 3 extra angles
AVA_CAMERA_ANGLES = [[0, 0], [0, -15], [20, 0], [20, 36], [20, -15], [-20, 0], [-20, 36],
                     [-20, -15], [40, -5], [40, 25], [-40, -5], [-40, 25]]
EXTRA_CAMERA_ANGLES = [[10, 10], [-30, 15], [60, 0]]

# Subject 6795937's cameras and their [az, el] from its head, from configs/data/multiface_subset.json: in slot
# order (the 12 slots, then the 3 extra angles), which is not the order of their IDs
CAMERA_ANGLES_DEG = {
    '400029': (-0.5, -0.2), '400049': (-3.7, -17.8), '400009': (18.7, -0.5), '400041': (18.1, 44.8),
    '400069': (14.1, -17.9), '400026': (-23.0, -7.5), '400007': (-5.7, 44.7), '400027': (-17.8, -17.7),
    '400063': (33.9, -7.9), '400060': (37.5, 16.5), '400018': (-48.4, -1.1), '400004': (-26.6, 16.9),
    '400016': (16.5, 10.0), '400028': (-35.9, 9.6), '400042': (59.0, -2.0),
}
SLOT_CAMERAS = list(CAMERA_ANGLES_DEG)[:12]
EXTRA_CAMERAS = list(CAMERA_ANGLES_DEG)[12:]

# The tracked mesh: a 10 mm ball of vertices around this point in head coordinates, off the head center and
# off every axis, so a mistake in applying the head pose moves it.
MESH_CENTER_HEAD_MM = np.array([25.0, -15.0, -55.0])
MESH_RADIUS_MM = 10.0
# The foreground mask: a disk around the projection of the mesh center, the size of a ball of this radius
MASK_RADIUS_MM = 22.0

IMAGE_COLOR = (60, 90, 40)


@dataclass
class SyntheticCamera:
    K: np.ndarray  # 3x3
    R: np.ndarray  # world -> camera rotation
    t: np.ndarray  # world -> camera translation (mm)

    def project(self, points_mm):
        cam = (self.R @ np.asarray(points_mm, dtype=np.float64).T).T + self.t
        uvw = (self.K @ cam.T).T
        return uvw[:, :2] / uvw[:, 2:]


@dataclass
class SyntheticMultifaceCapture:
    root: Path
    mask_dir: Path
    folder: str
    cameras: dict = field(default_factory=dict)      # camera id -> SyntheticCamera
    frames: dict = field(default_factory=dict)       # sequence -> its frame ids, in order
    headposes: dict = field(default_factory=dict)    # frame id -> 4x4 head -> world (mm)


def make_rig(focal_scale=None):
    """focal_scale: camera id -> factor on that camera's focal length (a longer lens at the same place)."""
    focal_scale = focal_scale or {}
    cameras = {}
    for i, (camera_id, (az, el)) in enumerate(CAMERA_ANGLES_DEG.items()):
        az, el = np.deg2rad(az), np.deg2rad(el)
        direction = np.array([np.sin(az) * np.cos(el), -np.sin(el), -np.cos(az) * np.cos(el)])
        center = HEAD_CENTER_MM + (980.0 + 7 * i) * direction
        z = -direction
        y = np.array([0.0, 1.0, 0.0]) - z[1] * z
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        R = np.stack([x, y, z])
        f = (470.0 + 5 * i) * focal_scale.get(camera_id, 1.0)
        K = np.array([[f, 0, NATIVE_WIDTH / 2 + 2 * (i % 3 - 1)], [0, f, NATIVE_HEIGHT / 2 + 3 * (i % 4 - 1.5)],
                      [0, 0, 1]])
        cameras[camera_id] = SyntheticCamera(K=K, R=R, t=-R @ center)
    return cameras


def headpose(frame_index):
    """Head -> world (mm): turned and tilted, and moving a little from frame to frame."""
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler('yxz', [25 + 2 * frame_index, 12, -6], degrees=True).as_matrix()
    pose[:3, 3] = HEAD_CENTER_MM + [1.5 * frame_index, -1.0 * frame_index, 0.5 * frame_index]
    return pose


def mesh_vertices(seed):
    """NUM_VERTS points in head coordinates.

    The template's 5741 cleaned vertices (assets/ava256/original_2_cleaned_vertmapping.npy) are spread through a
    ball of MESH_RADIUS_MM around MESH_CENTER_HEAD_MM. The other 1565, which no face of the template uses, sit
    behind the head, outside the foreground mask.
    """
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(NUM_VERTS, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    radii = MESH_RADIUS_MM * rng.uniform(0, 1, size=(NUM_VERTS, 1)) ** (1 / 3)
    verts = np.tile([0.0, 0.0, 150.0], (NUM_VERTS, 1))
    cleaned = np.load(CLEANED_VERT_MAPPING_PATH)
    verts[cleaned] = MESH_CENTER_HEAD_MM + (radii * directions)[cleaned]
    return verts.astype(np.float32)


def write_krt(path, cameras):
    blocks = []
    for camera_id, cam in cameras.items():
        rows = [camera_id, *(' '.join(f'{v:.9g}' for v in row) for row in cam.K), '0.0 0.0 0.0 0.0 0.0',
                *(' '.join(f'{v:.9g}' for v in row) for row in np.concatenate([cam.R, cam.t[:, None]], axis=1))]
        blocks.append('\n'.join(rows) + '\n')
    Path(path).write_text('\n'.join(blocks))


def mask_image(camera, pose):
    center_world = pose[:3, :3] @ MESH_CENTER_HEAD_MM + pose[:3, 3]
    u, v = camera.project(center_world[None])[0]
    depth = (camera.R @ center_world + camera.t)[2]
    radius_px = camera.K[0, 0] * MASK_RADIUS_MM / depth
    xs = np.arange(NATIVE_WIDTH)[None, :] + 0.5
    ys = np.arange(NATIVE_HEIGHT)[:, None] + 0.5
    inside = (xs - u) ** 2 + (ys - v) ** 2 <= radius_px ** 2
    return Image.fromarray(np.where(inside, 255, 0).astype(np.uint8))  # uint8 2-D: mode L


# Sapiens (Goliath) labels written into the synthetic segmentations
FACE_NECK_LABEL, LEFT_HAND_LABEL = 2, 5
HAND_ROWS = slice(100, 110)  # a hand across the full image width, below the face


def segmentation_image(camera, pose):
    """Face_Neck where the foreground mask is, a Left_Hand stripe across rows HAND_ROWS, Background elsewhere."""
    seg = np.where(np.asarray(mask_image(camera, pose)) > 0, FACE_NECK_LABEL, 0).astype(np.uint8)
    seg[HAND_ROWS] = LEFT_HAND_LABEL
    return Image.fromarray(seg)


def write_capture(root, mask_dir, subject='6795937', date='20180227', sequences=None, missing_images=(),
                  missing_masks=(), sequences_not_downloaded=(), color=IMAGE_COLOR, focal_scale=None,
                  segmentation_dir=None, missing_meshes=(), frame_step=3, black_images=()):
    """Writes one subject's capture.

    Args:
        sequences: sequence name -> number of frames. Frame ids step by `frame_step` (3 in the release: Multiface's
            30 fps on a 90 Hz clock) and run on from one sequence to the next.
        missing_images / missing_masks: (frame id, camera id) pairs to leave out.
        missing_meshes: frame ids whose tracked mesh (`<frame>.bin`) is left out; the head pose is still written.
        sequences_not_downloaded: sequence name -> number of frames, listed in frame_list.txt but without
            images, meshes or masks, as the release's frame list lists every sequence of a subject.
        color: RGB value of every image.
        black_images: (frame id, camera id) pairs whose image is all black (0 in every channel), as some images of
            the release are (#81); their masks are written as for any other view.
        focal_scale: camera id -> factor on its focal length, see `make_rig`.
        segmentation_dir: if given, Sapiens-style part segmentations (`segmentation_image`) are written there, in
            the masks' layout.
    """
    sequences = sequences if sequences is not None else {'SEN_first_sentence': 3, 'SEN_second_sentence': 2}
    folder = f'm--{date}--0000--{subject}--GHS'
    capture_dir, mask_root = Path(root) / folder, Path(mask_dir) / folder
    capture_dir.mkdir(parents=True, exist_ok=True)
    cameras = make_rig(focal_scale)
    write_krt(capture_dir / 'KRT', cameras)
    capture = SyntheticMultifaceCapture(root=Path(root), mask_dir=Path(mask_dir), folder=folder, cameras=cameras)

    image = np.empty((NATIVE_HEIGHT, NATIVE_WIDTH, 3), np.uint8)
    image[:] = color
    frame_list = []
    frame_number = 102
    all_sequences = [(s, n, True) for s, n in sequences.items()] + \
                    [(s, n, False) for s, n in dict(sequences_not_downloaded).items()]
    for sequence, nframes, downloaded in all_sequences:
        frame_ids = []
        for _ in range(nframes):
            frame_id = f'{frame_number:06d}'
            frame_number += frame_step
            frame_ids.append(frame_id)
            frame_list.append(f'{sequence} {frame_id}')
            if not downloaded:
                continue
            frame_index = len(capture.headposes)
            pose = headpose(frame_index)
            capture.headposes[frame_id] = pose
            mesh_dir = capture_dir / 'tracked_mesh' / sequence
            mesh_dir.mkdir(parents=True, exist_ok=True)
            if frame_id not in missing_meshes:
                mesh_vertices(seed=frame_index).tofile(mesh_dir / f'{frame_id}.bin')
            np.savetxt(mesh_dir / f'{frame_id}_transform.txt', pose[:3])
            for camera_id, cam in cameras.items():
                if (frame_id, camera_id) not in missing_images:
                    image_dir = capture_dir / 'images' / sequence / camera_id
                    image_dir.mkdir(parents=True, exist_ok=True)
                    black = (frame_id, camera_id) in black_images
                    Image.fromarray(np.zeros_like(image) if black else image).save(image_dir / f'{frame_id}.png')
                if (frame_id, camera_id) not in missing_masks:
                    camera_mask_dir = mask_root / sequence / camera_id
                    camera_mask_dir.mkdir(parents=True, exist_ok=True)
                    mask_image(cam, pose).save(camera_mask_dir / f'{frame_id}.png')
                if segmentation_dir is not None:
                    camera_seg_dir = Path(segmentation_dir) / folder / sequence / camera_id
                    camera_seg_dir.mkdir(parents=True, exist_ok=True)
                    segmentation_image(cam, pose).save(camera_seg_dir / f'{frame_id}.png')
        if downloaded:
            capture.frames[sequence] = frame_ids
        frame_number += 300  # a gap between sequences, as in the release
    (capture_dir / 'frame_list.txt').write_text('\n'.join(frame_list) + '\n')
    return capture
