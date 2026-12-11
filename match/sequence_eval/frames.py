"""Frame loading for the sequence evaluation run, with clear errors instead of silent skips.

The dataset's `__getitem__` silently moves on to the next frame when a frame fails to load, and
a held-out camera whose files are missing is silently replaced by the nearest other camera. Here every
frame of the configured frame list is loaded by ID, and the run stops with an error when a held-out
camera is incomplete, when the dataset picks other extra cameras than the configured held-out IDs, when
the fixed-view input camera of a flicker-only run (no held-out cameras) isn't an input, or when a frame
can't be loaded.
"""
from pathlib import Path

import numpy as np
import torch

from match.data.base_dataset import CameraAsset
from match.utils import data_util


class HeldOutCameraError(RuntimeError):
    """A held-out camera's images, masks or calibration are missing, or the dataset didn't pick it."""


class FixedViewCameraError(RuntimeError):
    """The configured fixed-view input camera of a flicker-only run isn't one of the inputs on some frame."""


class FrameLoadError(RuntimeError):
    """A frame of the evaluated sequence can't be loaded."""


def single_capture(dataset):
    """The one capture of a multi-capture dataset (the run evaluates one capture's segment)."""
    captures = list(dataset.single_capture_datasets.values())
    if len(captures) != 1:
        names = [str(c.dir) for c in captures]
        raise ValueError(f'The sequence evaluation needs exactly one capture, the dataset has {len(captures)}: {names}. '
                         "Set 'only_subjects' in the dataset kwargs.")
    capture = captures[0]
    if len(capture) == 0:
        raise ValueError(f'The frame list of {capture.dir} is empty for the configured segment, stride and nframes.')
    return capture


def frame_ids(capture):
    """The frame IDs to evaluate, in order: the capture's frame list after the segment, stride and nframes filters."""
    return [str(capture.get_frameid(i)) for i in range(capture.num_frames())]


def segment_ids(capture):
    """The sequences (Ava-256 segments; a calibrated capture is one sequence) the evaluated frames belong to."""
    return sorted({str(capture.get_sequenceid(f)) for f in frame_ids(capture)})


def closest_to_frontal(capture, camera_ids):
    """The camera whose position is closest in angle to straight in front of the subject (az = el = 0).

    Dataset coordinates have frontal cameras at -z (see data_util.sample_cameras_from_angles).
    """
    def cos_to_frontal(camera):
        position = np.asarray(capture.campos[camera], dtype=np.float64)
        return -position[2] / np.linalg.norm(position)
    return max(camera_ids, key=cos_to_frontal)


def camera_frames_on_disk(capture, camera, frames):
    """The frames (of `frames`) for which a camera has calibration, an image and a mask on disk."""
    missing = capture.missing_camera_files(str(camera), list(frames))
    return set(frames).difference(*(m.frames for m in missing))


def missing_tempeh(capture, frame, input_cameras):
    """What the dataset needs of a frame's TEMPEH prediction and doesn't find: the coarse mesh ('verts.npy') and the
    UV maps ('uv_cam<ID>.png') of the input cameras. Nothing is needed of a directory the dataset isn't given."""
    missing = []
    sequence = None
    for directory, files in [(capture.coarse_mesh_directory, ['verts.npy']),
                             (capture.uv_directory, [f'uv_cam{c}.png' for c in input_cameras])]:
        if directory is None:
            continue
        sequence = sequence or capture.get_sequenceid(frame)
        frame_dir = Path(directory, capture.sid, sequence, frame)
        missing += [str(frame_dir / f) for f in files if not (frame_dir / f).exists()]
    return missing


def check_heldout_cameras(capture, heldout_camera_ids, frames):
    """Raises HeldOutCameraError unless every held-out camera has calibration, an image and a mask for every frame.

    The capture reports what it lacks (`missing_camera_files`, which Ava-256 and Multiface captures implement);
    with no held-out cameras (a flicker-only run) nothing is checked.
    """
    problems = []
    for camera in heldout_camera_ids:
        for asset, location, missing in capture.missing_camera_files(str(camera), list(frames)):
            if asset is CameraAsset.CALIBRATION:
                problems.append(f'camera {camera}: calibration missing (no entry in {location})')
            else:
                problems.append(f'camera {camera}: {asset} missing for frames {missing} in {location}')
    if problems:
        raise HeldOutCameraError('Held-out cameras are incomplete:\n  ' + '\n  '.join(problems))


def check_fixed_view_input_camera(capture, camera, frames):
    """Raises FixedViewCameraError unless the dataset picks `camera` as an input on every frame."""
    camera = str(camera)
    if camera not in capture.cameras:
        raise FixedViewCameraError(f'The fixed-view input camera {camera} is not a camera of {capture.dir}')
    not_input = []
    for frame in frames:
        try:
            if camera not in capture.sample_cameras_from_camera_angles(frame):
                not_input.append(frame)
        except data_util.SkippableError as e:
            raise FrameLoadError(f'frame {frame} of {capture.dir} has no input cameras: {e}') from e
    if not_input:
        raise FixedViewCameraError(f'The fixed-view input camera {camera!r} is not an input on frames {not_input} '
                                   f'of {capture.dir}')


class SequenceFrames(torch.utils.data.Dataset):
    """Item i is the sample of the i-th evaluated frame, with exactly the configured held-out cameras as extra cameras.

    With no held-out cameras (a flicker-only run) samples have no 'extra_*' keys, and `fixed_view_input_camera`
    must be an input on every frame. 'blank' (and 'extra_blank') flag the views whose image is blank
    (`is_blank_view`), which the dataset passes on as views that saw nothing. Raises instead of retrying another frame, so it is safe to use in a DataLoader.
    """

    def __init__(self, capture, heldout_camera_ids, fixed_view_input_camera=None):
        self.capture = capture
        self.heldout_camera_ids = [str(c) for c in heldout_camera_ids]
        self.fixed_view_input_camera = None if fixed_view_input_camera is None else str(fixed_view_input_camera)
        self.frame_ids = frame_ids(capture)

    def __len__(self):
        return len(self.frame_ids)

    def __getitem__(self, i):
        capture, frame = self.capture, self.frame_ids[i]
        try:
            inputs = capture.sample_cameras_from_camera_angles(frame)
            used_as_input = [c for c in self.heldout_camera_ids if c in inputs]
            if used_as_input:
                raise HeldOutCameraError(f'frame {frame}: held-out cameras {used_as_input} were picked as inputs {inputs}')
            if self.fixed_view_input_camera is not None and self.fixed_view_input_camera not in inputs:
                raise FixedViewCameraError(f'frame {frame}: the fixed-view input camera {self.fixed_view_input_camera} '
                                           f'is not one of the inputs {inputs}')
            extras = capture.get_extra_camera_ids(frame, avoid_camera_ids=inputs)
            if extras != self.heldout_camera_ids:
                raise HeldOutCameraError(
                    f'frame {frame}: the dataset picked extra cameras {extras} for extra_camera_angles '
                    f'{capture.extra_camera_angles}, expected the held-out cameras {self.heldout_camera_ids}')
            self._check_input_uvs(frame, inputs)
            sample = capture.fetch_data_from_disk(frame_id=frame, camera_ids=inputs, extra_camera_ids=extras)
            # which views are blank (all black, #89), read after the views so the capture has them at hand
            sample['blank'] = torch.tensor([capture.is_blank_view(frame, c) for c in inputs])
            if extras:
                sample['extra_blank'] = torch.tensor([capture.is_blank_view(frame, c) for c in extras])
        except data_util.SkippableError as e:
            raise FrameLoadError(f'frame {frame} of {capture.dir} failed to load: {e}') from e
        extra_cameras = [str(c) for c in sample['extra_camera'].tolist()] if 'extra_camera' in sample else []
        if sample['frame'] != frame or extra_cameras != self.heldout_camera_ids:
            raise FrameLoadError(f'expected frame {frame} with extra cameras {self.heldout_camera_ids}, '
                                 f"got frame {sample['frame']} with {extra_cameras}")
        return sample

    def _check_input_uvs(self, frame, inputs):
        """The dataset silently zero-fills missing TEMPEH UV maps, which would corrupt the model input."""
        capture = self.capture
        if capture.uv_directory is None:
            return
        frame_dir = Path(capture.uv_directory, capture.sid, capture.get_sequenceid(frame), frame)
        missing = [c for c in inputs if not (frame_dir / f'uv_cam{c}.png').exists()]
        if missing:
            raise FrameLoadError(f'frame {frame}: TEMPEH UV maps missing for input cameras {missing} in {frame_dir}')
