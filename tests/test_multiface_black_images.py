"""scripts/data/multiface_black_images.py: which Multiface views are all black (#79, #81).

Seams: `find_blank_views(root)` over images laid out as the release
(<root>/<capture folder>/images/<sequence>/<camera>/<frame>.png), `scan_archive` over a release image archive read
as a stream, and `count_by_view`. CPU-only:
  conda run -n match python -m pytest -q tests/test_multiface_black_images.py
"""
import importlib.util
import io
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

spec = importlib.util.spec_from_file_location('multiface_black_images', 'scripts/data/multiface_black_images.py')
black = importlib.util.module_from_spec(spec)
spec.loader.exec_module(black)

FOLDER = 'm--20180226--0000--6674443--GHS'


def write(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def test_all_black_images_are_found_and_lit_ones_are_not(tmp_path):
    images = tmp_path / FOLDER / 'images' / 'SEN_a'
    lit = np.full((64, 40, 3), 30, np.uint8)
    write(images / '400002' / '000102.png', lit)
    write(images / '400002' / '000105.png', np.zeros((64, 40, 3), np.uint8))
    nearly_black = np.zeros((64, 40, 3), np.uint8)
    nearly_black[:2] = 5  # sensor noise on a few rows: mean well below 1
    write(images / '400004' / '000105.png', nearly_black)
    dark_face = np.zeros((64, 40, 3), np.uint8)
    dark_face[20:40, 10:30] = 12  # a dark but real image: mean above 1
    write(images / '400004' / '000102.png', dark_face)

    blank = black.find_blank_views(tmp_path)

    assert sorted(blank) == [('6674443', 'SEN_a', '400002', '000105'), ('6674443', 'SEN_a', '400004', '000105')]


def test_blank_views_are_counted_per_subject_sequence_and_camera_with_their_frames():
    views = [('1', 's', '400002', '000108'), ('1', 's', '400002', '000105'), ('1', 's', '400004', '000105'),
             ('2', 't', '400002', '000999')]

    assert black.count_by_view(views) == [
        dict(subject='1', sequence='s', camera='400002', blank=2, frames='000105, 000108'),
        dict(subject='1', sequence='s', camera='400004', blank=1, frames='000105'),
        dict(subject='2', sequence='t', camera='400002', blank=1, frames='000999')]


def test_blank_views_are_found_in_a_release_archive_read_as_a_stream(tmp_path):
    import io
    import tarfile
    capture = tmp_path / FOLDER
    write(capture / 'images' / 'SEN_a' / '400002' / '000102.png', np.full((64, 40, 3), 30, np.uint8))
    write(capture / 'images' / 'SEN_a' / '400002' / '000105.png', np.zeros((64, 40, 3), np.uint8))
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode='w') as tar:
        tar.add(capture, arcname=FOLDER)
    archive.seek(0)

    blank, scanned = black.scan_archive(archive)

    assert (blank, scanned) == ([('6674443', 'SEN_a', '400002', '000105')], 2)


class CountingReader(io.BytesIO):
    """A seekable archive that records how many bytes were read from it."""

    def __init__(self, data):
        super().__init__(data)
        self.bytes_read = 0

    def read(self, size=-1):
        chunk = super().read(size)
        self.bytes_read += len(chunk)
        return chunk


def test_a_seekable_archive_is_scanned_from_its_headers_and_its_small_images_only(tmp_path):
    capture = tmp_path / FOLDER
    textured = np.random.default_rng(0).integers(0, 256, (700, 700, 3), dtype=np.uint8)  # about 1.5 MB as PNG
    write(capture / 'images' / 'SEN_a' / '400002' / '000102.png', textured)
    write(capture / 'images' / 'SEN_a' / '400002' / '000105.png', np.zeros((700, 700, 3), np.uint8))
    write(capture / 'images' / 'SEN_a' / '400002' / '000108.png', np.full((700, 700, 3), 40, np.uint8))  # small, lit
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode='w') as tar:
        tar.add(capture, arcname=FOLDER)
    reader = CountingReader(archive.getvalue())

    blank, scanned = black.scan_archive_headers(reader)

    assert (blank, scanned) == ([('6674443', 'SEN_a', '400002', '000105')], 3)
    assert reader.bytes_read < 200_000  # the textured image's data is skipped
