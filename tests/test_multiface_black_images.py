"""scripts/data/multiface_black_images.py: which Multiface views are all black (#79, #81).

Seam: `find_blank_views(root, kind)` over a tree laid out as the release's images or as the Sapiens masks
(<root>/<capture folder>/[images/]<sequence>/<camera>/<frame>.png), and `count_by_view`. CPU-only:
  conda run -n match python -m pytest -q tests/test_multiface_black_images.py
"""
import importlib.util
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

    blank = black.find_blank_views(tmp_path, kind='images')

    assert sorted(blank) == [('6674443', 'SEN_a', '400002', '000105'), ('6674443', 'SEN_a', '400004', '000105')]


def test_empty_masks_are_found(tmp_path):
    masks = tmp_path / FOLDER / 'SEN_a' / '400002'
    write(masks / '000102.png', np.zeros((64, 40), np.uint8))
    head = np.zeros((64, 40), np.uint8)
    head[10:20, 10:20] = 255
    write(masks / '000105.png', head)

    assert black.find_blank_views(tmp_path, kind='masks') == [('6674443', 'SEN_a', '400002', '000102')]


def test_blank_views_are_counted_per_subject_sequence_and_camera_with_their_frames():
    views = [('1', 's', '400002', '000108'), ('1', 's', '400002', '000105'), ('1', 's', '400004', '000105'),
             ('2', 't', '400002', '000999')]

    assert black.count_by_view(views) == [
        dict(subject='1', sequence='s', camera='400002', blank=2, frames='000105, 000108'),
        dict(subject='1', sequence='s', camera='400004', blank=1, frames='000105'),
        dict(subject='2', sequence='t', camera='400002', blank=1, frames='000999')]
