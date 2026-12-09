"""scripts/data/download_multiface.py: which release archives a selection of sequences, assets and cameras fetches.

No network. Run: conda run -n match python -m pytest -q tests/test_multiface_download.py
"""
import importlib.util

spec = importlib.util.spec_from_file_location('download_multiface', 'scripts/data/download_multiface.py')
download_multiface = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_multiface)

# Archive names as a subject's index page lists them: subject-level archives, sequences packed in one archive,
# and long sequences whose images and textures are split per camera.
INDEX = [
    'CHECKSUM',
    'index.html',
    'audio.tar',
    'metadata.tar',
    'images--E001_Neutral_Eyes_Open.tar',
    'tracked_mesh--E001_Neutral_Eyes_Open.tar',
    'unwrapped_uv_1024--E001_Neutral_Eyes_Open.tar',
    'images--E0010_Other.tar',
    'tracked_mesh--E0010_Other.tar',
    'images--E002_Swallow_cam400002.tar',
    'images--E002_Swallow_cam400004.tar',
    'unwrapped_uv_1024--E002_Swallow_cam400002.tar',
    'unwrapped_uv_1024--E002_Swallow_cam400004.tar',
    'tracked_mesh--E002_Swallow.tar',
]


def select(**kwargs):
    return download_multiface.select_archives(INDEX, **kwargs)


def test_meshes_and_metadata_of_one_sequence_fetch_only_those_two_archives():
    assert select(sequences=['E001_Neutral_Eyes_Open'], assets=['mesh', 'metadata']) == [
        'metadata.tar',
        'tracked_mesh--E001_Neutral_Eyes_Open.tar',
    ]


def test_a_sequence_name_matches_whole_names_not_prefixes():
    assert select(sequences=['E001'], assets=['mesh']) == []


def test_camera_selection_keeps_only_those_cameras_of_per_camera_archives():
    assert select(sequences=['E002_Swallow'], assets=['image', 'texture', 'mesh'], cameras=['400004']) == [
        'images--E002_Swallow_cam400004.tar',
        'tracked_mesh--E002_Swallow.tar',
        'unwrapped_uv_1024--E002_Swallow_cam400004.tar',
    ]


def test_without_a_camera_selection_every_camera_is_fetched():
    assert select(sequences=['E002_Swallow'], assets=['image']) == [
        'images--E002_Swallow_cam400002.tar',
        'images--E002_Swallow_cam400004.tar',
    ]


def test_a_sequence_packed_in_one_archive_is_fetched_whole_even_with_a_camera_selection():
    assert select(sequences=['E001_Neutral_Eyes_Open'], assets=['image'], cameras=['400004']) == [
        'images--E001_Neutral_Eyes_Open.tar',
    ]
