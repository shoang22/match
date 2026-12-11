"""scripts/data/download_multiface.py: which release archives a selection fetches, how they land on disk, the checks
around a download, and the invariants of the shipped subset (configs/data/multiface_subset.json).

No network: fetching runs against a release written to a temporary folder and served through file:// URLs. Run: conda run -n match python -m pytest -q tests/test_multiface_download.py
"""
import hashlib
import importlib.util
import io
import json
import tarfile
import time
from pathlib import Path

import pytest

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


# A release on the local disk, served through file:// URLs, so fetching runs without network.

def write_release_archive(release, subject, name, members, mtime=0):
    """Write <release>/<subject>/<name> holding {path: bytes}, every member dated `mtime`. Returns its md5."""
    archive = release / subject / name
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'w') as tar:
        for path, data in members.items():
            info = tarfile.TarInfo(path)
            info.size = len(data)
            info.mtime = mtime
            tar.addfile(info, io.BytesIO(data))
    return hashlib.md5(archive.read_bytes()).hexdigest()


@pytest.fixture
def release(tmp_path, monkeypatch):
    root = tmp_path / 'release'
    monkeypatch.setattr(download_multiface, 'RELEASE_ROOT', root.as_uri())
    return root


MESH_MEMBERS = {
    'm--20180227--0000--6795937--GHS/tracked_mesh/SEN_x/000102.bin': b'verts',
    'm--20180227--0000--6795937--GHS/tracked_mesh/SEN_x/000102_transform.txt': b'pose',
}


def test_a_fetched_archive_is_extracted_in_the_release_layout_with_fresh_modification_times(tmp_path, release):
    # Hopper's scratch purges files not modified for 90 days; the release's files are dated 2019-2021.
    md5 = write_release_archive(release, '6795937', 'tracked_mesh--SEN_x.tar', MESH_MEMBERS, mtime=0)
    dest = tmp_path / 'multiface'
    download_multiface.fetch_archive('6795937', 'tracked_mesh--SEN_x.tar', md5, dest)
    for path, data in MESH_MEMBERS.items():
        assert (dest / path).read_bytes() == data
        assert (dest / path).stat().st_mtime > time.time() - 3600


def write_release_subject(release, subject, sequences, cameras, skip_images=()):
    """A subject of the release as the server lays it out: index page, CHECKSUM, metadata, and per sequence one
    tracked-mesh archive and one image archive per camera. `sequences` maps sequence -> frame IDs. `skip_images`
    holds (sequence, camera, frame) whose image the release lacks."""
    folder = f'm--20180227--0000--{subject}--GHS'
    archives = {}
    krt = ''.join(f'{c}\n1 0 0\n0 1 0\n0 0 1\n0 0 0 0 0\n1 0 0 0\n0 1 0 0\n0 0 1 0\n\n' for c in cameras)
    frame_list = ''.join(f'{s} {f}\n' for s, frames in sequences.items() for f in frames)
    archives['metadata.tar'] = {f'{folder}/KRT': krt.encode(), f'{folder}/frame_list.txt': frame_list.encode()}
    for seq, frames in sequences.items():
        archives[f'tracked_mesh--{seq}.tar'] = {
            f'{folder}/tracked_mesh/{seq}/{f}{suffix}': b'x' for f in frames for suffix in ('.bin', '_transform.txt')}
        for cam in cameras:
            archives[f'images--{seq}_cam{cam}.tar'] = {
                f'{folder}/images/{seq}/{cam}/{f}.png': b'png' for f in frames if (seq, cam, f) not in skip_images}
    md5s = {name: write_release_archive(release, subject, name, members) for name, members in archives.items()}
    (release / subject / 'CHECKSUM').write_text(''.join(f'{md5}  {name}\n' for name, md5 in md5s.items()))
    rows = ''.join(
        f'<tr><td>2021-10-03</td><td>18:11:56</td><td>{(release / subject / name).stat().st_size}</td>'
        f'<td><a href="{download_multiface.RELEASE_ROOT}/{subject}/{name}">{name}</a></td></tr>\n'
        for name in ['CHECKSUM', *archives])
    (release / subject / 'index.html').write_text(f'<html><body><table>\n{rows}</table></body></html>')
    return folder


def write_subset(path, subjects, assets=('metadata', 'mesh', 'image')):
    path.write_text(json.dumps({'assets': list(assets), 'subjects': subjects}))
    return path


def test_a_subset_file_fetches_each_subjects_own_sequences_and_cameras(tmp_path, release):
    a = write_release_subject(release, '6795937', {'SEN_x': ['000102', '000105'], 'SEN_y': ['000300']},
                              cameras=['400001', '400002', '400003'])
    b = write_release_subject(release, '8870559', {'SEN_x': ['000900']}, cameras=['400001', '400002', '400003'])
    subset = write_subset(tmp_path / 'subset.json', {
        '6795937': {'sequences': ['SEN_x'], 'cameras': ['400001', '400002']},
        '8870559': {'sequences': ['SEN_x'], 'cameras': ['400003']},
    })
    dest = tmp_path / 'multiface'
    download_multiface.main(['--subset', str(subset), '--dest', str(dest)])

    assert sorted(p.name for p in (dest / a / 'images' / 'SEN_x').iterdir()) == ['400001', '400002']
    assert sorted(p.name for p in (dest / b / 'images' / 'SEN_x').iterdir()) == ['400003']
    assert sorted(p.name for p in (dest / a / 'tracked_mesh').iterdir()) == ['SEN_x']
    assert (dest / a / 'KRT').exists() and (dest / b / 'frame_list.txt').exists()


def test_a_selection_that_would_leave_less_than_the_free_space_margin_fetches_nothing(tmp_path, release):
    write_release_subject(release, '6795937', {'SEN_x': ['000102']}, cameras=['400001'])
    subset = write_subset(tmp_path / 'subset.json', {'6795937': {'sequences': ['SEN_x'], 'cameras': ['400001']}})
    dest = tmp_path / 'multiface'
    with pytest.raises(download_multiface.NotEnoughDiskSpace):
        download_multiface.main(['--subset', str(subset), '--dest', str(dest), '--min-free-gb', '1e9'])
    assert not list(dest.rglob('*.png'))


def test_a_rerun_skips_archives_already_extracted(tmp_path, release):
    folder = write_release_subject(release, '6795937', {'SEN_x': ['000102']}, cameras=['400001'])
    subset = write_subset(tmp_path / 'subset.json', {'6795937': {'sequences': ['SEN_x'], 'cameras': ['400001']}})
    dest = tmp_path / 'multiface'
    download_multiface.main(['--subset', str(subset), '--dest', str(dest)])
    for archive in (release / '6795937').glob('*.tar'):
        archive.unlink()  # a refetch would now fail
    download_multiface.main(['--subset', str(subset), '--dest', str(dest)])
    assert (dest / folder / 'images' / 'SEN_x' / '400001' / '000102.png').exists()


SUBSET = json.loads(Path('configs/data/multiface_subset.json').read_text())


def test_the_subset_holds_out_two_or_three_subjects_and_their_scripts_from_training():
    heldout = set(SUBSET['heldout_subjects'])
    assert 2 <= len(heldout) <= 3 and heldout <= set(SUBSET['subjects'])
    heldout_scripts = {q for s in heldout for q in SUBSET['subjects'][s]['sequences']}
    for subject, selection in SUBSET['subjects'].items():
        if subject not in heldout:
            assert not heldout_scripts & set(selection['sequences']), subject


def test_the_evaluation_sequence_belongs_to_a_held_out_subject_with_held_out_cameras_on_disk():
    evaluation = SUBSET['evaluation']
    assert evaluation['subject'] in SUBSET['heldout_subjects']
    selection = SUBSET['subjects'][evaluation['subject']]
    assert evaluation['sequence'] in selection['sequences']
    assert set(evaluation['heldout_cameras']) <= set(selection['cameras'])


def test_every_subject_has_cameras_for_the_12_camera_angle_slots_and_spares():
    for subject, selection in SUBSET['subjects'].items():
        assert len(set(selection['cameras'])) >= 15, subject


def test_a_frame_the_release_lacks_an_image_for_stops_the_run_and_names_the_file(tmp_path, release):
    folder = write_release_subject(release, '6795937', {'SEN_x': ['000102', '000105']}, cameras=['400001', '400002'],
                                   skip_images={('SEN_x', '400002', '000105')})
    subset = write_subset(tmp_path / 'subset.json', {'6795937': {'sequences': ['SEN_x'], 'cameras': ['400001', '400002']}})
    with pytest.raises(download_multiface.IncompleteSubset, match=f'{folder}/images/SEN_x/400002/000105.png'):
        download_multiface.main(['--subset', str(subset), '--dest', str(tmp_path / 'multiface')])
