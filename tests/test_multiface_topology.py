"""The topology gate of #66/#67: Multiface's tracked meshes against the Ava-256 template (assets/ava256/face_topology.obj).

Verdict: the vertex numbering is the template's, but the face lists and part of the UV layout differ, so Multiface
meshes are not in the Ava-256 template topology. The numbers asserted here are the differences reported on #66.

Needs assets/ and one subject's tracked meshes, fetched with
  condor/run.py configs/data/download_multiface_topology_check.gin   (about 40 MB into data/multiface)
The vertex-order check also needs TCE049's registered meshes (data/ava-256, see the README quick start).
Run: conda run -n match python -m pytest -q tests/test_multiface_topology.py
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from plyfile import PlyData

from match.utils import mesh_util

TEMPLATE = Path('assets/ava256/face_topology.obj')
SHIPPED_TOPOLOGY = Path('assets/ava256/multiface_topology.ptk')
TRACKED_MESHES = Path('data/multiface/m--20180227--0000--6795937--GHS/tracked_mesh/E001_Neutral_Eyes_Open')
AVA_REGISTERED_MESHES = Path('data/ava-256/20230807--0839--TCE049/decoder/kinematic_tracking/registration_vertices.zip')

if not TEMPLATE.exists():
    pytest.skip('assets/ is missing; see the worktree section of CLAUDE.md', allow_module_level=True)
if not TRACKED_MESHES.exists():
    pytest.skip('Multiface tracked meshes are missing; run condor/run.py '
                'configs/data/download_multiface_topology_check.gin', allow_module_level=True)


@pytest.fixture(scope='module')
def template():
    return mesh_util.load_obj(str(TEMPLATE))


@pytest.fixture(scope='module')
def tracked_mesh_paths():
    paths = sorted(TRACKED_MESHES.glob('*.obj'))
    return [paths[0], paths[len(paths) // 2], paths[-1]]


@pytest.fixture(scope='module')
def multiface(tracked_mesh_paths):
    return mesh_util.load_obj(str(tracked_mesh_paths[0]))


def faces(vi):
    return {tuple(f) for f in vi.tolist()}


def shared_face_rows(template, multiface):
    """Row indices into the template's and Multiface's face lists of the faces both have (same corners, same order)."""
    template_rows = {f: i for i, f in enumerate(map(tuple, template['vi'].tolist()))}
    pairs = [(template_rows[f], j) for j, f in enumerate(map(tuple, multiface['vi'].tolist())) if f in template_rows]
    return np.array(pairs).T


def edge_lengths(verts, face_list):
    return np.concatenate([np.linalg.norm(verts[face_list[:, i]] - verts[face_list[:, (i + 1) % 3]], axis=1)
                           for i in range(3)])


def test_multiface_has_the_template_vertex_count(template, multiface):
    assert len(multiface['v']) == len(template['v']) == 7306


def test_every_tracked_mesh_of_a_sequence_has_the_same_faces_and_uvs(multiface, tracked_mesh_paths):
    for path in tracked_mesh_paths[1:]:
        other = mesh_util.load_obj(str(path))
        assert np.array_equal(other['vi'], multiface['vi'])
        assert np.array_equal(other['vti'], multiface['vti'])
        assert np.array_equal(other['vt'], multiface['vt'])


def test_face_lists_differ_multiface_drops_270_template_vertices(template, multiface):
    template_faces, multiface_faces = faces(template['vi']), faces(multiface['vi'])
    assert (len(template_faces), len(multiface_faces)) == (11432, 10936)
    assert len(template_faces & multiface_faces) == 10764
    assert len(multiface_faces - template_faces) == 172
    assert len(template_faces - multiface_faces) == 668

    template_used, multiface_used = np.unique(template['vi']), np.unique(multiface['vi'])
    assert (len(template_used), len(multiface_used)) == (5741, 5471)
    dropped = np.setdiff1d(template_used, multiface_used)
    assert len(dropped) == 270
    assert len(np.setdiff1d(multiface_used, template_used)) == 0
    template_only = np.array(sorted(template_faces - multiface_faces))
    assert np.isin(template_only, dropped).any(axis=1).all(), 'every template-only face touches a dropped vertex'


def test_uvs_of_shared_faces_differ_in_one_patch(template, multiface):
    template_rows, multiface_rows = shared_face_rows(template, multiface)
    template_uv = template['vt'][template['vti'][template_rows]]
    multiface_uv = multiface['vt'][multiface['vti'][multiface_rows]]
    corner_error = np.abs(template_uv - multiface_uv).max(axis=-1)
    differing = corner_error > 1e-3

    # Multiface stores one UV per face corner (no shared vt); the template shares them.
    assert (len(template['vt']), len(multiface['vt'])) == (5779, 3 * 10936)
    assert differing.sum() == 1122
    assert len(np.unique(template['vi'][template_rows][differing])) == 188
    assert 0.011 < corner_error.max() < 0.012
    differing_uv = template_uv[differing]
    assert differing_uv.min() > 0.44 and differing_uv.max() < 0.56, 'the differing corners sit in one patch'


@pytest.mark.skipif(not AVA_REGISTERED_MESHES.exists(), reason="TCE049's registered meshes are missing")
def test_template_faces_give_comparable_edge_lengths_so_vertex_order_matches(template, multiface):
    with zipfile.ZipFile(AVA_REGISTERED_MESHES) as archive:
        ply = PlyData.read(io.BytesIO(archive.read(sorted(archive.namelist())[0])))
    ava = np.array([list(vertex) for vertex in ply['vertex'].data], dtype=np.float64)
    template_rows, _ = shared_face_rows(template, multiface)
    face_list = template['vi'][template_rows]

    ratio = edge_lengths(multiface['v'], face_list) / edge_lengths(ava, face_list)

    # Two people with the same vertex order: edge lengths agree up to face shape. A permuted order gives
    # ratios around 20.
    assert 0.9 < np.median(ratio) < 1.1
    assert np.mean((ratio > 1 / 3) & (ratio < 3)) > 0.98


def test_shipped_multiface_topology_is_the_multiface_face_list_on_its_used_vertices(multiface):
    shipped = torch.load(SHIPPED_TOPOLOGY, weights_only=False)
    kept = np.nonzero(np.asarray(shipped['verts_mask']))[0]
    assert np.array_equal(kept, np.unique(multiface['vi']))
    assert faces(kept[np.asarray(shipped['faces'])]) == faces(multiface['vi'])
