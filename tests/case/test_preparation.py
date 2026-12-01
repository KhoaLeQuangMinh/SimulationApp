"""Case preparation on the synthetic phantom: a valid PreparedCase, caching, partial re-runs, orientation."""
from __future__ import annotations

import numpy as np

from simapp.case import loader as loader_mod
from simapp.case.loader import CaseVolume
from simapp.case.meshing.simplify import is_closed_manifold
from simapp.domain.types import CaseRef, Quality
from tests.case.phantom import make_phantom


def test_finds_the_case(provider):
    assert [r.name for r in provider.available_cases()] == ["phantom"]


def test_liver_meshes_are_valid(prepared):
    lv = prepared.liver_volume
    a, b, c, d = (lv.nodes[lv.tetrahedra[:, i]] for i in range(4))
    assert len(lv.tetrahedra) > 50
    assert (np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) > 0).all()         # no inverted tetrahedra
    assert is_closed_manifold(prepared.liver_surface.triangles)
    assert is_closed_manifold(lv.surface_triangles)
    assert np.abs(prepared.liver_surface.vertices.mean(0)).max() < 0.01             # liver-centred, metres


def test_labels_and_regions(prepared):
    found = {prepared.labels.names[k] for k in np.unique(prepared.labels.classes)}
    assert {"bare area (IVC)", "diaphragm", "hilum (portal vein)", "stomach"} <= found
    names = set(prepared.support_regions.names())
    assert {"ivc_pins", "ivc", "hepatoduodenal", "stomach"} <= names
    for r in prepared.support_regions.regions:
        assert len(r.patch.points) and np.isclose(r.patch.weights.sum(), 1.0)


def test_surroundings_landmarks_leak_map(prepared):
    assert 850 < prepared.contents_density < 1100
    assert len(prepared.gas_points) > 0 and prepared.gas_point_volume > 0
    assert "umbilicus" in prepared.landmarks and "bed" in prepared.landmarks
    lm = prepared.leak_map
    v = np.c_[prepared.liver_surface.vertices, np.ones(len(prepared.liver_surface.vertices))] @ lm.world_to_voxel.T
    ijk = np.clip(np.round(v[:, :3]).astype(int), 0, np.array(lm.distance.shape) - 1)
    assert np.median(lm.distance[tuple(ijk.T)]) == 0.0                              # the CT liver doesn't leak


def test_cached_case_never_opens_the_ct(provider, phantom, prepared, monkeypatch):
    ref = CaseRef("phantom", phantom / "phantom")
    assert provider.is_prepared(ref, Quality.INTERACTIVE, {})

    def refuse(*a, **k):
        raise AssertionError("the CT was opened although everything is cached")

    monkeypatch.setattr(loader_mod.CaseVolume, "__init__", refuse)
    again = provider.prepare(ref, Quality.INTERACTIVE, {})
    assert len(again.liver_volume.tetrahedra) == len(prepared.liver_volume.tetrahedra)


def test_changing_a_setting_reruns_only_what_depends_on_it(provider, phantom, prepared):
    ref = CaseRef("phantom", phantom / "phantom")
    before = {p.relative_to(provider.pipeline.cache.root) for p in provider.pipeline.cache.root.rglob("*.pkl.gz")}
    provider.prepare(ref, Quality.INTERACTIVE, {"prepare.left_tip_mm": 40.0})
    after = {p.relative_to(provider.pipeline.cache.root) for p in provider.pipeline.cache.root.rglob("*.pkl.gz")}
    assert {p.parts[1] for p in after - before} == {"regions"}


def test_other_orientations_load_into_the_standard_frame(tmp_path):
    a = CaseVolume(make_phantom(tmp_path / "ras"))
    b = CaseVolume(make_phantom(tmp_path / "flipped", flip_x=True))
    ca = a.to_world(np.argwhere(a.mask("liver")).mean(0)[None])[0]
    cb = b.to_world(np.argwhere(b.mask("liver")).mean(0)[None])[0]
    assert np.allclose(ca, cb, atol=1e-6)
    assert np.allclose(b.affine[:3, :3], np.diag(np.diag(b.affine)[:3])) and (np.diag(b.affine)[:3] > 0).all()


def test_concurrent_cache_writers_do_not_collide(tmp_path):
    import multiprocessing as mp

    from simapp.case.cache import Cache
    ctx = mp.get_context("spawn")
    with ctx.Pool(4) as pool:
        pool.starmap(_store, [(str(tmp_path), i) for i in range(8)])
    c = Cache(tmp_path)
    assert c.load("case", "step", "key")["n"] in range(8)
    assert not list(tmp_path.rglob("*.tmp"))


def _store(root, i):
    from simapp.case.cache import Cache
    Cache(root).store("case", "step", "key", {"n": i, "data": list(range(100000))})
