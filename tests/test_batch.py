"""The batch generator (simapp/batch.py): its configuration file, its plan, and samples written from a batch view in
both camera-file styles (on the phantom; the simulation itself is covered by the engine tests)."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import yaml

from simapp import batch
from simapp.domain import camera as cam
from simapp.domain import depth_cloud as dc
from simapp.domain.occluders import Occluders
from simapp.domain.partial import submesh
from simapp.domain.ports import Placement
from simapp.domain.training_view import View
from simapp.io.training_export import CameraSlot, deform, write_sample, write_shared
from tests.test_training_export import pivots_filter, read, snapshot  # noqa: F401 (fixture)


def test_the_configuration_file_round_trips(tmp_path):
    c = batch.BatchConfig(cases=("a", "b"), deformations=7)
    path = tmp_path / "b.yaml"
    path.write_text(batch.config_text(c))
    back = batch.load_config(path)
    assert back == c and batch.config_text(back) == batch.config_text(c)


def test_unknown_settings_are_refused(tmp_path):
    path = tmp_path / "b.yaml"
    path.write_text(yaml.safe_dump({"cases": ["a"], "view": {"scope": {"distnce": [0.1, 0.2]}}}))
    with pytest.raises(ValueError, match="distnce"):
        batch.load_config(path)


def test_a_resumed_batch_may_change_only_workers_and_count():
    c = batch.BatchConfig(cases=("a",))
    assert batch._same_batch(c, replace(c, workers=8, deformations=500))
    assert not batch._same_batch(c, replace(c, views=3))


def test_the_plan_is_the_same_every_time_and_shares_references():
    c = batch.BatchConfig(cases=("/tmp/s1", "/tmp/s2"), deformations=60)
    defaults = batch._defaults()
    a, b = batch.plan(c, defaults), batch.plan(c, defaults)
    assert a == b and [t.first_index for t in a[:3]] == [0, 10, 20]
    r = c.deformation
    for t in a:
        v = t.values
        assert r.head_up_deg[0] <= v["position.head_up"] <= r.head_up_deg[1] and v["co2.enabled"]
        assert v["material.young"] / 1000 in r.young_kpa and v["support.scale"] in r.support_scale
        assert t.reference["position.head_up"] == 0.0 and not t.reference.get("co2.enabled", False)
        assert t.reference["material.young"] == v["material.young"]       # the same model, supine
    keys = {t.reference_key for t in a}
    assert len(keys) <= 2 * len(r.young_kpa) * len(r.poisson) * len(r.support_scale) < len(a)
    assert {t.preset for t in a} == set(batch.STAGES.values())


@pytest.fixture
def deformed(snapshot, provider, phantom_ref):  # noqa: F811
    return deform(snapshot, provider.full_resolution(phantom_ref, {}))


def a_view(snapshot, d):  # noqa: F811
    camera = cam.laparoscope(snapshot.surface, snapshot.triangles, {"camera.distance": 0.15})
    v, t = d.s1.vertices, d.s1.triangles
    dv = dc.view(camera, (v, t))
    seen = submesh(v, t, cam.seen_triangles(camera, v, t, depth=dv.depth))
    noisy, mask, noise = dc.noisy_cloud(camera, dv, np.random.default_rng(0))
    placement = Placement(camera, camera.position + [0.0, 0.03, 0.0], "test", 30.0, 0.03, 0.05)
    return View(placement, Occluders({}, {"present": {}}), dv, seen, dc.clean_cloud(camera, dv), noisy, mask, noise)


@pytest.mark.parametrize("style", ["pivots", "depth"])
def test_a_batch_sample_in_either_style(snapshot, deformed, tmp_path, style):  # noqa: F811
    view = a_view(snapshot, deformed)
    shared = write_shared(deformed, tmp_path / "shared")
    slot = CameraSlot(view.camera, {"port_site": "test"}, view.seen, "a test view", view)
    folder, stats = write_sample(deformed, tmp_path, 5, slot, shared=shared, camera_files=style, record=False)
    assert not (tmp_path / "statistics.pkl").exists()                      # the batch records them itself
    for name in ("liver_volume_f0.vtk", "liver_surface_f1.vtp"):            # hard links: the same file
        assert (folder / name).stat().st_ino == shared[name].stat().st_ino
    _, cam_pts, _ = read(folder / "liver_surface_partial_cam_noisy_f1.vtp")
    expected = view.depth_noisy if style == "depth" else None
    if style == "depth":
        assert len(cam_pts) == len(expected.vertices) and (folder / "liver_surface_partial_vertex_f1.stl").exists()
    else:
        assert (folder / "liver_surface_partial_depth_noisy_f1.vtp").exists()
    with np.load(folder / "camera_view.npz") as z:
        assert z["depth_mm"].shape == (view.camera.height, view.camera.width)
        assert np.array_equal(z["liver_mask"], view.depth_view.liver)
    t = json.loads((folder / "transforms.json").read_text())
    assert t["camera"]["cam_files"] == style and t["camera"]["view"]["port_site"] == "test"
    assert stats["SimulationAppView_port_site"] == "test"
    assert pivots_filter(stats, "camera", "noisy") and pivots_filter(stats, "random", "noisy")
