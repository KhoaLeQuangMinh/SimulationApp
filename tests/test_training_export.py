"""The training export (PIVOTS layout): full-resolution meshes carried through the deformation, the rotations, and
files PIVOTS's loader can read (its VTK readers and its surface / inside split, repeated here)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import vtk
import yaml
from vtk.util.numpy_support import vtk_to_numpy

from simapp.domain.deform import axis_angle
from simapp.engine.session import Frame, Status
from simapp.io.snapshots import from_frame
from simapp.io.training_export import export_training_sample

ROTATION, SHIFT = axis_angle([0.3, 1.0, 0.2], 4.0), np.array([0.003, -0.002, 0.001])


def read(path):
    r = vtk.vtkGenericDataObjectReader() if path.suffix == ".vtk" else vtk.vtkXMLPolyDataReader()
    r.SetFileName(str(path))
    r.Update()
    m = r.GetOutput()
    return m, vtk_to_numpy(m.GetPoints().GetData()).astype(float), vtk_to_numpy(
        m.GetPointData().GetArray("displacement")).astype(float)


@pytest.fixture(scope="module")
def full(provider, phantom_ref):
    return provider.full_resolution(phantom_ref, {})


@pytest.fixture
def snapshot(prepared):
    """The phantom liver turned 4 degrees and shifted 3.7 mm as a whole (a known rigid motion)."""
    nodes = prepared.liver_volume.nodes @ ROTATION.T + SHIFT
    frame = Frame(Status.SETTLED, 4.0, nodes[prepared.liver_volume.surface_vertex_nodes], {},
                  {"position.head_up": 20.0, "position.left_down": 10.0}, volume_positions=nodes)
    return from_frame("tilted", prepared, frame, "surgery-stage1")


def test_full_resolution_is_finer_and_closed(full, prepared):
    assert len(full.surface.vertices) > 3 * len(prepared.liver_surface.vertices)
    assert len(full.volume.nodes) > len(prepared.liver_volume.nodes)


def test_a_sample_in_pivots_layout(snapshot, full, tmp_path):
    folder = export_training_sample(snapshot, full, tmp_path / "dataset")
    assert folder.name == "000000"
    assert export_training_sample(snapshot, full, tmp_path / "dataset").name == "000001"
    f0, x0, d0 = read(folder / "liver_volume_f0.vtk")
    f1, x1, _ = read(folder / "liver_volume_f1.vtk")
    _, xp, dp = read(folder / "liver_volume_preop_f0.vtk")
    assert f0.GetNumberOfPoints() == f1.GetNumberOfPoints() == len(full.volume.nodes)
    assert np.allclose(x0 + d0, x1, atol=1e-6) and np.allclose(xp + dp, x1, atol=1e-6)   # f0 + displacement = f1
    centre = np.asarray(snapshot.summary["frame"]["centre_mm"]) / 1000
    assert np.allclose(x0, full.volume.nodes + centre, atol=1e-6)                        # CT world frame, metres
    assert np.allclose(x1, (full.volume.nodes @ ROTATION.T + SHIFT) + centre, atol=1e-6)  # moved with the liver
    _, s0, sd = read(folder / "liver_surface_f0.vtp")
    _, s1, _ = read(folder / "liver_surface_f1.vtp")
    assert len(s0) == len(full.surface.vertices) and np.allclose(s0 + sd, s1, atol=1e-6)
    t = json.loads((folder / "transforms.json").read_text())
    assert np.allclose(t["liver_rigid"]["rotation"], ROTATION, atol=1e-6)
    assert t["liver_rigid"]["angle_deg"] == pytest.approx(4.0, abs=1e-3) and t["liver_rigid"]["nonrigid_max_m"] < 1e-5
    assert t["table"]["head_up_deg"] == 20.0 and np.asarray(t["table"]["patient_to_room"]).shape == (3, 3)
    assert t["preop_pose"]["angle_deg"] <= 30.0 and t["preop_pose"]["seed"] == 0
    r, tr = np.asarray(t["preop_pose"]["rotation"]), np.asarray(t["preop_pose"]["translation_m"])
    assert np.allclose(x0 @ r.T + tr, xp, atol=1e-6)
    stats = yaml.safe_load((folder / "statistics.yaml").read_text())
    assert stats["DisplacementStatisticsBlock"]["max_displacement_f0_to_f1"] > 0.003
    assert json.loads((folder / "summary.json").read_text())["preset"] == "surgery-stage1"


def test_pivots_can_split_the_volume_into_surface_and_inside(snapshot, full, tmp_path):
    """What PIVOTS does first with liver_volume_f0 (vtk_utils.split_surface_and_internal_points)."""
    folder = export_training_sample(snapshot, full, tmp_path / "dataset")
    mesh, _, _ = read(folder / "liver_volume_f0.vtk")
    geometry = vtk.vtkGeometryFilter()
    geometry.SetInputData(mesh)
    geometry.SetMerging(True)
    geometry.Update()
    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(geometry.GetOutputPort())
    clean.Update()
    surface = clean.GetOutput()
    assert vtk.vtkSelectEnclosedPoints.IsSurfaceClosed(surface)
    inside = vtk.vtkExtractEnclosedPoints()
    inside.SetSurfaceData(surface)
    inside.SetInputData(mesh)
    inside.SetTolerance(0.0001)
    inside.CheckSurfaceOn()
    inside.Update()
    n_inside = inside.GetOutput().GetNumberOfPoints()
    assert 0 < n_inside < mesh.GetNumberOfPoints()


def test_a_snapshot_without_a_volume_is_refused(snapshot, full, tmp_path):
    from dataclasses import replace
    with pytest.raises(ValueError, match="no volume"):
        export_training_sample(replace(snapshot, nodes_moved=None), full, tmp_path)
