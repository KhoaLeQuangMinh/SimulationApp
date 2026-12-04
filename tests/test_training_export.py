"""The training export (PIVOTS layout): full-resolution meshes carried through the deformation, the rotations, the
camera's view and the random patch, and files PIVOTS's loader and trainer can use (its VTK readers, its surface /
inside split and its sample filters, repeated here)."""
from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
import vtk
import yaml
from vtk.util.numpy_support import vtk_to_numpy

from simapp.domain.deform import axis_angle
from simapp.engine.session import Frame, Status
from simapp.io.snapshots import from_frame
from simapp.io.training_export import SampleSettings, export_training_sample

ROTATION, SHIFT = axis_angle([0.3, 1.0, 0.2], 4.0), np.array([0.003, -0.002, 0.001])


def read(path):
    r = {".vtk": vtk.vtkGenericDataObjectReader, ".vtp": vtk.vtkXMLPolyDataReader, ".stl": vtk.vtkSTLReader}[
        path.suffix]()
    r.SetFileName(str(path))
    r.Update()
    m = r.GetOutput()
    d = m.GetPointData().GetArray("displacement")
    return m, vtk_to_numpy(m.GetPoints().GetData()).astype(float), None if d is None else vtk_to_numpy(d).astype(float)


def pivots_filter(stats, intraop_type, cleanliness):
    """models/p_v2s_net_trainer.py: data_filter, the sample filter PIVOTS's trainer applies (same expressions)."""
    if intraop_type == "random":
        if cleanliness == "noisy":
            return (stats["AddSurfaceNoiseBlock_number_of_remaining_points_1"] > 100) \
                and (stats["SofaSimulationBlock_intraop_mesh_num_points"] > 150) \
                and (stats["PartialSurfaceExtractionBlock_partial_surface_amount_first_frame"] > 0.09)
        return (stats["PartialSurfaceExtractionBlock_extracted_surface_points_first_frame"] > 100) \
            and (stats["SofaSimulationBlock_intraop_mesh_num_points"] > 150) \
            and (stats["PartialSurfaceExtractionBlock_partial_surface_amount_first_frame"] > 0.09)
    if cleanliness == "noisy":
        return stats["AddSurfaceNoiseFromCameraBlock_number_of_remaining_points_1"] > 100 \
            and (stats["SofaSimulationBlock_intraop_mesh_num_points"] > 150) \
            and (stats["PartialSurfaceExtractionFromCameraBlock_extracted_surface_points_first_frame"] > 0.09)
    return (stats["PartialSurfaceExtractionFromCameraBlock_extracted_surface_points_first_frame"] > 100) \
        and (stats["SofaSimulationBlock_intraop_mesh_num_points"] > 150) \
        and (stats["PartialSurfaceExtractionFromCameraBlock_partial_surface_amount_first_frame"] > 0.09)


RESAMPLE_KEYS = (       # data/data.py: DisplDataset.resample_stats_key_list, what the trainer sorts samples by
    "DisplacementStatisticsWithRigidDisplacementBlock_max_displacement_f0_to_f1",
    "DisplacementStatisticsWithRigidDisplacementBlock_mean_displacement_f0_to_f1",
    "DisplacementStatisticsBlock_max_displacement_f0_to_f1", "DisplacementStatisticsBlock_mean_displacement_f0_to_f1",
    "AddSurfaceNoiseBlock_estimated_noisy_surface_fraction_f1",
    "AddSurfaceNoiseFromCameraBlock_estimated_noisy_surface_fraction_f1",
    "AddSurfaceNoiseBlock_number_of_remaining_points_1", "AddSurfaceNoiseFromCameraBlock_number_of_remaining_points_1")


@pytest.fixture(scope="module")
def full(provider, phantom_ref):
    return provider.full_resolution(phantom_ref, {})


@pytest.fixture
def snapshot(prepared):
    """The phantom liver turned 4 degrees and shifted 3.7 mm as a whole (a known rigid motion)."""
    nodes = prepared.liver_volume.nodes @ ROTATION.T + SHIFT
    frame = Frame(Status.SETTLED, 4.0, nodes[prepared.liver_volume.surface_vertex_nodes], {},
                  {"position.head_up": 20.0, "position.left_down": 10.0, "material.young": 5000.0,
                   "material.poisson": 0.45}, volume_positions=nodes)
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
    assert t["preop_pose"]["angle_deg"] == pytest.approx(20.0) and t["preop_pose"]["seed"] == 0     # PIVOTS's pose
    assert np.allclose(np.abs(t["preop_pose"]["shift_m"]), 0.005)
    r, tr = np.asarray(t["preop_pose"]["rotation"]), np.asarray(t["preop_pose"]["translation_m"])
    assert np.allclose(x0 @ r.T + tr, xp, atol=1e-6)
    stats = yaml.safe_load((folder / "statistics.yaml").read_text())
    assert stats["DisplacementStatisticsBlock_max_displacement_f0_to_f1"] > 0.003
    assert "SimulationBlock_0" not in stats            # PIVOTS would then look for a Young's modulus inside it
    assert stats["SofaSimulationBlock_young_modulus"] > 0
    assert json.loads((folder / "summary.json").read_text())["preset"] == "surgery-stage1"


def test_partial_surfaces_from_the_camera_and_a_random_patch(snapshot, full, tmp_path):
    folder = export_training_sample(snapshot, full, tmp_path / "dataset")
    t = json.loads((folder / "transforms.json").read_text())
    _, s1, _ = read(folder / "liver_surface_f1.vtp")
    k, w2c = np.asarray(t["camera"]["intrinsics"]), np.asarray(t["camera"]["world_to_camera"])
    for name in ("liver_surface_partial_cam_f1.stl", "liver_surface_partial_f1.stl"):
        mesh, x, _ = read(folder / name)
        assert 300 <= len(x) < len(s1) and mesh.GetNumberOfCells() > 0
        assert np.abs(x[:, None, :] - s1[None, ::7, :]).sum(2).min(1).max() < 0.02    # cut from the f1 surface
    _, cam_points, _ = read(folder / "liver_surface_partial_cam_f1.stl")
    c = cam_points @ w2c[:3, :3].T + w2c[:3, 3]
    uv = (c[:, :2] / c[:, 2:]) * k[0, 0] + k[:2, 2]
    assert (c[:, 2] > 0).all() and (uv >= -1e-6).all()                     # in front of the lens, in the image
    assert (uv[:, 0] <= t["camera"]["width_px"] + 1e-6).all() and (uv[:, 1] <= t["camera"]["height_px"] + 1e-6).all()
    for name in ("liver_surface_partial_cam_noisy_f1.vtp", "liver_surface_partial_noisy_f1.vtp"):
        mesh, x, _ = read(folder / name)
        assert len(x) > 100 and mesh.GetNumberOfPolys() > 0
    assert 0 < t["camera"]["seen_share_of_surface"] < 1 and t["camera"]["settings"]["camera.fov"] == 70.0


def test_pivots_trainer_accepts_the_samples(snapshot, full, tmp_path):
    dataset = tmp_path / "dataset"
    for _ in range(2):
        export_training_sample(snapshot, full, dataset)
    everything = pickle.loads((dataset / "statistics.pkl").read_bytes())
    assert sorted(everything) == [0, 1]
    for stats in everything.values():
        for kind in ("random", "camera"):
            for clean in ("noisy", "clean"):
                assert pivots_filter(stats, kind, clean)
        assert all(np.isfinite(stats[k]) for k in RESAMPLE_KEYS)
    assert yaml.safe_load((dataset / "statistics.yaml").read_text())[1] == everything[1]


def test_a_random_camera_view_is_reproducible(snapshot, full, tmp_path):
    settings = SampleSettings(random_camera=True, seed=7)
    a = export_training_sample(snapshot, full, tmp_path / "a", settings=settings)
    b = export_training_sample(snapshot, full, tmp_path / "b", settings=settings)
    ta, tb = (json.loads((f / "transforms.json").read_text())["camera"] for f in (a, b))
    assert ta["position_m"] == tb["position_m"] and ta["random_view"]
    assert read(a / "liver_surface_partial_cam_noisy_f1.vtp")[1].tolist() == \
        read(b / "liver_surface_partial_cam_noisy_f1.vtp")[1].tolist()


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
