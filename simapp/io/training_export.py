"""Training data for registration networks, in the layout of PIVOTS (Liu et al., Medical Image Analysis 2026; its
data loader, data/data.py, reads these files). One folder per sample, numbered 000000, 000001, ... in a dataset folder:

    liver_volume_f0.vtk        pre-operative volume (tetrahedra), point data "displacement" (to f1)
    liver_volume_f1.vtk        the same volume deformed (intraoperative): same points, same order
    liver_volume_preop_f0.vtk  the pre-operative volume in a random pose (PIVOTS's "with_rigid" training); its
                               "displacement" reaches f1, so it contains the pose change as well
    liver_surface_f0.vtp       the liver surface at the CT's resolution, pre-operative, point data "displacement"
    liver_surface_f1.vtp       the same surface deformed: the full-resolution intraoperative mesh
    transforms.json            the rotations (the liver's own rigid motion, the table, the random pose), conventions
    statistics.yaml            PIVOTS's displacement statistics, plus how this sample was made
    summary.json               every setting, the measurements, where each part came from

All points are in metres, in the CT's world frame (RAS: x toward the patient's right, y front, z head; the CT as
nibabel's as_closest_canonical reads it). x_f1 = x_f0 + displacement(x_f0). The full-resolution meshes are carried
through the simulated deformation (domain/deform.py). Partial intraoperative surfaces (what a laparoscope sees, with
noise) are added by the camera step later.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import vtk
import yaml
from vtk.util import numpy_support

from simapp.domain.deform import embed, random_rigid, rigid_fit, rotation_angle
from simapp.domain.gravity import table_rotation
from simapp.domain.types import FullResolution
from simapp.io.snapshots import Snapshot

FILES = {
    "liver_volume_f0.vtk": "pre-operative volume, point data 'displacement' (to liver_volume_f1)",
    "liver_volume_f1.vtk": "intraoperative (deformed) volume, same points in the same order",
    "liver_volume_preop_f0.vtk": "pre-operative volume in a random pose (preop_pose); 'displacement' reaches f1",
    "liver_surface_f0.vtp": "pre-operative surface at the CT's resolution, point data 'displacement'",
    "liver_surface_f1.vtp": "intraoperative surface at the CT's resolution, same points in the same order",
}


def _points(xyz: np.ndarray) -> vtk.vtkPoints:
    p = vtk.vtkPoints()
    p.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(xyz, dtype=np.float32), deep=True))
    return p


def _vectors(name: str, v: np.ndarray) -> vtk.vtkDataArray:
    a = numpy_support.numpy_to_vtk(np.ascontiguousarray(v, dtype=np.float32), deep=True)
    a.SetName(name)
    return a


def _cells(conn: np.ndarray) -> vtk.vtkCellArray:
    c = vtk.vtkCellArray()
    c.SetData(numpy_support.numpy_to_vtkIdTypeArray(np.arange(0, conn.size + 1, conn.shape[1], dtype=np.int64),
                                                    deep=True),
              numpy_support.numpy_to_vtkIdTypeArray(np.ascontiguousarray(conn.ravel(), dtype=np.int64), deep=True))
    return c


def write_volume(path: Path, nodes: np.ndarray, tetrahedra: np.ndarray, displacement: np.ndarray) -> None:
    """A tetrahedral mesh with a 'displacement' vector per point, as a legacy binary .vtk file (version 4.2)."""
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(_points(nodes))
    grid.SetCells(vtk.VTK_TETRA, _cells(np.asarray(tetrahedra)))
    grid.GetPointData().AddArray(_vectors("displacement", displacement))
    w = vtk.vtkUnstructuredGridWriter()
    w.SetFileName(str(path))
    w.SetInputData(grid)
    w.SetFileTypeToBinary()
    if hasattr(w, "SetFileVersion"):
        w.SetFileVersion(42)                   # readable by older VTK versions too
    if not w.Write():
        raise OSError(f"could not write {path}")


def write_surface(path: Path, vertices: np.ndarray, triangles: np.ndarray, displacement: np.ndarray) -> None:
    """A triangle surface with a 'displacement' vector per point, as a compressed .vtp file."""
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(vertices))
    poly.SetPolys(_cells(np.asarray(triangles)))
    poly.GetPointData().AddArray(_vectors("displacement", displacement))
    w = vtk.vtkXMLPolyDataWriter()
    w.SetFileName(str(path))
    w.SetInputData(poly)
    w.SetDataModeToBinary()
    if not w.Write():
        raise OSError(f"could not write {path}")


def next_index(dataset: Path) -> int:
    used = [int(p.name) for p in Path(dataset).glob("*") if p.is_dir() and re.fullmatch(r"\d{6}", p.name)]
    return max(used, default=-1) + 1


def _stats(d: np.ndarray) -> dict:
    n = np.linalg.norm(d, axis=1)
    return {"max_displacement_f0_to_f1": float(n.max()), "mean_displacement_f0_to_f1": float(n.mean())}


def export_training_sample(s: Snapshot, full: FullResolution, dataset: Path, index: int | None = None,
                           max_pose_angle_deg: float = 30.0, max_pose_translation: float = 0.03,
                           seed: int | None = None) -> Path:
    """Write one training sample. The random pose (liver_volume_preop_f0) is reproducible: its seed defaults to the
    sample's index. Returns the sample folder."""
    if s.nodes_moved is None:
        raise ValueError("this snapshot has no volume deformation (it was saved before the training export existed)")
    dataset = Path(dataset)
    index = next_index(dataset) if index is None else index
    folder = dataset / f"{index:06d}"
    folder.mkdir(parents=True, exist_ok=False)
    seed = index if seed is None else seed

    # Carry the full-resolution volume and surface through the simulated deformation
    world = np.asarray(s.summary["frame"]["centre_mm"], float) / 1000.0
    v0 = full.volume.nodes
    v1 = embed(v0, s.nodes_rest, s.tetrahedra).apply(s.tetrahedra, s.nodes_moved)
    s0 = full.surface.vertices
    s1 = embed(s0, s.nodes_rest, s.tetrahedra).apply(s.tetrahedra, s.nodes_moved)
    v0, v1, s0, s1 = v0 + world, v1 + world, s0 + world, s1 + world

    # The rotations: the liver's own rigid motion, the table, and a random pose for "with_rigid" training
    r_liver, t_liver = rigid_fit(v0, v1)
    nonrigid = np.linalg.norm(v1 - (v0 @ r_liver.T + t_liver), axis=1)
    r_pose, shift = random_rigid(np.random.default_rng(seed), max_pose_angle_deg, max_pose_translation)
    c = v0.mean(0)                                               # turned about the liver's centre, then shifted
    t_pose = c + shift - r_pose @ c
    preop = v0 @ r_pose.T + t_pose
    values = s.summary.get("values", {})
    head_up, left_down = float(values.get("position.head_up", 0.0)), float(values.get("position.left_down", 0.0))

    write_volume(folder / "liver_volume_f0.vtk", v0, full.volume.tetrahedra, v1 - v0)
    write_volume(folder / "liver_volume_f1.vtk", v1, full.volume.tetrahedra, v1 - v0)
    write_volume(folder / "liver_volume_preop_f0.vtk", preop, full.volume.tetrahedra, v1 - preop)
    write_surface(folder / "liver_surface_f0.vtp", s0, full.surface.triangles, s1 - s0)
    write_surface(folder / "liver_surface_f1.vtp", s1, full.surface.triangles, s1 - s0)

    transforms = {
        "convention": "x_f1 = x_f0 + displacement(x_f0); points in metres, CT world frame (RAS: x toward the "
                      "patient's right, y front, z head)",
        "files": FILES,
        "liver_rigid": {
            "about": "best rigid fit of the deformation over the volume points: x_f1 ~ rotation @ x_f0 + translation; "
                     "what remains is non-rigid",
            "rotation": r_liver.tolist(), "translation_m": t_liver.tolist(), "angle_deg": rotation_angle(r_liver),
            "nonrigid_mean_m": float(nonrigid.mean()), "nonrigid_max_m": float(nonrigid.max())},
        "table": {
            "about": "the operating table's tilt: patient frame -> room (z up, gravity -z, y along the bed toward the "
                     "head)",
            "head_up_deg": head_up, "left_down_deg": left_down,
            "patient_to_room": table_rotation(head_up, left_down).tolist()},
        "preop_pose": {
            "about": "random pose of liver_volume_preop_f0: x = rotation @ x_f0 + translation (turned about the "
                     "liver's centre, then shifted)",
            "rotation": r_pose.tolist(), "translation_m": t_pose.tolist(), "angle_deg": rotation_angle(r_pose),
            "shift_m": float(np.linalg.norm(shift)), "seed": int(seed),
            "limits": {"max_angle_deg": max_pose_angle_deg, "max_translation_m": max_pose_translation}},
        "camera": None,
    }
    (folder / "transforms.json").write_text(json.dumps(transforms, indent=1))
    statistics = {
        "DisplacementStatisticsBlock": _stats(v1 - v0),
        "DisplacementStatisticsWithRigidDisplacementBlock": _stats(v1 - preop),
        "SimulationBlock_0": {"simulation_frames": 1},
        "SimulationApp": {"preset": s.summary.get("preset"), "case": s.summary.get("case"),
                          "quality": s.summary.get("quality"), "time_s": float(s.summary.get("time", 0.0)),
                          "settled": bool(s.summary.get("settled", False)), "source": s.summary.get("source"),
                          "volume_points": int(len(v0)), "surface_points": int(len(s0))},
    }
    (folder / "statistics.yaml").write_text(yaml.safe_dump(statistics, sort_keys=False))
    (folder / "summary.json").write_text(json.dumps(s.summary, indent=1, default=str))
    return folder
