"""Training data for registration networks, in the layout of PIVOTS (Liu et al., Medical Image Analysis 2026): its
data loader (data/data.py, data/data_syn.py) and trainer (models/p_v2s_net_trainer.py) read these files unchanged.
One folder per sample, numbered 000000, 000001, ... in a dataset folder:

    liver_volume_f0.vtk                    pre-operative volume (tetrahedra), point data "displacement" (to f1)
    liver_volume_f1.vtk                    the same volume deformed (intraoperative): same points, same order
    liver_volume_preop_f0.vtk              the pre-operative volume in a random pose (PIVOTS's "with_rigid" training);
                                           its "displacement" reaches f1, so it contains the pose change as well
    liver_surface_f0.vtp                   the liver surface at the CT's resolution, pre-operative, "displacement"
    liver_surface_f1.vtp                   the same surface deformed: the full-resolution intraoperative mesh
    liver_surface_partial_cam_f1.stl       what the laparoscope sees of liver_surface_f1 (a view from the front)
    liver_surface_partial_cam_noisy_f1.vtp the same with noise and holes (PIVOTS's noise): the network's input
    liver_surface_partial_f1.stl           a random patch of liver_surface_f1 (PIVOTS's "random" partial surface)
    liver_surface_partial_noisy_f1.vtp     the same with noise and holes
    transforms.json                        the rotations (the liver's own rigid motion, the table, the random pose)
                                           and the camera (pose, intrinsics), conventions
    statistics.yaml                        this sample's statistics, flat keys as PIVOTS's pipeline writes them
    summary.json                           every simulation setting, the measurements, where each part came from

and in the dataset folder statistics.pkl / statistics.yaml: every sample's statistics by number, which PIVOTS's
trainer needs to pick its samples (models/p_v2s_net_trainer.py: data_filter).

All points are in metres, in the CT's world frame (RAS: x toward the patient's right, y front, z head; the CT as
nibabel's as_closest_canonical reads it). x_f1 = x_f0 + displacement(x_f0). The full-resolution meshes are carried
through the simulated deformation (domain/deform.py); the partial surfaces come from domain/camera.py and
domain/partial.py.
"""
from __future__ import annotations

import json
import os
import pickle
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import vtk
import yaml
from vtk.util import numpy_support

from simapp.domain import camera as cam
from simapp.domain.deform import embed, pivots_pose, rigid_fit, rotation_angle
from simapp.domain.gravity import table_rotation
from simapp.domain.partial import NoiseRanges, PatchRanges, Surface, add_noise, covered_fraction, random_patch, submesh
from simapp.domain.types import FullResolution
from simapp.io.snapshots import Snapshot

FILES = {
    "liver_volume_f0.vtk": "pre-operative volume, point data 'displacement' (to liver_volume_f1)",
    "liver_volume_f1.vtk": "intraoperative (deformed) volume, same points in the same order",
    "liver_volume_preop_f0.vtk": "pre-operative volume in a random pose (preop_pose); 'displacement' reaches f1",
    "liver_surface_f0.vtp": "pre-operative surface at the CT's resolution, point data 'displacement'",
    "liver_surface_f1.vtp": "intraoperative surface at the CT's resolution, same points in the same order",
    "liver_surface_partial_cam_f1.stl": "the part of liver_surface_f1 the camera sees (camera)",
    "liver_surface_partial_cam_noisy_f1.vtp": "liver_surface_partial_cam_f1 with noise and holes",
    "liver_surface_partial_f1.stl": "a random patch of liver_surface_f1 (partial_random)",
    "liver_surface_partial_noisy_f1.vtp": "liver_surface_partial_f1 with noise and holes",
}
MIN_POINTS = 100            # PIVOTS's trainer drops samples whose noisy partial surface has fewer points
MIN_PATCH = 0.09            # ... or whose random patch covers less of the surface (by area)
TRIES = 50


@dataclass(frozen=True)
class SampleSettings:
    camera: Mapping = field(default_factory=dict)     # camera.* values (domain/camera.py); missing: the defaults
    random_camera: bool = False                       # a random view from the front (camera.RANDOM_RANGES) instead
    noise: NoiseRanges = NoiseRanges()                # PIVOTS's ranges, drawn for each sample
    patch: PatchRanges = PatchRanges()
    pose_angle_deg: float = 20.0                      # PIVOTS's random pose: exactly +-20 degrees ...
    pose_shift: float = 0.005                         # ... and +-5 mm along each axis
    seed: int | None = None                           # default: the sample's number


# -- files --------------------------------------------------------------------------------------------------------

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


def _polydata(vertices: np.ndarray, triangles: np.ndarray, displacement: np.ndarray | None = None) -> vtk.vtkPolyData:
    poly = vtk.vtkPolyData()
    poly.SetPoints(_points(vertices))
    poly.SetPolys(_cells(np.asarray(triangles).reshape(-1, 3)))
    if displacement is not None:
        poly.GetPointData().AddArray(_vectors("displacement", displacement))
    return poly


def _write(writer, path: Path, data) -> None:
    writer.SetFileName(str(path))
    writer.SetInputData(data)
    if not writer.Write():
        raise OSError(f"could not write {path}")


def write_volume(path: Path, nodes: np.ndarray, tetrahedra: np.ndarray, displacement: np.ndarray) -> None:
    """A tetrahedral mesh with a 'displacement' vector per point, as a legacy binary .vtk file (version 4.2)."""
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(_points(nodes))
    grid.SetCells(vtk.VTK_TETRA, _cells(np.asarray(tetrahedra)))
    grid.GetPointData().AddArray(_vectors("displacement", displacement))
    w = vtk.vtkUnstructuredGridWriter()
    w.SetFileTypeToBinary()
    if hasattr(w, "SetFileVersion"):
        w.SetFileVersion(42)                   # readable by older VTK versions too
    _write(w, path, grid)


def write_surface(path: Path, vertices: np.ndarray, triangles: np.ndarray, displacement: np.ndarray | None = None
                  ) -> None:
    """A triangle surface (optionally with a 'displacement' vector per point), as a binary .vtp file."""
    w = vtk.vtkXMLPolyDataWriter()
    w.SetDataModeToBinary()
    _write(w, path, _polydata(vertices, triangles, displacement))


def write_stl(path: Path, vertices: np.ndarray, triangles: np.ndarray) -> None:
    w = vtk.vtkSTLWriter()
    w.SetFileTypeToBinary()
    _write(w, path, _polydata(vertices, triangles))


def next_index(dataset: Path) -> int:
    used = [int(p.name) for p in Path(dataset).glob("*") if p.is_dir() and re.fullmatch(r"\d{6}", p.name)]
    return max(used, default=-1) + 1


def _dump_atomically(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def add_to_dataset_statistics(dataset: Path, index: int, stats: dict) -> None:
    """Record a sample's statistics in the dataset's statistics.pkl (what PIVOTS's trainer reads) and
    statistics.yaml (the same, readable)."""
    path = Path(dataset) / "statistics.pkl"
    everything = pickle.loads(path.read_bytes()) if path.exists() else {}
    everything[int(index)] = stats
    _dump_atomically(path, pickle.dumps(everything, protocol=pickle.HIGHEST_PROTOCOL))
    _dump_atomically(path.with_suffix(".yaml"), yaml.safe_dump(everything, sort_keys=False).encode())


# -- the sample -----------------------------------------------------------------------------------------------------

def _plain(v):
    """numpy scalars and arrays -> Python, for YAML and JSON."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


def _noisy(clean: Surface, rng: np.random.Generator, ranges: NoiseRanges) -> tuple[Surface, dict]:
    """Noise as PIVOTS adds it, drawn again (up to TRIES times) if it leaves fewer than MIN_POINTS points; PIVOTS's
    trainer would drop the sample."""
    for _ in range(TRIES):
        noisy, params = add_noise(clean, rng, ranges)
        if len(noisy.vertices) >= MIN_POINTS:
            return noisy, params
    raise ValueError(f"the noise leaves fewer than {MIN_POINTS} points of a {len(clean.vertices)}-point surface")


def _random_patch(s1: Surface, area: float, rng: np.random.Generator, ranges: PatchRanges
                  ) -> tuple[Surface, dict]:
    for _ in range(TRIES):
        keep, settings = random_patch(s1.vertices, s1.triangles, rng, ranges)
        patch = submesh(s1.vertices, s1.triangles, keep)
        if len(patch.triangles) and patch.area / area > MIN_PATCH:
            return patch, settings
    raise ValueError("could not draw a random patch covering enough of the surface")


def _camera_view(s: Snapshot, s1: Surface, settings: SampleSettings, skin: cam.FrontSkin | None,
                 rng: np.random.Generator) -> tuple[cam.Camera, dict, Surface]:
    """The camera (placed on the snapshot's simulated surface, as the window shows it) and what it sees of the
    full-resolution intraoperative surface."""
    for _ in range(TRIES if settings.random_camera else 1):
        values = cam.random_view(rng, settings.camera) if settings.random_camera else \
            {**cam.DEFAULTS, **settings.camera}
        camera = cam.laparoscope(s.surface, s.triangles, values, skin)
        seen = submesh(s1.vertices, s1.triangles, cam.seen_triangles(camera, s1.vertices, s1.triangles))
        if len(seen.vertices) >= 3 * MIN_POINTS:
            return camera, values, seen
    raise ValueError(f"the camera sees {len(seen.vertices)} points of the liver: aim it at the liver (Camera tab)")


def _displacement_stats(d: np.ndarray) -> dict:
    n = np.linalg.norm(d, axis=1)
    return {"max_displacement_f0_to_f1": float(n.max()), "mean_displacement_f0_to_f1": float(n.mean())}


def _flat(block: str, values: dict) -> dict:
    return {f"{block}_{k}": v for k, v in values.items()}


def export_training_sample(s: Snapshot, full: FullResolution, dataset: Path, index: int | None = None,
                           settings: SampleSettings = SampleSettings(), skin: cam.FrontSkin | None = None) -> Path:
    """Write one training sample and add it to the dataset's statistics. Everything random (the pose, the patch, a
    random camera view, the noise) is drawn from the seed, which defaults to the sample's number, so a sample can be
    made again. `skin` keeps the camera inside the abdomen (camera.FrontSkin of the case). Returns the folder."""
    if s.nodes_moved is None:
        raise ValueError("this snapshot has no volume deformation (it was saved before the training export existed)")
    dataset = Path(dataset)
    index = next_index(dataset) if index is None else index
    seed = index if settings.seed is None else settings.seed
    streams = {k: np.random.default_rng([seed, i]) for i, k in enumerate(
        ("pose", "patch", "patch_noise", "camera", "camera_noise"))}

    # Carry the full-resolution volume and surface through the simulated deformation (patient frame)
    v0 = full.volume.nodes
    v1 = embed(v0, s.nodes_rest, s.tetrahedra).apply(s.tetrahedra, s.nodes_moved)
    s0 = full.surface.vertices
    s1 = Surface(embed(s0, s.nodes_rest, s.tetrahedra).apply(s.tetrahedra, s.nodes_moved), full.surface.triangles)
    area = s1.area

    # Partial surfaces of the intraoperative surface: the camera's view and a random patch, each also with noise
    camera, camera_values, seen = _camera_view(s, s1, settings, skin, streams["camera"])
    seen_noisy, camera_noise = _noisy(seen, streams["camera_noise"], settings.noise)
    patch, patch_settings = _random_patch(s1, area, streams["patch"], settings.patch)
    patch_noisy, patch_noise = _noisy(patch, streams["patch_noise"], settings.noise)

    # Into the CT's world frame
    world = np.asarray(s.summary["frame"]["centre_mm"], float) / 1000.0
    v0, v1, s0w, s1w = v0 + world, v1 + world, s0 + world, s1.vertices + world
    camera = camera.moved(world)

    # The rotations: the liver's own rigid motion, the table, and PIVOTS's random pose for "with_rigid" training
    r_liver, t_liver = rigid_fit(v0, v1)
    nonrigid = np.linalg.norm(v1 - (v0 @ r_liver.T + t_liver), axis=1)
    r_pose, shift = pivots_pose(streams["pose"], settings.pose_angle_deg, settings.pose_shift)
    pivot = np.concatenate([v0, v1]).mean(0)                     # the pipeline turns about all frames' mean
    t_pose = pivot + shift - r_pose @ pivot
    preop = v0 @ r_pose.T + t_pose
    values = s.summary.get("values", {})
    head_up, left_down = float(values.get("position.head_up", 0.0)), float(values.get("position.left_down", 0.0))

    folder = dataset / f"{index:06d}"
    folder.mkdir(parents=True, exist_ok=False)
    write_volume(folder / "liver_volume_f0.vtk", v0, full.volume.tetrahedra, v1 - v0)
    write_volume(folder / "liver_volume_f1.vtk", v1, full.volume.tetrahedra, v1 - v0)
    write_volume(folder / "liver_volume_preop_f0.vtk", preop, full.volume.tetrahedra, v1 - preop)
    write_surface(folder / "liver_surface_f0.vtp", s0w, s1.triangles, s1w - s0w)
    write_surface(folder / "liver_surface_f1.vtp", s1w, s1.triangles, s1w - s0w)
    write_stl(folder / "liver_surface_partial_cam_f1.stl", seen.vertices + world, seen.triangles)
    write_surface(folder / "liver_surface_partial_cam_noisy_f1.vtp", seen_noisy.vertices + world,
                  seen_noisy.triangles)
    write_stl(folder / "liver_surface_partial_f1.stl", patch.vertices + world, patch.triangles)
    write_surface(folder / "liver_surface_partial_noisy_f1.vtp", patch_noisy.vertices + world, patch_noisy.triangles)

    transforms = {
        "convention": "x_f1 = x_f0 + displacement(x_f0); points in metres, CT world frame (RAS: x toward the "
                      "patient's right, y front, z head)",
        "files": FILES,
        "liver_rigid": {
            "about": "best rigid fit of the deformation over the volume points: x_f1 ~ rotation @ x_f0 + translation; "
                     "what remains is non-rigid",
            "rotation": r_liver, "translation_m": t_liver, "angle_deg": rotation_angle(r_liver),
            "nonrigid_mean_m": float(nonrigid.mean()), "nonrigid_max_m": float(nonrigid.max())},
        "table": {
            "about": "the operating table's tilt: patient frame -> room (z up, gravity -z, y along the bed toward the "
                     "head)",
            "head_up_deg": head_up, "left_down_deg": left_down, "patient_to_room": table_rotation(head_up, left_down)},
        "preop_pose": {
            "about": "random pose of liver_volume_preop_f0, as PIVOTS's pipeline draws it (RigidDisplacementBlock): "
                     "x = rotation @ x_f0 + translation, turned about the mean of f0 and f1, then shifted",
            "rotation": r_pose, "translation_m": t_pose, "angle_deg": rotation_angle(r_pose),
            "shift_m": shift, "seed": int(seed),
            "limits": {"angle_deg": settings.pose_angle_deg, "shift_per_axis_m": settings.pose_shift}},
        "camera": {
            "about": "the laparoscope that sees liver_surface_partial_cam_f1, looking at liver_surface_f1 from the "
                     "front of the abdomen. Pinhole camera, OpenCV conventions: camera x right, y down, z forward; "
                     "a point X (CT world, m) is at pixel K @ (R @ X + t) / depth, with [R | t] = world_to_camera",
            "intrinsics": camera.intrinsics, "width_px": camera.width, "height_px": camera.height,
            "fov_deg": camera.fov_deg, "vertical_fov_deg": camera.vertical_fov_deg,
            "position_m": camera.position, "looks_at_m": camera.target, "distance_m": camera.distance,
            "limited_by_abdominal_wall": camera.limited, "world_to_camera": camera.world_to_camera,
            "settings": dict(camera_values), "random_view": settings.random_camera,
            "random_ranges": cam.RANDOM_RANGES if settings.random_camera else None,
            "seen_share_of_surface": seen.area / area, "noise": camera_noise},
        "partial_random": {
            "about": "liver_surface_partial_f1: a random patch of liver_surface_f1 as PIVOTS's pipeline draws it "
                     "(SurfaceExtractionBlock)",
            "settings": patch_settings, "share_of_surface": patch.area / area, "noise": patch_noise},
    }
    (folder / "transforms.json").write_text(json.dumps(_plain(transforms), indent=1))

    stats = {
        **_flat("SofaSimulationBlock", {
            "intraop_mesh_num_points": len(v1), "simulation_frames": 1,
            "max_deformation": float(np.linalg.norm(v1 - v0, axis=1).max()),
            **({"young_modulus": float(values["material.young"]), "poisson_ratio": float(values["material.poisson"])}
               if "material.young" in values and "material.poisson" in values else {})}),
        **_flat("DisplacementStatisticsBlock", _displacement_stats(v1 - v0)),
        **_flat("DisplacementStatisticsWithRigidDisplacementBlock", _displacement_stats(v1 - preop)),
        **_flat("RigidDisplacementBlock", {"rigid_translation": float(np.linalg.norm(t_pose)),    # as the pipeline
                                           "rigid_rotation_in_radians": float(np.radians(rotation_angle(r_pose)))}),
        **_flat("PartialSurfaceExtractionBlock", {
            "partial_surface_amount_first_frame": patch.area / area,
            "extracted_surface_points_first_frame": len(patch.vertices),
            **{f"surface_partial_{k}": v for k, v in patch_settings.items()}}),
        **_flat("AddSurfaceNoiseBlock", {
            "number_of_remaining_points_1": len(patch_noisy.vertices),
            "estimated_noisy_surface_fraction_f1": covered_fraction(area, patch, patch_noisy),
            **{k: v for k, v in patch_noise.items() if k != "perlin_frequencies"},
            "surface_partial_noisy_sigma": patch_noise["gaussian_noise_sigma"]}),
        **_flat("PartialSurfaceExtractionFromCameraBlock", {
            "partial_surface_amount_first_frame": seen.area / area,
            "extracted_surface_points_first_frame": len(seen.vertices),
            "surface_partial_cam_cam_mesh_distance": camera.distance}),
        **_flat("AddSurfaceNoiseFromCameraBlock", {
            "number_of_remaining_points_1": len(seen_noisy.vertices),
            "estimated_noisy_surface_fraction_f1": covered_fraction(area, seen, seen_noisy),
            **{k: v for k, v in camera_noise.items() if k != "perlin_frequencies"},
            "surface_partial_cam_noisy_sigma": camera_noise["gaussian_noise_sigma"]}),
        **_flat("SimulationApp", {
            "preset": s.summary.get("preset"), "case": s.summary.get("case"), "quality": s.summary.get("quality"),
            "time_s": float(s.summary.get("time", 0.0)), "settled": bool(s.summary.get("settled", False)),
            "source": s.summary.get("source"), "volume_points": len(v0), "surface_points": len(s0w),
            "camera_from_right_deg": float(camera_values[f"{cam.M}.from_right"]),
            "camera_from_feet_deg": float(camera_values[f"{cam.M}.from_feet"]),
            "camera_limited_by_abdominal_wall": camera.limited, "seed": int(seed)}),
    }
    stats = _plain(stats)
    (folder / "statistics.yaml").write_text(yaml.safe_dump(stats, sort_keys=False))
    (folder / "summary.json").write_text(json.dumps(s.summary, indent=1, default=str))
    add_to_dataset_statistics(dataset, index, stats)
    return folder
