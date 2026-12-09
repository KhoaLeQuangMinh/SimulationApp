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


def _streams(seed: int) -> dict[str, np.random.Generator]:
    """Separate random streams per part of a sample, so changing one part's draws leaves the others unchanged."""
    return {k: np.random.default_rng([seed, i]) for i, k in enumerate(
        ("pose", "patch", "patch_noise", "camera", "camera_noise", "depth"))}


def _camera_view(s: Snapshot, s1: Surface, settings: SampleSettings, skin: cam.FrontSkin | None,
                 rng: np.random.Generator) -> tuple[cam.Camera, dict, Surface]:
    """The window's camera (placed on the snapshot's simulated surface, as the window shows it) and what it sees of
    the full-resolution intraoperative surface."""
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


# -- a deformation, shared by its samples ---------------------------------------------------------------------------

SHARED = ("liver_volume_f0.vtk", "liver_volume_f1.vtk", "liver_surface_f0.vtp", "liver_surface_f1.vtp")


@dataclass
class Deformed:
    """The full-resolution liver carried through one simulated deformation (patient frame, liver-centred metres)."""

    v0: np.ndarray              # (n, 3) volume nodes, pre-operative
    v1: np.ndarray              # (n, 3) the same, deformed
    tetrahedra: np.ndarray
    s0: np.ndarray              # (k, 3) the CT-resolution surface, pre-operative
    s1: Surface                 # the same, deformed
    area: float                 # of s1
    world: np.ndarray           # (3,) m: add to go to the CT's world frame
    summary: dict

    @property
    def values(self) -> dict:
        return self.summary.get("values", {})

    @property
    def table(self) -> tuple[float, float]:
        return float(self.values.get("position.head_up", 0.0)), float(self.values.get("position.left_down", 0.0))


def deform(s: Snapshot, full: FullResolution) -> Deformed:
    """Carry the full-resolution volume and surface through the snapshot's deformation."""
    if s.nodes_moved is None:
        raise ValueError("this snapshot has no volume deformation (it was saved before the training export existed)")
    v0 = full.volume.nodes
    v1 = embed(v0, s.nodes_rest, s.tetrahedra).apply(s.tetrahedra, s.nodes_moved)
    s0 = full.surface.vertices
    s1 = Surface(embed(s0, s.nodes_rest, s.tetrahedra).apply(s.tetrahedra, s.nodes_moved), full.surface.triangles)
    world = np.asarray(s.summary["frame"]["centre_mm"], float) / 1000.0
    return Deformed(v0, v1, full.volume.tetrahedra, s0, s1, s1.area, world, s.summary)


def write_shared(d: Deformed, folder: Path) -> dict[str, Path]:
    """The files every sample of this deformation has (CT world frame); samples hard-link them."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    v0, v1, s0, s1 = d.v0 + d.world, d.v1 + d.world, d.s0 + d.world, d.s1.vertices + d.world
    out = {n: folder / n for n in SHARED}
    write_volume(out["liver_volume_f0.vtk"], v0, d.tetrahedra, v1 - v0)
    write_volume(out["liver_volume_f1.vtk"], v1, d.tetrahedra, v1 - v0)
    write_surface(out["liver_surface_f0.vtp"], s0, d.s1.triangles, s1 - s0)
    write_surface(out["liver_surface_f1.vtp"], s1, d.s1.triangles, s1 - s0)
    return out


@dataclass(frozen=True)
class Pose:
    """PIVOTS's random pose of the pre-operative volume (world frame), and its file if it is shared."""

    rotation: np.ndarray
    translation: np.ndarray
    shift: np.ndarray
    seed: int
    file: Path | None = None


def draw_pose(d: Deformed, rng: np.random.Generator, seed: int, angle_deg: float, shift: float) -> Pose:
    r, sh = pivots_pose(rng, angle_deg, shift)
    v0, v1 = d.v0 + d.world, d.v1 + d.world
    pivot = np.concatenate([v0, v1]).mean(0)                     # the pipeline turns about all frames' mean
    return Pose(r, pivot + sh - r @ pivot, sh, int(seed))


def write_pose(d: Deformed, pose: Pose, path: Path) -> Pose:
    v0, v1 = d.v0 + d.world, d.v1 + d.world
    preop = v0 @ pose.rotation.T + pose.translation
    write_volume(path, preop, d.tetrahedra, v1 - preop)
    return Pose(pose.rotation, pose.translation, pose.shift, pose.seed, Path(path))


def _link_or_copy(src: Path, dst: Path) -> None:
    """A hard link (no extra disk space), or a copy where the disk cannot link (e.g. exFAT)."""
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copyfile(src, dst)


# -- one sample -----------------------------------------------------------------------------------------------------

@dataclass
class CameraSlot:
    """The camera of a sample (patient frame) and what it sees: the window's camera, or a batch view through a
    port with occluders and a depth map (domain/training_view.py)."""

    camera: cam.Camera
    settings: dict
    seen: Surface                               # PIVOTS's partial surface, clean, patient frame
    about: str
    view: object | None = None                  # training_view.View, for a batch view


DEPTH_FILES = {
    "liver_surface_partial_depth_f1.vtp": "the liver's pixels in the camera's depth map, back-projected (exact)",
    "liver_surface_partial_depth_noisy_f1.vtp": "the same as a depth pipeline gives them (transforms.json, camera > "
                                                "view > depth_noise: the profile and the errors drawn, among them the "
                                                "scale factor about the lens, which the true f1 does not have)",
    "camera_view.npz": "the camera's images: depth_mm (0: nothing), part (0 nothing, -1 liver, else an occluder: "
                       "PART_IDS), liver_mask, noisy_mask, field (the round image), intrinsics, world_to_camera",
}
VERTEX_FILES = {                                # PIVOTS-style camera files when the depth style takes the cam slot
    "liver_surface_partial_vertex_f1.stl": "the triangles of liver_surface_f1 the camera sees (PIVOTS's way)",
    "liver_surface_partial_vertex_noisy_f1.vtp": "the same with PIVOTS's noise",
}


def write_sample(d: Deformed, dataset: Path, index: int, slot: CameraSlot, settings: SampleSettings = SampleSettings(),
                 seed: int | None = None, shared: Mapping[str, Path] | None = None, pose: Pose | None = None,
                 camera_files: str = "pivots", record: bool = True) -> tuple[Path, dict]:
    """Write one sample: the deformation's files (hard-linked from `shared`, or written), the pose, the partial
    surfaces, transforms.json, statistics.yaml and summary.json. `camera_files`: which partial surface takes PIVOTS's
    camera file names, "pivots" (the seen triangles, PIVOTS's noise) or "depth" (the depth map's points; only for a
    batch view). `record`: add the statistics to the dataset's statistics.pkl (the batch generator records them
    itself, from one process). Returns the folder and the statistics."""
    if camera_files not in ("pivots", "depth"):
        raise ValueError(f"camera_files must be 'pivots' or 'depth', not {camera_files!r}")
    view = slot.view
    if camera_files == "depth" and view is None:
        raise ValueError("the depth style needs a batch view (a depth map)")
    dataset = Path(dataset)
    seed = index if seed is None else int(seed)
    streams = _streams(seed)
    area, world = d.area, d.world
    s1 = d.s1

    # Partial surfaces: the camera's view (PIVOTS's way), a random patch, each also with noise
    seen = slot.seen
    seen_noisy, camera_noise = _noisy(seen, streams["camera_noise"], settings.noise)
    patch, patch_settings = _random_patch(s1, area, streams["patch"], settings.patch)
    patch_noisy, patch_noise = _noisy(patch, streams["patch_noise"], settings.noise)
    if view is not None:
        depth_clean, depth_noisy = view.depth_clean, view.depth_noisy
    if camera_files == "depth":
        cam_clean, cam_noisy, cam_noise = depth_clean, depth_noisy, {f"depth_{k}": v for k, v in
                                                                      view.depth_noise.items()}
    else:
        cam_clean, cam_noisy, cam_noise = seen, seen_noisy, camera_noise

    # The rotations: the liver's own rigid motion, the table, and PIVOTS's random pose for "with_rigid" training
    v0, v1 = d.v0 + world, d.v1 + world
    r_liver, t_liver = rigid_fit(v0, v1)
    nonrigid = np.linalg.norm(v1 - (v0 @ r_liver.T + t_liver), axis=1)
    if pose is None:
        pose = draw_pose(d, streams["pose"], seed, settings.pose_angle_deg, settings.pose_shift)
    preop = v0 @ pose.rotation.T + pose.translation
    head_up, left_down = d.table
    camera = slot.camera.moved(world)

    folder = dataset / f"{index:06d}"
    folder.mkdir(parents=True, exist_ok=False)
    if shared is None:
        shared = write_shared(d, folder)
    else:
        for name in SHARED:
            _link_or_copy(Path(shared[name]), folder / name)
    if pose.file is None:
        write_pose(d, pose, folder / "liver_volume_preop_f0.vtk")
    else:
        _link_or_copy(pose.file, folder / "liver_volume_preop_f0.vtk")
    write_stl(folder / "liver_surface_partial_cam_f1.stl", cam_clean.vertices + world, cam_clean.triangles)
    write_surface(folder / "liver_surface_partial_cam_noisy_f1.vtp", cam_noisy.vertices + world, cam_noisy.triangles)
    write_stl(folder / "liver_surface_partial_f1.stl", patch.vertices + world, patch.triangles)
    write_surface(folder / "liver_surface_partial_noisy_f1.vtp", patch_noisy.vertices + world, patch_noisy.triangles)
    files = dict(FILES)
    if view is not None:
        if camera_files == "depth":
            write_stl(folder / "liver_surface_partial_vertex_f1.stl", seen.vertices + world, seen.triangles)
            write_surface(folder / "liver_surface_partial_vertex_noisy_f1.vtp", seen_noisy.vertices + world,
                          seen_noisy.triangles)
            files.update(VERTEX_FILES)
            files["liver_surface_partial_cam_f1.stl"] = "the liver's pixels in the camera's depth map (exact)"
            files["liver_surface_partial_cam_noisy_f1.vtp"] = "the same as a depth pipeline gives them"
        else:
            write_surface(folder / "liver_surface_partial_depth_f1.vtp", depth_clean.vertices + world,
                          depth_clean.triangles)
            write_surface(folder / "liver_surface_partial_depth_noisy_f1.vtp", depth_noisy.vertices + world,
                          depth_noisy.triangles)
        files.update({k: v for k, v in DEPTH_FILES.items() if k.endswith(".npz") or camera_files == "pivots"})
        dv = view.depth_view
        depth_mm = np.where(np.isfinite(dv.depth), dv.depth * 1000.0, 0.0).astype(np.float16)
        np.savez_compressed(folder / "camera_view.npz", depth_mm=depth_mm, part=dv.part.astype(np.int8),
                            liver_mask=dv.liver, noisy_mask=view.depth_mask, field=dv.field,
                            intrinsics=camera.intrinsics, world_to_camera=camera.world_to_camera)

    camera_block = {
        "about": slot.about + ". Pinhole camera, OpenCV conventions: camera x right, y down, z forward; a point X "
                 "(CT world, m) is at pixel K @ (R @ X + t) / depth, with [R | t] = world_to_camera",
        "intrinsics": camera.intrinsics, "width_px": camera.width, "height_px": camera.height,
        "fov_deg": camera.fov_deg, "vertical_fov_deg": camera.vertical_fov_deg, "field_radius_px": camera.field_radius,
        "position_m": camera.position, "looks_at_m": camera.target, "distance_m": camera.distance,
        "limited_by_abdominal_wall": camera.limited, "world_to_camera": camera.world_to_camera,
        "settings": dict(slot.settings), "random_view": settings.random_camera,
        "random_ranges": cam.RANDOM_RANGES if settings.random_camera and view is None else None,
        "seen_share_of_surface": seen.area / area, "noise": camera_noise, "cam_files": camera_files}
    if view is not None:
        described = view.describe()
        described["port_m"] = np.asarray(described["port_m"]) + world
        camera_block["view"] = described
    transforms = {
        "convention": "x_f1 = x_f0 + displacement(x_f0); points in metres, CT world frame (RAS: x toward the "
                      "patient's right, y front, z head)",
        "files": files,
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
            "rotation": pose.rotation, "translation_m": pose.translation, "angle_deg": rotation_angle(pose.rotation),
            "shift_m": pose.shift, "seed": pose.seed, "shared": pose.file is not None,
            "limits": {"angle_deg": settings.pose_angle_deg, "shift_per_axis_m": settings.pose_shift}},
        "camera": camera_block,
        "partial_random": {
            "about": "liver_surface_partial_f1: a random patch of liver_surface_f1 as PIVOTS's pipeline draws it "
                     "(SurfaceExtractionBlock)",
            "settings": patch_settings, "share_of_surface": patch.area / area, "noise": patch_noise},
    }
    (folder / "transforms.json").write_text(json.dumps(_plain(transforms), indent=1))

    values = d.values
    scalar_settings = {f"camera_{k.split('.')[-1]}": v for k, v in slot.settings.items()
                       if isinstance(v, (int, float, str, bool, np.generic))}
    stats = {
        **_flat("SofaSimulationBlock", {
            "intraop_mesh_num_points": len(v1), "simulation_frames": 1,
            "max_deformation": float(np.linalg.norm(v1 - v0, axis=1).max()),
            **({"young_modulus": float(values["material.young"]), "poisson_ratio": float(values["material.poisson"])}
               if "material.young" in values and "material.poisson" in values else {})}),
        **_flat("DisplacementStatisticsBlock", _displacement_stats(v1 - v0)),
        **_flat("DisplacementStatisticsWithRigidDisplacementBlock", _displacement_stats(v1 - preop)),
        **_flat("RigidDisplacementBlock", {"rigid_translation": float(np.linalg.norm(pose.translation)),
                                           "rigid_rotation_in_radians": float(np.radians(rotation_angle(pose.rotation)))
                                           }),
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
            "partial_surface_amount_first_frame": cam_clean.area / area,
            "extracted_surface_points_first_frame": len(cam_clean.vertices),
            "surface_partial_cam_cam_mesh_distance": camera.distance}),
        **_flat("AddSurfaceNoiseFromCameraBlock", {
            "number_of_remaining_points_1": len(cam_noisy.vertices),
            "estimated_noisy_surface_fraction_f1": covered_fraction(area, cam_clean, cam_noisy),
            **{k: v for k, v in cam_noise.items() if k != "perlin_frequencies"},
            "surface_partial_cam_noisy_sigma": cam_noise.get("gaussian_noise_sigma",
                                                             cam_noise.get("depth_sigma_100mm_m", 0.0))}),
        **_flat("SimulationApp", {
            "preset": d.summary.get("preset"), "case": d.summary.get("case"), "quality": d.summary.get("quality"),
            "time_s": float(d.summary.get("time", 0.0)), "settled": bool(d.summary.get("settled", False)),
            "source": d.summary.get("source"), "volume_points": len(v0), "surface_points": len(d.s0),
            **scalar_settings, "camera_limited_by_abdominal_wall": camera.limited, "cam_files": camera_files,
            "seed": int(seed)}),
    }
    if view is not None:
        described = view.describe()
        stats.update(_flat("SimulationAppView", {
            "port_site": described["port_site"], "scope_angle_deg": described["scope_angle_deg"],
            "wall_lift_m": described["wall_lift_m"], "fov_deg": camera.fov_deg, "image": f"{camera.width}x"
            f"{camera.height}", "round_field": camera.field_radius is not None,
            "liver_share_of_image": described["liver_share_of_image"],
            "occluded_share_of_image": described["occluded_share_of_image"],
            "falciform_intact": bool(view.occluders.settings.get("falciform_intact", False)),
            "vertex_view_share_of_surface": seen.area / area, "depth_view_share_of_surface": depth_clean.area / area,
            "depth_points": len(depth_clean.vertices), "depth_noisy_points": len(depth_noisy.vertices),
            "depth_profile": view.depth_noise.get("profile"), "depth_scale": view.depth_noise.get("scale", 1.0),
            "depth_inverse_shift_per_m": view.depth_noise.get("inverse_shift_per_m", 0.0),
            "depth_mask_pieces": view.depth_noise.get("mask_pieces")}))
    stats = _plain(stats)
    (folder / "statistics.yaml").write_text(yaml.safe_dump(stats, sort_keys=False))
    (folder / "summary.json").write_text(json.dumps(d.summary, indent=1, default=str))
    if record:
        add_to_dataset_statistics(dataset, index, stats)
    return folder, stats


def export_training_sample(s: Snapshot, full: FullResolution, dataset: Path, index: int | None = None,
                           settings: SampleSettings = SampleSettings(), skin: cam.FrontSkin | None = None) -> Path:
    """Write one training sample from the window and add it to the dataset's statistics. Everything random (the
    pose, the patch, a random camera view, the noise) is drawn from the seed, which defaults to the sample's number,
    so a sample can be made again. `skin` keeps the camera inside the abdomen (camera.FrontSkin of the case).
    Returns the folder."""
    dataset = Path(dataset)
    index = next_index(dataset) if index is None else index
    seed = index if settings.seed is None else settings.seed
    d = deform(s, full)
    camera, values, seen = _camera_view(s, d.s1, settings, skin, _streams(seed)["camera"])
    slot = CameraSlot(camera, values, seen, "the laparoscope that sees liver_surface_partial_cam_f1, looking at "
                                            "liver_surface_f1 from the front of the abdomen")
    folder, _ = write_sample(d, dataset, index, slot, settings, seed)
    return folder
