"""Show a training sample's two network inputs in Open3D windows: the pre-operative liver (from the CT) and the
intraoperative partial surface the laparoscope saw.

    python scripts/show_sample.py <sample_folder> [--preop posed|ct] [--intraop cam|depth|random] [--clean]

Needs open3d and vtk (Open3D cannot read VTK files; they are converted here). Each window opens in its own process,
so both are open at once; close them to end.

- preop "posed" (default): liver_volume_preop_f0.vtk, the CT liver in PIVOTS's random pose, as the network gets it
  (its outer surface; the volume's inside points are not drawn). "ct": liver_surface_f0.vtp, the CT liver where the
  CT has it, at full resolution.
- intraop "cam" (default): liver_surface_partial_cam_noisy_f1.vtp, the camera's view with noise (the network's
  input); "depth": the depth map's points (batch samples); "random": PIVOTS's random patch. --clean: without noise.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np

PREOP = {"posed": "liver_volume_preop_f0.vtk", "ct": "liver_surface_f0.vtp"}
INTRAOP = {("cam", False): "liver_surface_partial_cam_noisy_f1.vtp", ("cam", True): "liver_surface_partial_cam_f1.stl",
           ("depth", False): "liver_surface_partial_depth_noisy_f1.vtp",
           ("depth", True): "liver_surface_partial_depth_f1.vtp",
           ("random", False): "liver_surface_partial_noisy_f1.vtp", ("random", True): "liver_surface_partial_f1.stl"}


def read_surface(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (m) and triangles of a .vtp / .stl surface, or of the outer surface of a .vtk volume."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    reader = {".vtp": vtk.vtkXMLPolyDataReader, ".stl": vtk.vtkSTLReader,
              ".vtk": vtk.vtkGenericDataObjectReader}[path.suffix]()
    reader.SetFileName(str(path))
    reader.Update()
    data = reader.GetOutput()
    if not isinstance(data, vtk.vtkPolyData):
        outer = vtk.vtkGeometryFilter()             # a volume: its boundary faces
        outer.SetInputData(data)
        outer.Update()
        data = outer.GetOutput()
    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(data)
    tri.Update()
    data = tri.GetOutput()
    v = vtk_to_numpy(data.GetPoints().GetData()).astype(float)
    cells = vtk_to_numpy(data.GetPolys().GetConnectivityArray()).reshape(-1, 3) if data.GetNumberOfPolys() else \
        np.zeros((0, 3), int)
    return v, cells


def show(path: str, title: str, colour: tuple[float, float, float], points: bool) -> None:
    import open3d as o3d
    v, t = read_surface(Path(path))
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(t))
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(colour)
    shown = [mesh]
    if points:                                       # the points themselves, on top of the mesh
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(v))
        cloud.paint_uniform_color((0.1, 0.1, 0.1))
        shown.append(cloud)
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.03, origin=v.mean(0) - 0.08)
    size = np.ptp(v, 0) * 1000
    print(f"{title}: {len(v)} points, {len(t)} triangles, {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm "
          f"({Path(path).name})", flush=True)
    o3d.visualization.draw_geometries(shown + [frame], window_name=f"{title} - {Path(path).name}", width=1100,
                                      height=800, mesh_show_back_face=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sample", type=Path)
    ap.add_argument("--preop", choices=PREOP, default="posed")
    ap.add_argument("--intraop", choices=("cam", "depth", "random"), default="cam")
    ap.add_argument("--clean", action="store_true")
    a = ap.parse_args()
    jobs = [(str(a.sample / PREOP[a.preop]), "Pre-operative liver (CT)", (0.75, 0.75, 0.78), False),
            (str(a.sample / INTRAOP[(a.intraop, a.clean)]), "Intraoperative partial surface", (0.85, 0.45, 0.25),
             True)]
    for path, *_ in jobs:
        if not Path(path).exists():
            raise SystemExit(f"{path} does not exist")
    procs = [mp.get_context("spawn").Process(target=show, args=job) for job in jobs]
    for p in procs:
        p.start()
    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
