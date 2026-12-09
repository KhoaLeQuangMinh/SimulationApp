"""Compact camera-frame training export (< 1 MB per sample), matching registration-coding/docs/MODEL_IO.md.

Layout:
    <dataset>/cases/<case>.npz           preop mesh (CT frame, centroid at origin), dense uniform surface samples
    <dataset>/deformations/<k:06d>.npz   Kabsch split (R_d, t_d) + shape-only deformed vertices z_i = R_d^T (y_i - t_d)
    <dataset>/samples/<index:06d>.npz    camera-frame PCA-scaled cloud, masks, K, K_c, R_true, t_true, sigma_true,
                                         dense-sample visibility, sparse pixel_to_surface correspondences, depth maps
    <dataset>/index.csv                  one row per sample (and index.parquet when pyarrow is installed)
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from simapp.domain.camera import Camera, TOLERANCE
from simapp.domain.deform import rigid_fit
from simapp.domain.depth_cloud import pca_range
from simapp.domain.geometry import orient_outward, vertex_normals
from simapp.domain.training_view import View

CLOUD_POINTS = 8192
DENSE_SAMPLES = 200_000
VOXEL_SIZE_M = 0.0006


@dataclass(frozen=True)
class CaseRecord:
    case: str
    ct_origin: np.ndarray        # (3,) float64, world-frame centroid of dense CT surface samples
    ct_range: float              # float, 1st-PC range of dense CT surface samples (m)
    vertices: np.ndarray         # (V, 3) float32, CT frame
    triangles: np.ndarray        # (F, 3) int32
    vertex_normals: np.ndarray   # (V, 3) float32
    dense_tri_id: np.ndarray     # (D,) int32
    dense_bary: np.ndarray       # (D, 3) float32
    dense_points: np.ndarray     # (D, 3) float32, CT frame
    dense_normals: np.ndarray    # (D, 3) float32


@dataclass(frozen=True)
class DeformationRecord:
    case: str
    k: int
    R_d: np.ndarray              # (3, 3) float64
    t_d: np.ndarray              # (3,) float64, CT frame
    z_vertices: np.ndarray       # (V, 3) float32, CT frame shape-only deformed vertices
    d_vertices: np.ndarray       # (V, 3) float32, z_vertices - vertices
    mean_disp_m: float
    max_disp_m: float


def sample_dense_surface(vertices: np.ndarray, triangles: np.ndarray, seed: int = 0,
                         n_raw: int = DENSE_SAMPLES, voxel_size: float = VOXEL_SIZE_M
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniformly sample `n_raw` points on the mesh surface and thin by a `voxel_size` grid, keeping exact
    (triangle_id, barycentric_weights) for every kept point."""
    v = np.asarray(vertices, float)
    tri = np.asarray(triangles, np.int32)
    v0, v1, v2 = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total = float(areas.sum())
    if total <= 0:
        raise ValueError("surface has zero total area")
    rng = np.random.default_rng(seed)
    tri_id = rng.choice(len(tri), size=n_raw, p=areas / total).astype(np.int32)
    r1 = np.sqrt(rng.random(n_raw))
    r2 = rng.random(n_raw)
    b0 = 1.0 - r1
    b1 = r1 * (1.0 - r2)
    b2 = r1 * r2
    bary = np.stack([b0, b1, b2], axis=1)
    pts = (b0[:, None] * v[tri[tri_id, 0]] + b1[:, None] * v[tri[tri_id, 1]] + b2[:, None] * v[tri[tri_id, 2]])
    keys = np.floor(pts / voxel_size).astype(np.int64)
    _, keep = np.unique(keys, axis=0, return_index=True)
    keep.sort()
    return tri_id[keep], bary[keep].astype(np.float32), pts[keep]


def _case_seed(case: str) -> int:
    return int.from_bytes(hashlib.sha1(case.encode()).digest()[:4], "little")


def build_case_record(case: str, vertices: np.ndarray, triangles: np.ndarray) -> CaseRecord:
    """Build the canonical CT-frame case representation (origin = centroid of dense surface samples)."""
    v = np.asarray(vertices, float)
    tri = np.asarray(triangles, np.int32)
    tri_out = orient_outward(v, tri)
    vnorm = vertex_normals(v, tri_out).astype(np.float32)
    dense_tri, dense_bary, dense_world = sample_dense_surface(v, tri, seed=_case_seed(case))
    ct_origin = dense_world.mean(0).astype(np.float64)
    dense_ct = (dense_world - ct_origin).astype(np.float32)
    ct_rng = pca_range(dense_ct)
    verts_ct = (v - ct_origin).astype(np.float32)
    dn = (dense_bary[:, 0:1] * vnorm[tri[dense_tri, 0]]
          + dense_bary[:, 1:2] * vnorm[tri[dense_tri, 1]]
          + dense_bary[:, 2:3] * vnorm[tri[dense_tri, 2]])
    dn /= np.maximum(np.linalg.norm(dn, axis=1, keepdims=True), 1e-12)
    return CaseRecord(case, ct_origin, float(ct_rng), verts_ct, tri, vnorm, dense_tri, dense_bary,
                      dense_ct, dn.astype(np.float32))


def write_case(out_root: Path, rec: CaseRecord) -> Path:
    """Write <dataset>/cases/<case>.npz atomically (safe for concurrent workers)."""
    folder = Path(out_root) / "cases"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{rec.case}.npz"
    if path.exists():
        return path
    tmp = folder / f".{rec.case}.{os.getpid()}.tmp.npz"
    np.savez_compressed(
        tmp,
        case=rec.case,
        ct_origin=rec.ct_origin,
        ct_range=np.float64(rec.ct_range),
        vertices=rec.vertices,
        triangles=rec.triangles,
        vertex_normals=rec.vertex_normals,
        dense_tri_id=rec.dense_tri_id,
        dense_bary=rec.dense_bary,
        dense_points=rec.dense_points,
        dense_normals=rec.dense_normals,
    )
    tmp.replace(path)
    return path


def load_case(path: Path) -> CaseRecord:
    d = np.load(path, allow_pickle=False)
    return CaseRecord(
        case=str(d["case"]),
        ct_origin=d["ct_origin"].astype(np.float64),
        ct_range=float(d["ct_range"]),
        vertices=d["vertices"].astype(np.float32),
        triangles=d["triangles"].astype(np.int32),
        vertex_normals=d["vertex_normals"].astype(np.float32),
        dense_tri_id=d["dense_tri_id"].astype(np.int32),
        dense_bary=d["dense_bary"].astype(np.float32),
        dense_points=d["dense_points"].astype(np.float32),
        dense_normals=d["dense_normals"].astype(np.float32),
    )


def build_deformation_record(case_rec: CaseRecord, k: int, deformed_world_vertices: np.ndarray) -> DeformationRecord:
    """Compute the Kabsch split (R_d, t_d) on the dense surface samples and shape-only vertices z_i."""
    y_ct = np.asarray(deformed_world_vertices, float) - case_rec.ct_origin[None, :]
    tri = case_rec.triangles[case_rec.dense_tri_id]
    b = case_rec.dense_bary.astype(np.float64)
    y_dense = b[:, 0:1] * y_ct[tri[:, 0]] + b[:, 1:2] * y_ct[tri[:, 1]] + b[:, 2:3] * y_ct[tri[:, 2]]
    x_dense = case_rec.dense_points.astype(np.float64)
    R_d, t_d = rigid_fit(x_dense, y_dense)
    z_vertices = (y_ct - t_d[None, :]) @ R_d                       # R_d^T (y - t_d)
    d_vertices = z_vertices - case_rec.vertices.astype(np.float64)
    z_dense = (y_dense - t_d[None, :]) @ R_d
    disp = np.linalg.norm(z_dense - x_dense, axis=1)
    return DeformationRecord(
        case=case_rec.case,
        k=int(k),
        R_d=R_d.astype(np.float64),
        t_d=t_d.astype(np.float64),
        z_vertices=z_vertices.astype(np.float32),
        d_vertices=d_vertices.astype(np.float32),
        mean_disp_m=float(disp.mean()),
        max_disp_m=float(disp.max()),
    )


def write_deformation(out_root: Path, rec: DeformationRecord, meta: dict[str, Any]) -> Path:
    folder = Path(out_root) / "deformations"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{rec.k:06d}.npz"
    tmp = folder / f".{rec.k:06d}.{os.getpid()}.tmp.npz"
    np.savez_compressed(
        tmp,
        case=rec.case,
        k=np.int32(rec.k),
        R_d=rec.R_d,
        t_d=rec.t_d,
        z_vertices=rec.z_vertices,
        d_vertices=rec.d_vertices,
        meta_json=json.dumps(meta, default=str),
    )
    tmp.replace(path)
    return path


def _sample_cloud_from_depth(camera: Camera, depth: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
                             n_points: int = CLOUD_POINTS, every_k: int = 8) -> np.ndarray:
    """Build the fixed-size (n_points, 3) camera-frame liver cloud following MODEL_IO.md §4.2."""
    flat_mask = mask.ravel()[::every_k]
    flat_depth = depth.ravel()[::every_k]
    rays = camera.rays().reshape(-1, 3)[::every_k]
    ok = flat_mask & np.isfinite(flat_depth) & (flat_depth > 0)
    pts = rays[ok] * flat_depth[ok, None]
    if len(pts):
        pts = pts[~np.all(pts == 0.0, axis=-1)]
    if len(pts) == 0:
        return np.zeros((n_points, 3), np.float32)
    if len(pts) >= n_points:
        idx = rng.choice(len(pts), size=n_points, replace=False)
        return pts[idx].astype(np.float32)
    return np.pad(pts, ((0, n_points - len(pts)), (0, 0)), mode="wrap").astype(np.float32)


def _dense_visibility(camera: Camera, case_rec: CaseRecord, def_rec: DeformationRecord,
                      mask_clean: np.ndarray, depth_true: np.ndarray, tol: float = TOLERANCE) -> np.ndarray:
    """Per dense sample visibility (MODEL_IO.md §8): inside field, on a liver pixel of mask_clean, within tol of depth."""
    tri = case_rec.triangles[case_rec.dense_tri_id]
    b = case_rec.dense_bary.astype(np.float64)
    z_dense = (b[:, 0:1] * def_rec.z_vertices[tri[:, 0]]
               + b[:, 1:2] * def_rec.z_vertices[tri[:, 1]]
               + b[:, 2:3] * def_rec.z_vertices[tri[:, 2]])
    y_world = (z_dense @ def_rec.R_d.T) + def_rec.t_d[None, :] + case_rec.ct_origin[None, :]
    uv, z = camera.project(y_world)
    h, w = depth_true.shape
    in_f = (z > 0) & camera.in_field(uv)
    vis = np.zeros(len(z_dense), dtype=bool)
    i = np.flatnonzero(in_f)
    if not len(i):
        return vis
    px = np.clip(np.floor(uv[i, 0]).astype(np.int64), 0, w - 1)
    py = np.clip(np.floor(uv[i, 1]).astype(np.int64), 0, h - 1)
    on_liver = mask_clean[py, px]
    d_buf = depth_true[py, px]
    vis[i] = on_liver & np.isfinite(d_buf) & (np.abs(z[i] - d_buf) <= tol)
    return vis


def write_sample(out_root: Path, index: int, case_rec: CaseRecord, def_rec: DeformationRecord, view: View,
                 seed: int, meta: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    """Write one compact camera-frame sample <dataset>/samples/<index:06d>.npz and return (path, row_dict)."""
    folder = Path(out_root) / "samples"
    folder.mkdir(parents=True, exist_ok=True)
    cam = view.camera
    dv = view.depth_view
    mask_clean = dv.liver.astype(bool)
    mask_noisy = view.depth_mask.astype(bool)
    z_noisy = view.depth_noisy_map if view.depth_noisy_map is not None else dv.depth

    # Pose CT -> camera: R_true = R_w R_d, t_true = R_w t_d + t_w
    w2c = cam.world_to_camera
    R_w = w2c[:3, :3]
    t_w = R_w @ case_rec.ct_origin + w2c[:3, 3]
    R_true = (R_w @ def_rec.R_d).astype(np.float64)
    t_true = (R_w @ def_rec.t_d + t_w).astype(np.float64)

    rng = np.random.default_rng([seed, 9_000_001, index])
    bp_cam = cam.centred if view.depth_noise.get("backproject_centred", True) else cam
    cloud = _sample_cloud_from_depth(bp_cam, z_noisy, mask_noisy, rng, n_points=CLOUD_POINTS, every_k=8)
    cloud_clean = _sample_cloud_from_depth(cam, dv.depth, mask_clean, rng, n_points=CLOUD_POINTS, every_k=8)

    visible = _dense_visibility(cam, case_rec, def_rec, mask_clean, dv.depth)

    # Sparse pixel_to_surface on clean liver pixels (keeps sample < 1 MB)
    py, px = np.nonzero(mask_clean)
    if dv.tri_id is not None and dv.bary is not None:
        px_tri = dv.tri_id[py, px].astype(np.int32)
        px_bary = dv.bary[py, px, :2].astype(np.float16)     # w2 = 1 - w0 - w1
    else:
        px_tri = np.full(len(py), -1, np.int32)
        px_bary = np.zeros((len(py), 2), np.float16)

    depth_true_f16 = np.where(mask_clean & np.isfinite(dv.depth), dv.depth, 0.0).astype(np.float16)
    depth_noisy_f16 = np.where(mask_noisy & np.isfinite(z_noisy) & (z_noisy > 0), z_noisy, 0.0).astype(np.float16)

    sigma_true = float(view.depth_noise.get("sigma_true", view.depth_noise.get("scale", 1.0)))
    sigma_pca = float(view.depth_noise.get("sigma_pca", float("nan")))

    desc = view.describe()
    sample_meta = {**meta, "view": desc, "seed": int(seed)}
    path = folder / f"{index:06d}.npz"
    tmp = folder / f".{index:06d}.{os.getpid()}.tmp.npz"
    np.savez_compressed(
        tmp,
        index=np.int32(index),
        case=case_rec.case,
        deformation_k=np.int32(def_rec.k),
        cloud=cloud,
        cloud_clean=cloud_clean,
        mask=mask_noisy.astype(np.uint8),
        mask_clean=mask_clean.astype(np.uint8),
        field=dv.field.astype(np.uint8),
        K=cam.intrinsics.astype(np.float64),
        K_c=cam.intrinsics_centred.astype(np.float64),
        image_size=np.array([cam.height, cam.width], np.int32),
        R_true=R_true,
        t_true=t_true,
        sigma_true=np.float64(sigma_true),
        sigma_pca=np.float64(sigma_pca),
        visible=visible.astype(np.uint8),
        px_y=py.astype(np.uint16),
        px_x=px.astype(np.uint16),
        px_tri=px_tri,
        px_bary=px_bary,
        depth_true=depth_true_f16,
        depth_noisy=depth_noisy_f16,
        meta_json=json.dumps(sample_meta, default=str),
    )
    tmp.replace(path)
    size_kb = path.stat().st_size / 1024.0
    row = {
        "index": int(index),
        "case": case_rec.case,
        "deformation_k": int(def_rec.k),
        "preset": str(meta.get("preset", "")),
        "port_site": str(desc.get("port_site", "")),
        "scope_angle_deg": float(desc.get("scope_angle_deg", 0.0)),
        "fov_deg": float(desc.get("fov_deg", cam.fov_deg)),
        "height": int(cam.height),
        "width": int(cam.width),
        "liver_share": float(desc.get("liver_share_of_image", 0.0)),
        "visible_share": float(visible.mean()),
        "mask_pieces": int(view.depth_noise.get("mask_pieces", 0)),
        "sigma_true": sigma_true,
        "sigma_pca": sigma_pca,
        "mean_disp_mm": def_rec.mean_disp_m * 1000.0,
        "max_disp_mm": def_rec.max_disp_m * 1000.0,
        "sample_kb": round(size_kb, 1),
    }
    return path, row


def write_index(out_root: Path, rows: list[dict[str, Any]]) -> Path:
    """Write index.csv (and index.parquet if pyarrow/pandas is available), sorted by sample index."""
    rows = sorted(rows, key=lambda r: int(r["index"]))
    csv_path = Path(out_root) / "index.csv"
    if not rows:
        return csv_path
    fields = list(rows[0].keys())
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    try:
        import pandas as pd
        pd.DataFrame(rows).to_parquet(Path(out_root) / "index.parquet", index=False)
    except Exception:  # noqa: BLE001 (parquet optional if pyarrow not installed)
        pass
    return csv_path
