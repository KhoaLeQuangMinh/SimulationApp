"""Unit tests for the windowed stopping rule, PCA scale rule, K_c back-projection, pixel_to_surface
correspondences, Kabsch split, and compact < 1 MB export (MODEL_IO.md §9)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from simapp.domain import camera as cam
from simapp.domain import depth_cloud as dc
from simapp.domain.deform import rigid_fit
from simapp.domain.occluders import Occluders
from simapp.domain.partial import Surface
from simapp.domain.ports import Placement
from simapp.domain.training_view import View
from simapp.engine.settle import SettleDetector
from simapp.io import compact_export as ce


def _box_mesh(center=(0.0, 0.0, 0.0), half=(0.08, 0.05, 0.06)) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    hx, hy, hz = half
    verts = np.array([
        [cx - hx, cy - hy, cz - hz],
        [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz],
        [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz],
        [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz],
        [cx - hx, cy + hy, cz + hz],
    ], dtype=float)
    tris = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5],
        [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)
    return verts, tris


def _subdivide(v: np.ndarray, t: np.ndarray, rounds: int = 2) -> tuple[np.ndarray, np.ndarray]:
    for _ in range(rounds):
        v_list = list(v)
        edge_mid: dict[tuple[int, int], int] = {}

        def mid(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in edge_mid:
                edge_mid[key] = len(v_list)
                v_list.append(0.5 * (v_list[i] + v_list[j]))
            return edge_mid[key]

        new_t = []
        for a, b, c in t:
            ab, bc, ca = mid(int(a), int(b)), mid(int(b), int(c)), mid(int(c), int(a))
            new_t.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]])
        v, t = np.asarray(v_list, float), np.asarray(new_t, np.int32)
    return v, t


def _test_camera(width: int = 240, height: int = 180, principal=(132.0, 84.0)) -> cam.Camera:
    # Looking along -y from (0, 0.25, 0) toward origin, head (+z) up in image (-down)
    pos = np.array([0.0, 0.25, 0.0])
    right = np.array([1.0, 0.0, 0.0])
    down = np.array([0.0, 0.0, -1.0])
    forward = np.array([0.0, -1.0, 0.0])
    axes = np.stack([right, down, forward])
    return cam.Camera(pos, axes, fov_deg=70.0, width=width, height=height, target=np.zeros(3), principal=principal)


def test_settle_window_rule_and_oscillation_guard():
    det = SettleDetector(0.001, 0.5, not_before=1.0, window_steps=4, tol=0.0005)
    pts = np.zeros((10, 3))
    # Before ramp_time: never settles even if stationary
    for k in range(1, 10):
        assert not det.update(k * 0.05, 0.0, surface=pts)
    # Oscillating with period 4 (returns to 0 every 4 steps, midpoint at +2 mm): must NOT settle
    for k in range(10, 30):
        offset = 0.002 if (k % 4) in (1, 2) else 0.0
        assert not det.update(k * 0.05, 0.0, surface=pts + offset)
    # Stationary for 5 steps after ramp: must settle
    settled = False
    for k in range(30, 36):
        settled = det.update(k * 0.05, 0.0, surface=pts)
    assert settled


def test_pca_scale_rule_invariants():
    v, t = _subdivide(*_box_mesh(), rounds=2)
    camera = _test_camera()
    dv = dc.view(camera, (v, t))
    ct_range = dc.pca_range(v)
    s1 = dc.pca_scale_for_depth(camera, dv.depth, dv.liver, ct_range, use_centred_k=True)
    # Doubling the depth map must halve sigma_pca
    s2 = dc.pca_scale_for_depth(camera, dv.depth * 2.0, dv.liver, ct_range, use_centred_k=True)
    assert np.isclose(s2, 0.5 * s1, rtol=1e-6)
    # On clean depth with zero noise, sigma_true == sigma_pca to 1e-6
    clean_ranges = dc.DepthNoiseRanges(
        profile="monocular", scale_mode="pca", backproject_centred=True,
        sigma_floor=(0.0, 0.0), sigma_100mm=(0.0, 0.0), warp_100mm=(0.0, 0.0),
        inverse_shift=(0.0, 0.0), edge_blur_px=(0.0, 0.0), mask_px=(0, 0),
        hole_fill=0.0, min_piece=0.0,
    )
    _, _, p, _ = dc.noisy_cloud(camera, dv, np.random.default_rng(0), clean_ranges, ct_range=ct_range,
                                return_depth=True)
    assert np.isclose(p["sigma_true"], p["sigma_pca"], rtol=1e-6)
    # Centred camera gives identical clouds with backproject_centred True vs False
    c_centred = camera.centred
    dv_c = dc.view(c_centred, (v, t))
    s_a, _, _ = dc.noisy_cloud(c_centred, dv_c, np.random.default_rng(7), clean_ranges, ct_range=ct_range)
    s_b, _, _ = dc.noisy_cloud(c_centred, dv_c, np.random.default_rng(7),
                               dc.DepthNoiseRanges(**{**clean_ranges.__dict__, "backproject_centred": False}),
                               ct_range=ct_range)
    assert np.allclose(s_a.vertices, s_b.vertices, atol=1e-9)


def test_compact_export_kabsch_correspondences_and_size(tmp_path: Path):
    v0, t = _subdivide(*_box_mesh(center=(0.05, -0.02, 0.10)), rounds=2)
    # Apply a known rigid motion + non-rigid bend
    ang = np.radians(12.0)
    R_rigid = np.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    t_rigid = np.array([0.012, -0.008, 0.015])
    bend = np.zeros_like(v0)
    bend[:, 1] = 0.008 * np.sin(10.0 * v0[:, 0])
    v1 = (v0 + bend) @ R_rigid.T + t_rigid

    case_rec = ce.build_case_record("s_test", v0, t)
    ce.write_case(tmp_path, case_rec)
    def_rec = ce.build_deformation_record(case_rec, 0, v1)
    ce.write_deformation(tmp_path, def_rec, {"preset": "surgery-stage1"})

    # Check 6 (MODEL_IO.md §9): Kabsch residual is minimal (re-fitting gives identity, mean d_i ~ 0)
    tri_d = case_rec.triangles[case_rec.dense_tri_id]
    b_d = case_rec.dense_bary.astype(np.float64)
    z_dense = (b_d[:, 0:1] * def_rec.z_vertices[tri_d[:, 0]]
               + b_d[:, 1:2] * def_rec.z_vertices[tri_d[:, 1]]
               + b_d[:, 2:3] * def_rec.z_vertices[tri_d[:, 2]])
    x_dense = case_rec.dense_points.astype(np.float64)
    R_res, t_res = rigid_fit(x_dense, z_dense)
    assert np.allclose(R_res, np.eye(3), atol=1e-5)
    assert np.linalg.norm(t_res) < 1e-5
    assert np.linalg.norm((z_dense - x_dense).mean(0)) < 1e-5

    # Render deformed surface and write compact sample
    camera = _test_camera().moved(v1.mean(0))
    dv = dc.view(camera, (v1, t))
    noisy, mask, noise, z_noisy = dc.noisy_cloud(camera, dv, np.random.default_rng(1),
                                                 ct_range=case_rec.ct_range, return_depth=True)
    placement = Placement(camera, "umbilicus", 0.0, np.zeros(3), np.zeros(3), 0.0)
    view = View(placement, Occluders({}, {}), dv, Surface(v1, t), dc.clean_cloud(camera, dv), noisy, mask, noise, 1,
                depth_noisy_map=z_noisy)
    sample_path, row = ce.write_sample(tmp_path, 0, case_rec, def_rec, view, seed=0, meta={"preset": "surgery-stage1"})
    assert sample_path.stat().st_size < 1024 * 1024  # < 1 MB

    s = np.load(sample_path, allow_pickle=False)
    # Check exact pose + deformation reconstruction in camera frame
    R_true, t_true = s["R_true"], s["t_true"]
    assert np.allclose(R_true.T @ R_true, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(R_true), 1.0, atol=1e-6)
    reg_verts = (def_rec.z_vertices.astype(np.float64) @ R_true.T) + t_true[None, :]
    cam_verts = camera.to_camera(v1)
    assert np.allclose(reg_verts, cam_verts, atol=1e-5)

    # Check 5 (MODEL_IO.md §9): pixel_to_surface maps within < 1 mm of clean back-projected pixel
    py, px = s["px_y"].astype(int), s["px_x"].astype(int)
    ptri = s["px_tri"]
    pb = s["px_bary"].astype(np.float64)
    w0, w1 = pb[:, 0], pb[:, 1]
    w2 = 1.0 - w0 - w1
    tri_v = reg_verts[case_rec.triangles[ptri]]
    pts_from_corr = w0[:, None] * tri_v[:, 0] + w1[:, None] * tri_v[:, 1] + w2[:, None] * tri_v[:, 2]
    rays = camera.rays()[py, px]
    pts_from_depth = rays * dv.depth[py, px, None]
    err_mm = np.linalg.norm(pts_from_corr - pts_from_depth, axis=1) * 1000.0
    assert float(np.percentile(err_mm, 99)) < 1.0

    # Check 1 (MODEL_IO.md §9): silhouette Dice >= 0.99
    cam_origin = cam.Camera(np.zeros(3), np.eye(3), camera.fov_deg, camera.width, camera.height,
                            np.array([0.0, 0.0, 1.0]), principal=camera.principal, aspect=camera.aspect,
                            field_radius=camera.field_radius)
    ids_r, _ = cam.render(cam_origin, reg_verts, case_rec.triangles)
    mask_r = (ids_r >= 0) & camera.field_mask()
    mask_c = s["mask_clean"].astype(bool)
    dice = 2.0 * (mask_r & mask_c).sum() / max(mask_r.sum() + mask_c.sum(), 1)
    assert dice >= 0.99
    assert row["sample_kb"] < 1024.0
