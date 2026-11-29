"""Compare SimulationApp's case preparation with the old scripts' outputs (registration-coding/scene, out/sim/<case>).

    python scripts/compare_with_scene.py ../registration-coding/dataset/totalsegmentator/s0050 \
        --old ../registration-coding/out/sim/s0050 [--cache cache]

Milestone M1 is done when every row passes. Mesh simplification changed from open3d to VTK, so meshes are compared by
surface distance and counts within tolerances, not exactly. The old outputs stay local (patient-derived data).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import meshio
import nibabel as nib
import numpy as np

from simapp.case.anatomy_names import CONTACT_NAMES
from simapp.case.loader import fingerprint
from simapp.case.provider import PipelineCaseProvider
from simapp.domain.geometry import vertex_areas
from simapp.domain.types import CaseRef, Quality

# Printed by registration-coding/scene/ct_scene.py for s0050 (abdominal-cavity summary and contact shares, %)
OLD_VOLUMES_ML = {"subcutaneous fat": 8229, "body wall": 12330, "abdominal cavity": 8791}
OLD_CONTACT_PCT = {"bare area (IVC)": 4.4, "hilum (portal vein)": 4.5, "diaphragm": 26.1,
                   "body wall (front / side)": 26.5, "gallbladder bed": 3.3, "stomach": 6.0, "duodenum / pancreas": 1.4,
                   "right kidney / adrenal": 5.1, "colon": 3.0, "free surface": 19.6}


def surface_distance(av: np.ndarray, af: np.ndarray, bv: np.ndarray, bf: np.ndarray) -> tuple[float, float]:
    """Mean and 99th-percentile point-to-surface distance, both directions (same units as the input). Point-to-
    surface, not vertex-to-vertex: two triangulations of one surface have vertices up to half an edge apart."""
    import pyvista as pv

    def poly(v, f):
        return pv.PolyData(v, np.hstack([np.full((len(f), 1), 3), f]).ravel())

    a, b = poly(av, af), poly(bv, bf)
    d = np.r_[np.abs(a.compute_implicit_distance(b)["implicit_distance"]),
              np.abs(b.compute_implicit_distance(a)["implicit_distance"])]
    return float(d.mean()), float(np.percentile(d, 99))


def tet_volume_ml(nodes_m: np.ndarray, tets: np.ndarray) -> float:
    a, b, c, d = (nodes_m[tets[:, i]] for i in range(4))
    return float(np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))).sum() / 6 * 1e6)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case_dir", type=Path)
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    a = ap.parse_args()
    case_dir = a.case_dir.resolve()
    provider = PipelineCaseProvider(case_dir.parent, a.cache)
    ref = CaseRef(case_dir.name, case_dir)
    case = provider.prepare(ref, Quality.FINAL, {})
    values = provider.complete({})
    keys = provider.pipeline.keys(fingerprint(case_dir), Quality.FINAL, values)
    layers = provider.pipeline.run(ref.name, lambda: None, keys, Quality.FINAL, values, ["wall", "abdomen"])
    voxel_ml = float(np.prod(nib.load(case_dir / "ct.nii.gz").header.get_zooms()[:3]) / 1000)

    old = a.old
    meta = json.loads((old / "meta.json").read_text())
    old_centre = np.array(meta["centre_mm"])
    new_centre = case.centre
    rows = []

    def row(name, old_v, new_v, ok, unit=""):
        rows.append((name, old_v, new_v, unit, ok))

    # Liver mesh
    msh = meshio.read(old / "liver_volume.msh")
    old_tets = np.concatenate([c.data for c in msh.cells if c.type == "tetra"])
    lv = case.liver_volume
    row("tetrahedra", len(old_tets), len(lv.tetrahedra), abs(len(lv.tetrahedra) / len(old_tets) - 1) <= 0.15)
    row("tetra nodes", meta["nodes"], len(lv.nodes), abs(len(lv.nodes) / meta["nodes"] - 1) <= 0.15)
    ov, nv = tet_volume_ml(msh.points, old_tets), tet_volume_ml(lv.nodes, lv.tetrahedra)
    row("liver volume (tetra mesh)", round(ov), round(nv), abs(nv / ov - 1) <= 0.02, "ml")
    ols = meshio.read(old / "liver_surface.stl")
    mean, p99 = surface_distance(ols.points * 1000 + old_centre, ols.cells_dict["triangle"],
                                 case.liver_surface.vertices * 1000 + new_centre, case.liver_surface.triangles)
    row("liver surface distance mean / p99", "-", f"{mean:.2f} / {p99:.2f}", mean <= 0.5 and p99 <= 2.0, "mm")
    row("liver-centred origin moved by", "-", f"{np.linalg.norm(new_centre - old_centre):.1f}", True, "mm")

    # Collision boundary
    ob = meshio.read(old / "container.stl")
    mean, p99 = surface_distance(ob.points * 1000 + old_centre, ob.cells_dict["triangle"],
                                 case.container.vertices * 1000 + new_centre, case.container.triangles)
    row("collision boundary distance mean / p99", "-", f"{mean:.2f} / {p99:.2f}", mean <= 0.5 and p99 <= 2.0, "mm")

    # Derived layers (same algorithm: should match closely)
    w, abd = layers["wall"], layers["abdomen"]["abdomen"]
    for name, mask in (("subcutaneous fat", w.subcutaneous_fat), ("body wall", w.wall), ("abdominal cavity", abd)):
        new_ml = float(mask.sum() * voxel_ml)
        row(f"{name} volume", OLD_VOLUMES_ML[name], round(new_ml), abs(new_ml / OLD_VOLUMES_ML[name] - 1) <= 0.01,
            "ml")

    # Surface contact shares (area-weighted)
    area = vertex_areas(case.liver_surface.vertices, case.liver_surface.triangles)
    for k, name in enumerate(CONTACT_NAMES):
        pct = 100 * area[case.labels.classes == k].sum() / area.sum()
        row(f"contact: {name}", OLD_CONTACT_PCT[name], round(pct, 1), abs(pct - OLD_CONTACT_PCT[name]) <= 3.0, "%")

    # Support regions (areas) against the old attachments
    att = np.load(old / "attachments.npz")
    regions = {r.name: r for r in case.support_regions.regions}
    summary = provider.pipeline.run(ref.name, lambda: None, keys, Quality.FINAL, values, ["regions"])["regions"][
        "summary"]
    for name in ("ivc", "bare_area", "right_triangular", "left_triangular", "hepatoduodenal", "stomach", "kidney_fat"):
        old_cm2 = float(att[f"{name}_area_m2"]) * 1e4
        new_cm2 = summary[name]["area_cm2"]
        row(f"region area: {name}", round(old_cm2, 1), new_cm2, abs(new_cm2 / old_cm2 - 1) <= 0.15, "cm2")
    row("IVC region vertices (old pins: nodes)", meta["pins"], summary["ivc"]["vertices"],
        abs(summary["ivc"]["vertices"] / meta["pins"] - 1) <= 0.35)
    row("regions present", "-", ", ".join(regions), len(regions) == 8)

    # Surroundings
    row("contents density", round(meta["fluid_density"], 1), round(case.contents_density, 1),
        abs(case.contents_density / meta["fluid_density"] - 1) <= 0.01, "kg/m3")
    gas_ml = len(case.gas_points) * case.gas_point_volume * 1e6
    row("gas points volume", round(meta["mobile_contents_ml"]), round(gas_ml),
        abs(gas_ml / meta["mobile_contents_ml"] - 1) <= 0.05, "ml")

    # Landmarks
    gas = json.loads((old / "gas" / "gas.json").read_text())
    old_port = np.array(gas["port_m"]) * 1000 + old_centre
    new_port = case.landmarks["umbilicus"] * 1000 + new_centre
    d = float(np.linalg.norm(new_port - old_port))
    row("umbilicus moved by", "-", f"{d:.1f}", d <= 3.0, "mm")
    # The old bed level was taken at voxel column 0 of a CT grid rotated 2.8 degrees (s0050), i.e. at the scan's
    # corner; the new one is the body's back-most point in world coordinates. Checked against the body directly.
    old_bed_y = meta["bed_y_m"] * 1000 + old_centre[1]
    new_bed_y = case.landmarks["bed"][1] * 1000 + new_centre[1]
    img = nib.as_closest_canonical(nib.load(case_dir / "ct.nii.gz"))
    from simapp.case.derived.body import body_mask
    body = body_mask(np.asarray(img.dataobj).astype(np.float32))
    back = float((np.argwhere(body) @ img.affine[:3, :3].T + img.affine[:3, 3])[:, 1].min())
    row("bed level (old: scan corner; new: back of the body)", round(old_bed_y, 1), round(new_bed_y, 1),
        abs(new_bed_y - back) <= 0.01, "mm (world y)")

    width = max(len(r[0]) for r in rows)
    print(f"{'quantity':{width}s}  {'old':>12s}  {'new':>18s}  unit          ok")
    for name, o, n, unit, ok in rows:
        print(f"{name:{width}s}  {str(o):>12s}  {str(n):>18s}  {unit:12s}  {'✓' if ok else '✗ FAIL'}")
    failed = [r[0] for r in rows if not r[4]]
    print("\nRESULT", "OK" if not failed else f"FAILED: {', '.join(failed)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
