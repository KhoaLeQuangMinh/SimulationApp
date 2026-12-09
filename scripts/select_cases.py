"""Pick the TotalSegmentator cases the simulation can use (plan_synth_to_real 4.3) and record why every other case
is left out. Reads only the masks it needs, in parallel. Usage:

    python scripts/select_cases.py <TotalSegmentator folder> <out.csv> [--workers 12]

A case is kept when:
- the liver is complete (no liver voxel on the scan's border) and 0.9-3.0 L;
- the liver mask is one main piece (the largest piece holds >= 95% of it);
- the structures the preparation needs are there: right lung base (diaphragm), right kidney, IVC, portal vein,
  lower right ribs (8-12, any), L3 and L4 (umbilicus);
- slices are <= 3 mm thick.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

NEEDED = {"right lung base": ["lung_lower_lobe_right"], "right kidney": ["kidney_right"],
          "IVC": ["inferior_vena_cava"], "portal vein": ["portal_vein_and_splenic_vein"],
          "lower right ribs": [f"rib_right_{i}" for i in range(8, 13)], "L3": ["vertebrae_L3"], "L4": ["vertebrae_L4"]}
MIN_VOXELS = 50
VOLUME_L = (0.9, 3.0)
MAX_SLICE_MM = 3.0
MAIN_PIECE = 0.95


def mask(folder: Path, name: str) -> np.ndarray | None:
    f = folder / "segmentations" / f"{name}.nii.gz"
    if not f.exists():
        return None
    return np.asanyarray(nib.load(f).dataobj) > 0


def check(folder: Path) -> dict:
    row = {"case": folder.name}
    reasons = []
    try:
        ct = nib.load(folder / "ct.nii.gz")
        zooms = np.asarray(ct.header.get_zooms()[:3], float)
        row["shape"] = "x".join(map(str, ct.shape[:3]))
        row["slice_mm"] = round(float(zooms.max()), 2)
        if zooms.max() > MAX_SLICE_MM:
            reasons.append(f"slices {zooms.max():.1f} mm")
        liver = mask(folder, "liver")
        if liver is None or liver.sum() == 0:
            reasons.append("no liver")
        else:
            vol_l = float(liver.sum() * zooms.prod() / 1e6)
            row["liver_L"] = round(vol_l, 3)
            border = np.zeros_like(liver)
            border[[0, -1], :, :] = border[:, [0, -1], :] = border[:, :, [0, -1]] = True
            row["liver_on_border_vox"] = int((liver & border).sum())
            if row["liver_on_border_vox"]:
                reasons.append("liver cut by the scan")
            if not VOLUME_L[0] <= vol_l <= VOLUME_L[1]:
                reasons.append(f"liver {vol_l:.2f} L")
            lab, n = ndimage.label(liver)
            sizes = np.bincount(lab.ravel())[1:]
            row["liver_main_piece"] = round(float(sizes.max() / sizes.sum()), 4)
            if sizes.max() / sizes.sum() < MAIN_PIECE:
                reasons.append(f"liver in pieces ({row['liver_main_piece']:.2f})")
        for what, names in NEEDED.items():
            n_vox = sum(int(m.sum()) for m in (mask(folder, x) for x in names) if m is not None)
            row[f"vox_{what.replace(' ', '_')}"] = n_vox
            if n_vox < MIN_VOXELS:
                reasons.append(f"no {what}")
    except Exception as e:  # noqa: BLE001  - a broken file is a reason too
        reasons.append(f"error: {type(e).__name__}: {e}")
    row["keep"] = int(not reasons)
    row["reasons"] = "; ".join(reasons)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    folders = sorted(p for p in a.root.iterdir() if (p / "ct.nii.gz").exists())
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, row in enumerate(ex.map(check, folders, chunksize=4)):
            rows.append(row)
            if (k + 1) % 50 == 0:
                print(f"{k + 1}/{len(folders)}", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    kept = sum(r["keep"] for r in rows)
    print(f"{kept} of {len(rows)} cases kept -> {a.out}")
    from collections import Counter
    def kind(reason: str) -> str:
        if reason.startswith("slices"):
            return "slices thicker than 3 mm"
        if reason.startswith("liver") and reason.endswith(" L"):
            return "liver volume outside 0.9-3.0 L"
        return reason.split(" (")[0].split(":")[0]
    c = Counter(kind(x) for r in rows for x in filter(None, r["reasons"].split("; ")))
    for reason, n in c.most_common():
        print(f"  {n:5d}  {reason}")

if __name__ == "__main__":
    main()
