"""Load a TotalSegmentator case (ct.nii.gz + segmentations/<structure>.nii.gz) into the standard patient frame.

Every loader, for any dataset, must produce a CaseVolume in the standard frame: voxel axes ordered so that world
x increases toward the patient's right, y toward the front, z toward the head (RAS), in millimetres. nibabel's
`as_closest_canonical` reorders the axes to that orientation, so the rest of preparation can rely on it.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np


class CaseFormatError(ValueError):
    pass


class CaseVolume:
    """The CT and its masks, in the standard patient frame. Masks load lazily; derived masks ("@wall", ...) are
    registered by preparation steps."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        ct_file = self.folder / "ct.nii.gz"
        if not ct_file.exists():
            raise CaseFormatError(f"{ct_file} not found (expected a TotalSegmentator case folder)")
        img = nib.as_closest_canonical(nib.load(ct_file))
        self.affine = img.affine
        self.spacing = np.array(img.header.get_zooms()[:3], float)
        self.ct = np.asarray(img.dataobj).astype(np.float32)
        self.shape = self.ct.shape
        self._masks: dict[str, np.ndarray] = {}
        self.derived: dict[str, np.ndarray] = {}

    @property
    def name(self) -> str:
        return self.folder.name

    def available(self) -> list[str]:
        return sorted(p.name.removesuffix(".nii.gz") for p in (self.folder / "segmentations").glob("*.nii.gz"))

    def has(self, name: str) -> bool:
        if name.startswith("@"):
            return name in self.derived
        return (self.folder / "segmentations" / f"{name}.nii.gz").exists()

    def mask(self, name: str) -> np.ndarray:
        if name.startswith("@"):
            return self.derived[name]
        if name not in self._masks:
            f = self.folder / "segmentations" / f"{name}.nii.gz"
            if f.exists():
                m = np.asarray(nib.as_closest_canonical(nib.load(f)).dataobj) > 0
            else:
                m = np.zeros(self.shape, bool)
            self._masks[name] = m
        return self._masks[name]

    def union(self, names) -> np.ndarray:
        out = np.zeros(self.shape, bool)
        for n in names:
            out |= self.mask(n)
        return out

    def to_world(self, ijk: np.ndarray) -> np.ndarray:
        """Voxel indices (n, 3) -> world millimetres."""
        return np.asarray(ijk, float) @ self.affine[:3, :3].T + self.affine[:3, 3]

    def to_voxel(self, xyz_mm: np.ndarray) -> np.ndarray:
        """World millimetres (n, 3) -> nearest voxel indices, clipped to the volume."""
        ijk = np.linalg.solve(self.affine[:3, :3], (np.asarray(xyz_mm, float) - self.affine[:3, 3]).T).T
        return np.clip(np.round(ijk).astype(int), 0, np.array(self.shape) - 1)

    def voxel_ml(self) -> float:
        return float(self.spacing.prod() / 1000.0)


def fingerprint(folder: Path) -> str:
    """Identity of a case's input files (names, sizes, modification times), for cache keys."""
    folder = Path(folder)
    h = hashlib.sha1()
    for f in sorted([folder / "ct.nii.gz", *(folder / "segmentations").glob("*.nii.gz")]):
        if f.exists():
            st = f.stat()
            h.update(f"{f.name}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]
