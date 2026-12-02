"""Export a snapshot to a folder (docs/PLAN.md, section 4): what training data and other tools need.

    summary.json   settings, measurements, provenance and the coordinate frame (the command line's format)
    liver.ply      the liver surface in this state           (metres, patient frame, liver-centred)
    liver_ct.ply   the same surface at its CT shape           (same vertex order: point i moved from here to there)
    state.npz      surface, rest, triangles, what each point touches
    frames.npz     every frame of the run (snapshots from a saved run only, copied unchanged)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import meshio
import numpy as np

from simapp.io.snapshots import Snapshot


def write_ply(path: Path, vertices: np.ndarray, triangles: np.ndarray) -> None:
    meshio.write(path, meshio.Mesh(np.asarray(vertices, float), [("triangle", np.asarray(triangles))]),
                 file_format="ply", binary=True)


def export_snapshot(s: Snapshot, folder: Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(s.summary, indent=1, default=str))
    write_ply(folder / "liver.ply", s.surface, s.triangles)
    write_ply(folder / "liver_ct.ply", s.rest, s.triangles)
    np.savez_compressed(folder / "state.npz", surface=s.surface, rest=s.rest, triangles=s.triangles,
                        classes=s.classes, class_names=np.array(s.class_names))
    if s.run_folder is not None and (s.run_folder / "frames.npz").exists():
        shutil.copy2(s.run_folder / "frames.npz", folder / "frames.npz")
    return folder
