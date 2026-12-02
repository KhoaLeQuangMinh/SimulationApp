"""Snapshots: liver states kept to look at again, compare or export (docs/PLAN.md, sections 7.4 and 9).

A snapshot is self-contained: its own surface triangles, the CT shape at its quality level and what each point touches,
plus the same summary a command-line run writes. So a Final result can be shown and compared while the window runs at
Interactive, and exporting it gives the command line's files.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from simapp.domain.metrics import ShapeDifference, region_means, shape_difference
from simapp.domain.types import PreparedCase, Quality
from simapp.engine.session import Frame, Status
from simapp.io.runs import load_run, summary_of


@dataclass
class Snapshot:
    label: str
    surface: np.ndarray                 # (k, 3) m, patient frame
    rest: np.ndarray                    # (k, 3) the CT shape at this quality level
    triangles: np.ndarray               # (m, 3)
    classes: np.ndarray                 # (k,) what each point touches on the CT
    class_names: tuple[str, ...]
    summary: dict                       # summary.json, in the command line's format
    run_folder: Path | None = None      # a saved run (e.g. "Compute Final"): frames.npz has every frame
    nodes_rest: np.ndarray | None = None    # the tetrahedral mesh at the CT shape and now: how the whole volume
    nodes_moved: np.ndarray | None = None   # moved, so any point inside can be carried along (training export)
    tetrahedra: np.ndarray | None = None

    @property
    def quality(self) -> Quality:
        return Quality(self.summary["quality"])

    @property
    def case(self) -> str:
        return self.summary["case"]

    def same_mesh(self, other: Snapshot) -> bool:
        return (self.case == other.case and self.quality is other.quality
                and np.array_equal(self.triangles, other.triangles))

    def fits(self, case: PreparedCase) -> bool:
        """True if it is on this case's mesh (so it can be a reference for the live simulation)."""
        return (self.case == case.ref.name and self.quality is case.quality
                and np.array_equal(self.triangles, case.liver_surface.triangles))


def from_frame(label: str, case: PreparedCase, frame: Frame, preset: str, description: str = "") -> Snapshot:
    """The live simulation, as it is now."""
    surface = case.liver_surface.vertices if frame.surface_positions is None else frame.surface_positions
    summary = summary_of(case, preset, description, dict(frame.values), frame.time, frame.status is Status.SETTLED,
                         frame.metrics, f"window snapshot ({frame.status.value})")
    moved = None if frame.volume_positions is None else np.array(frame.volume_positions, float)
    return Snapshot(label, np.array(surface, float), np.array(case.liver_surface.vertices, float),
                    np.array(case.liver_surface.triangles), np.array(case.labels.classes), tuple(case.labels.names),
                    summary, None, np.array(case.liver_volume.nodes, float), moved,
                    np.array(case.liver_volume.tetrahedra))


def from_run(folder: Path, label: str | None = None) -> Snapshot:
    """The end of a saved run (command line or "Compute Final")."""
    summary, a = load_run(folder)
    label = label or f"{summary['quality'].capitalize()}: {summary['preset']}"
    volume = (a["nodes_rest"], a["nodes_final"], a["tetrahedra"]) if "nodes_final" in a else (None, None, None)
    return Snapshot(label, a["frames"][-1], a["rest"], a["triangles"], a["classes"],
                    tuple(str(n) for n in a["class_names"]), summary, Path(folder), *volume)


def compare(a: Snapshot, b: Snapshot) -> tuple[ShapeDifference, dict[str, float]]:
    """How far a is from b at each point of a, and its mean by part of the surface."""
    d = shape_difference(a.surface, b.surface, b.triangles, a.same_mesh(b))
    return d, region_means(d.per_point, a.classes, a.class_names)


class SnapshotStore:
    """The snapshots of this session, in the order they were taken."""

    def __init__(self):
        self.items: list[Snapshot] = []

    def add(self, s: Snapshot) -> int:
        self.items.append(s)
        return len(self.items) - 1

    def remove(self, index: int) -> Snapshot:
        return self.items.pop(index)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Snapshot:
        return self.items[index]
