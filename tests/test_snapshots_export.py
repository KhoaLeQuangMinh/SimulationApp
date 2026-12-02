"""Snapshots, comparison and export; and the window's "Compute Final" path writing the command line's files."""
from __future__ import annotations

import json
import queue
from functools import partial

import meshio
import numpy as np
import pytest

from simapp.domain.types import Quality
from simapp.engine.session import Frame, Status
from simapp.engine.state import Metric
from simapp.io.export import export_snapshot
from simapp.io.runs import RunRequest, serve_run
from simapp.io.snapshots import compare, from_frame, from_run


def frame(prepared, shift, status=Status.SETTLED):
    return Frame(status, 2.0, prepared.liver_surface.vertices + shift,
                 {"mean_displacement": Metric(0.004, "m", "Mean displacement")}, {"position.head_up": 20.0})


def test_a_snapshot_of_the_live_state_and_a_comparison(prepared):
    a = from_frame("stage 3", prepared, frame(prepared, [0.0, 0.0, -0.004]), "surgery-stage3", "right liver free")
    b = from_frame("stage 1", prepared, frame(prepared, [0.0, 0.0, -0.001]), "surgery-stage1")
    assert a.summary["preset"] == "surgery-stage3" and a.summary["settled"] is True
    assert a.summary["metrics"]["mean_displacement"]["value"] == 0.004
    assert a.summary["frame"]["centre_mm"] == pytest.approx(list(prepared.centre))
    assert a.summary["provenance"]["support_regions"]["ivc"] == "measured"
    assert a.same_mesh(b) and a.fits(prepared)
    diff, by_region = compare(a, b)
    assert diff.point_to_point and diff.mean == pytest.approx(0.003)
    assert diff.shift == pytest.approx([0, 0, -0.003]) and by_region


def test_export_writes_meshes_in_the_same_point_order(prepared, tmp_path):
    s = from_frame("stage 1", prepared, frame(prepared, [0.002, 0.0, 0.0]), "surgery-stage1")
    out = export_snapshot(s, tmp_path / "stage1")
    moved, ct = meshio.read(out / "liver.ply"), meshio.read(out / "liver_ct.ply")
    assert np.allclose(moved.points - ct.points, [0.002, 0, 0])          # point i moved from ct[i] to moved[i]
    assert np.array_equal(moved.cells_dict["triangle"], prepared.liver_surface.triangles)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["frame"]["units"] == "m" and summary["values"]["position.head_up"] == 20.0
    with np.load(out / "state.npz") as z:
        assert np.allclose(z["surface"], s.surface) and list(z["class_names"]) == list(prepared.labels.names)


def close(a, b) -> bool:
    """Equal, with numbers equal to 1e-9 (two SOFA runs can differ in the last binary digits)."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return a == pytest.approx(b, rel=1e-9, abs=1e-15)
    return a == b


def test_compute_final_writes_what_the_command_line_writes(phantom, provider, tmp_path):
    """M6: the window's background run and `simapp run` give the same files (apart from timings). The path is the
    same at both quality levels; Interactive keeps the test quick."""
    from simapp.app.main import make_simulator
    from simapp.cli import main
    case_dir, cache = phantom / "phantom", provider.pipeline.cache.root
    args = ["run", str(case_dir), "--preset", "tilt-pins", "--quality", "interactive", "--set", "solver.max_time=0.2",
            "--cache", str(cache), "--out", str(tmp_path / "cli")]
    assert main(args) == 0
    events = queue.Queue()
    serve_run(partial(make_simulator, cache), RunRequest(case_dir, Quality.INTERACTIVE, "tilt-pins",
                                                         {"solver.max_time": 0.2}), tmp_path / "window", events)
    seen = []
    while not events.empty():
        seen.append(events.get())
    assert seen[-1][0] == "done", seen[-1]
    assert any(k == "phase" and "reference 'supine-check-pins'" in v for k, v in seen)
    assert any(k == "progress" and v > 0.9 for k, v in seen)
    window = from_run(seen[-1][1])
    cli = from_run(next(p for p in (tmp_path / "cli").iterdir() if p.is_dir() and not p.name.startswith(".")))
    for key in ("preset", "case", "quality", "values", "time", "settled", "metrics", "vs_reference", "frame"):
        assert close(window.summary[key], cli.summary[key]), key
    assert np.allclose(window.surface, cli.surface, rtol=0, atol=1e-12)
    assert np.array_equal(window.triangles, cli.triangles)
    exported = export_snapshot(window, tmp_path / "export")
    assert json.loads((exported / "summary.json").read_text()) == window.summary
    assert (exported / "frames.npz").read_bytes() == (window.run_folder / "frames.npz").read_bytes()
