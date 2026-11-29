"""Save a simulation run: the settings, versions and measurements (summary.json) and the surface frames (frames.npz).
Runs go under runs/, which is git-ignored (patient-derived)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from simapp import __version__
from simapp.domain.types import PreparedCase
from simapp.engine.simulator import RunResult
from simapp.engine.state import SimState


def _versions() -> dict[str, str]:
    import scipy
    out = {"simapp": __version__, "numpy": np.__version__, "scipy": scipy.__version__}
    try:
        import vtk
        out["vtk"] = vtk.vtkVersion.GetVTKVersion()
    except ImportError:
        pass
    return out


def save_run(root: Path, name: str, case: PreparedCase, values: dict, result: RunResult, state: SimState,
             wall_time: float) -> Path:
    folder = Path(root) / f"{time.strftime('%Y%m%d-%H%M%S')}_{case.ref.name}_{case.quality.value}_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "frames.npz", times=np.array(result.times), frames=np.array(result.frames),
                        max_displacement=np.array(result.max_displacement), rest=result.frames[0])
    summary = {"preset": name, "case": case.ref.name, "quality": case.quality.value, "values": values,
               "time": state.time, "settled": result.settled, "wall_time_s": round(wall_time, 1),
               "metrics": {k: {"value": m.value, "unit": m.unit, "label": m.label} for k, m in state.metrics.items()},
               "versions": _versions()}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return folder
