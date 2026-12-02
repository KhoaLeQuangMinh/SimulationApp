"""Window entry point (`simapp-gui`). This and cli.py are the composition roots: they create the adapters
(PipelineCaseProvider, SofaBackend) and hand them to the parts that use them through ports.

    simapp-gui [CASE_DIR] [--quality interactive|final] [--cache DIR] [--out DIR]

The physics runs in its own process (engine/session.py: serve), and "Compute Final" in another (io/runs.py:
serve_run, the command line's run); make_simulator builds the Simulator in each.
"""
from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

from simapp.domain.types import Quality


def make_simulator(cache: Path):
    """The physics process's Simulator: SOFA, cases from the preparation cache, the standard modules."""
    from simapp.case.provider import PipelineCaseProvider
    from simapp.engine.modules.registry import default_modules
    from simapp.engine.simulator import Simulator
    from simapp.engine.sofa.backend import SofaBackend
    return Simulator(SofaBackend(), PipelineCaseProvider(cache.parent, cache), default_modules())


def build_window(cache: Path = Path("cache"), runs: Path = Path("runs"), off_screen: bool = False):
    from simapp.app.final_job import FinalJob
    from simapp.app.main_window import MainWindow
    from simapp.app.sim_client import SimulationClient
    from simapp.case.provider import PipelineCaseProvider
    from simapp.engine.modules.registry import default_modules
    cache, runs = Path(cache).resolve(), Path(runs).resolve()
    make = partial(make_simulator, cache)
    return MainWindow(lambda data_root: PipelineCaseProvider(data_root, cache), default_modules(),
                      SimulationClient(make), FinalJob(make, runs), runs, off_screen=off_screen)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="simapp-gui", description="SimulationApp window")
    ap.add_argument("case_dir", nargs="?", type=Path)
    ap.add_argument("--quality", choices=[q.value for q in Quality], default=Quality.INTERACTIVE.value)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("runs"), help="where Final runs and exports go")
    ap.add_argument("--close-after", type=float, help="close automatically after this many seconds (smoke test)")
    a = ap.parse_args(argv)
    from PySide6 import QtCore, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = build_window(a.cache, a.out)
    window.show()
    if a.case_dir:
        window.open_case(a.case_dir, Quality(a.quality))
    if a.close_after:
        QtCore.QTimer.singleShot(int(a.close_after * 1000), window.close)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
