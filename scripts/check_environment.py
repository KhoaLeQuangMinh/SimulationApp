"""Check that SOFA, Qt (PySide6) and VTK (PyVista) work together in one process.

    python scripts/check_environment.py [--order sofa-first|qt-first] [--steps 60] [--screenshot out.png]

Opens a small window, steps a SOFA cube hanging under gravity on a timer, draws it live with PyVista, then closes
itself and prints a report. Exit code 0 means everything worked.

SOFA is not pip-installable: it is found through SOFA_ROOT or the default install path
(simapp/engine/sofa/environment.py), the same way the app finds it.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from simapp.engine.sofa.environment import SofaNotFound, add_sofa_to_path
from simapp.engine.sofa.smoke import SIZE, HangingCube


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--order", choices=["sofa-first", "qt-first"], default="sofa-first")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--screenshot", type=Path)
    a = ap.parse_args()

    try:
        sofa_root = add_sofa_to_path()
    except SofaNotFound as e:
        print(e)
        return 1
    report = {"python": sys.version.split()[0], "order": a.order, "sofa_root": str(sofa_root)}
    if a.order == "sofa-first":
        import Sofa  # noqa: F401
        from PySide6 import QtCore, QtWidgets
    else:
        import Sofa  # noqa: F401
        from PySide6 import QtCore, QtWidgets
    import numpy as np
    import pyvista as pv
    from pyvistaqt import QtInteractor
    report.update(numpy=np.__version__, pyside6=__import__("PySide6").__version__, pyvista=pv.__version__)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = QtWidgets.QMainWindow()
    window.setWindowTitle("SimulationApp: environment check")
    view = QtInteractor(window)
    window.setCentralWidget(view.interactor)
    window.resize(640, 480)

    cube = HangingCube()
    x0 = cube.rest
    cloud = pv.PolyData(x0.copy())
    view.add_mesh(cloud, render_points_as_spheres=True, point_size=14, color="#d98b74")
    view.add_mesh(pv.Box(bounds=(0, SIZE, 0, SIZE, -0.01, SIZE)).outline(), color="grey")
    view.camera_position = "xz"
    view.reset_camera()
    window.show()

    state = {"step": 0, "sofa_s": 0.0}

    def tick():
        t = time.perf_counter()
        cube.step()
        state["sofa_s"] += time.perf_counter() - t
        cloud.points = cube.positions()                  # update in place, no new actor
        view.render()
        state["step"] += 1
        if state["step"] >= a.steps:
            timer.stop()
            if a.screenshot:
                view.screenshot(str(a.screenshot))
            x = cube.positions()
            report.update(steps=state["step"], finite=bool(np.isfinite(x).all()),
                          max_displacement_mm=round(float(np.linalg.norm(x - x0, axis=1).max() * 1000), 2),
                          sofa_ms_per_step=round(state["sofa_s"] / state["step"] * 1000, 2))
            view.close()
            window.close()
            app.quit()

    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(30)
    app.exec()

    ok = report.get("finite") and report.get("steps") == a.steps and report["max_displacement_mm"] > 0
    for k, v in report.items():
        print(f"{k:22s} {v}")
    print("RESULT", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
