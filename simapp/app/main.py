"""Window entry point (`simapp-gui`). This and cli.py are the composition roots: from M2 they create the adapters
(SofaBackend, PipelineCaseProvider) and hand them to the Simulator. In M0 the window is empty: an empty bed in the
3D view, the starting convention for every case (the patient lies on their back on a bed)."""
from __future__ import annotations

import argparse
import sys

from simapp import __version__

BED_SIZE = (0.6, 2.0, 0.08)        # width (x), length (y), thickness (z), m; room frame: z up


def build_window():
    import pyvista as pv
    from PySide6 import QtWidgets
    from pyvistaqt import QtInteractor

    window = QtWidgets.QMainWindow()
    window.setWindowTitle(f"SimulationApp {__version__}")
    view = QtInteractor(window)
    window.setCentralWidget(view.interactor)
    window.statusBar().showMessage("No case loaded")
    w, length, h = BED_SIZE
    bed = pv.Box(bounds=(-w / 2, w / 2, -length / 2, length / 2, -h, 0))
    view.set_background("#f2f2ef")
    view.add_mesh(bed, color="#9aa4ad", smooth_shading=True, name="bed")
    view.add_text("No case loaded", position="upper_left", font_size=10, color="#444444")
    view.add_axes()
    view.camera_position = [(1.6, -0.4, 0.9), (0, 0, 0), (0, 0, 1)]   # surgeon's view: patient's right side, above
    view.reset_camera()                                                # same direction, zoomed to fit the scene
    window.resize(1100, 720)
    window._view = view                                                # keep a reference for tests and closing
    return window


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="simapp-gui", description="SimulationApp window")
    ap.add_argument("--close-after", type=float, help="close automatically after this many seconds (smoke test)")
    a = ap.parse_args(argv)
    from PySide6 import QtCore, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = build_window()
    window.show()
    if a.close_after:
        QtCore.QTimer.singleShot(int(a.close_after * 1000), lambda: (window._view.close(), window.close(), app.quit()))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
