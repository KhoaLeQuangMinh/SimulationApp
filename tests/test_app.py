"""The window opens with an empty bed (needs a display)."""


def test_window_opens(qtbot):
    from simapp.app.main import build_window
    window = build_window()
    qtbot.addWidget(window)
    window.show()
    assert window.windowTitle().startswith("SimulationApp")
    assert "bed" in window._view.actors
    window._view.close()
