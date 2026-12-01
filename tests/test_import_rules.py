"""The dependency rule (docs/PLAN.md, section 3): imports point inward only.

Checked on the source code, without importing anything."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / "simapp"
OUTSIDE_LIBS = ("Sofa", "SofaRuntime", "PySide6", "pyvista", "pyvistaqt", "vtk", "nibabel", "gmsh", "meshio", "skimage")


def imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def files(sub: str, exclude: str | None = None) -> list[Path]:
    fs = sorted((PKG / sub).rglob("*.py"))
    return [f for f in fs if not (exclude and (PKG / exclude) in f.parents)]


def offending(fs: list[Path], allowed_simapp: tuple[str, ...], forbid_libs: tuple[str, ...]) -> list[str]:
    bad = []
    for f in fs:
        for m in imports(f):
            top = m.split(".")[0]
            if m.startswith("simapp.") and not m.startswith(allowed_simapp):
                bad.append(f"{f.relative_to(PKG)} imports {m}")
            if top in forbid_libs:
                bad.append(f"{f.relative_to(PKG)} imports {m}")
    return bad


@pytest.mark.parametrize("layer, allowed, forbid, exclude", [
    ("domain", ("simapp.domain",), OUTSIDE_LIBS, None),
    ("ports", ("simapp.domain", "simapp.ports"), OUTSIDE_LIBS, None),
    ("engine", ("simapp.domain", "simapp.ports", "simapp.engine"), OUTSIDE_LIBS, "engine/sofa"),
    ("case", ("simapp.domain", "simapp.ports", "simapp.case"), ("Sofa", "SofaRuntime", "PySide6", "pyvistaqt"), None),
    ("engine/sofa", ("simapp.domain", "simapp.ports", "simapp.engine.sofa"), ("PySide6", "pyvista", "pyvistaqt"), None),
    ("io", ("simapp.domain", "simapp.ports", "simapp.engine", "simapp.io"), ("Sofa", "PySide6", "pyvistaqt"), None),
])
def test_layer_imports_point_inward(layer, allowed, forbid, exclude):
    assert offending(files(layer, exclude), allowed, forbid) == []


def test_engine_never_imports_its_adapters():
    bad = [f"{f.relative_to(PKG)} imports {m}" for f in files("engine", "engine/sofa") for m in imports(f)
           if m.startswith(("simapp.case", "simapp.engine.sofa", "simapp.app"))]
    assert bad == []


def test_nothing_imports_the_app_except_itself():
    bad = [f"{f.relative_to(PKG)} imports {m}" for f in PKG.rglob("*.py") if PKG / "app" not in f.parents
           for m in imports(f) if m.startswith("simapp.app")]
    assert bad == []


def test_only_the_window_composition_root_creates_adapters():
    """In the app, only main.py may import the adapters (case preparation, SOFA); the rest uses the ports."""
    bad = [f"{f.relative_to(PKG)} imports {m}" for f in files("app") if f.name != "main.py" for m in imports(f)
           if m.startswith(("simapp.case", "simapp.engine.sofa"))]
    assert bad == []
