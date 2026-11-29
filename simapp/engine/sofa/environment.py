"""Find SOFA and make its Python bindings importable. SOFA is not on PyPI: it is a separate install, found through
the SOFA_ROOT environment variable or the default path below. Only code under simapp/engine/sofa may import Sofa."""
from __future__ import annotations

import os
import sys
from pathlib import Path

DEFAULT_SOFA_ROOT = Path.home() / "Downloads" / "SOFA_v26.06.00_MacOS"


class SofaNotFound(RuntimeError):
    pass


def sofa_root() -> Path:
    return Path(os.environ.get("SOFA_ROOT", DEFAULT_SOFA_ROOT))


def add_sofa_to_path() -> Path:
    """Add SOFA's plugin Python packages to sys.path; return SOFA_ROOT. Raises SofaNotFound with a clear message."""
    root = sofa_root()
    if not root.exists():
        raise SofaNotFound(f"SOFA not found at {root}. Install SOFA v26.06 and set SOFA_ROOT to its folder.")
    os.environ["SOFA_ROOT"] = str(root)
    sites = sorted(root.glob("plugins/*/lib/python3/site-packages"))
    if not sites:
        raise SofaNotFound(f"No SOFA Python packages under {root}/plugins (is SofaPython3 included?).")
    for site in sites:
        if str(site) not in sys.path:
            sys.path.insert(0, str(site))
    return root
