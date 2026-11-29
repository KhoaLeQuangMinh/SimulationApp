"""Command line (`simapp`). The second composition root, next to app/main.py.

Commands:
    simapp version
    simapp check-sofa [--steps 60]                       step a small SOFA cube without a window and report
    simapp prepare <case_dir> [--quality final|interactive] [--cache DIR]
                                                         prepare a case (cached) and print a summary

Later (docs/PLAN.md, section 11): run, report, presets.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from simapp import __version__


def _check_sofa(steps: int) -> int:
    from simapp.engine.sofa.environment import SofaNotFound, sofa_root
    from simapp.engine.sofa.smoke import run
    try:
        r = run(steps)
    except SofaNotFound as e:
        print(e)
        return 1
    print(f"SOFA at {sofa_root()}: {r.steps} steps, finite={r.finite}, "
          f"max displacement {r.max_displacement_mm:.2f} mm, {r.ms_per_step:.2f} ms/step")
    print("RESULT", "OK" if r.ok else "FAILED")
    return 0 if r.ok else 1


def _prepare(case_dir: Path, quality: str, cache: Path) -> int:
    import time

    import numpy as np

    from simapp.case.provider import PipelineCaseProvider
    from simapp.domain.types import CaseRef, Quality
    case_dir = case_dir.resolve()
    provider = PipelineCaseProvider(case_dir.parent, cache)
    ref, q = CaseRef(case_dir.name, case_dir), Quality(quality)
    t = time.time()
    case = provider.prepare(ref, q, {}, lambda step, f: print(f"  {step:15s} {f:4.0%}", flush=True))
    lv = case.liver_volume
    a, b, c, d = (lv.nodes[lv.tetrahedra[:, i]] for i in range(4))
    volume_ml = np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))).sum() / 6 * 1e6
    print(f"{ref.name} ({q.value}) prepared in {time.time() - t:.0f} s")
    print(f"  liver: {volume_ml:.0f} ml, {len(lv.tetrahedra)} tetrahedra, {len(lv.nodes)} nodes, "
          f"{len(case.liver_surface.triangles)} surface triangles")
    print(f"  support regions: {', '.join(case.support_regions.names())}")
    print(f"  contents density {case.contents_density:.1f} kg/m3; collision boundary "
          f"{len(case.container.triangles)} triangles; {len(case.anatomy)} anatomy meshes")
    print(f"  landmarks: {', '.join(case.landmarks)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="simapp", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("version")
    c = sub.add_parser("check-sofa", help="step a small SOFA cube without a window")
    c.add_argument("--steps", type=int, default=60)
    pr = sub.add_parser("prepare", help="prepare a case (cached) and print a summary")
    pr.add_argument("case_dir", type=Path)
    pr.add_argument("--quality", choices=["final", "interactive"], default="final")
    pr.add_argument("--cache", type=Path, default=Path("cache"))
    a = ap.parse_args(argv)
    if a.command == "version":
        print(__version__)
        return 0
    if a.command == "prepare":
        return _prepare(a.case_dir, a.quality, a.cache)
    return _check_sofa(a.steps)


if __name__ == "__main__":
    sys.exit(main())
