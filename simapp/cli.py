"""Command line (`simapp`). The second composition root, next to app/main.py.

M0 commands:
    simapp version
    simapp check-sofa [--steps 60]      step a small SOFA cube without a window and report

Later (docs/PLAN.md, section 11): prepare, run, report, presets.
"""
from __future__ import annotations

import argparse
import sys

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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="simapp", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("version")
    c = sub.add_parser("check-sofa", help="step a small SOFA cube without a window")
    c.add_argument("--steps", type=int, default=60)
    a = ap.parse_args(argv)
    if a.command == "version":
        print(__version__)
        return 0
    return _check_sofa(a.steps)


if __name__ == "__main__":
    sys.exit(main())
