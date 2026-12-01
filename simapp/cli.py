"""Command line (`simapp`). The second composition root, next to app/main.py.

Commands:
    simapp version
    simapp check-sofa [--steps 60]                       step a small SOFA cube without a window and report
    simapp prepare <case_dir> [--quality final|interactive] [--cache DIR]
                                                         prepare a case (cached) and print a summary
    simapp presets                                       list the named scenarios
    simapp run <case_dir> --preset NAME [--quality ...] [--set key=value ...] [--out runs]
                                                         simulate a preset and save the run

Later (docs/PLAN.md, section 11): report.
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


def _parse_value(text: str):
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def _run(case_dir: Path, preset: str, quality: str, sets: list[str], cache: Path, out: Path) -> int:
    import time

    from simapp.case.provider import PipelineCaseProvider
    from simapp.domain.types import CaseRef, Quality
    from simapp.engine.modules.registry import default_modules
    from simapp.engine.presets import PRESETS
    from simapp.engine.scenario import ScenarioRunner
    from simapp.engine.simulator import InvalidScenario, Simulator, Unstable
    from simapp.engine.sofa.backend import SofaBackend
    from simapp.io.runs import FileReferenceStore, save_run

    if preset not in PRESETS:
        print(f"unknown preset '{preset}'; see `simapp presets`")
        return 2
    overrides = {}
    for item in sets:
        key, _, text = item.partition("=")
        overrides[key] = _parse_value(text)
    case_dir = case_dir.resolve()
    sim = Simulator(SofaBackend(), PipelineCaseProvider(case_dir.parent, cache), default_modules())
    unknown = {k for k in overrides if k not in sim.defaults() and not k.startswith("support.")}
    if unknown:
        print(f"unknown settings: {', '.join(sorted(unknown))}")
        return 2
    sim.load(CaseRef(case_dir.name, case_dir), Quality(quality))
    t0 = time.time()

    def report(s):
        st = s.state()
        print(f"  t={s.time:4.2f} s  max {st.metrics['max_displacement'].value * 1000:6.2f} mm  "
              f"mean {st.metrics['mean_displacement'].value * 1000:6.2f} mm  speed {s.max_speed * 1000:6.2f} mm/s  "
              f"({time.time() - t0:.0f} s)", flush=True)

    def reference(name, cached):
        print(f"reference '{name}': {'reused' if cached else 'running first'}", flush=True)

    try:
        run = ScenarioRunner(sim, FileReferenceStore(out)).run(preset, overrides, report, reference)
    except InvalidScenario as e:
        print("cannot run:", e)
        return 1
    except Unstable as e:
        print(e)
        return 1
    folder = save_run(out, sim.case, run, time.time() - t0)
    for k, m in run.state.metrics.items():
        pct = k in ("rigid_leak", "buoyancy", "in_gas")
        v = m.value * 1000 if m.unit == "m" else (m.value * 100 if pct else m.value)
        print(f"  {m.label:45s} {v:8.2f} {'mm' if m.unit == 'm' else ('%' if pct else m.unit)}")
    if run.comparison:
        c = run.comparison
        print(f"  vs {c.reference}: max {c.max * 1000:.1f} mm, mean {c.mean * 1000:.1f} mm, "
              f"p95 {c.p95 * 1000:.1f} mm; mean shift {c.describe()}")
    print(f"saved to {folder}")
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
    sub.add_parser("presets", help="list the named scenarios")
    r = sub.add_parser("run", help="simulate a preset and save the run")
    r.add_argument("case_dir", type=Path)
    r.add_argument("--preset", required=True)
    r.add_argument("--quality", choices=["final", "interactive"], default="final")
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    r.add_argument("--cache", type=Path, default=Path("cache"))
    r.add_argument("--out", type=Path, default=Path("runs"))
    a = ap.parse_args(argv)
    if a.command == "presets":
        from simapp.engine.presets import PRESETS
        for p in PRESETS.values():
            print(f"{p.name}\n    {p.description}")
        return 0
    if a.command == "run":
        return _run(a.case_dir, a.preset, a.quality, a.set, a.cache, a.out)
    if a.command == "version":
        print(__version__)
        return 0
    if a.command == "prepare":
        return _prepare(a.case_dir, a.quality, a.cache)
    return _check_sofa(a.steps)


if __name__ == "__main__":
    sys.exit(main())
