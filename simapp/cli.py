"""Command line (`simapp`). The second composition root, next to app/main.py.

Commands:
    simapp version
    simapp check-sofa [--steps 60]                       step a small SOFA cube without a window and report
    simapp prepare <case_dir> [--quality final|interactive] [--cache DIR]
                                                         prepare a case (cached) and print a summary
    simapp presets                                       list the named scenarios
    simapp run <case_dir> --preset NAME [--quality ...] [--set key=value ...] [--out runs]
                                                         simulate a preset and save the run
    simapp batch init <config.yaml> <case_dir> [...]     write a batch configuration with the defaults
    simapp batch estimate <config.yaml>                  how many samples, how much disk
    simapp batch preview <config.yaml> [--views 8] [--out DIR]
                                                         pictures of the camera views it would draw (no simulation)
    simapp batch run <config.yaml> [--workers N] [--limit N]
                                                         generate training data (resumes where it stopped)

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
    from simapp.domain.types import Quality
    from simapp.engine.modules.registry import default_modules
    from simapp.engine.presets import PRESETS
    from simapp.engine.simulator import InvalidScenario, Simulator, Unstable
    from simapp.engine.sofa.backend import SofaBackend
    from simapp.io.runs import RunRequest, run_preset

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
    t0 = time.time()

    def report(s):
        st = s.state()
        print(f"  t={s.time:4.2f} s  max {st.metrics['max_displacement'].value * 1000:6.2f} mm  "
              f"mean {st.metrics['mean_displacement'].value * 1000:6.2f} mm  speed {s.max_speed * 1000:6.2f} mm/s  "
              f"({time.time() - t0:.0f} s)", flush=True)

    def reference(name, cached):
        print(f"reference '{name}': {'reused' if cached else 'running first'}", flush=True)

    try:
        folder, run = run_preset(sim, RunRequest(case_dir, Quality(quality), preset, overrides), out, report,
                                 reference)
    except InvalidScenario as e:
        print("cannot run:", e)
        return 1
    except Unstable as e:
        print(e)
        return 1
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


def _batch(a) -> int:
    from simapp import batch
    if a.action == "init":
        if a.config.exists():
            print(f"{a.config} exists already; not overwriting it")
            return 1
        config = batch.BatchConfig(cases=tuple(str(Path(c).resolve()) for c in a.cases))
        a.config.write_text(batch.config_text(config))
        print(f"wrote {a.config}: edit it, then `simapp batch estimate {a.config}`")
        return 0
    config = batch.load_config(a.config)
    if a.action == "estimate":
        import shutil
        e = batch.estimate(config)
        out = Path(config.output).resolve()
        probe = out if out.exists() else next(p for p in out.parents if p.exists())
        free = shutil.disk_usage(probe).free / 1024 ** 3
        print(f"{config.deformations} deformations x {config.views} views = {e['samples']} samples")
        print(f"disk: about {e['per_deformation_mb']:.0f} MB per deformation, {e['total_gb']:.1f} GB in all "
              f"({free:.0f} GB free at {probe})")
        print(f"time: about {config.deformations * 20 / max(config.workers, 1) / 60:.0f} h with {config.workers} "
              f"workers (a Final run takes 10-25 min when several run at once)")
        return 0 if e["total_gb"] < free else 1
    if a.action == "preview":
        out = a.out or Path(config.output) / "batch" / "preview"
        batch.preview(config, a.views, out)
        return 0
    if a.workers:
        from dataclasses import replace
        config = replace(config, workers=a.workers)
    return 1 if batch.run(config, limit=a.limit) else 0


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
    b = sub.add_parser("batch", help="generate training data: many deformations, many camera views")
    bs = b.add_subparsers(dest="action", required=True)
    bi = bs.add_parser("init", help="write a configuration with the defaults")
    bi.add_argument("config", type=Path)
    bi.add_argument("cases", nargs="+", type=Path)
    be = bs.add_parser("estimate", help="samples, disk space and time")
    be.add_argument("config", type=Path)
    bp = bs.add_parser("preview", help="pictures of views it would draw (the CT shape, no simulation)")
    bp.add_argument("config", type=Path)
    bp.add_argument("--views", type=int, default=8)
    bp.add_argument("--out", type=Path, default=None)
    br = bs.add_parser("run", help="run or resume the batch")
    br.add_argument("config", type=Path)
    br.add_argument("--workers", type=int, default=None)
    br.add_argument("--limit", type=int, default=None, help="run at most this many deformations now")
    a = ap.parse_args(argv)
    if a.command == "batch":
        return _batch(a)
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
