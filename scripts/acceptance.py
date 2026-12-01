"""Run the acceptance table (docs/PLAN.md, section 1) on a case at Final quality and check every row.

    python scripts/acceptance.py ../registration-coding/dataset/totalsegmentator/s0050 [--workers 6] [--only NAME ...]

Two waves of parallel processes: first the presets nothing depends on (including every reference), then the presets
compared with a reference (which reuse the stored reference shapes). Results go to runs/acceptance-<time>.json.
Version 1 is accepted when every row passes.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

# preset: [(measure, expected, tolerance, "rel"|"abs")]. Raw measures are from the CT shape; "vs_" are differences
# from the preset's reference. Lengths in mm, leak in %.
# The rows with CO2 were re-recorded at 3,000 contact points (M3 decision, docs/MODEL.md section 4); at 1,500 points
# every row reproduced the old scripts (runs/acceptance-20261130-082837.json). The rows without CO2 still match them.
ROWS = {
    "supine-pins-no-collision": [("max", 228.9, 0.05, "rel"), ("mean", 129.0, 0.05, "rel")],
    "supine-pins-no-support-800": [("max", 26.4, 0.10, "rel"), ("mean", 14.1, 0.10, "rel"), ("leak", 7.0, 0.10, "rel")],
    "supine-check-pins": [("max", 4.9, 0.5, "abs"), ("mean", 1.7, 0.5, "abs"), ("leak", 0.0, 0.5, "abs")],
    "tilt-pins": [("vs_max", 1.0, 0.3, "abs"), ("vs_mean", 0.4, 0.3, "abs")],
    "co2-flat-pins": [("vs_max", 6.7, 0.10, "rel"), ("vs_mean", 2.5, 0.10, "rel")],
    "surgery-pins-750ml": [("vs_mean", 3.6, 0.10, "rel")],
    "surgery-pins-1500ml": [("vs_mean", 4.8, 0.10, "rel")],
    "surgery-pins-3000ml": [("vs_mean", 6.3, 0.10, "rel")],
    "supine-check": [("mean", 0.9, 0.3, "abs")],
    "supine-check-lig-x0.333": [("mean", 1.0, 0.3, "abs")],
    "supine-check-lig-x3": [("mean", 0.9, 0.3, "abs")],
    "surgery-stage1": [("vs_mean", 6.4, 0.10, "rel"), ("vs_p95", 15.7, 0.10, "rel")],
    "surgery-stage1-lig-x0.333": [("vs_mean", 6.2, 0.10, "rel")],
    "surgery-stage1-lig-x3": [("vs_mean", 6.3, 0.10, "rel")],
    "surgery-stage2": [("vs_mean", 6.4, 0.10, "rel"), ("vs_max", 17.0, 0.10, "rel")],
    "surgery-stage3": [("vs_mean", 7.1, 0.10, "rel"), ("vs_max", 15.9, 0.10, "rel")],
}


def run_one(args) -> dict:
    case_dir, preset, cache, out = args
    from simapp.case.provider import PipelineCaseProvider
    from simapp.domain.types import CaseRef, Quality
    from simapp.engine.modules.registry import default_modules
    from simapp.engine.scenario import ScenarioRunner
    from simapp.engine.simulator import Simulator
    from simapp.engine.sofa.backend import SofaBackend
    from simapp.io.runs import FileReferenceStore, save_run
    t0 = time.time()
    sim = Simulator(SofaBackend(), PipelineCaseProvider(case_dir.parent, cache), default_modules())
    sim.load(CaseRef(case_dir.name, case_dir), Quality.FINAL)
    run = ScenarioRunner(sim, FileReferenceStore(out)).run(preset)
    save_run(out, sim.case, run, time.time() - t0)
    m = run.state.metrics
    got = {"max": m["max_displacement"].value * 1000, "mean": m["mean_displacement"].value * 1000,
           "p95": m["p95_displacement"].value * 1000, "leak": m["rigid_leak"].value * 100}
    if run.comparison:
        c = run.comparison
        got.update(vs_max=c.max * 1000, vs_mean=c.mean * 1000, vs_p95=c.p95 * 1000, shift=c.describe())
    return {"preset": preset, "got": got, "wall_s": round(time.time() - t0)}


def main() -> int:
    from simapp.engine.presets import PRESETS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case_dir", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("runs"))
    a = ap.parse_args()
    case_dir = a.case_dir.resolve()
    names = a.only or list(ROWS)
    refs = {PRESETS[n].reference for n in names if PRESETS[n].reference}
    wave1 = [n for n in names if not PRESETS[n].reference] + [r for r in refs if r not in names]
    wave2 = [n for n in names if PRESETS[n].reference]
    results: dict[str, dict] = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        for wave in (wave1, wave2):
            for r in pool.imap_unordered(run_one, [(case_dir, n, a.cache, a.out) for n in wave]):
                results[r["preset"]] = r
                print(f"done {r['preset']:30s} ({r['wall_s']} s)", flush=True)
        pool.close()                                  # let the workers exit by themselves (no SIGTERM noise from SOFA)
        pool.join()

    rows, failed = [], []
    for n in names:
        for measure, expected, tol, kind in ROWS[n]:
            got = results[n]["got"][measure]
            ok = abs(got - expected) <= (tol * max(abs(expected), 1e-9) if kind == "rel" else tol)
            rows.append({"preset": n, "measure": measure, "expected": expected, "got": round(got, 2),
                         "tolerance": f"±{tol * 100:.0f} %" if kind == "rel" else f"±{tol}", "ok": ok})
            if not ok:
                failed.append(f"{n} {measure}")
    width = max(len(r["preset"]) for r in rows)
    print(f"\n{'preset':{width}s}  measure   expected      got  tolerance  ok")
    for r in rows:
        print(f"{r['preset']:{width}s}  {r['measure']:8s} {r['expected']:9.2f} {r['got']:8.2f}  {r['tolerance']:9s}  "
              f"{'✓' if r['ok'] else '✗ FAIL'}")
    for n in names:
        if "shift" in results[n]["got"]:
            print(f"  {n}: mean shift {results[n]['got']['shift']}")
    out = a.out / f"acceptance-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows, "results": results}, indent=1))
    print(f"\nRESULT {'OK' if not failed else 'FAILED: ' + ', '.join(failed)}  ({out})")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
