"""Is the Final quality level fine enough? (docs/PLAN.md, section 8: convergence)

    python scripts/convergence.py ../registration-coding/dataset/totalsegmentator/s0050 [--workers 4]
        [--presets surgery-stage1] [--base contact-3000] [--variants contact-6000]

For the supine check and surgery stage 1, compare the final liver shape at Final quality with:
    a finer mesh       tetrahedra of 6 mm instead of 8 mm
    more contact       3,000 contact points instead of 1,500
point by point (the liver surface is the same in all runs: only the interior mesh or the contact points change).
Final is fine enough if every 95th-percentile difference is at most 1 mm.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

PRESETS = ["supine-check", "surgery-stage1"]
VARIANTS = {"final": ({}, {}), "mesh-6mm": ({"prepare.element_mm_final": 6.0}, {}),
            "contact-3000": ({}, {"collision.points_final": 3000}),
            "contact-6000": ({}, {"collision.points_final": 6000})}
LIMIT_MM = 1.0


def run_one(args):
    case_dir, preset, variant, cache = args
    from simapp.case.provider import PipelineCaseProvider
    from simapp.domain.types import CaseRef, Quality
    from simapp.engine.modules.registry import default_modules
    from simapp.engine.presets import PRESETS as P
    from simapp.engine.simulator import Simulator
    from simapp.engine.sofa.backend import SofaBackend
    prepare, overrides = VARIANTS[variant]
    t0 = time.time()
    sim = Simulator(SofaBackend(), PipelineCaseProvider(case_dir.parent, cache), default_modules())
    sim.load(CaseRef(case_dir.name, case_dir), Quality.FINAL, prepare)
    sim.build({**P[preset].values, **overrides})
    sim.run()
    st = sim.state()
    info = {"tetrahedra": len(sim.case.liver_volume.tetrahedra), "wall_s": time.time() - t0,
            "rigid_leak_pct": st.metrics["rigid_leak"].value * 100,
            "mean_mm": st.metrics["mean_displacement"].value * 1000}
    return preset, variant, st.surface_positions, info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case_dir", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--presets", nargs="+", default=PRESETS)
    ap.add_argument("--base", default="final", choices=list(VARIANTS))
    ap.add_argument("--variants", nargs="+", default=["mesh-6mm", "contact-3000"], choices=list(VARIANTS))
    a = ap.parse_args()
    case_dir = a.case_dir.resolve()
    # Prepare each mesh variant once, before the parallel runs (they would otherwise all prepare it at once)
    from simapp.case.provider import PipelineCaseProvider
    from simapp.domain.types import CaseRef, Quality
    provider = PipelineCaseProvider(case_dir.parent, a.cache)
    used = [a.base, *a.variants]
    for v in used:
        provider.prepare(CaseRef(case_dir.name, case_dir), Quality.FINAL, VARIANTS[v][0])
    jobs = [(case_dir, p, v, a.cache) for p in a.presets for v in used]
    shapes, info = {}, {}
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for preset, variant, s, i in pool.imap_unordered(run_one, jobs):
            shapes[preset, variant], info[preset, variant] = s, i
            print(f"done {preset:16s} {variant:13s} {i['tetrahedra']:6d} tetrahedra, rigid leak "
                  f"{i['rigid_leak_pct']:.2f} %, mean movement {i['mean_mm']:.2f} mm  ({i['wall_s']:.0f} s)",
                  flush=True)
        pool.close()                                  # let the workers exit by themselves (no SIGTERM noise from SOFA)
        pool.join()
    stamp = time.strftime('%Y%m%d-%H%M%S')
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / f"convergence-{stamp}.npz", **{f"{p}|{v}": s for (p, v), s in shapes.items()})
    rows, failed = [], []
    for p in a.presets:
        base = shapes[p, a.base]
        for v in a.variants:
            d = np.linalg.norm(shapes[p, v] - base, axis=1) * 1000
            ok = np.percentile(d, 95) <= LIMIT_MM
            rows.append({"preset": p, "variant": v, "mean_mm": round(float(d.mean()), 2),
                         "p95_mm": round(float(np.percentile(d, 95)), 2), "max_mm": round(float(d.max()), 2),
                         "ok": bool(ok)})
            if not ok:
                failed.append(f"{p} {v}")
    print(f"\n{'preset':16s} {'compared with ' + a.base:20s} mean   p95    max  (mm)")
    for r in rows:
        print(f"{r['preset']:16s} {r['variant']:20s} {r['mean_mm']:5.2f} {r['p95_mm']:5.2f} {r['max_mm']:6.2f}  "
              f"{'✓' if r['ok'] else '✗ FAIL'}")
    out = a.out / f"convergence-{stamp}.json"
    out.write_text(json.dumps({"base": a.base, "rows": rows, "limit_mm": LIMIT_MM,
                               "runs": {f"{p}|{v}": i for (p, v), i in info.items()}}, indent=1))
    print(f"\nRESULT {'OK' if not failed else 'FAILED: ' + ', '.join(failed)}  ({out})")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
