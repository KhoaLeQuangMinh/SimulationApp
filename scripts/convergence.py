"""How fast a batch simulation settles: run one case's supine reference and its first planned deformation for longer
than the batch does (no early stop), recording the liver surface over time. Two processes per case (reference and
deformation side by side). Usage:

    python scripts/convergence.py <case folder> <out folder> [--time 12] [--every 0.25] [--cache /data/khoalq/simapp_cache]
    python scripts/convergence.py --report <out folder>

The report compares the training displacement (deformation minus reference, as the batch subtracts them) at each
time with the one at the end.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np


def simulate(kind: str, case_dir: str, cache: str, out: str, t_end: float, every: float) -> str:
    from simapp import batch
    cfg = batch.BatchConfig(cases=(case_dir,), cache=cache, deformations=1, views=1, seed=0)
    task = batch.plan(cfg, batch._defaults())[0]
    from simapp.engine.presets import PRESETS
    values = task.reference if kind == "reference" else {**PRESETS[task.preset].values, **task.values}
    values = {**values, "solver.stop_when_settled": False, "solver.max_time": t_end}
    sim, _ = batch._simulator(cache, case_dir)
    sim.build(values)
    walls, speeds, t0 = [], [], time.time()

    def on_record(s):
        walls.append(time.time() - t0)
        speeds.append(s.max_speed)

    r = sim.run(record_every=every, on_record=on_record)
    path = Path(out) / f"{Path(case_dir).name}_{kind}.npz"
    np.savez_compressed(path, times=np.array(r.times[1:]), frames=np.array(r.frames[1:]), rest=np.array(r.frames[0]),
                        wall=np.array(walls), speed=np.array(speeds), preset=task.preset)
    return str(path)


def report(folder: Path) -> None:
    cases = sorted({p.name.rsplit("_", 1)[0] for p in folder.glob("*_reference.npz")})
    for c in cases:
        if not (folder / f"{c}_deformation.npz").exists():
            continue
        ref, dfm = np.load(folder / f"{c}_reference.npz"), np.load(folder / f"{c}_deformation.npz")
        n = min(len(ref["times"]), len(dfm["times"]))
        t = dfm["times"][:n]
        d = dfm["frames"][:n] - ref["frames"][:n]                  # training displacement at each time
        final = d[-1]
        size = np.linalg.norm(final, axis=1)
        print(f"\n{c} ({dfm['preset']}): final displacement mean {1000 * size.mean():.2f} mm, max "
              f"{1000 * size.max():.2f} mm; wall time {dfm['wall'][-1] / 60:.0f} min deformation, "
              f"{ref['wall'][-1] / 60:.0f} min reference for {t[-1]:.1f} s")
        print("   t (s)   error vs final: mean   p95    max (mm)   speed ref / dfm (mm/s)   wall dfm (min)")
        for k in range(n):
            if abs(t[k] % 1.0) < 1e-6 or abs(t[k] % 1.0 - 1.0) < 1e-6 or t[k] in (1.5, 2.5):
                e = np.linalg.norm(d[k] - final, axis=1) * 1000
                print(f"   {t[k]:5.2f}   {e.mean():20.3f} {np.percentile(e, 95):6.3f} {e.max():7.3f}   "
                      f"{1000 * ref['speed'][k]:10.2f} / {1000 * dfm['speed'][k]:6.2f}   "
                      f"{dfm['wall'][k] / 60:12.1f}")


def stop_index(frames: np.ndarray, window: int, tol_mm: float, not_before: int) -> int:
    """First recorded step k (>= not_before) where the surface moved less than tol_mm (largest vertex) since step
    k - window; the last step if never."""
    for k in range(max(window, not_before), len(frames)):
        if 1000 * np.linalg.norm(frames[k] - frames[k - window], axis=1).max() < tol_mm:
            return k
    return len(frames) - 1


def rules(folder: Path, windows=(10, 20, 40), tols=(0.05, 0.1, 0.2, 0.5, 1.0), ramp_s: float = 1.0) -> None:
    """Replay 'settled when the surface moved < X mm over the last N steps' on the recorded runs (one frame per
    step). Each run stops on its own shape; the error is the training displacement (deformation - reference) at the
    two stops against the one at the end of the recording."""
    cases = sorted({p.name.rsplit("_", 1)[0] for p in folder.glob("*_reference.npz")})
    for c in cases:
        if not (folder / f"{c}_deformation.npz").exists():
            continue
        ref, dfm = np.load(folder / f"{c}_reference.npz"), np.load(folder / f"{c}_deformation.npz")
        n = min(len(ref["times"]), len(dfm["times"]))
        t = dfm["times"][:n]
        dt = float(t[1] - t[0])
        final = dfm["frames"][n - 1] - ref["frames"][n - 1]
        size = 1000 * np.linalg.norm(final, axis=1)
        fixed4 = int(round(4.0 / dt)) - 1
        e4 = 1000 * np.linalg.norm(dfm["frames"][fixed4] - ref["frames"][fixed4] - final, axis=1)
        wall = lambda run, k: run["wall"][k] / 60  # noqa: E731
        print(f"\n{c}: displacement at {t[-1]:.1f} s mean {size.mean():.2f} mm, max {size.max():.2f} mm. "
              f"Today (fixed 4 s): error mean {e4.mean():.3f} / max {e4.max():.3f} mm, "
              f"{wall(ref, fixed4):.0f} + {wall(dfm, fixed4):.0f} min")
        print("  rule (N steps, X mm)   stops ref / dfm (s)   minutes ref + dfm   error vs final: mean  p95  max (mm)")
        for w in windows:
            for tol in tols:
                kr = stop_index(ref["frames"][:n], w, tol, int(round(ramp_s / dt)))
                kd = stop_index(dfm["frames"][:n], w, tol, int(round(ramp_s / dt)))
                e = 1000 * np.linalg.norm(dfm["frames"][kd] - ref["frames"][kr] - final, axis=1)
                never = " (never)" if kd == n - 1 or kr == n - 1 else ""
                print(f"  N={w:3d}, X={tol:4.2f}      {t[kr]:5.2f} / {t[kd]:5.2f}       {wall(ref, kr):5.0f} + "
                      f"{wall(dfm, kd):4.0f}        {e.mean():6.3f} {np.percentile(e, 95):6.3f} {e.max():6.3f}{never}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--time", type=float, default=12.0)
    ap.add_argument("--every", type=float, default=0.25)
    ap.add_argument("--cache", default="/data/khoalq/simapp_cache")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--rules", type=Path, help="replay stopping rules on a finished recording")
    a = ap.parse_args()
    if a.report:
        report(a.report)
        return
    if a.rules:
        rules(a.rules)
        return
    Path(a.out).mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(2) as pool:
        jobs = [pool.apply_async(simulate, (k, str(Path(a.case).resolve()), a.cache, a.out, a.time, a.every))
                for k in ("reference", "deformation")]
        for j in jobs:
            print(j.get(), flush=True)


if __name__ == "__main__":
    main()
