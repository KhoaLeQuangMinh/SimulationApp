"""One sample per case: prepare every selected case and simulate one deformation with one camera view, each case in
its own process (one bad case cannot stop the rest). Writes a status table with times and errors. Usage:

    python scripts/smoke_cases.py <cases.csv from select_cases.py> <TotalSegmentator folder> <out folder>
        [--parallel 8] [--cache /data/khoalq/simapp_cache] [--only s0011,s0012] [--limit N]

Resumable: a case whose status is "ok" in <out>/status.csv is skipped.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

LOCK = threading.Lock()
FIELDS = ["case", "status", "minutes", "samples", "error", "log"]


def one(case: str, root: Path, out: Path, cache: Path) -> dict:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    cfg = folder / "config.yaml"
    log = folder / "run.log"
    simapp = [sys.executable, "-c", "import sys; from simapp.cli import main; sys.exit(main())"]
    t0 = time.time()
    with open(log, "w") as fh:
        if not cfg.exists():
            subprocess.run(simapp + ["batch", "init", str(cfg), str(root / case)], stdout=fh, stderr=subprocess.STDOUT,
                           check=True)
            c = yaml.safe_load(cfg.read_text())
            c.update(output=str(folder / "batch_out"), cache=str(cache), deformations=1, views=1, workers=1, seed=0)
            cfg.write_text(yaml.safe_dump(c, sort_keys=False))
        p = subprocess.run(simapp + ["batch", "run", str(cfg)], stdout=fh, stderr=subprocess.STDOUT)
    minutes = (time.time() - t0) / 60
    samples = sorted(p.name for p in (folder / "batch_out").glob("[0-9]*") if p.is_dir()) \
        if (folder / "batch_out").exists() else []
    text = log.read_text(errors="replace")
    err = ""
    if p.returncode != 0 or not samples:
        lines = [x for x in text.splitlines() if "Error" in x or "failed" in x or "error" in x]
        err = (lines[-1] if lines else text.strip().splitlines()[-1] if text.strip() else f"exit {p.returncode}")[:300]
    return {"case": case, "status": "ok" if not err else "failed", "minutes": round(minutes, 1),
            "samples": len(samples), "error": err, "log": str(log)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("selection", type=Path)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--cache", type=Path, default=Path("/data/khoalq/simapp_cache"))
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.selection) as fh:
        cases = [r["case"] for r in csv.DictReader(fh) if r["keep"] == "1"]
    if a.only:
        cases = [c for c in cases if c in set(a.only.split(","))]
    status = a.out / "status.csv"
    done = {}
    if status.exists():
        with open(status) as fh:
            done = {r["case"]: r for r in csv.DictReader(fh)}
    todo = [c for c in cases if done.get(c, {}).get("status") != "ok"][:a.limit]
    print(f"{len(cases)} selected cases, {len(cases) - len(todo)} already ok, {len(todo)} to run, "
          f"{a.parallel} at a time", flush=True)
    t0 = time.time()

    def task(case: str) -> None:
        try:
            r = one(case, a.root, a.out, a.cache)
        except Exception as e:  # noqa: BLE001
            r = {"case": case, "status": "failed", "minutes": 0, "samples": 0, "error": f"driver: {e}", "log": ""}
        with LOCK:
            done[case] = r
            with open(status, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(sorted(done.values(), key=lambda x: x["case"]))
            n_ok = sum(x["status"] == "ok" for x in done.values())
            n_fail = sum(x["status"] == "failed" for x in done.values())
            print(f"[{(time.time() - t0) / 60:6.1f} min] {case}: {r['status']} ({r['minutes']} min) "
                  f"{r['error'][:120]}  | ok {n_ok}, failed {n_fail}", flush=True)

    with ThreadPoolExecutor(a.parallel) as ex:
        list(ex.map(task, todo))
    print("done", flush=True)


if __name__ == "__main__":
    main()
