"""Batch generation of training data (docs/PLAN.md, section 9.3): many simulated deformations, many camera views of
each, written as PIVOTS samples. The command line's `simapp batch` runs it; it needs no window.

For each deformation the settings are drawn (surgical stage, table tilt, gas volume, liver stiffness, ligament
stiffness), the Final simulation runs in a worker process, and `views` camera views are drawn and written:

    <output>/000000 ... 00000N            the samples (io/training_export.py), PIVOTS's layout
    <output>/statistics.pkl / .yaml       every sample's statistics (PIVOTS's trainer reads these)
    <output>/batch/config.yaml            the settings of this batch (a resumed batch must keep them)
    <output>/batch/manifest.jsonl         one line per finished deformation (or failure): resuming skips them
    <output>/batch/deformations/<k>/      the files a deformation's samples share (hard-linked into each sample)
    <output>/batch/references/<key>.npz   supine reference runs, reused across deformations with the same model

The CT is the supine, loaded state, so a deformation is the surgical run minus the supine run of the same model
(MODEL.md, section 1): x_f1 = x_CT + (x_surgery - x_supine). Material and ligament stiffness are drawn from short
lists, so the few supine references are run once and reused.

Samples of deformation k are numbered k * views ... k * views + views - 1; every random draw comes from the batch's
seed and those numbers, so a batch can be stopped and resumed and gives the same data.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import multiprocessing as mp
import shutil
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from simapp.domain.partial import NoiseRanges, PatchRanges
from simapp.domain.training_view import ViewRanges

STAGES = {1: "surgery-stage1", 2: "surgery-stage2", 3: "surgery-stage3"}
MODEL_KEYS = ("material.young", "material.poisson", "support.scale")      # what the supine reference shares
SUPINE = "supine-check"


@dataclass(frozen=True)
class DeformationRanges:
    stages: dict = field(default_factory=lambda: {1: 0.4, 2: 0.3, 3: 0.3})      # stage -> chance
    head_up_deg: tuple[float, float] = (0.0, 30.0)
    left_down_deg: tuple[float, float] = (-5.0, 20.0)
    gas_volume_ml: tuple[float, float] = (750.0, 3000.0)
    young_kpa: tuple[float, ...] = (3.0, 5.0, 8.0)          # drawn from these (the supine references are reused)
    poisson: tuple[float, ...] = (0.45, 0.49)
    support_scale: tuple[float, ...] = (0.5, 1.0, 2.0)


@dataclass(frozen=True)
class BatchConfig:
    cases: tuple[str, ...] = ()                              # case folders (CT and segmentation, as `simapp prepare`)
    output: str = "runs/training_batch"
    cache: str = "cache"
    deformations: int = 100
    views: int = 10                                          # camera views (samples) per deformation
    poses: int = 3                                           # random pre-operative poses per deformation (shared)
    workers: int = 3                                         # simulations at the same time
    seed: int = 0
    subtract_supine: bool = True
    stop_when_settled: bool = True                           # override preset _REPRODUCE so settled runs stop early
    camera_files: str = "depth"                              # which partial surface takes PIVOTS's camera file names
    export_format: str = "pivots"                            # "pivots", "compact", or "both"
    deformation: DeformationRanges = DeformationRanges()
    view: ViewRanges = ViewRanges()
    noise: NoiseRanges = NoiseRanges()                       # PIVOTS's noise on its partial surfaces
    patch: PatchRanges = PatchRanges()
    pose_angle_deg: float = 20.0
    pose_shift: float = 0.005


# -- the configuration file -------------------------------------------------------------------------------------------

def _to_plain(x: Any) -> Any:
    if dataclasses.is_dataclass(x):
        return {f.name: _to_plain(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {k: _to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_plain(v) for v in x]
    return x


def _from_plain(cls, data: Any):
    if not dataclasses.is_dataclass(cls):
        return data
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data or {}) - set(known)
    if unknown:
        raise ValueError(f"unknown settings in {cls.__name__}: {', '.join(sorted(unknown))}")
    default = cls()
    kwargs = {}
    for name, value in (data or {}).items():
        current = getattr(default, name)
        if dataclasses.is_dataclass(current):
            kwargs[name] = _from_plain(type(current), value)
        elif isinstance(current, tuple):
            kwargs[name] = tuple(value)
        elif isinstance(current, dict):
            kwargs[name] = {k: tuple(v) if isinstance(v, list) else v for k, v in value.items()}
        else:
            kwargs[name] = value
    return cls(**kwargs)


def config_text(config: BatchConfig) -> str:
    return yaml.safe_dump(_to_plain(config), sort_keys=False)


FREE_TO_CHANGE = ("workers", "deformations")        # a resumed batch may change these, nothing else


def _same_batch(a: BatchConfig, b: BatchConfig) -> bool:
    pa, pb = _to_plain(a), _to_plain(b)
    for k in FREE_TO_CHANGE:
        pa.pop(k), pb.pop(k)
    return pa == pb


def load_config(path: Path) -> BatchConfig:
    return _from_plain(BatchConfig, yaml.safe_load(Path(path).read_text()) or {})


# -- planning ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Task:
    k: int                      # deformation number
    case_dir: str
    preset: str
    values: dict                # the simulation's overrides on top of the preset
    reference: dict | None      # the supine reference's settings (None: not subtracted)
    reference_key: str | None
    first_index: int            # its samples: first_index ... first_index + views - 1


def _key(case: str, values: dict) -> str:
    blob = json.dumps({"case": case, "values": {k: values[k] for k in sorted(values)}}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:20]


def plan(config: BatchConfig, defaults: dict) -> list[Task]:
    """Every deformation's settings, drawn from the batch's seed (the same plan every time)."""
    from simapp.engine.presets import PRESETS
    from simapp.engine.scenario import reference_values
    if not config.cases:
        raise ValueError("the batch configuration lists no cases")
    r = config.deformation
    stages = sorted(r.stages)
    chances = np.array([r.stages[s] for s in stages], float)
    tasks = []
    for k in range(config.deformations):
        rng = np.random.default_rng([config.seed, 1_000_003, k])
        case_dir = str(Path(config.cases[k % len(config.cases)]).resolve())
        preset = STAGES[int(stages[int(rng.choice(len(stages), p=chances / chances.sum()))])]
        values = {"position.head_up": float(rng.uniform(*r.head_up_deg)),
                  "position.left_down": float(rng.uniform(*r.left_down_deg)),
                  "co2.enabled": True, "co2.gas_volume": float(rng.uniform(*r.gas_volume_ml)) * 1e-6,
                  "material.young": float(rng.choice(r.young_kpa)) * 1000.0,
                  "material.poisson": float(rng.choice(r.poisson)),
                  "support.scale": float(rng.choice(r.support_scale))}
        reference = key = None
        if config.subtract_supine:                       # the same model (material, ligaments), lying supine
            model = {k: values[k] for k in MODEL_KEYS}
            reference = reference_values(defaults, PRESETS[preset], PRESETS[SUPINE], model)
            key = _key(Path(case_dir).name, reference)
        tasks.append(Task(k, case_dir, preset, values, reference, key, k * config.views))
    return tasks


# -- running (worker processes) ------------------------------------------------------------------------------------

_SIM: dict = {}


def _simulator(cache: str, case_dir: str):
    """This process's simulator, with the case loaded at Final quality (cached preparation)."""
    from simapp.case.provider import PipelineCaseProvider
    from simapp.domain.types import CaseRef, Quality
    from simapp.engine.modules.registry import default_modules
    from simapp.engine.simulator import Simulator
    from simapp.engine.sofa.backend import SofaBackend
    if _SIM.get("case") != case_dir:
        path = Path(case_dir)
        provider = PipelineCaseProvider(path.parent, Path(cache))
        sim = Simulator(SofaBackend(), provider, default_modules())
        sim.load(CaseRef(path.name, path), Quality.FINAL)
        _SIM.update(case=case_dir, sim=sim, provider=provider)
    return _SIM["sim"], _SIM["provider"]


def _simulate(sim, values: dict) -> tuple[np.ndarray, np.ndarray, Any]:
    sim.build(values)
    result = sim.run()
    state = sim.state()
    return np.array(state.volume_positions, float), np.array(state.surface_positions, float), result


def run_reference(config: BatchConfig, task: Task, folder: str) -> str:
    """The supine run of this model, saved for every deformation that uses it."""
    out = Path(folder) / f"{task.reference_key}.npz"
    if not out.exists():
        sim, _ = _simulator(config.cache, task.case_dir)
        ref_vals = {**task.reference, "solver.stop_when_settled": bool(config.stop_when_settled)}
        nodes, surface, _ = _simulate(sim, ref_vals)
        tmp = out.with_name(f".{out.stem}.{mp.current_process().pid}.npz")
        np.savez(tmp, nodes=nodes, surface=surface)
        tmp.replace(out)
    return task.reference_key


def run_deformation(config: BatchConfig, task: Task) -> dict:
    """Simulate one deformation and write its views. Returns the manifest line (with each sample's statistics)."""
    from simapp.domain import camera as cam
    from simapp.domain.training_view import Body, draw
    from simapp.engine.presets import PRESETS
    from simapp.io import compact_export as ce
    from simapp.io.runs import summary_of
    from simapp.io.snapshots import Snapshot
    from simapp.io.training_export import (
        CameraSlot,
        SampleSettings,
        deform,
        draw_pose,
        write_pose,
        write_sample,
        write_shared,
    )
    if config.export_format not in ("pivots", "compact", "both"):
        raise ValueError(f"export_format must be 'pivots', 'compact', or 'both', not {config.export_format!r}")
    want_pivots = config.export_format in ("pivots", "both")
    want_compact = config.export_format in ("compact", "both")
    t0 = time.time()
    out = Path(config.output)
    sim, provider = _simulator(config.cache, task.case_dir)
    case = sim.case
    if want_pivots:
        for i in range(task.first_index, task.first_index + config.views):     # a stopped run's leftovers
            shutil.rmtree(out / f"{i:06d}", ignore_errors=True)
        shared_dir = out / "batch" / "deformations" / f"{task.k:06d}"
        shutil.rmtree(shared_dir, ignore_errors=True)

    preset = PRESETS[task.preset]
    values = {**preset.values, **task.values, "solver.stop_when_settled": bool(config.stop_when_settled)}
    nodes, surface, result = _simulate(sim, values)
    rest_nodes, rest_surface = np.array(case.liver_volume.nodes, float), np.array(case.liver_surface.vertices, float)
    if task.reference is not None:
        ref = np.load(out / "batch" / "references" / f"{task.reference_key}.npz")
        nodes = rest_nodes + (nodes - ref["nodes"])
        surface = rest_surface + (surface - ref["surface"])
    state = sim.state()
    summary = summary_of(case, task.preset, preset.description, dict(sim.values), state.time, result.settled,
                         state.metrics, f"batch deformation {task.k}" + (" minus the supine reference"
                                                                          if task.reference else ""),
                         time.time() - t0)
    summary["batch"] = {"deformation": task.k, "reference_key": task.reference_key, "drawn": task.values}
    snap = Snapshot(f"batch {task.k}", surface, rest_surface, np.array(case.liver_surface.triangles),
                    np.array(case.labels.classes), tuple(case.labels.names), summary, None, rest_nodes, nodes,
                    np.array(case.liver_volume.tetrahedra))
    ref_case = case.ref
    d = deform(snap, provider.full_resolution(ref_case, {}))
    case_rec = ce.build_case_record(Path(task.case_dir).name, d.s0, d.s1.triangles)
    def_rec = None
    if want_compact:
        ce.write_case(out, case_rec)
        def_rec = ce.build_deformation_record(case_rec, task.k, d.s1.vertices)
        ce.write_deformation(out, def_rec, {"preset": task.preset, "values": task.values,
                                            "settled": bool(result.settled), "stopped_at": float(result.stopped_at),
                                            "wall_time_s": time.time() - t0})
    shared = poses = settings = None
    if want_pivots:
        shared = write_shared(d, shared_dir)
        settings = SampleSettings(noise=config.noise, patch=config.patch, pose_angle_deg=config.pose_angle_deg,
                                  pose_shift=config.pose_shift)
        poses = []
        for p in range(max(1, config.poses)):
            seed = config.seed * 1_000_000_007 + task.k * 1000 + p
            pose = draw_pose(d, np.random.default_rng([seed, 0]), seed, config.pose_angle_deg, config.pose_shift)
            poses.append(write_pose(d, pose, shared_dir / f"liver_volume_preop_f0_pose{p}.vtk"))
    body = Body(case.anatomy, cam.FrontSkin.of(case.anatomy["skin"].vertices), _umbilicus(case),
                case.anatomy["ribs + sternum"].vertices if "ribs + sternum" in case.anatomy else None)
    head_up, left_down = d.table
    samples = []
    compact_rows = []
    for j in range(config.views):
        index = task.first_index + j
        rng = np.random.default_rng([config.seed, 2_000_003, index])
        view = draw(rng, body, (surface, case.liver_surface.triangles), (d.s1.vertices, d.s1.triangles), rest_nodes,
                    nodes, head_up, left_down, config.view, ct_range=case_rec.ct_range)
        sample_seed = config.seed * 1_000_000_007 + index
        if want_pivots:
            slot = CameraSlot(view.camera, {"port_site": view.placement.site,
                                            "scope_angle_deg": view.placement.scope_angle_deg},
                              view.seen, "a laparoscope through a port in the abdominal wall, the CO2 lifting the wall, "
                                         "organs and ligaments in the way (domain/training_view.py)", view)
            _, stats = write_sample(d, out, index, slot, settings, seed=sample_seed,
                                    shared=shared, pose=poses[j % len(poses)], camera_files=config.camera_files,
                                    record=False)
            samples.append({"index": index, "stats": stats})
        if want_compact:
            _, row = ce.write_sample(out, index, case_rec, def_rec, view, seed=sample_seed,
                                     meta={"preset": task.preset, "values": task.values})
            compact_rows.append(row)
            if not want_pivots:
                samples.append({"index": index})
    return {"k": task.k, "case": Path(task.case_dir).name, "preset": task.preset, "values": task.values,
            "reference_key": task.reference_key, "settled": bool(result.settled), "stopped_at": float(result.stopped_at),
            "wall_time_s": time.time() - t0,
            "mean_displacement_m": float(np.linalg.norm(d.v1 - d.v0, axis=1).mean()),
            "samples": samples, "compact_rows": compact_rows}


def _umbilicus(case) -> np.ndarray:
    if "umbilicus" in case.landmarks:
        return np.asarray(case.landmarks["umbilicus"], float)
    v = case.liver_surface.vertices          # no umbilicus found: below the liver, in front of it, a little left
    return np.array([v[:, 0].mean() - 0.03, v[:, 1].max() + 0.03, v[:, 2].min() - 0.03])


def _work(job: tuple) -> dict:
    kind, config, task, extra = job
    try:
        if kind == "reference":
            return {"kind": kind, "key": run_reference(config, task, extra)}
        return {"kind": kind, **run_deformation(config, task)}
    except Exception as e:                                          # noqa: BLE001 (reported in the manifest)
        return {"kind": kind, "k": task.k, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}


# -- the batch (main process) ----------------------------------------------------------------------------------------

def _defaults() -> dict:
    from simapp.engine.modules.registry import default_modules
    return {p.key: p.default for m in default_modules() if hasattr(m, "parameters") for p in m.parameters()}


def _done(manifest: Path) -> set[int]:
    if not manifest.exists():
        return set()
    out = set()
    for line in manifest.read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            if "error" not in entry:
                out.add(int(entry["k"]))
    return out


def run(config: BatchConfig, report: Callable[[str], None] = print, limit: int | None = None) -> int:
    """Run (or resume) a batch. Returns the number of deformations that failed this time."""
    from simapp.io.training_export import add_to_dataset_statistics
    out = Path(config.output)
    meta = out / "batch"
    meta.mkdir(parents=True, exist_ok=True)
    saved = meta / "config.yaml"
    if saved.exists() and not _same_batch(load_config(saved), config):
        raise ValueError(f"{out} holds a batch with other settings ({saved}); only {', '.join(FREE_TO_CHANGE)} may "
                         f"change when resuming. Use another output folder for new settings")
    saved.write_text(config_text(config))
    manifest = meta / "manifest.jsonl"
    tasks = plan(config, _defaults())
    done = _done(manifest)
    todo = [t for t in tasks if t.k not in done][:limit]
    report(f"{len(done)} of {len(tasks)} deformations done; {len(todo)} to run with {config.workers} workers, "
           f"{config.views} views each, into {out}")
    if not todo:
        return 0
    _prepare_cases(config, {t.case_dir for t in todo}, report)
    refs = meta / "references"
    refs.mkdir(exist_ok=True)
    needed = {t.reference_key: t for t in todo if t.reference_key and not (refs / f"{t.reference_key}.npz").exists()}
    failures = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(config.workers, maxtasksperchild=8) as pool:
        if needed:
            report(f"running {len(needed)} supine reference(s) first")
            for r in pool.imap_unordered(_work, [("reference", config, t, str(refs)) for t in needed.values()]):
                report(f"  reference {r.get('key', '?')}: {'failed: ' + r['error'] if 'error' in r else 'done'}")
        t0 = time.time()
        finished = 0
        all_compact_rows: list[dict] = []
        for r in pool.imap_unordered(_work, [("deformation", config, t, None) for t in todo]):
            finished += 1
            with manifest.open("a") as f:
                f.write(json.dumps({k: v for k, v in r.items()
                                    if k not in ("samples", "compact_rows", "kind")}, default=str) + "\n")
            if "error" in r:
                failures += 1
                report(f"  deformation {r['k']} failed: {r['error']}")
                continue
            for sample in r["samples"]:
                if "stats" in sample:
                    add_to_dataset_statistics(out, sample["index"], sample["stats"])
            if r.get("compact_rows"):
                all_compact_rows.extend(r["compact_rows"])
                from simapp.io.compact_export import write_index
                write_index(out, all_compact_rows)
            rate = (time.time() - t0) / finished
            report(f"  deformation {r['k']} ({r['preset']}, {r['wall_time_s'] / 60:.1f} min, mean "
                   f"{r['mean_displacement_m'] * 1000:.1f} mm): samples {r['samples'][0]['index']}-"
                   f"{r['samples'][-1]['index']}; {finished}/{len(todo)}, about "
                   f"{rate * (len(todo) - finished) / 3600:.1f} h left")
    return failures


def _prepare_cases(config: BatchConfig, case_dirs: set[str], report: Callable[[str], None]) -> None:
    """Prepare each case once here (cached), so the workers don't all prepare it at once."""
    from simapp.case.provider import PipelineCaseProvider
    from simapp.domain.types import CaseRef, Quality
    for case_dir in sorted(case_dirs):
        path = Path(case_dir)
        provider = PipelineCaseProvider(path.parent, Path(config.cache))
        ref = CaseRef(path.name, path)
        if not provider.is_prepared(ref, Quality.FINAL, {}):
            report(f"preparing {path.name} (Final)")
        provider.prepare(ref, Quality.FINAL, {}, lambda s, f: None)
        provider.full_resolution(ref, {})


def estimate(config: BatchConfig, sample_mb: float = 2.5, shared_mb: float = 19.0, pose_mb: float = 4.4) -> dict:
    """Disk space the batch will take (hard links shared within a deformation)."""
    per_deformation = shared_mb + config.poses * pose_mb + config.views * sample_mb
    return {"samples": config.deformations * config.views, "per_deformation_mb": per_deformation,
            "total_gb": per_deformation * config.deformations / 1024.0}


# -- a look before running -------------------------------------------------------------------------------------------

PART_COLOURS = {-1: (0.72, 0.33, 0.26), 1: (0.30, 0.55, 0.20), 2: (0.85, 0.65, 0.40), 3: (0.78, 0.55, 0.42),
                4: (0.90, 0.72, 0.62), 5: (0.90, 0.76, 0.50), 6: (0.58, 0.44, 0.44), 7: (0.95, 0.95, 0.82),
                8: (1.00, 1.00, 0.62)}


def preview(config: BatchConfig, views: int, folder: Path, report: Callable[[str], None] = print) -> list[Path]:
    """Draw views of each case's liver as the CT shows it (no simulation), the way the batch would, and save each
    as a picture: what the camera sees (liver, organs, wall, ligaments) and the noisy depth cloud's pixels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from simapp.case.provider import PipelineCaseProvider
    from simapp.domain import camera as cam
    from simapp.domain.training_view import Body, draw
    from simapp.domain.types import CaseRef, Quality
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for c, case_dir in enumerate(config.cases):
        path = Path(case_dir).resolve()
        provider = PipelineCaseProvider(path.parent, Path(config.cache))
        ref = CaseRef(path.name, path)
        case = provider.prepare(ref, Quality.FINAL, {}, lambda s, f: None)
        full = provider.full_resolution(ref, {})
        body = Body(case.anatomy, cam.FrontSkin.of(case.anatomy["skin"].vertices), _umbilicus(case),
                    case.anatomy["ribs + sternum"].vertices if "ribs + sternum" in case.anatomy else None)
        nodes = case.liver_volume.nodes
        for j in range(views):
            rng = np.random.default_rng([config.seed, 3_000_017, c, j])
            v = draw(rng, body, (case.liver_surface.vertices, case.liver_surface.triangles),
                     (full.surface.vertices, full.surface.triangles), nodes, nodes, 20.0, 10.0, config.view)
            dv = v.depth_view
            img = np.zeros(dv.depth.shape + (3,))
            for pid, colour in PART_COLOURS.items():
                img[dv.part == pid] = colour
            fin = np.isfinite(dv.depth)
            shade = np.ones(dv.depth.shape)
            if fin.any():
                shade[fin] = np.clip(1.25 - (dv.depth[fin] - dv.depth[fin].min()) / 0.2, 0.35, 1.0)
            img *= shade[..., None]
            img[~dv.field] = 0.0
            fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
            ax[0].imshow(img)
            d = v.describe()
            ax[0].set_title(f"{d['port_site']}, {d['scope_angle_deg']:.0f} deg scope, fov {d['fov_deg']:.0f} deg, "
                            f"{v.camera.distance * 1000:.0f} mm; liver {d['liver_share_of_image']:.0%} of the image",
                            fontsize=9)
            ax[1].imshow(np.where(v.depth_mask, 1.0, 0.0) + 0.25 * dv.liver, cmap="gray", vmin=0, vmax=1.25)
            ax[1].set_title(f"depth cloud: {len(v.depth_noisy.vertices)} points (white), liver (grey)", fontsize=9)
            for a in ax:
                a.set_axis_off()
            fig.tight_layout()
            f = folder / f"{path.name}_view{j:02d}.png"
            fig.savefig(f, dpi=90)
            plt.close(fig)
            out.append(f)
            report(f"  {f}")
    return out
