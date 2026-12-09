# SimulationApp

A desktop application that rebuilds a patient's abdomen from a CT scan and simulates how the liver moves and deforms
in laparoscopic surgery: patient position, CO2, the organs around it and the ligaments that hold it. You adjust the
forces and see the result live in 3D.

**Status:** milestone M6d (batch generation of training data). A case is prepared once and cached, then simulated in the window
(`simapp-gui`) or from the command line (`simapp run <case_dir> --preset NAME`; `simapp presets` lists them): liver
material, gravity and patient position, collision, support from the surrounding contents, CO2, and the liver's
supports (IVC, bare area, ligaments, soft neighbours) with the surgical stages. States can be kept as snapshots,
compared, exported, recomputed at Final quality in the background, and written as training samples for registration
networks (PIVOTS's layout), with what a laparoscope sees of the liver. See
[docs/PLAN.md](docs/PLAN.md) for the plan, [docs/DIAGRAMS.md](docs/DIAGRAMS.md) for the design diagrams, and
[docs/MODEL.md](docs/MODEL.md) for every physical assumption and its source.

## Requirements

- macOS on Apple silicon (version 1 is developed and tested there only)
- [SOFA](https://www.sofa-framework.org/) v26.06 with SofaPython3, unpacked anywhere. SOFA is not on PyPI; the app
  finds it through the `SOFA_ROOT` environment variable, or `~/Downloads/SOFA_v26.06.00_MacOS` by default.
- Python 3.12 (the version SOFA's Python bindings are built for), in a virtual environment

## Install

```bash
python3.12 -m venv ~/venvs/simapp
~/venvs/simapp/bin/pip install -e ".[dev]"
```

numpy stays at 1.26 because SOFA's bindings are built against it (`pyproject.toml` pins it).

## Check the set-up

```bash
simapp check-sofa
python scripts/check_environment.py
```

The first steps a small SOFA cube without a window. The second opens a window for a few seconds and checks that
SOFA, Qt and VTK work together in one process. Both end with `RESULT OK`.

## Run

```bash
simapp prepare path/to/totalsegmentator/s0050 --quality final
simapp run path/to/totalsegmentator/s0050 --preset surgery-stage1
simapp-gui path/to/totalsegmentator/s0050
pytest
```

`simapp prepare` caches every step in `cache/`, so the second run is instant and a changed setting re-runs only the
steps it affects. Run the commands from this folder: the cache and the results go to `cache/` and `runs/` here.

**The window.** Every case opens the same way: the patient lies on their back on a bed, seen from their right side
(the surgeon's view), with the front of the body opened down to the level of the liver's centre. The simulation is
built at the CT shape with the "supine-check" preset, ready to run.
- Top bar: the case, the quality level (Interactive: coarse and fast; Final: fine), and the preset (a named scenario,
  e.g. `surgery-stage1`).
- Under the 3D view: Run / Pause (Space), Reset to the CT shape (R), the status, the simulated time and speed.
- Left, **Scene**: views (keys 1–6), colouring of the liver (C cycles: displacement, what it touches, support
  regions, held up by the contents or in gas), the cut-away, overlays (gravity, gas level and region, port), layers,
  and the table display (T: the table tilts in the room, or the patient stays flat).
- Left, **Physics**: every setting, generated from the physics modules. Most apply while it runs; ↻ marks a setting
  that restarts from the CT shape (you are asked first), ⚙ one that prepares the case again.
- Left, **Supports**: each support region with its kind and source, an on/off switch (unticked = cut), its
  stiffness, and Show to highlight it on the liver.
- Right: the measurements and the mean movement of each part of the liver surface.
- Right, **Snapshots**: Take (S) keeps the live state. Show displays one instead of the live liver. Compare (select
  two) colours the first by how far it is from the second: point to point on the same mesh, or to the other surface
  across quality levels. Use as reference measures the live displacement from a snapshot instead of the CT shape.
  Export writes the meshes (PLY, metres, liver-centred; `summary.json` gives the CT position), the arrays and the
  summary with where each part came from.
- Left, **Camera**: a laparoscope looking at the liver from the front of the abdomen: two angles (toward the
  patient's right, toward the feet), distance, aim, roll, field of view. It stays inside the abdominal wall the CO2
  lifts. Show colours what it sees on the liver; Look through it makes the 3D view its view (a view key returns);
  Through the umbilicus turns it to look from the umbilical port.
- **Add to training set** (Snapshots): writes the snapshot as the next sample (000000, 000001, …) of a training
  dataset in the layout of PIVOTS, which its loader and trainer read unchanged: pre-operative and intraoperative
  volumes with the displacement, the liver surface at the CT's full resolution before and after, what the camera sees
  of it (clean, and with PIVOTS's noise and holes), a random patch (PIVOTS's other kind of input), the rotations (the
  liver's own rigid motion, the table tilt, PIVOTS's random pose) and the camera in `transforms.json`, and the
  statistics PIVOTS's trainer selects samples with (`statistics.pkl` in the dataset folder). The camera is the Camera
  tab's view, or a random view from the front for each sample. The dataset folder is chosen once (File > Training
  dataset folder…).
- **Compute Final** (under the 3D view): runs the current settings at Final quality in the background. This is the
  same run as `simapp run`, saved in `runs/`, and the result appears as a snapshot. You can keep exploring meanwhile.
- The physics runs in its own process, so the window stays responsive while it computes. A case not yet prepared
  at a quality level is prepared in the background (a few minutes the first time).

**Training data in bulk** (`simapp batch`, [docs/PLAN.md](docs/PLAN.md) section 9.3): many deformations (surgical
stage, tilt, gas volume, stiffness drawn at random; each minus the supine run of the same model), and many views of
each: a laparoscope through a port with varied intrinsics, organs, the abdominal wall and the falciform ligament in
the way, and two partial surfaces per view (PIVOTS's, and a depth map's with the errors of real depth pipelines).

```bash
simapp batch init batch.yaml path/to/totalsegmentator/s0050
simapp batch estimate batch.yaml
simapp batch preview batch.yaml --views 8
simapp batch run batch.yaml --workers 3
```

Edit `batch.yaml` first (output folder, number of deformations and views, ranges). `estimate` gives the disk space
and time (a deformation takes 10–25 minutes; about 70 MB for 10 views); `preview` draws views on the CT shape in
seconds, without simulating; `run` can be stopped and started again and continues where it stopped.

## Data

This repository is public and contains code only. CT scans, segmentations, meshes, the preparation cache (`cache/`)
and simulation results (`runs/`) are never committed (see `.gitignore`).

Cases come from [TotalSegmentator](https://github.com/wasserth/TotalSegmentator): Wasserthal et al., *TotalSegmentator:
robust segmentation of 104 anatomic structures in CT images*, Radiology: Artificial Intelligence, 2023. The dataset
(v2.0.1, Zenodo record 10047292) is licensed CC BY 4.0.

## Licence

MIT (see [LICENSE](LICENSE)).
