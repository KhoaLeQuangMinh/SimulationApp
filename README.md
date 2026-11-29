# SimulationApp

A desktop application that rebuilds a patient's abdomen from a CT scan and simulates how the liver moves and deforms
in laparoscopic surgery: patient position, CO2, the organs around it and the ligaments that hold it. You adjust the
forces and see the result live in 3D.

**Status:** milestone M0 (set-up). The architecture, interfaces and environment are in place; the physics arrives in
M1–M3. See [docs/PLAN.md](docs/PLAN.md) for the plan, [docs/DIAGRAMS.md](docs/DIAGRAMS.md) for the design diagrams,
and [docs/MODEL.md](docs/MODEL.md) for every physical assumption and its source.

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
simapp-gui
pytest
```

The window currently shows an empty bed: every case will open with the patient lying on their back on it.

## Data

This repository is public and contains code only. CT scans, segmentations, meshes, the preparation cache (`cache/`)
and simulation results (`runs/`) are never committed (see `.gitignore`).

Cases come from [TotalSegmentator](https://github.com/wasserth/TotalSegmentator): Wasserthal et al., *TotalSegmentator:
robust segmentation of 104 anatomic structures in CT images*, Radiology: Artificial Intelligence, 2023. The dataset
(v2.0.1, Zenodo record 10047292) is licensed CC BY 4.0.

## Licence

MIT (see [LICENSE](LICENSE)).
