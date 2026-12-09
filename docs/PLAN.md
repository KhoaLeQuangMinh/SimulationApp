# SimulationApp: plan for version 1

SimulationApp is a desktop application that builds a patient's abdomen from a CT scan. It simulates how the liver
moves and deforms under the forces of laparoscopic surgery, and shows the result live in 3D while you adjust those
forces.

Version 1 does exactly what the scripts in `registration-coding/scene/` do today: gravity, patient position, contact
with neighbouring organs, support from the surrounding abdominal contents, CO2, ligaments and soft neighbours. The
difference is that every adjustment becomes a control in one window instead of a command-line flag. Surgical tools come
after version 1.

Contents
1. Scope and acceptance
2. Design principles (SOLID, applied)
3. Architecture
4. Folder and file layout
5. Case preparation (CT → simulation-ready patient)
6. Physics modules and every adjustable parameter
7. Simulation engine
8. Quality levels
9. Measurements and colour maps
10. User interface
11. Command line (batch runs)
12. Testing
13. Milestones
14. Risks
15. Open decisions
16. Roadmap after version 1 (support editor, liver-only inputs, tools)

Diagrams (class, use case, activity, state machine): [DIAGRAMS.md](DIAGRAMS.md).

---

## 1. Scope and acceptance

### In version 1
- Load a TotalSegmentator case folder (`ct.nii.gz` + `segmentations/*.nii.gz`), prepare it once, and cache the result.
- Run every simulation done so far, with each setting adjustable from the window:
  - patient position (head-up tilt, side tilt);
  - collision with the neighbouring organs and the body wall;
  - support from the surrounding abdominal contents;
  - CO2 gas volume;
  - liver supports, as one list of **support regions** on the liver surface (section 6.7). Each region has a
    kind: fixed, spring, pull-only ligament or press-only soft contact. The automatic regions found on the CT are
    the IVC, bare area, right and left triangular ligaments, hepatoduodenal ligament, stomach and kidney fat. Each
    one can be switched off (cut) and its stiffness changed. "IVC pins" and the surgical stages are presets of this
    list;
  - liver material;
  - solver settings.
- Presets for the named scenarios (supine check, CO2, surgical stages 1–3).
- Live 3D view: anatomy layers, front cut-away, camera views, the liver coloured by a chosen quantity, and overlays
  (gravity arrow, gas level, gas region, port, attachment regions).
- Live readout: displacement, buoyancy share, surface in gas, leak, region breakdown, settled indicator.
- Snapshots of a state, a comparison of any two (with the difference coloured), and export.
- **Where each part came from** (measured, transferred, default, drawn by the user, unavailable) shown for every part
  of a case. **Validity checks before Run**, e.g. "nothing attaches the liver". Both are needed by the support editor
  and by liver-only inputs later (section 3.3).
- Two quality levels: **Interactive**, which is fast and coarse, and **Final**, which is slow and exact. Both
  quality levels run from the same code.
- A command line that runs the same presets without the window, for batch data generation.

### Not in version 1
- The **support editor**: drawing your own support regions on the liver. It is version 1.1, the first item after
  version 1 (section 16). Version 1 already stores supports in the form the editor needs.
- **Liver-only inputs**: datasets with only a liver segmentation (section 16).
- Surgical tools: ultrasound probe, retractor, grasper. These come after the support editor, which builds the
  surface picking that tools also need.
- Cutting through the liver (transection).
- Running TotalSegmentator on a new raw CT. Version 1 takes cases that are already segmented.
- A moving diaphragm or abdominal wall.
- Any LLR-LUS data. That dataset stays research-only on this Mac, and this app never reads it.

### Acceptance: version 1 is done when the Final level reproduces today's results

These come from `registration-coding/out/sim/s0050/report.md`, case s0050. "vs supine" means the run minus the supine
run of the same model, so that supine gravity, which the CT already contains, isn't counted twice.

| Preset | Today's result (mm) | Tolerance |
|---|---|---|
| Supine, IVC pins, no collision (dt 0.01, 3 s) | max 228.9, mean 129.0 | ±5 % |
| Supine, no surrounding support, 800 contact points | max 26.4, mean 14.1, leak 7.0 % (re-baselined in M2, see note) | ±10 % |
| Supine check, IVC pins | max 4.9, mean 1.7, leak 0 % | ±0.5 mm |
| Head-up 20°, left-down 10°, no CO2 (vs supine) | max 1.0, mean 0.4 | ±0.3 mm |
| CO2 1.5 L, flat (vs supine) | max 6.7, mean 2.5 (was 7.3, 3.0) | ±10 % |
| Surgery, CO2 0.75 / 1.5 / 3 L, IVC pins (vs supine) | mean 3.6 / 4.8 / 6.3 (was 4.4 / 6.2 / 8.0) | ±10 % |
| Supine check, ligaments ×⅓ / ×1 / ×3 | mean 1.0 / 0.9 / 0.9 | ±0.3 mm |
| Surgery stage 1, ligaments ×⅓ / ×1 / ×3 (vs supine) | mean 6.2 / 6.4 / 6.3, p95 at ×1 15.7 (was 7.6 / 7.6 / 7.0, 17.2) | ±10 % |
| Surgery stage 2 (left triangular cut) | mean 6.4, max 17.0 (was 7.5, 19.9) | ±10 % |
| Surgery stage 3 (right triangular + bare area cut) | mean 7.1, max 15.9 (was 8.2, 18.5) | ±10 % |
| Preparation | liver 1512 ml, 18,437 tetrahedra, 187 IVC nodes, surroundings 969 kg/m³ | ±2 % |

"Surgery" means head-up 20°, left-down 10° and the stated CO2 volume.

**Note on the CO2 rows (re-recorded in M3).** At 1,500 contact points every row reproduced the old scripts (26 of 26,
`runs/acceptance-20261130-082837.json`); the old values are kept in brackets. Contact convergence then failed for
stage 1 (section 8), and Final moved to 3,000 points. That leaves the rows without CO2 unchanged (they still match),
but the rows with CO2 move 15-23 % less (about 1-1.4 mm on average), because the liver then rests on a few heavily
loaded contacts and denser points let it sink less. The order of the results and the direction of the shift (toward
the back and the feet) are unchanged. The difference is inside the documented contact uncertainty (`MODEL.md`,
section 4).

**Note on the 800-point row (re-baselined in M2).** The old run gave 31.9 / 16.4 mm and 8.6 % leak, but it only
worked because its contact points happened to miss the pinned area near the IVC. With the new mesh one lands there:
without the 10 mm keep-clear rule the run blows up (1.2 km). With the rule, the points near the IVC differ. This run
measures leaking through sparse points, so it depends on point placement by nature, and it wasn't settled at 4 s in
either version. The safe version of the same scenario gives 26.4 / 14.1 mm and 7.0 % leak, with the same behaviour
(it leaks, sinks and doesn't settle). That is now the reference. The tolerances allow for a different random
order in contact sampling and for mesh-simplification differences once open3d is replaced (section 14).

---

## 2. Design principles: SOLID, applied

| Principle | What it means here | Concrete example |
|---|---|---|
| **S**ingle responsibility | Each class has one reason to change. Physics maths, SOFA wiring, drawing and widgets live in separate classes. | CO2 is four units: `GasLevel` (maths: where the gas surface is), `HydrostaticLoad` (maths: pressure forces), `Co2Module` (wires them into the simulation), `GasOverlay` (draws the gas). Supports separate *where* (region sources: segmentation, atlas, drawn by the user) from *how* (support kinds: fixed, spring, ligament, soft contact). |
| **O**pen/closed | New forces are added without editing the engine or the UI. | Tools will be a new `ToolModule` registered in the module registry. Its control panel is generated from its parameter list. |
| **L**iskov substitution | Anything implementing an interface can replace anything else implementing it. | `RegionSupport` accepts regions from any source. A region behaves according to its kind, never its source, so a user-drawn ligament behaves exactly like one found on the CT. "IVC pins" versus "anatomical ligaments" is just a different region list. |
| **I**nterface segregation | Small interfaces; a module implements only what it uses. | `ParameterProvider`, `SceneContributor`, `StepHook`, `OverlayProvider`, `MetricProvider`, `RequirementProvider` are separate. Gravity has no overlay-free metric; the material has no step hook. |
| **D**ependency inversion | High-level code depends on interfaces, never on SOFA, Qt or the file system directly. | The engine uses two ports. It talks to `PhysicsBackend` (implemented by `SofaBackend`), and it asks `CaseProvider` for a prepared patient (implemented by `PipelineCaseProvider`) instead of running case preparation itself. Domain maths is plain numpy and is tested without SOFA. |

Coding rules:
- **Domain maths in pure functions** (numpy in, numpy out): no SOFA, no Qt, no file reading. These carry the
  physics and are the most heavily tested.
- **Typed dataclasses for data passed between units** (`Mesh`, `TetMesh`, `Region`, `PreparedCase`, `SimState`,
  `SimulationConfig`). No loose dicts across module boundaries.
- **Only the physics process touches SOFA.** The window sends commands and receives copies of the state (frames).
- **Parameters in one place.** Every adjustable number is declared once, as a `Parameter`, with its unit, range,
  default, kind and source. The UI, the command line, presets and saved configs all read that declaration.
- **Known SOFA pitfalls are encoded as tests** (section 12), so they can't come back:
  - per-node spring stiffness is unstable;
  - contact points on fixed nodes divide by zero.

---

## 3. Architecture

The design is layered "ports and adapters" (hexagonal):
- a pure core;
- an application layer that uses two interfaces, the ports;
- replaceable outer pieces, the adapters;
- one place, the composition root, that plugs the adapters in.

```
 ┌───────────────────────── adapters (outer, replaceable) ─────────────────────────┐
 │  app/  Qt window, panels, 3D viewport      cli.py  command line                  │
 │        (driving adapters: they send commands, receive states)                    │
 │                                                                                  │
 │  engine/sofa/  SofaBackend  ── implements ──▶ PhysicsBackend   (the only Sofa)    │
 │  case/         PipelineCaseProvider ─ implements ─▶ CaseProvider (files, nibabel, │
 │                (pipeline steps + cache)                          gmsh, VTK)      │
 │  io/           export, config files                                              │
 │ ┌──────────────────────────── application ───────────────────────────────────┐  │
 │ │  engine/  Simulator (lifecycle, commands, step loop), modules, presets,     │  │
 │ │           config, snapshots. Knows only the ports, never an adapter.        │  │
 │ │  ports/   PhysicsBackend, CaseProvider (interfaces + SceneSpec)             │  │
 │ │ ┌──────────────────────────── core ─────────────────────────────────────┐  │  │
 │ │ │ domain/  pure maths and types: gravity, gas, hydrostatics, attachment  │  │  │
 │ │ │          rules, metrics, Parameter, PreparedCase (numpy only)          │  │  │
 │ │ └────────────────────────────────────────────────────────────────────────┘  │  │
 │ └─────────────────────────────────────────────────────────────────────────────┘  │
 └──────────────────────────────────────────────────────────────────────────────────┘
   Composition root: app/main.py and cli.py create SofaBackend + PipelineCaseProvider
   and hand them to the Simulator (dependency injection).
```

**Dependency rule: imports point inward only.**
- `domain/` imports nothing from the project.
- `ports/` imports `domain/`.
- `engine/` imports `ports/` and `domain/`, and never `case/` or `engine/sofa/`.
- The adapters (`case/`, `engine/sofa/`, `io/`) import `ports/` and `domain/`.
- `app/` and `cli.py` import everything, because they wire it together; nothing imports them.

The engine therefore never knows where a patient comes from (a pipeline, a cache, a test fixture) or which physics
library runs it.

### 3.1 The module interfaces (engine/modules/base.py)

```python
class ParameterProvider(Protocol):
    def parameters(self) -> list[Parameter]: ...             # declared once; the UI builds controls from this

class SceneContributor(Protocol):
    def contribute(self, scene: SceneSpec, case: PreparedCase, values: ParamValues) -> None: ...
        # adds backend-neutral pieces to the scene description (a force field, a contact model, a spring group)

class StepHook(Protocol):
    def before_step(self, ctx: StepContext) -> None: ...     # e.g. update pressure forces, switch ligaments

class OverlayProvider(Protocol):
    def overlays(self, state: SimState, case: PreparedCase) -> list[OverlaySpec]: ...  # what to draw, not how

class MetricProvider(Protocol):
    def metrics(self, state: SimState, case: PreparedCase) -> dict[str, Metric]: ...

class RequirementProvider(Protocol):
    def requires(self, values: ParamValues) -> set[str]: ...   # parts of the PreparedCase it needs (section 3.3)
```

`SceneSpec` is a backend-neutral description of the scene:
- the elastic body (mesh, material);
- fixed nodes;
- spring groups;
- constant-force targets;
- contact (surface points, obstacle mesh, distances);
- the solver settings.

`SofaBackend` turns a `SceneSpec` into a SOFA scene graph. A different solver could be dropped in later without
touching any module.

### 3.2 The two ports (simapp/ports/)

**CaseProvider** (`ports/case_provider.py`) is where the engine gets a patient. It asks for one and receives a
`PreparedCase`. It never runs, or knows about, the preparation pipeline.

```python
class CaseProvider(Protocol):
    def available_cases(self) -> list[CaseRef]: ...                 # e.g. folders found under a data root
    def preparation_parameters(self) -> list[Parameter]: ...         # PREPARE-kind parameters (shown in the UI)
    def is_prepared(self, ref: CaseRef, quality: Quality, values: ParamValues) -> bool: ...
    def prepare(self, ref: CaseRef, quality: Quality, values: ParamValues,
                progress: Callable[[str, float], None]) -> PreparedCase: ...   # cached; re-runs only changed steps
```

The real implementation is `case/provider.py: PipelineCaseProvider` (pipeline + cache). Tests use
`FixtureCaseProvider`, which returns a small synthetic phantom instantly, so engine tests never touch CT files.

**PhysicsBackend** (`ports/backend.py`) is how the engine runs physics.

```python
class PhysicsBackend(Protocol):
    def build(self, spec: SceneSpec) -> None: ...
    def step(self, dt: float) -> None: ...
    def positions(self) -> np.ndarray: ...                   # volume nodes
    def surface_positions(self) -> np.ndarray: ...
    def velocities(self) -> np.ndarray: ...
    def set_gravity(self, g: np.ndarray) -> None: ...
    def set_surface_forces(self, f: np.ndarray) -> None: ...
    def set_spring_group(self, name: str, nodes: np.ndarray, stiffness: float) -> None: ...  # one stiffness per group
    def set_material(self, young: float, poisson: float) -> None: ...                    # re-initialises elements
    def reset(self) -> None: ...                             # back to the CT shape, same graph
```

### 3.3 Requirements, provenance and validity

Not every case has every part. A liver-only case, for example, has no neighbours and so no collision boundary. Three
small mechanisms make that explicit instead of letting it fail somewhere deep.

**Provenance.** Every part of a `PreparedCase` (each mesh, each support region, the collision boundary, the
surroundings, the gas space, the landmarks) carries one of:
- `MEASURED`: from this patient's CT;
- `TRANSFERRED`: from a reference patient (atlas, after version 1);
- `DEFAULT`: a documented typical value;
- `USER_DRAWN`: made in the support editor;
- `UNAVAILABLE`.

The window shows it next to each module and region. Exports include it, so training data records what was measured
and what was assumed.

**Requirements.** Modules declare which parts of the case they need:

```python
class RequirementProvider(Protocol):
    def requires(self, values: ParamValues) -> set[str]: ...   # e.g. {"collision_boundary"}
```

A module whose requirements are `UNAVAILABLE` is greyed out, with the reason. Some modules have a degraded mode
instead. For example, Co2 without a gas space lets you set the gas *level* directly instead of a volume.

**Validity rules** (`engine/validity.py`) are small, separate rule objects, checked before Run and after every
RESTART change. A failing rule blocks Run and says why. The version 1 rules:
- gravity is on but nothing attaches the liver: no enabled Fixed, Spring or Ligament region, and no collision;
- a soft-contact region is enabled but collision is off (there is nothing for it to soften);
- a region is smaller than a minimum area, or has a stiffness outside its plausible range (a warning, not a block);
- a Fixed region overlaps contact points (resolved automatically by excluding those points, and reported).

---

## 4. Folder and file layout

```
SimulationApp/
├── pyproject.toml              package, dependencies, entry points (simapp, simapp-gui)
├── README.md                   install, run, where data goes
├── docs/
│   ├── PLAN.md                 this document
│   ├── MODEL.md                every physical assumption, its value and its source
│   └── PERFORMANCE.md          measured speeds per quality level (filled in M7)
├── simapp/
│   ├── domain/                 pure: numpy only
│   │   ├── types.py            Mesh, TetMesh, Region, SurfaceLabels, PreparedCase (data only)
│   │   ├── params.py           Parameter, ParamKind (LIVE / RESTART / PREPARE), ParamValues, validation
│   │   ├── geometry.py         vertex normals, vertex areas, signed volume, outward orientation
│   │   ├── gravity.py          gravity_direction(head_up, left_down)
│   │   ├── gas.py              gas_level(points, point_ml, up, gas_ml)
│   │   ├── hydrostatic.py      hydrostatic_forces(tri, x, rho, up, level) → forces, dry mask
│   │   ├── attachments.py      active_nodes(displacement, direction) (pull-only / press-only switching rule)
│   │   ├── support.py          SupportRegion, SupportKind, SupportSet, SurfacePatch, Provenance (data only)
│   │   ├── patches.py          SurfacePatch ↔ mesh nodes for any quality level (regions stored mesh-independently)
│   │   ├── metrics.py          displacement stats, region means, leak, support state, difference
│   │   ├── deform.py           carry points through the deformation; rigid fit; random poses
│   │   ├── camera.py           the laparoscope: pose from the front, depth buffer, what it sees
│   │   ├── partial.py          PIVOTS's random patch and noise (Perlin noise as VTK's)
│   │   ├── ports.py            batch views: the scope through a port, varied intrinsics
│   │   ├── occluders.py        batch views: organs, lifted wall, falciform ligament in the way
│   │   ├── depth_cloud.py      batch views: a depth map's point cloud and its errors
│   │   └── training_view.py    batch views: one view, drawn until the liver is in sight
│   ├── case/                   CT → PreparedCase
│   │   ├── loader.py           CaseVolume: CT, masks on demand, voxel↔world
│   │   ├── derived/
│   │   │   ├── body.py         body mask (largest blob, holes filled)
│   │   │   ├── wall.py         subcutaneous fat / abdominal wall / cavity (ray method)
│   │   │   └── diaphragm.py    diaphragm height field, voxels, surface
│   │   ├── meshing/
│   │   │   ├── surface.py      mask → smoothed surface (marching cubes)
│   │   │   ├── simplify.py     triangle reduction (VTK quadric decimation)
│   │   │   └── tetra.py        surface → tetrahedra (gmsh), count check
│   │   ├── labelling.py        what each liver surface point touches
│   │   ├── container.py        boundary of the space the liver may occupy
│   │   ├── regions.py          SegmentationRegionSource: the automatic support regions (IVC upper/lower, bare area,
│   │   │                       triangular L/R, hepatoduodenal, stomach, kidney fat), provenance MEASURED
│   │   ├── atlas.py            AtlasRegionSource: regions transferred from a reference liver (after version 1)
│   │   ├── surroundings.py     density of the mobile contents; gas-candidate points
│   │   ├── landmarks.py        umbilicus (port), bed level
│   │   ├── leakmap.py          distance-outside-allowed-space volume (for the leak metric)
│   │   ├── steps.py            each step above as a PrepStep (inputs, params, run, outputs)
│   │   ├── pipeline.py         runs steps in dependency order, reports progress
│   │   ├── cache.py            stores/loads results keyed by (case, step, params, code version)
│   │   └── provider.py         PipelineCaseProvider: implements the CaseProvider port (pipeline + cache)
│   ├── ports/                  the interfaces the engine depends on (no implementations)
│   │   ├── case_provider.py    CaseProvider (CaseRef and Quality are domain types, in domain/types.py)
│   │   └── backend.py          PhysicsBackend, SceneSpec and its parts
│   ├── engine/
│   │   ├── sofa/
│   │   │   ├── backend.py      SofaBackend (builds the graph, steps, reads state)
│   │   │   └── parts.py        builders: elastic body, spring groups, contact, constant forces
│   │   ├── modules/
│   │   │   ├── base.py         the six small interfaces
│   │   │   ├── registry.py     list of available modules (tools will register here)
│   │   │   ├── material.py     LiverMaterial
│   │   │   ├── solver.py       SolverSettings
│   │   │   ├── position.py     PatientPosition (gravity)
│   │   │   ├── collision.py    Collision
│   │   │   ├── surroundings.py Surroundings (hydrostatic support)
│   │   │   ├── co2.py          Co2 (gas level → dry surface)
│   │   │   ├── support.py      SupportModel interface; RegionSupport (one implementation, takes a SupportSet)
│   │   │   └── support_kinds.py FixedBehaviour, SpringBehaviour, LigamentBehaviour, SoftContactBehaviour
│   │   ├── config.py           SimulationConfig (module → ParamValues), JSON load/save
│   │   ├── presets.py          named configs reproducing every past run
│   │   ├── state.py            SimState (immutable snapshot passed to the UI)
│   │   ├── settle.py           settled criterion
│   │   ├── validity.py         validity rules checked before Run (section 3.3)
│   │   ├── commands.py         LoadCase, Build, SetValues, Run, Pause, Reset, ... (command objects)
│   │   ├── changes.py          what a change costs: LIVE, RESTART or PREPARE (per case, e.g. fixed regions)
│   │   ├── session.py          interactive lifecycle: commands, run/pause, state machine, Frames; serve() is the
│   │   │                       physics process (M5)
│   │   └── simulator.py        build, step, measure (synchronous; the command line uses it directly)
│   ├── io/
│   │   ├── runs.py             run_preset (shared by the command line and Compute Final), run folders, references
│   │   ├── export.py           a snapshot to a folder: meshes (PLY), arrays (NPZ), summary with provenance (JSON)
│   │   └── snapshots.py        self-contained snapshots, comparison, the session's store (in memory; export saves)
│   ├── app/                    Qt + PyVista; nothing else imports this
│   │   ├── main.py             entry point and composition root: creates the adapters, injects them
│   │   ├── main_window.py      layout, menus, shortcuts
│   │   ├── sim_client.py       starts the physics process, sends commands, turns its Frames into Qt signals
│   │   ├── case_loader.py      prepares a case in a background thread (QThread), with progress
│   │   ├── final_job.py        Compute Final: the command line's run in its own process, with progress
│   │   ├── viewport/
│   │   │   ├── viewport.py     PyVista QtInteractor, camera presets, cut-away plane
│   │   │   ├── anatomy.py      static anatomy actors, layer visibility, transparency
│   │   │   ├── liver.py        dynamic liver actor (positions updated in place), colour map, CT wireframe
│   │   │   ├── colormaps.py    scalar → colours, legends
│   │   │   ├── camera_layer.py the laparoscope's viewing pyramid
│   │   │   ├── overlays.py     draws OverlaySpecs: arrow, plane, point cloud, region patches, port
│   │   │   └── picking.py      SurfacePicker: click a point, brush, lasso, "within X mm" (v1.1; reused by tools)
│   │   └── panels/
│   │       ├── param_panel.py  builds controls from Parameter declarations (sliders, checkboxes, combos)
│   │       ├── scene_panel.py  layers, cut-away, colour-by, overlays on/off
│   │       ├── readout.py      live metrics
│   │       ├── snapshots_panel.py take / name / use as reference / compare / export
│   │       ├── camera_panel.py the laparoscope (Camera tab)
│   │       ├── supports.py     list of support regions: on/off, kind, stiffness, provenance (v1)
│   │       ├── support_editor.py draw / edit / delete regions, set anchors (v1.1)
│   │       └── run_bar.py      run, pause, reset, preset, quality, time, steps per second
│   ├── batch.py                simapp batch: many deformations x views, worker processes, resumable
│   └── cli.py                  simapp prepare | run | presets | batch (second composition root)
└── tests/
    ├── unit/                   domain maths (fast)
    ├── case/                   pipeline on a small synthetic phantom (fast)
    ├── engine/                 SOFA smoke and stability tests (medium)
    ├── regression/             the acceptance table on s0050 (slow, marked)
    └── app/                    window smoke tests with pytest-qt
```

Data stays outside the package:
- **Cases are read** from `registration-coding/dataset/totalsegmentator/<case>` (or any folder given).
- **The cache and runs** go to `SimulationApp/cache/<case>/<quality>/` and `SimulationApp/runs/`. Both are
  git-ignored.

---

## 5. Case preparation (CT → PreparedCase)

Each step is one class with the same shape:

```python
class PrepStep(Protocol):
    name: str
    requires: tuple[str, ...]            # names of steps whose outputs it uses
    def parameters(self) -> list[Parameter]: ...   # PREPARE-kind parameters
    def run(self, inputs: dict, values: ParamValues, progress: Callable[[float], None]) -> StepOutput: ...
```

The pipeline sorts the steps by `requires` and runs only the ones whose cache key changed. The key is a hash of the
case, the step name, its parameter values, its inputs' keys and a code version string. Changing the IVC
upper-section length re-runs only `regions`.

| Step | Requires | Produces | PREPARE parameters (default) | Now in |
|---|---|---|---|---|
| `load` (not cached: opened only when a step must run) | — | CT, affine, spacing, mask index, all in the **standard patient frame** (x patient's right, y front, z head, millimetres); every loader for every dataset must convert to this | — | `ct_scene.Case` |
| `frame` | load | the liver-centred origin: the liver mask's centroid, shared by both quality levels | — | (new) |
| `body` | load | body mask | body HU threshold (−500) | `Case.body` |
| `wall` | load, body | subcutaneous fat, wall, cavity | fat HU (−190…−30), wall max (30 mm), rays (720), smoothing | `wall.derive` |
| `diaphragm` | load, wall | height field, voxels, surface mesh | gap below lung (3 mm) | `wall.diaphragm_*` |
| `abdomen` | wall, diaphragm | abdominal cavity below the diaphragm | — | `wall.derive` |
| `anatomy` | load, body, wall, diaphragm | display surfaces of every structure | triangles per structure | `ct_scene`, `sim_prep` |
| `liver_surface` | load | liver surface (closed) | triangles (6000 Final / 2000 Interactive), smoothing (1.0) | `sim_prep` |
| `liver_volume` | liver_surface, frame | tetrahedral mesh (surface vertices kept on it) | element size (8 mm Final / ~15 mm Interactive) | `sim_prep.tetrahedralise` |
| `labels` | liver_surface, wall, diaphragm | contact class per surface point | reach per class (4–7 mm) | `classify_liver_surface` |
| `container` | abdomen, wall | boundary of the allowed space; each triangle tagged with the structure it belongs to | margin (60 mm), level (0.3), triangles (40k) | `sim_prep` |
| *(ivc_nodes)* | – | folded into `regions`: the `ivc_pins` region (Fixed, off by default) is the liver within 5 mm of the IVC | – | `sim_prep` |
| `regions` | liver_tetra, labels | the automatic `SupportSet`: each region as a `SurfacePatch` with its kind, default settings and pull direction, provenance MEASURED | IVC upper section (25 mm, ×3), left tip (25 mm), right tip (top 15 %) | `prepare_attachments` |
| `surroundings` | abdomen | contents density; gas-candidate points | which organs stay in place; point spacing (2 voxels) | `prepare_fluid` |
| `landmarks` | load, body | umbilicus point, bed level | vertebra levels (L3/L4) | `gas_fill.umbilicus` |
| `leak_map` | container, frame | distance outside the allowed space, cropped around the liver | margin (80 mm) | `sim_report` |

**Outputs:** one `PreparedCase`, saved as NPZ plus PLY files in the cache. It contains:
- the meshes, in metres centred on the liver;
- the automatic support regions;
- the labels;
- the container;
- the surroundings;
- the landmarks;
- the leak map;
- the colours;
- **a provenance for every part** (section 3.3).

Support regions are stored as surface patches, not node numbers. They map onto the Interactive and Final meshes alike,
and a region drawn on one level is valid on the other.

**Two quality levels** share every step up to `liver_surface`. From there the Interactive level gets its own coarser
surface, tetrahedra, labels and regions. The container and anatomy are shared.

**Progress:** each step reports 0–1. The window shows "Preparing s0050 (Final): wall 3/15…". Preparation takes about
1–2 minutes the first time and is then instant from the cache.

---

## 6. Physics modules and every adjustable parameter

Kinds:
- **LIVE:** applied at the next step, without stopping.
- **RESTART:** the physics is rebuilt from the prepared case and returns to the CT shape (a few seconds).
- **PREPARE:** a preparation step re-runs (cached), then a restart.

### 6.1 LiverMaterial

**What it does:** the liver is a tetrahedral finite-element body.

| Parameter | Default | Range | Unit | Kind | Source |
|---|---|---|---|---|---|
| Young's modulus | 5000 | 1000–20000 | Pa | LIVE (element re-init; RESTART if re-init fails, checked in M2) | in-vivo liver ~2–10 kPa |
| Poisson ratio | 0.45 | 0.30–0.49 | – | LIVE (as above) | common in liver models (0.45–0.49) |
| Density | 1060 | 1000–1100 | kg/m³ | RESTART | liver tissue |
| Formulation | corotational (large) | corotational / linear (small) | – | RESTART | SOFA TetrahedronFEM |

### 6.2 SolverSettings

**What it does:** sets how the simulation advances in time and when it stops.

| Parameter | Default | Range | Unit | Kind |
|---|---|---|---|---|
| Time step | 0.05 | 0.005–0.1 | s | RESTART |
| Load ramp time | 1.0 | 0–3 | s | LIVE |
| Rayleigh damping (mass / stiffness) | 0.1 / 0.1 | 0–1 | – | RESTART |
| Contact solver iterations | 100 | 10–1000 | – | LIVE |
| Contact tolerance | 1e-6 | 1e-8–1e-4 | – | LIVE |
| Stop when settled | on | on/off | – | LIVE |
| Settled: speed below / for | 1.0 / 0.5 | – | mm/s / s | LIVE |
| Maximum time | 4.0 | 0.5–20 | s | LIVE |

### 6.3 PatientPosition (gravity)

**What it does:** sets the direction of gravity from the table angles.

| Parameter | Default | Range | Unit | Kind |
|---|---|---|---|---|
| Head-up tilt (reverse Trendelenburg) | 0 | −30…45 | ° | LIVE |
| Left-side-down tilt | 0 | −30…30 | ° | LIVE |
| Gravity | 9.81 | 0–9.81 | m/s² | LIVE |

**Overlay:** gravity arrow. **Metric:** none (shown in the run bar).

### 6.4 Collision

**What it does:** frictionless contact between points on the liver surface and the boundary of its allowed space.

| Parameter | Default | Range | Unit | Kind |
|---|---|---|---|---|
| Enabled | on | on/off | – | RESTART |
| Contact points | 3000 Final / 300 Interactive | 100–9000 (beyond the surface vertex count, triangle centres are added) | – | RESTART |
| Detection distance (alarm) | 3.0 | 1–10 | mm | RESTART |
| Contact distance | 0.5 | 0.1–2 | mm | RESTART |
| Keep clear of IVC nodes | 10 | 0–20 | mm | RESTART |
| Contact point placement | Final: uniform (spread evenly); Interactive: weighted | uniform / weighted | – | RESTART |

**Placement.**
- **Uniform:** points spread evenly over the surface (farthest-point sampling). Final uses it, as today's runs did, so
  it reproduces the acceptance table.
- **Weighted:** more points where the liver touches a neighbour or faces down along gravity, and fewer on the free
  surface. Interactive uses it, so its ~300 points behave more like a uniform 800+.

**Rule:** contact points are never placed on fixed nodes; this is enforced and tested. **Overlay:** contact points.
**Metric:** active contacts.

### 6.5 Surroundings (support from the abdominal contents)

**What it does:** the movable contents (bowel, stomach, fat) act as a fluid. Their pressure on the wet liver surface
holds it up, which is buoyancy.

| Parameter | Default | Range | Unit | Kind |
|---|---|---|---|---|
| Enabled | on | on/off | – | LIVE |
| Contents density | from CT (969 for s0050) | 800–1100 | kg/m³ | LIVE |

**Rule:** the area-mean pressure is removed, so there is no net force from it and no false compression.
**Overlay:** pressure on the liver (colour map). **Metric:** share of the liver's weight carried by the contents.

### 6.6 Co2

**What it does:** gas collects at the top of the abdomen (against gravity), pushing the movable contents aside. Liver
surface above the gas level loses the contents' support.

| Parameter | Default | Range | Unit | Kind |
|---|---|---|---|---|
| Enabled | off | on/off | – | LIVE |
| Gas volume inside the original abdominal space | 1500 | 0–4000 | ml | LIVE |

**Overlays:** the gas level plane, and the gas region, drawn as the gas-candidate points above the level (fast
enough to redraw live). The port at the umbilicus with an arrow to the gas. **Metric:** liver surface in gas (%).

### 6.7 Support: `RegionSupport` (one list of support regions)

**What it does:** everything that holds the liver at specific places on its surface is one list of support regions.
Each region is a patch of liver surface with a *kind*, its settings, an on/off switch and a provenance. The same
`RegionSupport` runs every list, whatever its source: found on the CT, transferred from an atlas, or drawn by you in
the support editor (version 1.1). Resting on *rigid* neighbours is separate; that is the Collision module (6.4).

**Region kinds** (each is one small behaviour class; strategy pattern):

| Kind | Behaviour | Solver form | Example |
|---|---|---|---|
| Fixed | doesn't move | fixed nodes (never given contact points) | the "IVC pins" preset |
| Spring | pulled back toward its CT position, from any direction | one spring group, one stiffness | IVC + hepatic veins, bare area |
| Ligament (pull-only) | pulled back only when moved away from its anchor | spring group; node list switched each step | triangular ligaments, hepatoduodenal |
| Soft contact (press-only) | pushed back only when pressed into the neighbour; the rigid boundary under it is removed | spring group; node list switched each step; container triangles within the clearance removed at restart | stomach, kidney fat |

**Settings per region:**

| Setting | Applies to | Unit | Kind |
|---|---|---|---|
| On / off (cut) | all | – | LIVE (Fixed and Soft contact: RESTART) |
| Stiffness, total | Spring, Ligament | N/m | LIVE |
| Stiffness per area (= tissue E ÷ layer thickness) | Spring (fused tissue), Soft contact | kPa and mm | LIVE |
| Anchor | Ligament: "away from the surface it touches" or "toward a point" | – | LIVE |
| Clearance (rigid boundary removed under the patch) | Soft contact | mm | RESTART |
| Patch geometry | all | – | RESTART (redrawn in the editor) |
| Overall scale for all ligament and spring stiffnesses | – | × | LIVE |

**The automatic regions** (from segmentation; defaults and sources as in today's model):

| Region | Kind | Default | Range | Source / derivation |
|---|---|---|---|---|
| IVC + hepatic veins | Spring | 5000 N/m (upper 25 mm ×3) | 500–50000 | ~E·A/L of three short wide veins |
| Bare area | Spring (per area) | 2.5 kPa over 1.5 mm | 0.5–20 kPa, 0.5–5 mm | loose connective tissue (fat-like) |
| Right triangular | Ligament | 450 N/m | 50–5000 | peritoneal fold; liver capsule tensile data |
| Left triangular | Ligament | 450 N/m | 50–5000 | as above |
| Hepatoduodenal | Ligament | 500 N/m | 50–5000 | estimate; never cut in resection |
| Stomach | Soft contact | 1.25 kPa over 50 mm, clearance 3 mm | 0.5–5 kPa, 10–100 mm | cadaver indentation 1.25 kPa |
| Kidney fat | Soft contact | 2.5 kPa over 15 mm, clearance 3 mm | 0.5–10 kPa, 2–30 mm | MRE shear 0.75–0.92 kPa → E ≈ 2.5 kPa |

**Presets** (each is just a different list or different switches):
- **IVC pins:** one Fixed region, the IVC within 5 mm. This reproduces all the early runs.
- **Anatomical, stage 1:** all automatic regions on.
- **Stage 2:** left triangular off.
- **Stage 3:** right triangular and bare area off.

**Solver rules built in:**
- one stiffness per region group (per-node stiffness is unstable in SOFA);
- no contact points on Fixed regions (they would divide by zero).

**Overlay:** the region patches, coloured by kind; dimmed when slack or not pressing; hatched when cut.
**Metrics:** load carried per region (N), active nodes per region, indentation per soft contact.

Known issue: kidney indentation reaches about 6 mm, into the kidney itself. The thickness should come from this
patient's measured fat (after version 1; until then, document it).

### 6.8 Support editor (version 1.1)

**What it does:** you draw your own support regions on the liver in the 3D view. Use it for liver-only cases, for
correcting an automatic region, for experiments, or for a surgeon's markings.

**Workflow:**
1. **Select a patch.** Options:
   - a brush with an adjustable radius;
   - a lasso;
   - "everything within X mm of this point" (measured along the surface);
   - start from an automatic region and add or erase.
2. **Choose its kind:** Fixed, Spring, Ligament (pull-only) or Soft contact (press-only).
3. **Set its numbers:** stiffness, the anchor for a ligament (click a point, or "away from the surface"), and the
   clearance for a soft contact.
4. **Name it.** It is saved with the case as `USER_DRAWN`, as part of the scenario's config, so presets and exports
   carry it.
5. **Validity rules re-run.** The region is live after a restart (the geometry changed).

**Built on:** `SurfacePicker` (`app/viewport/picking.py`), which turns mouse actions into a `SurfacePatch`. Tools
reuse it to choose where to press, which is why the editor comes first. The editor only creates and edits
`SupportRegion` data through commands (`AddRegion`, `EditRegion`, `RemoveRegion`). It never touches the engine or
SOFA directly.

**Safeguards:**
- every user-drawn region is labelled as such in the window and in exported data;
- the stiffness range warnings are the same as for the automatic regions;
- the editor refuses a Fixed region that would leave no liver free to move.

---

## 7. Simulation engine

### 7.1 Lifecycle

```
 Empty ──load case──▶ Prepared ──build──▶ Ready ──run──▶ Running ──pause──▶ Paused
                         ▲                  ▲  ▲            │  ▲              │
                         │                  │  └──reset─────┘  └────run───────┘
                         └──PREPARE param───┘  (RESTART param: rebuild, back to Ready)
```

### 7.2 Step loop (physics process)

The interactive loop (`engine/session.py`) runs in **its own process**, started by the window. Measured in M5: while
SOFA steps, another Python thread in the same process gets about 4 % of its normal time, because SOFA holds Python's
global lock, so a thread would freeze the window during every step. In a separate process the window stays smooth
(its event loop kept about 50 of 62 ticks per second during a run), and a SOFA crash cannot take the window down
(Reset starts a new process). Frames cross the process boundary by pickling: about 70 kB each, at most 30 per second.
The command line uses the same Simulator directly, without a session.


1. Take all queued commands and apply them:
   - LIVE parameters go straight into the modules;
   - RESTART parameters rebuild the graph;
   - snapshots copy the current state.
2. Ramp factor = min(1, t / ramp).
3. For each module with a `StepHook`: `before_step(ctx)`. Gravity sets the backend gravity; Surroundings and CO2
   compute surface forces; RegionSupport switches the node lists of its pull-only and press-only regions.
4. `backend.step(dt)`.
5. Check the result is **finite and plausible**: no point more than `solver.max_displacement` (0.3 m) from its CT
   position, and none faster than `solver.max_speed` (2 m/s). If not: stop, report "the simulation became unstable"
   with the reason, and keep the last good state. Finite alone is not enough: in M2 a solver blow-up stayed finite (a
   liver "moving" 1.2 km) and would otherwise have been saved as a result.
6. Every N steps, or at most 30 times a second: publish an immutable `SimState` containing the time, surface
   positions, volume positions (on request), velocities summary, the per-module diagnostics (dry mask, active nodes,
   forces) and the metrics.
7. Settled check. If settled and "stop when settled" is on: pause and mark the state "settled".

### 7.3 Commands (Command pattern; engine/commands.py)

`LoadCase`, `Prepare(quality)`, `Build`, `Run`, `Pause`, `Reset`, `SetValues(changes)`,
`ApplyPreset(name)`, `TakeSnapshot(label)`, `SetReference(snapshot)`, `Export(snapshot, what)`, and from version 1.1
`AddRegion(region)`, `EditRegion(name, changes)`, `RemoveRegion(name)`.

In M5: `LoadCase`, `Build`, `SetValues`, `Run`, `Pause`, `Reset`, and `Shutdown` for the process. A preset is a
`Build` with the preset's values. The window prepares a case through the CaseProvider before `LoadCase` (the physics
process then loads it from the cache). Region editing arrives in version 1.1.

`Run` is refused while a validity rule fails (section 3.3). The refusal names the rule and how to fix it.

The UI only sends commands and listens for states. Commands are also what the command line uses, so the window and
the batch runs cannot behave differently.

**Snapshots and Compute Final (M6)** are handled by the window, not sent as commands: a snapshot copies a frame the
window already has (a self-contained copy with its own mesh, so a Final result can be compared while the window runs at
Interactive), and Compute Final runs the command line's `run_preset` in a second process. Its run folder is exactly
what `simapp run` writes, so the two cannot differ (tested).

`LoadCase` and `Prepare` go through the `CaseProvider` port. The Simulator calls `provider.prepare(...)` and receives a
`PreparedCase`, forwarding progress as events. It never imports `case/`.

### 7.4 Comparing with a reference

A reference is any snapshot. Presets that compare with supine (all the "vs supine" results) do this automatically:
- run the supine preset of the same model (intact ligaments, same scale) first, or load it from the cache;
- store it as the reference;
- report the difference.

This replaces the naming tricks in the current scripts.

**Which changed settings reach the reference (M6).** A change to the model (a stiffer ligament, the material, the
solver) applies to both runs. A change to a setting that defines the scenario, one the preset sets differently from its
reference (the tilt, the CO2, a cut ligament), applies to the main run only, so "vs supine" stays supine.

In the window, any snapshot of the same case and quality level can be made the reference: the liver's displacement
colour and the readout then measure from it instead of from the CT shape. Two snapshots compare point to point on the
same mesh, or point to surface across meshes (Interactive against Final).

---

## 8. Quality levels

| | Interactive | Final |
|---|---|---|
| Liver surface | ~2000 triangles | 6000 |
| Tetrahedra | ~4,200 for s0050 (element 15 mm; the 2,000-triangle surface sets the size more than the element setting does: an M7 tuning knob) | ~19,100 for s0050 (8 mm) |
| Contact points | ~300 | 3000 (see the convergence result below) |
| Time step | 0.05 s | 0.05 s (0.01 for the no-collision preset) |
| Goal | ≥ 5 steps/s, so settling is visible within ~15 s | the acceptance numbers |
| Use | exploring, setting up | results, export, training data |

- **Switching levels:** switching keeps the current parameters and rebuilds. "Compute Final" from the window runs the
  same configuration at Final quality in the background, with a progress bar, and loads the result as a snapshot.
- **Checking the levels agree:** the Interactive level is checked against Final on every preset, mainly by the
  **shape difference**: for each point on the Final liver surface, the distance to the Interactive liver surface after
  both have settled. Reported as mean, 95th percentile and max, and by region. The gap is recorded in
  `PERFORMANCE.md`. Interactive is allowed to differ; it is for setting things up.
- **Why shape difference, not average movement:** two runs can move the same amount on average and still end in
  different shapes. The shape difference catches that.
- **Why 2 mm:** the anatomy comes from CT voxels 1.5 mm across, and the segmented boundaries are only accurate to about
  a voxel. A draft within about 2 mm of Final is therefore within the uncertainty of the input anatomy itself.

**The accuracy risk of the Interactive level.** The danger is wrong numbers, not crashes. From today's runs:
- **Neither blow-up came from using fewer points or a coarser mesh.**
  - The contact blow-up at 1,000–1,500 points came from points landing on fixed (pinned) nodes. It was caused by
    where the points were, not how many.
  - The ligament blow-up came from SOFA mishandling per-node stiffness.

  Both are now design rules.
- **Fewer contact points did cause leaking.** With 800 points (~1 cm apart) and no support from the surroundings,
  8.6 % of the liver surface ended up more than 3 mm inside its neighbours. The surface between points slipped
  through.

At the Interactive level (~300 points, ~1.7 cm apart, coarse tetrahedra), expect:
- **more leaking**, worst in the surgical scenarios, where contacts carry ~75 % of the liver's weight;
- **a stiffer liver**: coarse linear tetrahedra bend less than they should, so the draft may sag less than Final.

How the plan handles it:
1. **Leak into rigid neighbours shown live** in the readout (section 9), so a leaky draft is visible at once.
2. **Weighted contact-point placement** for Interactive (section 6.4).
3. **Measured gap per preset** (shape difference, rigid leak and soft indentation, Interactive against Final) in
   `PERFORMANCE.md`, and shown as a note next to the quality switch.
4. **Fallbacks**, in order, if the gap is too large:
   - a slightly finer Interactive mesh, or more contact points (trading speed);
   - a cheaper, more forgiving contact method used only for Interactive.

**Final must itself be checked: convergence.** Final is the reference for the draft, so it has to be fine enough that
more detail no longer changes the answer. This hasn't been checked for today's runs.

| Check | Runs | Final is fine enough if… |
|---|---|---|
| Mesh convergence | the same preset with 8 mm elements (Final), then 6 mm | the shape difference between them is ≤ 1 mm at the 95th percentile |
| Contact convergence | 1,500 contact points (Final), then 3,000 | the shape difference is ≤ 1 mm at the 95th percentile, and the rigid leak doesn't drop meaningfully |

Presets: the supine check and surgery stage 1 (the largest deformation). If a check fails, Final gets finer (6 mm
elements, or more points) and the acceptance values are re-recorded. The results go in `PERFORMANCE.md`.

**Result (M3).** The mesh is converged: 6 mm against 8 mm elements differ by 0.06 mm (supine) and 0.93 mm (stage 1)
at the 95th percentile. Contact is converged for the supine check (0.13 mm) but **not** for stage 1: 1,500 → 3,000
points changed it by 2.72 mm p95, and 3,000 → 6,000 by 3.42 mm, so point contact itself is the limit, not the count.
Decision: accept point contact as approximate, use 3,000 points at Final (6,000 takes about an hour per run), record
the uncertainty (±1.5 mm mean, ±3.5 mm p95) in `MODEL.md` section 4, and re-record the acceptance values at 3,000.
A better contact method is on the roadmap (section 16).

---

## 9. Measurements and colour maps

| Metric | Definition | Provider |
|---|---|---|
| Max / mean / p95 displacement | from the CT shape, or from the reference snapshot | domain.metrics |
| Displacement by region | mean per contact class (bare area, hilum, diaphragm, …) | domain.metrics |
| Mean shift direction | in words (mm right/left, front/back, head/feet) | domain.metrics |
| Leak into rigid neighbours | share of liver surface more than 3 mm inside a **rigid** neighbour (body wall, diaphragm, bones, organs without a soft-contact region), by structure. Always a simulation error; the CT shape itself scores 0 %. | domain.metrics + leakmap |
| Indentation of soft neighbours | for each Soft-contact region (stomach, kidney fat): how far the liver presses into it (mean and max, mm), against its plausible maximum, the layer thickness. Expected behaviour, not an error. Flagged only if the liver goes through the whole soft layer into the organ behind it, as currently happens at the kidney: through the fat and up to ~6 mm into the kidney itself. | domain.metrics + leakmap + RegionSupport |
| Shape difference | point by point: the distance from each point on one liver surface to the other (mean, p95, max, by region); used to compare snapshots and the two quality levels | domain.metrics |
| Buoyancy share | upward contents force ÷ liver weight | Surroundings |
| Surface in gas | dry share | Co2 |
| Support map | pinned / pressing on a neighbour / held up by contents / in gas | domain.metrics |
| Load per attachment | spring force per group (N) | LigamentSupport |
| Max speed, settled | from velocities | Simulator |
| Steps per second | wall-clock | Simulator |

**Liver colour-by options:**
- displacement (from CT or from the reference) (M5: from the CT shape; from a reference in M6);
- difference between two snapshots (M6);
- contact class (M5: "what it touches on the CT");
- support map (M5: "held up by the contents / in gas"; contact and pinned states later);
- attachment regions (M5: "support regions", one region highlighted from the supports panel);
- contents pressure (later).

Each has a legend: a colour bar in the 3D view for a scale, a list of colours in the scene panel for categories (M5:
drawn in 3D, long category names were cut off). The colours follow one scale per quantity, so different runs are
comparable.

---

### 9.1 Training data for registration (M6b)

The purpose of the application: find the deformation you want, then export the intraoperative mesh, the deformation
and the rotations as synthetic training data. The target model is PIVOTS (Liu et al., Medical Image Analysis 2026),
so a sample uses its layout and its loader reads it unchanged.

**Full resolution.** The simulation runs on a coarse mesh (3,000 surface points at Final), but it computes how the
whole volume moves. Any point inside the liver is carried along: it keeps its barycentric weights in the tetrahedron it
lies in (`domain/deform.py`; SOFA's own barycentric mapping works the same way). On s0050 the CT's own surface (59,000
points, ~1.5 mm) follows the simulated one to within 0.3 mm (mean) both before and after the deformation, keeps its
volume change, and turns no triangles inside out (1 of 120,000). Built once per case and cached:
- `liver_surface_full`: the CT-resolution surface (smoothed like the simulation surface, not reduced);
- `export_volume`: a tetrahedral volume whose boundary is that surface reduced to ~3.5 mm (within 0.05 mm of it; PIVOTS
  resamples surfaces to 5 mm anyway) and whose inside grows to 6 mm: ~30,000 points.

**A sample** (one folder, numbered 000000, 000001, …; points in metres, CT world frame, x_f1 = x_f0 + displacement):

| File | Contents |
|---|---|
| `liver_volume_f0.vtk` | pre-operative volume with point data `displacement` (to f1) |
| `liver_volume_f1.vtk` | the same volume deformed: the intraoperative volume |
| `liver_volume_preop_f0.vtk` | the pre-operative volume in a random pose (PIVOTS's "with_rigid" training); its displacement includes the pose |
| `liver_surface_f0.vtp`, `liver_surface_f1.vtp` | the CT-resolution surface before and after: the full-resolution intraoperative mesh |
| `liver_surface_partial_cam_f1.stl`, `..._cam_noisy_f1.vtp` | what the laparoscope sees of `liver_surface_f1` (section 9.2), clean and with PIVOTS's noise: the network's input |
| `liver_surface_partial_f1.stl`, `..._noisy_f1.vtp` | a random patch of `liver_surface_f1` (PIVOTS's "random" partial surface), clean and noisy |
| `transforms.json` | the rotations: the liver's own best rigid fit (rotation, translation, the non-rigid remainder), the table tilt (patient to room), the random pose (seeded); the camera (pose, intrinsics, the settings); the patch and noise drawn |
| `statistics.yaml` | the sample's statistics with PIVOTS's pipeline's flat keys (`DisplacementStatisticsBlock_max_displacement_f0_to_f1`, `AddSurfaceNoiseFromCameraBlock_number_of_remaining_points_1`, ...), and how the sample was made (`SimulationApp_*`) |
| `summary.json` | every setting, the measurements, where each part came from |

The dataset folder also gets `statistics.pkl` (and the same as `statistics.yaml`): every sample's statistics by
number. PIVOTS's trainer needs it to choose its samples (`data_filter`: enough points in the noisy partial surface,
enough of the surface in the random patch) and to sort them by difficulty. Its test split always loads the random
patches, so both kinds of partial surface are written.

The random pose is PIVOTS's own (its pipeline's `RigidDisplacementBlock`): exactly ±20° about a random axis through the
liver's mean position, then ±5 mm along each axis. Everything random in a sample (pose, patch, a random camera view,
noise) is drawn from the sample's number, so a sample can be made again.

About 22–27 MB per sample, written in 2–3 s (the full-resolution meshes are prepared once per case). Checked with
PIVOTS's own code, unchanged, on three s0050 samples (stage 1; the default view and two random ones): its
`DisplDataset` picks all three with its trainer's `data_filter` reading `statistics.pkl`, for each of the eight
inputs (camera or random patch, noisy or clean, with or without the pose), and `LiverSampleCombined.load` gives 2,500
pre-operative and intraoperative points with the ground-truth displacement as simulated (9.8 mm mean, 26.9 mm max;
23.9 mm mean with the pose). The tests repeat the sample filters.

### 9.2 Camera views (M6c)

A laparoscope goes in through the front abdominal wall (ports at the umbilicus, the epigastrium, under the right ribs)
and sees the front and lower surfaces of the liver; the back and the top lie against the diaphragm and are never seen.
`domain/camera.py`:

- **Pose, from the front.** Two angles from straight in front of the abdomen, in the patient frame so a view does not
  change when the table tilts: toward the patient's right (−60 to 60°) and toward the feet (−30 to 80°; a port at the
  umbilicus looks up at the liver from about 35–70°). The camera aims at the liver's centre plus two offsets, looks at
  the first surface point in that direction, and stands `distance` in front of it (PIVOTS: 50–200 mm). Roll turns the
  image; at 0 the patient's head is up. "Through the umbilicus" sets the angles toward the umbilical port.
- **Inside the abdomen.** The CT shows the wall without CO2. With the CO2 in, the front wall is lifted by
  `wall_lift` (assumed 30 mm), and the lens stays at least 15 mm (skin, fat, muscle) behind the lifted skin: a camera
  asked to stand farther away is moved closer (`FrontSkin`: the height of the CT's front skin on a 5 mm grid). Without
  this a straight-front view at 100 mm put the lens 4–10 cm outside the body.
- **The camera itself:** PIVOTS's: 70° across, 16:9 or 4:3, 960 pixels across; pinhole, OpenCV conventions.
- **What it sees:** the surface rendered into a depth buffer (numpy, perspective-correct); a vertex is seen if it is
  in the image, faces the camera (vertex normal) and nothing is nearer at its pixel; a triangle if its three corners
  are (as PIVOTS keeps them). On a sphere this matches a ray to every vertex (PIVOTS's method) to 0.01% of vertices; a
  second sphere in front hides the right part. 0.15–0.3 s on the full-resolution liver.
- **Not modelled in the window (as in PIVOTS):** other organs, the falciform ligament and tools hiding the liver;
  light and reflections; how a real stereo or depth camera fails. The batch generator adds all but the tools
  (section 9.3).

`domain/partial.py` repeats PIVOTS's pipeline (`SurfaceExtractionBlock`, `AddSurfaceNoiseBlock`) with the same
distributions, so the network gets the input it was designed for:
- **Random patch:** around a random point, keep the points least likely to be dropped (distance, normal angle, Perlin
  noise; random weights), 10–100 % of them.
- **Noise:** Perlin displacement up to 10 mm (frequency 10–70 per m), Gaussian 0–3 mm per point, then holes (points
  dropped where another Perlin noise is high, with the triangles on them). The Perlin noise is VTK's, ported to numpy
  (identical values). PIVOTS first subdivides its coarse surfaces 5–15 times; ours is already at the CT's 1.5 mm, as
  fine as theirs after subdividing, so it is not subdivided (the coverage estimate samples each triangle at seven
  points to match).

On s0050, from the default view (50° toward the feet, 120 mm) the camera sees 22% of the surface; straight from the
front the wall brings it to 44 mm and it sees 5%; through the umbilicus, 118 mm and 16%.

**In the window:** a Camera tab (generated controls): show the camera and colour what it sees (orange), look through
it (the 3D view becomes its view; a view key returns), through the umbilicus, and "a random view from the front for
each sample" (`camera.RANDOM_RANGES`). "Add to training set" uses this tab's view.

### 9.3 Batch generation (M6d)

`simapp batch` makes many training samples without the window (`simapp/batch.py`). Each **deformation** draws its
settings, runs the Final simulation in a worker process, and writes `views` camera views of it as samples:

| Drawn per deformation | Default |
|---|---|
| Surgical stage | 1, 2, 3 (chances 0.4, 0.3, 0.3) |
| Head-up / left-down tilt | 0–30° / −5–20° |
| Gas volume | 750–3000 ml |
| Young's modulus, Poisson ratio, ligament stiffness | from short lists: 3, 5, 8 kPa; 0.45, 0.49; ×0.5, 1, 2 |

- **Relative to supine.** The CT is the supine, loaded state (MODEL.md, section 1), so a sample's deformation is the
  surgical run minus the supine run of the same model: x_f1 = x_CT + (x_surgery − x_supine). The supine runs depend
  only on the material and ligament values, drawn from short lists, so the few references are run once and reused.
- **Views as in surgery** (`domain/training_view.py`), each drawn again until the camera sees at least 8 % of the image
  as liver and 3 % of the liver's surface (a surgeon moves the scope until the liver is in view):
  - *Through a port* (`domain/ports.py`): a site among those used in liver surgery (umbilical, supra-umbilical,
    right and left paramedian, epigastric, right subcostal, right flank; with jitter) on the front skin lifted by the
    CO2 (30–60 mm, assumed); the scope goes in toward a point of the liver that faces it, the lens 60–200 mm from it,
    past the abdominal wall and not inside the liver. A 30° scope (70 % of views) looks 30° off its shaft. The front
    of the abdomen is up in the image, turned by up to ±20°.
  - *Intrinsics:* field of view 55–95° across, 16:9, 4:3 or 5:4 images (900–960 pixels across), principal point
    within ±3 %, pixel aspect 0.98–1.02, a round image field in 40 % of views. Lens distortion is not modelled
    (undistorted images).
  - *Occluders* (`domain/occluders.py`): the gallbladder moves rigidly with the liver around it (absent in 10 %);
    stomach, colon, small bowel slide downhill with the tilt and sink away from the lifted wall by random amounts
    (each left out in 15 %; the retroperitoneal duodenum hardly moves); the muscle-and-bone wall, its soft front
    lifted by the CO2 but not over the ribs; the falciform ligament as a sheet from the liver to the lifted wall with
    the round ligament in its free edge (40 %; otherwise a stump of the round ligament). These are rules, not a
    model of the organs: they make the views less clean than PIVOTS's, which have no occluders.
- **Two partial surfaces per view:** PIVOTS's (the seen triangles of the full-resolution surface, PIVOTS's noise), and a
  depth map's (`domain/depth_cloud.py`): the liver's pixels back-projected, as real pipelines make point clouds
  (P2I-LReg), with their errors: depth noise growing with depth squared (0–1.5 mm at 100 mm) plus a floor, a smooth
  error across the image (0–4 mm at 100 mm), the mask a few pixels too large or small, the outline lost, glare holes
  where the surface faces the lens, blotches (0–25 %); at most 20,000 points. `camera_files` chooses which takes
  PIVOTS's camera file names (default `pivots`; `depth` to train PIVOTS on the depth style unchanged). Each sample also
  has `camera_view.npz` (depth, liver mask, which part is in front, the round field), for 2D checks.
- **Disk.** The deformation's volumes and surfaces (about 19 MB) are written once and hard-linked into its samples;
  `poses` random pre-operative poses (4.4 MB each) are shared among its views; each view adds about 2.5 MB. About
  70 MB per deformation of 10 views. On a disk that cannot hard-link (exFAT) the files are copied.
- **Resuming.** Every draw comes from the seed and the sample's number; `batch/manifest.jsonl` lists finished
  deformations, so a stopped batch continues where it stopped (only `workers` and `deformations` may change).
- **Commands:** `simapp batch init <config.yaml> <case_dir> ...`, `estimate` (samples, disk, time), `preview` (pictures
  of views on the CT shape, no simulation, seconds), `run [--workers N] [--limit N]`.

## 10. User interface

**Toolkit:** PySide6 (Qt) for the window, and PyVista (VTK) for the 3D view, in the same process as SOFA.

```
┌───────────────────────────────────────────────────────────────────────────────┐
│ Case: s0050 ▾   Quality: (•) Interactive ( ) Final   Preset: [Supine check ▾]  │
├──────────────────────┬────────────────────────────────────────┬───────────────┤
│ SCENE                │                                        │ READOUT       │
│  layers ☑ ☐ …        │                                        │ max / mean    │
│  cut-away ━━●━━      │             3D VIEW                    │ by region ▸   │
│  colour by [▾]       │   views: Front Right Left Top Below    │ buoyancy      │
│  overlays ☑ ☐ …      │   legend in the corner                 │ in gas        │
│  (•) table tilts     │                                        │               │
│  ( ) patient fixed   │                                        │               │
│ PHYSICS (generated)  │                                        │ leak          │
│  ▸ Patient position  │                                        │ settled ✓     │
│  ▸ CO2               │                                        │ SNAPSHOTS     │
│  ▸ Surroundings      │                                        │  A: stage 1   │
│  ▸ Collision         │                                        │  B: stage 3   │
│  ▸ Supports ▾ stage1 │                                        │  [compare A/B]│
│    (region list)     │                                        │  [export]     │
│  ▸ Liver material    │  [▶ Run] [⏸] [⟲ Reset]  t 2.3 s 8 st/s │               │
│  ▸ Solver            │  [Compute Final ▸]  ━━━━━━━━━━ 40 %    │               │
└──────────────────────┴────────────────────────────────────────┴───────────────┘
```

**Physics panels**
- Generated from the `Parameter` declarations: a slider with a number box for ranges, a checkbox for on/off, a drop-down
  for choices.
- Each control shows its unit. Its tooltip gives the source.
- RESTART and PREPARE controls are marked: changing one asks "Restart from the CT?".

**3D view: the patient lies on a bed**

Every case opens the same way, whatever dataset it came from. The loaders guarantee one patient frame (section 5,
`load` step), so the display can always place the patient like this:
- the bed is underneath, the patient lies on their back on it, and the front faces up;
- the floor is horizontal and gravity points straight down the screen;
- the starting camera is the surgeon's view: from the patient's right side, slightly above, as if standing next to
  the operating table.

Two coordinate frames, kept separate:

| Frame | Fixed to | Used for |
|---|---|---|
| Patient frame (x patient's right, y front, z head) | the body | all data and all physics; gravity is expressed in it |
| Room frame (floor horizontal, gravity down the screen) | the operating room | the display only |

**Tilting the table.** Two display modes; the physics is identical in both:
- **A. Table tilts (default).** Head-up and side tilts rotate the bed and the patient together in the room. Gravity
  keeps pointing down the screen, the gas collects at the top of the screen, and you see the table move as in the
  operating room.
- **B. Patient fixed (toggle).** The patient and bed stay flat, and the gravity arrow and gas level rotate instead.
  This is the current Blender scene; it's handy for comparing two snapshots side by side, because the liver doesn't
  move on screen when only the tilt differs.

**Camera and tools:**
- Orbit, pan and zoom with the mouse.
- View buttons and keys 1–6:
  - Surgeon's view (default);
  - Above: looking down at the patient's front, head at the top of the screen, patient's right on screen left, the
    radiology convention;
  - Right side;
  - Left side;
  - Head end;
  - Feet end.

  The viewing direction follows the bed when the table tilts, so "Above" stays perpendicular to the bed. The
  screen's up stays the room's up (except in "Above", where the head stays at the top), so gravity points down the
  screen and the tilt is visible. (Found in M4: a camera that turned fully with the bed hid the tilt.)
- Cut-away slider: a clipping plane parallel to the bed that removes the front of the body (the skin, abdominal wall
  and ribs above it), so the organs are visible from above.
- The CT-position liver as an optional wireframe.

**Updating the liver live**
- The liver mesh is created once. Each new state only replaces its point coordinates and scalars, so there is no
  re-creation per frame.
- Anatomy meshes are created once per case.

**Supports panel** (version 1): the list of support regions, each with its kind, an on/off switch, its stiffness and
its provenance. Clicking a region highlights it on the liver. **Support editor** (version 1.1): adds draw, edit and
delete tools to that panel (section 6.8).

**Keys:** Space = run/pause, R = reset, S = snapshot, 1–6 = views, T = table tilts / patient fixed, C = cycle colour-by.

**Errors** (instability, missing masks, a failed preparation step) appear in the status bar, with details in a log
panel. The app never crashes because of a physics failure.

### Defaults at a glance

What you get when a case opens and nothing has been changed. The `Parameter` declarations in the code are the only
source of these values; this table is a reader's summary. Rows marked **new** were decided with this table and were
not set elsewhere in the plan.

| Area | Default | Notes |
|---|---|---|
| **Start-up** | | |
| Quality | Interactive | switch to Final, or "Compute Final" for results |
| Preset on load (**new**) | Supine check, anatomical supports (stage 1) | the CT position; nothing runs until you press Run |
| Simulation on load (**new**) | built and Ready, not running | the liver shows at its CT shape |
| **Display** | | |
| Patient placement | lying on their back on a bed, front up | for every dataset |
| Table tilt display | A: table tilts | toggle B: patient fixed |
| Camera | surgeon's view (patient's right side, slightly above) | keys 1–6 for the others |
| Visible layers (**new**) | liver, other organs, vessels, bones, abdominal wall, diaphragm, bed | hidden: small bowel and heart (they block the view); skin shown faint |
| Cut-away (**new**) | front opened down to the level of the liver's centre | slider |
| Liver colour (**new**) | displacement from the reference, fixed scale 0–20 mm | fixed so runs are comparable; "auto scale" toggle |
| CT-position wireframe (**new**) | on | |
| Overlays (**new**) | gravity arrow on; gas level and region on when CO2 is on; support regions faint; contact points off | |
| **Physics** (section 6) | | |
| Liver | E 5 kPa, ν 0.45, 1060 kg/m³, corotational | |
| Patient position | supine: head-up 0°, side tilt 0°, g 9.81 | the surgery presets use 20° head-up, 10° left-down |
| Collision | on; 300 contact points (Interactive), 3000 (Final) | |
| Surroundings | on; density from the CT (969 kg/m³ for s0050) | |
| CO2 | off; 1500 ml when switched on | |
| Supports | anatomical regions, stage 1 (all on) | "IVC pins" as a preset |
| Solver | dt 0.05 s, ramp 1 s, stop when settled (below 1 mm/s for 0.5 s), max 4 s | |
| **Comparison** | | |
| Reference (**new**) | the CT shape | presets that need "vs supine" set the supine run as reference automatically |
| **Units shown** | mm, degrees, kPa, N/m, ml, kg/m³ | stored in SI internally (m, Pa, N/m, m³) |
| **Where files go** | cache: `SimulationApp/cache/`; runs and exports: `SimulationApp/runs/` | both git-ignored |

---

## 11. Command line (batch runs)

```
simapp prepare  <case_dir> [--quality final|interactive]
simapp presets                                    # list presets and their parameters
simapp run      <case_dir> --preset surgery_stage1 [--quality final] [--set co2.gas_ml=3000 ...] [--out runs/]
simapp report   runs/<run_id>                     # Markdown table like report.md
```

- **What a run writes:** its config, the code version, library versions and the case cache key, so it can be
  repeated. Since M6 also the coordinate frame (units, axes, the liver-centred origin and its CT position), where
  each part of the case came from, and the surface triangles with what each point touches, so a run folder can be
  drawn and compared without its case. The window's Compute Final writes the same folder.
- **Replacing the old scripts:** the command line replaces `scene/sim_prep.py`, `sim_gravity.py` and `sim_report.py`.
  The old scripts stay in `registration-coding` until the regression tests pass.

---

## 12. Testing

### How accuracy is judged

"Inaccurate" always means "different from something trusted more". There are four comparisons, and they answer
different questions. This plan is about the simulation itself. Whether data from it improves any downstream use (such
as registration) is deliberately out of scope for now.

| Comparison | Question | How | Where in the plan |
|---|---|---|---|
| Interactive against Final | Is the draft close enough? | Shape difference ≤ 2 mm (p95), rigid leak ≤ 2 % | sections 8, 13 (M7) |
| Final against a finer Final | Is the maths solved accurately? (verification) | Convergence: ≤ 1 mm change with a finer mesh or more contact points; physics checks (Archimedes, supine check, no rigid leak) | sections 8, 12 |
| Final against today's scripts | Did the rebuild change anything? | The acceptance table | section 1 |
| Final against real patients | Is the model right? (validation) | Today: literature ranges (7.7–12.6 mm laparoscopic surface deformation; known gap: 45 mm movement toward the head with the diaphragm). Later: paired pre-op and intra-op images of the same patient. | sections 14, 16 |

### Test levels

| Level | What | Examples | Speed |
|---|---|---|---|
| Unit (domain) | Pure maths | gravity direction for 0°/90° cases; gas level for points in a box; **hydrostatic force on a closed sphere equals ρ·g·V (Archimedes)**; uniform pressure gives zero net force; pull-only switching; metrics on known displacements | < 1 s each |
| Case | Pipeline on a synthetic phantom (a sphere "liver" in a box "abdomen" with a slab "kidney") | meshes are closed; tetrahedra have no inverted elements; regions land where expected; cache re-runs only changed steps | seconds |
| Engine | SOFA smoke and stability | each module builds and runs 10 steps; **per-node spring stiffness is never used (regression for the blow-up)**; **no contact point on a fixed node**; a neutrally buoyant liver in contents of equal density doesn't drift | ≤ 1 min |
| Regression | The acceptance table (section 1) on s0050 at Final quality | marked `slow`; run before a release | ~1 h in parallel |
| Verification | Convergence of Final (section 8): mesh 8 against 6 mm, contact points 1,500 against 3,000, on the supine check and stage 1 | marked `slow`; run in M3 and whenever the mesh or contact defaults change | ~1–2 h in parallel |
| Draft gap | Interactive against Final on every preset: shape difference, rigid leak, soft indentation | marked `slow`; run in M7 | ~1 h |
| App | Window smoke (pytest-qt) | opens; loads a prepared case; runs 10 Interactive steps; a slider change reaches the engine; snapshot and compare work | seconds |

Supports and validity tests:
- a `SurfacePatch` maps to the same surface area on the Interactive and Final meshes (within one element);
- each support kind behaves as specified (Fixed doesn't move; Ligament is slack when pushed toward its anchor;
  Soft contact is free when lifting off);
- a Soft-contact region removes exactly the rigid triangles within its clearance;
- the "nothing attaches the liver" rule blocks Run;
- the "IVC pins" and "stage 1" presets, expressed as region lists, still pass the acceptance table.

Tests run with the same Python as the app (the SOFA environment).

---

## 13. Milestones

Each milestone ends with something you can use and a check that it works.

| # | Milestone | Contents | Done when |
|---|---|---|---|
| M0 | Set-up | Folder, `pyproject.toml`; install nibabel, scikit-image, pyvista, pyvistaqt, PySide6 and pytest-qt into the SOFA environment; check that SOFA still imports and that SOFA, Qt and VTK run in one process; interfaces (`ports/case_provider.py`, `ports/backend.py`, `engine/modules/base.py`, `domain/params.py`, `domain/types.py`) with no logic; an import-rule test that fails if `engine/` imports `case/` or `engine/sofa/`; `MODEL.md` | `pytest` runs; an empty window opens; SOFA steps a cube inside that window's process |
| M1 | Domain + case preparation | Port A1–A8 into steps with caching and both quality levels; replace open3d with VTK simplification | Prepared s0050 matches today's files (volumes, counts, regions within tolerance); phantom tests pass |
| M2 | Engine core | `SofaBackend`, Simulator (no UI), modules: material, solver, position, collision, surroundings (moved here from M3: the supine check needs it), and `RegionSupport` with Fixed regions (the "IVC pins" preset); provenance; validity rules; command line `run` | Presets "no collision", "no support (800 pts)" and "supine check" match the acceptance table |
| M3 | Remaining physics | CO2, the remaining support kinds (Spring, Ligament, Soft contact) with the automatic regions, stage presets, reference comparison | The whole acceptance table passes from the command line, and Final passes the convergence checks (section 8), or is refined until it does |
| M4 | Viewer | Window, 3D view, anatomy layers, cut-away, views, static liver | Looks like the Blender scene; rotates smoothly |
| M5 | Live simulation | Physics process, run/pause/reset, generated physics panels, supports panel (switch, stiffness, provenance), live liver, colour maps, overlays, readout | Each setting can be changed while running, with a visible effect |
| M6 | Snapshots and Final | Snapshots, compare and difference colouring, export, "Compute Final" with progress | The stage 3 vs stage 1 difference view; exported files match the command-line output |
| M6b | Training data export | Full-resolution meshes carried through the deformation; PIVOTS layout (volumes with displacement, CT-resolution surfaces), the rotations (the liver's rigid part, the table, a random pose); "Add to training set" | A sample loads with PIVOTS's own loading steps; f0 + displacement = f1 |
| M6c | Camera views | A laparoscope from the front of the abdomen (two angles, distance, aim, roll; kept inside the CO2-lifted wall), what it sees by depth buffer, PIVOTS's random patch and noise, PIVOTS's flat statistics and `statistics.pkl`; the Camera tab | Visibility matches a ray to every vertex on spheres; PIVOTS's sample filters pass on the exported statistics; the camera's points project inside its image |
| M6d | Batch generation | `simapp batch`: deformations drawn over stage, tilt, gas, stiffness, minus the supine reference; views through ports with varied intrinsics, occluders (organs, wall, ligaments), PIVOTS's and a depth map's partial surfaces; shared files by hard link; resumable | Views through a port look at the liver at the scope's angle; occluders hide what is behind them; the depth cloud lies on the surface; samples pass PIVOTS's filters in both styles; the plan is reproducible and reuses references |
| M7 | Interactive speed and accuracy | Measure and tune the Interactive level (mesh size, contact-point count and weighted placement); `PERFORMANCE.md` with speed and the gap to Final per preset | ≥ 5 steps/s with collision on, **and** on every preset: shape difference to Final ≤ 2 mm (p95) and rigid leak ≤ 2 %. Otherwise a documented fallback (section 8) |
| v1 | Release | README, the acceptance table re-run, tag | All of the above |
| M8 | Support editor (v1.1) | `SurfacePicker` (point, brush, lasso, geodesic radius); editor panel; `AddRegion` / `EditRegion` / `RemoveRegion`; anchors; user-drawn provenance | A region drawn on the Interactive mesh holds the liver identically on the Final mesh; redrawing the left triangular by hand reproduces stage 1 within tolerance |

After that, see section 16.

---

## 14. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| The Interactive level is too slow with collision on | Not "real time" | Measure in M2/M7; coarser mesh; fewer contact points; cheaper approximate contact for Interactive only |
| The Interactive level is too inaccurate: the liver leaks into neighbours through sparse contact points (as the 800-point run did, 8.6 %), or is too stiff from coarse tetrahedra | Misleading drafts | Rigid leak shown live; weighted contact-point placement; shape difference to Final measured per preset and shown next to the quality switch; limits in M7; fallbacks in section 8. Final results are never affected. |
| Final itself is not fine enough (never checked so far) | Every result, and the reference for the draft, carries a numerical error | Convergence checks in M3 (section 8); refine Final if they fail |
| Intended soft-neighbour indentation counted as leak | Good runs judged as failures | Leak split into rigid leak (error) and soft indentation (expected, checked against the layer thickness) |
| SOFA and Qt/VTK conflict in one process | App can't run | Tested first, in M0. Fallback: run SOFA in a child process with shared-memory state |
| SOFA's Python bindings need numpy 1.26 | Newer libraries may require numpy 2 | Pin numpy 1.26; choose scikit-image/pyvista versions that support it (checked in M0) |
| open3d unavailable or conflicting in this environment | Mesh simplification missing | Use VTK quadric decimation (VTK is already installed). Small mesh differences are allowed for in the tolerances. |
| SOFA objects touched from two threads | Random crashes | Only the physics process touches SOFA; the window gets copies |
| Results drift from today's scripts | Can't trust the app | Regression table; keep the old scripts until it passes |
| Parameters live in two places again | Inconsistency | Single `Parameter` declaration is the only source; presets and configs refer to it by name |
| User-drawn supports look as authoritative as measured ones | Misleading results or training data | Provenance on every region, shown in the window and saved in every export |
| A region drawn on one mesh doesn't fit the other quality level | Different behaviour at Interactive and Final | Regions are stored as surface patches and mapped per mesh; tested (section 12) |

---

## 15. Decisions

| Decision | Choice | Why |
|---|---|---|
| Window toolkit | **PySide6 (Qt) + PyVista (VTK)**, desktop; SOFA in a separate physics process (below) | Live updates without streaming; VTK is built for medical meshes; mature and open source. The window is the outermost adapter, so a later move (e.g. to 3D Slicer or a browser) rewrites only `app/`. |
| Repository | Its own public repository, github.com/KhoaLeQuangMinh/SimulationApp | No patient-derived data, cache or runs are ever committed (`.gitignore`); nothing from LLR-LUS |
| Licence | **MIT** | Anyone may reuse the code with credit. TotalSegmentator data (CC BY 4.0) is credited in the README. |
| Where the physics runs | **A separate process** (decided in M5) | SOFA holds Python's global lock while it steps (another thread got 4 % of its time), so a thread would freeze the window. A process keeps the window responsive and survives a SOFA crash. |
| Old scripts | `registration-coding/scene/` stays unchanged until the app reproduces today's results (acceptance table), then is marked as replaced | Keeps a working reference |

---

## 16. Roadmap after version 1

| Order | Item | What it adds |
|---|---|---|
| 1 | **Support editor** (v1.1, M8) | Draw your own support regions (section 6.8); the surface picker that tools reuse |
| 2 | **Liver-only inputs** | Cases with only a liver: **(a)** run TotalSegmentator on the CT if it exists (restores everything, all `MEASURED`); **(b)** atlas transfer from reference patients (`AtlasRegionSource`; regions reliable, collision boundary approximate, `TRANSFERRED`); **(c)** defaults and the support editor for the rest. Each preparation step gets these as alternative strategies; the pipeline picks the best the input allows. |
| 3 | **Tools** | Ultrasound probe, retractor, grasper as rigid moving shapes through ports on the skin; position control with force limits |
| 4 | Patient-specific kidney fat | Fat thickness measured from the CT instead of 15 mm |
| 5 | Moving diaphragm and wall | Toward the 45 mm movement toward the head measured in humans |
| 0 | **Batch generation** (done: M6d, section 9.3) | Next for the data: more cases (TotalSegmentator CTs prepared with `simapp prepare`); tools in the view |
| 6 | Contact that covers the whole surface | Replace sampled contact points by a method that also holds the surface between them (a distance field of the allowed space, or triangle-based collision), so stage 1 converges (section 8 result) |
