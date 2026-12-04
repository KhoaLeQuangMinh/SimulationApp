# SimulationApp: diagrams

These diagrams belong to [PLAN.md](PLAN.md). They are written in Mermaid, which GitHub draws automatically. In VS Code,
install the "Markdown Preview Mermaid Support" extension and open the Markdown preview.

1. [Class diagrams](#1-class-diagrams): architecture, engine and modules, commands, case preparation, user interface,
   data types, support regions
2. [Use case diagram](#2-use-case-diagram)
3. [Activity diagrams](#3-activity-diagrams): a working session, one simulation step, and drawing a support region
4. [State machines](#4-state-machines): the simulator, a Final-quality job, a support region, and the support editor

---

## 1. Class diagrams

### 1.1 Architecture: ports, adapters and the composition root

The engine depends only on the two interfaces (ports). The composition roots (`AppMain`, `CliMain`) create the real
adapters and hand them in. Tests hand in fakes instead.

```mermaid
classDiagram
    direction LR
    class SimulationSession {
        +apply(command)
        +tick()
        publishes Frame
    }
    class Simulator {
        -backend : PhysicsBackend
        -cases : CaseProvider
        -registry : ModuleRegistry
        +build(values)
        +step()
        +state() SimState
    }
    class PhysicsBackend {
        <<interface>>
        +build(spec)
        +step(dt)
        +positions()
        +surface_positions()
        +velocities()
        +set_gravity(g)
        +set_surface_forces(f)
        +set_spring_group(name, nodes, stiffness)
        +set_material(young, poisson)
        +reset()
    }
    class CaseProvider {
        <<interface>>
        +available_cases()
        +preparation_parameters()
        +is_prepared(ref, quality, values)
        +prepare(ref, quality, values, progress) PreparedCase
    }
    class SofaBackend {
        <<adapter>>
    }
    class FakeBackend {
        <<test double>>
    }
    class PipelineCaseProvider {
        <<adapter>>
    }
    class FixtureCaseProvider {
        <<test double>>
    }
    class AppMain {
        <<composition root>>
    }
    class CliMain {
        <<composition root>>
    }
    class ModuleRegistry

    SimulationSession --> Simulator : drives (physics process)
    Simulator --> PhysicsBackend : uses
    Simulator --> CaseProvider : uses
    Simulator --> ModuleRegistry : uses
    PhysicsBackend <|.. SofaBackend
    PhysicsBackend <|.. FakeBackend
    CaseProvider <|.. PipelineCaseProvider
    CaseProvider <|.. FixtureCaseProvider
    AppMain ..> SofaBackend : creates
    AppMain ..> PipelineCaseProvider : creates
    AppMain ..> Simulator : injects adapters
    CliMain ..> SofaBackend : creates
    CliMain ..> PipelineCaseProvider : creates
    CliMain ..> Simulator : injects adapters
```

### 1.2 Engine and physics modules

Every physics force is a module. A module implements only the small interfaces it needs (interface segregation).
Everything that holds the liver at places on its surface is one `RegionSupport`, which runs a list of support regions
(diagram 1.7). The table below the diagram lists which module implements which interface.

```mermaid
classDiagram
    direction TB
    class ParameterProvider {
        <<interface>>
        +parameters() list~Parameter~
    }
    class SceneContributor {
        <<interface>>
        +contribute(scene, case, values)
    }
    class StepHook {
        <<interface>>
        +before_step(ctx)
    }
    class OverlayProvider {
        <<interface>>
        +overlays(state, case) list~OverlaySpec~
    }
    class MetricProvider {
        <<interface>>
        +metrics(state, case) dict
    }
    class RequirementProvider {
        <<interface>>
        +requires(values) set~str~
    }
    class ModuleRegistry {
        +register(module)
        +modules() list
    }
    class ValidityRules {
        +check(config, case) list~Problem~
    }
    class LiverMaterial
    class SolverSettings
    class PatientPosition
    class Collision
    class Surroundings
    class Co2
    class SupportModel {
        <<interface>>
    }
    class RegionSupport {
        -regions : SupportSet
        -behaviours : dict~SupportKind, SupportBehaviour~
    }

    ModuleRegistry o-- LiverMaterial
    ModuleRegistry o-- SolverSettings
    ModuleRegistry o-- PatientPosition
    ModuleRegistry o-- Collision
    ModuleRegistry o-- Surroundings
    ModuleRegistry o-- Co2
    ModuleRegistry o-- SupportModel
    SupportModel <|.. RegionSupport
    ParameterProvider <|-- SupportModel
    SceneContributor <|-- SupportModel
    StepHook <|-- SupportModel
    OverlayProvider <|-- SupportModel
    MetricProvider <|-- SupportModel
    RequirementProvider <|-- SupportModel
    ValidityRules ..> ModuleRegistry : checks before Run
```

| Module | Parameters | Scene contribution | Step hook | Overlay | Metrics | Requires | Uses domain maths |
|---|---|---|---|---|---|---|---|
| LiverMaterial | ✓ | elastic body | – | – | – | liver tetrahedra | – |
| SolverSettings | ✓ | solver, ramp | – | – | settled | – | – |
| PatientPosition | ✓ | – | sets gravity | gravity arrow | – | – | `gravity` |
| Collision | ✓ | contact points + container | – | contact points | active contacts | collision boundary | – |
| Surroundings | ✓ | surface force target | pressure forces | pressure colours | buoyancy share | contents density (default allowed) | `hydrostatic` |
| Co2 | ✓ | – | gas level → dry surface | gas level, gas region, port | surface in gas | gas space (else: set the level directly) | `gas`, `hydrostatic` |
| RegionSupport | ✓ (per region) | fixed nodes, spring groups, container cut-outs under soft contacts | switch pull-only / press-only regions | region patches | load and active nodes per region | support regions (any provenance) | `attachments`, `patches` |

Surroundings and Co2 share one surface-force target: Co2 supplies the gas level, and Surroundings computes the forces
with it. They talk through `StepContext`, not to each other directly.

### 1.3 Commands: the only way to talk to the simulator

```mermaid
classDiagram
    direction LR
    class Command {
        <<interface>>
        +apply(simulator)
    }
    class CommandQueue {
        +put(command)
        +drain() list~Command~
    }
    class LoadCase {
        +ref
    }
    class Prepare {
        +quality
    }
    class Build
    class Run
    class Pause
    class Reset
    class SetValues {
        +changes
    }
    class ApplyPreset {
        +name
    }
    class TakeSnapshot {
        +label
    }
    class SetReference {
        +snapshot
    }
    class Export {
        +snapshot
        +what
    }
    class ComputeFinal
    class AddRegion {
        +region : SupportRegion
    }
    class EditRegion {
        +name
        +changes
    }
    class RemoveRegion {
        +name
    }

    Command <|.. LoadCase
    Command <|.. Prepare
    Command <|.. Build
    Command <|.. Run
    Command <|.. Pause
    Command <|.. Reset
    Command <|.. SetValues
    Command <|.. ApplyPreset
    Command <|.. TakeSnapshot
    Command <|.. SetReference
    Command <|.. Export
    Command <|.. ComputeFinal
    Command <|.. AddRegion
    Command <|.. EditRegion
    Command <|.. RemoveRegion
    CommandQueue o-- Command
```

### 1.4 Case preparation (the adapter behind CaseProvider)

```mermaid
classDiagram
    direction LR
    class CaseProvider {
        <<interface>>
    }
    class PipelineCaseProvider {
        +prepare(ref, quality, values, progress) PreparedCase
    }
    class Pipeline {
        +run(targets, values, progress)
        -order() list~PrepStep~
    }
    class Cache {
        +key(case, step, params, inputs, version)
        +load(key)
        +store(key, output)
    }
    class PrepStep {
        <<interface>>
        +name
        +requires
        +parameters()
        +run(inputs, values, progress) StepOutput
    }
    class CaseVolume {
        +ct
        +affine
        +mask(name)
        +to_world(ijk)
    }
    class PreparedCase {
        <<domain>>
    }

    CaseProvider <|.. PipelineCaseProvider
    PipelineCaseProvider --> Pipeline
    PipelineCaseProvider --> Cache
    PipelineCaseProvider ..> PreparedCase : returns
    Pipeline o-- PrepStep
    Pipeline --> Cache
    PrepStep ..> CaseVolume : reads
    PrepStep <|.. LoadStep
    PrepStep <|.. BodyStep
    PrepStep <|.. WallStep
    PrepStep <|.. DiaphragmStep
    PrepStep <|.. AbdomenStep
    PrepStep <|.. AnatomyMeshesStep
    PrepStep <|.. LiverSurfaceStep
    PrepStep <|.. LiverTetraStep
    PrepStep <|.. LabelsStep
    PrepStep <|.. ContainerStep
    PrepStep <|.. IvcNodesStep
    PrepStep <|.. RegionsStep
    PrepStep <|.. SurroundingsStep
    PrepStep <|.. LandmarksStep
    PrepStep <|.. LeakMapStep
```

### 1.5 User interface

The window never touches SOFA. It sends commands to the physics process and draws the Frames it receives (engine/session.py; a process, not a thread, because SOFA holds Python's global lock while it steps).

```mermaid
classDiagram
    direction LR
    class MainWindow
    class SimulationClient {
        <<window side>>
        +submit(command)
        signal frame(Frame)
        signal stopped(message)
    }
    class PhysicsProcess {
        <<process>>
        serve(commands, frames)
    }
    class SimulationSession
    class Simulator
    class Viewport {
        +show_case(case)
        +set_view(name)
        +set_cutaway(height)
        +set_tilt(head_up, left_down)
        +set_table_tilts(on)
        +set_layer_visible(name, on)
    }
    class Frames {
        <<pure, no Qt>>
        +patient_to_room(head_up, left_down)
        +camera(view, rotation)
        +cut_plane(rotation, height)
    }
    class AnatomyActors {
        +add_anatomy(case)
    }
    class LiverView {
        +update(positions, scalars)
        +set_ct_shape_visible(on)
    }
    class CaseLoader {
        <<QThread>>
        signal progress(step, fraction)
        signal loaded(PreparedCase)
        signal failed(message)
    }
    class CaseProvider {
        <<port>>
    }
    class OverlayLayer {
        +draw(overlay_specs)
    }
    class ColorMaps
    class ParamPanel {
        +build(parameters)
    }
    class ScenePanel
    class ReadoutPanel
    class SnapshotPanel {
        +take, show, compare
        +use as reference, export
        +add to training set
    }
    class CameraPanel {
        +angles, distance, aim, roll, field of view
        +show what it sees, look through it
        +through the umbilicus, random view per sample
    }
    class CameraLayer {
        +update(camera)
    }
    class FinalJob {
        <<window side>>
        +start(RunRequest)
        +cancel()
        signal finished(run folder)
    }
    class RunBar
    class SupportsPanel {
        +list regions
        +toggle, stiffness, provenance
    }
    class SupportEditorPanel {
        <<v1.1>>
        +draw()
        +assign_kind()
        +set_anchor()
    }
    class SurfacePicker {
        <<v1.1, reused by tools>>
        +pick_point()
        +brush(radius)
        +lasso()
        +within(point, mm) SurfacePatch
    }

    MainWindow *-- Viewport
    MainWindow *-- ParamPanel
    MainWindow *-- ScenePanel
    MainWindow *-- ReadoutPanel
    MainWindow *-- SnapshotPanel
    MainWindow *-- CameraPanel
    Viewport *-- CameraLayer
    MainWindow --> FinalJob : Compute Final
    FinalJob ..> PhysicsProcess : a second process running the command line's run_preset
    MainWindow *-- RunBar
    MainWindow *-- SupportsPanel
    SupportsPanel *-- SupportEditorPanel
    SupportEditorPanel --> SurfacePicker
    SurfacePicker --> Viewport : reads clicks on the liver
    SupportEditorPanel ..> SimulationClient : AddRegion / EditRegion / RemoveRegion
    MainWindow --> SimulationClient : commands / frames
    SimulationClient --> PhysicsProcess : two queues
    PhysicsProcess *-- SimulationSession
    SimulationSession --> Simulator : owns
    MainWindow --> CaseLoader : opens a case
    CaseLoader --> CaseProvider : prepare(), off the UI thread
    Viewport --> Frames
    Viewport *-- AnatomyActors
    Viewport *-- LiverView
    Viewport *-- OverlayLayer
    LiverView --> ColorMaps
```

### 1.6 Data types (domain, plain data)

```mermaid
classDiagram
    direction LR
    class PreparedCase {
        +ref
        +quality
        +anatomy : dict~str, Mesh~
        +liver_surface : Mesh
        +liver_volume : TetMesh
        +labels : SurfaceLabels
        +container : Mesh
        +support_regions : SupportSet
        +contents_density
        +gas_points
        +landmarks
        +leak_map
        +provenance : dict~str, Provenance~
    }
    class Provenance {
        <<enumeration>>
        MEASURED
        TRANSFERRED
        DEFAULT
        USER_DRAWN
        UNAVAILABLE
    }
    class Mesh {
        +vertices
        +triangles
    }
    class TetMesh {
        +nodes
        +tetrahedra
        +surface_nodes
    }
    class SurfaceLabels {
        +classes
        +names
    }
    class SupportSet {
        +regions : list~SupportRegion~
    }
    class Parameter {
        +module
        +name
        +label
        +unit
        +default
        +range
        +kind : ParamKind
        +source
    }
    class ParamKind {
        <<enumeration>>
        LIVE
        RESTART
        PREPARE
    }
    class SimulationConfig {
        +values : dict
        +support_regions : SupportSet
        +to_json()
        +from_json()
    }
    class SimState {
        +time
        +surface_positions
        +max_speed
        +settled
        +diagnostics
        +metrics
        +overlays
    }
    class Snapshot {
        +label
        +state : SimState
        +config : SimulationConfig
    }

    PreparedCase *-- Mesh
    PreparedCase *-- TetMesh
    PreparedCase *-- SurfaceLabels
    PreparedCase *-- SupportSet : automatic regions
    PreparedCase --> Provenance
    SimulationConfig *-- SupportSet : the scenario's regions
    Parameter --> ParamKind
    Snapshot *-- SimState
    Snapshot *-- SimulationConfig
```

### 1.7 Support regions: where they come from and how they behave

*Where* (region sources) and *how* (support kinds) are separate. Any source feeds the same `RegionSupport`, and every
region behaves according to its kind, whatever its source. Regions are stored as surface patches, not node numbers, so
they fit both quality levels.

```mermaid
classDiagram
    direction LR
    class SupportRegion {
        +name
        +kind : SupportKind
        +patch : SurfacePatch
        +enabled
        +stiffness
        +anchor
        +clearance_mm
        +provenance : Provenance
    }
    class SupportKind {
        <<enumeration>>
        FIXED
        SPRING
        LIGAMENT
        SOFT_CONTACT
    }
    class SurfacePatch {
        +surface_points
        +weights
        +to_nodes(mesh) nodes, weights
    }
    class SupportSet {
        +regions : list~SupportRegion~
        +preset(name) SupportSet
    }
    class RegionSource {
        <<interface>>
        +regions(case) list~SupportRegion~
    }
    class SegmentationRegionSource {
        <<case adapter, v1>>
    }
    class AtlasRegionSource {
        <<case adapter, after v1>>
    }
    class UserDrawnRegionSource {
        <<support editor, v1.1>>
    }
    class DefaultRegionSource
    class RegionSupport {
        +contribute(scene, case, values)
        +before_step(ctx)
    }
    class SupportBehaviour {
        <<interface>>
        +contribute(region, scene)
        +active_nodes(region, displacement)
    }
    class FixedBehaviour
    class SpringBehaviour
    class LigamentBehaviour
    class SoftContactBehaviour

    SupportSet o-- SupportRegion
    SupportRegion --> SupportKind
    SupportRegion *-- SurfacePatch
    RegionSource <|.. SegmentationRegionSource
    RegionSource <|.. AtlasRegionSource
    RegionSource <|.. UserDrawnRegionSource
    RegionSource <|.. DefaultRegionSource
    RegionSource ..> SupportRegion : creates
    RegionSupport --> SupportSet : runs
    RegionSupport --> SupportBehaviour : one per kind
    SupportBehaviour <|.. FixedBehaviour
    SupportBehaviour <|.. SpringBehaviour
    SupportBehaviour <|.. LigamentBehaviour
    SupportBehaviour <|.. SoftContactBehaviour
```

---

## 2. Use case diagram

Mermaid has no use-case diagram type, so this one is drawn as a flowchart. Actors are on the left, use cases are
rounded boxes, and dashed arrows are «include» / «extend» relations. Use cases marked v1.1 come with the support editor.

```mermaid
flowchart LR
    R(["👤 Researcher<br/>(window)"])
    B(["👤 Batch user / script<br/>(command line)"])

    subgraph APP["SimulationApp"]
        direction TB
        subgraph SETUP["Set up"]
            UC1(["Load a case"])
            UC2(["Prepare a case<br/>(Interactive / Final)"])
            UC3(["Apply a preset<br/>(IVC pins, supine check,<br/>CO2, stages 1-3)"])
        end
        subgraph SUP["Supports"]
            UC15(["Switch / stiffen<br/>support regions"])
            UC16(["Draw or edit a support region<br/>(v1.1)"])
            UC17(["Pick on the liver surface<br/>(v1.1)"])
        end
        subgraph SIM["Simulate"]
            UC4(["Adjust physics settings<br/>(position, CO2, contents,<br/>collision, material)"])
            UC5(["Run / pause / reset"])
            UC18(["Check validity"])
            UC6(["Compute Final quality<br/>in the background"])
        end
        subgraph LOOK["Inspect"]
            UC7(["View the 3D scene<br/>(layers, cut-away, views)"])
            UC8(["Choose colour map<br/>and overlays"])
            UC9(["Read live measurements<br/>and provenance"])
            UC10(["Take a snapshot"])
            UC11(["Compare two snapshots"])
        end
        subgraph OUT["Output"]
            UC12(["Export meshes, states,<br/>config, metrics, provenance"])
            UC13(["Generate a report"])
            UC14(["Run a preset in batch"])
        end
    end

    R --- UC1
    R --- UC3
    R --- UC15
    R --- UC16
    R --- UC4
    R --- UC5
    R --- UC6
    R --- UC7
    R --- UC8
    R --- UC9
    R --- UC10
    R --- UC11
    R --- UC12
    B --- UC14
    B --- UC13
    B --- UC2

    UC1 -.->|"«include»"| UC2
    UC5 -.->|"«include»"| UC2
    UC5 -.->|"«include»"| UC18
    UC16 -.->|"«include»"| UC17
    UC16 -.->|"«include»"| UC18
    UC11 -.->|"«include»"| UC10
    UC14 -.->|"«include»"| UC3
    UC14 -.->|"«include»"| UC12
    UC6 -.->|"«extend»"| UC5
    UC13 -.->|"«include»"| UC12
```

---

## 3. Activity diagrams

### 3.1 A working session

Each box is tagged with who does it, and colour-coded: user (yellow), window (blue), engine (green), adapters, which
means preparation and SOFA (grey).

```mermaid
flowchart TB
    classDef user fill:#fff4c2,stroke:#b59a1a,color:#222
    classDef win fill:#dbe9ff,stroke:#3d6db5,color:#222
    classDef eng fill:#dcf3dc,stroke:#3a8a3a,color:#222
    classDef ada fill:#ececec,stroke:#777,color:#222

    start([Start]):::user --> u1["USER: choose case and quality"]:::user
    u1 --> w1["WINDOW: send LoadCase + Prepare"]:::win
    w1 --> e1{"ENGINE: prepared<br/>in the cache?"}:::eng
    e1 -- yes --> a1["CASE PROVIDER: load from cache"]:::ada
    e1 -- no --> a2["CASE PROVIDER: run only the needed<br/>preparation steps, report progress"]:::ada
    a2 --> w2["WINDOW: show progress"]:::win
    a1 --> e2["ENGINE: build the simulation<br/>(each module adds its part to the SceneSpec)"]:::eng
    w2 --> e2
    e2 --> a3["PHYSICS BACKEND: build the SOFA graph"]:::ada
    a3 --> w3["WINDOW: draw the patient lying on the bed,<br/>liver at the CT shape (surgeon's view)"]:::win
    w3 --> u2["USER: choose a preset or adjust settings"]:::user
    u2 --> u3["USER: press Run"]:::user
    u3 --> e3[["ENGINE: step loop (see 3.2)"]]:::eng
    e3 --> w4["WINDOW: draw each new state, update readout"]:::win
    w4 --> e4{"ENGINE: settled?"}:::eng
    e4 -- no --> e3
    e4 -- yes --> e5["ENGINE: pause, mark settled"]:::eng
    e5 --> u4{"USER: what next?"}:::user

    u4 -- "LIVE setting" --> e6["ENGINE: apply at the next step"]:::eng
    e6 --> e3
    u4 -- "RESTART setting" --> e7["ENGINE: rebuild, back to the CT shape"]:::eng
    e7 --> e2
    u4 -- "PREPARE setting" --> a2
    u4 -- "snapshot / compare" --> e8["ENGINE: store snapshot, compute difference"]:::eng
    e8 --> w5["WINDOW: colour the difference"]:::win
    w5 --> u4
    u4 -- "Compute Final" --> a4["BACKGROUND SIMULATOR: same settings, Final quality"]:::ada
    a4 --> w6["WINDOW: progress bar, result added as a snapshot"]:::win
    w6 --> u4
    u4 -- export --> e9["ENGINE: write meshes, states, config, metrics"]:::eng
    e9 --> stop([End]):::user
```

### 3.2 One simulation step (inside the engine)

```mermaid
flowchart TB
    s([Step]) --> c[Drain the command queue:<br/>apply LIVE settings,<br/>handle snapshot requests]
    c --> r[Ramp factor =<br/>min 1, t / ramp time]
    r --> h1[PatientPosition: set gravity direction × ramp]
    h1 --> h2[Co2: gas level → which surface is dry]
    h2 --> h3[Surroundings: pressure forces on the wet surface]
    h3 --> h4[RegionSupport: switch the node lists of<br/>pull-only and press-only regions]
    h4 --> b[PhysicsBackend.step dt]
    b --> f{All positions finite?}
    f -- no --> x[Stop, report unstable,<br/>keep last good state]
    x --> z1([Paused with error])
    f -- yes --> p{Time to publish?<br/>every N steps, max 30 per s}
    p -- yes --> m[Metrics and overlays from modules] --> pub[Publish SimState copy to the window]
    p -- no --> st
    pub --> st{Settled?<br/>speed below limit for long enough}
    st -- "yes, stop when settled" --> z2([Paused, settled])
    st -- no --> nx([Next step])
```

### 3.3 Drawing a support region (support editor, v1.1)

```mermaid
flowchart TB
    classDef user fill:#fff4c2,stroke:#b59a1a,color:#222
    classDef win fill:#dbe9ff,stroke:#3d6db5,color:#222
    classDef eng fill:#dcf3dc,stroke:#3a8a3a,color:#222

    s([Start]):::user --> t["USER: open the support editor,<br/>choose a tool: brush, lasso, within X mm,<br/>or start from an automatic region"]:::user
    t --> p["WINDOW: SurfacePicker turns clicks on the liver<br/>into a SurfacePatch, highlighted live"]:::win
    p --> k["USER: choose the kind:<br/>Fixed, Spring, Ligament or Soft contact"]:::user
    k --> n{"Kind?"}:::user
    n -- Ligament --> a["USER: set the anchor:<br/>away from the surface, or click a point"]:::user
    n -- "Soft contact" --> c["USER: set stiffness, layer thickness,<br/>clearance"]:::user
    n -- "Fixed / Spring" --> st["USER: set stiffness<br/>(not for Fixed)"]:::user
    a --> nm["USER: name the region"]:::user
    c --> nm
    st --> nm
    nm --> cmd["WINDOW: send AddRegion / EditRegion<br/>(provenance USER_DRAWN)"]:::win
    cmd --> v{"ENGINE: validity rules pass?"}:::eng
    v -- "no" --> why["WINDOW: show the failing rule and the fix<br/>(e.g. nothing else can move)"]:::win
    why --> k
    v -- "yes, with warnings" --> w["WINDOW: show warnings<br/>(e.g. stiffness outside the usual range)"]:::win
    w --> r
    v -- yes --> r["ENGINE: map the patch to nodes for the current<br/>quality level, restart from the CT shape"]:::eng
    r --> d["WINDOW: region shown on the liver,<br/>listed in the supports panel as user-drawn"]:::win
    d --> e([Run as usual]):::user
```

---

## 4. State machines

### 4.1 The simulator

The states where a simulation exists are grouped as **Loaded**. A RESTART setting or Reset leaves Loaded and rebuilds.
A PREPARE setting or a new case leaves it and re-prepares.

```mermaid
stateDiagram-v2
    [*] --> Empty
    Empty --> Preparing : LoadCase
    Preparing --> PrepError : a step failed
    PrepError --> Preparing : retry or new case
    Preparing --> Prepared : preparation done
    Prepared --> Building : Build
    Building --> Loaded : graph built at the CT shape

    state Loaded {
        [*] --> Ready
        Ready --> Running : Run, validity rules pass
        Ready --> Ready : Run refused, a rule fails
        Running --> Paused : Pause
        Paused --> Running : Run
        Running --> Settled : settled and stop-when-settled
        Settled --> Running : Run or LIVE change
        Running --> Unstable : non-finite positions
        Running --> Running : LIVE setting applied
    }

    Loaded --> Building : RESTART setting or Reset
    Loaded --> Preparing : PREPARE setting or new case
```

Taking snapshots, comparing and exporting are allowed in Running, Paused and Settled, and don't change the state.

### 4.2 A Final-quality background job

```mermaid
stateDiagram-v2
    [*] --> PreparingFinal : Compute Final (one job at a time, its own process)
    PreparingFinal --> Reference : the preset has a reference not stored yet
    PreparingFinal --> Simulating : no reference, or it is stored
    Reference --> Simulating : reference stored (runs/.references)
    Simulating --> Done : settled or max time
    Simulating --> Failed : unstable
    Reference --> Failed : unstable
    PreparingFinal --> Failed : preparation error
    PreparingFinal --> Cancelled : user cancels
    Reference --> Cancelled : user cancels
    Simulating --> Cancelled : user cancels
    Done --> [*] : run folder saved (as the command line), added as a snapshot
    Failed --> [*] : error shown
    Cancelled --> [*]
```

### 4.3 A support region

When a region is on, its behaviour depends on its kind. A Ligament node is taut when it has moved away from its anchor.
A Soft-contact node is pressing when it has moved into the neighbour. Only taut or pressing nodes are in the region's
spring list. That keeps one uniform stiffness per region, which avoids the SOFA instability.

```mermaid
stateDiagram-v2
    [*] --> Off
    Off --> On : switched on
    On --> Off : cut or switched off
    state On {
        [*] --> kind
        state kind <<choice>>
        kind --> Holding : Fixed or Spring
        kind --> Slack : Ligament
        kind --> Free : Soft contact
        Slack --> Taut : moved away from the anchor
        Taut --> Slack : back toward the anchor
        Free --> Pressing : pressed into the neighbour
        Pressing --> Free : lifted off
    }
    note right of Holding : always active
```

### 4.4 The support editor (v1.1)

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Selecting : choose a tool
    Selecting --> Selecting : paint / erase / lasso
    Selecting --> PatchReady : finish selection
    PatchReady --> Configuring : choose the kind
    Configuring --> Validating : save region
    Validating --> Configuring : a rule fails
    Validating --> Applied : rules pass
    Applied --> Idle : simulation restarted with the region
    Selecting --> Idle : cancel
    PatchReady --> Idle : cancel
    Configuring --> Idle : cancel
    Idle --> Selecting : edit an existing region
```
