"""SofaBackend: implements the PhysicsBackend port with SOFA v26.06. The only module (with smoke.py) that imports Sofa.

Scene graph, built from a backend-neutral SceneSpec:
    root            FreeMotionAnimationLoop + BlockGaussSeidelConstraintSolver; collision pipeline if contact
      liver         EulerImplicit + SparseLDL; tetra topology from arrays; MeshMatrixMass; TetrahedronFEM;
                    FixedProjectiveConstraint (fixed nodes); one RestShapeSpringsForceField per spring group (a single
                    stiffness each: SOFA is unstable with per-node stiffness); ConstantForceField on the surface nodes;
                    LinearSolverConstraintCorrection
        contact     contact points (mapped barycentrically) with a point collision model
      obstacle      the collision boundary, a fixed triangle collision model (both sides)
"""
from __future__ import annotations

import numpy as np

from simapp.engine.sofa.environment import add_sofa_to_path
from simapp.ports.backend import SceneSpec

PLUGINS = ["Sofa.Component.AnimationLoop", "Sofa.Component.Collision.Detection.Algorithm",
           "Sofa.Component.Collision.Detection.Intersection", "Sofa.Component.Collision.Geometry",
           "Sofa.Component.Collision.Response.Contact", "Sofa.Component.Constraint.Lagrangian.Correction",
           "Sofa.Component.Constraint.Lagrangian.Solver", "Sofa.Component.Constraint.Projective",
           "Sofa.Component.LinearSolver.Direct", "Sofa.Component.Mapping.Linear", "Sofa.Component.Mass",
           "Sofa.Component.MechanicalLoad", "Sofa.Component.ODESolver.Backward",
           "Sofa.Component.SolidMechanics.FEM.Elastic", "Sofa.Component.SolidMechanics.Spring",
           "Sofa.Component.StateContainer", "Sofa.Component.Topology.Container.Constant",
           "Sofa.Component.Topology.Container.Dynamic", "Sofa.Component.LinearSystem"]
EMPTY_SPRING = 1e-9         # a spring group with no active node keeps one node with a negligible stiffness


class SofaBackend:
    def __init__(self):
        add_sofa_to_path()
        import Sofa
        import Sofa.Simulation
        self._Sofa = Sofa
        self._sim = Sofa.Simulation
        self.root = None

    # -- PhysicsBackend ---------------------------------------------------------------------------------------------
    def build(self, spec: SceneSpec) -> None:
        if spec.body is None or spec.solver is None:
            raise ValueError("the scene needs an elastic body and solver settings")
        self.spec = spec
        root = self._Sofa.Core.Node("root")
        root.addObject("RequiredPlugin", pluginName=PLUGINS)
        root.gravity = [0.0, 0.0, 0.0]
        root.dt = spec.solver.dt
        c = spec.contact
        root.addObject("FreeMotionAnimationLoop")
        root.addObject("BlockGaussSeidelConstraintSolver", maxIterations=c.solver_iterations if c else 100,
                       tolerance=c.solver_tolerance if c else 1e-6)
        if c is not None:
            root.addObject("CollisionPipeline")
            root.addObject("BruteForceBroadPhase")
            root.addObject("BVHNarrowPhase")
            root.addObject("MinProximityIntersection", alarmDistance=c.alarm_distance,
                           contactDistance=c.contact_distance)
            root.addObject("CollisionResponse", response="FrictionContactConstraint", responseParams="mu=0.0")

        body = spec.body
        mesh = body.mesh
        liver = root.addChild("liver")
        liver.addObject("EulerImplicitSolver", rayleighMass=spec.solver.rayleigh_mass,
                        rayleighStiffness=spec.solver.rayleigh_stiffness)
        liver.addObject("SparseLDLSolver", template="CompressedRowSparseMatrixMat3x3d")
        liver.addObject("TetrahedronSetTopologyContainer", name="topo", position=mesh.nodes.tolist(),
                        tetrahedra=mesh.tetrahedra.tolist())
        self._mo = liver.addObject("MechanicalObject", name="dofs", template="Vec3d", position=mesh.nodes.tolist())
        liver.addObject("MeshMatrixMass", massDensity=body.density)
        self._fem = liver.addObject("TetrahedronFEMForceField", name="fem",
                                    method="large" if body.formulation == "corotational" else "small",
                                    youngModulus=body.young, poissonRatio=body.poisson)
        fixed = np.unique(np.concatenate([f.nodes for f in spec.fixed])) if spec.fixed else np.zeros(0, int)
        if len(fixed):
            liver.addObject("FixedProjectiveConstraint", indices=fixed.tolist())
        self._springs = {}
        for g in spec.springs:
            nodes, k = (g.nodes, g.stiffness) if len(g.nodes) else (np.zeros(1, int), EMPTY_SPRING)
            self._springs[g.name] = liver.addObject("RestShapeSpringsForceField", name=f"springs_{g.name}",
                                                    points=nodes.tolist(), stiffness=[float(k)])
        self._surface_nodes = mesh.surface_vertex_nodes
        self._cff = None
        if spec.surface_forces:
            self._cff = liver.addObject("ConstantForceField", name="surface_forces",
                                        indices=self._surface_nodes.tolist(),
                                        forces=np.zeros((len(self._surface_nodes), 3)).tolist())
        liver.addObject("LinearSolverConstraintCorrection")
        if c is not None:
            cp = liver.addChild("contact")
            cp.addObject("MechanicalObject", name="dofs", template="Vec3d", position=c.points.tolist())
            cp.addObject("PointCollisionModel")
            cp.addObject("BarycentricMapping")
            box = root.addChild("obstacle")
            box.addObject("MeshTopology", position=c.obstacle.vertices.tolist(),
                          triangles=c.obstacle.triangles.tolist())
            box.addObject("MechanicalObject", template="Vec3d", position=c.obstacle.vertices.tolist())
            box.addObject("TriangleCollisionModel", moving=False, simulated=False, bothSide=True)
        self._sim.init(root)
        self.root = root

    def step(self, dt: float) -> None:
        self._sim.animate(self.root, dt)

    def positions(self) -> np.ndarray:
        return np.array(self._mo.position.value)

    def surface_positions(self) -> np.ndarray:
        return self.positions()[self._surface_nodes]

    def velocities(self) -> np.ndarray:
        return np.array(self._mo.velocity.value)

    def set_gravity(self, g: np.ndarray) -> None:
        self.root.gravity = [float(x) for x in g]

    def set_surface_forces(self, forces: np.ndarray) -> None:
        if self._cff is None:
            raise RuntimeError("the scene has no surface force target (SceneSpec.surface_forces)")
        self._cff.forces.value = forces.tolist()

    def set_spring_group(self, name: str, nodes: np.ndarray, stiffness: float) -> None:
        ff = self._springs[name]
        if len(nodes):
            ff.points.value = np.asarray(nodes).tolist()
            ff.stiffness.value = [float(stiffness)]
        else:
            ff.points.value = [int(self.spec.body.mesh.surface_vertex_nodes[0])]
            ff.stiffness.value = [EMPTY_SPRING]

    def set_material(self, young: float, poisson: float) -> None:
        self._fem.youngModulus.value = float(young)
        self._fem.poissonRatio.value = float(poisson)
        self._fem.reinit()

    def reset(self) -> None:
        self._sim.reset(self.root)
