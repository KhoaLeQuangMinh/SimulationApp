"""The list of physics modules. Order matters: scene contributions and step hooks run in this order (support before
collision, so contact points avoid fixed nodes; position before surroundings, which needs the "up" direction)."""
from __future__ import annotations

from simapp.engine.modules.collision import Collision
from simapp.engine.modules.material import LiverMaterial
from simapp.engine.modules.position import PatientPosition
from simapp.engine.modules.solver import SolverSettings
from simapp.engine.modules.support import RegionSupport
from simapp.engine.modules.surroundings import Surroundings


def default_modules() -> list:
    return [LiverMaterial(), SolverSettings(), RegionSupport(), Collision(), PatientPosition(), Surroundings()]
