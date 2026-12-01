"""The list of physics modules. Order matters: scene contributions and step hooks run in this order (support before
collision, so contact points avoid fixed nodes and soft contacts can cut the collision boundary; position, then CO2,
then surroundings: the contents' pressure needs the "up" direction and the gas level)."""
from __future__ import annotations

from simapp.engine.modules.co2 import Co2
from simapp.engine.modules.collision import Collision
from simapp.engine.modules.material import LiverMaterial
from simapp.engine.modules.position import PatientPosition
from simapp.engine.modules.solver import SolverSettings
from simapp.engine.modules.support import RegionSupport
from simapp.engine.modules.surroundings import Surroundings


def default_modules() -> list:
    return [LiverMaterial(), SolverSettings(), RegionSupport(), Collision(), PatientPosition(), Co2(), Surroundings()]
