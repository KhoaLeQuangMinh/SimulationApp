"""SimulationApp: simulate how the liver moves and deforms in laparoscopic surgery, from a CT scan.

Layers (imports point inward only; see docs/PLAN.md, section 3):
    domain/   pure maths and data types (numpy only)
    ports/    the interfaces the engine depends on: CaseProvider, PhysicsBackend
    engine/   the simulator and physics modules (knows only the ports)
    case/     adapter: CT -> PreparedCase (implements CaseProvider)
    engine/sofa/  adapter: SOFA (implements PhysicsBackend)
    io/       export and config files
    app/      the window (PySide6 + PyVista); app/main.py and cli.py are the composition roots
"""

__version__ = "0.0.1"
