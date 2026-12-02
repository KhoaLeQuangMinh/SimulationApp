"""Closed surface -> tetrahedra (gmsh). The surface's vertices stay on the tetra mesh's boundary."""
from __future__ import annotations

import tempfile
import threading
from pathlib import Path

import meshio
import numpy as np

from simapp.domain.geometry import orient_outward


class MeshingError(RuntimeError):
    pass


def tetrahedralise(vertices: np.ndarray, triangles: np.ndarray, size: float, min_size: float | None = None,
                   algorithm: int = 1, remove_slivers: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Tetrahedra filling a closed surface. Units are the surface's (metres here); `size` is the target edge length.
    Returns (nodes, tetrahedra) with every tetrahedron positively oriented.

    For a surface much finer than `size` (the training-export volume), give min_size below the surface's triangle
    size, algorithm 10 (gmsh's HXT) and remove_slivers: otherwise the mismatch leaves flattened tetrahedra."""
    import gmsh
    with tempfile.TemporaryDirectory() as tmp:
        stl, msh = Path(tmp) / "surface.stl", Path(tmp) / "volume.msh"
        meshio.write(stl, meshio.Mesh(vertices, [("triangle", triangles)]), binary=True)
        # gmsh's Ctrl-C handler can only be installed on the main thread; the window prepares cases on a worker
        gmsh.initialize(interruptible=threading.current_thread() is threading.main_thread())
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.merge(str(stl))
            gmsh.model.mesh.createTopology()
            surfaces = gmsh.model.getEntities(2)
            loop = gmsh.model.geo.addSurfaceLoop([e[1] for e in surfaces])
            gmsh.model.geo.addVolume([loop])
            gmsh.model.geo.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMin", size * 0.6 if min_size is None else min_size)
            gmsh.option.setNumber("Mesh.MeshSizeMax", size)
            gmsh.option.setNumber("Mesh.Algorithm3D", algorithm)
            gmsh.option.setNumber("Mesh.Optimize", 1)
            if remove_slivers:
                gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
            gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
            gmsh.model.mesh.generate(3)
            gmsh.write(str(msh))
        except Exception as e:      # gmsh raises plain Exceptions
            raise MeshingError(f"tetrahedralisation failed: {e}") from e
        finally:
            gmsh.finalize()
        m = meshio.read(msh)
    tets = np.concatenate([c.data for c in m.cells if c.type == "tetra"])
    nodes = np.asarray(m.points, float)
    used = np.unique(tets)                                   # drop surface-only points gmsh may keep
    remap = -np.ones(len(nodes), int)
    remap[used] = np.arange(len(used))
    nodes, tets = nodes[used], remap[tets]
    a, b, c, d = (nodes[tets[:, i]] for i in range(4))
    vol = np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))
    tets[vol < 0] = tets[vol < 0][:, [0, 2, 1, 3]]
    if (np.abs(vol) < 1e-15).any():
        raise MeshingError("degenerate tetrahedra")
    return nodes, tets


def boundary_triangles(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Triangles on the outside of a tetra mesh (faces used by exactly one tetrahedron), each turned to face away
    from its own tetrahedron (outward)."""
    faces = np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    opposite = np.concatenate([tets[:, 3], tets[:, 2], tets[:, 1], tets[:, 0]])
    _, first, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    keep = first[counts == 1]
    f, opp = faces[keep], opposite[keep]
    a, b, c = (nodes[f[:, i]] for i in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), nodes[opp] - a) > 0
    f[inward] = f[inward][:, ::-1]
    return f


def surface_on_nodes(surface_vertices: np.ndarray, surface_triangles: np.ndarray, nodes: np.ndarray,
                     tets: np.ndarray, tolerance: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """(surface triangles on the tetra nodes, node index of each input surface vertex). gmsh keeps the input surface
    vertices as nodes; if they don't all coincide, the tetra mesh's own boundary is used and each surface vertex gets
    its nearest node."""
    from scipy.spatial import cKDTree
    dist, idx = cKDTree(nodes).query(surface_vertices)
    if dist.max() > tolerance:
        return boundary_triangles(nodes, tets), idx
    return orient_outward(nodes, idx[surface_triangles]), idx
