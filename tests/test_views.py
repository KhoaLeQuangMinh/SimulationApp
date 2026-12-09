"""Training views (domain/ports.py, occluders.py, depth_cloud.py and the camera's intrinsics): checked on spheres and
planes, where the answers are known."""
from __future__ import annotations

import numpy as np
import pytest

from simapp.domain import camera as cam
from simapp.domain import depth_cloud as dc
from simapp.domain import occluders as oc
from simapp.domain import ports
from simapp.domain.types import Mesh
from tests.test_camera import R, flat_skin, sphere


def looking_down(width=400, height=300, distance=0.2, **kw):
    """A camera above the sphere looking straight down (-y in its forward direction)."""
    axes = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, -1.0, 0]])
    return cam.Camera(np.array([0.0, distance, 0.0]), axes, 60.0, width, height, np.zeros(3), **kw)


def plane(y, half=0.2, n=20):
    g = np.linspace(-half, half, n)
    x, z = np.meshgrid(g, g)
    v = np.c_[x.ravel(), np.full(x.size, y), z.ravel()]
    i = np.arange(n - 1)
    a = (i[:, None] * n + i[None, :]).ravel()
    return v, np.concatenate([np.c_[a, a + 1, a + n], np.c_[a + 1, a + n + 1, a + n]])


# -- intrinsics ----------------------------------------------------------------------------------------------------

def test_projection_uses_the_principal_point_and_pixel_aspect():
    c = looking_down(principal=(220.0, 140.0), aspect=1.02)
    k = c.intrinsics
    assert k[0, 2] == 220.0 and k[1, 2] == 140.0 and k[1, 1] == pytest.approx(1.02 * k[0, 0])
    p = np.array([[0.01, 0.0, -0.02], [0.03, 0.05, 0.01]])
    uv, z = c.project(p)
    x = (k @ c.to_camera(p).T).T
    assert np.allclose(uv, x[:, :2] / x[:, 2:]) and np.allclose(z, x[:, 2])
    big = c.resized(800)
    assert big.cx == pytest.approx(440.0) and np.allclose(big.project(p)[0], 2 * uv)


def test_a_round_field_keeps_only_the_pixels_inside_the_circle():
    c = looking_down(field_radius=100.0)
    m = c.field_mask()
    assert m.sum() == pytest.approx(np.pi * 100 ** 2, rel=0.02)
    assert not c.in_field(np.array([[5.0, 5.0]]))[0] and c.in_field(np.array([[200.0, 150.0]]))[0]


def test_rays_go_back_through_their_pixels():
    c = looking_down(principal=(190.0, 160.0), aspect=0.98)
    rays = c.rays()
    world = (rays[120, 77] * 0.15) @ c.axes + c.position
    assert np.allclose(c.project(world[None])[0][0], [77.5, 120.5])


# -- what is seen, with occluders ------------------------------------------------------------------------------------

def test_an_occluder_hides_what_is_behind_it():
    v, t = sphere()
    c = looking_down()
    free = cam.seen_vertices(c, v, t)
    disc_v, disc_t = plane(0.12, half=0.03, n=8)                  # a small plate between the lens and the sphere
    hidden = cam.seen_vertices(c, v, t, occluders=(disc_v, disc_t))
    under = (np.abs(v[:, 0]) < 0.015) & (np.abs(v[:, 2]) < 0.015) & (v[:, 1] > 0)
    assert free[under].all() and not hidden[under].any()
    assert hidden.sum() < free.sum() and not (hidden & ~free).any()


def test_the_depth_map_back_projects_onto_the_surface():
    v, t = sphere(20000)
    c = looking_down()
    view = dc.view(c, (v, t))
    clean = dc.clean_cloud(c, view)
    r = np.linalg.norm(clean.vertices, axis=1)
    assert len(clean.vertices) > 1000 and np.abs(r - R).max() < 0.0015          # on the (faceted) sphere
    assert (clean.vertices[:, 1] > 0).all()                                      # only the near side


def test_depth_noise_with_nothing_drawn_is_the_clean_cloud():
    v, t = sphere(20000)
    c = looking_down()
    view = dc.view(c, (v, t))
    none = dc.DepthNoiseRanges(profile="stereo", sigma_floor=(0, 0), sigma_100mm=(0, 0), warp_100mm=(0, 0),
                               scale=(1, 1), inverse_shift=(0, 0), mask_px=(0, 0), edge_px=(0, 0),
                               specular_deg=(0, 0), blotches=(0, 0), hole_fill=0.0, min_piece=0.0)
    noisy, mask, p = dc.noisy_cloud(c, view, np.random.default_rng(0), none)
    clean = dc.clean_cloud(c, view, none)
    assert np.array_equal(mask, view.liver) and np.allclose(noisy.vertices, clean.vertices)


def test_glare_makes_holes_where_the_surface_faces_the_lens():
    v, t = sphere(20000)
    c = looking_down()
    view = dc.view(c, (v, t))
    glare = dc.DepthNoiseRanges(profile="stereo", sigma_floor=(0, 0), sigma_100mm=(0, 0), warp_100mm=(0, 0),
                                scale=(1, 1), inverse_shift=(0, 0), mask_px=(0, 0), edge_px=(0, 0),
                                specular_deg=(10, 10), blotches=(0, 0), hole_fill=0.0)
    _, mask, p = dc.noisy_cloud(c, view, np.random.default_rng(1), glare)
    centre = view.liver.copy()
    centre[:] = False
    centre[148:152, 198:202] = True                               # the point facing the lens
    assert p["glare_pixels"] > 0 and not (mask & centre).any() and mask[view.liver].mean() > 0.8


def test_depth_noise_grows_with_depth():
    v, t = sphere(20000)
    for distance in (0.12, 0.25):
        c = looking_down(distance=distance)
        view = dc.view(c, (v, t))
        r = dc.DepthNoiseRanges(profile="stereo", sigma_floor=(0, 0), sigma_100mm=(0.001, 0.001), warp_100mm=(0, 0),
                                scale=(1, 1), inverse_shift=(0, 0), mask_px=(0, 0), edge_px=(0, 0),
                                specular_deg=(0, 0), blotches=(0, 0), max_points=10 ** 7)
        noisy, _, _ = dc.noisy_cloud(c, view, np.random.default_rng(2), r)
        err = np.abs(np.linalg.norm(noisy.vertices, axis=1) - R)
        if distance == 0.12:
            near = np.median(err)
        else:
            assert np.median(err) > 2 * near


QUIET_MONO = dict(profile="monocular", sigma_floor=(0, 0), sigma_100mm=(0, 0), warp_100mm=(0, 0), scale=(1, 1),
                  inverse_shift=(0, 0), edge_blur_px=(0, 0), mask_px=(0, 0))


def test_monocular_depth_has_no_holes_where_stereo_has_glare():
    v, t = sphere(20000)
    c = looking_down()
    view = dc.view(c, (v, t))
    rng = np.random.default_rng(4)
    mono, mono_mask, p = dc.noisy_cloud(c, view, rng, dc.DepthNoiseRanges(**QUIET_MONO))
    stereo = dc.DepthNoiseRanges(**{**QUIET_MONO, "profile": "stereo", "specular_deg": (10, 10),
                                    "blotches": (0.2, 0.2), "edge_px": (0, 0)})
    _, stereo_mask, q = dc.noisy_cloud(c, view, rng, stereo)
    assert np.array_equal(mono_mask, view.liver) and p["mask_pieces"] == 1
    assert stereo_mask.sum() < 0.85 * view.liver.sum()


def test_the_scale_error_grows_the_cloud_about_the_lens():
    v, t = sphere(20000)
    c = looking_down()
    view = dc.view(c, (v, t))
    exact, _, _ = dc.noisy_cloud(c, view, np.random.default_rng(5), dc.DepthNoiseRanges(**QUIET_MONO))
    big, _, p = dc.noisy_cloud(c, view, np.random.default_rng(5),
                               dc.DepthNoiseRanges(**{**QUIET_MONO, "scale": (1.2, 1.2)}))
    assert p["scale"] == pytest.approx(1.2)
    assert np.allclose(big.vertices, c.position + 1.2 * (exact.vertices - c.position), atol=1e-9)


def test_a_mask_split_by_an_occluder_keeps_all_pieces_or_the_largest():
    v, t = sphere(20000)
    c = looking_down()
    bar_v, bar_t = plane(0.12, half=0.15, n=8)
    bar_v[:, 0] = bar_v[:, 0] * 0.03 + 0.006                     # a 9 mm bar right across, a little off centre
    view = dc.view(c, (v, t), (bar_v, bar_t, np.full(len(bar_t), 8)))
    pieces = []
    for keep in ("all", "largest"):
        _, mask, p = dc.noisy_cloud(c, view, np.random.default_rng(6),
                                    dc.DepthNoiseRanges(**QUIET_MONO, pieces=keep))
        pieces.append(p["mask_pieces"])
    assert pieces == [2, 1]


# -- occluders -------------------------------------------------------------------------------------------------------

def test_the_wall_lifts_except_over_the_ribs():
    wall_v, wall_t = plane(0.1, half=0.15, n=31)
    ribs = np.array([[0.1, 0.1, 0.1]])
    lifted = oc.lifted_wall(Mesh(wall_v, wall_t), Mesh(ribs, np.zeros((0, 3), int)), 0.04,
                            np.array([[-0.05, 0.0, -0.05], [0.05, 0.0, 0.05]]), (0.01, 0.04))
    lift = lifted.vertices[:, 1] - 0.1
    far = np.linalg.norm(lifted.vertices[:, [0, 2]] - [0.1, 0.1], axis=1) > 0.05
    near = np.linalg.norm(lifted.vertices[:, [0, 2]] - [0.1, 0.1], axis=1) < 0.005
    assert np.allclose(lift[far], 0.04) and np.allclose(lift[near], 0.0)


def test_the_gallbladder_moves_with_the_liver_around_it():
    nodes = np.random.default_rng(0).uniform(-0.05, 0.05, (400, 3))
    a = np.radians(10.0)
    r = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    moved = nodes @ r.T + np.array([0.0, -0.01, 0.005])
    points = np.array([[0.01, 0.0, 0.0], [0.0, 0.02, 0.01]])
    assert np.allclose(oc.carried(points, nodes, moved, 0.2), points @ r.T + [0.0, -0.01, 0.005], atol=1e-9)


def test_occluders_mesh_numbers_its_parts():
    a = Mesh(*sphere(200, 0.01))
    o = oc.Occluders({"gallbladder": a, "wall": a}, {})
    v, t, ids = o.mesh()
    assert len(v) == 2 * len(a.vertices) and t.max() == len(v) - 1
    assert set(ids) == {oc.PART_IDS["gallbladder"], oc.PART_IDS["wall"]}


# -- the scope through a port ----------------------------------------------------------------------------------------

def test_hits_finds_every_crossing():
    v, t = sphere()
    d = ports.hits(np.array([0.0, 0.3, 0.0]), np.array([0.0, -1.0, 0.0]), v, t)
    assert len(d) == 2 and np.allclose(d, [0.3 - R, 0.3 + R], atol=1e-3)


@pytest.mark.parametrize("angled", [0.0, 1.0])
def test_the_scope_goes_in_through_the_port_and_looks_at_the_liver(angled):
    v, t = sphere()
    skin = cam.FrontSkin.of(flat_skin(0.2))
    rng = np.random.default_rng(3)
    ranges = ports.ScopeRanges(angled=angled, distance=(0.06, 0.08))
    for _ in range(5):
        p = ports.place_scope(rng, (v, t), np.array([0.0, 0.2, -0.12]), skin, ranges=ranges)
        c = p.camera
        shaft = (c.position - p.port) / np.linalg.norm(c.position - p.port)
        forward = c.axes[2]
        angle = np.degrees(np.arccos(np.clip(shaft @ forward, -1, 1)))
        assert angle == pytest.approx(p.scope_angle_deg, abs=0.5)
        assert 0.06 - 1e-6 <= c.distance <= 0.08 + 1e-6
        assert np.linalg.norm(c.target) == pytest.approx(R, abs=2e-3)        # it looks at the sphere's surface
        assert p.port[1] == pytest.approx(0.2 + p.wall_lift)                  # the port is on the lifted skin
        assert np.allclose(c.axes @ c.axes.T, np.eye(3), atol=1e-9)
        assert c.in_field(c.project(c.target[None])[0])[0]
