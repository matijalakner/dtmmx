"""Defects, dipoles and the free Landau–de Gennes mode against the original `material` package.

tests/data/pillar_defects.npz holds, from the material package: find_defects (merged and raw)
and measure_dipoles after the fixed relaxation of five arrays, and the energy and defect
charges after the free ("ldg") relaxation of three arrays, with and without pinned cores."""
from pathlib import Path

import numpy as np
import pytest

from dtmmx import PillarArray

REF = np.load(Path(__file__).parent / "data" / "pillar_defects.npz")

CASES = {
    "hex_periodic": dict(n_cols=4, n_rows=4, periodic=True),
    "hex_open": dict(n_cols=3, n_rows=3),
    "square_periodic": dict(lattice="square", n_cols=3, n_rows=3, periodic=True, pillar_diameter=30.0),
    "custom": dict(positions=[[0, 0], [70, 0], [35, 60.6], [110, 50]]),
    "planar_field": dict(n_cols=4, n_rows=4, periodic=True,
                         top_anchoring={"kind": "planar", "azimuth": 30, "strength": 0.05}),
}


def build(name):
    a = PillarArray.kara2025(**CASES[name]).set_uniform(4)
    if name == "hex_open":
        a.occupancy[[1, 4]] = [0, 2]
        a.signature[2] = -1
    if name == "custom":
        a.set_random(3)
    return a


@pytest.mark.parametrize("name", CASES)
def test_defects_and_dipoles_match_the_material_package(name):
    a = build(name)
    a.relax_q()
    for merge, key in [(1.0, "merged"), (None, "raw")]:
        assert np.allclose(a.find_defects(merge=merge), REF[f"{name}/defects_{key}"])
    theta, occ = a.measure_dipoles()
    assert np.allclose(theta, REF[f"{name}/theta"], equal_nan=True)
    assert np.array_equal(occ, REF[f"{name}/occ"])


def test_measured_dipoles_are_the_prescribed_ones():
    a = PillarArray.kara2025(n_cols=4, n_rows=4, periodic=True).set_random(7)
    theta0 = a.theta.copy()
    a.relax_q()
    theta, occ = a.measure_dipoles(update=False)
    assert np.all(occ == 1)
    # the defect found is the one put there (to within the grid and the merging of the core)
    d = np.abs(np.angle(np.exp(1j * (theta - theta0))))
    assert d.max() < 0.15


@pytest.mark.parametrize("name", ["hex_periodic", "square_periodic", "hex_open"])
@pytest.mark.parametrize("pin", [0.0, 2.0])
def test_free_relaxation_matches_the_material_package(name, pin):
    """Energy to 1e-6, and the same defects away from walls and edges.

    The free relaxation reaches the same minimum on every platform, but along slightly
    different L-BFGS paths (the starting Ansatz goes through numpy's transcendental
    functions, whose last bits differ between builds and CPUs). A −1/2 core that ends up
    within a couple of grid steps of a pillar wall can then sit on a plaquette touching the
    pillar, which find_defects skips. Such borderline defects are allowed to differ."""
    a = PillarArray.kara2025(**CASES[name]).set_uniform(4)
    a.relax_q(mode="ldg", pin_defects=pin)
    ref = f"ldg/{name}/pin{pin:g}"
    assert a.free_energy == pytest.approx(float(REF[f"{ref}/E"]), rel=1e-6)
    mine, theirs = a.find_defects(), REF[f"{ref}/defects"]
    assert np.array_equal(np.sort(theirs[:, 2]), REF[f"{ref}/charges"])
    near_mine, near_theirs = _borderline(a, mine), _borderline(a, theirs)
    assert np.array_equal(np.sort(mine[~near_mine, 2]), np.sort(theirs[~near_theirs, 2]))
    # whatever differs must be borderline: at most one half-charge per borderline defect
    diff = abs(mine[:, 2].sum() - theirs[:, 2].sum())
    assert diff <= 0.5 * (near_mine.sum() + near_theirs.sum())


def _borderline(a, defects, steps=3.0):
    """True for defects within `steps` grid steps of a pillar wall or of an open box's edge."""
    x, y, _, _ = a.grid()
    h = steps * max(a._hx, a._hy)
    d = defects[:, None, :2] - a.pillar_positions()[None, :, :]
    if a.periodic:
        L = np.asarray(a._L, float)
        d -= L * np.round(d / L)
    wall = np.hypot(d[..., 0], d[..., 1]).min(axis=1) - a.radius
    near = wall < h
    if not a.periodic:
        px, py = defects[:, 0], defects[:, 1]
        near |= np.minimum.reduce([px - x[0], x[-1] - px, py - y[0], y[-1] - py]) < h
    return near


def test_free_relaxation_lowers_the_energy_and_splits_the_minus_one():
    fixed = PillarArray.kara2025(n_cols=4, n_rows=4, periodic=True).set_uniform(6)
    fixed.relax_q()
    free = PillarArray.kara2025(n_cols=4, n_rows=4, periodic=True).set_uniform(6)
    free.relax_q(mode="ldg")
    assert free.free_energy < fixed.free_energy
    q_fixed, q_free = fixed.find_defects()[:, 2], free.find_defects()[:, 2]
    assert np.all(q_fixed == -1) and np.all(q_free == -0.5)
    assert q_fixed.sum() == q_free.sum()          # the total charge is kept
