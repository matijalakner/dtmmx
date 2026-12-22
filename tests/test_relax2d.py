"""Fixed-topology relaxation of PillarArray against the original `material` package.

tests/data/pillar_relax.npz holds PillarCell.relax_q() (U, V and the free energy) of the
material package for the six arrays below, two of them with an aligning field (Newton steps)."""
from pathlib import Path

import numpy as np
import pytest

from dtmmx import PillarArray, _core, wrap

REF = np.load(Path(__file__).parent / "data" / "pillar_relax.npz")

CASES = {
    "hex_periodic": dict(n_cols=4, n_rows=4, periodic=True),
    "hex_open": dict(n_cols=3, n_rows=3),
    "square_periodic": dict(lattice="square", n_cols=3, n_rows=3, periodic=True, pillar_diameter=30.0),
    "custom": dict(positions=[[0, 0], [70, 0], [35, 60.6], [110, 50]]),
    "planar_field": dict(n_cols=4, n_rows=4, periodic=True,
                         top_anchoring={"kind": "planar", "azimuth": 30, "strength": 0.05}),
    "planar_walls": dict(n_cols=3, n_rows=3, pillar_anchoring="planar",
                         top_anchoring={"kind": "planar", "azimuth": -20}),
}


def build(name):
    a = PillarArray.kara2025(**CASES[name]).set_uniform(4)
    if name == "hex_open":
        a.occupancy[[1, 4]] = [0, 2]
        a.signature[2] = -1
    if name == "custom":
        a.set_random(3)
    if name == "planar_walls":
        a.set_no_defects()
    return a


@pytest.mark.parametrize("name", CASES)
def test_relaxation_matches_the_material_package(name):
    a = build(name)
    U, V = a.relax_q()
    assert np.abs(U - REF[f"{name}/U"]).max() < 1e-8
    assert np.abs(V - REF[f"{name}/V"]).max() < 1e-8
    assert a.free_energy == pytest.approx(float(REF[f"{name}/E"]), rel=1e-9)


def test_relaxation_keeps_the_wall_anchoring_and_lowers_the_energy():
    a = build("hex_periodic")
    phi_a, _ = a.ansatz_director()
    U, V = a.relax_q(phi_init=phi_a)
    phi, s = a.director_angle()
    mask = a._mask
    # radial on (inside) the homeotropic pillars, mod pi
    assert np.abs(wrap(2 * (phi - a._wall_angle))[mask]).max() < 1e-9
    assert np.allclose(s[mask], a.s0)
    # the gradient energy of the relaxed field is below that of the Ansatz
    wx, wy = (a.xi / a._hx) ** 2, (a.xi / a._hy) ** 2
    psi0 = np.where(mask, (a._wall_angle - phi_a + np.pi / 2) % np.pi - np.pi / 2, 0.0)
    r = _core.relax_fixed_phase(phi_a, mask, psi0, wx, wy, True, 4 * a.s0 ** 2, max_newton=1)
    unrelaxed = _core.relax_fixed_phase(phi_a, np.ones_like(mask), psi0, wx, wy, True, 4 * a.s0 ** 2)
    assert r["gradient_energy"] < unrelaxed["gradient_energy"]


def test_no_planar_surface_means_nothing_to_relax():
    with pytest.raises(RuntimeError):
        PillarArray(top_anchoring="homeotropic").relax_q()
