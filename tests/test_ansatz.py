"""The Čopar–Kos Ansatz of PillarArray against the original `material` package.

tests/data/pillar_ansatz.npz holds PillarCell.ansatz_director() (phase and spiral charges)
of the material package for the five arrays below."""
from pathlib import Path

import numpy as np
import pytest

from dtmmx import PillarArray, wrap

REF = np.load(Path(__file__).parent / "data" / "pillar_ansatz.npz")

CASES = {
    "hex_periodic": dict(n_cols=4, n_rows=4, periodic=True),
    "hex_open": dict(n_cols=3, n_rows=3),
    "square_periodic": dict(lattice="square", n_cols=3, n_rows=3, periodic=True, pillar_diameter=30.0),
    "custom": dict(positions=[[0, 0], [70, 0], [35, 60.6], [110, 50]]),
    "planar_top": dict(n_cols=4, n_rows=4, periodic=True, pillar_anchoring="planar",
                       top_anchoring={"kind": "planar", "azimuth": 30}),
}


def build(name):
    a = PillarArray.kara2025(**CASES[name]).set_uniform(4)
    if name == "hex_open":
        a.occupancy[[1, 4]] = [0, 2]      # a vacancy and a double occupancy
        a.signature[2] = -1               # and one pillar of opposite signature
    if name == "custom":
        a.set_random(3)
    if name == "planar_top":
        a.set_no_defects()
    return a


@pytest.mark.parametrize("name", CASES)
def test_ansatz_matches_the_material_package(name):
    a = build(name)
    phi, mu = a.ansatz_director()
    assert a.default_phi0() == pytest.approx(float(REF[f"{name}/phi0"]))
    assert np.allclose(mu, REF[f"{name}/mu"], atol=1e-10)
    assert np.abs(wrap(phi - REF[f"{name}/phi"])).max() < 1e-9


def test_periodic_ansatz_repeats_with_the_box():
    """Without spiral charges, the clusters' periodic copies make the phase repeat with the
    box (checked for points near the origin, where all needed copies are included)."""
    a = build("hex_periodic")
    Lx, Ly = a._L
    z = np.array([10 + 20j, 100 + 5j, 37 + 30j])
    p0 = a._phase(z, 0.3)
    for shift in (Lx, 1j * Ly):
        assert np.abs(wrap(a._phase(z + shift, 0.3) - p0)).max() < 1e-9


def test_spiral_charges_add_to_zero():
    for name in CASES:
        _, mu = build(name).ansatz_director()
        assert abs(mu.sum()) < 0.05 * np.abs(mu).max() + 1e-12
