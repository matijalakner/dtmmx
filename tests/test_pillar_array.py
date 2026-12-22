"""PillarArray geometry and dipole state against the original `material` package.

tests/data/pillar_geometry.npz was written by the material package (PillarCell) for the
same four arrays; the port must reproduce it."""
from pathlib import Path

import numpy as np
import pytest

from dtmmx import Anchoring, PillarArray, angle_to_clock, clock_to_angle, wrap

REF = np.load(Path(__file__).parent / "data" / "pillar_geometry.npz")

CASES = {
    "hex_periodic": dict(n_cols=4, n_rows=4, periodic=True),
    "hex_open": dict(n_cols=3, n_rows=3),
    "square_periodic": dict(lattice="square", n_cols=3, n_rows=3, periodic=True, pillar_diameter=30.0),
    "custom": dict(positions=[[0, 0], [70, 0], [35, 60.6], [110, 50]]),
}


def build(name):
    a = PillarArray.kara2025(**CASES[name]).set_uniform(4)
    if name == "hex_open":
        a.occupancy[[1, 4]] = [0, 2]          # a vacancy and a doubly occupied pillar
    return a


@pytest.mark.parametrize("name", CASES)
def test_layout_matches_the_material_package(name):
    a, ref = build(name), lambda k: REF[f"{name}/{k}"]
    x, y, mask, nearest = a.grid()
    assert np.allclose(a.pillar_positions(), ref("pos"))
    assert np.allclose(x, ref("x")) and np.allclose(y, ref("y"))
    assert np.allclose(a.box, ref("box")) and np.allclose([a._hx, a._hy], ref("hxy"))
    assert np.array_equal(mask, ref("mask"))
    assert np.array_equal(a.neighbor_pairs(), ref("pairs"))


@pytest.mark.parametrize("name", CASES)
def test_nearest_pillar_and_wall_angle(name):
    a, ref = build(name), lambda k: REF[f"{name}/{k}"]
    same = a._nearest == ref("nearest")
    # points exactly halfway between two pillars may go either way (a KD tree and the
    # brute-force search break ties differently)
    assert same.mean() > 0.999
    d = wrap(a._wall_angle - ref("wall"))
    assert np.abs(d[same]).max() < 1e-5


@pytest.mark.parametrize("name", CASES)
def test_dipole_state(name):
    a, ref = build(name), lambda k: REF[f"{name}/{k}"]
    d, owner = a.defect_positions()
    assert np.allclose(d, ref("defects")) and np.array_equal(owner, ref("owner"))
    assert np.array_equal(a.orientation_index(), ref("orient"))


def test_clock_angles():
    assert np.allclose(clock_to_angle([3, 6, 12]), [np.pi / 2, np.pi, 2 * np.pi])
    assert np.allclose(angle_to_clock([0.0, np.pi / 2, -np.pi / 2]), [12, 3, 9])
    assert np.allclose(wrap([3 * np.pi, -np.pi, np.pi]), [np.pi, np.pi, np.pi])
    a = PillarArray.kara2025(n_cols=2, n_rows=2).set_uniform(8)
    assert np.allclose(a.dipole_clock(), 8)


def test_anchoring_and_errors():
    assert Anchoring.parse("rubbed").kind == "planar"
    assert Anchoring.parse({"kind": "homeotropic", "pretilt": 2}).tilt == pytest.approx(np.radians(88))
    with pytest.raises(ValueError):
        Anchoring("sideways")
    with pytest.raises(ValueError):
        PillarArray(n_cols=3, periodic=True)              # periodic hexagonal needs an even n_cols
    a = PillarArray.kara2025(top_anchoring={"kind": "planar", "azimuth": 45})
    assert np.allclose(a.aligning_field(), [0.0, 0.02 * 0.75])
    assert not PillarArray(top_anchoring="homeotropic").has_inplane
