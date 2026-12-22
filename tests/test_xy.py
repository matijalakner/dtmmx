"""The elastic-dipole (XY) model of PillarArray against the original `material` package.

tests/data/pillar_xy.npz holds the dipole angles, orientation histograms and domain sizes the
material package produced for the six protocols below (no thermal noise: deterministic)."""
from pathlib import Path

import numpy as np
import pytest

from dtmmx import PillarArray

REF = np.load(Path(__file__).parent / "data" / "pillar_xy.npz")

PROTOCOLS = {
    "erase_12": (dict(n_cols=12, n_rows=12), None, lambda a: a.erase(rng=2)),
    "slide_8": (dict(n_cols=12, n_rows=12), 6, lambda a: a.slide_droplet(8, rng=4)),
    "slide_6_square": (dict(n_cols=10, n_rows=10, lattice="square"), 12, lambda a: a.slide_droplet(6, rng=1)),
    "radial_out": (dict(n_cols=12, n_rows=12), 6, lambda a: a.radial_flow(rng=3)),
    "radial_in_nofront": (dict(n_cols=10, n_rows=10), 6, lambda a: a.radial_flow(outward=False, rng=5)),
    "slide_10_global": (dict(n_cols=10, n_rows=10), 6, lambda a: a.slide_droplet(10, front=False, rng=6)),
}


@pytest.mark.parametrize("name", PROTOCOLS)
def test_protocols_match_the_material_package(name):
    kw, start, protocol = PROTOCOLS[name]
    a = PillarArray.kara2025(**kw)
    if start is not None:
        a.set_uniform(start)
    protocol(a)
    assert np.abs(np.angle(np.exp(1j * (a.theta - REF[f"{name}/theta"])))).max() < 1e-9
    assert np.allclose(a.orientation_histogram()[1], REF[f"{name}/hist"])
    assert np.array_equal(a.cluster_sizes(), REF[f"{name}/clusters"])


def test_sliding_droplet_writes_its_direction():
    a = PillarArray.kara2025(n_cols=12, n_rows=12).set_uniform(6)
    a.slide_droplet(8, rng=4)
    hours, frac = a.orientation_histogram()
    assert hours[np.argmax(frac)] == pytest.approx(8.0) and frac.max() == 1.0


def test_relaxation_lowers_the_energy():
    a = PillarArray.kara2025(n_cols=8, n_rows=8).set_random(1)
    e0, _ = a.xy_energy_and_torque(a.theta)
    a.xy_relax()
    e1, torque = a.xy_energy_and_torque(a.theta)
    assert e1 < e0 and np.abs(torque).max() < a.xy["tol"]


def test_thermal_noise_is_reproducible_with_a_seed():
    def run(seed):
        a = PillarArray.kara2025(n_cols=6, n_rows=6).set_uniform(6)
        return a.xy_relax(noise=0.05, max_steps=500, rng=seed).theta
    assert np.array_equal(run(11), run(11))
    assert not np.array_equal(run(11), run(12))
