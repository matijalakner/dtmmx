"""Covers (n_in, n_out) and multiple passes (npass) against exact 1D results."""
import numpy as np
import pytest

from dtmmx import Sample, _core, planar

SILVER = 0.055 + 3.32j


@pytest.mark.parametrize("wl", [500.0, 550.0, 600.0])
def test_glass_slab_in_air_gives_airy_fringes(wl):
    d, n = 1000.0, 1.5
    s = Sample(planar((10, 4, 4)), thickness=d, pixelsize=100.0, no=n, ne=n,
               n_in=1.0, n_out=1.0, npass=40)
    r = ((n - 1) / (n + 1)) ** 2
    delta = 2 * np.pi * n * d / wl
    airy = (1 - r) ** 2 / ((1 - r) ** 2 + 4 * r * np.sin(delta) ** 2)
    assert s.intensity(wl, 0.0, 0.0) == pytest.approx(np.full((4, 4), airy), abs=1e-10)


def test_single_pass_has_both_fresnel_losses():
    s = Sample(planar((10, 4, 4)), thickness=1000.0, pixelsize=100.0, no=1.5, ne=1.5,
               n_in=1.0, n_out=1.0)
    assert s.intensity(550.0, 0.0, 0.0).mean() == pytest.approx((1 - 0.04) ** 2, abs=1e-12)


def test_no_covers_is_the_old_behaviour():
    a = Sample(planar((10, 8, 8), np.pi / 4), thickness=2000.0, pixelsize=100.0)
    b = Sample(planar((10, 8, 8), np.pi / 4), thickness=2000.0, pixelsize=100.0, npass=5)
    assert np.allclose(a.intensity(550.0), b.intensity(550.0), atol=1e-14)


@pytest.mark.parametrize("wl", [500.0, 550.0, 600.0])
def test_birefringent_layer_on_silver_matches_the_1d_solver(wl):
    # air | LC at 45° | silver, all reflections included: equals the exact 4x4 S-matrix
    d = 1000.0
    s = Sample(planar((10, 4, 4), np.pi / 4), thickness=d, pixelsize=100.0, no=1.5, ne=1.65,
               n_in=1.0, mirror=SILVER, npass=60)
    r, _ = _core.stack_rt(1.0, [([1.5 ** 2, 1.5 ** 2, 1.65 ** 2], (0.0, np.pi / 2, np.pi / 4), d)],
                          SILVER, np.array([wl]), 0.0, 0.0)
    exact = abs(r[0]) ** 2
    assert s.intensity(wl, 0.0, 0.0).mean() == pytest.approx(exact[0, 0], abs=1e-6)
    assert s.intensity(wl, 0.0, np.pi / 2).mean() == pytest.approx(exact[0, 1], abs=1e-6)
