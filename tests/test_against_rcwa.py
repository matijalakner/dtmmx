"""dtmmx against a rigorous reference (RCWA, validation/rcwa.py) for gratings that are uniform
along y and z. Efficiencies: power per diffraction order, both polarizations, x-polarized
normal incidence."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "validation"))
from rcwa import lamellar, polarization_grating  # noqa: E402

import dtmmx  # noqa: E402

NO, NE, PS, WL = 1.5, 1.65, 100.0, 550.0
TILT = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)          # in-plane director at 45°


def propagate(director, mask=None, nhost=None, betamax=0.9, thickness=2000.0):
    eps = dtmmx.director_to_epsilon(director, NO, NE)
    if mask is not None:
        eps[~mask] = nhost ** 2 * np.eye(3)
    field = np.zeros((2,) + director.shape[1:3], complex)
    field[0] = 1.0
    return dtmmx._core.propagate_epsilon(field, PS, WL, np.ascontiguousarray(eps),
                                         thickness / director.shape[0], 0.0, 0.0, betamax)


def efficiencies(jones, step):
    f = np.fft.fft(jones[:, 0, :], axis=-1) / jones.shape[-1]
    power = (abs(f) ** 2).sum(axis=0)
    return {m: power[(m * step) % jones.shape[-1]] for m in range(-3, 4)}


def stripes(nhost, nz=20, n=64, period=16):
    """LC stripes (director at 45°) alternating with an isotropic host, half a period each."""
    d = np.zeros((nz, n, n, 3))
    mask = np.zeros((nz, n, n), bool)
    lc = (np.arange(n) % period) < period // 2
    d[:, :, lc] = TILT
    mask[:, :, lc] = True
    return d, mask


def stripes_reference(nhost, period=16):
    per = np.zeros((period, 3, 3))
    per[: period // 2] = NO ** 2 * np.eye(3) + (NE ** 2 - NO ** 2) * np.outer(TILT, TILT)
    per[period // 2:] = nhost ** 2 * np.eye(3)
    return lamellar(per, period * PS, 2000.0, WL, n_c=1.55, orders=40)


def test_smooth_polarization_grating():
    phi = np.pi * np.arange(64) / 16
    d = np.zeros((20, 64, 64, 3))
    d[..., 0], d[..., 1] = np.cos(phi), np.sin(phi)
    ref = polarization_grating(NO, NE, 1600.0, 2000.0, WL, np.sqrt((NO ** 2 + NE ** 2) / 2))
    eff = efficiencies(propagate(d), 4)
    for m in range(-2, 3):
        assert eff[m] == pytest.approx(ref.get(m, 0.0), abs=1e-3), m


def test_sharp_stripes_keep_the_waves_that_travel_inside():
    # orders with 1 < beta < n travel inside the sample and couple back into the low
    # orders; the cutoff relative to the medium (0.9·n_low) keeps them
    ref = stripes_reference(1.5)
    d, mask = stripes(1.5)
    eff = efficiencies(propagate(d, mask, 1.5), 4)
    for m in range(-3, 4):
        assert eff[m] == pytest.approx(ref.get(m, 0.0), abs=3e-3), m


def test_a_vacuum_cutoff_inside_the_sample_is_wrong():
    # what dtmmx did before Lesson 28 (and dtmm does): beta < 0.9 in vacuum units.
    # n_low of the mixed layer is about 1.42, so betamax = 0.9/1.42 reproduces it
    ref = stripes_reference(1.33)
    d, mask = stripes(1.33)
    vacuum_cut = efficiencies(propagate(d, mask, 1.33, betamax=0.9 / 1.42), 4)
    assert abs(vacuum_cut[0] - ref[0]) > 0.1


def test_high_contrast_stripes_are_the_limit_of_the_method():
    # 1.33 host next to 1.5/1.65 LC with sharp edges: beam propagation stays a few % off.
    # This documents the limit, so a future improvement shows up here.
    ref = stripes_reference(1.33)
    d, mask = stripes(1.33)
    eff = efficiencies(propagate(d, mask, 1.33), 4)
    assert abs(eff[0] - ref[0]) < 0.04
