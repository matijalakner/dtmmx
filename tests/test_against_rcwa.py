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


def test_sharp_stripes_need_betamax_above_one():
    # orders with 1 < beta < n propagate inside the sample; cutting them at 0.9 (vacuum)
    # loses light that couples back into the low orders
    ref = stripes_reference(1.5)
    d, mask = stripes(1.5)
    good = efficiencies(propagate(d, mask, 1.5, betamax=1.4), 4)
    for m in range(-3, 4):
        assert good[m] == pytest.approx(ref.get(m, 0.0), abs=3e-3), m


def test_high_contrast_stripes_are_the_limit_of_the_method():
    # 1.33 host next to 1.5/1.65 LC with sharp edges: beam propagation is a few % off,
    # and betamax = 0.9 makes it much worse. This documents the limit, so a future
    # improvement shows up as a failing (too strict) bound here.
    ref = stripes_reference(1.33)
    d, mask = stripes(1.33)
    cut = efficiencies(propagate(d, mask, 1.33, betamax=0.9), 4)
    wide = efficiencies(propagate(d, mask, 1.33, betamax=1.4), 4)
    assert abs(cut[0] - ref[0]) > 0.1
    assert abs(wide[0] - ref[0]) < 0.04
