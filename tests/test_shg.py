"""Second-harmonic generation (dtmm2) against Boyd's undepleted formula."""
import numpy as np
import pytest

from dtmmx import chi2_uniaxial, shg_image

EPS0, C0 = 8.8541878128e-12, 299_792_458.0


def boyd(d, i, l, nw, n2w, wl):
    dk = 4 * np.pi * (n2w - nw) / wl
    return 8 * np.pi ** 2 * d ** 2 * i ** 2 * l ** 2 * np.sinc(dk * l / 2 / np.pi) ** 2 / (EPS0 * C0 * nw ** 2 * n2w * wl ** 2)


def test_uniform_polar_layer_follows_boyd():
    # director along x, x-polarized pump, isotropic indices and index-matched covers
    no = lambda wl: 1.5 if wl > 700 else 1.52      # n(ω) = 1.5, n(2ω) = 1.52
    d = np.zeros((10, 2, 2, 3))
    d[..., 0] = 1.0
    for thickness in (2000.0, 10_000.0):
        img = shg_image(d, thickness, 1064.0, no, no, d33=10e-12, intensity=1e13, n_in=no, n_out=no)
        expected = boyd(10e-12, 1e13, thickness * 1e-9, 1.5, 1.52, 1064e-9)
        assert img == pytest.approx(np.full((2, 2), expected), rel=1e-3)


def test_reversed_polarity_halves_cancel():
    d = np.zeros((10, 1, 1, 3))
    d[:5, ..., 0], d[5:, ..., 0] = 1.0, -1.0
    img = shg_image(d, 4000.0, 1064.0, 1.5, 1.5, d33=10e-12, n_in=1.5, n_out=1.5)
    one = shg_image(d[:5], 2000.0, 1064.0, 1.5, 1.5, d33=10e-12, n_in=1.5, n_out=1.5)
    assert img.max() < 1e-12 * one.max()


def test_analyzer_selects_polarization():
    # pump and polar axis along x: the SH is x polarized
    d = np.zeros((10, 1, 1, 3))
    d[..., 0] = 1.0
    x = shg_image(d, 3000.0, 1064.0, 1.5, 1.6, d33=10e-12, analyzer=0.0)
    y = shg_image(d, 3000.0, 1064.0, 1.5, 1.6, d33=10e-12, analyzer=np.pi / 2)
    assert y.max() < 1e-20 * x.max()


def test_chi2_uniaxial_components():
    chi = chi2_uniaxial([0, 0, 1], d33=3.0, d31=1.0, d15=2.0)
    assert chi[2, 2, 2] == 6.0 and chi[2, 0, 0] == 2.0 and chi[0, 0, 2] == 4.0 and chi[0, 2, 0] == 4.0
