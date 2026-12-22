import numpy as np
import pytest

import dtmmx
from dtmmx import Sample, planar, twisted

WL = np.linspace(400, 700, 16)


def test_bad_director_shape_is_rejected():
    with pytest.raises(ValueError):
        Sample(np.zeros((4, 8, 8)), thickness=1000.0, pixelsize=100.0)


def test_uniform_sample_matches_1d_jones():
    # a uniform planar cell at 45° must give the same crossed-polarizer
    # transmission as the 1D Jones solver
    s = Sample(planar((10, 8, 8), angle=np.pi / 4), thickness=2000.0, pixelsize=100.0)
    for wl in (450.0, 550.0, 650.0):
        img = s.intensity(wl)
        j = dtmmx.jones_director(s.director[:, 0, 0, :].copy(), 1.5, 1.6, s.dz, np.array([wl]), 0.0, 0.0)
        assert np.allclose(img, abs(j[0, 1, 0]) ** 2, atol=1e-10)


def test_crossed_polarizers_without_lc_are_dark_and_parallel_are_white():
    # an "LC" with no = ne is isotropic: nothing passes crossed polarizers
    s = Sample(planar((4, 8, 8)), thickness=2000.0, pixelsize=100.0, no=1.5, ne=1.5)
    assert np.allclose(s.image(WL), 0.0, atol=1e-6)
    assert np.allclose(s.image(WL, analyzer=0.0), 1.0, atol=3e-3)


def test_twisted_nematic_follows_gooch_tarry():
    # 90° twisted cell: crossed-polarizer transmission = 1 − Gooch–Tarry (no reflections)
    d, wl = 20_000.0, 550.0
    s = Sample(twisted((200, 4, 4)), thickness=d, pixelsize=100.0)
    u = 2 * d * 0.1 / wl
    parallel = np.sin(np.pi / 2 * np.sqrt(1 + u**2)) ** 2 / (1 + u**2)
    assert np.allclose(s.intensity(wl), 1 - parallel, atol=1e-4)


def test_dispersion_models_are_accepted():
    s = Sample(planar((4, 8, 8), angle=np.pi / 4), thickness=2000.0, pixelsize=100.0,
               no=dtmmx.Dispersion.cauchy(1.49, 0.006), ne=dtmmx.Dispersion.cauchy(1.62, 0.012))
    assert s.image(WL).shape == (8, 8, 3)


def test_mirror_reflects_like_silver():
    # isotropic "LC" (no = ne = 1.5) on silver: reflectance of silver seen from glass
    s = Sample(planar((3, 8, 8)), thickness=1200.0, pixelsize=100.0, no=1.5, ne=1.5,
               mirror=0.055 + 3.32j)
    r = s.intensity(550.0, polarizer=0.0, analyzer=0.0)
    assert np.allclose(r, 0.975447, atol=1e-5)
