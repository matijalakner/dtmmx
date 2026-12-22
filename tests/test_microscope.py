import numpy as np

from dtmmx import Sample, planar
from dtmmx.microscope import illumination_directions, objective


def grating_sample(nx=64, period_pixels=16):
    # planar director rotating along x: a polarization grating
    d = np.zeros((6, 4, nx, 3))
    phi = np.pi * np.arange(nx) / period_pixels
    d[..., 0], d[..., 1] = np.cos(phi), np.sin(phi)
    return Sample(d, thickness=1500.0, pixelsize=100.0)


def test_directions_lie_inside_the_condenser_aperture():
    dirs = illumination_directions((64, 64), 100.0, 550.0, na=0.3, max_directions=13)
    assert 1 < len(dirs) <= 13
    assert all(beta <= 0.3 + 1e-12 for beta, *_ in dirs)
    assert any(beta == 0.0 for beta, *_ in dirs)               # normal incidence included


def test_tiny_objective_aperture_gives_a_uniform_image():
    # only the zero-order plane wave gets through: no structure is left in the image
    s = grating_sample()
    img = s.intensity(550.0, na_objective=0.01)
    assert img.std() < 1e-10 * img.mean() + 1e-14


def test_wide_objective_aperture_changes_nothing():
    s = grating_sample()
    assert np.allclose(s.intensity(550.0, na_objective=0.95), s.intensity(550.0), atol=1e-12)


def test_isotropic_sample_stays_dark_under_oblique_illumination():
    s = Sample(planar((4, 32, 32)), thickness=2000.0, pixelsize=100.0, no=1.5, ne=1.5)
    assert s.intensity(550.0, na_condenser=0.3).max() < 1e-12


def test_condenser_averages_close_to_normal_incidence_for_a_retarder():
    s = Sample(planar((10, 32, 32), angle=np.pi / 4), thickness=2000.0, pixelsize=100.0)
    normal = s.intensity(550.0).mean()
    cone = s.intensity(550.0, na_condenser=0.2).mean()
    assert abs(cone - normal) < 0.03       # small angles change the retardation a little ...
    assert abs(cone - normal) > 1e-6       # ... but they do change it


def test_focus_can_be_undone():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(2, 32, 32)) + 1j * rng.normal(size=(2, 32, 32))
    g = objective(objective(f, 100.0, 550.0, na=0.5, focus=3000.0), 100.0, 550.0, na=0.5, focus=-3000.0)
    h = objective(f, 100.0, 550.0, na=0.5)
    assert np.allclose(g, h, atol=1e-10)
