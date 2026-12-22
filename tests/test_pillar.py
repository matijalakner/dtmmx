import numpy as np
import pytest

import dtmmx
from dtmmx import PillarCell, director_to_epsilon


def small_cell(**kw):
    args = dict(pitch=4000.0, pillar_radius=1000.0, pillar_height=1500.0, lc_thickness=3000.0,
                n_cells=1, pixels=32, nz=10)
    args.update(kw)
    return PillarCell(**args)


def test_epsilon_path_matches_director_path():
    # same physics through the two Rust entry points: the wiring must agree exactly
    n = 16
    x = (np.arange(n) - n / 2 + 0.5)
    X, Y = np.meshgrid(x, x)
    psi = 0.5 * np.arctan2(Y, X)
    director = np.zeros((6, n, n, 3))
    director[..., 0], director[..., 1] = np.cos(psi), np.sin(psi)
    field = np.zeros((2, n, n), complex)
    field[0] = 1
    a = dtmmx.propagate_director(field, 100.0, 550.0, director, 1.5, 1.7, 300.0)
    b = dtmmx.propagate_epsilon(field, 100.0, 550.0, director_to_epsilon(director, 1.5, 1.7), 300.0)
    assert np.allclose(a, b, atol=1e-12)


def test_uniform_cell_reflects_like_silver():
    # LC and pillars all with index 1.5: a uniform glass layer on silver
    c = small_cell(no=1.5, ne=1.5, n_pillar=1.5)
    r = c.intensity(550.0, polarizer=0.0, analyzer=0.0)
    assert np.allclose(r, 0.975447, atol=1e-5)


def test_pillar_fills_the_right_area():
    c = small_cell(pixels=64)
    bottom = c.pillar_mask()[-1]                      # bottom layer, inside the pillar height
    expected = np.pi * c.pillar_radius**2 / c.pitch**2
    assert abs(bottom.mean() - expected) < 0.02
    assert not c.pillar_mask()[0].any()               # top layer is above the pillar


def test_default_director_is_unit_and_homeotropic_far_away():
    c = small_cell()
    d = c.director_field()
    assert np.allclose(np.linalg.norm(d, axis=-1), 1.0)
    assert np.allclose(d[0, 0, 0], [0, 0, 1], atol=0.05)   # top layer, cell corner


def test_homeotropic_cell_without_pillars_is_dark_between_crossed_polarizers():
    # light along the optic axis sees no birefringence
    c = small_cell(pillar_height=0.0)
    assert c.intensity(550.0).max() < 1e-6


def test_invalid_geometry_is_rejected():
    with pytest.raises(ValueError):
        small_cell(pillar_radius=2500.0)                   # pillars would overlap
    with pytest.raises(ValueError):
        small_cell(pillar_height=4000.0)                   # taller than the cell
    with pytest.raises(ValueError):
        small_cell(top="sideways")
