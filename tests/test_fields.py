"""Electric field (Fréedericksz) and chirality (cholesteric pitch) in physical units."""
import numpy as np
import pytest

from dtmmx import FIVE_CB, PillarCell

EPS0 = 8.8541878128e-12


def planar_cell(nz=21, **kw):
    """No pillars, planar top and wafer along x, 2 µm, seeded with a small tilt."""
    start = np.zeros((nz, 4, 4, 3))
    start[..., 0], start[..., 2] = np.cos(0.05), np.sin(0.05)
    params = dict(pitch=2000.0, pillar_radius=500.0, pillar_height=0.0, lc_thickness=2000.0,
                  n_cells=1, pixels=4, nz=nz, top="planar", director=start)
    params.update(FIVE_CB)
    params.update(kw)
    return PillarCell(**params)


def mid_tilt(cell):
    d = cell.director_field()[:, 0, 0]
    return abs(np.arcsin(np.clip(d[len(d) // 2, 2], -1, 1)))


def threshold_field():
    """E_c = (π/d)·√(K11/(ε0·Δε)) in V/µm for 5CB in a 2 µm cell (V_c ≈ 0.74 V)."""
    k11 = FIVE_CB["frank"][0] * 1e-12
    return np.pi / 2e-6 * np.sqrt(k11 / (EPS0 * FIVE_CB["delta_eps"])) * 1e-6


def test_5cb_threshold_voltage_is_the_textbook_value():
    assert threshold_field() * 2.0 == pytest.approx(0.74, abs=0.01)     # volts over 2 µm


@pytest.mark.parametrize("factor, tilted", [(0.8, False), (1.5, True)])
def test_freedericksz_transition(factor, tilted):
    cell = planar_cell(electric_field=(0.0, 0.0, factor * threshold_field()))
    cell.relax(wafer="planar", xi=cell.dz, steps=150_000, tol=1e-11)
    assert (mid_tilt(cell) > 0.5) == tilted, mid_tilt(cell)


def test_negative_anisotropy_does_not_tilt_a_planar_cell():
    cell = planar_cell(electric_field=(0.0, 0.0, 3 * threshold_field()), delta_eps=-5.0)
    cell.relax(wafer="planar", xi=cell.dz, steps=30_000, tol=1e-11)
    assert mid_tilt(cell) < 1e-3


def test_field_needs_elastic_constants():
    cell = planar_cell(electric_field=(0.0, 0.0, 1.0), frank=None)
    with pytest.raises(ValueError, match="pN"):
        cell.relax(wafer="planar", steps=10)


def test_cholesteric_cell_of_half_a_pitch_twists_by_pi():
    nz = 21
    phi0 = 0.5 * np.pi * np.arange(nz) / (nz - 1)           # seed halfway to the π twist
    start = np.zeros((nz, 4, 4, 3))
    start[..., 0], start[..., 1] = np.cos(phi0)[:, None, None], np.sin(phi0)[:, None, None]
    cell = planar_cell(nz=nz, director=start, helix_pitch=4000.0)   # pitch = 2·thickness
    cell.relax(wafer="planar", xi=cell.dz, steps=150_000, tol=1e-11)
    d = cell.director_field()[:, 0, 0]
    phi = np.unwrap(2 * np.arctan2(d[:, 1], d[:, 0])) / 2
    phi -= phi[0]
    assert phi == pytest.approx(np.pi * np.arange(nz) / (nz - 1), abs=0.03)
