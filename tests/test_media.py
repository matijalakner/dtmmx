"""dtmm2's general media: optically active and magnetic layers."""
import numpy as np
import pytest

from dtmmx import chiral_medium, magnetic_medium, stack_rt_general


def test_optical_activity_rotates_polarization():
    wl, d, kappa = 550.0, 5000.0, 0.01
    cover = 1.5
    r, t = stack_rt_general(cover, [(chiral_medium(1.5, kappa), d)], cover, [wl])
    angle = kappa * 2 * np.pi / wl * d
    assert abs(t[0, 0, 0]) == pytest.approx(abs(np.cos(angle)), abs=1e-9)
    assert abs(t[0, 1, 0]) == pytest.approx(abs(np.sin(angle)), abs=1e-9)
    assert abs(r).max() < 1e-12


def test_impedance_matched_magnetic_layer_is_invisible_at_normal_incidence():
    r, t = stack_rt_general(1.0, [(magnetic_medium(2.0, 2.0), 400.0)], 1.0, [500.0, 600.0])
    assert abs(r).max() < 1e-12 and np.allclose(abs(t[:, 0, 0]), 1.0)
