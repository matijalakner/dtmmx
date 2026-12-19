import numpy as np
import pytest

from dtmmx import _core

EYE = np.eye(3, dtype=complex)


def plane_wave(n=16, pol=(1, 0)):
    f = np.zeros((2, n, n), complex)
    f[0], f[1] = pol
    return f


@pytest.mark.parametrize("n1, n2", [(1.0, 1.5), (1.5, 1.0), (1.33, 1.7)])
def test_normal_incidence_fresnel(n1, n2):
    t, r = _core.interface(plane_wave(), 100.0, 550.0, n1 ** 2 * EYE, n2 ** 2 * EYE)
    assert t[0] == pytest.approx(np.full((16, 16), 2 * n1 / (n1 + n2)))
    assert r[0] == pytest.approx(np.full((16, 16), (n1 - n2) / (n1 + n2)))
    # energy: n2|t|² + n1|r|² = n1
    assert n2 * abs(t[0, 0, 0]) ** 2 + n1 * abs(r[0, 0, 0]) ** 2 == pytest.approx(n1)


def test_there_and_back_again():
    # glass → air going up, then air → glass coming down: t_up·t_down = 1 − r²
    up, r = _core.interface(plane_wave(), 100.0, 550.0, 2.25 * EYE, EYE, False)
    back, _ = _core.interface(up, 100.0, 550.0, EYE, 2.25 * EYE, True)
    assert back[0, 0, 0] == pytest.approx(1 - r[0, 0, 0] ** 2)