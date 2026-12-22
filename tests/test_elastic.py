import numpy as np
import pytest

from dtmmx import FIVE_CB, PillarCell, _core, director_to_q, q_to_director


def hybrid(nz, total):
    """1D cell: planar (along x) at the top, tilted by `total` in the xz plane at the bottom."""
    d = np.zeros((nz, 1, 1, 3))
    d[..., 0] = 1.0
    d[-1, ..., 0], d[-1, ..., 2] = np.cos(total), np.sin(total)
    fixed = np.zeros((nz, 1, 1), bool)
    fixed[0] = fixed[-1] = True
    return d, fixed


def tilt(q):
    d, _ = q_to_director(q)
    d = d[:, 0, 0] * np.sign(d[:, 0, 0, :1])     # n and -n are the same
    return np.arctan2(d[:, 2], d[:, 0])


def relaxed_tilt(frank, nz=21, total=1.2, steps=40_000):
    d, fixed = hybrid(nz, total)
    s_eq = (1 + np.sqrt(1 + 96)) / 16
    q = np.ascontiguousarray(director_to_q(d, s_eq))
    q, change = _core.relax_q(q, fixed, (1.0, 1.0, 1.0), 1.0, steps, frank=frank)
    assert change < 1e-9
    return tilt(q)


def test_equal_constants_are_the_one_constant_model():
    assert np.allclose(relaxed_tilt((5.0, 5.0, 5.0)), relaxed_tilt(None), atol=1e-12)


def test_deformation_moves_to_where_it_is_cheap():
    # near the planar side (small tilt) the deformation is mostly splay, near the tilted
    # side mostly bend. With K33 > K11 the director turns faster on the splay side, so
    # the tilt in the middle of the cell is larger than with equal constants
    mid = 10
    assert relaxed_tilt((6.4, 3.0, 10.0))[mid] > relaxed_tilt(None)[mid] + 0.02


def test_frank_constants_must_be_positive():
    d, fixed = hybrid(5, 0.5)
    q = np.ascontiguousarray(director_to_q(d, 0.68))
    with pytest.raises(ValueError):
        _core.relax_q(q, fixed, (1.0, 1.0, 1.0), 1.0, 10, frank=(6.4, 0.0, 10.0))


def test_pillar_cell_accepts_5cb():
    cell = PillarCell(pitch=4000.0, pillar_radius=1000.0, pillar_height=1000.0,
                      lc_thickness=2000.0, n_cells=1, pixels=16, nz=8, **FIVE_CB)
    info = cell.relax(steps=2000)
    assert np.isfinite(info["change"])
    assert cell.frank == (6.4, 3.0, 10.0) and cell.ne == 1.71
