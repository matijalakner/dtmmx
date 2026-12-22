import numpy as np

import dtmmx
from dtmmx import PillarCell, director_to_q, q_to_director


def test_q_roundtrip():
    rng = np.random.default_rng(1)
    n = rng.normal(size=(50, 3))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    d, s = q_to_director(director_to_q(n, 0.6))
    assert np.allclose(s, 0.6)
    assert np.allclose(abs((d * n).sum(-1)), 1.0)       # same axis (the sign of n is arbitrary)


def test_relax_q_twist_from_python():
    nz = 21
    total = np.pi / 3
    d = np.zeros((nz, 2, 2, 3))
    d[..., 0] = 1.0
    d[-1] = [np.cos(total), np.sin(total), 0.0]
    a, b, c = -1.0, 1.0, 4.0
    s = (b + np.sqrt(b * b - 24 * a * c)) / (4 * c)
    fixed = np.zeros((nz, 2, 2), bool)
    fixed[0] = fixed[-1] = True
    q, change = dtmmx.relax_q(director_to_q(d, s), fixed, (1.0, 1.0, 1.0), 1.0, 20_000)
    director, _ = q_to_director(q)
    phi = np.arctan2(director[:, 0, 0, 1], director[:, 0, 0, 0]) % np.pi
    assert change < 1e-9
    assert np.allclose(phi, total * np.arange(nz) / (nz - 1), atol=1e-2)


def small_cell(**kw):
    args = dict(pitch=4000.0, pillar_radius=1000.0, pillar_height=1500.0, lc_thickness=3000.0,
                n_cells=1, pixels=32, nz=12)
    args.update(kw)
    return PillarCell(**args)


def test_pillar_cell_relaxes_and_keeps_anchoring():
    c = small_cell()
    info = c.relax()
    assert info["change"] < 1e-7
    d = c.director_field()
    assert np.allclose(np.linalg.norm(d, axis=-1), 1.0)
    assert np.allclose(abs(d[0, :, :, 2]), 1.0)                # homeotropic top kept
    fixed, d_fixed = c.anchoring()
    assert np.allclose(abs((d[fixed] * d_fixed[fixed]).sum(-1)), 1.0, atol=1e-6)


def test_no_pillars_homeotropic_cell_stays_homeotropic():
    c = small_cell(pillar_height=0.0)
    c.relax()
    assert np.allclose(abs(c.director_field()[..., 2]), 1.0, atol=1e-6)
    assert c.intensity(550.0).max() < 1e-6
