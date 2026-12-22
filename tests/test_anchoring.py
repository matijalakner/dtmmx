import numpy as np
import pytest

from dtmmx import FIVE_CB, PillarCell


def hybrid_cell(w=None, frank=FIVE_CB["frank"], nz=21):
    """No pillars: homeotropic top, planar wafer, 2 µm of 5CB (a hybrid cell).

    The start is a linear tilt in the xz plane. Starting from "homeotropic everywhere"
    would be exactly symmetric between tilting towards +x and −x, and the Q-tensor
    would melt into a biaxial wall instead of choosing a side (like a 90° twist would)."""
    tilt = np.linspace(np.pi / 2, 0.0, nz)[:, None, None]
    start = np.zeros((nz, 4, 4, 3))
    start[..., 0], start[..., 2] = np.cos(tilt), np.sin(tilt)
    return PillarCell(pitch=2000.0, pillar_radius=500.0, pillar_height=0.0, lc_thickness=2000.0,
                      n_cells=1, pixels=4, nz=nz, top="homeotropic", frank=frank,
                      anchoring_strength=w, director=start)


def surface_tilts(cell):
    cell.relax(wafer="planar", xi=cell.dz, steps=200_000, tol=1e-10)
    d = cell.director_field()[:, 0, 0]
    tilt = np.arcsin(np.clip(np.abs(d[:, 2]), 0, 1))     # angle from the plane
    return tilt[0], tilt[-1]                              # top, wafer


def test_extrapolation_length_of_5cb():
    cell = hybrid_cell(w=1e-5)
    k_ref = (3 * 3.0 - 6.4 + 10.0) / 3
    assert cell.extrapolation_length() == pytest.approx(k_ref / 1e-5 * 1e-3)   # ≈ 420 nm


def test_weak_anchoring_needs_the_elastic_constants():
    with pytest.raises(ValueError, match="pN"):
        hybrid_cell(w=1e-5, frank=None).relax(wafer="planar", steps=10)


def test_strong_w_is_strong_anchoring():
    top, wafer = surface_tilts(hybrid_cell(w=1e-2))       # b ≈ 0.4 nm ≪ d
    assert top == pytest.approx(np.pi / 2, abs=0.01) and wafer == pytest.approx(0.0, abs=0.01)


def rapini_papoulias_deviation(b, d):
    """One constant, equal weak anchoring on both sides of a hybrid cell: each surface gives
    way by δ, the twist-free linear profile turns by π/2 − 2δ, and the torque balance
    K(π/2 − 2δ)/d = W/2·sin 2δ  ⇔  (b/d)(π/2 − 2δ) = ½ sin 2δ  is solved by bisection."""
    lo, hi = 0.0, np.pi / 4
    for _ in range(60):
        mid = (lo + hi) / 2
        if b / d * (np.pi / 2 - 2 * mid) > 0.5 * np.sin(2 * mid):
            lo = mid
        else:
            hi = mid
    return mid


def test_weak_anchoring_follows_rapini_papoulias():
    cell = hybrid_cell(w=1e-5, frank=(5.0, 5.0, 5.0))       # b = 500 nm, d = 2 µm
    top, wafer = surface_tilts(cell)
    expected = rapini_papoulias_deviation(cell.extrapolation_length(), cell.lc_thickness)
    assert np.pi / 2 - top == pytest.approx(expected, abs=np.radians(1.0))
    assert wafer == pytest.approx(expected, abs=np.radians(1.0))


def test_the_stiff_side_gives_way_more():
    # 5CB: near the homeotropic top the deformation is bend (K33 = 10 pN), near the planar
    # wafer splay (K11 = 6.4 pN). The stiffer deformation pushes harder on its surface.
    top, wafer = surface_tilts(hybrid_cell(w=1e-5))
    assert (np.pi / 2 - top) > wafer + np.radians(2.0)
