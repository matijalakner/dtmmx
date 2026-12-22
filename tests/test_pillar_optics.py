"""3D director, quick Jones image, exact column response and the diffractive microscope of a
PillarArray. tests/data/pillar_optics.npz holds the material package's sample(), its
dielectric tensors (to_optical_data), pom_image() and column_response() for four arrays."""
from pathlib import Path

import numpy as np
import pytest

from dtmmx import PillarArray, PillarOptics, wrap

REF = np.load(Path(__file__).parent / "data" / "pillar_optics.npz")

CASES = {
    "hex_periodic": (dict(n_cols=4, n_rows=4, periodic=True), 500, (0, np.sqrt(3) * 70, 0, 70)),
    "hex_open": (dict(n_cols=3, n_rows=3), 700, None),
    "thick_planar": (dict(n_cols=4, n_rows=4, periodic=True, cell_thickness=40.0,
                          top_anchoring={"kind": "planar", "azimuth": 30, "strength": 0.05},
                          bottom_anchoring={"kind": "planar", "azimuth": -40}), 1000, None),
    "glass_su8": (dict(n_cols=3, n_rows=3, substrate_material="bk7", pillar_material="su8",
                       top_material="air"), None, None),
}


def build(name):
    kw, px, region = CASES[name]
    a = PillarArray.kara2025(**kw).set_uniform(4)
    a.relax_q()
    return a, px, region


@pytest.mark.parametrize("name", CASES)
def test_sampling_and_tensors_match_the_material_package(name):
    a, px, region = build(name)
    _, _, mask, phi, S = a.sample(px, region)
    assert np.array_equal(mask, REF[f"{name}/mask"])
    assert np.abs(wrap(2 * (phi - REF[f"{name}/phi"]))).max() < 1e-5
    assert np.abs(S - REF[f"{name}/S"]).max() < 1e-6
    eps, _ = a.epsilon_3d(550.0, 20, px, region)
    assert np.abs(eps[::4, ::9, ::9] - REF[f"{name}/eps_sub"]).max() < 1e-10


@pytest.mark.parametrize("name", CASES)
def test_jones_image_and_column_match_the_material_package(name):
    a, _, _ = build(name)
    assert np.abs(a.pom_image() - REF[f"{name}/pom"]).max() < 1e-6
    ny, nx = a.shape
    for pol, ana in [(0, 90), (45, 135), (0, 0), (0, None)]:
        r = a.column_response(nx // 3, ny // 3, 550, pol, ana)
        assert [r["R"], r["T"]] == pytest.approx(list(REF[f"{name}/col_{pol}_{ana}"]), abs=1e-10)


def test_twisted_column_conserves_energy_on_glass():
    a, _, _ = build("thick_planar")
    a.substrate_material = a.top_material = a.pillar_material = __import__("dtmmx").get_material("glass")
    r = a.column_response(3, 3, 550, 0, None)
    assert r["R"] + r["T"] == pytest.approx(1.0, abs=1e-10)


@pytest.fixture(scope="module")
def cell():
    a = PillarArray.kara2025(n_cols=4, n_rows=4, periodic=True).set_uniform(6)
    a.relax_q()
    return a


def test_lc_reference_makes_the_pillar_material_irrelevant(cell):
    """Si absorbs within ~1 µm, so what comes back out of the LC must not depend on whether
    the pillars are silicon or an index-matched absorber. With the LC as reference medium the
    two agree; with the layer mean (n ≈ 2.6 here) the silicon version loses most of the light."""
    kw = dict(pixelsize=1000, nz=10)
    lc_si = cell.optics(pillars="material", reference="lc", **kw).view_intensity(550.0)
    lc_black = cell.optics(pillars="black", reference="lc", **kw).view_intensity(550.0)
    mean_si = cell.optics(pillars="material", reference="mean", **kw).view_intensity(550.0)
    assert lc_si.mean() == pytest.approx(lc_black.mean(), rel=0.05)
    assert mean_si.mean() < 0.5 * lc_si.mean()


def test_reference_is_the_lc_average(cell):
    o = cell.optics(pixelsize=1000, nz=10)
    eps, pillar3 = o._tensors(550.0)
    ref = o.reference_epsilon(550.0)
    k = 3
    assert np.allclose(ref[k], eps[k][~pillar3[k]].mean(axis=0))


def test_batched_directions_use_the_reference_too(cell):
    o = cell.optics(pixelsize=1000, nz=10, cover=False)
    from dtmmx.microscope import illumination_directions, objective, tilted_wave
    fast = o.intensity(550.0, 0.0, np.pi / 2, na_condenser=0.15, max_directions=5)
    dirs = illumination_directions(o.shape, o.pixelsize, 550.0, 0.15, 5)
    assert len(dirs) > 1
    slow = np.zeros(o.shape)
    for beta, phi, kx, ky in dirs:
        out = objective(o.output(tilted_wave(o.shape, o.pixelsize, kx, ky, 0.0), 550.0, beta, phi),
                        o.pixelsize, 550.0)
        slow += abs(out[1]) ** 2
    assert np.allclose(fast, slow / len(dirs), atol=1e-12)


def test_options_are_checked(cell):
    with pytest.raises(ValueError):
        PillarOptics(cell, pillars="green")
    with pytest.raises(ValueError):
        cell.optics(reference="median")
    with pytest.raises(ValueError):
        PillarArray.kara2025(n_cols=3, n_rows=3).periodic_unit()
