"""dtmmx.materials against the values of the original `material` package."""
import json

import numpy as np
import pytest

import dtmmx
from dtmmx import (IsotropicMaterial, LCMaterial, RefractiveIndex, as_index, get_lc, get_material,
                   uniaxial_eigenvalues)

WL = [450, 550, 650]


@pytest.mark.parametrize("index, expected", [
    (RefractiveIndex("constant", value=1.5), [1.5, 1.5, 1.5]),
    (RefractiveIndex("cauchy", coefficients=[1.50, 0.004, 0.0]), [1.5198, 1.5132, 1.5095]),
    (RefractiveIndex("sellmeier", B=[1.03961212, 0.231792344, 1.01046945],
                     C=[0.00600069867, 0.0200179144, 103.560653]), [1.5253, 1.5185, 1.5145]),
    (RefractiveIndex("table", wavelength_nm=[400, 500, 600, 700], n=[1.60, 1.58, 1.57, 1.565]),
     [1.59, 1.575, 1.5675]),
    (RefractiveIndex("callable", func=lambda lam: 1.45 + 3000 / lam ** 2), [1.4648, 1.4599, 1.4571]),
])
def test_index_models(index, expected):
    assert np.allclose(index(WL), expected, atol=5e-5)


def test_table_refuses_wavelengths_outside_its_range():
    t = RefractiveIndex("table", wavelength_nm=[400, 700], n=[1.5, 1.5])
    with pytest.raises(ValueError):
        t(800)


def test_index_round_trips_through_a_dict():
    for x in [1.5, 0.2 + 3.1j, (1.5, 0.004), {"model": "sellmeier", "B": [1.0], "C": [0.01]}]:
        n = as_index(x)
        assert np.allclose(RefractiveIndex.from_dict(json.loads(json.dumps(n.to_dict())))(WL), n(WL))


def test_presets():
    assert get_material("Si").n(550) == pytest.approx(4.08 + 0.04j)
    assert get_material("water").n(589) == pytest.approx(1.3329, abs=1e-4)
    assert get_material("silicon").is_absorbing() and not get_material("bk7").is_absorbing()
    for name, no, ne in [("5CB", 1.5360, 1.7249), ("E7", 1.5269, 1.7497)]:
        lc = get_lc(name)
        assert lc.n_o(550) == pytest.approx(no, abs=5e-5)
        assert lc.n_e(550) == pytest.approx(ne, abs=5e-5)
    assert get_lc("5CB").delta_eps == pytest.approx(12.8)


def test_order_parameter_eigenvalues():
    lc = LCMaterial(no=(1.495, 0.0060, 0.0), ne=(1.690, 0.0090, 0.0010))
    assert np.allclose(lc.epsv(550, 1.0), [2.2947, 2.2947, 2.9953], atol=5e-5)
    assert np.allclose(lc.epsv(550, 0.5), [2.4115, 2.4115, 2.7617], atol=5e-5)
    e = uniaxial_eigenvalues(0.0, 2.0, 3.0)
    assert np.allclose(e, 7 / 3)


def test_files_and_material_dirs(tmp_path, monkeypatch):
    (tmp_path / "si_example.csv").write_text("wl_um, n, k\n0.40, 5.57, 0.39\n0.50, 4.30, 0.07\n"
                                            "0.60, 3.94, 0.03\n0.70, 3.79, 0.01\n")
    LCMaterial(name="MyLC", no=1.5, ne=(1.7, 0.01)).save(tmp_path / "MyLC.json")
    monkeypatch.setattr(dtmmx.materials, "MATERIAL_DIRS", [])
    dtmmx.add_material_dir(tmp_path)
    assert dtmmx.list_presets()["files"] == ["MyLC.json", "si_example.csv"]
    assert get_material("si_example").n(550) == pytest.approx(4.12 + 0.05j)
    lc = get_lc("MyLC")
    assert lc.name == "MyLC" and lc.n_e(1000) == pytest.approx(1.71)


def test_materials_plug_into_samples():
    lc, si = get_lc("5CB"), get_material("silicon")
    s = dtmmx.Sample(dtmmx.planar((10, 4, 4), np.pi / 4), thickness=5000, pixelsize=100,
                     no=lc.n_o, ne=lc.n_e, mirror=si.n)
    assert s.intensity(550.0, 0.0, np.pi / 2).mean() == pytest.approx(0.1766, abs=5e-5)
    kw = lc.cell_parameters()
    assert kw["frank"] == (6.4, 3.0, 10.0) and callable(kw["no"])
