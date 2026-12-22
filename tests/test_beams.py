import numpy as np
import pytest

from dtmmx import Sample, aperture, focused_beam, gaussian_beam, planar


def second_moment_radius(field, pixelsize):
    """1/e² radius w of the intensity, from its second moment: <r²> = w²/2."""
    i = (abs(field) ** 2).sum(0)
    ny, nx = i.shape
    y, x = np.mgrid[:ny, :nx] * pixelsize
    cx, cy = (i * x).sum() / i.sum(), (i * y).sum() / i.sum()
    return np.sqrt(2 * (i * ((x - cx) ** 2 + (y - cy) ** 2)).sum() / i.sum())


def test_gaussian_beam_spreads_as_predicted():
    wl, w0, ps = 550.0, 1500.0, 100.0
    zr = np.pi * w0 ** 2 / wl
    for focus in (0.0, zr, 2 * zr):
        f = gaussian_beam((128, 128), ps, wl, w0, focus=focus)
        assert second_moment_radius(f, ps) == pytest.approx(w0 * np.sqrt(1 + (focus / zr) ** 2), rel=1e-2)
        assert (abs(f) ** 2).sum() * ps ** 2 == pytest.approx(1.0)


def test_focused_beam_is_smallest_at_focus_and_keeps_polarization_at_low_na():
    wl, ps = 550.0, 50.0
    sizes = [second_moment_radius(focused_beam((128, 128), ps, wl, 0.3, focus=f), ps)
             for f in (-3000.0, 0.0, 3000.0)]
    assert sizes[1] < sizes[0] and sizes[1] < sizes[2]
    f = focused_beam((128, 128), ps, wl, 0.3)
    assert (abs(f[1]) ** 2).sum() < 1e-3 * (abs(f[0]) ** 2).sum()
    # high NA: the lens rotates part of the polarization (the four-lobed Ey of Richards–Wolf)
    g = focused_beam((128, 128), ps, wl, 0.9)
    assert (abs(g[1]) ** 2).sum() > 1e-3 * (abs(g[0]) ** 2).sum()


def test_aperture_is_a_soft_disc():
    a = aperture((64, 64), 100.0, 3200.0, edge=400.0)
    assert a[32, 32] == 1.0 and a[0, 0] == 0.0 and 0 < a.mean() < 1


def test_beam_through_a_uniform_retarder_keeps_its_shape():
    # a homogeneous sample changes only the polarization, not the beam profile
    s = Sample(planar((10, 64, 64), np.pi / 4), thickness=2000.0, pixelsize=100.0)
    f = gaussian_beam((64, 64), 100.0, 550.0, 1200.0)
    out = s.output(f, 550.0)
    i_in, i_out = (abs(f) ** 2).sum(0), (abs(out) ** 2).sum(0)
    assert second_moment_radius(out, 100.0) == pytest.approx(second_moment_radius(f, 100.0), rel=0.02)
    # (to 1e-4: (Ex, Ey) of oblique plane waves is not exactly their power)
    assert i_out.sum() == pytest.approx(i_in.sum(), rel=1e-4)
