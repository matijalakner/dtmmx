import numpy as np
import pytest

from dtmmx import FieldViewer, Sample, nematic_droplet


def droplet_sample(**kw):
    d, mask = nematic_droplet((16, 32, 32), 6, "radial")
    return Sample(d, thickness=1600.0, pixelsize=100.0, mask=mask, n_host=1.5, **kw)


def test_viewer_matches_direct_images_for_any_polarizer():
    s = droplet_sample()
    wl = np.linspace(450, 650, 5)
    v = FieldViewer(s, wl)
    for pol, ana in [(0.0, np.pi / 2), (0.4, 1.1), (np.pi / 3, 0.0)]:
        assert np.allclose(v.image(pol, ana), s.image(wl, pol, ana), atol=1e-12)


@pytest.mark.parametrize("extra", [{}, {"mirror": 0.05 + 4.0j}, {"n_in": 1.0}])
def test_viewer_focus_and_aperture_match_intensity(extra):
    s = droplet_sample(**extra)
    v = FieldViewer(s, [550.0], na_condenser=0.2, max_directions=5)
    a = v.intensity(0, 0.3, 1.9, focus=1500.0, na_objective=0.5)
    b = s.intensity(550.0, 0.3, 1.9, na_condenser=0.2, max_directions=5, focus=1500.0, na_objective=0.5)
    assert np.allclose(a, b, atol=1e-12)
