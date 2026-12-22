import numpy as np
import pytest

from dtmmx import Sample
from dtmmx.generators import nematic_droplet
from dtmmx.microscope import illumination_directions, objective, tilted_wave


@pytest.mark.parametrize("mirror", [None, 0.05 + 4.0j])
def test_batched_directions_give_the_same_image_as_one_by_one(mirror):
    director, mask = nematic_droplet((8, 32, 32), radius=12, profile="bipolar")
    s = Sample(director, thickness=2000.0, pixelsize=100.0, mask=mask, mirror=mirror)
    fast = s.intensity(550.0, na_condenser=0.25)          # all directions in one Rust call
    dirs = illumination_directions(s.shape, s.pixelsize, 550.0, 0.25, 13)
    assert len(dirs) > 1
    slow = np.zeros(s.shape)
    for beta, phi, kx, ky in dirs:                        # the old way, one by one
        out = s.output(tilted_wave(s.shape, s.pixelsize, kx, ky, 0.0), 550.0, beta, phi)
        out = objective(out, s.pixelsize, 550.0)
        slow += abs(out[1]) ** 2                          # analyzer along y
    assert np.allclose(fast, slow / len(dirs), atol=1e-12)
