"""Director generators, samples in a host, reading and saving."""
import numpy as np
import pytest

from dtmmx import Sample, cholesteric, load_sample, nematic_droplet, read_director, save_sample, twisted


def test_radial_droplet_in_matching_host_at_its_centre_axis_is_dark():
    d, mask = nematic_droplet((32, 32, 32), 12, "radial")
    assert mask.sum() > 0 and np.allclose(np.linalg.norm(d[mask], axis=-1), 1.0)
    s = Sample(d, thickness=3200.0, pixelsize=100.0, mask=mask, n_host=1.5)
    img = s.intensity(550.0)
    # the Maltese cross: dark along the polarizer and analyzer axes through the centre
    assert img[16, :].mean() < 0.2 * img.max() and img[:, 16].mean() < 0.2 * img.max()


def test_bipolar_droplet_is_tangential_at_the_surface():
    d, mask = nematic_droplet((40, 40, 40), 16, "bipolar")
    z, y, x = np.meshgrid(*(np.arange(40) - 19.5,) * 3, indexing="ij")
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    shell = mask & (r > 14) & (abs(z) < 8)
    radial = abs(d[..., 0] * x + d[..., 1] * y + d[..., 2] * z) / r
    assert radial[shell].mean() < 0.15


def test_cholesteric_half_pitch_is_a_pi_twist():
    d = cholesteric((20, 2, 2), pitch=40)
    a, b = d[0, 0, 0], d[-1, 0, 0]
    assert np.dot(a, b) == pytest.approx(np.cos(np.pi * 19 / 20))


def test_read_director_reorders_axes_and_components(tmp_path):
    d = twisted((4, 3, 5))                              # (z, y, x, n), (x, y, z)
    raw = np.transpose(d, (2, 1, 0, 3))[..., ::-1]      # file order x, y, z, n with (z, y, x)
    raw.astype(np.float32).tofile(tmp_path / "d.raw")
    back = read_director(tmp_path / "d.raw", (4, 3, 5), dtype=np.float32, order="xyzn", nvec="zyx")
    assert np.allclose(back, d, atol=1e-6)


def test_save_and_load_sample(tmp_path):
    d, mask = nematic_droplet((8, 16, 16), 5)
    s = Sample(d, 800.0, 100.0, no=1.5, ne=1.7, mirror=0.055 + 3.32j, mask=mask, n_in=1.0)
    save_sample(tmp_path / "s.npz", s)
    t = load_sample(tmp_path / "s.npz")
    assert np.array_equal(t.director, s.director) and np.array_equal(t.mask, s.mask)
    assert t.mirror == s.mirror and t.n_in == 1.0 and t.n_out is None
    assert np.allclose(t.intensity(550.0), s.intensity(550.0))
