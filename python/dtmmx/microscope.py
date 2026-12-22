"""Microscope optics: condenser aperture, objective aperture and focus.

A real microscope does not illuminate with one plane wave, and it does not record the
field right at the sample:

* The **condenser** lights the sample from a cone of directions, up to its numerical
  aperture NA_c. The directions are mutually incoherent, so their *intensities* add.
* The **objective** collects only light within its numerical aperture NA_o: plane-wave
  components with beta = |k⊥|/k0 > NA_o never reach the camera.
* **Focus**: the camera images a plane at some distance from the sample. Moving the focus
  is a propagation of the output field by that distance (angular spectrum, Lesson 16).

Everything is done plane wave by plane wave with numpy's FFT; beta is measured in vacuum
units (beta = n·sin θ), the same as everywhere in dtmmx.
"""

import numpy as np


def grid_k(n: int, pixelsize: float):
    """Spatial frequencies 2π·fftfreq of a grid, in FFT order."""
    return 2 * np.pi * np.fft.fftfreq(n, pixelsize)


def illumination_directions(shape, pixelsize: float, wavelength: float, na: float, max_directions: int = 13):
    """Directions (beta, phi, kx, ky) of the condenser's plane waves.

    Only directions whose (kx, ky) lie on the FFT grid are used, so that every tilted wave
    is periodic on the window (otherwise it would jump at the edges). They are taken on a
    sub-lattice of the grid, thinned until there are at most about `max_directions`."""
    if na <= 0:
        return [(0.0, 0.0, 0.0, 0.0)]
    ny, nx = shape
    k0 = 2 * np.pi / wavelength
    dkx, dky = 2 * np.pi / (nx * pixelsize), 2 * np.pi / (ny * pixelsize)
    stride = 1
    while True:
        mmax = int(na * k0 / (stride * min(dkx, dky))) + 1
        dirs = []
        for my in range(-mmax, mmax + 1):
            for mx in range(-mmax, mmax + 1):
                kx, ky = mx * stride * dkx, my * stride * dky
                beta = np.hypot(kx, ky) / k0
                if beta <= na:
                    dirs.append((beta, np.arctan2(ky, kx), kx, ky))
        if len(dirs) <= max_directions:
            return dirs
        stride += 1


def tilted_wave(shape, pixelsize: float, kx: float, ky: float, polarizer: float):
    """A plane wave (2, ny, nx) with transverse wavevector (kx, ky), linearly polarized
    at angle `polarizer` to x (its transverse E field)."""
    ny, nx = shape
    x = np.arange(nx) * pixelsize
    y = np.arange(ny) * pixelsize
    phase = np.exp(1j * (kx * x[None, :] + ky * y[:, None]))
    return np.array([np.cos(polarizer) * phase, np.sin(polarizer) * phase])


def objective(field, pixelsize: float, wavelength: float, na=None, focus: float = 0.0, n_medium: float = 1.0):
    """What the objective passes on: the field propagated by `focus` (in a medium of index
    `n_medium`; positive = a plane farther from the sample) and stripped of every plane-wave
    component with beta > na (no aperture if na is None)."""
    if na is None and focus == 0.0:
        return field
    _, ny, nx = field.shape
    k0 = 2 * np.pi / wavelength
    kx, ky = grid_k(nx, pixelsize), grid_k(ny, pixelsize)
    kt2 = kx[None, :] ** 2 + ky[:, None] ** 2
    transfer = np.ones((ny, nx), complex)
    if focus != 0.0:
        kz = np.sqrt(complex(n_medium * k0) ** 2 - kt2 + 0j)
        transfer *= np.exp(1j * kz * focus)
    if na is not None:
        transfer *= np.sqrt(kt2) / k0 <= na
    spectrum = np.fft.fft2(field, axes=(-2, -1))
    return np.fft.ifft2(spectrum * transfer, axes=(-2, -1))
