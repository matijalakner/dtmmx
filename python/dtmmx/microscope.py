"""Microscope optics: condenser aperture, objective aperture and focus."""

import numpy as np


def grid_k(n, pixelsize):
    """Spatial frequencies 2π·fftfreq of a grid, in FFT order."""
    return 2 * np.pi * np.fft.fftfreq(n, pixelsize)


def illumination_directions(shape, pixelsize, wavelength, na, max_directions=13):
    """List of (beta, phi, kx, ky) inside the condenser cone, on the FFT grid."""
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
                kx = mx * stride * dkx
                ky = my * stride * dky
                beta = np.hypot(kx, ky) / k0
                if beta <= na:
                    dirs.append((beta, np.arctan2(ky, kx), kx, ky))
        if len(dirs) <= max_directions:
            return dirs
        stride += 1


def tilted_wave(shape, pixelsize, kx, ky, polarizer):
    """Plane wave (2, ny, nx) with transverse wavevector (kx, ky), polarized at `polarizer`."""
    ny, nx = shape
    x = np.arange(nx) * pixelsize
    y = np.arange(ny) * pixelsize
    phase = np.exp(1j * (kx * x[None, :] + ky * y[:, None]))
    return np.array([np.cos(polarizer) * phase, np.sin(polarizer) * phase])


def objective(field, pixelsize, wavelength, na=None, focus=0.0, n_medium=1.0):
    """Field after the objective: defocused by `focus` (positive = plane farther from
    the sample, in a medium of index n_medium) and cut to beta <= na."""
    if na is None and focus == 0.0:
        return field
    _, ny, nx = field.shape
    k0 = 2 * np.pi / wavelength
    kx, ky = grid_k(nx, pixelsize), grid_k(ny, pixelsize)
    kt2 = kx[None, :] ** 2 + ky[:, None] ** 2
    transfer = np.ones((ny, nx), complex)
    if focus != 0.0:
        kz = np.sqrt((n_medium * k0) ** 2 - kt2 + 0j)
        transfer *= np.exp(1j * kz * focus)
    if na is not None:
        transfer *= np.sqrt(kt2) / k0 <= na
    spectrum = np.fft.fft2(field, axes=(-2, -1))
    return np.fft.ifft2(spectrum * transfer, axes=(-2, -1))