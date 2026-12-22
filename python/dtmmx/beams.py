"""Illumination fields other than a plane wave: apertures, Gaussian beams, focused beams.

All fields are (2, ny, nx) complex arrays of (Ex, Ey) in the plane z = 0 (the top of the
sample), sampled every `pixelsize` nm, ready for `Sample.output`. Lengths are in nm.
"""
import numpy as np

from .microscope import grid_k


def _xy(shape, pixelsize, center=None):
    ny, nx = shape
    cy, cx = ((ny - 1) / 2, (nx - 1) / 2) if center is None else center
    y = (np.arange(ny) - cy) * pixelsize
    x = (np.arange(nx) - cx) * pixelsize
    return x[None, :], y[:, None]


def aperture(shape, pixelsize, diameter, edge=0.0, center=None):
    """Circular field stop (ny, nx): 1 inside `diameter`, 0 outside, with a smooth cosine
    edge of width `edge` (nm) to limit the ringing that a sharp edge diffracts."""
    x, y = _xy(shape, pixelsize, center)
    r = np.hypot(x, y)
    inner = diameter / 2 - edge
    w = np.ones(np.broadcast(x, y).shape)
    if edge > 0:
        t = np.clip((r - inner) / edge, 0.0, 1.0)
        w = 0.5 * (1 + np.cos(np.pi * t))
    else:
        w = (r <= diameter / 2).astype(float)
    return w


def _polarized(scalar, polarizer):
    return np.array([np.cos(polarizer) * scalar, np.sin(polarizer) * scalar])


def _propagate(field, pixelsize, wavelength, distance, n):
    """Free propagation over `distance` (also negative: back to an earlier plane) in a
    homogeneous medium of index n (angular spectrum, transverse components independently).
    Evanescent components are dropped: going backwards they would grow without bound."""
    if distance == 0:
        return field
    _, ny, nx = field.shape
    k = 2 * np.pi * n / wavelength
    kx, ky = grid_k(nx, pixelsize), grid_k(ny, pixelsize)
    kz2 = k ** 2 - kx[None, :] ** 2 - ky[:, None] ** 2
    h = np.where(kz2 > 0, np.exp(1j * np.sqrt(np.maximum(kz2, 0)) * distance), 0)
    return np.fft.ifft2(np.fft.fft2(field, axes=(-2, -1)) * h, axes=(-2, -1))


def gaussian_beam(shape, pixelsize, wavelength, waist, focus=0.0, polarizer=0.0, n=1.0, center=None):
    """Linearly polarized Gaussian beam with 1/e² intensity radius `waist` at its focus.
    The focus lies `focus` nm below z = 0 (inside the sample for focus > 0), in a medium
    of index n. Normalized to unit power (Σ|E|² · pixel area = 1, in units of nm²)."""
    x, y = _xy(shape, pixelsize, center)
    g = np.exp(-(x ** 2 + y ** 2) / waist ** 2) * np.ones(shape)
    f = _propagate(_polarized(g.astype(complex), polarizer), pixelsize, wavelength, -focus, n)
    return f / np.sqrt((abs(f) ** 2).sum() * pixelsize ** 2)


def focused_beam(shape, pixelsize, wavelength, na, focus=0.0, polarizer=0.0, n=1.0, center=None):
    """Beam focused by an aplanatic lens of numerical aperture `na` (vacuum units, so na < n),
    linearly polarized at `polarizer` before the lens. Each plane wave of the angular
    spectrum gets the lens's polarization rotation (the transverse part of the
    Richards–Wolf field) and the √cos θ apodization of an aplanatic lens. The focus lies
    `focus` nm below z = 0 in a medium of index n. Normalized to unit power."""
    ny, nx = shape
    k0 = 2 * np.pi / wavelength
    kx, ky = grid_k(nx, pixelsize)[None, :], grid_k(ny, pixelsize)[:, None]
    beta = np.hypot(kx, ky) / k0
    pupil = beta <= na
    sin_t = np.clip(beta / n, 0, 1)
    cos_t = np.sqrt(1 - sin_t ** 2)
    phi = np.arctan2(ky, kx)
    c, s = np.cos(phi), np.sin(phi)
    # transverse field of the wave refracted by the lens, for x and y input polarization
    exx = c ** 2 * cos_t + s ** 2
    exy = c * s * (cos_t - 1)
    eyy = s ** 2 * cos_t + c ** 2
    a = np.sqrt(cos_t) * pupil
    px, py = np.cos(polarizer), np.sin(polarizer)
    spectrum = np.array([a * (exx * px + exy * py), a * (exy * px + eyy * py)], dtype=complex)
    # a phase ramp puts the focus at `center` (pixel coordinates; default the middle)
    cy, cx = ((ny - 1) / 2, (nx - 1) / 2) if center is None else center
    spectrum *= np.exp(-1j * (kx * cx + ky * cy) * pixelsize)
    f = np.fft.ifft2(spectrum, axes=(-2, -1))
    f = _propagate(f, pixelsize, wavelength, -focus, n)
    return f / np.sqrt((abs(f) ** 2).sum() * pixelsize ** 2)
