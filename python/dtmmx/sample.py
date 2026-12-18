"""Describing a liquid-crystal sample once, and computing with it.

Lengths are in nm, angles in radians. The director array has shape (nz, ny, nx, 3),
layer by layer from the side where the light enters.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Union

import numpy as np

from . import _core

#: A refractive index: a number (real or complex) or a dispersion model n(λ).
Index = Union[float, complex, Callable[[float], complex]]


def _at(n: Index, wavelength: float) -> complex:
    """Evaluates a refractive index at a wavelength (a number is used as it is)."""
    return complex(n(wavelength)) if callable(n) else complex(n)


# ---------------------------------------------------------------------------
# director fields
# ---------------------------------------------------------------------------

def planar(shape, angle=0.0):
    """Uniform planar director, in the plane of the cell at `angle` to x. shape = (nz, ny, nx)."""
    d = np.zeros(tuple(shape) + (3,))
    d[..., 0] = np.cos(angle)
    d[..., 1] = np.sin(angle)
    return d


def homeotropic(shape):
    """Uniform director along z (perpendicular to the cell). shape = (nz, ny, nx)."""
    d = np.zeros(tuple(shape) + (3,))
    d[..., 2] = 1.0
    return d


def twisted(shape, twist=np.pi / 2, angle=0.0):
    """Planar director twisting linearly by `twist` from the top to the bottom layer."""
    nz = shape[0]
    phi = angle + (np.arange(nz) + 0.5) / nz * twist   # one angle per layer, shape (nz,)
    d = np.zeros(tuple(shape) + (3,))
    d[..., 0] = np.cos(phi)[:, None, None]             # broadcast over (ny, nx)
    d[..., 1] = np.sin(phi)[:, None, None]
    return d

def director_to_epsilon(director, no, ne):
    """Dielectric tensor field (..., 3, 3) from a director field (..., 3) (normalized here):
    eps = no²·I + (ne² − no²)·n⊗n. A zero director gives the isotropic average."""
    n = np.asarray(director, dtype=float)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    u = np.divide(n, length, out=np.zeros_like(n), where=length > 0)
    no2, ne2 = complex(no) ** 2, complex(ne) ** 2
    eps = no2 * np.eye(3) + (ne2 - no2) * u[..., :, None] * u[..., None, :]
    zero = length[..., 0] == 0
    eps[zero] = (2 * no2 + ne2) / 3 * np.eye(3)
    return eps

def director_to_q(director, s=1.0):
    """Q-tensor components (..., 5) = (Qxx, Qxy, Qxz, Qyy, Qyz) of Q = S(n⊗n − I/3)."""
    n = np.asarray(director, dtype=float)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)          # unit director
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return s * np.stack([x * x - 1 / 3,    # Qxx = S(nx·nx − 1/3)
                         x * y,            # Qxy = S(nx·ny)
                         x * z,            # Qxz = S(nx·nz)
                         y * y - 1 / 3,    # Qyy = S(ny·ny − 1/3)
                         y * z],           # Qyz = S(ny·nz)
                        axis=-1)

def q_to_director(q):
    """Director (..., 3) and order parameter S (...) from Q components (..., 5):
    the eigenvector of the largest eigenvalue λ, with S = 3λ/2."""
    q = np.asarray(q, dtype=float)
    xx, xy, xz, yy, yz = np.moveaxis(q, -1, 0)
    m = np.stack([np.stack([xx, xy, xz], -1),
                  np.stack([xy, yy, yz], -1),
                  np.stack([xz, yz, -xx - yy], -1)], -2)
    values, vectors = np.linalg.eigh(m)          # eigenvalues in ascending order
    return vectors[..., :, -1], 1.5 * values[..., -1]

# -----------------------------------------------------------------------------
#   the image
# -----------------------------------------------------------------------------
class Imaging:
    """Microscope images for any sample that provides `shape` (ny, nx) and
    `output(field, wavelength)`."""

    def plane_wave(self, polarizer: float = 0.0):
        """Uniform illumination, linearly polarized at angle `polarizer` to x."""
        ny, nx = self.shape
        field = np.zeros((2, ny, nx), complex)
        field[0] = np.cos(polarizer)
        field[1] = np.sin(polarizer)
        return field

    def intensity(self, wavelength, polarizer=0.0, analyzer=np.pi/2,
              na_condenser=0.0, na_objective=None, focus=0.0,
              n_medium=1.0, max_directions=13):
        from .microscope import illumination_directions, objective, tilted_wave
        a = np.array([np.cos(analyzer), np.sin(analyzer)])
        total = np.zeros(self.shape)
        dirs = illumination_directions(self.shape, self.pixelsize, wavelength,
                                    na_condenser, max_directions)
        for beta, phi, kx, ky in dirs:
            field_in = tilted_wave(self.shape, self.pixelsize, kx, ky, polarizer)
            out = self.output(field_in, wavelength, beta, phi)
            out = objective(out, self.pixelsize, wavelength, na_objective, focus, n_medium)
            total += abs(a[0] * out[0] + a[1] * out[1]) ** 2   # intensities add: incoherent
        return total / len(dirs)

    def image(self, wavelengths, polarizer: float = 0.0, analyzer: float = np.pi / 2, **microscope):
        """Colour image (ny, nx, 3), sRGB, under D65 light, between polarizer and analyzer."""
        wavelengths = np.asarray(wavelengths, dtype=float)
        ny, nx = self.shape
        spectra = np.empty((ny * nx, len(wavelengths)))
        for k, wl in enumerate(wavelengths):
            spectra[:, k] = self.intensity(wl, polarizer, analyzer).ravel()
        return _core.spectrum_to_rgb(wavelengths, spectra).reshape(ny, nx, 3)

    def leave(self, field, wavelength: float):
        """What leaves the sample towards the detector: plane waves with beta >= `betamax`
        (vacuum units, sin of the angle in air) cannot get out into the air."""
        from .microscope import objective
        return objective(field, self.pixelsize, wavelength, na=self.betamax)
# ---------------------------------------------------------------------------
#   the sample
# ---------------------------------------------------------------------------

@dataclass
class Sample(Imaging):
    """A liquid-crystal layer, optionally on a mirror.

    director:   (nz, ny, nx, 3) array, top layer first
    thickness:  total thickness of the LC layer (nm)
    pixelsize:  lateral size of one pixel (nm)
    no, ne:     ordinary and extraordinary index (numbers or dispersion models)
    mirror:     refractive index of a mirror under the LC (None: no mirror, transmission)
    betamax:    plane waves with beta >= betamax are dropped
    """

    director: np.ndarray
    thickness: float
    pixelsize: float
    no: Index = 1.5
    ne: Index = 1.6
    mirror: Optional[Index] = None
    betamax: float = 0.9
    betamax_inside: float = 0.9

    def __post_init__(self):
        self.director = np.ascontiguousarray(self.director, dtype=float)
        if self.director.ndim != 4 or self.director.shape[-1] != 3:
            raise ValueError(f"director must have shape (nz, ny, nx, 3), got {self.director.shape}")
        if self.thickness <= 0 or self.pixelsize <= 0:
            raise ValueError("thickness and pixelsize must be positive")

    @property
    def shape(self):
        """(ny, nx) of the field grid."""
        return self.director.shape[1:3]

    @property
    def dz(self):
        """Thickness of one layer."""
        return self.thickness / self.director.shape[0]

    def output(self, field, wavelength: float, beta: float = 0.0, phi: float = 0.0):
        """The field after the sample: reflected if there is a mirror, transmitted otherwise."""
        no, ne = _at(self.no, wavelength), _at(self.ne, wavelength)
        field = np.ascontiguousarray(field, dtype=complex)
        if self.mirror is None:
            out = _core.propagate_director(field, self.pixelsize, wavelength, self.director,
                                           no, ne, self.dz, beta, phi, self.betamax_inside)
        else:
            out = _core.reflect_director(field, self.pixelsize, wavelength, self.director,
                                         no, ne, self.dz, _at(self.mirror, wavelength),
                                         beta, phi, self.betamax_inside)
        return self.leave(out, wavelength)