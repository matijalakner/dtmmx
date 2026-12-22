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
    phi = angle + (np.arange(nz) + 0.5) / nz * twist
    d = np.zeros(tuple(shape) + (3,))
    d[..., 0] = np.cos(phi)[:, None, None]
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
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return s * np.stack([x * x - 1 / 3, x * y, x * z, y * y - 1 / 3, y * z], axis=-1)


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


# ---------------------------------------------------------------------------
# imaging, shared by every kind of sample
# ---------------------------------------------------------------------------

class Imaging:
    """Optics and microscope images for any sample that provides `shape` (ny, nx),
    `pixelsize`, `dz` and `epsilon(wavelength)` -> (nz, ny, nx, 3, 3), plus the fields
    `mirror`, `n_in`, `n_out`, `npass`, `betamax` and `betamax_inside`.

    n_in, n_out: media above and below the sample (e.g. a cover glass, 1.5). None: no
                 interface, the field enters and leaves the sample unchanged (as if index
                 matched). Their Fresnel transmission and reflection are included.
    npass:       how many times the light may cross the sample. 1: single pass. With
                 interfaces (n_in, n_out or a mirror) more passes add the light reflected
                 back and forth between them (Fabry–Pérot fringes, the cavity between a
                 cover and a mirror). Reflections inside the sample are not included.
    """

    def output(self, field, wavelength: float, beta: float = 0.0, phi: float = 0.0):
        """The field leaving the sample towards the detector: reflected if there is a
        mirror, transmitted otherwise. `field` is the incoming field (2, ny, nx) in the
        medium above the sample; beta, phi its main direction (for the local correction)."""
        f = np.ascontiguousarray(field, dtype=complex)
        eps = self.epsilon(wavelength)
        ref = self.reference_epsilon(wavelength)
        if ref is None:
            top, bottom = eps[0].mean(axis=(0, 1)), eps[-1].mean(axis=(0, 1))
            ref_up = None
        else:
            ref = np.ascontiguousarray(ref, dtype=complex)
            top, bottom, ref_up = ref[0], ref[-1], np.ascontiguousarray(ref[::-1])
        e_in = None if self.n_in is None else _at(self.n_in, wavelength) ** 2 * np.eye(3, dtype=complex)
        e_out = None if self.n_out is None else _at(self.n_out, wavelength) ** 2 * np.eye(3, dtype=complex)
        args = (self.pixelsize, wavelength)
        bm = self.betamax_inside
        out = np.zeros_like(f)
        if e_in is not None:                         # into the sample; specular reflection
            f, reflected = _core.interface(f, *args, e_in, top, True, bm)
            if self.mirror is not None:
                out += reflected
        if self.mirror is None:
            up_eps = np.ascontiguousarray(eps[::-1])
            for k in range(self.npass):
                f = _core.propagate_epsilon(f, *args, eps, self.dz, beta, phi, bm, True, ref)
                if e_out is None:
                    out += f
                    break
                t, b = _core.interface(f, *args, bottom, e_out, True, bm)
                out += t
                if e_in is None or k == self.npass - 1:
                    break
                b = _core.propagate_epsilon(b, *args, up_eps, self.dz, beta, phi, bm, False, ref_up)
                _, f = _core.interface(b, *args, top, e_in, False, bm)
        else:
            mirror = _at(self.mirror, wavelength)
            for k in range(self.npass):
                up = _core.reflect_epsilon(f, *args, eps, self.dz, mirror, beta, phi, bm, ref)
                if e_in is None:
                    out += up
                    break
                t, f = _core.interface(up, *args, top, e_in, False, bm)
                out += t
        return self.leave(out, wavelength)

    def outputs(self, fields, wavelength: float, dirs):
        """`output` for many incoming fields at once; `dirs[i]` = (beta, phi, kx, ky) of
        fields[i]. Without covers all fields go through Rust in one call (shared
        diffraction matrices, in parallel); with covers they go one by one."""
        if self.n_in is None and self.n_out is None and len(fields) > 1:
            mirror = None if self.mirror is None else complex(_at(self.mirror, wavelength))
            ref = self.reference_epsilon(wavelength)
            outs = _core.output_many(np.ascontiguousarray(fields, dtype=complex), self.pixelsize,
                                     wavelength, self.epsilon(wavelength), self.dz,
                                     np.array([d[0] for d in dirs], float),
                                     np.array([d[1] for d in dirs], float),
                                     self.betamax_inside, mirror,
                                     None if ref is None else np.ascontiguousarray(ref, dtype=complex))
            return [self.leave(o, wavelength) for o in outs]
        return [self.output(f, wavelength, d[0], d[1]) for f, d in zip(fields, dirs)]

    def reference_epsilon(self, wavelength: float):
        """Reference medium (nz, 3, 3) of every layer for the split-step diffraction and the
        interfaces, top first. None (the default): the mean of each layer. A sample with
        strongly different inclusions overrides this (see PillarOptics)."""
        return None

    def leave(self, field, wavelength: float):
        """What leaves the sample towards the detector: plane waves with beta >= `betamax`
        (vacuum units, sin of the angle in air) cannot get out into the air."""
        from .microscope import objective
        return objective(field, self.pixelsize, wavelength, na=self.betamax)

    def plane_wave(self, polarizer: float = 0.0):
        """Uniform illumination, linearly polarized at angle `polarizer` to x."""
        ny, nx = self.shape
        field = np.zeros((2, ny, nx), complex)
        field[0] = np.cos(polarizer)
        field[1] = np.sin(polarizer)
        return field

    def intensity(self, wavelength: float, polarizer: float = 0.0, analyzer: float = np.pi / 2,
                  na_condenser: float = 0.0, na_objective=None, focus: float = 0.0,
                  n_medium: float = 1.0, max_directions: int = 13):
        """Image (ny, nx) at one wavelength, between a polarizer and an analyzer (angles to x).

        na_condenser:   illumination cone (0: a single plane wave at normal incidence)
        na_objective:   collection aperture of the objective (None: everything)
        focus:          imaged plane, measured from the sample (nm), in index `n_medium`
        max_directions: about how many condenser directions to average over"""
        from .microscope import illumination_directions, objective, tilted_wave
        a = np.array([np.cos(analyzer), np.sin(analyzer)])
        total = np.zeros(self.shape)
        dirs = illumination_directions(self.shape, self.pixelsize, wavelength, na_condenser, max_directions)
        fields = [tilted_wave(self.shape, self.pixelsize, kx, ky, polarizer) for _, _, kx, ky in dirs]
        outs = self.outputs(fields, wavelength, dirs)
        for out in outs:
            out = objective(out, self.pixelsize, wavelength, na_objective, focus, n_medium)
            total += abs(a[0] * out[0] + a[1] * out[1]) ** 2   # incoherent: add intensities
        return total / len(dirs)

    def image(self, wavelengths, polarizer: float = 0.0, analyzer: float = np.pi / 2, **microscope):
        """Colour image (ny, nx, 3), sRGB, under D65 light, between polarizer and analyzer.
        Extra keyword arguments (na_condenser, na_objective, focus, ...) go to `intensity`."""
        wavelengths = np.asarray(wavelengths, dtype=float)
        ny, nx = self.shape
        spectra = np.empty((ny * nx, len(wavelengths)))
        for k, wl in enumerate(wavelengths):
            spectra[:, k] = self.intensity(wl, polarizer, analyzer, **microscope).ravel()
        return _core.spectrum_to_rgb(wavelengths, spectra).reshape(ny, nx, 3)


# ---------------------------------------------------------------------------
# the sample
# ---------------------------------------------------------------------------

@dataclass
class Sample(Imaging):
    """A liquid-crystal layer, optionally on a mirror.

    director:   (nz, ny, nx, 3) array, top layer first
    thickness:  total thickness of the LC layer (nm)
    pixelsize:  lateral size of one pixel (nm)
    no, ne:     ordinary and extraordinary index (numbers or dispersion models)
    mirror:     refractive index of a mirror under the LC (None: no mirror, transmission)
    betamax:    what can leave the sample into air: plane waves with beta >= betamax
                (vacuum units) are dropped at the output
    betamax_inside: inside the sample, plane waves with beta >= betamax_inside · n_low are
                dropped (n_low: lowest index of the medium)
    n_in, n_out, npass: covers and multiple passes, see `Imaging`
    mask, n_host: optional (nz, ny, nx) bool array of LC voxels; the others are an
                isotropic host of index n_host (droplets, inclusions)
    """

    director: np.ndarray
    thickness: float
    pixelsize: float
    no: Index = 1.5
    ne: Index = 1.6
    mirror: Optional[Index] = None
    betamax: float = 0.9
    betamax_inside: float = 0.9
    n_in: Optional[Index] = None
    n_out: Optional[Index] = None
    npass: int = 1
    mask: Optional[np.ndarray] = None
    n_host: Index = 1.5

    def __post_init__(self):
        self.director = np.ascontiguousarray(self.director, dtype=float)
        if self.mask is not None:
            self.mask = np.asarray(self.mask, dtype=bool)
            if self.mask.shape != self.director.shape[:3]:
                raise ValueError("mask must have shape (nz, ny, nx) like the director")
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

    def epsilon(self, wavelength: float):
        """Dielectric tensor in every voxel at a wavelength, (nz, ny, nx, 3, 3)."""
        eps = director_to_epsilon(self.director, _at(self.no, wavelength), _at(self.ne, wavelength))
        if self.mask is not None:
            eps[~self.mask] = _at(self.n_host, wavelength) ** 2 * np.eye(3)
        return np.ascontiguousarray(eps)
