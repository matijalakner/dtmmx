"""General linear media from dtmm2: magnetic and optically active (chiral) layers.

Constitutive relations (normalized, H̃ = Z0·H):  D = ε·E + ρ'·H̃,   B = ρ·E + μ·H̃.
Each medium is a tuple (eps, mu, rho, rhop) of complex (3, 3) arrays.
"""
import numpy as np

from . import _core


def chiral_medium(n, kappa):
    """(eps, mu, rho, rhop) of an isotropic optically active medium: index n, chirality κ.
    Its eigenwaves are circular with indices n ± κ; linear polarization turns by κ·k0·d."""
    eye = np.eye(3, dtype=complex)
    return n ** 2 * eye, eye.copy(), -1j * kappa * eye, 1j * kappa * eye


def magnetic_medium(eps, mu):
    """(eps, mu, rho, rhop) of a medium with permittivity and permeability (scalars or 3x3)."""
    e = eps * np.eye(3, dtype=complex) if np.ndim(eps) == 0 else np.asarray(eps, complex)
    m = mu * np.eye(3, dtype=complex) if np.ndim(mu) == 0 else np.asarray(mu, complex)
    z = np.zeros((3, 3), complex)
    return e, m, z, z.copy()


def stack_rt_general(n_in, layers, n_out, wavelengths, beta=0.0, phi=0.0):
    """R and T (n_wavelengths, 2, 2) of a stack of general media. layers: list of
    ((eps, mu, rho, rhop), thickness) with tensors from `chiral_medium`, `magnetic_medium`
    or your own (3, 3) arrays."""
    flat = [tuple(np.ascontiguousarray(np.asarray(x, complex)) for x in m) + (float(d),)
            for m, d in layers]
    return _core.stack_rt_general(float(n_in), flat, complex(n_out),
                                  np.asarray(wavelengths, float), beta, phi)
