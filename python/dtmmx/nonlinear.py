"""Second-harmonic generation (from dtmm2).

SHG is computed column by column (each pixel is a 1D stack, as in dtmm2's SHG imaging), with
all reflections of both waves and an exact integration over each layer, in the
undepleted-pump approximation. Conventions follow Boyd: P(2ω) = ε0·χ:E·E with χ = 2d,
intensity I = 2nε0c|E|². Lengths in nm, d in m/V, intensities in W/m².
"""
import numpy as np

from . import _core
from .sample import _at, director_to_epsilon

Z0 = 376.730313668


def chi2_uniaxial(director, d33, d31=0.0, d15=None):
    """χ(2) = 2d (…, 3, 3, 3) of a polar uniaxial medium (C∞v, e.g. a ferroelectric
    nematic) with its polar axis along `director` (…, 3). d15 defaults to d31 (Kleinman)."""
    n = np.asarray(director, dtype=float)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    d15 = d31 if d15 is None else d15
    eye = np.eye(3)
    nnn = n[..., :, None, None] * n[..., None, :, None] * n[..., None, None, :]
    d = (d33 * nnn
         + d31 * (n[..., :, None, None] * eye[None, :, :] - nnn)
         + d15 * ((eye[:, :, None] - n[..., :, None, None] * n[..., None, :, None]) * n[..., None, None, :]
                  + (eye[:, None, :] - n[..., :, None, None] * n[..., None, None, :]) * n[..., None, :, None]))
    return 2 * d


def shg_image(director, thickness, wavelength, no, ne, d33, d31=0.0, d15=None,
              polarizer=0.0, analyzer=None, intensity=1e12, n_in=1.0, n_out=1.0,
              beta=0.0, phi=0.0, reflected=False):
    """SHG image (ny, nx) in W/m² of a director field (nz, ny, nx, 3) of total `thickness`.

    no, ne:     indices (numbers or functions of wavelength), evaluated at λ and λ/2
    d33, d31, d15: nonlinear coefficients in m/V, polar axis along the director
                (the director's sign matters: n and −n are different polar states)
    polarizer:  angle of the linearly polarized fundamental; analyzer: angle of the
                analyzer in front of the detector (None: total SH intensity)
    n_in, n_out: cover indices (numbers or functions)
    reflected:  False: SH leaving through the bottom; True: through the top."""
    d = np.asarray(director, dtype=float)
    nz, ny, nx, _ = d.shape
    cols = d.reshape(nz, ny * nx, 3).transpose(1, 0, 2)                 # (P, N, 3)
    w2 = wavelength / 2
    eps_w = director_to_epsilon(cols, _at(no, wavelength), _at(ne, wavelength))
    eps_2w = director_to_epsilon(cols, _at(no, w2), _at(ne, w2))
    chi = chi2_uniaxial(np.where(np.linalg.norm(cols, axis=-1, keepdims=True) > 0, cols, [0, 0, 1]),
                        d33, d31, d15)
    chi[np.linalg.norm(cols, axis=-1) == 0] = 0.0
    cover_in = (_at(n_in, wavelength).real, _at(n_in, w2).real)
    cover_out = (_at(n_out, wavelength).real, _at(n_out, w2).real)
    jones = (complex(np.cos(polarizer)), complex(np.sin(polarizer)))
    res = _core.shg_columns(np.ascontiguousarray(eps_w), np.ascontiguousarray(eps_2w),
                            np.ascontiguousarray(chi), np.full(nz, thickness / nz),
                            cover_in, cover_out, wavelength, jones, intensity, beta, phi)
    side = "shg_field_r" if reflected else "shg_field_t"
    if analyzer is None:
        img = res["shg_r" if reflected else "shg_t"]
    else:
        n = cover_in[1] if reflected else cover_out[1]
        a = np.array([np.cos(analyzer), np.sin(analyzer)])
        img = 2 * n / Z0 * abs(res[side] @ a) ** 2
    return np.asarray(img).reshape(ny, nx)
