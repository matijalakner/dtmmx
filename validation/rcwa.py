"""A small rigorous reference: Fourier modal method (RCWA) for a z-invariant layer that is
periodic in x, uniform in y, with an in-plane director (εxz = εyz = 0), at normal incidence.

Fields m = (Ex, Hy, Ey, Hx), one block of N Fourier orders each, dm/dz = iΔm with z in
units of 1/k0 (the same convention as dtmmx's Berreman matrix):

    Ex' = i(1 − K εzz⁻¹ K) Hy        Hy' = i(εxx Ex + εxy Ey)
    Ey' = −i Hx                      Hx' = i(K² − εyy) Ey − i εyx Ex

The layer sits between two identical isotropic media of index n_c. Every unknown amplitude
is attached to a mode that decays away from the interface it is referenced to, so the
linear system stays well conditioned for thick layers and many orders.
"""
import numpy as np


def toeplitz(coeffs, n):
    """Convolution matrix [ε]_mn = c_(m−n) from a dict {harmonic: coefficient}."""
    m = np.zeros((n, n), complex)
    for i in range(n):
        for j in range(n):
            m[i, j] = coeffs.get(i - j, 0.0)
    return m


def delta(eps_xx, eps_xy, eps_yx, eps_yy, eps_zz, kx):
    n = len(kx)
    k = np.diag(kx)
    z, one = np.zeros((n, n)), np.eye(n)
    return np.block([
        [z, one - k @ np.linalg.inv(eps_zz) @ k, z, z],
        [eps_xx, z, eps_xy, z],
        [z, z, z, -one],
        [-eps_yx, z, k @ k - eps_yy, z],
    ])


def modes(d):
    """Eigenvalues and eigenvectors, split into forward (decaying / travelling to +z)
    and backward."""
    q, w = np.linalg.eig(d)
    forward = np.where(abs(q.imag) > 1e-9, q.imag > 0, q.real > 0)
    return q[forward], w[:, forward], q[~forward], w[:, ~forward]


def polarization_grating(no, ne, period, thickness, wavelength, n_c, orders=15):
    """Director (cos φ, sin φ, 0) with φ = πx/period. Returns {order: efficiency} for an
    x-polarized normally incident plane wave (efficiencies are fractions of the incident
    power, summed over polarizations)."""
    n = 2 * orders + 1
    harm = np.arange(-orders, orders + 1)
    kx = harm * wavelength / period
    de = ne ** 2 - no ** 2
    # ε(x) contains only the harmonics 0 and ±1 (in 2φ = 2πx/period)
    exx = toeplitz({0: no ** 2 + de / 2, 1: de / 4, -1: de / 4}, n)
    exy = toeplitz({1: -1j * de / 4, -1: 1j * de / 4}, n)
    eyy = toeplitz({0: no ** 2 + de / 2, 1: -de / 4, -1: -de / 4}, n)
    ezz = no ** 2 * np.eye(n)
    qf, wf, qb, wb = modes(delta(exx, exy, exy, eyy, ezz, kx))
    eps_c = n_c ** 2 * np.eye(n)
    _, cf, _, cb = modes(delta(eps_c, 0 * eps_c, 0 * eps_c, eps_c, eps_c, kx))

    d = 2 * np.pi / wavelength * thickness
    xf, xb = np.diag(np.exp(1j * qf * d)), np.diag(np.exp(-1j * qb * d))
    m_inc = np.zeros(4 * n, complex)
    m_inc[orders], m_inc[n + orders] = 1.0, n_c                      # Ex = 1, Hy = n_c
    zero = np.zeros((4 * n, 2 * n))
    # unknowns: r, a_f, a_b, t   (each 2n)
    a = np.block([[cb, -wf, -wb @ xb, zero],
                  [zero, wf @ xf, wb, -cf]])
    rhs = np.concatenate([-m_inc, np.zeros(4 * n)])
    sol = np.linalg.solve(a, rhs)
    t = sol[6 * n:]
    m_t = cf @ t
    ex, hy, ey, hx = m_t[:n], m_t[n:2 * n], m_t[2 * n:3 * n], m_t[3 * n:]
    power = (ex * hy.conj() - ey * hx.conj()).real / n_c            # incident Sz = n_c
    return {int(h): float(p) for h, p in zip(harm, power) if p > 1e-12}


def lamellar(eps, period, thickness, wavelength, n_c, orders=40, polarization=(1.0, 0.0)):
    """General z-invariant layer, periodic in x: `eps` (M, 3, 3) sampled at M equal steps over
    one period (piecewise constant, e.g. the pixels of a simulation grid), with εxz = εyz = 0.
    Returns {order: efficiency} for a normally incident plane wave of Jones `polarization`."""
    eps = np.asarray(eps, complex)
    m = len(eps)
    n = 2 * orders + 1
    harm = np.arange(-orders, orders + 1)
    kx = harm * wavelength / period
    # Fourier coefficients of a piecewise-constant function: exact, not just sampled
    x0 = np.arange(m) / m
    def coeffs(f):
        out = {}
        for h in range(-2 * orders, 2 * orders + 1):
            if h == 0:
                out[0] = f.mean()
            else:
                w = (np.exp(-2j * np.pi * h * (x0 + 1 / m)) - np.exp(-2j * np.pi * h * x0)) / (-2j * np.pi * h)
                out[h] = (f * w).sum()
        return out
    t = lambda a, b: toeplitz(coeffs(eps[:, a, b]), n)
    exx, exy, eyx, eyy = t(0, 0), t(0, 1), t(1, 0), t(1, 1)
    # Li's inverse rule for the component normal to the stripes (εzz is continuous here
    # only in special cases, so it is treated the same way)
    ezz = np.linalg.inv(toeplitz(coeffs(1 / eps[:, 2, 2]), n))
    qf, wf, qb, wb = modes(delta(exx, exy, eyx, eyy, ezz, kx))
    eps_c = n_c ** 2 * np.eye(n)
    _, cf, _, cb = modes(delta(eps_c, 0 * eps_c, 0 * eps_c, eps_c, eps_c, kx))
    d = 2 * np.pi / wavelength * thickness
    xf, xb = np.diag(np.exp(1j * qf * d)), np.diag(np.exp(-1j * qb * d))
    m_inc = np.zeros(4 * n, complex)
    px, py = polarization
    m_inc[orders], m_inc[n + orders] = px, n_c * px                 # Ex, Hy
    m_inc[2 * n + orders], m_inc[3 * n + orders] = py, -n_c * py    # Ey, Hx
    zero = np.zeros((4 * n, 2 * n))
    a = np.block([[cb, -wf, -wb @ xb, zero], [zero, wf @ xf, wb, -cf]])
    sol = np.linalg.solve(a, np.concatenate([-m_inc, np.zeros(4 * n)]))
    m_t = cf @ sol[6 * n:]
    ex, hy, ey, hx = m_t[:n], m_t[n:2 * n], m_t[2 * n:3 * n], m_t[3 * n:]
    power = (ex * hy.conj() - ey * hx.conj()).real / (n_c * (abs(px) ** 2 + abs(py) ** 2))
    return {int(h): float(p) for h, p in zip(harm, power) if p > 1e-12}
