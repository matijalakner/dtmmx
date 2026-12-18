"""Validation of dtmmx against dtmm (transmission, normal incidence, 2x2 without reflections).

Run in an environment where both import (dtmm needs numba, i.e. an older Python/numpy):
    python validation/compare_dtmm.py
"""
import time

import numpy as np
import dtmm
from dtmm.field import field2jones

import dtmmx
from rcwa import polarization_grating

NO, NE = 1.5, 1.65


def dtmm_jones(director, thickness, pixelsize, wavelength, jones=(1, 0), mask=None,
               nhost=None, diffraction=1, betamax=0.9):
    """Output Jones field (2, ny, nx) of dtmm for an x- (or `jones`-) polarized plane wave."""
    nz, ny, nx, _ = director.shape
    f, w, p = dtmm.illumination_data((ny, nx), [wavelength], pixelsize=pixelsize, beta=0.0,
                                     jones=jones, n=1.0, betamax=betamax)
    data = dtmm.director2data(director, mask=mask, no=NO, ne=NE, nhost=nhost,
                              thickness=np.full(nz, thickness / nz / pixelsize))
    out = dtmm.transfer_field((f, w, p), data, nin=1.0, nout=1.0, method="2x2", reflection=0,
                              diffraction=diffraction, betamax=betamax)
    return field2jones(out[0], dtmm.k0(w, pixelsize), epsv=(1, 1, 1), betamax=betamax)[0]


def dtmmx_jones(director, thickness, pixelsize, wavelength, polarizer=0.0, mask=None,
                nhost=None, betamax=0.9):
    """The same with dtmmx (dielectric tensor per voxel, so a host material is possible)."""
    eps = dtmmx.director_to_epsilon(director, NO, NE)
    if mask is not None:
        eps[~mask] = nhost ** 2 * np.eye(3)
    s = dtmmx.Sample(director, thickness, pixelsize)              # only for plane_wave/shape
    field = s.plane_wave(polarizer)
    return dtmmx._core.propagate_epsilon(field, pixelsize, wavelength,
                                         np.ascontiguousarray(eps), thickness / director.shape[0],
                                         0.0, 0.0, betamax)


def grating(nz, n=64, period_pixels=16, pixelsize=100.0):
    """Polarization grating: in-plane director rotating by π every `period_pixels` along x."""
    phi = np.pi * np.arange(n) / period_pixels
    d = np.zeros((nz, n, n, 3))
    d[..., 0] = np.cos(phi)
    d[..., 1] = np.sin(phi)
    return d


def efficiencies(jones, step):
    """Power in each diffraction order of a field that is uniform along y: the Fourier
    orders along x are `step` FFT bins apart. Both polarizations summed."""
    f = np.fft.fft(jones[:, 0, :], axis=-1) / jones.shape[-1]
    power = (abs(f) ** 2).sum(axis=0)
    n = jones.shape[-1]
    return {m: float(power[(m * step) % n]) for m in range(-(n // step) // 2 + 1, n // step // 2)
            if power[(m * step) % n] > 1e-12}


def report(name, a, b):
    """Largest difference of the crossed-polarizer intensity |Ey|² and of the full field."""
    ia, ib = abs(a[1]) ** 2, abs(b[1]) ** 2
    print(f"{name:34s} max|ΔI| = {abs(ia - ib).max():.2e}   max|ΔE| = {abs(a - b).max():.2e}"
          f"   mean I = {ib.mean():.4f}")
    return ia, ib


def main():
    wl, ps = 550.0, 100.0
    results = {}

    # 1. uniform retarder: exact, no diffraction involved
    d = dtmmx.planar((20, 8, 8), np.pi / 4)
    results["retarder"] = report("1D retarder 45°, 2 µm", dtmm_jones(d, 2000, ps, wl),
                                 dtmmx_jones(d, 2000, ps, wl))

    # 2. 60° twisted cell: checks that both codes go through the layers in the same order
    d = dtmmx.twisted((40, 8, 8), twist=np.pi / 3)
    results["twist"] = report("1D twisted 60°, 4 µm", dtmm_jones(d, 4000, ps, wl),
                              dtmmx_jones(d, 4000, ps, wl))

    # 3. polarization grating: strong diffraction. Both against a rigorous reference (RCWA)
    d = grating(20)
    a, b = dtmm_jones(d, 2000, ps, wl), dtmmx_jones(d, 2000, ps, wl)
    results["grating"] = report("2D polarization grating, 1.6 µm", a, b)
    ref = polarization_grating(NO, NE, 1600, 2000, wl, np.sqrt((NO ** 2 + NE ** 2) / 2))
    print("   diffraction efficiencies  order:  0        ±1       ±2      sum")
    for name, eff in [("RCWA (rigorous)", ref), ("dtmmx", efficiencies(b, 4)),
                      ("dtmm 2x2", efficiencies(a, 4))]:
        print(f"   {name:24s}       {eff.get(0, 0):.4f}   {eff.get(1, 0):.4f}   "
              f"{eff.get(2, 0):.5f}  {sum(eff.values()):.4f}")

    # 4. radial nematic droplet in an isotropic host: the classic dtmm example
    shape, radius = (40, 64, 64), 16
    mask, d = dtmm.nematic_droplet_director(shape, radius, "r", retmask=True)
    nhost = 1.5
    t0 = time.perf_counter()
    a = dtmm_jones(d, 40 * ps, ps, wl, mask=mask, nhost=nhost)
    t1 = time.perf_counter()
    b = dtmmx_jones(d, 40 * ps, ps, wl, mask=mask, nhost=nhost)
    t2 = time.perf_counter()
    results["droplet"] = report("3D radial droplet, r = 1.6 µm", a, b)
    results["droplet_fields"] = (a, b)
    print(f"   droplet timing: dtmm {t1 - t0:.2f} s, dtmmx {t2 - t1:.2f} s "
          "(dtmm includes numba compilation on the first run)")
    return results


if __name__ == "__main__":
    main()
