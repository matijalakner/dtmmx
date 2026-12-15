# dtmmx

Rust implementation of the 4x4 (Berreman) transfer matrix method for
anisotropic layered media, with Python bindings.

The aim is a merged and partly rewritten successor of
[dtmm](https://github.com/IJSComplexMatter/dtmm) and dtmm2, with the numerical
core moved from numba to Rust. At the moment only the 1D part is implemented:
plane waves through stacks of homogeneous layers. The diffractive method
(inhomogeneous layers, FFT mode propagation) is not there yet.

This is work in progress. Interfaces will change.

## What works

- Dielectric tensor from principal values and Euler angles (z-y-z, same
  convention as dtmm)
- Berreman matrix for non-magnetic media with arbitrary (also complex,
  non-diagonal) permittivity tensor and arbitrary plane of incidence
- Eigenmodes: shifted QR for the eigenvalues, null space for the
  eigenvectors. Degenerate modes (isotropic media, propagation along the
  optic axis) are split into p and s polarisation. Modes are sorted into
  forward/backward by the sign of the Poynting flux (by Im kz for
  evanescent waves) and normalised to |S_z| = 1.
- Layer transfer matrices, system matrix and the 2x2 reflection and
  transmission matrices in the p/s basis
- Python function `dtmmx.stack_rt` returning R and T for an array of
  wavelengths

## Repository layout

```
Cargo.toml              workspace + Python extension crate
pyproject.toml          maturin build configuration
src/lib.rs              PyO3 bindings
crates/dtmmx-core/      numerical core (pure Rust, no Python dependency)
    src/lib.rs          small complex matrix routines (4x4 product, inverse)
    src/material.rs     dielectric tensor, Berreman matrix
    src/eig.rs          4x4 eigenvalues (Hessenberg + shifted QR), null space
    src/modes.rs        eigenmodes, sorting, normalisation
    src/stack.rs        transfer, system and scattering matrices
```

## Building

Requires a Rust toolchain (stable) and Python >= 3.9.

```
python3 -m venv .venv
source .venv/bin/activate
pip install maturin numpy
maturin develop --release
```

Tests of the core:

```
cargo test --workspace
```

## Example

Reflectance of glass with a quarter-wave anti-reflection layer designed
for 550 nm, at normal incidence:

```python
import numpy as np
import dtmmx

ns = 1.5
nf = np.sqrt(ns)
wl = np.linspace(400, 700, 301)          # nm

# layer: (principal values of eps, (psi, theta, phi), thickness in nm)
coating = ([nf**2 + 0j] * 3, (0.0, 0.0, 0.0), 550 / (4 * nf))

R, T = dtmmx.stack_rt(1.0, [coating], ns, wl, 0.0, 0.0)
Rp = np.abs(R[:, 0, 0])**2               # p -> p reflectance
```

Arguments of `stack_rt(n_in, layers, n_out, wavelengths, beta, phi)`:

- `n_in`, `n_out`: refractive indices of the (isotropic) input and output media
- `layers`: list of layers, ordered from the input side
- `wavelengths`: 1D numpy array, same length unit as the layer thicknesses
- `beta = n_in * sin(theta_inc)`, `phi`: azimuth of the plane of incidence

`R` and `T` have shape `(n_wavelengths, 2, 2)`. Index 0 is p, index 1 is s;
`R[k, i, j]` is the amplitude of reflected mode `i` for incident mode `j`.
Because of the mode normalisation, `abs(R)**2` and `abs(T)**2` are power
fractions directly.

## Conventions

- Field vector `m = (Ex, Hy, Ey, Hx)`, with H multiplied by the vacuum
  impedance, so that curl E = i k0 H and curl H = -i k0 eps E
- Lengths in units of 1/k0 inside the core; `dm/dz = i Delta m`
- Euler rotation `R = Rz(phi) Ry(theta) Rz(psi)`, `eps = R diag(e1, e2, e3) R^T`
- Mode order in the field matrix: p+, p-, s+, s-

These follow dtmm2, so that results can be compared directly.

## Validation

The core tests check, among other things:

- reflectance of a single interface against the Fresnel equations
- zero reflectance of a quarter-wave layer with n = sqrt(n_s)
- R + T = 1 for a lossless stack of two tilted birefringent layers at
  oblique incidence
- eigenvalues for isotropic, tilted uniaxial and evanescent cases against
  closed-form expressions, and Delta F = F alpha for absorbing biaxial media

Comparison with dtmm2 on the same samples is still to be done.

## Known limitations

- Only homogeneous layers (no diffraction)
- Non-magnetic media only (mu = 1, no optical activity)
- Layers are combined with transfer matrices, which overflow for thick
  layers with evanescent modes (e.g. beyond total internal reflection).
  A scattering-matrix formulation would fix this.
- Single-threaded
- Isotropic input and output media only

## References

- D. W. Berreman, Optics in stratified and anisotropic media: 4x4-matrix
  formulation, J. Opt. Soc. Am. 62, 502 (1972)
- A. Petelin and I. Muševič, Focused beam propagation in cholesteric
  liquid crystals, Opt. Express 33, 32955 (2025)
- dtmm: https://github.com/IJSComplexMatter/dtmm
