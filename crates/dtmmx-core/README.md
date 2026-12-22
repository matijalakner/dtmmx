# dtmmx-core

The numerical core of [dtmmx](../../README.md): optics of anisotropic and liquid-crystal
media in pure Rust. The crate has no Python dependency; the Python package `dtmmx`
wraps it with PyO3 (`src/lib.rs` at the repository root). It can also be used directly
from Rust.

Dependencies: `ndarray` (arrays), `num-complex` (complex numbers), `rustfft` (FFTs),
`rayon` (parallelism).

## Example: a layered stack

Reflectance of a quarter-wave anti-reflection coating on glass, and energy conservation
for a tilted uniaxial layer at oblique incidence:

```rust
use dtmmx_core::smatrix::stack_rt;
use dtmmx_core::stack::Layer;
use dtmmx_core::{Epsilon, C};

fn main() {
    let (ns, wl) = (1.5_f64, 550.0);                       // wavelength in nm
    let nf = ns.sqrt();
    let air = Epsilon::isotropic(1.0);
    let glass = Epsilon::isotropic(ns);
    let coating = Layer { eps: Epsilon::isotropic(nf), thickness: wl / (4.0 * nf) };

    // beta = n_in·sin θ = 0 (normal incidence), phi = 0
    let (r, t) = stack_rt(&air, &[coating], &glass, wl, 0.0, 0.0).expect("singular stack");
    println!("R = {:.1e}, T = {:.6}", r[0][0].norm_sqr(), t[0][0].norm_sqr());  // R ≈ 0, T = 1

    // principal values of ε, Euler angles (psi, theta, phi)
    let lc = Epsilon::from_principal(
        [C::new(2.34, 0.0), C::new(2.34, 0.0), C::new(2.92, 0.0)], 0.0, 0.5, 0.0);
    let (r, t) = stack_rt(&glass, &[Layer { eps: lc, thickness: 2000.0 }], &glass, wl, 0.3, 0.0)
        .unwrap();
    let power: f64 = (0..2).map(|i| r[i][0].norm_sqr() + t[i][0].norm_sqr()).sum();
    println!("R + T = {power:.12}");                       // 1 for a lossless stack
}
```

`r` and `t` are 2×2 matrices in the p/s basis: `r[i][j]` is the amplitude of reflected
mode `i` for incident mode `j` (0 = p, 1 = s). The modes are normalized to unit power
flux, so `norm_sqr()` gives power fractions directly.

## Example: a field through an inhomogeneous layer

```rust
use dtmmx_core::diffraction::propagate_inhomogeneous;
use dtmmx_core::{Epsilon, C};
use ndarray::{Array2, Array3};
use std::f64::consts::{FRAC_PI_2, PI};

let n = 32;
// in-plane director rotating along x (a polarization grating), one ε per pixel
let eps = Array2::from_shape_fn((n, n), |(_, j)| {
    let azimuth = PI * j as f64 / n as f64;
    Epsilon::from_principal([C::new(2.25, 0.0), C::new(2.25, 0.0), C::new(2.72, 0.0)],
                            0.0, FRAC_PI_2, azimuth)
});
// field (Ex, Ey) on the grid: x-polarized plane wave
let mut field = Array3::from_shape_fn((2, n, n), |(k, _, _)| C::new(if k == 0 { 1.0 } else { 0.0 }, 0.0));
// pixelsize 100 nm, wavelength 550 nm, layer 500 nm thick, normal incidence
assert!(propagate_inhomogeneous(&mut field, 100.0, 550.0, &eps, 500.0, 0.0, 0.0));
```

A thick sample is a stack of such layers: `diffraction::propagate_stack`, or
`propagate_stack_many` for many incoming fields at once.

## Modules

| module | contents |
|---|---|
| `lib.rs` | `C` (= `Complex64`), `Mat4`, `ZERO`, `ONE`; small 4×4 routines `eye4`, `matmul4`, `matvec4`, `inv4` |
| `material` | `Epsilon` (3×3 dielectric tensor: `isotropic`, `isotropic_complex`, `from_principal`), Euler `rotation_matrix`, `berreman` matrix Δ |
| `medium` | `Medium` with ε, μ and magneto-electric coupling (`dielectric`, `magnetic`, `chiral`); `stack_rt_general` |
| `eig` | eigenvalues of a 4×4 complex matrix (Hessenberg + shifted QR), `null_space4` |
| `modes` | `eigensystem`: eigenmodes sorted p+, p−, s+, s−, normalized to \|S_z\| = 1; `poynting_z` |
| `stack` | `Layer`, transfer matrices, 2×2 `scattering` blocks, `reflect_transmit`(`_many`) |
| `smatrix` | `SMatrix` and the Redheffer star product; `stack_rt`, `stack_rt_many` (stable for thick and evanescent layers) |
| `dispersion` | `Dispersion` trait with `Constant`, `Cauchy`, `Sellmeier`, `Tabulated`; `Material`; `stack_rt_dispersive` |
| `color` | CIE 1931 colour matching, D65, `spectrum_to_xyz`, `xyz_to_srgb` |
| `director` | director or Q tensor → `Epsilon`; `director_layers` for 1D profiles |
| `jones` | 2×2 extended Jones method (forward waves only) |
| `diffraction` | FFTs, free propagation (`propagate_scalar`, `propagate_vector`), split-step propagation through inhomogeneous layers (`propagate_inhomogeneous`, `propagate_stack`, `propagate_stack_many`, and `_ref` versions with a chosen reference medium per layer) |
| `interface` | Fresnel interfaces between media for 2D fields: `interface_jones`, `apply_interface` |
| `reflection` | mirror under a sample: `mirror_jones`, `reflect_at_mirror`, `reflect_sample`(`_many`)(`_ref`) |
| `relax` | Landau–de Gennes Q-tensor relaxation: `QParams` (three elastic constants, chirality, electric field), `Anchoring` (weak anchoring), `relax`, `relax_anchored` |
| `shg` | second-harmonic generation in layered media: `ShgLayer`, `shg_1d`, `chi_uniaxial` |
| `lattice` | `minimum_image`, `nearest_center`: the nearest pillar of every grid point (periodic or not) |
| `ansatz` | Čopar–Kos multi-defect Ansatz: `Cluster`, `taper`, `phase` (parallel over the grid), `wrap` |
| `relax2d` | 2D director around pillars: `Grid`, `solve_cg` (preconditioned conjugate gradients), `relax_fixed` (fixed topology), `ldg_energy`, `relax_ldg` (free Landau–de Gennes) |
| `lbfgs` | `minimize`: limited-memory BFGS with backtracking line search |
| `xy` | elastic-dipole model `XyModel` (`energy_torque`, `relax`) and a small RNG (`Rng`: xorshift64*, Box–Muller) |

## Conventions

- **Lengths:** any unit, as long as wavelengths, thicknesses and pixel sizes use the same
  one. dtmmx uses nm throughout.
- **Field vector** m = (Ex, Hy, Ey, Hx), with H scaled by the vacuum impedance, so that
  dm/dz = iΔm with z in units of 1/k0.
- **Mode order** p+, p−, s+, s−; every mode carries unit power flux \|S_z\| = 1.
- **Incidence:** `beta` = n·sin θ (the tangential wave vector in units of k0, the same
  in every layer); `phi` is the azimuth of the plane of incidence.
- **Euler angles:** R = Rz(φ)·Ry(θ)·Rz(ψ), ε = R·diag(ε1, ε2, ε3)·Rᵀ, as in dtmm.
- **2D fields** are `Array3<C>` of shape (2, ny, nx) holding (Ex, Ey); layers are
  `Array2<Epsilon>` of shape (ny, nx). Boundaries are periodic in x and y.
- **Q tensors** are stored as 5 independent components, arrays of shape (nz, ny, nx, 5).
- **SHG** uses Boyd's conventions: χ(2) = 2d in m/V, intensities in W/m².
- **Failure** is reported, not panicked: functions that invert a matrix return `Option`
  (or `bool` for in-place propagation), and `None`/`false` means a singular mode matrix.

## Parallelism

Functions ending in `_many` work on many wavelengths or many fields at once and run them
in parallel with rayon. Anything that doesn't depend on the loop variable (eigenmodes,
interfaces, diffraction matrices) is computed once and shared. The number of threads
follows rayon's default (all cores); set `RAYON_NUM_THREADS` to limit it.

## Tests

```
cargo test --release -p dtmmx-core
```

The tests check the core against closed-form results, among them:

- Fresnel coefficients, the zero reflectance of a quarter-wave layer, R + T = 1 for
  lossless stacks at oblique incidence, the Gooch–Tarry minima of a twisted nematic
- Cauchy and Sellmeier dispersion (BK7 at the sodium D line), colours of simple spectra
- eigenvalues for isotropic, tilted uniaxial and evanescent cases; ΔF = Fα for absorbing
  biaxial media
- scattering matrices against transfer matrices, and their stability for thick
  evanescent layers
- reflection off silver against Fresnel; free propagation of a Gaussian beam; a polarization grating sending circular light
  into one diffraction order; `propagate_stack_many` against one-by-one propagation
- optical rotation κ·k0·d of a chiral medium; the impedance Fresnel formula for magnetic
  media
- the Fréedericksz threshold, cholesteric twist and pitch, weak-anchoring extrapolation
  length
- Boyd's sinc² phase-matching curve for SHG, and the independence of the SHG result from
  how the layers are split
- the split-step with any reference medium in a uniform layer; CG on a Poisson problem;
  L-BFGS on Rosenbrock; finite-difference checks of the Landau–de Gennes and XY gradients;
  a random walk with the right diffusion constant

Use `--release`: some relaxation tests take tens of seconds in debug builds.

## References

- D. W. Berreman, J. Opt. Soc. Am. 62, 502 (1972): the 4×4 method
- R. W. Boyd, Nonlinear Optics (Academic Press): SHG conventions
- dtmm: https://github.com/IJSComplexMatter/dtmm
