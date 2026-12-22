# dtmmx

Optics of liquid-crystal samples: transmission and reflection microscopy, light
propagation through inhomogeneous anisotropic layers, director relaxation, focused beams
and second-harmonic generation. The numerical core is written in Rust and used from
Python.

dtmmx merges and partly rewrites [dtmm](https://github.com/IJSComplexMatter/dtmm) and
dtmm2 into one library. The numerical core moves from numba to Rust, which makes it
faster, parallel, and installable as an ordinary Python wheel.

This is work in progress. Interfaces may still change.

## Installation

You need a stable Rust toolchain ([rustup.rs](https://rustup.rs)) and Python 3.11 or newer.

```
git clone https://github.com/matijalakner/dtmmx
cd dtmmx
python3 -m venv .venv
source .venv/bin/activate
pip install maturin
maturin develop --release
```

Optional extras: `pip install matplotlib` for the interactive viewer and the examples,
`pip install pytest` for the tests (or `pip install -e ".[viewer,test]"`).

## Quick start

A radial nematic droplet in an isotropic host, between crossed polarizers:

```python
import numpy as np
import matplotlib.pyplot as plt
from dtmmx import Sample, nematic_droplet

director, mask = nematic_droplet((30, 64, 64), radius=14, profile="radial")
sample = Sample(director, thickness=3000, pixelsize=100,      # nm
                no=1.5, ne=1.65, mask=mask, n_host=1.5)

rgb = sample.image(np.linspace(400, 700, 12), polarizer=0, analyzer=np.pi / 2)
plt.imshow(rgb)
plt.show()
```

The same sample in the interactive viewer, with sliders for polarizer, analyzer, focus,
objective aperture and gain. The sample is computed once, so moving a slider is
immediate:

```python
from dtmmx import FieldViewer
FieldViewer(sample, np.linspace(400, 700, 12), na_condenser=0.1).show()
```

Reflection from a sample on a mirror (silver, n ≈ 0.05 + 4i), seen through a cover glass
with three passes through the cavity:

```python
sample.mirror = 0.05 + 4.0j
sample.n_in, sample.npass = 1.5, 3
rgb = sample.image(np.linspace(400, 700, 12), na_condenser=0.2, na_objective=0.4)
```

More in [`examples/`](examples):

| script | what it shows |
|---|---|
| `droplet_viewer.py` | radial droplet in the interactive viewer |
| `pillar_cell.py` | relaxed 5CB pillar cell on silver, in reflection (takes a few minutes) |
| `shg_cholesteric.py` | SH intensity of a twisted polar cell versus its twist |

## What it can do

**Layered (1D) media**
- Berreman 4×4 method for any dielectric tensor (biaxial, absorbing, tilted), any angle
  of incidence: `stack_rt`, `stack_rt_director`, and `stack_rt_d` with dispersion
- scattering-matrix formulation, stable for thick and evanescent layers
- general media with magnetic permeability and optical activity: `stack_rt_general`,
  `chiral_medium`, `magnetic_medium`

**Inhomogeneous samples and microscopy**
- split-step propagation through director fields (nz, ny, nx, 3) with diffraction
  (`Sample`), several materials per layer (`mask`, `n_host`)
- reflection microscopy off a mirror under the sample
- Fresnel interfaces to covers (`n_in`, `n_out`) and multiple passes (`npass`)
- Köhler illumination with a condenser aperture (`na_condenser`); all directions run in
  one parallel call
- objective aperture and defocus (`na_objective`, `focus`)
- colour images under D65 (`image`), interactive `FieldViewer`
- incident beams: `gaussian_beam`, `focused_beam` (aplanatic, Richards–Wolf
  polarization), `aperture`

**Director fields**
- generators: `planar`, `homeotropic`, `twisted`, `cholesteric`, `nematic_droplet`
  (radial, bipolar), `cholesteric_droplet`, `sphere_mask`
- Landau–de Gennes Q-tensor relaxation (`relax_q`, `PillarCell.relax`) with three
  elastic constants, strong and weak (Rapini–Papoular) anchoring, an electric field
  (Fréedericksz transition) and chirality (cholesteric pitch)
- `PillarCell`: an LC layer on a wafer with a square lattice of pillars; material
  presets such as `FIVE_CB`
- I/O: `read_raw`, `read_director` (any axis and component order), `save_sample`,
  `load_sample`

**Micropillar arrays** (`PillarArray`, after Kara et al., Nat. Phys. 21, 1404 (2025))
- hexagonal, square or custom arrays of pillars in an LC layer on a wafer, periodic or
  not; homeotropic, planar or degenerate anchoring on walls, wafer and top
- the elastic-dipole state (defect position, signature, vacancies, double occupancy)
- the analytic multi-defect Ansatz of Čopar & Kos with image and spiral charges
- relaxation of the in-plane director at fixed topology (conjugate gradients) or free
  2D Landau–de Gennes (L-BFGS); `find_defects`, `measure_dipoles`
- the XY dipole model: quench, sliding droplets, radial flow, domain statistics
- 3D director, quick Jones image (`pom_image`), exact column (`column_response`) and the
  full diffractive reflection microscope (`optics()`), with the LC as reference medium
  so that high-index pillars (Si) are handled correctly
- materials: `RefractiveIndex` (constant, Cauchy, Sellmeier, table), `IsotropicMaterial`,
  `LCMaterial`, presets (5CB, E7, water, BK7, Si, Ag, …), files by name

**Nonlinear optics**
- second-harmonic generation in layered polar media: `shg_image`, `chi2_uniaxial`.
  The SH generated in each layer is integrated exactly (closed form), including
  reflections at the covers.

## Validation

Besides the unit tests, dtmmx was checked against independent results:

- **dtmm** (`validation/compare_dtmm.py`): homogeneous and 1D-varying samples agree
  to 1e-14.
- **RCWA** (`validation/rcwa.py`, a small rigorous Fourier-modal solver): diffraction
  efficiencies of smooth liquid-crystal gratings agree to about 4e-4. Gratings with
  sharp edges need a lower `betamax_inside`; the split-step method is an approximation
  there.
- **the `material` package** (IJS pillar-cell code): the pillar geometry, Ansatz,
  relaxations, defects, XY protocols, 3D director, Jones image and column response of
  `PillarArray` reproduce it to 1e-9 or better (reference data in `tests/data/`).
- **closed-form results**: Fresnel coefficients, Airy fringes of a Fabry–Pérot layer,
  the Fréedericksz threshold of 5CB (≈ 0.74 V), the cholesteric half-pitch twist,
  Gaussian-beam spreading, Boyd's sinc² law for SHG phase matching.

`compare_dtmm.py` needs an environment where dtmm imports (numba, numpy < 2).

Known open point: for a full 3D droplet, dtmmx and dtmm differ by about 11 %, which is
not yet explained.

## Conventions

- **Lengths in nm**, angles in radians (the viewer's sliders show degrees).
- **Director arrays** have shape `(nz, ny, nx, 3)`, with layer 0 the one the light
  meets first. Components are (x, y, z).
- **Fields** have shape `(2, ny, nx)`: (Ex, Ey), transverse electric field.
- Inside the core: m = (Ex, Hy, Ey, Hx) with H scaled by the vacuum impedance;
  dm/dz = iΔm with z in units of 1/k0; mode order p+, p−, s+, s−, normalized to
  |S_z| = 1, so |r|² and |t|² are power fractions.
- Euler rotation R = Rz(φ) Ry(θ) Rz(ψ), ε = R·diag(ε1, ε2, ε3)·Rᵀ (as in dtmm).
- `beta = n·sin(θ)` is the tangential wave vector in vacuum units; `phi` is the azimuth
  of the plane of incidence.
- SHG uses Boyd's conventions: χ(2) = 2d, intensities in W/m².

## Repository layout

```
Cargo.toml                 workspace and the Python extension crate
pyproject.toml             maturin build configuration
src/lib.rs                 PyO3 bindings (the dtmmx._core module)
crates/dtmmx-core/src/     numerical core, pure Rust, no Python dependency
    material.rs, medium.rs     dielectric tensors, Berreman matrix, general media
    eig.rs, modes.rs           4×4 eigenproblem, eigenmodes
    stack.rs, smatrix.rs       transfer and scattering matrices
    dispersion.rs, color.rs    dispersion models, spectrum → sRGB
    diffraction.rs             split-step propagation through inhomogeneous layers
    jones.rs                   2×2 extended Jones method (no reflections)
    interface.rs, reflection.rs  covers, mirror
    director.rs, relax.rs      director ↔ ε, Q-tensor relaxation
    shg.rs                     second-harmonic generation
    lattice.rs, ansatz.rs      pillar arrays: nearest pillar, multi-defect Ansatz
    relax2d.rs, lbfgs.rs       2D director relaxation (CG, Landau–de Gennes), L-BFGS
    xy.rs                      elastic-dipole (XY) model
python/dtmmx/              Python layer: Sample, PillarCell, PillarArray, materials,
                           microscope, beams, generators, I/O, viewer, SHG
tests/                     Python tests (pytest)
examples/                  example scripts and the pillar_cell_dtmmx notebook
validation/                comparisons with dtmm and RCWA
```

## Tests

```
cargo test --release -p dtmmx-core     # Rust core
pytest -q tests                        # Python (after maturin develop)
```

GitHub Actions runs both on every push, on Linux, macOS and Windows
(`.github/workflows/ci.yml`).

## References

- D. W. Berreman, Optics in stratified and anisotropic media: 4×4-matrix formulation,
  J. Opt. Soc. Am. 62, 502 (1972)
- A. Petelin and I. Muševič, Focused beam propagation in cholesteric liquid crystals,
  Opt. Express 33, 32955 (2025)
- R. W. Boyd, Nonlinear Optics (Academic Press)
- dtmm: https://github.com/IJSComplexMatter/dtmm
