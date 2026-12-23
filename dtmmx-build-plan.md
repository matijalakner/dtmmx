# dtmmx build plan

Dec 22, 2026 · @Matija

dtmmx is built in 48 points, from an empty Cargo workspace to the 0.1.0 release. Each point adds one piece, ends with passing tests, and is one commit.

## How to use this plan

Every point has the same four parts:

- **Goal**: what exists when the point is finished.
- **Do**: the steps, in order.
- **Functions**: what to write, with a one-line description of each. Rust items live in `crates/dtmmx-core/src`, Python bindings in `src/lib.rs`, and Python code in `python/dtmmx`.
- **Done when**: the check that closes the point.

**Conventions used throughout**

- `C` is `Complex<f64>`; `Mat2`, `Mat4` and `Vec4` are fixed-size complex arrays.
- The 4-component field vector is (Ex, Hy, Ey, −Hx), the Berreman order.
- β = n·sin θ is the reduced in-plane wave vector; φ is its azimuth.
- Lengths are in micrometres unless a docstring says pixels.
- Arrays passed to Rust are C-contiguous, in the order (z, y, x, component).

**Repository layout**

| Path | Holds |
| --- | --- |
| `crates/dtmmx-core` | Pure Rust core: linear algebra, 4×4 and 2×2 optics, diffraction, relaxation, pillar models |
| `src/lib.rs` | PyO3 bindings that build the `dtmmx._core` module |
| `python/dtmmx` | The Python package users import |
| `tests` | pytest suite, with reference data in `tests/data` |
| `validation` | Independent references (RCWA solver, dtmm comparison) |
| `.github/workflows` | CI on every push; release on a `v*` tag |

The build tool is maturin: `maturin develop --release` builds the Rust core and installs the package into the active virtual environment.

## Part 1: Rust foundations and the 4×4 core (points 1–12)

Part 1 ends with a pure Rust crate that computes reflection and transmission of any stack of anisotropic layers.

### Point 1: Workspace and small-matrix algebra

**Goal:** a Cargo workspace with the `dtmmx-core` library crate and hand-written 4×4 complex algebra.

**Do:**

1. Create the workspace `Cargo.toml` and `crates/dtmmx-core` with `num-complex` and `ndarray`.
2. Define the type aliases `C`, `Mat2`, `Mat4`, `Vec4` in `lib.rs`.
3. Write the four helpers below and unit tests for them.

| Function | Description |
| --- | --- |
| `eye4() -> Mat4` | 4×4 identity matrix |
| `matmul4(a, b) -> Mat4` | Product of two 4×4 complex matrices |
| `matvec4(a, v) -> [C; 4]` | Matrix times vector |
| `inv4(a) -> Option<Mat4>` | Inverse by Gauss–Jordan with pivoting; `None` if singular |

**Done when:** `inv4(a)·a` equals `eye4()` to 1e-12 for random matrices, and `cargo test` passes.

### Point 2: Dielectric tensor and rotations

**Goal:** an `Epsilon` type for anisotropic media, built from principal values and Euler angles.

**Do:**

1. Write the rotation matrix for the (ψ, θ, φ) convention used by dtmm.
2. Build ε = R·diag(ε₁, ε₂, ε₃)·Rᵀ.

| Function | Description |
| --- | --- |
| `rotation_matrix(psi, theta, phi)` | 3×3 rotation from Euler angles |
| `struct Epsilon { t: [[C;3];3] }` | Full complex dielectric tensor |
| `Epsilon::isotropic(n)` / `isotropic_complex(n)` | ε = n²·I for a real or complex index |
| `Epsilon::from_principal(e, psi, theta, phi)` | Rotated tensor from principal values |
| `Epsilon::lowest_index()` | Smallest refractive index of the medium; used later for wave-vector limits |

**Done when:** a rotated uniaxial tensor is symmetric and keeps its eigenvalues.

### Point 3: The Berreman matrix

**Goal:** the 4×4 matrix D whose eigenvalues are the z wave numbers of a layer.

**Do:** derive D from Maxwell’s equations for fixed β and φ, eliminating Ez and Hz.

| Function | Description |
| --- | --- |
| `berreman(eps, beta, phi) -> Mat4` | Berreman matrix of a homogeneous layer |

**Done when:** for an isotropic medium the eigenvalues are ±√(n² − β²), each twice.

### Point 4: Eigenvalues of a 4×4 matrix

**Goal:** a robust eigenvalue solver without LAPACK.

**Do:** reduce to the characteristic quartic, solve it, then polish each root with Newton steps.

| Function | Description |
| --- | --- |
| `eigvals4(a) -> [C; 4]` | The four eigenvalues of a complex 4×4 matrix |

**Done when:** results match numpy’s `eigvals` to 1e-10 on random and on degenerate (isotropic) matrices.

### Point 5: Eigenvectors

**Goal:** eigenvectors that stay correct when two eigenvalues coincide.

| Function | Description |
| --- | --- |
| `null_space4(a, nullity) -> Vec<Vec4>` | Basis of the null space of (D − λI), size 1 or 2 |

**Done when:** D·v = λ·v for every returned vector, including the doubly degenerate isotropic case.

### Point 6: Modes, sorted and normalised

**Goal:** the field matrix F of a layer with columns in a fixed order: two forward modes, then two backward.

**Do:** classify modes as forward or backward by the sign of the z Poynting flux (or by Im α for evanescent ones).

| Function | Description |
| --- | --- |
| `poynting_z(v) -> f64` | z component of the time-averaged Poynting vector of a mode |
| `eigensystem(eps, beta, phi)` | Sorted eigenvalues α and the mode matrix F for a dielectric layer |
| `eigensystem_of(d, phi)` | Same, starting from a ready Berreman matrix |

**Done when:** forward modes have positive flux, and mode order is stable as β varies.

### Point 7: Layer transfer matrix

**Goal:** the 4×4 transfer matrix T = F·exp(iαkd)·F⁻¹ of one layer.

| Function | Description |
| --- | --- |
| `transfer_matrix(eps, beta, phi, kd) -> Option<Mat4>` | Transfer matrix of a layer of thickness d (kd = 2πd/λ) |
| `inv2(a) -> Option<Mat2>` | 2×2 inverse |

**Done when:** a layer of zero thickness gives the identity, and two half layers equal one full layer.

### Point 8: Reflection and transmission from a transfer matrix

**Goal:** 2×2 Jones reflection and transmission matrices from a total 4×4 transfer matrix.

| Function | Description |
| --- | --- |
| `scattering(a) -> Option<(Mat2, Mat2)>` | Splits a mode-basis transfer matrix into r and t |
| `struct Layer` | Thickness and ε of one layer |
| `reflect_transmit(layers, n_in, n_out, beta, phi, wavelength)` | r and t of a whole stack between two isotropic media |

**Done when:** a single interface reproduces the Fresnel coefficients, and R + T = 1 for lossless stacks.

### Point 9: Scattering matrices

**Goal:** a numerically stable S-matrix formulation, because transfer matrices overflow for thick or evanescent stacks.

| Function | Description |
| --- | --- |
| `struct SMatrix` | The four 2×2 blocks of a scattering matrix |
| `SMatrix::identity()` | Neutral element for the star product |
| `SMatrix::interface(f_left, f_right)` | S-matrix of the boundary between two mode bases |
| `SMatrix::propagation(alpha, kd)` | S-matrix of propagation through a layer |
| `SMatrix::star(other)` | Redheffer star product: combines two S-matrices |

**Done when:** the star product is associative in tests, and results agree with Point 8 for thin stacks.

### Point 10: Stack solver on S-matrices

**Goal:** the production r/t solver.

| Function | Description |
| --- | --- |
| `reflect_transmit_s(...)` | r and t of one stack via star products |
| `stack_rt(layers, n_in, n_out, beta, phi, wavelength)` | Public entry point for one wavelength and direction |

**Done when:** a 100 µm thick absorbing stack gives finite results where Point 8 overflows.

### Point 11: Parallel batches with rayon

**Goal:** many wavelengths and directions solved in parallel.

| Function | Description |
| --- | --- |
| `reflect_transmit_many(...)` | Transfer-matrix solver over many (λ, β, φ) in parallel |
| `stack_rt_many(...)` | S-matrix solver over many (λ, β, φ) in parallel |

**Done when:** results are bit-identical to the serial loop for any thread count.

### Point 12: Checks against known physics

**Goal:** confidence in the core before adding Python.

**Do:** write Rust tests for a quarter-wave plate, a Bragg mirror (stop band position), total internal reflection, and a cholesteric reflection band.

**Done when:** all four agree with analytic formulas to 1e-9.

## Part 2: Python, colour, Jones and diffraction (points 13–24)

Part 2 ends with a Python package that images a 3D director field in a transmission or reflection microscope.

### Point 13: First Python binding

**Goal:** `import dtmmx` works and calls Rust.

**Do:**

1. Add the root crate with PyO3 and `pyproject.toml` with maturin (mixed layout, `python-source = "python"`, module `dtmmx._core`).
2. Convert numpy arrays with the `numpy` crate; release the GIL around heavy work with `py.allow_threads`.

| Function | Description |
| --- | --- |
| `stack_rt(eps, d, wavelengths, beta, phi, n_in, n_out)` | r and t of a stack for many wavelengths, returned as numpy arrays |
| `eigenvalues(eps, beta, phi)` | The four z wave numbers of one layer, for checking against numpy |

**Done when:** `maturin develop --release` installs and a pytest compares `eigenvalues` with `numpy.linalg.eigvals`.

### Point 14: Dispersion

**Goal:** wavelength-dependent materials.

| Function | Description |
| --- | --- |
| `trait Dispersion` | `n(wavelength) -> C` for any model |
| `Constant`, `Cauchy`, `Sellmeier`, `Tabulated::new(wl, values)` | The four dispersion models; tabulated data is linearly interpolated |
| `Material::isotropic(n)` / `Material::uniaxial(no, ne)` | A material built from one or two dispersion laws |
| `Material::epsilon(wavelength, psi, theta, phi)` | ε of the material at one wavelength and orientation |
| `struct DLayer` | A layer whose material disperses |
| `stack_rt_dispersive(...)` | r and t of a dispersive stack over a spectrum |
| binding `stack_rt_d(...)` | Python entry point for dispersive stacks |

**Done when:** a Sellmeier glass matches published indices at three wavelengths.

### Point 15: Director fields

**Goal:** liquid-crystal layers from a director n and the indices no, ne.

| Function | Description |
| --- | --- |
| `director_to_epsilon(n, no, ne)` | ε = no²·I + (ne² − no²)·n⊗n |
| `q_to_epsilon(q, no, ne)` | ε from a Q tensor instead of a director |
| `director_layers(director, no, ne, dz)` | A 1D director profile turned into a list of layers |
| binding `stack_rt_director(...)` | r and t of a 1D director profile |
| Python `planar`, `homeotropic`, `twisted` (sample.py) | Ready-made director profiles |
| Python `director_to_epsilon`, `director_to_q`, `q_to_director` | Array-wide conversions in numpy |

**Done when:** a 90° twisted cell satisfies the Gooch–Tarry minimum.

### Point 16: Colour

**Goal:** spectra rendered as sRGB colours, as a polarizing microscope shows them.

**Do:** load `CIE1931XYZ.dat` and `D65.dat` with `include_str!` from `crates/dtmmx-core/data`.

| Function | Description |
| --- | --- |
| `cmf(wavelength) -> [f64; 3]` | CIE 1931 colour matching functions |
| `d65(wavelength) -> f64` | D65 illuminant |
| `spectrum_to_xyz(wavelengths, spectrum)` | XYZ of a transmission spectrum under D65 |
| `xyz_to_srgb(xyz)` | Linear XYZ to gamma-corrected sRGB |
| binding `spectrum_to_rgb(...)` | Whole images of spectra to RGB |

**Done when:** a flat spectrum of 1 gives white (1, 1, 1) within 1e-3.

### Point 17: Extended Jones (2×2) method

**Goal:** a fast method that ignores reflections, for thick samples.

| Function | Description |
| --- | --- |
| `forward_modes(eps, beta, phi)` | The two forward eigenmodes of a layer |
| `modes_2x2(eps, beta, phi, forward)` | Forward or backward 2×2 mode basis |
| `layer_jones(alpha, e, e_inv, kd)` | Jones matrix of one layer |
| `jones_many(layers, wavelengths, beta, phi)` | Jones matrices of a stack for many wavelengths |
| binding `jones_director(...)` | Jones matrices of director columns |

**Done when:** Jones and 4×4 transmissions agree to 1e-3 for an index-matched cell.

### Point 18: FFT and scalar propagation

**Goal:** the angular-spectrum method for one field component.

| Function | Description |
| --- | --- |
| `fft2(data, inverse)` | 2D FFT in place with `rustfft` |
| `fft_k(n, d)` | Wave numbers of an n-point grid with pixel size d |
| `propagate_scalar(field, pixelsize, wavelength, n, dz)` | Propagates a scalar field by dz in a homogeneous medium |
| binding `propagate_scalar(...)` | Python entry point |

**Done when:** a Gaussian beam broadens as w(z) = w₀√(1 + (z/z\_R)²).

### Point 19: Vector propagation in a homogeneous layer

**Goal:** both polarisations propagated through an anisotropic layer, each Fourier component with its own modes.

| Function | Description |
| --- | --- |
| `diffraction_grid(...)` | Per-pixel 2×2 propagation matrices on the Fourier grid |
| `apply_in_fourier_space(field, grid)` | Applies those matrices to a field |
| `propagate_vector(field, pixelsize, wavelength, eps, dz)` | Vector field through a homogeneous anisotropic layer |
| `propagate_vector_dir(...)` | Same, for a tilted beam direction |
| `normal_incidence_jones(eps, kd)` | Jones matrix at normal incidence, used for local corrections |

**Done when:** a plane wave through a uniaxial slab matches Point 17.

### Point 20: Inhomogeneous layers (split-step)

**Goal:** propagation through layers whose ε varies in x and y.

**Do:** propagate in the layer’s mean medium in Fourier space, then apply a local Jones correction pixel by pixel.

| Function | Description |
| --- | --- |
| `mean_epsilon(eps)` | Average ε of a layer, the reference medium |
| `local_correction(...)` | Per-pixel correction for the difference between local and mean ε |
| `propagate_inhomogeneous(...)` / `_dir(...)` | One inhomogeneous layer, straight or tilted |
| `propagate_stack(...)` | A whole 3D sample, layer by layer |
| bindings `propagate_director`, `propagate_epsilon` | Python entry points from a director or ε array |

**Done when:** a uniform sample gives the same result as Point 19, and a lamellar grating approaches the RCWA result as the grid is refined.

### Point 21: Samples and imaging in Python

**Goal:** a user-facing API around the propagators.

| Function | Description |
| --- | --- |
| `class Sample` | Director or ε on a grid, with `pixelsize`, `dz`, `shape` and `epsilon` |
| `class Imaging` | Wavelengths, polarizer, analyzer and objective settings |
| `Imaging.output(sample)` | Field after the sample for one illumination |
| `Imaging.plane_wave(...)` | Input plane wave in a chosen direction |
| `Imaging.intensity(...)` / `Imaging.image(...)` | Intensity and RGB image behind the analyzer |

**Done when:** a homeotropic sample is dark between crossed polarisers.

### Point 22: Microscope optics

**Goal:** condenser cone and objective aperture, as in a real polarizing microscope.

| Function | Description |
| --- | --- |
| `grid_k(shape, pixelsize, wavelength)` | Wave-vector grid of the field |
| `illumination_directions(na, n)` | Ray directions filling the condenser cone |
| `tilted_wave(...)` | A plane wave in one of those directions |
| `objective(field, na, ...)` | Cuts the field to the objective aperture, with optional defocus |

**Done when:** the image of a small aperture widens as the objective NA drops, as the Airy formula predicts.

### Point 23: Reflection off a mirror

**Goal:** reflection microscopy of a sample on a mirror (for example silver).

| Function | Description |
| --- | --- |
| `mirror_jones(medium, mirror, beta, phi)` | Reflection Jones matrix of the mirror seen from the medium |
| `reflect_at_mirror(...)` | Reflects a field at the mirror in Fourier space |
| `reflect_sample(...)` | Down through the sample, off the mirror, back up |
| bindings `reflect_director`, `reflect_epsilon` | Python entry points |

**Done when:** an empty cell on a perfect mirror returns the input field.

### Point 24: Timing and profiling

**Goal:** know where the time goes before optimising.

**Do:** add `examples/profile.rs`; time each stage with `std::time::Instant`; build with `--release`.

**Done when:** the slowest stage is named, and a fix shows a measured speed-up.

## Part 3: Relaxation, validation and the full microscope (points 25–39)

Part 3 ends with dtmmx covering everything dtmm and dtmm2 do, tested on three operating systems.

### Point 25: Landau–de Gennes Q-tensor relaxation

**Goal:** equilibrium liquid-crystal structures in 3D from a Q-tensor free energy.

**Do:** discretise bulk (A, B, C) and elastic terms on a grid; step with explicit gradient descent, parallel over z slices.

| Function | Description |
| --- | --- |
| `struct QParams` / `QParams::new(a, b, c, xi, h)` | Bulk constants, correlation length and grid spacing |
| `QParams::with_frank(k11, k22, k33)` | Sets the three elastic constants from Frank constants |
| `QParams::frank()` | Frank constants implied by the current parameters |
| `QParams::s_eq()` | Equilibrium scalar order parameter |
| `QParams::max_dt()` | Largest stable time step |
| `relax(q, fixed, p, dt, steps) -> f64` | Relaxes Q with some voxels held fixed; returns the final energy |
| binding `relax_q(...)` | Python entry point |

**Done when:** a uniform start stays uniform, the energy never rises, and a hybrid cell relaxes to the analytic tilt profile.

### Point 26: Surface anchoring and the pillar cell

**Goal:** strong and weak anchoring on arbitrary surfaces, and a first model of an LC cell with micropillars.

| Function | Description |
| --- | --- |
| `struct Anchoring` / `Anchoring::max_dt(p)` | Rapini–Papoular anchoring strength and preferred Q per surface voxel |
| `relax_anchored(...)` | Relaxation with weak anchoring |
| `class PillarCell` | Cell geometry: pillar, wafer, LC and top surface (planar or homeotropic) |
| `PillarCell.pillar_mask()` / `default_director()` / `director_field()` | Voxel mask, starting director and current director |
| `PillarCell.anchoring()` / `extrapolation_length()` | Anchoring setup and the length K/W |
| `PillarCell.relax()` / `epsilon()` | Runs the relaxation; returns ε for the optics |

**Done when:** strong anchoring is the limit of weak anchoring as W grows.

### Point 27: Independent validation

**Goal:** proof that the optics are right, from references that share no code with dtmmx.

**Do:**

1. Write a small RCWA solver in `validation/rcwa.py` for lamellar and polarisation gratings.
2. Write `validation/compare_dtmm.py` to run the same cases in dtmm.
3. Add `tests/test_against_rcwa.py`.

| Function | Description |
| --- | --- |
| `lamellar(...)` | Diffraction efficiencies of a binary grating by RCWA |
| `polarization_grating(...)` | Efficiencies of a liquid-crystal polarisation grating |

**Done when:** dtmmx and RCWA agree within the tolerances written next to each test.

### Point 28: Test suite and documentation baseline

**Goal:** a clean state to build on.

**Do:** organise tests by module (`test_relax.py`, `test_sample.py`, `test_microscope.py`, `test_pillar.py`, `test_anchoring.py`, `test_elastic.py`); write the first README.

**Done when:** `cargo test` and `pytest` pass from a fresh clone.

### Point 29: Fresnel interfaces

**Goal:** whole fields crossing a boundary between two media, each Fourier component with its own Fresnel matrix.

| Function | Description |
| --- | --- |
| `interface_jones(a, b, beta, phi, forward)` | Transmission and reflection Jones matrices of one interface |
| `apply_interface(...)` | Applies them to a field on the Fourier grid |
| binding `interface(...)` | Python entry point |

**Done when:** results match the Fresnel equations for s and p light at all angles below the critical angle.

### Point 30: Cover glasses and multiple passes

**Goal:** a sample between cover glasses, with light bouncing between the surfaces.

**Do:** add `nin`, `nout` and `npass` to `Imaging`; each pass is one round trip.

| Function | Description |
| --- | --- |
| `Imaging.output(sample)` with covers | Enters through the input cover, leaves through the output cover |
| `Imaging.leave(field)` | Takes a field out of the last cover into air |
| `Imaging.reference_epsilon(...)` | Medium in which the field is propagated between steps |

**Done when:** a thin isotropic film shows the Fabry–Pérot fringes as npass grows.

### Point 31: Electric field

**Goal:** the dielectric coupling to an applied field.

| Function | Description |
| --- | --- |
| `QParams::with_field(direction, coupling)` | Adds the field term to the free energy |
| `QParams::freedericksz_coupling(d)` | Coupling at the Fréedericksz threshold of a cell of thickness d |

**Done when:** the threshold voltage matches π·√(K/(ε₀Δε)).

### Point 32: Chirality

**Goal:** cholesteric liquid crystals.

| Function | Description |
| --- | --- |
| `QParams::with_chirality(q0)` | Adds the chiral term with wave number q0 = 2π/p |

**Done when:** a free cell relaxes to the pitch p, and its reflection band sits at λ = n̄·p.

### Point 33: Beams

**Goal:** illumination other than plane waves.

| Function | Description |
| --- | --- |
| `aperture(shape, pixelsize, diameter)` | Round aperture mask with soft edges |
| `gaussian_beam(...)` | Gaussian beam with waist and focus position |
| `focused_beam(...)` | Beam focused by a lens of given NA |

**Done when:** a Gaussian beam’s measured waist matches the input within one pixel.

### Point 34: Generators, host mask and I/O

**Goal:** standard test samples and file exchange with dtmm.

| Function | Description |
| --- | --- |
| `sphere_mask(shape, radius)` | Boolean mask of a sphere; marks the host outside it |
| `nematic_droplet(...)` | Radial or bipolar nematic droplet |
| `cholesteric(...)` / `cholesteric_droplet(...)` | Cholesteric slab and droplet |
| `read_raw(...)` / `read_director(...)` | Reads raw director files in dtmm’s layout |
| `to_dtmmx_order(...)` | Reorders axes into (z, y, x, 3) |
| `save_sample(...)` / `load_sample(...)` | Stores a sample with its metadata in one `.npz` file |

**Done when:** a droplet saved and loaded is identical, and dtmm’s example director reads in correctly.

### Point 35: General media

**Goal:** media with permeability and optical activity.

| Function | Description |
| --- | --- |
| `struct Medium` | ε, μ and the magneto-electric coupling of a medium |
| `Medium::dielectric(eps)` / `magnetic(eps, mu)` / `chiral(n, kappa)` | The three constructors |
| `Medium::berreman(beta, phi)` | Berreman matrix of the general medium |
| `stack_rt_general(...)` | r and t of a stack of general media |
| Python `chiral_medium`, `magnetic_medium`, `stack_rt_general` | Python helpers |

**Done when:** an isotropic chiral slab rotates linear polarisation by the analytic angle.

### Point 36: Second-harmonic generation

**Goal:** SHG from 1D stacks, with all reflections, and SHG images.

| Function | Description |
| --- | --- |
| `struct ShgLayer` / `struct ShgResult` | Layer with χ⁽²⁾; forward and backward SH output |
| `shg_1d(...)` | SH field generated in a stack, solved with the 4×4 method at both frequencies |
| `chi_uniaxial(n, d33, d31, d15)` | χ⁽²⁾ tensor of a uniaxial medium along director n |
| binding `shg_columns(...)` | SHG of many director columns |
| Python `chi2_uniaxial`, `shg_image` | Tensor helper and SHG microscope image |

**Done when:** a single slab matches the analytic Maker-fringe formula.

### Point 37: All condenser directions in one call

**Goal:** a full condenser cone computed in one Rust call, in parallel.

| Function | Description |
| --- | --- |
| `propagate_stack_many(...)` | Propagation for many directions at once |
| `reflect_sample_many(...)` | Reflection for many directions at once |
| binding `output_many(...)` | Python entry point |
| `Imaging.outputs(sample)` | All directions of the condenser cone |

**Done when:** results equal the loop over single directions, and the time drops at least 2×.

### Point 38: FieldViewer

**Goal:** an interactive viewer like dtmm’s.

| Function | Description |
| --- | --- |
| `class FieldViewer` | Holds output fields and viewer settings |
| `FieldViewer.intensity()` / `image()` | Intensity and RGB image for the current settings |
| `FieldViewer.show()` | matplotlib window with sliders for focus, polariser, analyser and aperture |

**Done when:** every slider changes the image and no callback raises.

### Point 39: CI, packaging and examples

**Goal:** the project builds and tests itself on every push.

**Do:**

1. Write `.github/workflows/ci.yml` for Linux, macOS and Windows, with cargo tests and pytest on a built wheel.
2. Add package metadata and optional extras (`viewer`, `test`) to `pyproject.toml`.
3. Add example scripts and the main and core READMEs.

**Done when:** CI is green on all three systems.

## Part 4: Pillar arrays, the port of the material package (points 40–47)

Part 4 moves the `material` package (lcmaterials.py, pillar\_cell.py, conf.py) into dtmmx, with the heavy parts in Rust. Every point is checked against reference data stored from `material` in `tests/data`.

### Point 40: Materials database

**Goal:** liquid crystals and isotropic materials by name, with dispersion.

| Function | Description |
| --- | --- |
| `class RefractiveIndex` | Constant, Cauchy, Sellmeier or tabulated index; `tabulate`, `is_absorbing`, `to_dict`, `from_dict` |
| `as_index(value)` / `read_table(path)` | Builds an index from a number, a dict or a data file |
| `uniaxial_eigenvalues(...)` | Principal ε values of a uniaxial material |
| `class IsotropicMaterial` | `n`, `eps`, `epsv`, `save`, `from_file` |
| `class LCMaterial` | `n_o`, `n_e`, `delta_n`, `delta_eps`, `frank`, `epsv`, `cell_parameters`, `from_object` |
| `add_material_dir`, `find_material_file`, `list_presets` | Where material files are looked for |
| `get_material(name)` / `get_lc(name)` | Loads a preset such as 5CB or silicon |

**Done when:** every preset gives the same indices as `material` at 3 wavelengths.

### Point 41: PillarArray geometry, anchoring and dipole state

**Goal:** square and hexagonal pillar lattices, periodic or open, with one dipole state per pillar.

| Function | Description |
| --- | --- |
| Rust `minimum_image(d, period)` | Shortest periodic distance |
| Rust `nearest_center(...)` / binding `nearest_center` | Index of the nearest pillar for every grid point, in parallel |
| `class Anchoring` / `Anchoring.parse`, `is_planar`, `tilt`, `describe` | Anchoring of one surface |
| `class PillarArray` / `PillarArray.kara2025()` | The array; the preset from Kara et al., Nat. Phys. 2025 |
| `radius`, `spacing`, `n_pillars`, `m_fold`, `has_inplane`, `box` | Geometry; spacing is the gap between pillar walls |
| `pillar_positions()`, `grid()`, `shape`, `neighbor_pairs()` | Pillar centres, grid with pillar mask, nearest-neighbour pairs |
| `set_uniform`, `set_random`, `set_no_defects` | Sets the dipole state |
| `dipole_angle`, `dipole_clock`, `orientation_index`, `defect_positions` | Reads the dipole state; a dipole points from its defect to its pillar |
| clock helpers `wrap`, `clock_to_angle`, `angle_to_clock`, `clock_unit` | 12 o’clock = +y, 3 o’clock = +x |

**Done when:** grids and defect positions equal `material`’s exactly.

### Point 42: The Čopar–Kos Ansatz in Rust

**Goal:** the analytic starting director around pillars and defects.

| Function | Description |
| --- | --- |
| Rust `wrap(a)`, `struct Cluster`, `taper(r, r1, r2)` | Angle wrap, a pillar with its defects, smooth cut-off |
| Rust `phase_at(z, clusters, phi0, r1, r2, mu)` / `phase(points, ...)` | Director angle at one point / many points in parallel |
| binding `ansatz_phase(...)` | Python entry point |
| `aligning_field()` | Aligning field from planar top or bottom surfaces |
| `spiral_charges()` / `default_phi0()` | Spiral charge of each pillar; far-field angle |
| `ansatz_director()` | Ansatz angle on the grid, with the spiral charges |

**Done when:** the Ansatz matches `material` to 1e-10 and runs at least 3× faster.

### Point 43: Fixed-topology relaxation with conjugate gradients

**Goal:** relax the in-plane director while keeping the defects where the Ansatz put them.

| Function | Description |
| --- | --- |
| Rust `struct Grid` / `laplacian`, `degree`, `for_each_edge` | Grid graph with pillars cut out |
| Rust `solve_cg(...)` | Conjugate-gradient solver for the discrete Laplace problem |
| Rust `relax_fixed(...)` → `FixedRelaxation` | Relaxed phase, energy and iteration count |
| binding `relax_fixed_phase(...)` | Python entry point |
| `relax_q(mode="fixed")` / `director_angle()` | Stores the result as the 2D Q tensor; reads angle and order back |

**Done when:** the energy matches `material`, and a 16×16 array relaxes at least 4× faster.

### Point 44: Defects, dipoles and free Landau–de Gennes relaxation

**Goal:** relaxation that lets defects move, and read-out of what came out.

| Function | Description |
| --- | --- |
| Rust `lbfgs::minimize(...)` → `Minimum` | Limited-memory BFGS minimiser |
| Rust `ldg_energy(...)` / `relax_ldg(...)` → `LdgRelaxation` | 2D LdG energy with gradient; free relaxation |
| binding `relax_ldg_q(...)` | Python entry point |
| `relax_q(mode="ldg")` | Free relaxation from the Ansatz start |
| `find_defects()` | Defects as (x, y, charge); skips plaquettes that touch a pillar |
| `measure_dipoles()` | Dipole angle and occupancy from the relaxed field |

**Done when:** energies match `material` to 1e-6, and defects away from walls match exactly.

### Point 45: The elastic-dipole (XY) model

**Goal:** fast dynamics of many dipoles under flows, as in the experiments.

| Function | Description |
| --- | --- |
| Rust `struct XyModel` / `energy_torque(...)` / `relax(...)` | XY energy, torque and overdamped dynamics |
| Rust `struct Rng` / `uniform`, `normal` | Small seeded random generator for reproducible noise |
| bindings `xy_energy_torque`, `xy_relax` | Python entry points |
| `xy_energy_and_torque()` / `xy_relax(flow=...)` | Python methods; flow as a clock hour or per-pillar angles |
| `erase()` | Heat to isotropic and quench: random dipoles |
| `slide_droplet(...)` / `radial_flow(...)` | Flow protocols from the experiments |
| `orientation_histogram()`, `occupancy_fractions()`, `cluster_sizes()` | Statistics of the dipole pattern |

**Done when:** a 40×40 array relaxes at least 30× faster than in `material`, with the same final state.

### Point 46: 3D director and quick images

**Goal:** the full 3D director of the cell and fast images without diffraction.

| Function | Description |
| --- | --- |
| `sample(...)` | In-plane fields on an output grid: mask, azimuth, order |
| `director_3d(...)` | Director on (nz, ny, nx), layer 0 at the wafer |
| `to_frame(...)` / `epsilon_3d(...)` | Optics frame; dielectric tensor of the LC layer with pillars |
| `pom_image(...)` | Quick polarizing-microscope image, top view |
| `column_layers(ix, iy)` / `column_response(ix, iy)` | One pixel column as layers; its exact 4×4 response |
| `periodic_unit()` | Smallest repeating rectangle of a periodic array |
| `summary()`, `plot_lattice()`, `plot_director()` | Text summary and the two standard plots |

**Done when:** the director is a unit vector in LC voxels, and column responses match `material`’s stored values.

### Point 47: Diffractive optics of the pillar cell

**Goal:** reflection microscopy of the pillar cell with full diffraction.

**Do:** add split-step propagation with a chosen reference medium per layer, because the layer mean is a poor reference when pillars fill much of the layer.

| Function | Description |
| --- | --- |
| Rust `propagate_stack_ref(...)` / `propagate_stack_many_ref(...)` | Split-step with a given reference ε per layer |
| Rust `reflect_sample_ref(...)` / `reflect_sample_many_ref(...)` | Same, down to the mirror and back |
| `optics()` → `class PillarOptics` | The array as a sample: `shape`, `dz`, `mirror`, `n_in`, `epsilon` |
| `PillarOptics.reference_epsilon()` | Reference medium per layer: average over the LC voxels |
| `PillarOptics.to_sample_frame(...)` | Propagation frame back to the top view |
| `PillarOptics.view(...)` / `view_intensity(...)` | Colour image and single-wavelength intensity, top view |

**Done when:** far from pillars the image equals the column response, and the full pillar-cell test notebook reports no failures.

## Part 5: Release (point 48)

### Point 48: Validation notebooks and version 0.1.0

**Goal:** dtmmx 0.1.0 published as a GitHub release with ready-built wheels.

**Do:**

1. Write the pillar-cell test notebook (every section of Part 4 checked, with PASS, DIFF or FAIL per check).
2. Make CI tests robust to platform differences: compare free-LdG defects only away from walls, where detection does not depend on one grid step.
3. Add `LICENSE` (MIT, Matija Lakner and Andrej Petelin) and `THIRD-PARTY-NOTICES.md` (dtmm’s MIT licence for the colour tables).
4. Add licence, authors, keywords, classifiers and project URLs to `pyproject.toml` and both `Cargo.toml` files.
5. Write `CHANGELOG.md` with a Known issues list, and update the README install and licence sections.
6. Write `.github/workflows/release.yml`: version check, wheels for Linux, macOS and Windows (Python 3.11–3.13), sdist, tests on the built wheels, GitHub release.
7. Tag `v0.1.0` and push the tag.

| Function | Description |
| --- | --- |
| `dtmmx.__version__` | Installed version, read with `importlib.metadata` |
| test helper `_borderline(a, defects, steps)` | Marks defects within a few grid steps of a pillar wall or box edge |

**Done when:** the Release workflow is green and the release page lists the wheels, the source archive and the changelog notes.

## Progress checklist

Tick each point when its “Done when” check passes.

- [ ] 1 Workspace and small-matrix algebra
- [ ] 2 Dielectric tensor and rotations
- [ ] 3 The Berreman matrix
- [ ] 4 Eigenvalues of a 4×4 matrix
- [ ] 5 Eigenvectors
- [ ] 6 Modes, sorted and normalised
- [ ] 7 Layer transfer matrix
- [ ] 8 Reflection and transmission from a transfer matrix
- [ ] 9 Scattering matrices
- [ ] 10 Stack solver on S-matrices
- [ ] 11 Parallel batches with rayon
- [ ] 12 Checks against known physics
- [ ] 13 First Python binding
- [ ] 14 Dispersion
- [ ] 15 Director fields
- [ ] 16 Colour
- [ ] 17 Extended Jones (2×2) method
- [ ] 18 FFT and scalar propagation
- [ ] 19 Vector propagation in a homogeneous layer
- [ ] 20 Inhomogeneous layers (split-step)
- [ ] 21 Samples and imaging in Python
- [ ] 22 Microscope optics
- [ ] 23 Reflection off a mirror
- [ ] 24 Timing and profiling
- [ ] 25 Landau–de Gennes Q-tensor relaxation
- [ ] 26 Surface anchoring and the pillar cell
- [ ] 27 Independent validation
- [ ] 28 Test suite and documentation baseline
- [ ] 29 Fresnel interfaces
- [ ] 30 Cover glasses and multiple passes
- [ ] 31 Electric field
- [ ] 32 Chirality
- [ ] 33 Beams
- [ ] 34 Generators, host mask and I/O
- [ ] 35 General media
- [ ] 36 Second-harmonic generation
- [ ] 37 All condenser directions in one call
- [ ] 38 FieldViewer
- [ ] 39 CI, packaging and examples
- [ ] 40 Materials database
- [ ] 41 PillarArray geometry, anchoring and dipole state
- [ ] 42 The Čopar–Kos Ansatz in Rust
- [ ] 43 Fixed-topology relaxation with conjugate gradients
- [ ] 44 Defects, dipoles and free LdG relaxation
- [ ] 45 The elastic-dipole (XY) model
- [ ] 46 3D director and quick images
- [ ] 47 Diffractive optics of the pillar cell
- [ ] 48 Validation notebooks and version 0.1.0
