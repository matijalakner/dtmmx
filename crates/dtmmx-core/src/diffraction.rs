//! Diffraction on a 2D grid: 2D FFT and angular-spectrum propagation (scalar field).

use crate::jones::{layer_jones, modes_2x2};
use crate::stack::inv2;
use crate::{Epsilon, C};
use ndarray::{Array2, Array3, Axis};
use rustfft::FftPlanner;
use std::f64::consts::PI;

/// Default largest beta (= sin of the angle in vacuum) of the plane waves that are kept.
/// Components beyond it are removed: they are evanescent or nearly grazing, contribute
/// nothing a microscope objective collects, and at beta = n their modes are degenerate.
/// Plane waves with β ≥ betamax · n_low are removed, where n_low is the lowest refractive
/// index of the medium they travel in (see `Epsilon::lowest_index`). Relative to the medium,
/// because inside a sample (n ≈ 1.5) waves with 1 < β < n still travel and carry light;
/// what reaches a detector in air (β < 1 or the objective's NA) is decided at the output.
pub const DEFAULT_BETAMAX: f64 = 0.9;

/// In-place 2D FFT of `data` (shape (ny, nx)). The inverse is normalized by 1/(nx·ny),
/// so that `fft2(inverse = true)` exactly undoes `fft2(inverse = false)`.
pub fn fft2(data: &mut Array2<C>, inverse: bool) {
    let (ny, nx) = data.dim();
    let mut planner = FftPlanner::<f64>::new();
    let (fx, fy) = if inverse {
        (planner.plan_fft_inverse(nx), planner.plan_fft_inverse(ny))
    } else {
        (planner.plan_fft_forward(nx), planner.plan_fft_forward(ny))
    };
    // rows: each row is contiguous in memory
    for mut row in data.axis_iter_mut(Axis(0)) {
        fx.process(row.as_slice_mut().expect("rows must be contiguous"));
    }
    // columns: copy each one out, transform, copy back
    let mut col = vec![C::new(0.0, 0.0); ny];
    for mut column in data.axis_iter_mut(Axis(1)) {
        for (c, v) in col.iter_mut().zip(column.iter()) {
            *c = *v;
        }
        fy.process(&mut col);
        for (v, c) in column.iter_mut().zip(&col) {
            *v = *c;
        }
    }
    if inverse {
        let norm = 1.0 / (nx * ny) as f64;
        data.mapv_inplace(|v| v * norm);
    }
}

/// Spatial frequencies k = 2π·f of an FFT grid with `n` points spaced `d`, in FFT order
/// (0, 1, …, n/2 − 1, −n/2, …, −1) · 2π/(n·d) — like numpy's 2π·fftfreq(n, d).
pub fn fft_k(n: usize, d: f64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let m = if i < (n + 1) / 2 { i as f64 } else { i as f64 - n as f64 };
            2.0 * PI * m / (n as f64 * d)
        })
        .collect()
}

/// Propagates a scalar field (shape (ny, nx), grid spacing `pixelsize`) a distance `dz`
/// through a homogeneous medium of index `n`, with the angular-spectrum method.
/// Lengths in the same unit as `wavelength`. Evanescent components decay.
pub fn propagate_scalar(field: &mut Array2<C>, pixelsize: f64, wavelength: f64, n: C, dz: f64) {
    let (ny, nx) = field.dim();
    let k0 = 2.0 * PI / wavelength;
    let kx = fft_k(nx, pixelsize);
    let ky = fft_k(ny, pixelsize);
    fft2(field, false);
    for ((iy, ix), v) in field.indexed_iter_mut() {
        let kt2 = kx[ix] * kx[ix] + ky[iy] * ky[iy];
        let kz = (n * n * (k0 * k0) - kt2).sqrt(); // principal sqrt: Im(kz) ≥ 0 → decays
        *v *= (C::i() * kz * dz).exp();
    }
    fft2(field, true);
}

/// Propagates a vector field E = (Ex, Ey) (shape (2, ny, nx)) a distance `dz` through a
/// homogeneous, possibly anisotropic medium with the 2x2 Jones method, plane wave by plane wave:
/// each Fourier component (kx, ky) is a plane wave with beta = |k⊥|/k0 and azimuth atan2(ky, kx).
/// Reflections are neglected. Returns false if a mode matrix could not be inverted.
pub fn propagate_vector(field: &mut Array3<C>, pixelsize: f64, wavelength: f64, eps: &Epsilon, dz: f64) -> bool {
    propagate_vector_dir(field, pixelsize, wavelength, eps, dz, true, DEFAULT_BETAMAX)
}

/// Like `propagate_vector`, in either direction: `forward = false` propagates the
/// backward-travelling (upward) light from z = dz back to z = 0, using the backward modes.
pub fn propagate_vector_dir(
    field: &mut Array3<C>,
    pixelsize: f64,
    wavelength: f64,
    eps: &Epsilon,
    dz: f64,
    forward: bool,
    betamax: f64,
) -> bool {
    let (_, ny, nx) = field.dim();
    match diffraction_grid(ny, nx, pixelsize, wavelength, eps, dz, forward, betamax) {
        Some(grid) => {
            apply_in_fourier_space(field, &grid);
            true
        }
        None => false,
    }
}

/// The 2x2 Jones matrix of every plane-wave component (row-major, ny·nx entries) for
/// propagation through `dz` of a homogeneous medium. Depends only on the grid, the medium,
/// the wavelength and dz — not on the field — so it can be computed once and reused.
#[allow(clippy::too_many_arguments)]
pub fn diffraction_grid(
    ny: usize,
    nx: usize,
    pixelsize: f64,
    wavelength: f64,
    eps: &Epsilon,
    dz: f64,
    forward: bool,
    betamax: f64,
) -> Option<Vec<[[C; 2]; 2]>> {
    use rayon::prelude::*;
    let kd_sign = if forward { 1.0 } else { -1.0 };
    let k0 = 2.0 * PI / wavelength;
    let kx = fft_k(nx, pixelsize);
    let ky = fft_k(ny, pixelsize);
    let cutoff = betamax * eps.lowest_index();
    (0..ny * nx)
        .into_par_iter()
        .map(|idx| {
            let (iy, ix) = (idx / nx, idx % nx);
            let beta = (kx[ix] * kx[ix] + ky[iy] * ky[iy]).sqrt() / k0;
            if beta >= cutoff {
                return Some([[C::new(0.0, 0.0); 2]; 2]); // removed
            }
            let phi = ky[iy].atan2(kx[ix]);
            let (alpha, e) = modes_2x2(eps, beta, phi, forward);
            let e_inv = inv2(&e)?;
            Some(layer_jones(&alpha, &e, &e_inv, kd_sign * k0 * dz))
        })
        .collect()
}

/// FFT → multiply every component by its matrix from `grid` → inverse FFT.
pub fn apply_in_fourier_space(field: &mut Array3<C>, grid: &[[[C; 2]; 2]]) {
    let (_, _, nx) = field.dim();
    let mut ex = field.index_axis(Axis(0), 0).to_owned();
    let mut ey = field.index_axis(Axis(0), 1).to_owned();
    fft2(&mut ex, false);
    fft2(&mut ey, false);
    for ((iy, ix), a) in ex.indexed_iter_mut() {
        let j = &grid[iy * nx + ix];
        let b = ey[[iy, ix]];
        let a0 = *a;
        *a = j[0][0] * a0 + j[0][1] * b;
        ey[[iy, ix]] = j[1][0] * a0 + j[1][1] * b;
    }
    fft2(&mut ex, true);
    fft2(&mut ey, true);
    field.index_axis_mut(Axis(0), 0).assign(&ex);
    field.index_axis_mut(Axis(0), 1).assign(&ey);
}

/// Jones matrix of a layer at normal incidence, without solving the 4x4 eigenproblem.
/// At beta = 0 the transverse field obeys E'' = −k0²·M·E with the 2x2 matrix
///   M_ij = ε_ij − ε_iz·ε_zj/ε_zz   (i, j ∈ {x, y}),
/// so the layer's Jones matrix is the matrix function exp(i·kd·√M), here evaluated in
/// closed form (Sylvester's formula). The same matrix holds for upward propagation.
pub fn normal_incidence_jones(eps: &Epsilon, kd: f64) -> [[C; 2]; 2] {
    let e = &eps.t;
    let (x, y, z) = (0, 1, 2);
    let m = [
        [e[x][x] - e[x][z] * e[z][x] / e[z][z], e[x][y] - e[x][z] * e[z][y] / e[z][z]],
        [e[y][x] - e[y][z] * e[z][x] / e[z][z], e[y][y] - e[y][z] * e[z][y] / e[z][z]],
    ];
    let i = C::i();
    let f = |l: C| (i * kd * l.sqrt()).exp(); // f(λ) = e^{i·kd·√λ}
    // eigenvalues of M
    let half_tr = (m[0][0] + m[1][1]) * 0.5;
    let disc = ((m[0][0] - m[1][1]) * (m[0][0] - m[1][1]) * 0.25 + m[0][1] * m[1][0]).sqrt();
    let (l1, l2) = (half_tr + disc, half_tr - disc);
    let one = C::new(1.0, 0.0);
    let id = [[one, C::new(0.0, 0.0)], [C::new(0.0, 0.0), one]];
    if (l1 - l2).norm() > 1e-10 * l1.norm().max(1.0) {
        // Sylvester: f(M) = [f(λ1)(M − λ2) − f(λ2)(M − λ1)] / (λ1 − λ2)
        let (f1, f2) = (f(l1), f(l2));
        let mut out = [[C::new(0.0, 0.0); 2]; 2];
        for r in 0..2 {
            for c in 0..2 {
                out[r][c] = (f1 * (m[r][c] - l2 * id[r][c]) - f2 * (m[r][c] - l1 * id[r][c])) / (l1 - l2);
            }
        }
        out
    } else {
        // (nearly) equal eigenvalues: f(M) = f(λ)·I + f'(λ)·(M − λ), f'(λ) = f(λ)·i·kd/(2√λ)
        let l = half_tr;
        let fl = f(l);
        let dfl = fl * i * kd / (l.sqrt() * 2.0);
        let mut out = [[C::new(0.0, 0.0); 2]; 2];
        for r in 0..2 {
            for c in 0..2 {
                out[r][c] = fl * id[r][c] + dfl * (m[r][c] - l * id[r][c]);
            }
        }
        out
    }
}

/// Mean dielectric tensor of a layer: the "effective medium" used for the diffraction steps.
pub fn mean_epsilon(eps: &Array2<Epsilon>) -> Epsilon {
    let mut t = [[C::new(0.0, 0.0); 3]; 3];
    for e in eps.iter() {
        for i in 0..3 {
            for j in 0..3 {
                t[i][j] += e.t[i][j];
            }
        }
    }
    let n = eps.len() as f64;
    for row in t.iter_mut() {
        for v in row.iter_mut() {
            *v /= n;
        }
    }
    Epsilon { t }
}

fn mul2(a: &[[C; 2]; 2], b: &[[C; 2]; 2]) -> [[C; 2]; 2] {
    [
        [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
    ]
}

/// Propagates a vector field (2, ny, nx) through one thin inhomogeneous layer, whose dielectric
/// tensor `eps` (ny, nx) varies from pixel to pixel, with a symmetric split-step:
///   1. half the thickness in the effective (mean) medium, in Fourier space (diffraction),
///   2. a local correction in real space: each pixel's own 2x2 Jones matrix for the full
///      thickness, divided by that of the effective medium (both at the beam direction beta0, phi0),
///   3. the other half in the effective medium.
/// Accurate when the layer is thin compared with the scale on which the field diffracts;
/// a thick layer is split into several thin ones.
#[allow(clippy::too_many_arguments)]
pub fn propagate_inhomogeneous(
    field: &mut Array3<C>,
    pixelsize: f64,
    wavelength: f64,
    eps: &Array2<Epsilon>,
    dz: f64,
    beta0: f64,
    phi0: f64,
) -> bool {
    propagate_inhomogeneous_dir(field, pixelsize, wavelength, eps, dz, beta0, phi0, true, DEFAULT_BETAMAX)
}

/// Like `propagate_inhomogeneous`, in either direction (see `propagate_vector_dir`).
#[allow(clippy::too_many_arguments)]
pub fn propagate_inhomogeneous_dir(
    field: &mut Array3<C>,
    pixelsize: f64,
    wavelength: f64,
    eps: &Array2<Epsilon>,
    dz: f64,
    beta0: f64,
    phi0: f64,
    forward: bool,
    betamax: f64,
) -> bool {
    let eff = mean_epsilon(eps);
    let (_, ny, nx) = field.dim();
    // the two half steps are identical: compute their matrices once
    let Some(half) = diffraction_grid(ny, nx, pixelsize, wavelength, &eff, dz / 2.0, forward, betamax) else {
        return false;
    };
    apply_in_fourier_space(field, &half);
    if !local_correction(field, wavelength, eps, &eff, dz, beta0, phi0, forward) {
        return false;
    }
    apply_in_fourier_space(field, &half);
    true
}

/// Propagates through a stack of inhomogeneous layers (in the given order), reusing the
/// diffraction matrices of the effective medium between layers that share it. The effective
/// medium of every layer is its mean (see `propagate_stack_ref` to choose it).
#[allow(clippy::too_many_arguments)]
pub fn propagate_stack(
    field: &mut Array3<C>,
    pixelsize: f64,
    wavelength: f64,
    layers: &[&Array2<Epsilon>],
    dz: f64,
    beta0: f64,
    phi0: f64,
    forward: bool,
    betamax: f64,
) -> bool {
    let refs: Vec<Epsilon> = layers.iter().map(|e| mean_epsilon(e)).collect();
    propagate_stack_ref(field, pixelsize, wavelength, layers, &refs, dz, beta0, phi0, forward, betamax)
}

/// `propagate_stack` with a chosen reference (effective) medium `refs[k]` for every layer k.
///
/// The split-step is exact for any reference in a laterally uniform layer, but its error in
/// a varying layer grows with the difference between the pixels and the reference. The layer
/// mean is a good choice when the index varies moderately. Next to strongly different
/// inclusions (silicon pillars, n ≈ 4 + 0.04i, in a liquid crystal, n ≈ 1.6), the mean lies
/// far from both, and the medium where the light actually travels (the LC) is the better one.
#[allow(clippy::too_many_arguments)]
pub fn propagate_stack_ref(
    field: &mut Array3<C>,
    pixelsize: f64,
    wavelength: f64,
    layers: &[&Array2<Epsilon>],
    refs: &[Epsilon],
    dz: f64,
    beta0: f64,
    phi0: f64,
    forward: bool,
    betamax: f64,
) -> bool {
    if refs.len() != layers.len() {
        return false;
    }
    let (_, ny, nx) = field.dim();
    // cache: effective medium → its half-step diffraction matrices
    let mut cache: Vec<(Epsilon, Vec<[[C; 2]; 2]>)> = Vec::new();
    for (eps, eff) in layers.iter().zip(refs) {
        let pos = match cache.iter().position(|(e, _)| e == eff) {
            Some(p) => p,
            None => {
                let Some(grid) = diffraction_grid(ny, nx, pixelsize, wavelength, eff, dz / 2.0, forward, betamax) else {
                    return false;
                };
                cache.push((*eff, grid));
                cache.len() - 1
            }
        };
        let half = &cache[pos].1;
        apply_in_fourier_space(field, half);
        if !local_correction(field, wavelength, eps, eff, dz, beta0, phi0, forward) {
            return false;
        }
        apply_in_fourier_space(field, half);
    }
    true
}

/// Like `propagate_stack`, for many fields at once (e.g. the directions of a condenser):
/// the diffraction matrices of each effective medium are computed once and shared, and
/// the fields are propagated in parallel. `beta0[i]`, `phi0[i]` belong to `fields[i]`.
#[allow(clippy::too_many_arguments)]
pub fn propagate_stack_many(
    fields: &mut [Array3<C>],
    pixelsize: f64,
    wavelength: f64,
    layers: &[&Array2<Epsilon>],
    dz: f64,
    beta0: &[f64],
    phi0: &[f64],
    forward: bool,
    betamax: f64,
) -> bool {
    let refs: Vec<Epsilon> = layers.iter().map(|e| mean_epsilon(e)).collect();
    propagate_stack_many_ref(fields, pixelsize, wavelength, layers, &refs, dz, beta0, phi0, forward, betamax)
}

/// `propagate_stack_many` with a chosen reference medium per layer (see `propagate_stack_ref`).
#[allow(clippy::too_many_arguments)]
pub fn propagate_stack_many_ref(
    fields: &mut [Array3<C>],
    pixelsize: f64,
    wavelength: f64,
    layers: &[&Array2<Epsilon>],
    refs: &[Epsilon],
    dz: f64,
    beta0: &[f64],
    phi0: &[f64],
    forward: bool,
    betamax: f64,
) -> bool {
    use rayon::prelude::*;
    if refs.len() != layers.len() {
        return false;
    }
    let Some(first) = fields.first() else { return true };
    let (_, ny, nx) = first.dim();
    // one entry per DIFFERENT effective medium; `which[layer]` says which entry it uses
    let mut grids: Vec<(Epsilon, Vec<[[C; 2]; 2]>)> = Vec::new();
    let mut which = Vec::with_capacity(layers.len());
    for eff in refs {
        let pos = match grids.iter().position(|(e, _)| e == eff) {
            Some(p) => p,
            None => {
                let Some(g) = diffraction_grid(ny, nx, pixelsize, wavelength, eff, dz / 2.0, forward, betamax) else {
                    return false;
                };
                grids.push((*eff, g));
                grids.len() - 1
            }
        };
        which.push(pos);
    }
    fields
        .par_iter_mut()
        .enumerate()
        .map(|(i, field)| {
            for (eps, &w) in layers.iter().zip(&which) {
                let (eff, half) = (&grids[w].0, &grids[w].1);
                apply_in_fourier_space(field, half);
                if !local_correction(field, wavelength, eps, eff, dz, beta0[i], phi0[i], forward) {
                    return false;
                }
                apply_in_fourier_space(field, half);
            }
            true
        })
        .collect::<Vec<bool>>()
        .into_iter()
        .all(|ok| ok)
}

/// Real-space step of the split-step method: every pixel gets J_pixel · J_eff⁻¹.
#[allow(clippy::too_many_arguments)]
pub fn local_correction(
    field: &mut Array3<C>,
    wavelength: f64,
    eps: &Array2<Epsilon>,
    eff: &Epsilon,
    dz: f64,
    beta0: f64,
    phi0: f64,
    forward: bool,
) -> bool {
    use rayon::prelude::*;
    let kd = 2.0 * PI / wavelength * dz * if forward { 1.0 } else { -1.0 };
    // Jones matrix of one medium at the beam direction; closed form at normal incidence
    let jones = |e: &Epsilon| -> Option<[[C; 2]; 2]> {
        if beta0 == 0.0 {
            Some(normal_incidence_jones(e, kd.abs()))
        } else {
            let (a, m) = modes_2x2(e, beta0, phi0, forward);
            Some(layer_jones(&a, &m, &inv2(&m)?, kd))
        }
    };
    let Some(j_eff_inv) = jones(eff).and_then(|j| inv2(&j)) else {
        return false;
    };
    let corrections: Vec<Option<[[C; 2]; 2]>> = eps
        .as_slice()
        .expect("eps must be contiguous")
        .par_iter()
        .map(|e| Some(mul2(&jones(e)?, &j_eff_inv)))
        .collect();
    let (_, _, nx) = field.dim();
    for (idx, c) in corrections.into_iter().enumerate() {
        let Some(c) = c else { return false };
        let (iy, ix) = (idx / nx, idx % nx);
        let (a, b) = (field[[0, iy, ix]], field[[1, iy, ix]]);
        field[[0, iy, ix]] = c[0][0] * a + c[0][1] * b;
        field[[1, iy, ix]] = c[1][0] * a + c[1][1] * b;
    }
    true
}

#[cfg(test)]
mod speed_tests {
    use super::*;
    use crate::director::director_to_epsilon;

    #[test]
    fn normal_incidence_jones_matches_eigensystem() {
        let (no, ne) = (C::new(1.5, 0.01), C::new(1.7, 0.0));
        let kd = 2.0 * PI / 550.0 * 1234.0;
        let cases = [
            director_to_epsilon([0.3, 0.8, 0.5], no, ne),     // tilted
            director_to_epsilon([1.0, 0.0, 0.0], no, ne),     // planar
            director_to_epsilon([0.0, 0.0, 1.0], no, ne),     // homeotropic: equal eigenvalues
            Epsilon::isotropic(1.5),                          // isotropic: equal eigenvalues
        ];
        for eps in &cases {
            let fast = normal_incidence_jones(eps, kd);
            let (a, e) = modes_2x2(eps, 0.0, 0.0, true);
            let slow = layer_jones(&a, &e, &inv2(&e).unwrap(), kd);
            for r in 0..2 {
                for c in 0..2 {
                    assert!((fast[r][c] - slow[r][c]).norm() < 1e-10, "{:?} vs {:?}", fast, slow);
                }
            }
        }
    }
}

#[cfg(test)]
mod inhomogeneous_tests {
    use super::*;
    use crate::director::director_to_epsilon;
    use crate::ZERO;

    #[test]
    fn any_reference_is_exact_in_a_uniform_layer() {
        // a laterally uniform birefringent layer: the split-step must give the same field for
        // the true medium as reference and for a quite different one (here n = 3)
        let (n, d, wl, dz) = (8, 100.0, 550.0, 700.0);
        let lc = Epsilon::from_principal([C::new(2.34, 0.0), C::new(2.34, 0.0), C::new(2.92, 0.01)], 0.0, 1.0, 0.4);
        let layer = Array2::from_elem((n, n), lc);
        let layers = [&layer, &layer];
        let start = Array3::from_shape_fn((2, n, n), |(k, _, _)| C::new(if k == 0 { 1.0 } else { 0.3 }, 0.0));
        let mut a = start.clone();
        assert!(propagate_stack(&mut a, d, wl, &layers, dz, 0.0, 0.0, true, DEFAULT_BETAMAX));
        let mut b = start.clone();
        let other = [Epsilon::isotropic(3.0), Epsilon::isotropic(3.0)];
        assert!(propagate_stack_ref(&mut b, d, wl, &layers, &other, dz, 0.0, 0.0, true, DEFAULT_BETAMAX));
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).norm() < 1e-12);
        }
        // and the many-field version agrees with the single one
        let mut c = vec![start.clone()];
        assert!(propagate_stack_many_ref(&mut c, d, wl, &layers, &other, dz, &[0.0], &[0.0], true, DEFAULT_BETAMAX));
        assert!(c[0].iter().zip(b.iter()).all(|(x, y)| (x - y).norm() < 1e-12));
    }

    #[test]
    fn many_fields_at_once_equal_one_by_one() {
        let (n, d, wl, dz) = (16, 100.0, 550.0, 500.0);
        // two different layers: a tilted director in a stripe, and a uniform one
        let lc = |t: f64| Epsilon::from_principal([C::new(2.25, 0.0), C::new(2.25, 0.0), C::new(2.89, 0.0)], 0.0, t, 0.3);
        let a = Array2::from_shape_fn((n, n), |(_, j)| if j < n / 2 { lc(0.2) } else { lc(1.2) });
        let b = Array2::from_elem((n, n), lc(0.7));
        let layers = [&a, &b, &a];
        let (betas, phis) = ([0.0, 0.1, 0.15], [0.0, 0.5, 2.0]);
        let make = |s: usize| Array3::from_shape_fn((2, n, n), |(k, i, j)| C::new(((i + 2 * j + k + s) as f64).sin(), 0.3 * k as f64));
        let mut many: Vec<Array3<C>> = (0..3).map(make).collect();
        assert!(propagate_stack_many(&mut many, d, wl, &layers, dz, &betas, &phis, true, DEFAULT_BETAMAX));
        for i in 0..3 {
            let mut one = make(i);
            assert!(propagate_stack(&mut one, d, wl, &layers, dz, betas[i], phis[i], true, DEFAULT_BETAMAX));
            for (x, y) in one.iter().zip(many[i].iter()) {
                assert!((x - y).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn homogeneous_layer_equals_plain_propagation() {
        let (n, d, wl, dz) = (32, 100.0, 500.0, 2000.0);
        let eps1 = Epsilon::from_principal([C::new(2.25, 0.0), C::new(2.25, 0.0), C::new(2.89, 0.0)], 0.0, 0.7, 0.2);
        let eps = Array2::from_elem((n, n), eps1);
        let c = n as f64 / 2.0;
        let start = Array3::from_shape_fn((2, n, n), |(k, i, j)| {
            let r2 = ((j as f64 - c).powi(2) + (i as f64 - c).powi(2)) * d * d;
            if k == 0 { C::new((-r2 / 1.0e6).exp(), 0.0) } else { ZERO }
        });
        let (mut a, mut b) = (start.clone(), start);
        assert!(propagate_inhomogeneous(&mut a, d, wl, &eps, dz, 0.0, 0.0));
        assert!(propagate_vector(&mut b, d, wl, &eps1, dz));
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).norm() < 1e-10);
        }
    }

    #[test]
    fn polarization_grating_sends_circular_light_into_one_order() {
        // Pancharatnam–Berry grating: in-plane director rotating along x, φ(x) = πx/Λ,
        // half-wave retardation. Circularly polarized light goes (almost) entirely into
        // one first diffraction order, with opposite handedness.
        let (nx, ny, d, wl) = (200, 4, 100.0, 550.0); // Λ = 20 µm = 200 pixels
        let (no, ne) = (C::new(1.5, 0.0), C::new(1.6, 0.0));
        let thickness = wl / (2.0 * 0.1); // Δn·d = λ/2
        let eps = Array2::from_shape_fn((ny, nx), |(_, j)| {
            let phi = PI * j as f64 / nx as f64; // director turns by π over one period
            director_to_epsilon([phi.cos(), phi.sin(), 0.0], no, ne)
        });
        let s = 1.0 / 2f64.sqrt();
        let mut f = Array3::from_shape_fn((2, ny, nx), |(k, _, _)| if k == 0 { C::new(s, 0.0) } else { C::new(0.0, s) });
        let steps = 10;
        for _ in 0..steps {
            assert!(propagate_inhomogeneous(&mut f, d, wl, &eps, thickness / steps as f64, 0.0, 0.0));
        }
        // power per diffraction order: FFT along x
        let mut ex = f.index_axis(Axis(0), 0).to_owned();
        let mut ey = f.index_axis(Axis(0), 1).to_owned();
        fft2(&mut ex, false);
        fft2(&mut ey, false);
        let order = |m: usize| ex[[0, m]].norm_sqr() + ey[[0, m]].norm_sqr();
        let total: f64 = (0..nx).map(order).sum();
        let (p_plus, p_zero, p_minus) = (order(1) / total, order(0) / total, order(nx - 1) / total);
        println!("orders: -1: {:.4}, 0: {:.4}, +1: {:.4}", p_minus, p_zero, p_plus);
        assert!(p_plus.max(p_minus) > 0.99);
    }

    #[test]
    fn splitting_converges_at_second_order() {
        // a thick layer with a director that varies along x: splitting it into more thin
        // layers must converge, the error dropping ~4× each time the step is halved
        let (nx, ny, d, wl) = (128, 2, 100.0, 550.0);
        let (no, ne) = (C::new(1.5, 0.0), C::new(1.7, 0.0));
        let eps = Array2::from_shape_fn((ny, nx), |(_, j)| {
            let theta = 0.6 * (2.0 * PI * j as f64 / nx as f64).sin(); // tilt varies along x
            director_to_epsilon([theta.sin(), 0.0, theta.cos()], no, ne)
        });
        let start = Array3::from_shape_fn((2, ny, nx), |(k, _, _)| if k == 0 { C::new(1.0, 0.0) } else { ZERO });
        let thickness = 8000.0;
        let run = |steps: usize| {
            let mut f = start.clone();
            for _ in 0..steps {
                assert!(propagate_inhomogeneous(&mut f, d, wl, &eps, thickness / steps as f64, 0.0, 0.0));
            }
            f
        };
        let reference = run(256);
        let err = |steps: usize| {
            let f = run(steps);
            f.iter().zip(reference.iter()).map(|(a, b)| (a - b).norm_sqr()).sum::<f64>().sqrt()
        };
        let (e8, e16, e32) = (err(8), err(16), err(32));
        println!("errors: 8 steps {:.2e}, 16 steps {:.2e}, 32 steps {:.2e}", e8, e16, e32);
        assert!(e8 / e16 > 3.0 && e16 / e32 > 3.0);
    }
}

#[cfg(test)]
mod vector_tests {
    use super::*;
    use crate::jones::jones_many;
    use crate::stack::Layer;

    fn uniaxial(theta: f64, phi: f64) -> Epsilon {
        Epsilon::from_principal([C::new(2.25, 0.0), C::new(2.25, 0.0), C::new(2.89, 0.0)], 0.0, theta, phi)
    }

    #[test]
    fn plane_wave_matches_1d_jones() {
        let (n, d, wl, dz) = (32, 100.0, 500.0, 4000.0);
        let (kx, ky) = (fft_k(n, d)[3], fft_k(n, d)[n - 2]);
        let k0 = 2.0 * PI / wl;
        let (beta, phi) = ((kx * kx + ky * ky).sqrt() / k0, ky.atan2(kx));
        let eps = uniaxial(0.8, 0.3);
        let (a, b) = (C::new(0.6, 0.0), C::new(0.0, 0.8)); // some polarization
        let mut f = Array3::from_shape_fn((2, n, n), |(c, i, j)| {
            let w = (C::i() * (kx * j as f64 * d + ky * i as f64 * d)).exp();
            if c == 0 { a * w } else { b * w }
        });
        let start = f.clone();
        assert!(propagate_vector(&mut f, d, wl, &eps, dz));
        let jm = jones_many(&[Layer { eps, thickness: dz }], &[wl], beta, phi)[0].unwrap();
        for i in 0..n {
            for j in 0..n {
                let (sa, sb) = (start[[0, i, j]], start[[1, i, j]]);
                assert!((f[[0, i, j]] - (jm[0][0] * sa + jm[0][1] * sb)).norm() < 1e-9);
                assert!((f[[1, i, j]] - (jm[1][0] * sa + jm[1][1] * sb)).norm() < 1e-9);
            }
        }
    }

    #[test]
    fn isotropic_medium_equals_scalar_propagation() {
        let (n, d, wl, dz) = (64, 100.0, 500.0, 5000.0);
        let c = n as f64 / 2.0;
        let g = Array2::from_shape_fn((n, n), |(i, j)| {
            let (x, y) = ((j as f64 - c) * d, (i as f64 - c) * d);
            C::new((-(x * x + y * y) / 1.0e6).exp(), 0.0)
        });
        let mut f = Array3::from_shape_fn((2, n, n), |(k, i, j)| if k == 0 { g[[i, j]] } else { crate::ZERO });
        // keep every plane wave (no betamax cutoff), as propagate_scalar does
        assert!(propagate_vector_dir(&mut f, d, wl, &Epsilon::isotropic(1.5), dz, true, f64::INFINITY));
        let mut s = g.clone();
        propagate_scalar(&mut s, d, wl, C::new(1.5, 0.0), dz);
        for i in 0..n {
            for j in 0..n {
                assert!((f[[0, i, j]] - s[[i, j]]).norm() < 1e-9);
            }
        }
        // note: at oblique angles p/s mixing gives a tiny Ey; for an x-polarized
        // Gaussian of this width it is negligible but not zero, so it is not checked here
    }

    #[test]
    fn birefringent_walk_off() {
        // optic axis in the xz plane at 45°: the x-polarized (extraordinary) beam walks off
        // sideways by dz·tan ρ, the y-polarized (ordinary) beam goes straight
        let (n, d, wl, dz) = (256, 100.0, 500.0, 20_000.0);
        let eps = uniaxial(PI / 4.0, 0.0);
        let c = n as f64 / 2.0;
        let gauss = |i: usize, j: usize| {
            let (x, y) = ((j as f64 - c) * d, (i as f64 - c) * d);
            C::new((-(x * x + y * y) / (5000.0f64).powi(2)).exp(), 0.0)
        };
        let centroid = |f: &Array3<C>, comp: usize| {
            let (mut m, mut p) = (0.0, 0.0);
            for i in 0..n {
                for j in 0..n {
                    let w = f[[comp, i, j]].norm_sqr();
                    m += (j as f64 - c) * d * w;
                    p += w;
                }
            }
            m / p
        };
        let mut fe = Array3::from_shape_fn((2, n, n), |(k, i, j)| if k == 0 { gauss(i, j) } else { crate::ZERO });
        let mut fo = Array3::from_shape_fn((2, n, n), |(k, i, j)| if k == 1 { gauss(i, j) } else { crate::ZERO });
        assert!(propagate_vector(&mut fe, d, wl, &eps, dz));
        assert!(propagate_vector(&mut fo, d, wl, &eps, dz));
        let (no2, ne2) = (2.25, 2.89);
        let tan_rho = (ne2 - no2) / (ne2 + no2); // walk-off angle for an optic axis at 45°
        let (shift_e, shift_o) = (centroid(&fe, 0), centroid(&fo, 1));
        println!("e shift {:.1} nm, o shift {:.1} nm, expected |e shift| {:.1} nm", shift_e, shift_o, dz * tan_rho);
        assert!((shift_e.abs() / (dz * tan_rho) - 1.0).abs() < 0.02);
        assert!(shift_o.abs() < 1.0);
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_roundtrip() {
        let mut a = Array2::from_shape_fn((6, 8), |(i, j)| C::new(i as f64 * 0.3 - j as f64, (i * j) as f64 * 0.1));
        let b = a.clone();
        fft2(&mut a, false);
        fft2(&mut a, true);
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).norm() < 1e-12);
        }
    }

    #[test]
    fn fft_of_plane_wave_is_a_single_peak() {
        // exp(i·kx·x) with kx on the grid → all power in one frequency bin
        let (n, d) = (16, 0.5);
        let kx = fft_k(n, d);
        let mut a = Array2::from_shape_fn((4, n), |(_, j)| (C::i() * kx[3] * (j as f64 * d)).exp());
        fft2(&mut a, false);
        let peak = a[[0, 3]].norm();
        let rest: f64 = a.iter().map(|v| v.norm()).sum::<f64>() - peak;
        assert!((peak - (4 * n) as f64).abs() < 1e-9 && rest < 1e-9);
    }

    #[test]
    fn tilted_plane_wave_only_gets_a_phase() {
        let (nx, ny, d, wl, n) = (32, 32, 100.0, 500.0, 1.5);
        let kx = fft_k(nx, d)[2];
        let mut f = Array2::from_shape_fn((ny, nx), |(_, j)| (C::i() * kx * (j as f64 * d)).exp());
        let start = f.clone();
        let dz = 3000.0;
        propagate_scalar(&mut f, d, wl, C::new(n, 0.0), dz);
        let k0 = 2.0 * PI / wl;
        let kz = ((n * k0).powi(2) - kx * kx).sqrt();
        let phase = (C::i() * kz * dz).exp();
        for (a, b) in f.iter().zip(start.iter()) {
            assert!((a - b * phase).norm() < 1e-10);
        }
    }

    #[test]
    fn gaussian_beam_spreads_as_predicted() {
        // waist w0 = 2 µm in glass; after 3 Rayleigh lengths: w = w0·√(1 + 9) = w0·√10
        let (n_grid, d, wl, n) = (256, 100.0, 500.0, 1.5);
        let w0 = 2000.0;
        let z_r = PI * w0 * w0 * n / wl;
        let c = n_grid as f64 / 2.0;
        let mut f = Array2::from_shape_fn((n_grid, n_grid), |(i, j)| {
            let (x, y) = ((j as f64 - c) * d, (i as f64 - c) * d);
            C::new((-(x * x + y * y) / (w0 * w0)).exp(), 0.0)
        });
        let power = |f: &Array2<C>| f.iter().map(|v| v.norm_sqr()).sum::<f64>();
        let width = |f: &Array2<C>| {
            // second moment in x: <x²> = w²/4 for intensity ∝ exp(−2r²/w²)
            let mut m = 0.0;
            for ((_, j), v) in f.indexed_iter() {
                let x = (j as f64 - c) * d;
                m += x * x * v.norm_sqr();
            }
            2.0 * (m / power(f)).sqrt()
        };
        let p0 = power(&f);
        propagate_scalar(&mut f, d, wl, C::new(n, 0.0), 3.0 * z_r);
        let expected = w0 * 10f64.sqrt();
        println!("width {:.1} nm, expected {:.1} nm", width(&f), expected);
        assert!((width(&f) / expected - 1.0).abs() < 0.01);
        assert!((power(&f) / p0 - 1.0).abs() < 1e-10); // nothing lost: all components propagate
    }
}
