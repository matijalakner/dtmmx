//! Diffraction on a 2D grid: 2D FFT and angular-spectrum propagation (scalar field).

use rustfft::FftPlanner;
use std::f64::consts::PI;
use crate::jones::{forward_modes, layer_jones};
use crate::stack::inv2;
use crate::{Epsilon, C};
use ndarray::{Array2, Array3, Axis};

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
        let kt2 = kx[ix]*kx[ix] + ky[iy]*ky[iy];
        let kz = (n*n * (k0*k0) - kt2).sqrt();
        *v *= (C::i() * kz * dz).exp();
    }
    fft2(field, true)
}

/// Propagates a vector field E = (Ex, Ey) (shape (2, ny, nx)) a distance `dz` through a
/// homogeneous, possibly anisotropic medium with the 2x2 Jones method, plane wave by plane wave:
/// each Fourier component (kx, ky) is a plane wave with beta = |k⊥|/k0 and azimuth atan2(ky, kx).
/// Reflections are neglected. Returns false if a mode matrix could not be inverted.
pub fn propagate_vector(field: &mut Array3<C>, pixelsize: f64, wavelength: f64, eps: &Epsilon, dz: f64) -> bool {
    use rayon::prelude::*;
    let (_, ny, nx) = field.dim();
    let k0 = 2.0 * PI / wavelength;
    let kx = fft_k(nx, pixelsize);
    let ky = fft_k(ny, pixelsize);

    // 1. into plane waves
    let mut ex = field.index_axis(Axis(0), 0).to_owned();
    let mut ey = field.index_axis(Axis(0), 1).to_owned();
    fft2(&mut ex, false);
    fft2(&mut ey, false);

    // 2. one 2x2 Jones matrix per Fourier component, computed in parallel over rows
    let rows: Vec<Option<Vec<[[C; 2]; 2]>>> = (0..ny)
        .into_par_iter()
        .map(|iy| {
            (0..nx)
                .map(|ix| {
                    let beta = (kx[ix] * kx[ix] + ky[iy] * ky[iy]).sqrt() / k0;
                    let phi = ky[iy].atan2(kx[ix]);
                    let (alpha, e) = forward_modes(eps, beta, phi);
                    let e_inv = inv2(&e)?;
                    Some(layer_jones(&alpha, &e, &e_inv, k0 * dz))
                })
                .collect()
        })
        .collect();

    // 3. apply them: (Ex, Ey) → J · (Ex, Ey) for every component
    for (iy, row) in rows.into_iter().enumerate() {
        let row = match row {
            Some(r) => r,
            None => return false,
        };
        for (ix, j) in row.into_iter().enumerate() {
            let (a, b) = (ex[[iy, ix]], ey[[iy, ix]]);
            ex[[iy, ix]] = j[0][0] * a + j[0][1] * b;
            ey[[iy, ix]] = j[1][0] * a + j[1][1] * b;
        }
    }

    // 4. back to an image
    fft2(&mut ex, true);
    fft2(&mut ey, true);
    field.index_axis_mut(Axis(0), 0).assign(&ex);
    field.index_axis_mut(Axis(0), 1).assign(&ey);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_roundtrip() {
        let mut a = Array2::from_shape_fn((6, 8), |(i, j)| {
            C::new(i as f64 * 0.3 - j as f64, (i * j) as f64 * 0.1)
        });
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

#[cfg(test)]
mod vector_tests {
    use super::*;
    use crate::jones::jones_many;
    use crate::stack::Layer;
    use crate::ZERO;

    fn uniaxial(theta: f64, phi: f64) -> Epsilon {
        Epsilon::from_principal([C::new(2.25, 0.0), C::new(2.25, 0.0), C::new(2.89, 0.0)], 0.0, theta, phi)
    }

    #[test]
    fn plane_wave_matches_1d_jones() {
        // a single plane wave on the grid must behave exactly like the 1D Jones solver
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
        // x-polarized Gaussian through isotropic glass: Ex must behave like a scalar field
        let (n, d, wl, dz) = (64, 100.0, 500.0, 5000.0);
        let c = n as f64 / 2.0;
        let g = Array2::from_shape_fn((n, n), |(i, j)| {
            let (x, y) = ((j as f64 - c) * d, (i as f64 - c) * d);
            C::new((-(x * x + y * y) / 1.0e6).exp(), 0.0) // exp(-r²/(1 µm)²), lengths in nm
        });

        // vector propagation of (g, 0)
        let mut f = Array3::from_shape_fn((2, n, n), |(k, i, j)| if k == 0 { g[[i, j]] } else { ZERO });
        assert!(propagate_vector(&mut f, d, wl, &Epsilon::isotropic(1.5), dz));

        // scalar propagation of g
        let mut s = g.clone();
        propagate_scalar(&mut s, d, wl, C::new(1.5, 0.0), dz);

        for i in 0..n {
            for j in 0..n {
                assert!((f[[0, i, j]] - s[[i, j]]).norm() < 1e-9);
            }
        }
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
        // <x> = Σ x·|E|² / Σ |E|² for one field component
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

        let mut fe = Array3::from_shape_fn((2, n, n), |(k, i, j)| if k == 0 { gauss(i, j) } else { ZERO });
        let mut fo = Array3::from_shape_fn((2, n, n), |(k, i, j)| if k == 1 { gauss(i, j) } else { ZERO });
        assert!(propagate_vector(&mut fe, d, wl, &eps, dz));
        assert!(propagate_vector(&mut fo, d, wl, &eps, dz));

        let (no2, ne2) = (2.25, 2.89);
        let tan_rho = (ne2 - no2) / (ne2 + no2); // walk-off angle for an optic axis at 45°
        let (shift_e, shift_o) = (centroid(&fe, 0), centroid(&fo, 1));
        println!("e shift {:.1} nm, o shift {:.1} nm, expected |e shift| {:.1} nm",
                 shift_e, shift_o, dz * tan_rho);
        assert!((shift_e.abs() / (dz * tan_rho) - 1.0).abs() < 0.02);
        assert!(shift_o.abs() < 1.0);
    }
}