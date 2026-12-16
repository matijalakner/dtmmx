//! Diffraction on a 2D grid: 2D FFT and angular-spectrum propagation (scalar field).

use crate::C;
use ndarray::{Array2, Axis};
use rustfft::FftPlanner;
use std::f64::consts::PI;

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