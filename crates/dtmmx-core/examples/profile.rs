use dtmmx_core::diffraction::*;
use dtmmx_core::director::director_to_epsilon;
use dtmmx_core::C;
use ndarray::{Array2, Array3, Axis};
use std::time::Instant;

fn main() {
    let (n, d, wl) = (356, 100.0, 550.0);
    let (no, ne) = (C::new(1.5, 0.0), C::new(1.6, 0.0));
    let c = n as f64 / 2.0;
    let eps = Array2::from_shape_fn((n, n), |(i, j)| {
        let phi = ((i as f64 - c) + 0.5).atan2((j as f64 - c) + 0.5);
        director_to_epsilon([phi.cos(), phi.sin(), 0.0], no, ne)
    });
    let mut f = Array3::from_elem((2, n, n), C::new(1.0, 0.0));

    let t = Instant::now();
    for _ in 0..20 {
        let mut a = f.index_axis(Axis(0), 0).to_owned();
        fft2(&mut a, false);
    }
    println!("one 256² FFT:                 {:>7.2} ms", t.elapsed().as_secs_f64() * 1e3 / 20.0);

    let eff = mean_epsilon(&eps);
    let t = Instant::now();
    propagate_vector(&mut f, d, wl, &eff, 137.5);
    println!("propagate_vector (half step): {:>7.2} ms", t.elapsed().as_secs_f64() * 1e3);

    let t = Instant::now();
    propagate_inhomogeneous(&mut f, d, wl, &eps, 275.0, 0.0, 0.0);
    println!("propagate_inhomogeneous:      {:>7.2} ms", t.elapsed().as_secs_f64() * 1e3);
}