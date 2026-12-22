//! 2x2 (extended Jones) method: forward-propagating waves only, no reflections.

use crate::modes::eigensystem;
use crate::stack::{inv2, Layer, Mat2};
use crate::{Epsilon, C, ONE, ZERO};

fn mul(a: &Mat2, b: &Mat2) -> Mat2 {
    let mut o = [[ZERO; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                o[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    o
}

/// Forward modes of a medium, described by their transverse E field:
/// kz of the two forward modes, and the 2x2 matrix whose columns are (Ex, Ey) of each mode.
pub fn forward_modes(eps: &Epsilon, beta: f64, phi: f64) -> ([C; 2], Mat2) {
    let (alpha, f) = eigensystem(eps, beta, phi);
    // forward modes are columns 0 (p+) and 2 (s+); Ex is row 0, Ey is row 2
    let e = [[f[0][0], f[0][2]], [f[2][0], f[2][2]]];
    ([alpha[0], alpha[2]], e)
}

/// The forward (`forward = true`) or backward modes of a medium, described by their
/// transverse E field: their kz, and the 2x2 matrix whose columns are (Ex, Ey) of each mode.
pub fn modes_2x2(eps: &Epsilon, beta: f64, phi: f64, forward: bool) -> ([C; 2], Mat2) {
    let (alpha, f) = eigensystem(eps, beta, phi);
    let (a, b) = if forward { (0, 2) } else { (1, 3) }; // (p, s) columns of F
    ([alpha[a], alpha[b]], [[f[0][a], f[0][b]], [f[2][a], f[2][b]]])
}

/// Jones matrix of one layer: E · diag(e^{iα·kd}) · E⁻¹, acting on (Ex, Ey).
pub fn layer_jones(alpha: &[C; 2], e: &Mat2, e_inv: &Mat2, kd: f64) -> Mat2 {
    let mut ep = *e;
    for j in 0..2 {
        let phase = (C::i() * alpha[j] * kd).exp();
        for i in 0..2 {
            ep[i][j] *= phase;
        }
    }
    mul(&ep, e_inv)
}

/// Jones matrices (acting on Ex, Ey) of a stack for many wavelengths, in parallel.
/// Reflections are neglected; modes are computed once.
pub fn jones_many(layers: &[Layer], wavelengths: &[f64], beta: f64, phi: f64) -> Vec<Option<Mat2>> {
    use rayon::prelude::*;
    let mut modes = Vec::with_capacity(layers.len());
    for layer in layers {
        let (alpha, e) = forward_modes(&layer.eps, beta, phi);
        match inv2(&e) {
            Some(e_inv) => modes.push((alpha, e, e_inv, layer.thickness)),
            None => return vec![None; wavelengths.len()],
        }
    }
    wavelengths
        .par_iter()
        .map(|&w| {
            let k0 = 2.0 * std::f64::consts::PI / w;
            let mut j = [[ONE, ZERO], [ZERO, ONE]];
            for (alpha, e, e_inv, d) in &modes {
                j = mul(&layer_jones(alpha, e, e_inv, k0 * d), &j); // later layers on the left
            }
            Some(j)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::director::director_layers;
    use ndarray::Array2;

    #[test]
    fn retarder_between_crossed_polarizers() {
        // planar layer, optic axis at angle psi to x: T_crossed = sin²(2ψ)·sin²(π·Δn·d/λ)
        let (no, ne) = (C::new(1.5, 0.0), C::new(1.6, 0.0));
        let (psi, d) = (0.3_f64, 2000.0);
        let mut dir = Array2::<f64>::zeros((1, 3));
        dir[[0, 0]] = psi.cos();
        dir[[0, 1]] = psi.sin();
        let layers = director_layers(dir.view(), no, ne, d);
        let wl = [450.0, 550.0, 650.0];
        let res = jones_many(&layers, &wl, 0.0, 0.0);
        for (k, &w) in wl.iter().enumerate() {
            let j = res[k].unwrap();
            let expected = (2.0 * psi).sin().powi(2) * (std::f64::consts::PI * 0.1 * d / w).sin().powi(2);
            assert!((j[1][0].norm_sqr() - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn twisted_nematic_matches_gooch_tarry() {
        // no reflections, so the comparison with Gooch–Tarry is limited only by the layer count
        let (no, ne) = (C::new(1.5, 0.0), C::new(1.6, 0.0));
        let (d, nz) = (5000.0, 400);
        let mut dir = Array2::<f64>::zeros((nz, 3));
        for k in 0..nz {
            let phi = (k as f64 + 0.5) / nz as f64 * std::f64::consts::FRAC_PI_2;
            dir[[k, 0]] = phi.cos();
            dir[[k, 1]] = phi.sin();
        }
        let layers = director_layers(dir.view(), no, ne, d / nz as f64);
        let wl: Vec<f64> = (0..9).map(|k| 400.0 + 50.0 * k as f64).collect();
        let res = jones_many(&layers, &wl, 0.0, 0.0);
        for (k, &w) in wl.iter().enumerate() {
            let j = res[k].unwrap();
            let u = 2.0 * d * 0.1 / w;
            let gt = (std::f64::consts::FRAC_PI_2 * (1.0 + u * u).sqrt()).sin().powi(2) / (1.0 + u * u);
            println!("{} nm: jones {:.6}, Gooch-Tarry {:.6}", w, j[0][0].norm_sqr(), gt);
            assert!((j[0][0].norm_sqr() - gt).abs() < 1e-5);
            assert!((j[0][0].norm_sqr() + j[1][0].norm_sqr() - 1.0).abs() < 1e-12); // lossless
        }
    }
}
