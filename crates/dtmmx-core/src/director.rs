//! Liquid-crystal orientation (director or Q-tensor) → dielectric tensor.

use crate::stack::Layer;
use crate::{Epsilon, C, ZERO};
use ndarray::ArrayView2;

/// Uniaxial ε from a director n (any length; it is normalized):
///   ε = no²·I + (ne² − no²)·n⊗n
/// A zero vector (no orientation) gives the isotropic average (2no² + ne²)/3.
pub fn director_to_epsilon(n: [f64; 3], no: C, ne: C) -> Epsilon {
    let (no2, ne2) = (no * no, ne * ne);
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let mut t = [[ZERO; 3]; 3];
    if len == 0.0 {
        let mean = (no2 * 2.0 + ne2) / 3.0;
        for i in 0..3 {
            t[i][i] = mean;
        }
        return Epsilon { t };
    }
    let u = [n[0] / len, n[1] / len, n[2] / len];
    for i in 0..3 {
        for j in 0..3 {
            t[i][j] = (ne2 - no2) * (u[i] * u[j]);
        }
        t[i][i] += no2;
    }
    Epsilon { t }
}

/// ε from a Q-tensor (symmetric, traceless; Q = S(n⊗n − I/3) for a uniaxial phase):
///   ε = (2no² + ne²)/3 · I + (ne² − no²) · Q
/// For S = 1 this equals `director_to_epsilon`; smaller S means smaller birefringence.
pub fn q_to_epsilon(q: [[f64; 3]; 3], no: C, ne: C) -> Epsilon {
    let (no2, ne2) = (no * no, ne * ne);
    let mean = (no2 * 2.0 + ne2) / 3.0;
    let mut t = [[ZERO; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            t[i][j] = (ne2 - no2) * q[i][j];
        }
        t[i][i] += mean;
    }
    Epsilon { t }
}

/// One layer per row of a director profile `director` with shape (nz, 3), each `dz` thick.
pub fn director_layers(director: ArrayView2<f64>, no: C, ne: C, dz: f64) -> Vec<Layer> {
    director
        .outer_iter()
        .map(|row| Layer {
            eps: director_to_epsilon([row[0], row[1], row[2]], no, ne),
            thickness: dz,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smatrix::stack_rt;
    use ndarray::Array2;

    fn close(a: &Epsilon, b: &Epsilon, tol: f64) -> bool {
        (0..3).all(|i| (0..3).all(|j| (a.t[i][j] - b.t[i][j]).norm() < tol))
    }

    #[test]
    fn director_matches_euler_rotation() {
        // a uniaxial crystal with optic axis n = (sinθ cosφ, sinθ sinφ, cosθ)
        let (no, ne) = (C::new(1.5, 0.0), C::new(1.7, 0.0));
        let (theta, phi) = (0.7_f64, -0.4_f64);
        let n = [theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos()];
        let a = director_to_epsilon(n, no, ne);
        let b = Epsilon::from_principal([no * no, no * no, ne * ne], 0.0, theta, phi);
        assert!(close(&a, &b, 1e-14));
    }

    #[test]
    fn q_tensor_with_s1_equals_director() {
        let (no, ne) = (C::new(1.5, 0.0), C::new(1.7, 0.0));
        let n = [0.6, 0.0, 0.8];
        let mut q = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                q[i][j] = n[i] * n[j] - if i == j { 1.0 / 3.0 } else { 0.0 };
            }
        }
        assert!(close(&q_to_epsilon(q, no, ne), &director_to_epsilon(n, no, ne), 1e-14));
    }

    #[test]
    fn twisted_nematic_gooch_tarry_minimum() {
        // 90° twisted nematic at the first Gooch–Tarry minimum, u = 2dΔn/λ = √3:
        // x-polarized light leaves entirely y-polarized (no light between parallel polarizers)
        let (no, ne) = (C::new(1.5, 0.0), C::new(1.6, 0.0));
        let wl = 550.0;
        let d = 3f64.sqrt() * wl / (2.0 * 0.1);
        let nz = 400;
        let mut dir = Array2::<f64>::zeros((nz, 3));
        for k in 0..nz {
            let phi = (k as f64 + 0.5) / nz as f64 * std::f64::consts::FRAC_PI_2;
            dir[[k, 0]] = phi.cos();
            dir[[k, 1]] = phi.sin();
        }
        let layers = director_layers(dir.view(), no, ne, d / nz as f64);
        let cover = Epsilon::isotropic(1.5);
        let (_, t) = stack_rt(&cover, &layers, &cover, wl, 0.0, 0.0).unwrap();
        let (txx, tyx) = (t[0][0].norm_sqr(), t[1][0].norm_sqr());
        println!("parallel {:.2e}, crossed {:.5}", txx, tyx);
        assert!(txx / (txx + tyx) < 1e-4);
    }
}
