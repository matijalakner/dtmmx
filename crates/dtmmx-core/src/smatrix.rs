//! Scattering matrices and the Redheffer star product.

use crate::modes::eigensystem;
use crate::stack::{inv2, Layer, Mat2};
use crate::{inv4, matmul4, Epsilon, Mat4, C, ONE, ZERO};

const FWD: [usize; 2] = [0, 2];
const BWD: [usize; 2] = [1, 3];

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

fn add(a: &Mat2, b: &Mat2) -> Mat2 {
    [[a[0][0] + b[0][0], a[0][1] + b[0][1]], [a[1][0] + b[1][0], a[1][1] + b[1][1]]]
}

fn sub(a: &Mat2, b: &Mat2) -> Mat2 {
    [[a[0][0] - b[0][0], a[0][1] - b[0][1]], [a[1][0] - b[1][0], a[1][1] - b[1][1]]]
}

const I2: Mat2 = [[ONE, ZERO], [ZERO, ONE]];
const Z2: Mat2 = [[ZERO, ZERO], [ZERO, ZERO]];

fn block(a: &Mat4, rows: [usize; 2], cols: [usize; 2]) -> Mat2 {
    [
        [a[rows[0]][cols[0]], a[rows[0]][cols[1]]],
        [a[rows[1]][cols[0]], a[rows[1]][cols[1]]],
    ]
}

/// Scattering matrix of an optical element, in 2x2 blocks (p, s):
///   (left outgoing)  = s11 · (left incoming)  + s12 · (right incoming)
///   (right outgoing) = s21 · (left incoming)  + s22 · (right incoming)
/// s11 = reflection from the left, s21 = transmission left → right,
/// s12 = transmission right → left, s22 = reflection from the right.
#[derive(Clone, Copy, Debug)]
pub struct SMatrix {
    pub s11: Mat2,
    pub s12: Mat2,
    pub s21: Mat2,
    pub s22: Mat2,
}

impl SMatrix {
    /// Nothing: everything passes, nothing reflects.
    pub fn identity() -> Self {
        SMatrix { s11: Z2, s12: I2, s21: I2, s22: Z2 }
    }

    /// Interface from a medium with field matrix `f_left` to one with `f_right`.
    pub fn interface(f_left: &Mat4, f_right: &Mat4) -> Option<Self> {
        let a = matmul4(&inv4(f_right)?, f_left); // a_right = A · a_left
        let (aff, afb, abf, abb) = (block(&a, FWD, FWD), block(&a, FWD, BWD), block(&a, BWD, FWD), block(&a, BWD, BWD));
        let abb_inv = inv2(&abb)?;
        let afb_abbi = mul(&afb, &abb_inv);
        let mut s11 = mul(&abb_inv, &abf);
        for row in s11.iter_mut() {
            for x in row.iter_mut() {
                *x = -*x;
            }
        }
        Some(SMatrix {
            s11,
            s12: abb_inv,
            s21: sub(&aff, &mul(&afb_abbi, &abf)),
            s22: afb_abbi,
        })
    }

    /// Propagation through thickness `kd` (k0·d) of a medium with eigenvalues `alpha`.
    /// Only decaying exponentials appear, so it never overflows.
    pub fn propagation(alpha: &[C; 4], kd: f64) -> Self {
        let pf = |j: usize| (C::i() * alpha[j] * kd).exp(); // forward: z = 0 → d
        let pb = |j: usize| (-C::i() * alpha[j] * kd).exp(); // backward: z = d → 0
        SMatrix {
            s11: Z2,
            s12: [[pb(BWD[0]), ZERO], [ZERO, pb(BWD[1])]],
            s21: [[pf(FWD[0]), ZERO], [ZERO, pf(FWD[1])]],
            s22: Z2,
        }
    }

    /// Redheffer star product: `self` on the left, `other` on the right.
    pub fn star(&self, other: &SMatrix) -> Option<SMatrix> {
        let (a, b) = (self, other);
        // multiple reflections between the two elements: E = (I − a22 · b11)⁻¹
        let e = inv2(&sub(&I2, &mul(&a.s22, &b.s11)))?;
        let e_a21 = mul(&e, &a.s21);
        let e_a22_b12 = mul(&e, &mul(&a.s22, &b.s12));
        Some(SMatrix {
            s11: add(&a.s11, &mul(&a.s12, &mul(&b.s11, &e_a21))),
            s12: mul(&a.s12, &add(&b.s12, &mul(&b.s11, &e_a22_b12))),
            s21: mul(&b.s21, &e_a21),
            s22: add(&b.s22, &mul(&b.s21, &e_a22_b12)),
        })
    }
}

/// R and T of a stack, combining layers with scattering matrices (stable for evanescent waves).
pub fn reflect_transmit_s(
    n_in: f64,
    layers: &[Layer],
    n_out: f64,
    wavelength: f64,
    beta: f64,
    phi: f64,
) -> Option<(Mat2, Mat2)> {
    let k0 = 2.0 * std::f64::consts::PI / wavelength;
    let (_, mut f_prev) = eigensystem(&Epsilon::isotropic(n_in), beta, phi);
    let mut s = SMatrix::identity();
    for layer in layers {
        let (alpha, f) = eigensystem(&layer.eps, beta, phi);
        s = s.star(&SMatrix::interface(&f_prev, &f)?)?;
        s = s.star(&SMatrix::propagation(&alpha, k0 * layer.thickness))?;
        f_prev = f;
    }
    let (_, f_out) = eigensystem(&Epsilon::isotropic(n_out), beta, phi);
    s = s.star(&SMatrix::interface(&f_prev, &f_out)?)?;
    Some((s.s11, s.s21))
}

/// R and T of a stack between two arbitrary media (e.g. a metal mirror as `cover_out`).
/// The input medium must be transparent, so that beta = n_in · sin θ is real.
pub fn stack_rt(
    cover_in: &Epsilon,
    layers: &[Layer],
    cover_out: &Epsilon,
    wavelength: f64,
    beta: f64,
    phi: f64,
) -> Option<(Mat2, Mat2)> {
    let k0 = 2.0 * std::f64::consts::PI / wavelength;
    let (_, mut f_prev) = eigensystem(cover_in, beta, phi);
    let mut s = SMatrix::identity();
    for layer in layers {
        let (alpha, f) = eigensystem(&layer.eps, beta, phi);
        s = s.star(&SMatrix::interface(&f_prev, &f)?)?;
        s = s.star(&SMatrix::propagation(&alpha, k0 * layer.thickness))?;
        f_prev = f;
    }
    let (_, f_out) = eigensystem(cover_out, beta, phi);
    s = s.star(&SMatrix::interface(&f_prev, &f_out)?)?;
    Some((s.s11, s.s21))
}

/// R and T for many wavelengths, in parallel, with scattering matrices.
/// Everything that does not depend on the wavelength (modes, interfaces) is computed once.
/// Entry k is None if the calculation failed at wavelengths[k].
pub fn stack_rt_many(
    cover_in: &Epsilon,
    layers: &[Layer],
    cover_out: &Epsilon,
    wavelengths: &[f64],
    beta: f64,
    phi: f64,
) -> Vec<Option<(Mat2, Mat2)>> {
    use rayon::prelude::*;
    let fail = || vec![None; wavelengths.len()];

    // 1. Once: modes of every layer, and the S-matrices of all N + 1 interfaces.
    let (_, f_in) = eigensystem(cover_in, beta, phi);
    let (_, f_out) = eigensystem(cover_out, beta, phi);
    let mut alphas = Vec::with_capacity(layers.len());
    let mut interfaces = Vec::with_capacity(layers.len() + 1);
    let mut f_prev = f_in;
    for layer in layers {
        let (alpha, f) = eigensystem(&layer.eps, beta, phi);
        match SMatrix::interface(&f_prev, &f) {
            Some(i) => interfaces.push(i),
            None => return fail(),
        }
        alphas.push(alpha);
        f_prev = f;
    }
    match SMatrix::interface(&f_prev, &f_out) {
        Some(i) => interfaces.push(i),
        None => return fail(),
    }

    // 2. Per wavelength: propagations and star products only.
    wavelengths
        .par_iter()
        .map(|&w| {
            let k0 = 2.0 * std::f64::consts::PI / w;
            let mut s = interfaces[0];
            for (k, layer) in layers.iter().enumerate() {
                s = s.star(&SMatrix::propagation(&alphas[k], k0 * layer.thickness))?;
                s = s.star(&interfaces[k + 1])?;
            }
            Some((s.s11, s.s21))
        })
        .collect()
}

#[cfg(test)]
mod many_tests {
    use super::*;

    #[test]
    fn many_agrees_with_single() {
        let (no2, ne2) = (C::new(2.25, 0.0), C::new(2.89, 0.0));
        let layers = [
            Layer { eps: Epsilon::from_principal([no2, no2, ne2], 0.0, 1.0, 0.5), thickness: 800.0 },
            Layer { eps: Epsilon::isotropic_complex(C::new(0.055, 3.32)), thickness: 30.0 },
        ];
        let (cin, cout) = (Epsilon::isotropic(1.5), Epsilon::isotropic(1.0));
        let wl = [450.0, 550.0, 650.0];
        let many = stack_rt_many(&cin, &layers, &cout, &wl, 0.3, 0.2);
        for (k, &w) in wl.iter().enumerate() {
            let (r1, t1) = stack_rt(&cin, &layers, &cout, w, 0.3, 0.2).unwrap();
            let (r2, t2) = many[k].unwrap();
            for i in 0..2 {
                for j in 0..2 {
                    assert!((r1[i][j] - r2[i][j]).norm() < 1e-13);
                    assert!((t1[i][j] - t2[i][j]).norm() < 1e-13);
                }
            }
        }
    }
}

#[cfg(test)]
mod metal_tests {
    use super::*;

    const N_AG: C = C::new(0.055, 3.32); // silver near 550 nm (approximate)

    fn fresnel(n1: f64, n2: C, beta: f64) -> (C, C) {
        // complex Fresnel coefficients (rp, rs), cos θ = kz / n
        let one = C::new(1.0, 0.0);
        let c1 = C::new((1.0 - (beta / n1).powi(2)).sqrt(), 0.0);
        let c2 = (one - (C::new(beta, 0.0) / n2).powi(2)).sqrt();
        let n1c = C::new(n1, 0.0);
        let rs = (n1c * c1 - n2 * c2) / (n1c * c1 + n2 * c2);
        let rp = (n2 * c1 - n1c * c2) / (n2 * c1 + n1c * c2);
        (rp, rs)
    }

    #[test]
    fn silver_half_space_matches_fresnel() {
        for &beta in &[0.0, 0.5, 0.9] {
            let (r, _) = stack_rt(&Epsilon::isotropic(1.0), &[], &Epsilon::isotropic_complex(N_AG), 550.0, beta, 0.0).unwrap();
            let (rp, rs) = fresnel(1.0, N_AG, beta);
            assert!((r[0][0].norm_sqr() - rp.norm_sqr()).abs() < 1e-12, "beta {}: {} vs {}", beta, r[0][0].norm_sqr(), rp.norm_sqr());
            assert!((r[1][1].norm_sqr() - rs.norm_sqr()).abs() < 1e-12);
        }
    }

    #[test]
    fn thick_silver_film_acts_like_half_space() {
        let film = [Layer { eps: Epsilon::isotropic_complex(N_AG), thickness: 300.0 }];
        let (r_film, t_film) = stack_rt(&Epsilon::isotropic(1.0), &film, &Epsilon::isotropic(1.5), 550.0, 0.3, 0.0).unwrap();
        let (r_bulk, _) = stack_rt(&Epsilon::isotropic(1.0), &[], &Epsilon::isotropic_complex(N_AG), 550.0, 0.3, 0.0).unwrap();
        println!("R film {:.6}, R bulk {:.6}, T film {:.2e}", r_film[0][0].norm_sqr(), r_bulk[0][0].norm_sqr(), t_film[0][0].norm_sqr());
        assert!((r_film[0][0].norm_sqr() - r_bulk[0][0].norm_sqr()).abs() < 1e-8);
        assert!(t_film[0][0].norm_sqr() < 1e-8);
    }

    #[test]
    fn birefringent_layer_on_silver_absorbs_a_little() {
        let (no2, ne2) = (C::new(2.25, 0.0), C::new(2.89, 0.0));
        let lc = [Layer { eps: Epsilon::from_principal([no2, no2, ne2], 0.0, 1.2, 0.4), thickness: 3000.0 }];
        let (r, _) = stack_rt(&Epsilon::isotropic(1.5), &lc, &Epsilon::isotropic_complex(N_AG), 550.0, 0.3, 0.0).unwrap();
        for j in 0..2 {
            let rr = r[0][j].norm_sqr() + r[1][j].norm_sqr();
            println!("R total (incident {}) = {:.4}", if j == 0 { "p" } else { "s" }, rr);
            assert!(rr < 1.0 && rr > 0.9); // silver reflects most light; the rest is absorbed
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stack::reflect_transmit;

    fn power(x: C) -> f64 {
        x.norm_sqr()
    }

    #[test]
    fn agrees_with_transfer_matrix_method() {
        let (no2, ne2) = (C::new(2.25, 0.0), C::new(2.89, 0.0));
        let layers = [
            Layer { eps: Epsilon::from_principal([no2, no2, ne2], 0.0, 1.0, 0.5), thickness: 800.0 },
            Layer { eps: Epsilon::from_principal([no2, no2, ne2], 0.0, 1.3, -0.4), thickness: 1300.0 },
        ];
        let (r1, t1) = reflect_transmit(1.0, &layers, 1.5, 600.0, 0.4, 0.2).unwrap();
        let (r2, t2) = reflect_transmit_s(1.0, &layers, 1.5, 600.0, 0.4, 0.2).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!((r1[i][j] - r2[i][j]).norm() < 1e-12);
                assert!((t1[i][j] - t2[i][j]).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn frustrated_total_internal_reflection_thick_gap() {
        // glass | 20 µm air gap | glass, beyond the critical angle: the wave in the gap is evanescent
        let gap = [Layer { eps: Epsilon::isotropic(1.0), thickness: 20_000.0 }];
        let beta = 1.2; // n_glass · sin θ > 1
        let (r, t) = reflect_transmit_s(1.5, &gap, 1.5, 500.0, beta, 0.0).unwrap();
        for j in 0..2 {
            let rr = power(r[0][j]) + power(r[1][j]);
            let tt = power(t[0][j]) + power(t[1][j]);
            assert!((rr - 1.0).abs() < 1e-12, "R = {}", rr); // everything reflects
            assert!(tt < 1e-100, "T = {}", tt);              // essentially nothing tunnels
        }
        // the transfer-matrix method breaks down here:
        let old = reflect_transmit(1.5, &gap, 1.5, 500.0, beta, 0.0);
        println!("transfer-matrix method: T_pp = {:?}", old.map(|(_, t)| power(t[0][0])));
    }

    #[test]
    fn frustrated_total_internal_reflection_thin_gap_conserves_energy() {
        // thin gap: part of the light tunnels through
        let gap = [Layer { eps: Epsilon::isotropic(1.0), thickness: 100.0 }];
        let (r, t) = reflect_transmit_s(1.5, &gap, 1.5, 500.0, 1.2, 0.3).unwrap();
        for j in 0..2 {
            let total = power(r[0][j]) + power(r[1][j]) + power(t[0][j]) + power(t[1][j]);
            assert!((total - 1.0).abs() < 1e-12);
            assert!(power(t[0][j]) + power(t[1][j]) > 0.01); // measurable tunnelling
        }
    }
}
