use crate::{C, ZERO, ONE, Mat4};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Epsilon {
    pub t: [[C; 3]; 3],
}

pub fn rotation_matrix(psi: f64, theta: f64, phi: f64) -> [[f64; 3]; 3] {
    let (sp, cp) = psi.sin_cos();
    let (st, ct) = theta.sin_cos();
    let (sf, cf) = phi.sin_cos();
    [
        [ct * cf * cp - sf * sp, -ct * cf * sp - sf * cp, cf * st],
        [ct * sf * cp + cf * sp, cf * cp - ct * sf * sp, st * sf],
        [-cp * st, st * sp, ct],
    ]
}

pub fn berreman(eps: &Epsilon, beta: f64, phi: f64) -> Mat4 {
    let e = &eps.t;
    let kx = C::new(beta * phi.cos(), 0.0);
    let ky = C::new(beta * phi.sin(), 0.0);
    let ezz = e[2][2];

    let ez: [C; 4] = [-e[2][0]/ezz, -kx/ezz, -e[2][1]/ezz, ky/ezz];
    let hz: [C; 4] = [-ky, ZERO, kx, ZERO];

    let mut d = [[ZERO; 4]; 4];
    for j in 0..4 {
        d[0][j] = kx*ez[j];
        d[1][j] = e[0][2]*ez[j] + ky*hz[j];
        d[2][j] = ky*ez[j];
        d[3][j] = -e[1][2]*ez[j] + kx*hz[j];
    }
    // the constant part
    d[0][1] += ONE;      // row 0: + [0, 1, 0, 0]
    d[1][0] += e[0][0];  // row 1: + [ε_xx, 0, ε_xy, 0]
    d[1][2] += e[0][1];
    d[2][3] -= ONE;      // row 2: + [0, 0, 0, -1]
    d[3][0] -= e[1][0];  // row 3: - [ε_yx, 0, ε_yy, 0]
    d[3][2] -= e[1][1];

    d
}

impl Epsilon {
    /// Isotropic medium with only real index.
    pub fn isotropic(n: f64) -> Self {
        let mut eps = [[ZERO; 3]; 3];
        for i in 0..3 {
            eps[i][i] = C::new(n*n, 0.0);
        }
        Self { t: eps }
    }

    /// Isotropic medium with a complex refractive index n = n' + i n'' (absorbing, e. g. a metal).
    pub fn isotropic_complex(n: C) -> Self {
        let mut eps = [[ZERO; 3]; 3];
        for i in 0..3 {
            eps[i][i] = n*n;
        }
        Self { t: eps }
    }

    pub fn from_principal(e: [C; 3], psi: f64, theta: f64, phi: f64) -> Self {
        let r = rotation_matrix(psi, theta, phi);
        let mut t = [[ZERO; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    // t_ij = Σ_k R_ik e_k R_jk
                    t[i][j] += e[k] * (r[i][k] * r[j][k]);
                }
            }
        }
        Self { t } 
    }

    /// The smallest refractive index of the (real part of the) tensor: square root of its smallest
    /// eigenvalue, by the closed-form solution for symmetric 3x3 matrices.
    pub fn lowest_index(&self) -> f64 {
        let a = |i: usize, j: usize| 0.5 * (self.t[i][j].re + self.t[j][i].re);
        let off = a(0, 1).powi(2) + a(0, 2).powi(2) + a(1, 2).powi(2);
        let lowest = if off == 0.0 {
            a(0, 0).min(a(1, 1)).min(a(2, 2))
        } else {
            let q = (a(0, 0) + a(1, 1) + a(2, 2)) / 3.0;
            let p = (((a(0, 0) - q).powi(2) + (a(1, 1) - q).powi(2) + (a(2, 2) - q).powi(2)
                + 2.0 * off) / 6.0).sqrt();
            // B = (A − qI)/p has eigenvalues 2cos(φ + 2πk/3), with cos 3φ = det(B)/2
            let b = |i: usize, j: usize| (a(i, j) - if i == j { q } else { 0.0 }) / p;
            let det = b(0, 0) * (b(1, 1) * b(2, 2) - b(1, 2) * b(2, 1))
                - b(0, 1) * (b(1, 0) * b(2, 2) - b(1, 2) * b(2, 0))
                + b(0, 2) * (b(1, 0) * b(2, 1) - b(1, 1) * b(2, 0));
            let phi = (det / 2.0).clamp(-1.0, 1.0).acos() / 3.0;
            q + 2.0 * p * (phi + 2.0 * std::f64::consts::PI / 3.0).cos()
        };
        lowest.max(0.0).sqrt()
    }
}

#[test]
fn isotropic_normal_incidence() {
    let n2 = C::new(2.25, 0.0); // n = 1.5
    let d = berreman(&Epsilon::isotropic(1.5), 0.0, 0.0);
    let expected = [
        [ZERO, ONE, ZERO, ZERO],
        [n2, ZERO, ZERO, ZERO],
        [ZERO, ZERO, ZERO, -ONE],
        [ZERO, ZERO, -n2, ZERO],
    ];
    assert_eq!(d, expected);
}

#[test]
fn isotropic_oblique_incidence() {
    let beta = 0.5;
    let d = berreman(&Epsilon::isotropic(1.5), beta, 0.0);
    // Δ[0][1] = 1 - β²/n²,  Δ[3][2] = β² - n²
    assert!((d[0][1] - C::new(1.0 - 0.25 / 2.25, 0.0)).norm() < 1e-14);
    assert!((d[3][2] - C::new(0.25 - 2.25, 0.0)).norm() < 1e-14);
}

#[test]
fn rotating_isotropic_changes_nothing() {
    let n2 = C::new(2.25, 0.0);
    let a = Epsilon::isotropic(1.5);
    let b = Epsilon::from_principal([n2, n2, n2], 0.3, 1.1, -0.7);
    for i in 0..3 {
        for j in 0..3 {
            assert!((a.t[i][j] - b.t[i][j]).norm() < 1e-14);
        }
    }
}

#[test]
fn uniaxial_along_x_normal_incidence() {
    let (no2, ne2) = (C::new(1.5f64.powi(2), 0.0), C::new(1.7f64.powi(2), 0.0));
    // principal values (e1, e2, e3) = (ne², no², no²): optic axis along x, no rotation
    let eps = Epsilon::from_principal([ne2, no2, no2], 0.0, 0.0, 0.0);
    let d = berreman(&eps, 0.0, 0.0);
    assert!((d[1][0] - ne2).norm() < 1e-14);   // x-polarized: kz² = ne²
    assert!((d[3][2] + no2).norm() < 1e-14);   // y-polarized: kz² = no²
}

#[cfg(test)]
mod lowest_index_tests {
    use super::*;

    #[test]
    fn lowest_index_of_rotated_tensors() {
        let c = |x: f64| C::new(x * x, 0.0);
        for &(psi, theta, phi) in &[(0.0, 0.0, 0.0), (0.2, 0.3, 1.1), (0.0, 1.2, -0.4), (0.5, 1.5707963, 0.7)] {
            let e = Epsilon::from_principal([c(1.5), c(1.5), c(1.7)], psi, theta, phi);
            // two equal eigenvalues: acos near ±1 costs precision, ~1e-9 is all we get
            assert!((e.lowest_index() - 1.5).abs() < 1e-8, "{}", e.lowest_index());
        }
        let b = Epsilon::from_principal([c(1.6), c(1.4), c(1.9)], 0.7, 0.2, 0.5);
        assert!((b.lowest_index() - 1.4).abs() < 1e-8);
        assert_eq!(Epsilon::isotropic(1.5).lowest_index(), 1.5);
    }
}