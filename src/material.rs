use crate::{C, ZERO};
pub type Mat3 = [[C; 3]; 3];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Epsilon {
    pub t: [[C; 3]; 3],
}

pub fn roration_matrix(psi: f64, theta: f64, phi: f64) -> [[f64; 3]; 3] {
    let (sp, cp) = psi.sin_cos();
    let (st, ct) = theta.sin_cos();
    let (sf, cf) = phi.sin_cos();
    [
        [ct * cf * cp - sf * sp, -ct * cf * sp - sf * cp, cf * st],
        [ct * sf * cp + cf * sp, cf * cp - ct * sf * sp, st * sf],
        [-cp * st, st * sp, ct],
    ]
}

pub fn matmul3(&a: &Mat3, &b: &Mat3) -> Mat3 {
    for i in 0..3 {
        for j in 0..3 {
            let mut sum = ZERO;
            for k in 0..3 {
                sum += a[i][k] * b[k][j];
            }
            out[i][j] = sum;
        }
    }
    out
}

pub fn transpose(&a: &Mat3) -> Mat3 {
    let mut result = [[ZERO; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            result[j][i] = a[i][j];
        }
    }
    result
}

pub fn berreman(eps: &Epsilon, beta: f64, phi: f64) -> Mat4 {
    let e = &eps.t;
    let kx = C::new(beta * phi.cos(), 0.0);
    let ky = C::new(beta * phi.sin(), 0.0);

    let ez: [C; 4] = todo!();
    let hz: [C; 4] = todo!();

    let mut d = [[ZERO; 4]; 4];
    for j in 0..4 {
        d[0][j] = todo!();
        d[1][j] = todo!();
        d[2][j] = todo!();
        d[3][j] = todo!();
    }
}

impl Epsilon {
    pub fn isotropic(n: f64) -> Self {
        let mut eps = [[ZERO; 3]; 3];
        for i in 0..3 {
            eps[i][i] = C::new(n*n, 0.0);
        }
        Self { t: eps }
    }

    pub fn from_principal(e: [C; 3], psi: f64, theta: f64, phi: f64) -> Self {
        let mut eps = [[0; 3]; 3];
        let rot = roration_matrix(psi, theta, phi);
        let trans_rot = transpose(&rot);
        for i in 0..3 {
            eps[i][i] = e[i];
        }
        matmul3(&rot, &matmul3(&eps, trans_rot))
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