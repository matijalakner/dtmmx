use crate::modes::eigensystem;
use crate::{eye4, inv4, matmul4, Epsilon, Mat4, C, ZERO};

pub type Mat2 = [[C; 2]; 2];

// Helper
fn matmul2(a: &Mat2, b: &Mat2) -> Mat2 {
    let mut out = [[ZERO; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                out[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    out
}

/// Transfer matrix of one homogeneous layer: M = F * diag(e^{ialpha*kd}) * F_inverse
pub fn transfer_matrix(eps: &Epsilon, beta: f64, phi: f64, kd: f64) -> Option<Mat4> {
    let (alpha, f) = eigensystem(eps, beta, phi);
    let fi = inv4(&f)?; // None if f is none invertable
    let mut fp = f;
    for j in 0..4 {
        let phase = (C::i() * alpha[j] * kd).exp();
        for i in 0..4 {
            fp[i][j] *= phase; 
        }
    }
    Some(matmul4(&fp, &fi))
}

/// Inverse of a 2x2 matrix: [[a, b], [c, d]]⁻¹ = [[d, -b], [-c, a]] / (ad - bc)
pub fn inv2(a: &Mat2) -> Option<Mat2> {
    let det = a[0][0]*a[1][1] - a[0][1]*a[1][0];
    if det == ZERO { return None; }
    Some([
        [a[1][1]/det, -a[0][1]/det],
        [-a[1][0]/det, a[0][0]/det],
    ])
}

/// From the system matrix A, the reflaction R and transmission T (2x2, p/s basis) for light from the input side.
pub fn scattering(a: &Mat4) -> Option<(Mat2, Mat2)> {
    let fwd = [0, 2];
    let bwd = [1, 3];
    let block = |rows: [usize; 2], cols: [usize; 2]| -> Mat2 {
        [
            [a[rows[0]][cols[0]], a[rows[0]][cols[1]]],
            [a[rows[1]][cols[0]], a[rows[1]][cols[1]]],
        ]
    };
    let (aff, afb, abf, abb) = (block(fwd, fwd), block(fwd, bwd), block(bwd, fwd), block(bwd, bwd));
    // R = -A_bb⁻¹ * A_bf
    let mut r = matmul2(&inv2(&abb)?, &abf);
    for row in r.iter_mut() {
        for x in row.iter_mut() {
            *x = -*x;
        }
    }
    // T = A_ff + A_fb * R
    let fbr = matmul2(&afb, &r);
    let mut t = aff;
    for i in 0..2 {
        for j in 0..2 {
            t[i][j] += fbr[i][j];
        }
    }
    Some((r, t))
}

/// One homogeneous layer:
/// dielectric tensor and thickness (same length unit as wavelength).
pub struct Layer {
    pub eps: Epsilon,
    pub thickness: f64,
}

/// Reflection and transmission amplitude matrices of a stack between two isotropic media.
/// beta = n_in * sin(phi_incidence), phi = azimuth of the plane of incidence.
pub fn reflect_transmit(
    n_in: f64,
    layers: &[Layer],
    n_out: f64,
    wavelength: f64,
    beta: f64,
    phi: f64,
) -> Option<(Mat2, Mat2)> {
    let k0 = 2.0 * std::f64::consts::PI / wavelength;
    let mut m = eye4();
    for layer in layers {
        let ml = transfer_matrix(&layer.eps, beta, phi, k0*layer.thickness)?;
        m = matmul4(&ml, &m);
    }
    let (_, f_in) = eigensystem(&Epsilon::isotropic(n_in), beta, phi);
    let (_, f_out) = eigensystem(&Epsilon::isotropic(n_out), beta, phi);
    let a = matmul4(&inv4(&f_out)?, &matmul4(&m, &f_in));
    scattering(&a)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn power(x: C) -> f64 {
        x.norm_sqr()
    }
    
    #[test]
    fn inv2_roundtrip() {
        let a: Mat2 = [[C::new(2.0, 1.0), C::new(0.5, 0.0)], [C::new(-1.0, 0.3), C::new(1.5, -2.0)]];
        let p = matmul2(&a, &inv2(&a).unwrap());
        assert!((p[0][0] - C::new(1.0, 0.0)).norm() < 1e-14 && p[0][1].norm() < 1e-14);
        assert!(p[1][0].norm() < 1e-14 && (p[1][1] - C::new(1.0, 0.0)).norm() < 1e-14);
    }

    #[test]
    fn debug_cover_matrix_invertible() {
        // F of an isotropic medium must be invertible, and F·F⁻¹ = I
        for &beta in &[0.0, 0.5] {
            let (_, f) = eigensystem(&Epsilon::isotropic(1.5), beta, 0.3);
            let fi = inv4(&f).expect("F should be invertible");
            let p = matmul4(&f, &fi);
            for i in 0..4 {
                for j in 0..4 {
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((p[i][j] - C::new(want, 0.0)).norm() < 1e-12,
                            "beta={} p[{}][{}] = {}", beta, i, j, p[i][j]);
                }
            }
        }
    }

    #[test]
    fn debug_no_interface() {
        // same medium on both sides, no layers: nothing reflects, everything passes straight through
        let (r, t) = reflect_transmit(1.5, &[], 1.5, 500.0, 0.5, 0.3).unwrap();
        println!("R = {:?}\nT = {:?}", r, t);
        assert!(power(r[0][0]) < 1e-24 && power(r[1][1]) < 1e-24);
        assert!((power(t[0][0]) - 1.0).abs() < 1e-12 && (power(t[1][1]) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn fresnel_air_glass() {
        // single interface: compare with the textbook Fresnel equations
        let n = 1.5;
        let th: f64 = 0.6; // incidence angle in radians
        let (ci, ct) = (th.cos(), (1.0 - (th.sin() / n).powi(2)).sqrt());
        let rs = (ci - n * ct) / (ci + n * ct);
        let rp = (n * ci - ct) / (n * ci + ct);

        let (r, t) = reflect_transmit(1.0, &[], n, 500.0, th.sin(), 0.3).unwrap();
        assert!((power(r[0][0]) - rp * rp).abs() < 1e-12); // R_pp
        assert!((power(r[1][1]) - rs * rs).abs() < 1e-12); // R_ss
        assert!(power(r[0][1]) < 1e-24);                    // no p/s mixing at an isotropic interface
        assert!((power(r[0][0]) + power(t[0][0]) - 1.0).abs() < 1e-12); // R + T = 1
    }

    #[test]
    fn quarter_wave_antireflection() {
        // n_f = √n_s, thickness λ/(4 n_f) → zero reflection at normal incidence
        let ns: f64 = 1.5;
        let nf = ns.sqrt();
        let wl = 550.0;
        let layers = [Layer { eps: Epsilon::isotropic(nf), thickness: wl / (4.0 * nf) }];
        let (r, _) = reflect_transmit(1.0, &layers, ns, wl, 0.0, 0.0).unwrap();
        assert!(power(r[0][0]) < 1e-20 && power(r[1][1]) < 1e-20);
    }

    #[test]
    fn energy_conservation_twisted_birefringent() {
        // two tilted, differently oriented uniaxial layers at oblique incidence:
        // no absorption → all light is either reflected or transmitted, in either polarization
        let (no2, ne2) = (C::new(2.25, 0.0), C::new(2.89, 0.0));
        let layers = [
            Layer { eps: Epsilon::from_principal([no2, no2, ne2], 0.0, 1.0, 0.5), thickness: 800.0 },
            Layer { eps: Epsilon::from_principal([no2, no2, ne2], 0.0, 1.3, -0.4), thickness: 1300.0 },
        ];
        let (r, t) = reflect_transmit(1.0, &layers, 1.5, 600.0, 0.4, 0.2).unwrap();
        for j in 0..2 {
            let total = power(r[0][j]) + power(r[1][j]) + power(t[0][j]) + power(t[1][j]);
            assert!((total - 1.0).abs() < 1e-10, "column {}: {}", j, total);
        }
    }
}
/// Modes of one layer, computed once and reused for every wavelength.
struct LayerModes {
    alpha: [C; 4],
    f: Mat4,
    fi: Mat4,
    thickness: f64,
}

/// R and T for many wavelengths, computed in parallel.
/// Entry k is None if the calculation failed at wavelengths[k].
pub fn reflect_transmit_many(
    n_in: f64,
    layers: &[Layer],
    n_out: f64,
    wavelengths: &[f64],
    beta: f64,
    phi: f64,
) -> Vec<Option<(Mat2, Mat2)>> {
    use rayon::prelude::*;

    // 1. Everything that does not depend on the wavelength: once.
    let mut modes = Vec::with_capacity(layers.len());
    for layer in layers {
        let (alpha, f) = eigensystem(&layer.eps, beta, phi);
        let fi = match inv4(&f) {
            Some(fi) => fi,
            None => return vec![None; wavelengths.len()],
        };
        modes.push(LayerModes { alpha, f, fi, thickness: layer.thickness });
    }
    let (_, f_in) = eigensystem(&Epsilon::isotropic(n_in), beta, phi);
    let (_, f_out) = eigensystem(&Epsilon::isotropic(n_out), beta, phi);
    let f_out_inv = match inv4(&f_out) {
        Some(m) => m,
        None => return vec![None; wavelengths.len()],
    };

    // 2. Per wavelength: only phases and matrix products, in parallel.
    wavelengths
        .par_iter()
        .map(|&w| {
            let k0 = 2.0 * std::f64::consts::PI / w;
            let mut m = f_in; // start from F_in, so that at the end A = F_out⁻¹ · M · F_in
            for lm in &modes {
                let mut fp = lm.f;
                for j in 0..4 {
                    let phase = (C::i() * lm.alpha[j] * (k0 * lm.thickness)).exp();
                    for i in 0..4 {
                        fp[i][j] *= phase;
                    }
                }
                m = matmul4(&fp, &matmul4(&lm.fi, &m));
            }
            scattering(&matmul4(&f_out_inv, &m))
        })
        .collect()
}
