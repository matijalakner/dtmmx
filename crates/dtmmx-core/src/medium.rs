//! General linear media: permittivity ε, permeability μ and magnetoelectric coupling
//! (optical activity), with the constitutive relations (normalized units, H̃ = Z0·H)
//!     D = ε·E + ρ'·H̃,      B = ρ·E + μ·H̃,
//! as in Berreman's 6x6 formulation (and dtmm2's "general" auxiliary matrix).
//! For an isotropic chiral (Pasteur) medium ρ' = iκ·I, ρ = −iκ·I: the eigenwaves are
//! circularly polarized with indices √(εμ) ± κ, and a linear polarization rotates by κ·k0·d.
//!
//! The Berreman matrix follows from Maxwell's equations curl E = i·B, curl H̃ = −i·D (lengths
//! in units of 1/k0, fields ∝ exp(i(kx·x + ky·y) − iωt)): the z components give two linear
//! equations for (Ez, Hz), and the transverse ones the 4x4 system for m = (Ex, Hy, Ey, Hx).

use crate::modes::eigensystem_of;
use crate::smatrix::SMatrix;
use crate::stack::Mat2;
use crate::{Epsilon, Mat4, C, ZERO};

type M3 = [[C; 3]; 3];

/// A homogeneous linear medium.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Medium {
    pub eps: M3,
    pub mu: M3,
    pub rho: M3,
    pub rhop: M3,
}

fn eye3() -> M3 {
    let mut m = [[ZERO; 3]; 3];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = C::new(1.0, 0.0);
    }
    m
}

impl Medium {
    /// Non-magnetic, no optical activity.
    pub fn dielectric(eps: &Epsilon) -> Self {
        Medium { eps: eps.t, mu: eye3(), rho: [[ZERO; 3]; 3], rhop: [[ZERO; 3]; 3] }
    }

    /// Isotropic medium with permittivity and permeability.
    pub fn magnetic(eps: C, mu: C) -> Self {
        let s = |x: C| {
            let mut m = [[ZERO; 3]; 3];
            for (i, row) in m.iter_mut().enumerate() {
                row[i] = x;
            }
            m
        };
        Medium { eps: s(eps), mu: s(mu), rho: [[ZERO; 3]; 3], rhop: [[ZERO; 3]; 3] }
    }

    /// Isotropic chiral (optically active) medium of index n and chirality κ.
    pub fn chiral(n: C, kappa: f64) -> Self {
        let mut m = Medium::magnetic(n * n, C::new(1.0, 0.0));
        for i in 0..3 {
            m.rhop[i][i] = C::new(0.0, kappa);
            m.rho[i][i] = C::new(0.0, -kappa);
        }
        m
    }

    /// The 4x4 Berreman matrix Δ (dm/dz = iΔm, m = (Ex, Hy, Ey, Hx)).
    pub fn berreman(&self, beta: f64, phi: f64) -> Mat4 {
        let (kx, ky) = (C::new(beta * phi.cos(), 0.0), C::new(beta * phi.sin(), 0.0));
        let (e, mu, r, rp) = (&self.eps, &self.mu, &self.rho, &self.rhop);
        // every quantity is a row vector acting on m = (Ex, Hy, Ey, Hx)
        type Row = [C; 4];
        let ex: Row = [C::new(1.0, 0.0), ZERO, ZERO, ZERO];
        let hy: Row = [ZERO, C::new(1.0, 0.0), ZERO, ZERO];
        let ey: Row = [ZERO, ZERO, C::new(1.0, 0.0), ZERO];
        let hx: Row = [ZERO, ZERO, ZERO, C::new(1.0, 0.0)];
        let lin = |terms: &[(C, Row)]| -> Row {
            let mut o = [ZERO; 4];
            for (c, v) in terms {
                for k in 0..4 {
                    o[k] += c * v[k];
                }
            }
            o
        };
        // z equations:  Dz = −(kx·Hy − ky·Hx),   Bz = kx·Ey − ky·Ex
        //   εzz·Ez + ρ'zz·Hz = −kx·Hy + ky·Hx − εzx·Ex − εzy·Ey − ρ'zx·Hx − ρ'zy·Hy
        //   ρzz·Ez + μzz·Hz  =  kx·Ey − ky·Ex − ρzx·Ex − ρzy·Ey − μzx·Hx − μzy·Hy
        let r1 = lin(&[(-kx - rp[2][1], hy), (ky - rp[2][0], hx), (-e[2][0], ex), (-e[2][1], ey)]);
        let r2 = lin(&[(kx - r[2][1], ey), (-ky - r[2][0], ex), (-mu[2][0], hx), (-mu[2][1], hy)]);
        let (a, b, c, d) = (e[2][2], rp[2][2], r[2][2], mu[2][2]);
        let det = a * d - b * c;
        let ez = lin(&[(d / det, r1), (-b / det, r2)]);
        let hz = lin(&[(-c / det, r1), (a / det, r2)]);
        // the transverse field components of D and B
        let field = |m: &M3, i: usize, h: bool| -> Row {
            // E-like (h = false) or H-like (h = true) contribution m[i][·]·(x, y, z)
            let (x, y, z) = if h { (hx, hy, hz) } else { (ex, ey, ez) };
            lin(&[(m[i][0], x), (m[i][1], y), (m[i][2], z)])
        };
        let add = |a: Row, b: Row| -> Row { std::array::from_fn(|k| a[k] + b[k]) };
        let dx = add(field(e, 0, false), field(rp, 0, true));
        let dy = add(field(e, 1, false), field(rp, 1, true));
        let bx = add(field(r, 0, false), field(mu, 0, true));
        let by = add(field(r, 1, false), field(mu, 1, true));
        let one = C::new(1.0, 0.0);
        let rows = [
            lin(&[(kx, ez), (one, by)]),  // Ex' = i(kx·Ez + By)
            lin(&[(ky, hz), (one, dx)]),  // Hy' = i(ky·Hz + Dx)
            lin(&[(ky, ez), (-one, bx)]), // Ey' = i(ky·Ez − Bx)
            lin(&[(kx, hz), (-one, dy)]), // Hx' = i(kx·Hz − Dy)
        ];
        rows
    }
}

/// Reflection and transmission amplitude matrices (p/s basis) of a stack of general media
/// between two covers (same convention as `smatrix::stack_rt`). `layers`: (medium, thickness).
pub fn stack_rt_general(
    cover_in: &Medium,
    layers: &[(Medium, f64)],
    cover_out: &Medium,
    wavelength: f64,
    beta: f64,
    phi: f64,
) -> Option<(Mat2, Mat2)> {
    let k0 = 2.0 * std::f64::consts::PI / wavelength;
    let (_, mut f_prev) = eigensystem_of(&cover_in.berreman(beta, phi), phi);
    let mut s = SMatrix::identity();
    for (m, d) in layers {
        let (alpha, f) = eigensystem_of(&m.berreman(beta, phi), phi);
        if alpha[0].is_nan() {
            return None;
        }
        s = s.star(&SMatrix::interface(&f_prev, &f)?)?;
        s = s.star(&SMatrix::propagation(&alpha, k0 * d))?;
        f_prev = f;
    }
    let (_, f_out) = eigensystem_of(&cover_out.berreman(beta, phi), phi);
    s = s.star(&SMatrix::interface(&f_prev, &f_out)?)?;
    Some((s.s11, s.s21))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::berreman;

    #[test]
    fn dielectric_medium_gives_the_usual_berreman_matrix() {
        let c = |x: f64| C::new(x * x, 0.0);
        let eps = Epsilon::from_principal([c(1.5), c(1.6), c(1.8)], 0.3, 0.9, -0.4);
        for &(beta, phi) in &[(0.0, 0.0), (0.4, 0.0), (0.7, 1.1), (0.2, -2.0)] {
            let a = Medium::dielectric(&eps).berreman(beta, phi);
            let b = berreman(&eps, beta, phi);
            for i in 0..4 {
                for j in 0..4 {
                    assert!((a[i][j] - b[i][j]).norm() < 1e-13, "{} {}: {} vs {}", i, j, a[i][j], b[i][j]);
                }
            }
        }
    }

    #[test]
    fn impedance_matched_magnetic_slab_does_not_reflect() {
        // ε = μ = 2.25: index 2.25, but at normal incidence the impedance equals vacuum's
        let vac = Medium::magnetic(C::new(1.0, 0.0), C::new(1.0, 0.0));
        let slab = Medium::magnetic(C::new(2.25, 0.0), C::new(2.25, 0.0));
        let (r, t) = stack_rt_general(&vac, &[(slab, 300.0)], &vac, 550.0, 0.0, 0.0).unwrap();
        assert!(r[0][0].norm() < 1e-12 && r[1][1].norm() < 1e-12);
        let phase = C::from_polar(1.0, 2.0 * std::f64::consts::PI / 550.0 * 300.0 * 2.25);
        assert!((t[0][0] - phase).norm() < 1e-12, "{} vs {}", t[0][0], phase);
    }

    #[test]
    fn magnetic_interface_follows_impedance_fresnel() {
        // normal incidence vacuum → (ε, μ): r = (Z − 1)/(Z + 1), Z = √(μ/ε)
        let vac = Medium::magnetic(C::new(1.0, 0.0), C::new(1.0, 0.0));
        let (eps, mu) = (4.0, 2.0);
        let half = Medium::magnetic(C::new(eps, 0.0), C::new(mu, 0.0));
        let (r, _) = stack_rt_general(&vac, &[], &half, 550.0, 0.0, 0.0).unwrap();
        let z = (mu / eps).sqrt();
        assert!((r[0][0].norm() - ((z - 1.0) / (z + 1.0)).abs()).abs() < 1e-12, "{}", r[0][0]);
    }

    #[test]
    fn chiral_medium_rotates_linear_polarization() {
        // eigen indices n ± κ; a linear polarization turns by κ·k0·d
        let n = 1.5;
        let kappa = 0.01;
        let m = Medium::chiral(C::new(n, 0.0), kappa);
        let (alpha, _) = eigensystem_of(&m.berreman(0.0, 0.0), 0.0);
        let mut fwd: Vec<f64> = alpha.iter().filter(|a| a.re > 0.0).map(|a| a.re).collect();
        fwd.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((fwd[0] - (n - kappa)).abs() < 1e-12 && (fwd[1] - (n + kappa)).abs() < 1e-12, "{:?}", fwd);
        // index-matched covers: no reflection, pure rotation
        let cover = Medium::magnetic(C::new(n * n, 0.0), C::new(1.0, 0.0));
        let d = 5000.0;
        let wl = 550.0;
        let (_, t) = stack_rt_general(&cover, &[(m, d)], &cover, wl, 0.0, 0.0).unwrap();
        let angle = kappa * 2.0 * std::f64::consts::PI / wl * d;
        // x in → (cos, ±sin) out, up to a common phase
        let (tx, ty) = (t[0][0], t[1][0]);
        assert!((tx.norm() - angle.cos().abs()).abs() < 1e-9, "{} {}", tx.norm(), angle.cos());
        assert!((ty.norm() - angle.sin().abs()).abs() < 1e-9);
        assert!((tx * ty.conj()).im.abs() < 1e-9, "the output stays linear");
    }
}
