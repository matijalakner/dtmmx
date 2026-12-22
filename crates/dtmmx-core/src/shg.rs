//! Second-harmonic generation in 1D stacks (as in dtmm2), with all reflections of both
//! waves, in the undepleted-pump approximation.
//!
//! Conventions (Boyd): real fields E(t) = E·e^{−iωt} + c.c., intensity I = 2nε0c|E|²,
//! nonlinear polarization P_i(2ω) = ε0·Σ χ_ijk·E_j(ω)·E_k(ω) with χ_ijk = 2·d_ijk (m/V).
//! Lengths in nm, fields in V/m, intensities in W/m².
//!
//! 1. The fundamental is solved exactly through the stack (4x4, reflections included).
//! 2. In each layer it is a sum of eigenmodes c_j·F_j·e^{i·k1·α_j·z}, so P(2ω) is a sum of
//!    terms e^{i·k1(α_j + α_l)·z}.
//! 3. The second harmonic obeys dm/dz = i·k2·(Δ2·m + s(P)), where s is the source that P
//!    adds to Maxwell's equations (it enters like ε·E in D). In the SH eigenmode basis each
//!    term integrates in closed form over the layer, so there is no discretization in z
//!    beyond the layers themselves.
//! 4. The generated field is matched to the covers (nothing comes in from outside at 2ω),
//!    which gives the SH leaving through the top (reflected) and the bottom (transmitted).

use crate::modes::eigensystem;
use crate::stack::{inv2, Mat2};
use crate::{inv4, matmul4, matvec4, Epsilon, Mat4, C, ZERO};
use std::f64::consts::PI;

/// Impedance of free space (Ω).
pub const Z0: f64 = 376.730313668;

/// One layer for SHG: dielectric tensors at ω and 2ω, χ(2) in the lab frame (m/V), thickness.
#[derive(Clone, Copy, Debug)]
pub struct ShgLayer {
    pub eps_w: Epsilon,
    pub eps_2w: Epsilon,
    pub chi: [[[f64; 3]; 3]; 3],
    pub thickness: f64,
}

/// Results: intensities (W/m²) of the fundamental and the SH leaving the stack, and the
/// transverse E fields (Ex, Ey) of the SH leaving through the top (reflected) and bottom.
#[derive(Clone, Copy, Debug)]
pub struct ShgResult {
    pub fundamental_r: f64,
    pub fundamental_t: f64,
    pub shg_r: f64,
    pub shg_t: f64,
    pub shg_field_r: [C; 2],
    pub shg_field_t: [C; 2],
}

const FWD: [usize; 2] = [0, 2];
const BWD: [usize; 2] = [1, 3];

fn block(a: &Mat4, rows: [usize; 2], cols: [usize; 2]) -> Mat2 {
    [[a[rows[0]][cols[0]], a[rows[0]][cols[1]]], [a[rows[1]][cols[0]], a[rows[1]][cols[1]]]]
}

fn mv2(a: &Mat2, v: &[C; 2]) -> [C; 2] {
    [a[0][0] * v[0] + a[0][1] * v[1], a[1][0] * v[0] + a[1][1] * v[1]]
}

/// Row vector giving Ez from m = (Ex, Hy, Ey, Hx) (same as in `berreman`).
fn ez_row(eps: &Epsilon, beta: f64, phi: f64) -> [C; 4] {
    let e = &eps.t;
    let (kx, ky) = (C::new(beta * phi.cos(), 0.0), C::new(beta * phi.sin(), 0.0));
    let ezz = e[2][2];
    [-e[2][0] / ezz, -kx / ezz, -e[2][1] / ezz, ky / ezz]
}

/// The source vector that a polarization p (= P/ε0) adds to dm/dz = i(Δm + s).
fn source(eps: &Epsilon, beta: f64, phi: f64, p: &[C; 3]) -> [C; 4] {
    let e = &eps.t;
    let (kx, ky) = (C::new(beta * phi.cos(), 0.0), C::new(beta * phi.sin(), 0.0));
    let dez = -p[2] / e[2][2];
    [kx * dez, p[0] + e[0][2] * dez, ky * dez, -p[1] - e[1][2] * dez]
}

fn transfer(alpha: &[C; 4], f: &Mat4, f_inv: &Mat4, kd: f64) -> Mat4 {
    let mut fp = *f;
    for j in 0..4 {
        let ph = (C::i() * alpha[j] * kd).exp();
        for row in fp.iter_mut() {
            row[j] *= ph;
        }
    }
    matmul4(&fp, f_inv)
}

/// SHG of a plane wave (Jones vector `jones` of the incident E field, intensity `intensity`)
/// through `layers` between isotropic-or-not covers given at ω and 2ω.
#[allow(clippy::too_many_arguments)]
pub fn shg_1d(
    cover_in: (&Epsilon, &Epsilon),
    layers: &[ShgLayer],
    cover_out: (&Epsilon, &Epsilon),
    wavelength: f64,
    beta: f64,
    phi: f64,
    jones: [C; 2],
    intensity: f64,
) -> Option<ShgResult> {
    let k1 = 2.0 * PI / wavelength;
    let k2 = 2.0 * k1;
    // --- covers
    let (_, fin1) = eigensystem(cover_in.0, beta, phi);
    let (_, fout1) = eigensystem(cover_out.0, beta, phi);
    let (_, fin2) = eigensystem(cover_in.1, beta, phi);
    let (_, fout2) = eigensystem(cover_out.1, beta, phi);
    // --- layer modes and transfer matrices
    struct L {
        a1: [C; 4],
        f1: Mat4,
        f1i: Mat4,
        a2: [C; 4],
        f2: Mat4,
        f2i: Mat4,
        t1: Mat4,
        t2: Mat4,
    }
    let mut ls = Vec::with_capacity(layers.len());
    let (mut m1, mut m2) = (crate::eye4(), crate::eye4());
    for l in layers {
        let (a1, f1) = eigensystem(&l.eps_w, beta, phi);
        let (a2, f2) = eigensystem(&l.eps_2w, beta, phi);
        let (f1i, f2i) = (inv4(&f1)?, inv4(&f2)?);
        let t1 = transfer(&a1, &f1, &f1i, k1 * l.thickness);
        let t2 = transfer(&a2, &f2, &f2i, k2 * l.thickness);
        m1 = matmul4(&t1, &m1);
        m2 = matmul4(&t2, &m2);
        ls.push(L { a1, f1, f1i, a2, f2, f2i, t1, t2 });
    }
    // --- fundamental: incoming amplitudes a, reflected r, transmitted t
    let e_in = [[fin1[0][0], fin1[0][2]], [fin1[2][0], fin1[2][2]]];
    let mut a = mv2(&inv2(&e_in)?, &jones);
    let power: f64 = a.iter().map(|x| x.norm_sqr()).sum();
    // modes have |S_z| = 1 with S_z = ½Re(Ex·H̃y* − Ey·H̃x*), and I = 4·S_z/Z0
    let scale = (intensity * Z0 / 4.0 / power).sqrt();
    a = [a[0] * scale, a[1] * scale];
    let g1 = matmul4(&inv4(&fout1)?, &matmul4(&m1, &fin1));
    let r = {
        let rhs = mv2(&block(&g1, BWD, FWD), &a);
        let x = mv2(&inv2(&block(&g1, BWD, BWD))?, &rhs);
        [-x[0], -x[1]]
    };
    let t = {
        let u = mv2(&block(&g1, FWD, FWD), &a);
        let v = mv2(&block(&g1, FWD, BWD), &r);
        [u[0] + v[0], u[1] + v[1]]
    };
    let mut m_top = matvec4(&fin1, &[a[0], r[0], a[1], r[1]]);
    // --- second harmonic generated in each layer, propagated to the exit
    let mut g = [ZERO; 4]; // particular solution at the bottom of the stack
    for (l, spec) in ls.iter().zip(layers) {
        let c = matvec4(&l.f1i, &m_top);
        let ez1 = ez_row(&spec.eps_w, beta, phi);
        // full E vector of each fundamental mode
        let e_mode: Vec<[C; 3]> = (0..4)
            .map(|j| {
                let col = [l.f1[0][j], l.f1[1][j], l.f1[2][j], l.f1[3][j]];
                let ez: C = (0..4).map(|k| ez1[k] * col[k]).sum();
                [col[0], col[2], ez]
            })
            .collect();
        let d = spec.thickness;
        let mut b = [ZERO; 4]; // SH mode amplitudes generated in this layer, at its bottom
        for j in 0..4 {
            for k in 0..4 {
                let amp = c[j] * c[k];
                if amp.norm() == 0.0 {
                    continue;
                }
                let mut p = [ZERO; 3];
                for (i, pi) in p.iter_mut().enumerate() {
                    for (u, eu) in e_mode[j].iter().enumerate() {
                        for (v, ev) in e_mode[k].iter().enumerate() {
                            *pi += spec.chi[i][u][v] * eu * ev;
                        }
                    }
                }
                let s = matvec4(&l.f2i, &source(&spec.eps_2w, beta, phi, &p));
                let q = (l.a1[j] + l.a1[k]) * k1;
                for m in 0..4 {
                    let delta = q - l.a2[m] * k2;
                    let x = C::i() * delta * d;
                    let integral = if x.norm() < 1e-8 { C::new(d, 0.0) * (1.0 + x / 2.0) } else { (x.exp() - 1.0) / (C::i() * delta) };
                    b[m] += C::i() * k2 * amp * s[m] * (C::i() * l.a2[m] * k2 * d).exp() * integral;
                }
            }
        }
        g = matvec4(&l.t2, &g);
        let gen = matvec4(&l.f2, &b);
        for i in 0..4 {
            g[i] += gen[i];
        }
        m_top = matvec4(&l.t1, &m_top);
    }
    // --- match the SH to the covers: m_exit = M2·F2in·(0, r2) + g = F2out·(t2, 0)
    let g2 = matmul4(&inv4(&fout2)?, &matmul4(&m2, &fin2));
    let h = matvec4(&inv4(&fout2)?, &g);
    let hb = [h[BWD[0]], h[BWD[1]]];
    let hf = [h[FWD[0]], h[FWD[1]]];
    let r2 = {
        let x = mv2(&inv2(&block(&g2, BWD, BWD))?, &hb);
        [-x[0], -x[1]]
    };
    let t2 = {
        let v = mv2(&block(&g2, FWD, BWD), &r2);
        [hf[0] + v[0], hf[1] + v[1]]
    };
    let field = |f: &Mat4, cols: [usize; 2], amp: [C; 2]| {
        [f[0][cols[0]] * amp[0] + f[0][cols[1]] * amp[1], f[2][cols[0]] * amp[0] + f[2][cols[1]] * amp[1]]
    };
    let inten = |x: [C; 2]| 4.0 / Z0 * (x[0].norm_sqr() + x[1].norm_sqr());
    Some(ShgResult {
        fundamental_r: inten(r),
        fundamental_t: inten(t),
        shg_r: inten(r2),
        shg_t: inten(t2),
        shg_field_r: field(&fin2, BWD, r2),
        shg_field_t: field(&fout2, FWD, t2),
    })
}

/// χ(2) (= 2d, m/V) of a uniaxial polar medium with its polar axis along the unit vector n
/// (C∞v symmetry, e.g. a ferroelectric nematic): d33 along n, d31 and d15 across.
pub fn chi_uniaxial(n: [f64; 3], d33: f64, d31: f64, d15: f64) -> [[[f64; 3]; 3]; 3] {
    let delta = |i: usize, j: usize| if i == j { 1.0 } else { 0.0 };
    let mut chi = [[[0.0; 3]; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                let d = d33 * n[i] * n[j] * n[k]
                    + d31 * n[i] * (delta(j, k) - n[j] * n[k])
                    + d15 * ((delta(i, j) - n[i] * n[j]) * n[k] + (delta(i, k) - n[i] * n[k]) * n[j]);
                chi[i][j][k] = 2.0 * d;
            }
        }
    }
    chi
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS0: f64 = 8.8541878128e-12;
    const C0: f64 = 299_792_458.0;

    /// Boyd's undepleted result for a slab of thickness L (all SI):
    ///   I(2ω) = 8π²·d²·I²·L²·sinc²(ΔkL/2) / (ε0·c·n_ω²·n_2ω·λ²),   Δk = 4π(n_2ω − n_ω)/λ
    fn boyd(d: f64, i: f64, l: f64, nw: f64, n2w: f64, wl: f64) -> f64 {
        let dk = 4.0 * PI * (n2w - nw) / wl;
        let x = dk * l / 2.0;
        let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
        8.0 * PI * PI * d * d * i * i * l * l * sinc * sinc / (EPS0 * C0 * nw * nw * n2w * wl * wl)
    }

    #[test]
    fn isotropic_slab_follows_boyd() {
        let (nw, n2w, wl, d33) = (1.5, 1.52, 1064.0, 10e-12);
        let eps_w = Epsilon::isotropic(nw);
        let eps_2w = Epsilon::isotropic(n2w);
        let chi = chi_uniaxial([1.0, 0.0, 0.0], d33, 0.0, 0.0);
        let intensity = 1e13; // 1 GW/cm²
        // index-matched covers at both frequencies: no reflections, Boyd's assumptions.
        // The coherence length is λ/(4Δn) = 13.3 µm: SH grows to 13.3 µm, vanishes at 26.6 µm
        let peak = boyd(d33, intensity, 13_300e-9, nw, n2w, wl * 1e-9);
        for &l in &[2_000.0, 10_000.0, 13_300.0, 26_600.0, 40_000.0] {
            let layer = ShgLayer { eps_w, eps_2w, chi, thickness: l };
            let res = shg_1d((&eps_w, &eps_2w), &[layer], (&eps_w, &eps_2w), wl, 0.0, 0.0,
                             [C::new(1.0, 0.0), ZERO], intensity).unwrap();
            let expected = boyd(d33, intensity, l * 1e-9, nw, n2w, wl * 1e-9);
            assert!((res.shg_t - expected).abs() < 1e-3 * peak, "L = {}: {} vs {}", l, res.shg_t, expected);
            assert!(res.shg_r < 1e-3 * res.shg_t, "backward SH is phase mismatched");
            assert!((res.fundamental_t / intensity - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn splitting_a_layer_changes_nothing() {
        // the integration over z is exact inside a layer
        let eps_w = Epsilon::isotropic(1.5);
        let eps_2w = Epsilon::isotropic(1.53);
        let chi = chi_uniaxial([0.6, 0.0, 0.8], 5e-12, 1e-12, 1e-12);
        let one = ShgLayer { eps_w, eps_2w, chi, thickness: 9000.0 };
        let third = ShgLayer { thickness: 3000.0, ..one };
        let air = Epsilon::isotropic(1.0);
        let a = shg_1d((&air, &air), &[one], (&air, &air), 800.0, 0.3, 0.2, [C::new(0.6, 0.0), C::new(0.0, 0.8)], 1e12).unwrap();
        let b = shg_1d((&air, &air), &[third; 3], (&air, &air), 800.0, 0.3, 0.2, [C::new(0.6, 0.0), C::new(0.0, 0.8)], 1e12).unwrap();
        assert!((a.shg_t / b.shg_t - 1.0).abs() < 1e-9 && (a.shg_r / b.shg_r - 1.0).abs() < 1e-9);
    }

    #[test]
    fn centrosymmetric_orientation_cancels() {
        // two equal layers with opposite polar axes, each a whole number of coherence
        // lengths... simplest check: opposite axes in two halves of a phase-matched slab
        // generate fields of opposite sign that cancel exactly
        let eps = Epsilon::isotropic(1.5);
        let up = ShgLayer { eps_w: eps, eps_2w: eps, chi: chi_uniaxial([1.0, 0.0, 0.0], 5e-12, 0.0, 0.0), thickness: 5000.0 };
        let down = ShgLayer { chi: chi_uniaxial([-1.0, 0.0, 0.0], 5e-12, 0.0, 0.0), ..up };
        let res = shg_1d((&eps, &eps), &[up, down], (&eps, &eps), 1000.0, 0.0, 0.0, [C::new(1.0, 0.0), ZERO], 1e12).unwrap();
        let single = shg_1d((&eps, &eps), &[up], (&eps, &eps), 1000.0, 0.0, 0.0, [C::new(1.0, 0.0), ZERO], 1e12).unwrap();
        assert!(res.shg_t < 1e-20 * single.shg_t.max(1.0), "{}", res.shg_t);
    }
}
