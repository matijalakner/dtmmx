//! Fresnel interfaces between two (possibly anisotropic) media, plane wave by plane wave.

use crate::diffraction::{fft2, fft_k};
use crate::modes::eigensystem;
use crate::stack::{inv2, Mat2};
use crate::{Epsilon, C, ZERO};
use ndarray::{Array3, Axis};
use std::f64::consts::PI;

/// Helpers
fn mul2(a: &Mat2, b: &Mat2) -> Mat2 {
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

fn add2(a: &Mat2, b: &Mat2) -> Mat2 {
    [[a[0][0] + b[0][0], a[0][1] + b[0][1]], [a[1][0] + b[1][0], a[1][1] + b[1][1]]]
}

/// Mode columns for one direction: forward (p+, s+) = (0, 2), backward (p−, s−) = (1, 3).
fn cols(forward: bool) -> [usize; 2] {
    if forward { [0, 2] } else { [1, 3] }
}

/// Transmission and reflection Jones matrices of the interface A -> B for one plane wave
/// travelling in the direction `forward` (true: +z, B below A ; false: -z, B below A).
/// Returns (T, R): E_transmitted = T * E_in, E_reflected = R * E_in (in A).
pub fn interface_jones(a: &Epsilon, b:  &Epsilon, beta: f64, phi: f64, forward: bool) -> Option<(Mat2, Mat2)> {
    let (_, fa) = eigensystem(a, beta, phi);
    let (_, fb) = eigensystem(b, beta, phi);
    let g = crate::matmul4(&crate::inv4(&fb)?, &fa);
    let (i, o) = (cols(forward), cols(!forward));
    let block = |rows: [usize; 2], cs: [usize; 2]| -> Mat2 {
        [[g[rows[0]][cs[0]], g[rows[0]][cs[1]]], [g[rows[1]][cs[0]], g[rows[1]][cs[1]]]]
    };
    let (g_ii, g_io, g_oi, g_oo) = (block(i, i), block(i, o), block(o, i), block(o, o));
    let r_modes = mul2(&inv2(&g_oo)?, &g_oi);
    let r_modes = [[-r_modes[0][0], -r_modes[0][1]], [-r_modes[1][0], -r_modes[1][1]]];
    let t_modes: Mat2 = add2(&g_ii, &mul2(&g_io, &r_modes));

    // to and from the transverse E field of each set of modes
    let e = |f: &crate::Mat4, c: [usize; 2]| -> Mat2 { [[f[0][c[0]], f[0][c[1]]], [f[2][c[0]], f[2][c[1]]]] };
    let ea_in_inv = inv2(&e(&fa, i))?;
    let t = mul2(&e(&fb, i), &mul2(&t_modes, &ea_in_inv));
    let r = mul2(&e(&fa, o), &mul2(&r_modes, &ea_in_inv));
    Some((t, r))
} 

/// Applies the interface A -> B to a field (2, ny, nx) of waves trvelling in direction
/// `forward`. The field becomes the transmitted onn; the reflected  one is returned.
/// Plane waves with beta >= betamax * n_low(A) are removed from both.
#[allow(clippy::too_many_arguments)]
pub fn apply_interface(
    field: &mut Array3<C>,
    pixelsize: f64,
    wavelength: f64,
    a: &Epsilon,
    b: &Epsilon,
    forward: bool,
    betamax: f64,
) -> Option<Array3<C>> {
    use rayon::prelude::*;
    let (_, ny, nx) = field.dim();
    let k0 = 2.0 * PI / wavelength;
    let (kx, ky) = (fft_k(nx, pixelsize), fft_k(ny, pixelsize));
    let cutoff = betamax * a.lowest_index();
    let grid: Vec<Option<(Mat2, Mat2)>> = (0..ny*nx)
        .into_par_iter()
        .map(|idx| {
            let (iy, ix) = (idx / nx, idx % nx);
            let beta = (kx[ix] * kx[ix] + ky[iy] * ky[iy]).sqrt() / k0;
            if beta >= cutoff {
                return Some(([[ZERO; 2];2], [[ZERO; 2]; 2]));
            }
            interface_jones(a, b, beta, ky[iy].atan2(kx[ix]), forward)
        })
        .collect();
    let mut ex = field.index_axis(Axis(0), 0).to_owned();
    let mut ey = field.index_axis(Axis(0), 1).to_owned();
    fft2(&mut ex, false);
    fft2(&mut ey, false);
    let (mut rx, mut ry) = (ex.clone(), ey.clone());
    for iy in 0..ny {
        for ix in 0..nx {
            let (t, r) = grid[iy * nx + ix]?;
            let (u, v) = (ex[[iy, ix]], ey[[iy, ix]]);
            ex[[iy, ix]] = t[0][0] * u + t[0][1] * v;
            ey[[iy, ix]] = t[1][0] * u + t[1][1] * v;
            rx[[iy, ix]] = r[0][0] * u + r[0][1] * v;
            ry[[iy, ix]] = r[1][0] * u + r[1][1] * v;
        }
    }
    for a in [&mut ex, &mut ey, &mut rx, &mut ry] {
        fft2(a, true);
    }
    field.index_axis_mut(Axis(0), 0).assign(&ex);
    field.index_axis_mut(Axis(0), 1).assign(&ey);
    let mut reflected = Array3::zeros(field.raw_dim());
    reflected.index_axis_mut(Axis(0), 0).assign(&rx);
    reflected.index_axis_mut(Axis(0), 1).assign(&ry);
    Some(reflected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modes::poynting_z;

    fn close(a: C, b: C, tol: f64) -> bool { (a - b).norm() < tol }

    #[test]
    fn normal_incidence_fresnel() {
        let (n1, n2) = (1.0, 1.5);
        let (a, b) = (Epsilon::isotropic(n1), Epsilon::isotropic(n2));
        let (t, r) = interface_jones(&a, &b, 0.0, 0.0, true).unwrap();
        let (te, re) = (2.0 * n1 / (n1 + n2), (n1 - n2) / (n1 + n2));
        for k in 0..2 {
            assert!(close(t[k][k], C::new(te, 0.0), 1e-12), "{:?}", t);
            assert!(close(r[k][k], C::new(re, 0.0), 1e-12), "{:?}", r);
        }
        assert!(t[0][1].norm() < 1e-12 && r[0][1].norm() < 1e-12);
    }

    #[test]
    fn oblique_incidence_conserves_energy_both_ways() {
        // anisotropic B, oblique incidence, both directions: R + T = 1 for each mode
        let a = Epsilon::isotropic(1.33);
        let c = |x: f64| C::new(x * x, 0.0);
        let b = Epsilon::from_principal([c(1.5), c(1.5), c(1.7)], 0.0, 0.7, 0.3);
        for &forward in &[true, false] {
            let (t, r) = interface_jones(&a, &b, 0.5, 0.4, forward).unwrap();
            let (_, fa) = eigensystem(&a, 0.5, 0.4);
            let (_, fb) = eigensystem(&b, 0.5, 0.4);
            let (i, o) = (cols(forward), cols(!forward));
            for m in 0..2 {
                let ein = [fa[0][i[m]], fa[2][i[m]]];   // incoming unit-power mode m of A
                let apply = |j: &Mat2| [j[0][0] * ein[0] + j[0][1] * ein[1], j[1][0] * ein[0] + j[1][1] * ein[1]];
                // decompose an outgoing E field into modes and sum their powers
                let power = |f: &crate::Mat4, c: [usize; 2], e2: [C; 2]| {
                    let ef = [[f[0][c[0]], f[0][c[1]]], [f[2][c[0]], f[2][c[1]]]];
                    let inv = inv2(&ef).unwrap();
                    let amp = [inv[0][0] * e2[0] + inv[0][1] * e2[1], inv[1][0] * e2[0] + inv[1][1] * e2[1]];
                    let mut v = [ZERO; 4];
                    for (k, &cc) in c.iter().enumerate() {
                        for row in 0..4 {
                            v[row] += f[row][cc] * amp[k];
                        }
                    }
                    poynting_z(&v).abs()
                };
                let pt = power(&fb, i, apply(&t));
                let pr = power(&fa, o, apply(&r));
                assert!((pt + pr - 1.0).abs() < 1e-10, "forward {} mode {}: {} + {}", forward, m, pt, pr);
            }
        }
    }

    #[test]
    fn stokes_relations() {
        // r_BA = −r_AB and t_AB·t_BA = 1 − r_AB²
        let (a, b) = (Epsilon::isotropic(1.0), Epsilon::isotropic(1.6));
        let (tab, rab) = interface_jones(&a, &b, 0.0, 0.0, true).unwrap();
        let (tba, rba) = interface_jones(&b, &a, 0.0, 0.0, false).unwrap();
        assert!(close(rba[0][0], -rab[0][0], 1e-12));
        assert!(close(tab[0][0] * tba[0][0], C::new(1.0, 0.0) - rab[0][0] * rab[0][0], 1e-12));
    }
}