//! Relaxing a liquid-crystal oreientation field: Landau-de Gennes Q-tensor,
//! one elastic constant, gradient flow (the director field the optics needs).
//! 
//! Q is symmetric and traceless; it is stored by its 5 independent components
//! (Qxx, Qxy, Qxz, Qyy, Qyz), with Qzz = -Qxx -Qyy.
//! Free energy density (dimensionless):
//!   f = a/2·tr Q² − b/3·tr Q³ + c/4·(tr Q²)² + ξ²/2·|∇Q|²
//! and the gradient flow is ∂Q/∂t = −δF/δQ (made traceless).

use ndarray::{Array3, Array4, Axis, Zip};

/// Material and numerical parameters of the relaxation.
#[derive(Clone, Copy, Debug)]
pub struct QParams {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub l2: f64,
    pub l3: f64,
    pub xi: f64,      // elastic length ξ (same unit as the grid spacings)
    pub h: [f64; 3],  // grid spacings (hz, hy, hx)
}

impl QParams {
    pub fn new(a: f64, b: f64, c: f64, xi: f64, h: [f64; 3]) -> QParams {
        QParams { a, b, c, xi, h, l2: 0.0, l3: 0.0 }
    }

    /// Sets l2, l3 from K11 : K22 : K33 (any unit, only ratios matter).
    pub fn with_frank(mut self, k11: f64, k22: f64, k33: f64) -> QParams {
        let s = self.s_eq();                 // order parameter S of the uniform nematic
        let l1 = 3.0 * k22 - k11 + k33;      // ∝ L1 (the 1/(6S²) cancels in the ratios)
        self.l2 = 6.0 * (k11 - k22) / l1;
        self.l3 = 3.0 * (k33 - k11) / (s * l1);
        self
    }
    
    /// K11, K22, K33 in units of 2S²L1 (so the one-constant model gives [1, 1, 1]).
    pub fn frank(&self) -> [f64; 3] { 
        let s = self.s_eq();
        let k11 = 1.0 + self.l2 / 2.0 - s * self.l3 / 3.0;
        let k22 = 1.0 - s * self.l3 / 3.0;
        let k33 = 1.0 + self.l2 / 2.0 + 2.0 * s * self.l3 / 3.0;
        [k11, k22, k33]  
    }

    /// Scalar order parameter of the uniform nematic, Q = S(n⊗n − I/3).
    pub fn s_eq(&self) -> f64 {
        let (a, b, c) = (self.a, self.b, self.c);
        (b + (b*b - 24.0 * a * c).sqrt()) / (4.0 * c)
    }

    /// Largest stable explicit time step.
    pub fn max_dt(&self) -> f64 {
        let k: f64 = self.h.iter().map(|h| 1.0 / (h * h)).sum();
        let stiffest = 1.0 + self.l2.abs() + 2.0 * self.l3.abs() * self.s_eq();
        0.9 / (2.0 * stiffest * self.xi * self.xi * k + self.a.abs() + 1.0)
    }
}

/// Full 3x3 matrix from the 5 stored components.
fn full(q: &[f64]) -> [[f64; 3]; 3] {
    let (xx, xy, xz, yy, yz) = (q[0], q[1], q[2], q[3], q[4]);
    [[xx, xy, xz], [xy, yy, yz], [xz, yz, -xx - yy]]
}

/// −∂f_bulk/∂Q, projected to symmetric traceless, as 5 components.
fn bulk_force(q: &[f64], p: &QParams) -> [f64; 5] {
    let m = full(q);
    let mut m2 = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                m2[i][j] += m[i][k] * m[k][j];
            }
        }
    }
    let tr2 = m2[0][0] + m2[1][1] + m2[2][2];
    // ∂f/∂Q = a·Q − b·(Q² − tr Q²/3·I) + c·tr Q²·Q
    let g = |i: usize, j: usize| {
        let delta = if i == j { tr2 / 3.0 } else { 0.0 };
        p.a * m[i][j] - p.b * (m2[i][j] - delta) + p.c * tr2 * m[i][j]
    };
    [-g(0, 0), -g(0, 1), -g(0, 2), -g(1, 1), -g(1, 2)]
}

/// Symmetric traceless part of a 3x3 matrix, as 5 components (xx, xy, xz, yy, yz).
fn project(g: &[[f64; 3]; 3]) -> [f64; 5] {
    let tr = g[0][0] + g[1][1] + g[2][2];
    let d = |i: usize, j: usize| {
        let delta = if i == j { tr / 3.0 } else { 0.0 };
        0.5 * (g[i][j] + g[j][i]) - delta
    };
    [d(0, 0), d(0, 1), d(0, 2), d(1, 1), d(1, 2)]
}

/// Centred-diffrence neighbours along x, y, z (tensor index order):
/// periodic in x and y, one-sided at the z walls.
/// Returns (index+, index-, 1/distance).
fn neighbours(k: usize, i: usize, j: usize, dims: (usize, usize, usize), h: [f64; 3]) -> [([usize; 3], [usize; 3], f64); 3] {
    let (nz, ny, nx) = dims;
    let [hz, hy, hx] = h;
    let (kp, km) = ((k + 1).min(nz - 1), k.saturating_sub(1));
    let inv_z = if kp == km { 0.0 } else { 1.0 / ((kp - km) as f64 * hz) };
    [
        ([k, i, (j + 1) % nx], [k, i, (j + nx - 1) % nx], if nx > 1 { 0.5 / hx } else { 0.0 }),
        ([k, (i + 1) % ny, j], [k, (i + ny - 1) % ny, j], if ny > 1 { 0.5 / hy } else { 0.0 }),
        ([kp, i, j], [km, i, j], inv_z),
    ]
} 

/// g[l][a][b] = ∂_l Q_ab at one voxel (l = x, y, z).
fn gradient(q: &Array4<f64>, k: usize, i: usize, j: usize, h: [f64; 3]) -> [[[f64; 3]; 3]; 3] {
    let (nz, ny, nx, _) = q.dim();
    let mut g = [[[0.0; 3]; 3]; 3];
    for (l, (p, m, w)) in neighbours(k, i, j, (nz, ny, nx), h).into_iter().enumerate() {
        let qp = full(q.slice(ndarray::s![p[0], p[1], p[2], ..]).as_slice().unwrap());
        let qm = full(q.slice(ndarray::s![m[0], m[1], m[2], ..]).as_slice().unwrap());
        for a in 0..3 {
            for b in 0..3 {
                g[l][a][b] = (qp[a][b] - qm[a][b]) * w;
            }
        }
    }
    g
}

/// Π_kab = L2·δ_kb·(∂mQam) + L3·Qkl·∂lQab at every voxel, flattened as [k*9 + a*3 + b].
fn flux(q: &Array4<f64>, p: &QParams) -> Array4<f64> {
    let (nz, ny, nx, _) = q.dim();
    let (l2, l3) = (p.l2 * p.xi*p.xi, p.l3 * p.xi*p.xi);
    let mut pi = Array4::zeros((nz, ny, nx, 27));
    Zip::indexed(pi.lanes_mut(Axis(3))).par_for_each(|(k, i, j), mut out| {
        let g = gradient(q, k, i, j, p.h);
        let m = full(q.slice(ndarray::s![k, i, j, ..]).as_slice().unwrap());
        let v: [f64; 3] = std::array::from_fn(|a| (0..3).map(|c| g[c][a][c]).sum());
        for kk in 0..3 {
            for a in 0..3 {
                for b in 0..3 {
                    let mut x = if kk == b { l2 * v[a] } else { 0.0 };
                    x += l3 * (0..3).map(|l| m[kk][l] * g[l][a][b]).sum::<f64>();
                    out[kk * 9 + a * 3 + b] = x;
                }
            }
        }
    });
    pi
}

/// Relaxes `q` (shape (nz, ny, nx, 5)) for `steps` explicit time steps of size `dt`.
/// Voxels where `fixed` is true keep their value (anchoring, solid objects).
/// Periodic in x and y; in z the first and last layers must be fixed (the cell walls).
/// Returns the largest change of any component in the last step (a convergence measure).
pub fn relax(q: &mut Array4<f64>, fixed: &Array3<bool>, p: &QParams, dt: f64, steps: usize) -> f64 {
    let (nz, ny, nx, _) = q.dim();
    let [hz, hy, hx] = p.h;
    let (wz, wy, wx) = (p.xi * p.xi / (hz * hz), p.xi * p.xi / (hy * hy), p.xi * p.xi / (hx * hx));
    let mut next = q.clone();
    let mut change = 0.0;
    let three = p.l2 != 0.0 || p.l3 != 0.0;
    let l3 = p.l3 * p.xi * p.xi;
    for _ in 0..steps {
        {
            let cur = &*q;
            let pi = if three { flux(cur, p) } else { Array4::zeros((1, 1, 1, 27)) };
            Zip::indexed(next.lanes_mut(Axis(3))).par_for_each(|(k, i, j), mut out| {
                if fixed[[k, i, j]] { return; }
                let (kp, km) = ((k + 1).min(nz - 1), k.saturating_sub(1));
                let (ip, im) = ((i + 1) % ny, (i + ny - 1) % ny);
                let (jp, jm) = ((j + 1) % nx, (j + ny - 1) % nx);
                let here = cur.slice(ndarray::s![k, i, j, ..]);
                let mut force = bulk_force(here.as_slice().unwrap(), p);
                if three {
                    let g = gradient(cur, k, i, j, p.h);
                    let mut t = [[0.0; 3]; 3];
                    // ∂k Π_kab: centred difference of the flux
                    for (kk, (pp, mm, w)) in neighbours(k, i, j, (nz, ny, nx), p.h).into_iter().enumerate() {
                        for a in 0..3 {
                            for b in 0..3 {
                                let c = kk * 9 + a * 3 + b;
                                t[a][b] += (pi[[pp[0], pp[1], pp[2], c]] - pi[[mm[0], mm[1], mm[2], c]]) * w;
                            }
                        }
                    }
                    for a in 0..3 {
                        for b in 0..3 {
                            let mut dfdq = 0.0;       
                            for c in 0..3 {
                                for d in 0..3 {
                                    dfdq += g[a][c][d] * g[b][c][d];
                                }
                            }
                            t[a][b] -= 0.5 * l3 * dfdq;
                        }
                    }
                    
                    let e = project(&t);
                    for c in 0..5 {
                        force[c] += e[c];
                    }
                }
                for c in 0..5 {
                    let q0 = cur[[k, i, j, c]];
                    let lap = wz * (cur[[kp, i, j, c]] + cur[[km, i, j, c]] - 2.0 * q0)
                            + wy * (cur[[k, ip, j, c]] + cur[[k, im, j, c]] - 2.0 * q0)
                            + wx * (cur[[k, i, jp, c]] + cur[[k, i, jm, c]] - 2.0 * q0);
                    out[c] = q0 + dt* (lap + force[c]);
                }
            });
        }
        change = Zip::from(&*q).and(&next).fold(0.0f64, |m, a, b| m.max((a - b).abs()));
        std::mem::swap(q, &mut next);
    }
    change
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_3;

    fn params(h: f64) -> QParams {
        QParams::new(-1.0, 1.0, 4.0, h, [h, h, h])
    }

    /// Q of a director n at order S, as 5 components.
    fn q_of(n: [f64; 3], s: f64) -> [f64; 5] {
        let m = |i: usize, j: usize| s * (n[i] * n[j] - if i == j { 1.0 / 3.0 } else { 0.0 });
        [m(0, 0), m(0, 1), m(0, 2), m(1, 1), m(1, 2)]
    }

    fn cell(nz: usize, top: [f64; 3], bottom: [f64; 3], p: &QParams) -> (Array4<f64>, Array3<bool>) {
        let s = p.s_eq();
        let mut q = Array4::zeros((nz, 2, 2, 5));
        let mut fixed = Array3::from_elem((nz, 2, 2), false);
        for k in 0..nz {
            // start from a uniform nematic along the top direction
            let v = if k == nz - 1 { q_of(bottom, s) } else { q_of(top, s) };
            for i in 0..2 {
                for j in 0..2 {
                    for c in 0..5 {
                        q[[k, i, j, c]] = v[c];
                    }
                }
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                fixed[[0, i, j]] = true;
                fixed[[nz - 1, i, j]] = true;
            }
        }
        (q, fixed)
    }

    #[test]
    fn uniform_nematic_is_an_equilibrium() {
        let p = params(1.0);
        let (mut q, fixed) = cell(8, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], &p);
        let start = q.clone();
        relax(&mut q, &fixed, &p, p.max_dt(), 200);
        assert!(q.iter().zip(start.iter()).all(|(a, b)| (a - b).abs() < 1e-12));
    }

    #[test]
    fn twisted_cell_relaxes_to_a_linear_twist() {
        // one elastic constant: the equilibrium twist angle is linear in z.
        // (60°, not 90°: a 90° twist could turn either way, and a start that is
        // exactly symmetric between the two would get stuck in between)
        let p = params(1.0);
        let nz = 21;
        let total = FRAC_PI_3;
        let (mut q, fixed) = cell(nz, [1.0, 0.0, 0.0], [total.cos(), total.sin(), 0.0], &p);
        let change = relax(&mut q, &fixed, &p, p.max_dt(), 20_000);
        assert!(change < 1e-9, "not converged: {}", change);
        for k in 0..nz {
            // in-plane director angle from Q: tan 2φ = 2Qxy / (Qxx − Qyy)
            let (xx, xy, yy) = (q[[k, 0, 0, 0]], q[[k, 0, 0, 1]], q[[k, 0, 0, 3]]);
            let phi = 0.5 * (2.0 * xy).atan2(xx - yy);
            let expected = total * k as f64 / (nz - 1) as f64;
            assert!((phi - expected).abs() < 1e-2, "layer {}: {} vs {}", k, phi, expected);
        }
    }

    #[test]
    fn hybrid_cell_relaxes_to_a_linear_tilt() {
        // planar at the top, tilted by 60° at the bottom: tilt linear in z (one constant)
        let p = params(1.0);
        let nz = 21;
        let total = FRAC_PI_3;
        let (mut q, fixed) = cell(nz, [1.0, 0.0, 0.0], [total.cos(), 0.0, total.sin()], &p);
        let change = relax(&mut q, &fixed, &p, p.max_dt(), 20_000);
        assert!(change < 1e-9, "not converged: {}", change);
        for k in 0..nz {
            // tilt from the x axis in the xz plane: tan 2θ = 2Qxz / (Qxx − Qzz)
            let (xx, xz, yy) = (q[[k, 0, 0, 0]], q[[k, 0, 0, 2]], q[[k, 0, 0, 3]]);
            let zz = -xx - yy;
            let theta = 0.5 * (2.0 * xz).atan2(xx - zz);
            let expected = total * k as f64 / (nz - 1) as f64;
            assert!((theta - expected).abs() < 1e-2, "layer {}: {} vs {}", k, theta, expected);
        }
    }

    const K5CB: [f64; 3] = [6.4, 3.0, 10.0];

    #[test]
    fn frank_constants_round_trip() {
        let p = params(1.0).with_frank(K5CB[0], K5CB[1], K5CB[2]);
        let k = p.frank();
        for i in 0..3 {
            assert!((k[i] / k[0] - K5CB[i] / K5CB[0]).abs() < 1e-12, "{:?}", k);
        }
        assert_eq!(params(1.0).frank(), [1.0, 1.0, 1.0]);
    }

    #[test]
    fn uniform_nematic_is_an_equilibrium_with_three_constants() {
        let p = params(1.0).with_frank(K5CB[0], K5CB[1], K5CB[2]);
        let n = [0.6, 0.0, 0.8];
        let (mut q, fixed) = cell(8, n, n, &p);
        let start = q.clone();
        relax(&mut q, &fixed, &p, p.max_dt(), 200);
        assert!(q.iter().zip(start.iter()).all(|(a, b)| (a - b).abs() < 1e-12));
    }

    #[test]
    fn pure_twist_stays_linear_with_three_constants() {
        // pure twist has no splay or bend, so K11 and K33 cannot change the profile.
        // (more steps: K22 is the softest constant but dt is set by the stiffest)
        let p = params(1.0).with_frank(K5CB[0], K5CB[1], K5CB[2]);
        let nz = 21;
        let total = FRAC_PI_3;
        let (mut q, fixed) = cell(nz, [1.0, 0.0, 0.0], [total.cos(), total.sin(), 0.0], &p);
        let change = relax(&mut q, &fixed, &p, p.max_dt(), 60_000);
        assert!(change < 1e-9, "not converged: {}", change);
        for k in 0..nz {
            let (xx, xy, yy) = (q[[k, 0, 0, 0]], q[[k, 0, 0, 1]], q[[k, 0, 0, 3]]);
            let phi = 0.5 * (2.0 * xy).atan2(xx - yy);
            let expected = total * k as f64 / (nz - 1) as f64;
            assert!((phi - expected).abs() < 1e-2, "layer {}: {} vs {}", k, phi, expected);
        }
    }

    /// Frank theory of a splay–bend cell, n = (cos θ, 0, sin θ):
    /// (K11 cos²θ + K33 sin²θ)·θ'² = const  ⇒  z(θ) ∝ ∫ √(K11 cos²θ + K33 sin²θ) dθ
    fn frank_z(theta: f64, k11: f64, k33: f64) -> f64 {
        let n = 2000;
        let dt = theta / n as f64;
        let g = |t: f64| (k11 * t.cos().powi(2) + k33 * t.sin().powi(2)).sqrt();
        (0..n).map(|m| g((m as f64 + 0.5) * dt) * dt).sum()
    }

    #[test]
    fn splay_bend_cell_follows_frank_theory() {
        let (k11, k22, k33) = (1.0, 1.0, 3.0);
        let p = params(1.0).with_frank(k11, k22, k33);
        let (nz, total) = (21, 1.2_f64);
        let (mut q, fixed) = cell(nz, [1.0, 0.0, 0.0], [total.cos(), 0.0, total.sin()], &p);
        let change = relax(&mut q, &fixed, &p, p.max_dt(), 40_000);
        assert!(change < 1e-9, "not converged: {}", change);
        let mut off_linear: f64 = 0.0;
        for k in 0..nz {
            let (xx, xz, yy) = (q[[k, 0, 0, 0]], q[[k, 0, 0, 2]], q[[k, 0, 0, 3]]);
            let theta = 0.5 * (2.0 * xz).atan2(2.0 * xx + yy);
            let z = k as f64 / (nz - 1) as f64;
            let z_frank = frank_z(theta, k11, k33) / frank_z(total, k11, k33);
            assert!((z - z_frank).abs() < 1e-2, "layer {}: z {} vs Frank {}", k, z, z_frank);
            off_linear = off_linear.max((theta - total * z).abs());
        }
        assert!(off_linear > 0.05, "profile is (almost) linear: {}", off_linear);
    }
}