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
    pub xi: f64,      // elastic length ξ (same unit as the grid spacings)
    pub h: [f64; 3],  // grid spacings (hz, hy, hx)
}

impl QParams {
    /// Scalar order parameter of the uniform nematic, Q = S(n⊗n − I/3).
    pub fn s_eq(&self) -> f64 {
        let (a, b, c) = (self.a, self.b, self.c);
        (b + (b*b - 24.0 * a * c).sqrt()) / (4.0 * c)
    }

    /// Largest stable explicit time step.
    pub fn max_dt(&self) -> f64 {
        let xi2 = self.xi * self.xi;
        let k: f64 = self.h.iter().map(|h| 1.0 / (h * h)).sum();
        0.9 / (2.0 * xi2 * k + self.a.abs() + 1.0)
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
    for _ in 0..steps {
        {
            let cur = &*q;
            Zip::indexed(next.lanes_mut(Axis(3))).par_for_each(|(k, i, j), mut out| {
                if fixed[[k, i, j]] { return; }
                let (kp, km) = ((k + 1).min(nz - 1), k.saturating_sub(1));
                let (ip, im) = ((i + 1) % ny, (i + ny - 1) % ny);
                let (jp, jm) = ((j + 1) % nx, (j + ny - 1) % nx);
                let here = cur.slice(ndarray::s![k, i, j, ..]);
                let force = bulk_force(here.as_slice().unwrap(), p);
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
        QParams { a: -1.0, b: 1.0, c: 4.0, xi: h, h: [h, h, h] }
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
}