//! Relaxing a liquid-crystal orientation field: Landau–de Gennes Q-tensor,
//! three elastic constants, gradient flow (the director field the optics needs).
//!
//! Q is symmetric and traceless; it is stored by its 5 independent components
//! (Qxx, Qxy, Qxz, Qyy, Qyz), with Qzz = −Qxx − Qyy.
//! Free energy density (dimensionless):
//!   f = a/2·tr Q² − b/3·tr Q³ + c/4·(tr Q²)²
//!     + L1/2·∂kQij∂kQij + L2/2·∂jQij∂kQik + L3/2·Qkl∂kQij∂lQij
//! with L1 = ξ², L2 = l2·ξ², L3 = l3·ξ². For Q = S(n⊗n − I/3) the elastic part is the
//! Frank energy with
//!   K11 = S²(2L1 + L2) − 2/3·S³L3,  K22 = 2S²L1 − 2/3·S³L3,  K33 = S²(2L1 + L2) + 4/3·S³L3.
//! Optional terms:
//!   chirality   f_ch = 2·q0·L1·k22·ε_ikl·Q_ij·∂kQ_lj   (k22 = K22 in units of 2S²L1), which
//!               for Q = S(n⊗n − I/3) is K22·q0·n·(∇×n): a helix with pitch 2π/q0 is preferred
//!   field       f_E = −c_E/2 · u·Q·u   (u a unit vector): with c_E > 0 the director turns
//!               towards u (positive dielectric anisotropy), with c_E < 0 away from it.
//!               For Q = S(n⊗n − I/3) this is −½·c_E·S·(u·n)² + const, i.e. ε0·Δε·E² = c_E·S
//!               in the energy unit of the model.
//! The gradient flow is ∂Q/∂t = −δF/δQ, made symmetric and traceless.

use ndarray::{Array3, Array4, Axis, Zip};

/// Material and numerical parameters of the relaxation.
#[derive(Clone, Copy, Debug)]
pub struct QParams {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    /// elastic length ξ (same unit as the grid spacings)
    pub xi: f64,
    /// grid spacings (hz, hy, hx)
    pub h: [f64; 3],
    /// L2/L1 and L3/L1 (both 0: one elastic constant)
    pub l2: f64,
    pub l3: f64,
    /// chiral wavenumber q0 = 2π/pitch (1/length; 0: nematic)
    pub q0: f64,
    /// external field: unit direction and coupling c_E (0: no field)
    pub field_dir: [f64; 3],
    pub field_coupling: f64,
}

impl QParams {
    /// One elastic constant (K11 = K22 = K33).
    pub fn new(a: f64, b: f64, c: f64, xi: f64, h: [f64; 3]) -> QParams {
        QParams { a, b, c, xi, h, l2: 0.0, l3: 0.0, q0: 0.0, field_dir: [0.0, 0.0, 1.0], field_coupling: 0.0 }
    }

    /// Sets l2 and l3 so that the splay, twist and bend constants have the ratios
    /// K11 : K22 : K33 (any unit; only the ratios matter here).
    pub fn with_frank(mut self, k11: f64, k22: f64, k33: f64) -> QParams {
        let s = self.s_eq();
        let l1 = 3.0 * k22 - k11 + k33; // ∝ L1 (common factor 1/(6S²) cancels)
        self.l2 = 6.0 * (k11 - k22) / l1;
        self.l3 = 3.0 * (k33 - k11) / (s * l1);
        self
    }

    /// K11, K22, K33 in units of the twist-free value 2S²L1 (inverse of `with_frank`).
    pub fn frank(&self) -> [f64; 3] {
        let s = self.s_eq();
        let (l2, l3) = (self.l2, self.l3);
        [1.0 + l2 / 2.0 - s * l3 / 3.0, 1.0 - s * l3 / 3.0, 1.0 + l2 / 2.0 + 2.0 * s * l3 / 3.0]
    }

    /// Scalar order parameter of the uniform nematic, Q = S(n⊗n − I/3).
    pub fn s_eq(&self) -> f64 {
        (self.b + (self.b * self.b - 24.0 * self.a * self.c).sqrt()) / (4.0 * self.c)
    }

    /// A cholesteric: preferred helix with wavenumber q0 = 2π/pitch (sign = handedness).
    pub fn with_chirality(mut self, q0: f64) -> QParams {
        self.q0 = q0;
        self
    }

    /// An external field along `direction` with coupling c_E (see the module notes).
    pub fn with_field(mut self, direction: [f64; 3], coupling: f64) -> QParams {
        let n = (direction[0].powi(2) + direction[1].powi(2) + direction[2].powi(2)).sqrt();
        self.field_dir = [direction[0] / n, direction[1] / n, direction[2] / n];
        self.field_coupling = coupling;
        self
    }

    /// Field coupling c_E at the splay Fréedericksz threshold of a cell of thickness d
    /// (planar anchoring, field along the normal, positive anisotropy): E_c = (π/d)√(K11/ε0Δε).
    pub fn freedericksz_coupling(&self, d: f64) -> f64 {
        let s = self.s_eq();
        let k11 = 2.0 * s * s * self.xi * self.xi * self.frank()[0];
        (std::f64::consts::PI / d).powi(2) * k11 / s
    }

    /// Largest stable explicit time step.
    pub fn max_dt(&self) -> f64 {
        let k: f64 = self.h.iter().map(|h| 1.0 / (h * h)).sum();
        let stiffest = 1.0 + self.l2.abs() + 2.0 * self.l3.abs() * self.s_eq();
        let chiral = 2.0 * self.q0.abs() * self.xi * self.xi * k.sqrt();
        0.9 / (2.0 * stiffest * self.xi * self.xi * k + self.a.abs() + 1.0 + chiral + self.field_coupling.abs())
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

/// Centred-difference gradient at a voxel, g[l][a][b] = ∂_l Q_ab (l = x, y, z): periodic in
/// x and y, one-sided at the z walls.
fn node_gradient(q: &Array4<f64>, k: usize, i: usize, j: usize, h: [f64; 3]) -> [[[f64; 3]; 3]; 3] {
    let (nz, ny, nx, _) = q.dim();
    let [hz, hy, hx] = h;
    let at = |k: usize, i: usize, j: usize| full(q.slice(ndarray::s![k, i, j, ..]).as_slice().unwrap());
    let (kp, km) = ((k + 1).min(nz - 1), k.saturating_sub(1));
    let pairs = [
        (at(k, i, (j + 1) % nx), at(k, i, (j + nx - 1) % nx), if nx > 1 { 0.5 / hx } else { 0.0 }),
        (at(k, (i + 1) % ny, j), at(k, (i + ny - 1) % ny, j), if ny > 1 { 0.5 / hy } else { 0.0 }),
        (at(kp, i, j), at(km, i, j), if kp == km { 0.0 } else { 1.0 / ((kp - km) as f64 * hz) }),
    ];
    let mut g = [[[0.0; 3]; 3]; 3];
    for (l, (p, m, w)) in pairs.iter().enumerate() {
        for a in 0..3 {
            for b in 0..3 {
                g[l][a][b] = (p[a][b] - m[a][b]) * w;
            }
        }
    }
    g
}

const LEVI: [[[f64; 3]; 3]; 3] = [
    [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    [[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
];

/// −δF/δQ of the chiral term f = c·ε_ikl·Q_ij·∂kQ_lj, which is −2c·ε_akl·∂kQ_lb
/// (before the symmetric traceless projection).
fn chiral_force(g: &[[[f64; 3]; 3]; 3], c: f64) -> [[f64; 3]; 3] {
    let mut t = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                for l in 0..3 {
                    s += LEVI[a][k][l] * g[k][l][b];
                }
            }
            t[a][b] = -2.0 * c * s;
        }
    }
    t
}

/// Symmetric traceless part of a 3x3 matrix, as 5 components.
fn project(g: &[[f64; 3]; 3]) -> [f64; 5] {
    let tr = (g[0][0] + g[1][1] + g[2][2]) / 3.0;
    let s = |i: usize, j: usize| 0.5 * (g[i][j] + g[j][i]) - if i == j { tr } else { 0.0 };
    [s(0, 0), s(0, 1), s(0, 2), s(1, 1), s(1, 2)]
}

/// The L2 and L3 terms on the grid's *cells* (the boxes between 8 neighbouring voxels).
///
/// In each cell, Q and ∇Q are taken from its 8 corners (Q: the average; ∂xQ: the average of
/// the 4 differences along x, and so on), and the cell's energy f23·V is a function of
/// those 8 corner values. Returns, per cell, what each corner needs to get −∂E/∂Q:
///   [0..9)   F_ab = ∂f/∂Q_ab = L3/2·∂aQcd·∂bQcd
///   [9..36)  Π_kab = ∂f/∂(∂kQab) = L2·δkb·∂mQam + L3·Qkl·∂lQab, at 9 + k·9 + a·3 + b
/// Cells wrap around in x and y; in z there are nz − 1 of them (no cells outside the walls).
fn cell_terms(q: &Array4<f64>, p: &QParams) -> Array4<f64> {
    let (nz, ny, nx, _) = q.dim();
    let [hz, hy, hx] = p.h;
    let (l2, l3) = (p.l2 * p.xi * p.xi, p.l3 * p.xi * p.xi);
    let mut out = Array4::zeros((nz - 1, ny, nx, 36));
    Zip::indexed(out.lanes_mut(Axis(3))).par_for_each(|(k, i, j), mut o| {
        // corners: dz, dy, dx ∈ {0, 1}
        let corner = |dz: usize, dy: usize, dx: usize| {
            full(q.slice(ndarray::s![k + dz, (i + dy) % ny, (j + dx) % nx, ..]).as_slice().unwrap())
        };
        let mut m = [[0.0; 3]; 3];
        let mut g = [[[0.0; 3]; 3]; 3]; // g[l][a][b] = ∂l Q_ab, l = x, y, z
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let c = corner(dz, dy, dx);
                    // sign of this corner in the difference along x, y, z
                    let sign = [dx as f64 * 2.0 - 1.0, dy as f64 * 2.0 - 1.0, dz as f64 * 2.0 - 1.0];
                    let inv_h = [1.0 / hx, 1.0 / hy, 1.0 / hz];
                    for a in 0..3 {
                        for b in 0..3 {
                            m[a][b] += c[a][b] / 8.0;
                            for l in 0..3 {
                                g[l][a][b] += sign[l] * c[a][b] * inv_h[l] / 4.0;
                            }
                        }
                    }
                }
            }
        }
        let v: [f64; 3] = std::array::from_fn(|a| (0..3).map(|c| g[c][a][c]).sum());
        for a in 0..3 {
            for b in 0..3 {
                let mut f = 0.0;
                for c in 0..3 {
                    for d in 0..3 {
                        f += g[a][c][d] * g[b][c][d];
                    }
                }
                o[a * 3 + b] = 0.5 * l3 * f;
                for kk in 0..3 {
                    let mut x = if kk == b { l2 * v[a] } else { 0.0 };
                    x += l3 * (0..3).map(|l| m[kk][l] * g[l][a][b]).sum::<f64>();
                    o[9 + kk * 9 + a * 3 + b] = x;
                }
            }
        }
    });
    out
}

/// −(1/V)·∂E23/∂Q at voxel (k, i, j), from the (up to 8) cells it is a corner of,
/// as a full matrix (not yet symmetric traceless). V is the voxel's share of cell volume:
/// a whole voxel inside, half a voxel on a z wall.
fn cell_force(cells: &Array4<f64>, k: usize, i: usize, j: usize, h: [f64; 3]) -> [[f64; 3]; 3] {
    let (ncz, ny, nx, _) = cells.dim();
    let [hz, hy, hx] = h;
    let inv_h = [1.0 / hx, 1.0 / hy, 1.0 / hz];
    let mut t = [[0.0; 3]; 3];
    let mut share = 0.0;
    for dz in 0..2 {
        // the cell below (dz = 0) or above (dz = 1) the voxel in z; none outside the walls
        if (dz == 0 && k == 0) || (dz == 1 && k == ncz) {
            continue;
        }
        let ck = if dz == 0 { k - 1 } else { k };
        for dy in 0..2 {
            for dx in 0..2 {
                let ci = if dy == 0 { (i + ny - 1) % ny } else { i };
                let cj = if dx == 0 { (j + nx - 1) % nx } else { j };
                // our corner in that cell: the high one (+) if the cell lies below us
                let sign = [
                    if dx == 0 { 1.0 } else { -1.0 },
                    if dy == 0 { 1.0 } else { -1.0 },
                    if dz == 0 { 1.0 } else { -1.0 },
                ];
                let c = cells.slice(ndarray::s![ck, ci, cj, ..]);
                for a in 0..3 {
                    for b in 0..3 {
                        let mut d = c[a * 3 + b] / 8.0;
                        for l in 0..3 {
                            d += c[9 + l * 9 + a * 3 + b] * sign[l] * inv_h[l] / 4.0;
                        }
                        t[a][b] -= d;
                    }
                }
                share += 1.0 / 8.0;
            }
        }
    }
    for row in t.iter_mut() {
        for x in row.iter_mut() {
            *x /= share;
        }
    }
    t
}

/// Weak (finite-strength) anchoring: every voxel with rate > 0 is pulled towards its
/// preferred tensor, with the extra force −rate·(Q − Q0).
///
/// A surface energy W_Q/2·tr(Q − Q0)² per area on a wall voxel, which owns half a voxel
/// (thickness h/2), gives rate = W_Q/(h/2). With L1 = ξ², the extrapolation length is
/// b = ξ²/W_Q, so rate = 2ξ²/(b·h): b → 0 is strong anchoring, b → ∞ no anchoring.
pub struct Anchoring {
    /// preferred Q (nz, ny, nx, 5)
    pub q0: Array4<f64>,
    /// pull rate (nz, ny, nx); 0 = not anchored
    pub rate: Array3<f64>,
}

impl Anchoring {
    /// Largest stable time step with this anchoring added to `p`.
    pub fn max_dt(&self, p: &QParams) -> f64 {
        let strongest = self.rate.iter().cloned().fold(0.0, f64::max);
        0.9 / (0.9 / p.max_dt() + strongest)
    }
}

/// Relaxes `q` (shape (nz, ny, nx, 5)) for `steps` explicit time steps of size `dt`.
/// Voxels where `fixed` is true keep their value (anchoring, solid objects).
/// Periodic in x and y; in z the first and last layers must be fixed (the cell walls).
/// Returns the largest change of any component in the last step (a convergence measure).
pub fn relax(q: &mut Array4<f64>, fixed: &Array3<bool>, p: &QParams, dt: f64, steps: usize) -> f64 {
    relax_anchored(q, fixed, None, p, dt, steps)
}

/// Like `relax`, with optional weak anchoring. A wall layer that is not fixed must be
/// anchored (or it is a free surface, with zero elastic torque).
pub fn relax_anchored(
    q: &mut Array4<f64>,
    fixed: &Array3<bool>,
    anchoring: Option<&Anchoring>,
    p: &QParams,
    dt: f64,
    steps: usize,
) -> f64 {
    let (nz, ny, nx, _) = q.dim();
    let [hz, hy, hx] = p.h;
    let (wz, wy, wx) = (p.xi * p.xi / (hz * hz), p.xi * p.xi / (hy * hy), p.xi * p.xi / (hx * hx));
    let mut next = q.clone();
    let mut change = 0.0;
    let three = p.l2 != 0.0 || p.l3 != 0.0;
    for _ in 0..steps {
        {
            let cur = &*q;
            let cells = if three { cell_terms(cur, p) } else { Array4::zeros((1, 1, 1, 36)) };
            Zip::indexed(next.lanes_mut(Axis(3))).par_for_each(|(k, i, j), mut out| {
                if fixed[[k, i, j]] {
                    return;
                }
                let (kp, km) = ((k + 1).min(nz - 1), k.saturating_sub(1));
                let (ip, im) = ((i + 1) % ny, (i + ny - 1) % ny);
                let (jp, jm) = ((j + 1) % nx, (j + nx - 1) % nx);
                let here = cur.slice(ndarray::s![k, i, j, ..]);
                let mut force = bulk_force(here.as_slice().unwrap(), p);
                if p.field_coupling != 0.0 {
                    let u = p.field_dir;
                    let uu: [[f64; 3]; 3] = std::array::from_fn(|a| std::array::from_fn(|b| 0.5 * p.field_coupling * u[a] * u[b]));
                    let e = project(&uu);
                    for c in 0..5 {
                        force[c] += e[c];
                    }
                }
                if p.q0 != 0.0 {
                    let c = 2.0 * p.q0 * p.xi * p.xi * p.frank()[1];
                    let e = project(&chiral_force(&node_gradient(cur, k, i, j, p.h), c));
                    for c in 0..5 {
                        force[c] += e[c];
                    }
                }
                if three {
                    let t = cell_force(&cells, k, i, j, p.h);
                    let e = project(&t);
                    for c in 0..5 {
                        force[c] += e[c];
                    }
                }
                // a voxel on a z wall owns only half a voxel of volume (the cells are inside),
                // so the elastic force through its one z neighbour counts twice
                let wall_z = if k == 0 || k == nz - 1 { 2.0 } else { 1.0 };
                for c in 0..5 {
                    let q0 = cur[[k, i, j, c]];
                    let lap = wall_z * wz * (cur[[kp, i, j, c]] + cur[[km, i, j, c]] - 2.0 * q0)
                        + wy * (cur[[k, ip, j, c]] + cur[[k, im, j, c]] - 2.0 * q0)
                        + wx * (cur[[k, i, jp, c]] + cur[[k, i, jm, c]] - 2.0 * q0);
                    // (only where rate > 0: elsewhere q0 may be anything, even NaN)
                    let pull = match anchoring {
                        Some(an) if an.rate[[k, i, j]] > 0.0 => {
                            -an.rate[[k, i, j]] * (q0 - an.q0[[k, i, j, c]])
                        }
                        _ => 0.0,
                    };
                    out[c] = q0 + dt * (lap + force[c] + pull);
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
    use std::f64::consts::PI;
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

    // 5CB at room temperature, roughly (pN)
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
        // a pure twist has no splay or bend, so K11 and K33 cannot bend the profile.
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
    /// (K11 cos²θ + K33 sin²θ)·θ'² = const, so z(θ) ∝ ∫ √(K11 cos²θ + K33 sin²θ) dθ.
    fn frank_z(theta: f64, k11: f64, k33: f64) -> f64 {
        let n = 2000;
        let dt = theta / n as f64;
        let g = |t: f64| (k11 * t.cos().powi(2) + k33 * t.sin().powi(2)).sqrt();
        (0..n).map(|m| g((m as f64 + 0.5) * dt) * dt).sum()
    }

    fn hybrid_profile(p: &QParams, nz: usize, total: f64) -> Vec<f64> {
        let (mut q, fixed) = cell(nz, [1.0, 0.0, 0.0], [total.cos(), 0.0, total.sin()], p);
        let change = relax(&mut q, &fixed, p, p.max_dt(), 40_000);
        assert!(change < 1e-9, "not converged: {}", change);
        (0..nz)
            .map(|k| {
                let (xx, xz, yy) = (q[[k, 0, 0, 0]], q[[k, 0, 0, 2]], q[[k, 0, 0, 3]]);
                0.5 * (2.0 * xz).atan2(2.0 * xx + yy)
            })
            .collect()
    }

    #[test]
    fn splay_bend_cell_follows_frank_theory() {
        // K33 = 3 K11: the director bends less where bending is expensive (large θ),
        // so θ(z) is no longer linear
        let (k11, k22, k33) = (1.0, 1.0, 3.0);
        let p = params(1.0).with_frank(k11, k22, k33);
        let (nz, total) = (21, 1.2);
        let theta = hybrid_profile(&p, nz, total);
        let mut off_linear: f64 = 0.0;
        for k in 0..nz {
            let z = k as f64 / (nz - 1) as f64;
            let z_frank = frank_z(theta[k], k11, k33) / frank_z(total, k11, k33);
            assert!((z - z_frank).abs() < 1e-2, "layer {}: z {} vs Frank {}", k, z, z_frank);
            off_linear = off_linear.max((theta[k] - total * z).abs());
        }
        assert!(off_linear > 0.05, "profile is (almost) linear: {}", off_linear);
    }

    /// One-constant twist cell: the bottom (last layer) strongly anchored along x, the top
    /// (layer 0) weakly anchored at φ0 with extrapolation length b.
    fn weak_twist(b: f64, phi0: f64, nz: usize) -> f64 {
        let p = params(1.0);
        let s = p.s_eq();
        let (mut q, mut fixed) = cell(nz, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], &p);
        let mut an = Anchoring { q0: Array4::zeros(q.raw_dim()), rate: Array3::zeros(fixed.raw_dim()) };
        let target = q_of([phi0.cos(), phi0.sin(), 0.0], s);
        for i in 0..2 {
            for j in 0..2 {
                fixed[[0, i, j]] = false;
                an.rate[[0, i, j]] = 2.0 * p.xi * p.xi / (b * p.h[0]);
                for c in 0..5 {
                    an.q0[[0, i, j, c]] = target[c];
                }
            }
        }
        let dt = an.max_dt(&p);
        let change = relax_anchored(&mut q, &fixed, Some(&an), &p, dt, 40_000);
        assert!(change < 1e-9, "not converged: {}", change);
        let (xx, xy, yy) = (q[[0, 0, 0, 0]], q[[0, 0, 0, 1]], q[[0, 0, 0, 3]]);
        0.5 * (2.0 * xy).atan2(xx - yy)
    }

    #[test]
    fn weak_anchoring_follows_rapini_papoulias() {
        // torque balance at the weak wall (one constant, linear twist over thickness d):
        //   K φt/d = W/2 · sin 2(φ0 − φt)   ⇔   b φt/d = ½ sin 2(φ0 − φt)
        let (nz, phi0, b) = (21, FRAC_PI_3, 5.0);
        let d = (nz - 1) as f64;
        let phi_t = weak_twist(b, phi0, nz);
        let residual = b * phi_t / d - 0.5 * (2.0 * (phi0 - phi_t)).sin();
        assert!(residual.abs() < 5e-3, "φt = {}, residual {}", phi_t, residual);
        assert!(phi_t < phi0 - 0.1, "anchoring is not weak: {}", phi_t);
    }

    #[test]
    fn anchoring_strength_interpolates_between_limits() {
        let (nz, phi0) = (21, FRAC_PI_3);
        assert!((weak_twist(0.05, phi0, nz) - phi0).abs() < 1e-2);  // b ≪ d: almost strong
        assert!(weak_twist(1e4, phi0, nz).abs() < 1e-2);           // b → ∞: no anchoring
    }

    /// Planar cell (x at both walls), interior seeded with a profile n(k); returns the
    /// relaxed (Qxx, Qxy, Qxz, Qyy) per layer at one column.
    fn seeded_cell(p: &QParams, nz: usize, seed: impl Fn(usize) -> [f64; 3], steps: usize) -> Array4<f64> {
        let (mut q, fixed) = cell(nz, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], p);
        let s = p.s_eq();
        for k in 1..nz - 1 {
            let v = q_of(seed(k), s);
            for i in 0..2 {
                for j in 0..2 {
                    for c in 0..5 {
                        q[[k, i, j, c]] = v[c];
                    }
                }
            }
        }
        relax(&mut q, &fixed, p, p.max_dt(), steps);
        q
    }

    fn mid_tilt(q: &Array4<f64>) -> f64 {
        let k = q.dim().0 / 2;
        let (xx, xz, yy) = (q[[k, 0, 0, 0]], q[[k, 0, 0, 2]], q[[k, 0, 0, 3]]);
        (0.5 * (2.0 * xz).atan2(2.0 * xx + yy)).abs()
    }

    #[test]
    fn freedericksz_threshold() {
        // planar cell, field along z: no deformation below E_c, a tilt above it
        let nz = 21;
        let base = params(1.0).with_frank(6.4, 3.0, 10.0);
        let ec = base.freedericksz_coupling((nz - 1) as f64);
        let seed = |_k: usize| [0.05f64.cos(), 0.0, 0.05f64.sin()];
        let below = mid_tilt(&seeded_cell(&base.with_field([0.0, 0.0, 1.0], 0.8 * ec), nz, seed, 60_000));
        let above = mid_tilt(&seeded_cell(&base.with_field([0.0, 0.0, 1.0], 1.5 * ec), nz, seed, 60_000));
        let just = mid_tilt(&seeded_cell(&base.with_field([0.0, 0.0, 1.0], 1.1 * ec), nz, seed, 60_000));
        assert!(below < 1e-3, "below threshold: {}", below);
        assert!(just > 0.1 && just < above, "1.1·Ec: {}, 1.5·Ec: {}", just, above);
        assert!(above > 0.6, "above threshold: {}", above);
    }

    /// Twist angle per layer of a planar cell (x at both walls), seeded with a twist of
    /// π/2 — exactly halfway between the untwisted cell and the π-twisted one, so that
    /// only the chirality decides — and relaxed. Unwrapped (n and −n are the same).
    fn chiral_twist(p: &QParams, nz: usize, steps: usize) -> Vec<f64> {
        let d = (nz - 1) as f64;
        let seed = |k: usize| {
            let phi = 0.5 * PI * k as f64 / d;
            [phi.cos(), phi.sin(), 0.0]
        };
        let q = seeded_cell(p, nz, seed, steps);
        let mut prev = 0.0;
        (0..nz)
            .map(|k| {
                let (xx, xy, yy) = (q[[k, 0, 0, 0]], q[[k, 0, 0, 1]], q[[k, 0, 0, 3]]);
                let mut phi = 0.5 * (2.0 * xy).atan2(xx - yy);
                while phi < prev - 0.5 * PI {
                    phi += PI;
                }
                while phi > prev + 0.5 * PI {
                    phi -= PI;
                }
                prev = phi;
                phi
            })
            .collect()
    }

    #[test]
    fn cholesteric_half_pitch_cell_twists_by_pi_with_the_right_hand() {
        // d = pitch/2, seeded with a +π/2 twist. With q0 > 0 the helix (twist growing along
        // +z) fits with a π twist; with q0 < 0 the opposite hand is preferred, the seed
        // untwists, and the cell stays in the untwisted local minimum: going on to −π would
        // need a defect, because the anchoring fixes the twist modulo π.
        let nz = 21;
        let d = (nz - 1) as f64;
        for &sign in &[1.0, -1.0] {
            let phi = chiral_twist(&params(1.0).with_chirality(sign * PI / d), nz, 60_000);
            for (k, &f) in phi.iter().enumerate() {
                let expected = if sign > 0.0 { PI * k as f64 / d } else { 0.0 };
                assert!((f - expected).abs() < 0.03, "q0 sign {} layer {}: {} vs {}", sign, k, f, expected);
            }
        }
    }

    #[test]
    fn cholesteric_pitch_does_not_depend_on_the_elastic_anisotropy() {
        // the chiral term is scaled by K22, so the preferred pitch stays 2π/q0 for 5CB too
        let nz = 21;
        let d = (nz - 1) as f64;
        let p = params(1.0).with_frank(6.4, 3.0, 10.0).with_chirality(PI / d);
        let phi = chiral_twist(&p, nz, 150_000);
        assert!((phi[nz / 2] - PI / 2.0).abs() < 0.03, "middle layer: {}", phi[nz / 2]);
        assert!((phi[nz - 1] - PI).abs() < 1e-9);
    }

}
