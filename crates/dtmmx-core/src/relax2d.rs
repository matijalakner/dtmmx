//! Relaxation of the in-plane (2D) director around an array of pillars at fixed topology.
//!
//! The director angle is written as φ = φa + ψ, with φa the Ansatz (which carries all the
//! defects) and ψ a smooth, single-valued correction. Minimising the one-constant energy
//!
//! ```text
//! E(ψ) = c2/2 Σ_edges w (ψ_j − ψ_i + g_ij)² − h Σ_free cos 2(φa + ψ − α)
//! ```
//!
//! (g_ij = wrapped Ansatz difference along the grid edge i→j, w = (ξ/h)² of that direction,
//! c2 = 4 s0², h = |H| s0) with ψ fixed on the pillars cannot create, move or remove a defect.
//! Without an aligning field (h = 0) this is one linear system; with it, a few Newton steps.
//! Each linear system is solved with the conjugate-gradient method (the matrix is a graph
//! Laplacian plus a non-negative diagonal: symmetric positive definite), Jacobi-preconditioned.

use crate::ansatz::wrap;

/// A rectangular grid with nearest-neighbour edges, periodic or not.
#[derive(Clone, Copy)]
pub struct Grid {
    pub ny: usize,
    pub nx: usize,
    pub wx: f64, // edge weight along x
    pub wy: f64, // edge weight along y
    pub periodic: bool,
}

impl Grid {
    pub fn len(&self) -> usize {
        self.ny * self.nx
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Calls f(a, b, w) for every edge a→b (flat indices): to the right and upwards.
    pub fn for_each_edge(&self, mut f: impl FnMut(usize, usize, f64)) {
        let (ny, nx) = (self.ny, self.nx);
        for i in 0..ny {
            for j in 0..nx {
                let a = i * nx + j;
                if j + 1 < nx {
                    f(a, a + 1, self.wx);
                } else if self.periodic {
                    f(a, i * nx, self.wx);
                }
                if i + 1 < ny {
                    f(a, a + nx, self.wy);
                } else if self.periodic {
                    f(a, j, self.wy);
                }
            }
        }
    }

    /// y = L x, the weighted graph Laplacian (Σ over edges w (x_a − x_b) on both ends).
    pub fn laplacian(&self, x: &[f64], y: &mut [f64]) {
        y.iter_mut().for_each(|v| *v = 0.0);
        self.for_each_edge(|a, b, w| {
            let d = w * (x[a] - x[b]);
            y[a] += d;
            y[b] -= d;
        });
    }

    /// Diagonal of the Laplacian (sum of the weights of the edges at each node).
    pub fn degree(&self) -> Vec<f64> {
        let mut d = vec![0.0; self.len()];
        self.for_each_edge(|a, b, w| {
            d[a] += w;
            d[b] += w;
        });
        d
    }
}

/// Solves (c·L + diag(extra)) x = b on the free nodes, with x = 0 on the fixed nodes
/// (Dirichlet), by Jacobi-preconditioned conjugate gradients. Returns the iterations used.
pub fn solve_cg(
    grid: &Grid,
    free: &[bool],
    c: f64,
    extra: &[f64],
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
) -> usize {
    let n = grid.len();
    let deg = grid.degree();
    let apply = |v: &[f64], out: &mut [f64]| {
        grid.laplacian(v, out);
        for k in 0..n {
            out[k] = if free[k] { c * out[k] + extra[k] * v[k] } else { 0.0 };
        }
    };
    let inv_diag: Vec<f64> = (0..n)
        .map(|k| if free[k] { 1.0 / (c * deg[k] + extra[k]) } else { 0.0 })
        .collect();
    let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(a, b)| a * b).sum::<f64>();

    for k in 0..n {
        if !free[k] {
            x[k] = 0.0;
        }
    }
    let mut r = vec![0.0; n];
    apply(x, &mut r);
    for k in 0..n {
        r[k] = if free[k] { b[k] - r[k] } else { 0.0 };
    }
    let norm_b = dot(b, b).sqrt().max(f64::MIN_POSITIVE);
    let mut z: Vec<f64> = r.iter().zip(&inv_diag).map(|(r, m)| r * m).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut ap = vec![0.0; n];
    for it in 0..max_iter {
        if dot(&r, &r).sqrt() <= tol * norm_b {
            return it;
        }
        apply(&p, &mut ap);
        let alpha = rz / dot(&p, &ap);
        for k in 0..n {
            x[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        for k in 0..n {
            z[k] = r[k] * inv_diag[k];
        }
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz;
        rz = rz_new;
        for k in 0..n {
            p[k] = z[k] + beta * p[k];
        }
    }
    max_iter
}

/// Result of `relax_fixed`.
pub struct FixedRelaxation {
    pub psi: Vec<f64>,
    pub newton_steps: usize,
    pub cg_iterations: usize,
    /// c2/2 Σ_edges w (ψ_j − ψ_i + g_ij)²
    pub gradient_energy: f64,
}

/// Fixed-topology relaxation (module docs). `phi_a`: Ansatz on the grid (flat, row-major);
/// `fixed`: nodes inside the pillars, where `psi0` holds the anchoring correction; elsewhere
/// psi0 is the starting guess. `h` = |H|·s0, `alpha` = easy axis of the aligning field.
#[allow(clippy::too_many_arguments)]
pub fn relax_fixed(
    grid: &Grid,
    phi_a: &[f64],
    fixed: &[bool],
    psi0: &[f64],
    c2: f64,
    h: f64,
    alpha: f64,
    max_newton: usize,
    tol: f64,
) -> FixedRelaxation {
    let n = grid.len();
    let free: Vec<bool> = fixed.iter().map(|f| !f).collect();
    // wrapped Ansatz difference along every edge, summed into its two end nodes (Dᵀ W g)
    let mut dtwg = vec![0.0; n];
    grid.for_each_edge(|a, b, w| {
        let g = wrap(phi_a[b] - phi_a[a]);
        dtwg[a] -= w * g;
        dtwg[b] += w * g;
    });
    let mut psi = psi0.to_vec();
    let (mut lap, mut grad, mut extra, mut step) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let steps = if h > 0.0 { max_newton } else { 1 };
    let (mut done, mut cg_total) = (0, 0);
    for _ in 0..steps {
        done += 1;
        grid.laplacian(&psi, &mut lap);
        for k in 0..n {
            let th = 2.0 * (phi_a[k] + psi[k] - alpha);
            // −gradient of E, and the (clipped, so positive) curvature of the field term
            grad[k] = if free[k] { -(c2 * (lap[k] + dtwg[k]) + 2.0 * h * th.sin()) } else { 0.0 };
            extra[k] = if free[k] && h > 0.0 { (4.0 * h * th.cos()).max(0.0) } else { 0.0 };
        }
        cg_total += solve_cg(grid, &free, c2, &extra, &grad, &mut step, 1e-12, 20 * n);
        let mut largest = 0.0f64;
        for k in 0..n {
            if free[k] {
                psi[k] += step[k];
                largest = largest.max(step[k].abs());
            }
        }
        if largest < tol {
            break;
        }
    }
    let mut e = 0.0;
    grid.for_each_edge(|a, b, w| {
        let d = psi[b] - psi[a] + wrap(phi_a[b] - phi_a[a]);
        e += w * d * d;
    });
    FixedRelaxation { psi, newton_steps: done, cg_iterations: cg_total, gradient_energy: 0.5 * c2 * e }
}

/// Energy of the 2D Landau–de Gennes model in grid units, and its gradient:
///
/// ```text
/// F = Σ_lc (s⁴ − 2 s0² s² − Hu u − Hv v) + ½ Σ_edges w [(u_b − u_a)² + (v_b − v_a)²]
/// ```
///
/// with Q = (u, v) = s (cos 2φ, sin 2φ), s² = u² + v². The bulk term only counts on the LC
/// nodes (`lc`), the gradient term on every edge (the pillar nodes hold the wall anchoring).
#[allow(clippy::too_many_arguments)]
pub fn ldg_energy(
    grid: &Grid,
    u: &[f64],
    v: &[f64],
    lc: &[bool],
    s0sq: f64,
    hu: f64,
    hv: f64,
    gu: &mut [f64],
    gv: &mut [f64],
) -> f64 {
    let n = grid.len();
    grid.laplacian(u, gu);
    grid.laplacian(v, gv);
    let mut e = 0.0;
    grid.for_each_edge(|a, b, w| {
        e += 0.5 * w * ((u[b] - u[a]).powi(2) + (v[b] - v[a]).powi(2));
    });
    for k in 0..n {
        let s2 = u[k] * u[k] + v[k] * v[k];
        if lc[k] {
            e += s2 * s2 - 2.0 * s0sq * s2 - hu * u[k] - hv * v[k];
        }
        gu[k] += 4.0 * (s2 - s0sq) * u[k] - hu;
        gv[k] += 4.0 * (s2 - s0sq) * v[k] - hv;
    }
    e
}

/// Result of `relax_ldg`.
pub struct LdgRelaxation {
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub energy: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Free 2D Landau–de Gennes relaxation of Q = (u, v) by L-BFGS: the `free` nodes move,
/// all others keep their starting values (pillars with the wall anchoring, pinned cores).
/// Stops at max |gradient| < gtol or a relative energy change < ftol (see lbfgs::minimize).
#[allow(clippy::too_many_arguments)]
pub fn relax_ldg(
    grid: &Grid,
    u0: &[f64],
    v0: &[f64],
    free: &[bool],
    lc: &[bool],
    s0sq: f64,
    hu: f64,
    hv: f64,
    max_iter: usize,
    gtol: f64,
    ftol: f64,
) -> LdgRelaxation {
    let n = grid.len();
    let idx: Vec<usize> = (0..n).filter(|&k| free[k]).collect();
    let nf = idx.len();
    let (mut u, mut v) = (u0.to_vec(), v0.to_vec());
    let (mut gu, mut gv) = (vec![0.0; n], vec![0.0; n]);
    let mut x0 = Vec::with_capacity(2 * nf);
    x0.extend(idx.iter().map(|&k| u[k]));
    x0.extend(idx.iter().map(|&k| v[k]));
    // EXERCISE C: the function L-BFGS minimises. It gets the free values x = [u_free, v_free],
    // writes them into u and v, evaluates ldg_energy and returns (energy, [gu_free, gv_free]).
    let f = |x: &[f64]| -> (f64, Vec<f64>) {
        for (j, &k) in idx.iter().enumerate() {
            u[k] = x[j];
            v[k] = x[nf + j];
        }
        let e = ldg_energy(grid, &u, &v, lc, s0sq, hu, hv, &mut gu, &mut gv);
        let mut g = Vec::with_capacity(2 * nf);
        g.extend(idx.iter().map(|&k| gu[k]));
        g.extend(idx.iter().map(|&k| gv[k]));
        (e, g)
    };
    let r = crate::lbfgs::minimize(f, x0, 20, max_iter, gtol, ftol);
    for (j, &k) in idx.iter().enumerate() {
        u[k] = r.x[j];
        v[k] = r.x[nf + j];
    }
    LdgRelaxation { u, v, energy: r.value, iterations: r.iterations, converged: r.converged }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cg_solves_a_poisson_problem() {
        // −∇²x = 1 on a 1D chain with x = 0 at both ends: x_k = k (N − 1 − k) / 2
        let grid = Grid { ny: 1, nx: 11, wx: 1.0, wy: 0.0, periodic: false };
        let fixed: Vec<bool> = (0..11).map(|k| k == 0 || k == 10).collect();
        let free: Vec<bool> = fixed.iter().map(|f| !f).collect();
        let b: Vec<f64> = free.iter().map(|&f| if f { 1.0 } else { 0.0 }).collect();
        let mut x = vec![0.0; 11];
        let it = solve_cg(&grid, &free, 1.0, &vec![0.0; 11], &b, &mut x, 1e-14, 100);
        for (k, v) in x.iter().enumerate() {
            assert!((v - (k * (10 - k)) as f64 / 2.0).abs() < 1e-10, "{k}: {v}");
        }
        assert!(it <= 10); // CG is exact after at most n steps
    }

    #[test]
    fn relaxed_twist_between_two_walls_is_linear() {
        // a strip with the director fixed at 0 on the left and at 0.5 on the right column:
        // without a field the relaxed angle grows linearly across
        let (ny, nx) = (4, 9);
        let grid = Grid { ny, nx, wx: 1.0, wy: 1.0, periodic: false };
        let fixed: Vec<bool> = (0..ny * nx).map(|k| k % nx == 0 || k % nx == nx - 1).collect();
        let psi0: Vec<f64> = (0..ny * nx).map(|k| if k % nx == nx - 1 { 0.5 } else { 0.0 }).collect();
        let r = relax_fixed(&grid, &vec![0.0; ny * nx], &fixed, &psi0, 1.0, 0.0, 0.0, 1, 1e-12);
        for k in 0..ny * nx {
            assert!((r.psi[k] - 0.5 * (k % nx) as f64 / (nx - 1) as f64).abs() < 1e-10);
        }
        assert_eq!(r.newton_steps, 1);
    }

    #[test]
    fn aligning_field_pulls_the_free_director_to_its_axis() {
        // periodic grid, no walls: with a field along alpha = 0.4 everything relaxes to 0.4
        let grid = Grid { ny: 6, nx: 6, wx: 1.0, wy: 1.0, periodic: true };
        let n = grid.len();
        let mut fixed = vec![false; n];
        fixed[0] = true; // one node pinned at the field axis, so the solution is unique
        let mut psi0 = vec![0.1; n];
        psi0[0] = 0.4;
        let r = relax_fixed(&grid, &vec![0.0; n], &fixed, &psi0, 1.0, 0.5, 0.4, 40, 1e-12);
        assert!(r.psi.iter().all(|p| (p - 0.4).abs() < 1e-9));
        assert!(r.newton_steps > 1 && r.newton_steps < 40);
    }

    #[test]
    fn ldg_gradient_matches_finite_differences() {
        let grid = Grid { ny: 3, nx: 4, wx: 1.3, wy: 0.7, periodic: true };
        let n = grid.len();
        let u: Vec<f64> = (0..n).map(|k| 0.3 * (k as f64).sin()).collect();
        let v: Vec<f64> = (0..n).map(|k| 0.4 * (1.7 * k as f64).cos()).collect();
        let lc: Vec<bool> = (0..n).map(|k| k != 5).collect();
        let (mut gu, mut gv) = (vec![0.0; n], vec![0.0; n]);
        ldg_energy(&grid, &u, &v, &lc, 0.56, 0.01, -0.02, &mut gu, &mut gv);
        let e = |u: &[f64], v: &[f64]| {
            let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
            ldg_energy(&grid, u, v, &lc, 0.56, 0.01, -0.02, &mut a, &mut b)
        };
        for k in [0, 3, 7, 11] {
            let (mut up, mut um) = (u.clone(), u.clone());
            up[k] += 1e-6;
            um[k] -= 1e-6;
            let fd = (e(&up, &v) - e(&um, &v)) / 2e-6;
            assert!((fd - gu[k]).abs() < 1e-7, "u[{k}]: {fd} vs {}", gu[k]);
        }
    }

    #[test]
    fn ldg_relaxes_a_uniform_field_to_s0() {
        // no walls, periodic: any start relaxes to |Q| = s0 along the field axis
        let grid = Grid { ny: 8, nx: 8, wx: 1.0, wy: 1.0, periodic: true };
        let n = grid.len();
        let u0: Vec<f64> = (0..n).map(|k| 0.2 + 0.05 * (k as f64).sin()).collect();
        let v0 = vec![0.1; n];
        let all = vec![true; n];
        let r = relax_ldg(&grid, &u0, &v0, &all, &all, 0.5625, 0.01, 0.0, 2000, 1e-10, 0.0);
        assert!(r.converged);
        // with the field along u the minimum is v = 0, 4 u (u² − s0²) = h
        let u = r.u[0];
        assert!((4.0 * u * (u * u - 0.5625) - 0.01).abs() < 1e-8 && r.v.iter().all(|v| v.abs() < 1e-8));
    }
}
