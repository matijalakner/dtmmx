//! The elastic-dipole (XY) model of a pillar array: one angle θ_i per pillar (where its
//! defect sits), with the energy
//!
//! ```text
//! U = J Σ_pairs (θ_i − θ_j)² − A Σ_i cos(m θ_i) − Σ_i h_i cos(θ_i − θflow_i)
//! ```
//!
//! J couples neighbouring dipoles, A pins them to the m lattice directions (m = 6 hexagonal,
//! 4 square) and h_i is the local flow pulling the dipole along θflow_i. The dynamics is
//! overdamped, dθ/dt = −∂U/∂θ (+ optional thermal noise), integrated with explicit Euler steps.

/// The model: number of dipoles, neighbour pairs, lattice symmetry and the two constants.
pub struct XyModel {
    pub n: usize,
    pub pairs: Vec<(usize, usize)>,
    pub m: f64,
    pub a: f64,
    pub j: f64,
}

impl XyModel {
    /// Energy U(θ), and the torque −∂U/∂θ written into `torque`. `h` holds the flow strength
    /// of every dipole, `flow` the angles it pulls towards (None: no flow).
    pub fn energy_torque(&self, theta: &[f64], h: &[f64], flow: Option<&[f64]>, torque: &mut [f64]) -> f64 {
        let mut e = 0.0;
        torque.iter_mut().for_each(|t| *t = 0.0);
        for &(i, j) in &self.pairs {
            let d = theta[i] - theta[j];
            e += self.j * d * d;
            torque[i] -= 2.0 * self.j * d;
            torque[j] += 2.0 * self.j * d;
        }
        for i in 0..self.n {
            let mt = self.m * theta[i];
            e -= self.a * mt.cos();
            torque[i] -= self.m * self.a * mt.sin();
        }
        if let Some(f) = flow {
            for i in 0..self.n {
                let d = theta[i] - f[i];
                e -= h[i] * d.cos();
                torque[i] -= h[i] * d.sin();
            }
        }
        e
    }

    /// Overdamped relaxation of θ in place: θ += dt·torque (+ √(2·noise·dt)·ξ with ξ standard
    /// normal from `rng`). Without noise it stops once max|torque| < tol (after that step).
    /// Returns the number of steps taken.
    #[allow(clippy::too_many_arguments)]
    pub fn relax(
        &self,
        theta: &mut [f64],
        h: &[f64],
        flow: Option<&[f64]>,
        dt: f64,
        max_steps: usize,
        tol: f64,
        noise: f64,
        rng: &mut Rng,
    ) -> usize {
        let mut torque = vec![0.0; self.n];
        let kick = (2.0 * noise * dt).sqrt();
        for step in 0..max_steps {
            self.energy_torque(theta, h, flow, &mut torque);
            for (t, g) in theta.iter_mut().zip(&torque) {
                *t += dt * g;
            }
            if noise > 0.0 {
                for t in theta.iter_mut() {
                    *t += kick * rng.normal();
                }
            } else if torque.iter().fold(0.0f64, |a, g| a.max(g.abs())) < tol {
                return step + 1;
            }
        }
        max_steps
    }
}

/// A small, fast pseudo-random generator (xorshift64*) with normally distributed numbers
/// (Box–Muller). Not cryptographic; enough for thermal noise.
pub struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        // splitmix64 of the seed: never zero, and nearby seeds give unrelated streams
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Rng { state: (z ^ (z >> 31)) | 1, spare: None }
    }

    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11; // 53 random bits
        (bits as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Standard normal (mean 0, variance 1).
    pub fn normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        let (u1, u2) = (self.uniform(), self.uniform());
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = (2.0 * std::f64::consts::PI * u2).sin_cos();
        self.spare = Some(r * s);
        r * c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn chain(n: usize) -> XyModel {
        XyModel { n, pairs: (0..n - 1).map(|i| (i, i + 1)).collect(), m: 6.0, a: 0.5, j: 1.0 }
    }

    #[test]
    fn torque_is_minus_the_gradient() {
        let model = chain(5);
        let theta = [0.1, 0.7, -0.4, 2.0, 1.1];
        let h = [0.0, 0.3, 0.3, 0.0, 1.0];
        let flow = [0.0, 1.0, 2.0, 3.0, -1.0];
        let mut t = vec![0.0; 5];
        model.energy_torque(&theta, &h, Some(&flow), &mut t);
        for k in 0..5 {
            let (mut p, mut q) = (theta.to_vec(), theta.to_vec());
            p[k] += 1e-6;
            q[k] -= 1e-6;
            let mut tmp = vec![0.0; 5];
            let fd = (model.energy_torque(&p, &h, Some(&flow), &mut tmp)
                - model.energy_torque(&q, &h, Some(&flow), &mut tmp))
                / 2e-6;
            assert!((fd + t[k]).abs() < 1e-7, "{k}: {fd} vs {}", -t[k]);
        }
    }

    #[test]
    fn dipoles_lock_to_the_nearest_lattice_direction() {
        // uncoupled dipoles relax to the nearest multiple of 2π/6
        let model = XyModel { n: 3, pairs: vec![], m: 6.0, a: 0.5, j: 1.0 };
        let mut theta = [0.4, 1.2, -2.0];
        let steps = model.relax(&mut theta, &[0.0; 3], None, 0.02, 20000, 1e-10, 0.0, &mut Rng::new(1));
        assert!(steps < 20000);
        for (t, want) in theta.iter().zip([0.0, PI / 3.0, -2.0 * PI / 3.0]) {
            assert!((t - want).abs() < 1e-8);
        }
    }

    #[test]
    fn strong_flow_turns_a_dipole_around() {
        // h > m² A reverses a dipole that points against the flow
        let model = XyModel { n: 1, pairs: vec![], m: 6.0, a: 0.5, j: 1.0 };
        let mut theta = [0.01];
        model.relax(&mut theta, &[1.5 * 36.0 * 0.5], Some(&[PI]), 0.02, 20000, 1e-10, 0.0, &mut Rng::new(1));
        assert!((theta[0] - PI).abs() < 1e-6);
    }

    #[test]
    fn normal_numbers_have_mean_0_and_variance_1() {
        let mut rng = Rng::new(42);
        let n = 200_000;
        let x: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        let mean = x.iter().sum::<f64>() / n as f64;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.01 && (var - 1.0).abs() < 0.01, "{mean} {var}");
    }

    #[test]
    fn free_dipoles_diffuse() {
        // A = J = h = 0: θ performs a random walk with variance 2·noise·t
        let model = XyModel { n: 2000, pairs: vec![], m: 6.0, a: 0.0, j: 0.0 };
        let mut theta = vec![0.0; 2000];
        let (dt, steps, noise) = (0.01, 500, 0.3);
        model.relax(&mut theta, &vec![0.0; 2000], None, dt, steps, 0.0, noise, &mut Rng::new(7));
        let var = theta.iter().map(|t| t * t).sum::<f64>() / 2000.0;
        let want = 2.0 * noise * dt * steps as f64;
        assert!((var / want - 1.0).abs() < 0.1, "{var} vs {want}");
    }
}
