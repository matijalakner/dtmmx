//! The analytic multi-defect Ansatz of Čopar & Kos (Soft Matter 20, 6894 (2024)) for the
//! in-plane director around an array of pillars:
//!
//! ```text
//! φ(z) = φ0 + Σ_j k_j arg(z − z_j) + Σ_i μ_i ln(|z − c_i| / R)
//! ```
//!
//! Sources (pillars +1, defects −1, image charges) are grouped into clusters, one per pillar.
//! A neutral cluster (total winding 0) only contributes a slowly decaying (1/r) phase; it is
//! summed exactly within `r1` of its pillar and switched off smoothly between `r1` and `r2`
//! (otherwise a finite lattice adds an artificial uniform phase gradient). Charged clusters
//! (vacancies, double occupancy) are summed everywhere.

use num_complex::Complex64 as C;
use rayon::prelude::*;
use std::f64::consts::PI;

/// Angle wrapped into (−π, π] (the same rule as numpy `pi - mod(pi - a, 2 pi)`).
pub fn wrap(a: f64) -> f64 {
    PI - (PI - a).rem_euclid(2.0 * PI)
}

/// One pillar with its defects and image charges.
pub struct Cluster {
    pub center: C,
    pub sources: Vec<(C, f64)>, // (position, winding number)
    pub neutral: bool,
}

impl Cluster {
    pub fn new(center: C, sources: Vec<(C, f64)>) -> Self {
        let total: f64 = sources.iter().map(|s| s.1).sum();
        Cluster { center, sources, neutral: total.abs() < 0.5 }
    }
}

/// Smooth switch-off of a neutral cluster: 1 for r ≤ r1, 0 for r ≥ r2, cosine in between.
pub fn taper(r: f64, r1: f64, r2: f64) -> f64 {
    let t = ((r2 - r) / (r2 - r1)).clamp(0.0, 1.0);
    0.5 - 0.5 * (PI * t).cos()
}

/// Phase of the Ansatz at one point.
pub fn phase_at(z: C, clusters: &[Cluster], phi0: f64, r1: f64, r2: f64, mu: Option<(&[f64], f64)>) -> f64 {
    let mut phi = phi0;
    for c in clusters {
        let r = (z - c.center).norm();
        if c.neutral && r >= r2 {
            continue; // the taper is exactly zero there
        }
        let f: f64 = c.sources.iter().map(|&(zs, k)| k * (z - zs).arg()).sum();
        phi += if !c.neutral {
            f
        } else if r < r1 {
            f
        } else {
            taper(r, r1, r2) * wrap(f)
        };
    }
    if let Some((mu, radius)) = mu {
        for (c, &m) in clusters.iter().zip(mu) {
            if m != 0.0 {
                phi += m * ((z - c.center).norm().max(1e-9) / radius).ln();
            }
        }
    }
    phi
}

/// The Ansatz at many points, in parallel. `mu`: optional spiral charge per cluster and the
/// pillar radius R of the logarithm.
pub fn phase(points: &[C], clusters: &[Cluster], phi0: f64, r1: f64, r2: f64, mu: Option<(&[f64], f64)>) -> Vec<f64> {
    points.par_iter().map(|&z| phase_at(z, clusters, phi0, r1, r2, mu)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_matches_numpy() {
        for (a, w) in [(3.0 * PI, PI), (-PI, PI), (PI, PI), (0.5, 0.5), (-4.0, -4.0 + 2.0 * PI)] {
            assert!((wrap(a) - w).abs() < 1e-12, "{a} -> {}", wrap(a));
        }
    }

    #[test]
    fn a_single_plus_one_is_radial() {
        let cl = [Cluster::new(C::new(0.0, 0.0), vec![(C::new(0.0, 0.0), 1.0)])];
        for z in [C::new(1.0, 0.0), C::new(0.0, 2.0), C::new(-1.0, -1.0)] {
            let phi = phase_at(z, &cl, 0.0, 1.0, 2.0, None);
            assert!((wrap(phi - z.arg())).abs() < 1e-12);
        }
    }

    #[test]
    fn a_neutral_pair_fades_out_smoothly() {
        // +1 at the origin, −1 at (1, 0): neutral, switched off between r1 = 5 and r2 = 10
        let cl = [Cluster::new(C::new(0.0, 0.0), vec![(C::new(0.0, 0.0), 1.0), (C::new(1.0, 0.0), -1.0)])];
        let at = |x: f64| phase_at(C::new(0.0, x), &cl, 0.3, 5.0, 10.0, None);
        assert!((at(4.0) - 0.3 - (-(C::new(-1.0, 4.0)).arg() + PI / 2.0)).abs() < 1e-12);
        assert!((at(10.0) - 0.3).abs() < 1e-15);
        let (a, b) = (at(7.4999), at(7.5001));
        assert!((a - b).abs() < 1e-4); // continuous
    }

    #[test]
    fn spiral_charge_adds_a_logarithm() {
        let cl = [Cluster::new(C::new(0.0, 0.0), vec![(C::new(0.0, 0.0), 1.0)])];
        let mu = [0.2];
        let z = C::new(3.0, 0.0);
        let phi = phase_at(z, &cl, 0.0, 1.0, 2.0, Some((&mu, 1.5)));
        assert!((phi - 0.2 * 2.0f64.ln()).abs() < 1e-12);
    }
}
