//! Limited-memory BFGS minimisation of a smooth function of many variables.
//!
//! L-BFGS approximates the inverse Hessian from the last `m` steps and gradient changes
//! (the "two-loop recursion", Nocedal & Wright, Numerical Optimization, Alg. 7.4) and takes
//! steps along that quasi-Newton direction with a backtracking (Armijo) line search.

use std::collections::VecDeque;

/// Outcome of `minimize`.
#[derive(Debug, Clone)]
pub struct Minimum {
    pub x: Vec<f64>,
    pub value: f64,
    pub iterations: usize,
    pub converged: bool,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Minimises f, where `f(x)` returns (value, gradient). Stops when the largest gradient
/// component is below `gtol`, when a step lowers f by less than `ftol` relative to
/// max(|f|, 1) (scipy's L-BFGS-B uses ftol = 2.2e-9), or after `max_iter` iterations;
/// `m` = number of stored pairs.
pub fn minimize(
    mut f: impl FnMut(&[f64]) -> (f64, Vec<f64>),
    x0: Vec<f64>,
    m: usize,
    max_iter: usize,
    gtol: f64,
    ftol: f64,
) -> Minimum {
    let mut x = x0;
    let (mut fx, mut g) = f(&x);
    let mut history: VecDeque<(Vec<f64>, Vec<f64>, f64)> = VecDeque::with_capacity(m); // (s, y, 1/(y·s))
    for it in 0..max_iter {
        if g.iter().fold(0.0f64, |a, v| a.max(v.abs())) < gtol {
            return Minimum { x, value: fx, iterations: it, converged: true };
        }
        // the two-loop recursion: d = −H·g with H built from the stored (s, y) pairs
        let mut q = g.clone();
        let mut a = vec![0.0; history.len()];
        for (k, (s, y, rho)) in history.iter().enumerate().rev() {
            a[k] = rho * dot(s, &q);
            q.iter_mut().zip(y).for_each(|(qi, yi)| *qi -= a[k] * yi);
        }
        let gamma = history.back().map_or(1.0, |(s, y, _)| dot(s, y) / dot(y, y));
        let mut r: Vec<f64> = q.iter().map(|v| gamma * v).collect();
        for (k, (s, y, rho)) in history.iter().enumerate() {
            let b = rho * dot(y, &r);
            r.iter_mut().zip(s).for_each(|(ri, si)| *ri += (a[k] - b) * si);
        }
        let d: Vec<f64> = r.iter().map(|v| -v).collect();
        // backtracking line search on f(x + t d) ≤ f(x) + c1 t (g·d)
        let mut slope = dot(&g, &d);
        let mut d = d;
        if slope >= 0.0 {
            // not a descent direction (should not happen): restart with steepest descent
            history.clear();
            d = g.iter().map(|v| -v).collect();
            slope = dot(&g, &d);
        }
        let mut t = if history.is_empty() { 1.0 / g.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0) } else { 1.0 };
        let (x_new, f_new, g_new) = loop {
            let xt: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a + t * b).collect();
            let (ft, gt) = f(&xt);
            if ft <= fx + 1e-4 * t * slope || t < 1e-20 {
                break (xt, ft, gt);
            }
            t *= 0.5;
        };
        let s: Vec<f64> = x_new.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = g_new.iter().zip(&g).map(|(a, b)| a - b).collect();
        let ys = dot(&y, &s);
        if ys > 1e-12 * dot(&y, &y).sqrt() * dot(&s, &s).sqrt() {
            if history.len() == m {
                history.pop_front();
            }
            history.push_back((s, y, 1.0 / ys));
        }
        if fx - f_new <= ftol * fx.abs().max(f_new.abs()).max(1.0) {
            // no more progress: converged if the step was a proper one
            let ok = t >= 1e-20;
            return Minimum { x: x_new, value: f_new, iterations: it + 1, converged: ok };
        }
        x = x_new;
        fx = f_new;
        g = g_new;
    }
    Minimum { x, value: fx, iterations: max_iter, converged: false }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadratic_bowl() {
        // f = Σ a_i (x_i − i)², minimum at x_i = i
        let a: Vec<f64> = (0..20).map(|i| 1.0 + i as f64).collect();
        let f = |x: &[f64]| {
            let v = x.iter().enumerate().map(|(i, xi)| a[i] * (xi - i as f64).powi(2)).sum();
            let g = x.iter().enumerate().map(|(i, xi)| 2.0 * a[i] * (xi - i as f64)).collect();
            (v, g)
        };
        let r = minimize(f, vec![0.0; 20], 10, 200, 1e-10, 0.0);
        assert!(r.converged);
        assert!(r.x.iter().enumerate().all(|(i, xi)| (xi - i as f64).abs() < 1e-9));
    }

    #[test]
    fn rosenbrock() {
        // the classic curved valley, minimum at (1, 1)
        let f = |x: &[f64]| {
            let (a, b) = (x[0], x[1]);
            let v = (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2);
            let g = vec![-2.0 * (1.0 - a) - 400.0 * a * (b - a * a), 200.0 * (b - a * a)];
            (v, g)
        };
        let r = minimize(f, vec![-1.2, 1.0], 5, 1000, 1e-9, 0.0);
        assert!(r.converged, "{r:?}");
        assert!((r.x[0] - 1.0).abs() < 1e-6 && (r.x[1] - 1.0).abs() < 1e-6);
    }
}
