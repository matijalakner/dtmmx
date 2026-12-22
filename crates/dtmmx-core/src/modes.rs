use crate::eig::{eigvals4, null_space4};
use crate::{berreman, Epsilon, Mat4, C, ZERO};

pub fn poynting_z(v: &[C; 4]) -> f64 {
    0.5 * (v[0] * v[1].conj() - v[2] * v[3].conj()).re
}

fn par_perp(v: &[C; 4], phi: f64) -> (C, C) {
    let (s, c) = phi.sin_cos();
    (v[0] * c + v[2] * s, -v[0] * s + v[2] * c)
}

pub fn eigensystem(eps: &Epsilon, beta: f64, phi: f64) -> ([C; 4], Mat4) {
    eigensystem_of(&berreman(eps, beta, phi), phi)
}

/// Eigenvalues and sorted, normalized eigenvectors of any Berreman matrix `d`
/// (columns [p+, p−, s+, s−], |S_z| = 1); `phi` is the plane of incidence, used to name
/// p and s.
pub fn eigensystem_of(d: &Mat4, phi: f64) -> ([C; 4], Mat4) {
    let d = *d;
    let ev = eigvals4(&d);
    let scale = ev.iter().fold(1.0f64, |m, x| m.max(x.norm()));
    let tol = 1e-9 * scale;

    let mut vecs: Vec<[C; 4]> = Vec::with_capacity(4);
    let mut vals: Vec<C> = Vec::with_capacity(4);
    let mut used = [false; 4];
    for i in 0..4 {
        if used[i] { continue; }
        used[i] = true;
        let mut partner = None;
        for j in (i + 1)..4 {
            if !used[j] && (ev[i] - ev[j]).norm() < tol { partner = Some(j); break; }
        }
        let alpha = match partner { Some(j) => { used[j] = true; (ev[i] + ev[j]) * 0.5 } None => ev[i] };
        let mut a = d;
        for k in 0..4 { a[k][k] -= alpha; }
        if partner.is_some() {
            let ns = null_space4(&a, 2);
            let (v1, v2) = (ns[0], ns[1]);
            let (par1, perp1) = par_perp(&v1, phi);
            let (par2, perp2) = par_perp(&v2, phi);
            let mut vp = [ZERO; 4];
            let mut vs = [ZERO; 4];
            for k in 0..4 {
                vp[k] = perp2 * v1[k] - perp1 * v2[k];
                vs[k] = par2 * v1[k] - par1 * v2[k];
            }
            vecs.push(vp); vecs.push(vs); vals.push(alpha); vals.push(alpha);
        } else {
            vecs.push(null_space4(&a, 1)[0]); vals.push(alpha);
        }
    }

    let mut fwd: Vec<usize> = Vec::new();
    let mut bwd: Vec<usize> = Vec::new();
    for k in 0..4 {
        let v = &mut vecs[k];
        let norm2: f64 = v.iter().map(|x| x.norm_sqr()).sum();
        let sz = poynting_z(v);
        let forward;
        let scale;
        if sz.abs() > 1e-12 * norm2 {
            forward = sz > 0.0;
            scale = 1.0 / sz.abs().sqrt();
        } else {
            forward = vals[k].im > 0.0;
            let e2 = v[0].norm_sqr() + v[2].norm_sqr();
            scale = 1.0 / e2.sqrt();
        }
        for x in v.iter_mut() { *x *= scale; }
        if forward { fwd.push(k) } else { bwd.push(k) }
    }
    let nan = C::new(f64::NAN, f64::NAN);
    if fwd.len() != 2 { return ([nan; 4], [[nan; 4]; 4]); }

    let pweight = |v: &[C; 4]| { let (a, b) = par_perp(v, phi); a.norm_sqr() / (a.norm_sqr() + b.norm_sqr()) };
    for pair in [&mut fwd, &mut bwd] {
        if pweight(&vecs[pair[1]]) > pweight(&vecs[pair[0]]) { pair.swap(0, 1); }
    }
    let order = [fwd[0], bwd[0], fwd[1], bwd[1]];

    let mut alpha = [ZERO; 4];
    let mut f = [[ZERO; 4]; 4];
    for (slot, &k) in order.iter().enumerate() {
        let v = vecs[k];
        let (par, perp) = par_perp(&v, phi);
        let x = if slot < 2 { par } else { perp };
        let phase = if x.norm() > 0.0 { x.conj() / x.norm() } else { C::new(1.0, 0.0) };
        alpha[slot] = vals[k];
        for r in 0..4 { f[r][slot] = v[r] * phase; }
    }
    (alpha, f)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn col(f: &Mat4, j: usize) -> [C; 4] { [f[0][j], f[1][j], f[2][j], f[3][j]] }
    fn check_eigen(eps: &Epsilon, beta: f64, phi: f64) {
        let d = berreman(eps, beta, phi);
        let (alpha, f) = eigensystem(eps, beta, phi);
        for j in 0..4 {
            let v = col(&f, j);
            for i in 0..4 {
                let mut lhs = ZERO; for k in 0..4 { lhs += d[i][k] * v[k]; }
                assert!((lhs - alpha[j] * v[i]).norm() < 1e-10, "residual mode {} {:?}", j, alpha);
            }
        }
    }
    #[test] fn iso_fields() {
        let (alpha, f) = eigensystem(&Epsilon::isotropic(1.5), 0.5, 0.0);
        let kz = 2.0f64.sqrt();
        let s = 1.0 / (0.5 * kz).sqrt();
        println!("{:?}\n{:?}", alpha, f);
        assert!((f[0][0] - C::new(kz / 1.5 * s, 0.0)).norm() < 1e-12);
        assert!((f[1][0] - C::new(1.5 * s, 0.0)).norm() < 1e-12);
        for (j, sgn) in [1.0, -1.0, 1.0, -1.0].iter().enumerate() {
            assert!((poynting_z(&col(&f, j)) - sgn).abs() < 1e-12);
            assert!((alpha[j].re - sgn * kz).abs() < 1e-12);
        }
    }
    #[test] fn residuals() {
        let (no2, ne2) = (C::new(2.25, 0.0), C::new(2.89, 0.0));
        check_eigen(&Epsilon::isotropic(1.5), 0.5, 0.7);
        check_eigen(&Epsilon::isotropic(1.5), 0.0, 0.0);
        check_eigen(&Epsilon::from_principal([no2, no2, ne2], 0.2, 0.9, 0.4), 0.3, 1.0);
        check_eigen(&Epsilon::from_principal([no2, no2, ne2], 0.0, 0.0, 0.0), 0.0, 0.0);
        check_eigen(&Epsilon::isotropic(1.0), 1.2, 0.3);
        check_eigen(&Epsilon::from_principal([C::new(2.25,0.1), C::new(2.4,0.0), ne2], 0.5, 0.3, 1.1), 0.8, 2.0);
    }
    #[test] fn evanescent_sorted() {
        let (alpha, _) = eigensystem(&Epsilon::isotropic(1.0), 1.2, 0.0);
        assert!(alpha[0].im > 0.0 && alpha[2].im > 0.0 && alpha[1].im < 0.0);
    }
}
