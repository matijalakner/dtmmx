use crate::{Mat4, C, ZERO, ONE};
use std::ops::RangeInclusive;

/// Helpers
fn givens(a: C, b: C) -> (f64, C) {
    let na = a.norm();
    let nb = b.norm();
    let r = na.hypot(nb);
    let mut c = 0.0;
    let mut s = ZERO;
    if r == 0.0 {
        c = 1.0;   
    } else if a.norm() == 0.0 {
        s = b.conj() / nb;
    } else {
        c = na / r;
        s = a / na * b.conj() / r;
    }
    (c, s)
}
fn rot_rows(h: &mut Mat4, p: usize, q: usize, c: f64, s: C, cols: RangeInclusive<usize>) {
    for j in cols {
        let x = h[p][j];
        let y = h[q][j];
        h[p][j] = c * x + s * y;
        h[q][j] = -s.conj() * x + c * y;
    }
}
fn rot_cols(h: &mut Mat4, p: usize, q: usize, c: f64, s: C, rows: RangeInclusive<usize>) {
    for i in rows {
        let x = h[i][p];
        let y = h[i][q];
        h[i][p] = c * x + s.conj() * y;
        h[i][q] = -s * x + c * y;
    }
}

/// Reduces `a` to upper Hessenberg form by unitary similarity (eigenvalues unchanged).
fn hessenberg(a: &Mat4) -> Mat4 {
    let mut h = *a;
    for col in 0..2 {
        // zero h[3][col], then h[2][col] (for col = 0), working bottom-up
        for row in ((col + 2)..4).rev() {
            let (c, s) = givens(h[row - 1][col], h[row][col]);
            rot_rows(&mut h, row - 1, row, c, s, 0..=3);
            rot_cols(&mut h, row - 1, row, c, s, 0..=3);
            h[row][col] = ZERO; // exact zero instead of round-off noise
        }
    }
    h
}

/// Eigenvalue of the 2x2 block [[a, b], [c, d]] closest to d (Wilkinson shift).
fn wilkinson(a: C, b: C, c: C, d: C) -> C {
    let half = (a - d) * 0.5;
    let disc = (half * half + b * c).sqrt();
    let m1 = (a + d) * 0.5 + disc;
    let m2 = (a + d) * 0.5 - disc;
    if (m1 - d).norm() < (m2 - d).norm() { m1 } else { m2 }
}

/// Eigenvalues of a general complex 4x4 matrix (in no particular order).
pub fn eigvals4(a: &Mat4) -> [C; 4] {
    // NaN or infinite input: no eigenvalues to find, and QR would never converge
    if a.iter().flatten().any(|x| !x.is_finite()) {
        return [C::new(f64::NAN, f64::NAN); 4];
    }
    let mut h = hessenberg(a);
    let scale = h.iter().flatten().fold(0.0f64, |m, v| m.max(v.norm())).max(f64::MIN_POSITIVE);
    let eps = f64::EPSILON;
    let mut out = [ZERO; 4];

    let mut hi: isize = 3; // last row of the active block (isize so it can become -1)
    let mut iter = 0;
    while hi >= 0 {
        let hiu = hi as usize;
        if hiu == 0 {
            out[0] = h[0][0];
            break;
        }
        // find `lo`: start of the unreduced block ending at `hiu`
        let mut lo = hiu;
        while lo > 0 {
            let sub = h[lo][lo - 1].norm();
            let diag = h[lo][lo].norm() + h[lo - 1][lo - 1].norm();
            if sub <= eps * diag || sub <= eps * eps * scale {
                h[lo][lo - 1] = ZERO; // deflate
                break;
            }
            lo -= 1;
        }
        if lo == hiu {
            // 1x1 block: eigenvalue found
            out[hiu] = h[hiu][hiu];
            hi -= 1;
            iter = 0;
            continue;
        }
        if lo + 1 == hiu {
            // 2x2 block: solve the quadratic directly
            let (a11, a12, a21, a22) = (h[lo][lo], h[lo][hiu], h[hiu][lo], h[hiu][hiu]);
            let half = (a11 - a22) * 0.5;
            let disc = (half * half + a12 * a21).sqrt();
            out[lo] = (a11 + a22) * 0.5 + disc;
            out[hiu] = (a11 + a22) * 0.5 - disc;
            hi -= 2;
            iter = 0;
            continue;
        }
        // one shifted QR step on rows/cols lo..=hiu
        iter += 1;
        assert!(iter < 300, "QR iteration did not converge");
        let mut mu = wilkinson(h[hiu - 1][hiu - 1], h[hiu - 1][hiu], h[hiu][hiu - 1], h[hiu][hiu]);
        if iter % 11 == 0 {
            mu += h[hiu][hiu - 1].norm(); // "exceptional shift" to escape rare cycles
        }
        for k in lo..=hiu {
            h[k][k] -= mu;
        }
        let mut rots = [(1.0, ZERO); 3];
        for k in lo..hiu {
            // QR: zero the subdiagonal with Givens rotations from the left
            let (c, s) = givens(h[k][k], h[k + 1][k]);
            rot_rows(&mut h, k, k + 1, c, s, k..=hiu);
            h[k + 1][k] = ZERO;
            rots[k - lo] = (c, s);
        }
        for k in lo..hiu {
            // RQ: apply the same rotations from the right
            let (c, s) = rots[k - lo];
            rot_cols(&mut h, k, k + 1, c, s, lo..=(k + 2).min(hiu));
        }
        for k in lo..=hiu {
            h[k][k] += mu;
        }
    }
    out
}

/// Null space of a 4x4 matrix with expected dimension `nullity` (1 or 2).
pub fn null_space4(a: &Mat4, nullity: usize) -> Vec<[C; 4]> {
    let rank = 4 - nullity.clamp(1, 3);
    let mut m = *a;
    let mut perm = [0usize, 1, 2, 3]; // tracks column swaps
    for k in 0..rank {
        // find the largest element in the remaining block
        let (mut pr, mut pc, mut best) = (k, k, -1.0);
        for (i, row) in m.iter().enumerate().skip(k) {
            for (j, v) in row.iter().enumerate().skip(k) {
                if v.norm() > best {
                    best = v.norm();
                    pr = i;
                    pc = j;
                }
            }
        }
        m.swap(k, pr);                      // swap rows
        for row in m.iter_mut() {           // swap columns
            row.swap(k, pc);
        }
        perm.swap(k, pc);
        let piv = m[k][k];
        if piv == ZERO {
            continue;
        }
        for i in (k + 1)..4 {
            let f = m[i][k] / piv;
            for j in k..4 {
                let t = m[k][j];
                m[i][j] -= f * t;
            }
        }
    }
    // one solution per free variable
    let mut out = Vec::with_capacity(4 - rank);
    for free in rank..4 {
        let mut y = [ZERO; 4];
        y[free] = ONE;
        for i in (0..rank).rev() {
            let mut acc = ZERO;
            for j in (i + 1)..4 {
                acc += m[i][j] * y[j];
            }
            y[i] = if m[i][i] == ZERO { ZERO } else { -acc / m[i][i] };
        }
        let mut x = [ZERO; 4];          // undo the column permutation
        for (k, &p) in perm.iter().enumerate() {
            x[p] = y[k];
        }
        out.push(x);
    }
    out
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::{berreman, Epsilon};
    use crate::C;

    /// sort by real part, then imaginary, so we can compare lists
    fn sorted(mut v: Vec<C>) -> Vec<C> {
        v.sort_by(|a, b| (a.re, a.im).partial_cmp(&(b.re, b.im)).unwrap());
        v
    }

    #[test]
    fn eig_isotropic_oblique() {
        // n = 1.5, beta = 0.5, any phi: kz = +-sqrt(n² - beta²), each twice
        let d = berreman(&Epsilon::isotropic(1.5), 0.5, 0.7);
        let ev = sorted(eigvals4(&d).to_vec());
        let kz = (2.25f64 - 0.25).sqrt();
        for (got, want) in ev.iter().zip([-kz, -kz, kz, kz]) {
            assert!((got - C::new(want, 0.0)).norm() < 1e-12, "{:?}", ev);
        }
    }

    #[test]
    fn eig_uniaxial_ordinary_wave() {
        // tilted uniaxial crystal: the ordinary wave always has kz = +-sqrt(no² - beta²)
        let (no2, ne2) = (C::new(2.25, 0.0), C::new(2.89, 0.0));
        let eps = Epsilon::from_principal([no2, no2, ne2], 0.2, 0.9, 0.4);
        let ev = eigvals4(&berreman(&eps, 0.3, 1.0));
        let ko = (2.25f64 - 0.09).sqrt();
        assert!(ev.iter().any(|x| (x - C::new(ko, 0.0)).norm() < 1e-12));
        assert!(ev.iter().any(|x| (x + C::new(ko, 0.0)).norm() < 1e-12));
    }

    #[test]
    fn eig_total_internal_reflection() {
        // beta > n: evanescent waves, kz = +-i*sqrt(beta² - n²)
        let ev = sorted(eigvals4(&berreman(&Epsilon::isotropic(1.0), 1.2, 0.0)).to_vec());
        let k = (1.44f64 - 1.0).sqrt();
        assert!((ev[3] - C::new(0.0, k)).norm() < 1e-12, "{:?}", ev);
    }
}