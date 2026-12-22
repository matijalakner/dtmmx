//! Eigenvalues and eigenvectors of general complex 4x4 matrices.
//!
//! Eigenvalues are computed with a shifted QR iteration on the Hessenberg
//! form, which (unlike polynomial root finding) keeps full precision for
//! semisimple repeated eigenvalues such as those of isotropic media.
//! Eigenvectors are obtained as the null space of `A - alpha I` by Gaussian
//! elimination with full pivoting.

use crate::{Mat4, ONE, ZERO};
type Vec4 = [C; 4];
use num_complex::Complex64 as C;

/// Complex Givens rotation that zeroes `b` against `a`.
/// Returns (c, s) with G = [[c, s], [-conj(s), c]].
#[inline]
fn givens(a: C, b: C) -> (f64, C) {
    let na = a.norm();
    let nb = b.norm();
    let r = na.hypot(nb);
    if r == 0.0 {
        return (1.0, ZERO);
    }
    if na == 0.0 {
        return (0.0, b.conj() / nb);
    }
    let c = na / r;
    let s = (a / na) * b.conj() / r;
    (c, s)
}

#[inline]
fn rot_rows(h: &mut Mat4, p: usize, q: usize, c: f64, s: C, cols: std::ops::RangeInclusive<usize>) {
    for j in cols {
        let x = h[p][j];
        let y = h[q][j];
        h[p][j] = x * c + s * y;
        h[q][j] = -s.conj() * x + y * c;
    }
}

#[inline]
fn rot_cols(h: &mut Mat4, p: usize, q: usize, c: f64, s: C, rows: std::ops::RangeInclusive<usize>) {
    for i in rows {
        let x = h[i][p];
        let y = h[i][q];
        h[i][p] = x * c + s.conj() * y;
        h[i][q] = -s * x + y * c;
    }
}

/// Reduces `a` to upper Hessenberg form by unitary similarity.
fn hessenberg(a: &Mat4) -> Mat4 {
    let mut h = *a;
    for col in 0..2 {
        for row in ((col + 2)..4).rev() {
            let (c, s) = givens(h[row - 1][col], h[row][col]);
            rot_rows(&mut h, row - 1, row, c, s, 0..=3);
            rot_cols(&mut h, row - 1, row, c, s, 0..=3);
            h[row][col] = ZERO;
        }
    }
    h
}

fn wilkinson(a: C, b: C, c: C, d: C) -> C {
    let half = (a - d) * 0.5;
    let disc = (half * half + b * c).sqrt();
    let m1 = (a + d) * 0.5 + disc;
    let m2 = (a + d) * 0.5 - disc;
    if (m1 - d).norm() < (m2 - d).norm() {
        m1
    } else {
        m2
    }
}

/// Eigenvalues of a general complex 4x4 matrix (unordered).
pub fn eigvals4(a: &Mat4) -> [C; 4] {
    // NaN or infinite input: no eigenvalues to find, and QR would never converge
    if a.iter().flatten().any(|x| !x.is_finite()) {
        return [C::new(f64::NAN, f64::NAN); 4];
    }
    let mut h = hessenberg(a);
    let scale = h.iter().flatten().fold(0.0f64, |m, v| m.max(v.norm())).max(f64::MIN_POSITIVE);
    let eps = f64::EPSILON;
    let mut out = [ZERO; 4];
    let mut hi: isize = 3;
    let mut iter = 0usize;
    while hi >= 0 {
        let hiu = hi as usize;
        if hiu == 0 {
            out[0] = h[0][0];
            break;
        }
        // find the start of the active unreduced block
        let mut lo = hiu;
        while lo > 0 {
            let sub = h[lo][lo - 1].norm();
            let diag = h[lo][lo].norm() + h[lo - 1][lo - 1].norm();
            if sub <= eps * diag || sub <= eps * eps * scale {
                h[lo][lo - 1] = ZERO;
                break;
            }
            lo -= 1;
        }
        if lo == hiu {
            out[hiu] = h[hiu][hiu];
            hi -= 1;
            iter = 0;
            continue;
        }
        if lo + 1 == hiu {
            // 2x2 block: solve directly
            let (a11, a12, a21, a22) = (h[lo][lo], h[lo][hiu], h[hiu][lo], h[hiu][hiu]);
            let half = (a11 - a22) * 0.5;
            let disc = (half * half + a12 * a21).sqrt();
            let mean = (a11 + a22) * 0.5;
            out[lo] = mean + disc;
            out[hiu] = mean - disc;
            hi -= 2;
            iter = 0;
            continue;
        }
        iter += 1;
        let mut mu = wilkinson(h[hiu - 1][hiu - 1], h[hiu - 1][hiu], h[hiu][hiu - 1], h[hiu][hiu]);
        if iter % 11 == 0 {
            // exceptional shift to break cycles
            mu = h[hiu][hiu] + C::new(h[hiu][hiu - 1].norm(), 0.0);
        }
        assert!(iter < 300, "QR iteration did not converge");
        // explicit shifted QR step on the active block
        for k in lo..=hiu {
            h[k][k] -= mu;
        }
        let mut rots: [(f64, C); 3] = [(1.0, ZERO); 3];
        for k in lo..hiu {
            let (c, s) = givens(h[k][k], h[k + 1][k]);
            rot_rows(&mut h, k, k + 1, c, s, k..=hiu);
            h[k + 1][k] = ZERO;
            rots[k - lo] = (c, s);
        }
        for k in lo..hiu {
            let (c, s) = rots[k - lo];
            rot_cols(&mut h, k, k + 1, c, s, lo..=(k + 2).min(hiu));
        }
        for k in lo..=hiu {
            h[k][k] += mu;
        }
    }
    out
}

/// Null space of a 4x4 matrix of an expected dimension `nullity` (1 or 2).
///
/// Uses Gaussian elimination with full pivoting for `4 - nullity` steps and
/// back substitution. Returns `nullity` vectors (unnormalized).
pub fn null_space4(a: &Mat4, nullity: usize) -> Vec<Vec4> {
    let rank = 4 - nullity.clamp(1, 3);
    let mut m = *a;
    let mut perm = [0usize, 1, 2, 3]; // column permutation
    for k in 0..rank {
        // full pivot search in sub-block
        let (mut pr, mut pc, mut best) = (k, k, -1.0);
        for (i, row) in m.iter().enumerate().skip(k) {
            for (j, v) in row.iter().enumerate().skip(k) {
                let n = v.norm();
                if n > best {
                    best = n;
                    pr = i;
                    pc = j;
                }
            }
        }
        m.swap(k, pr);
        for row in m.iter_mut() {
            row.swap(k, pc);
        }
        perm.swap(k, pc);
        let piv = m[k][k];
        if piv == ZERO {
            continue;
        }
        for i in (k + 1)..4 {
            let f = m[i][k] / piv;
            if f != ZERO {
                for j in k..4 {
                    let t = m[k][j];
                    m[i][j] -= f * t;
                }
            }
        }
    }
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
        let mut x = [ZERO; 4];
        for (k, &p) in perm.iter().enumerate() {
            x[p] = y[k];
        }
        out.push(x);
    }
    out
}

