pub mod ansatz;
pub mod color;
pub mod diffraction;
pub mod director;
pub mod dispersion;
pub mod eig;
pub mod interface;
pub mod jones;
pub mod lattice;
pub mod lbfgs;
pub mod material;
pub mod medium;
pub mod modes;
pub mod reflection;
pub mod relax;
pub mod relax2d;
pub mod shg;
pub mod smatrix;
pub mod stack;
pub mod xy;

pub use material::{berreman, Epsilon};
pub use num_complex::Complex64 as C;

/// A 4x4 complex matrix: an array of 4 rows, each an array of 4 numbers.
pub type Mat4 = [[C; 4]; 4];

pub const ZERO: C = C::new(0.0, 0.0);
pub const ONE: C = C::new(1.0, 0.0);

/// Returns the 4x4 identity matrix.
pub fn eye4() -> Mat4 {
    let mut m = [[ZERO; 4]; 4];
    for i in 0..4 {
        m[i][i] = ONE;
    }
    m
}

/// Returns the matrix product a·b.
pub fn matmul4(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[ZERO; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut sum = ZERO;
            for k in 0..4 {
                sum += a[i][k] * b[k][j];
            }
            out[i][j] = sum;
        }
    }
    out
}

/// Returns the matrix-vector product a·v.
pub fn matvec4(a: &Mat4, v: &[C; 4]) -> [C; 4] {
    let mut out_v = [ZERO; 4];
    for i in 0..4 {
        let mut sum = ZERO;
        for j in 0..4 {
            sum += a[i][j] * v[j];
        }
        out_v[i] = sum;
    }
    out_v
}

/// Inverse of a 4x4 matrix. Returns None if the matrix is singular.
pub fn inv4(a: &Mat4) -> Option<Mat4> {
    let mut m = *a;
    let mut inv = eye4();

    for col in 0..4 {
        // 1. Pivot: find the row (from `col` down) with the largest |m[r][col]|
        let mut piv = col;
        let mut best = m[col][col].norm();
        for r in (col + 1)..4 {
            let v = m[r][col].norm();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best == 0.0 {
            return None;
        }
        m.swap(col, piv);
        inv.swap(col, piv);

        // 2. Normalize: make the diagonal element 1
        let d = ONE / m[col][col];
        for j in 0..4 {
            m[col][j] *= d;
            inv[col][j] *= d;
        }

        // 3. Eliminate: zero column `col` in every other row
        for r in 0..4 {
            if r != col {
                let f = m[r][col];
                for j in 0..4 {
                    m[r][j] -= f * m[col][j];
                    inv[r][j] -= f * inv[col][j];
                }
            }
        }
    }
    Some(inv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_times_matrix_is_matrix() {
        let mut a = [[ZERO; 4]; 4];
        a[0][1] = C::new(2.0, -1.0);
        a[3][2] = C::new(0.5, 3.0);
        assert_eq!(matmul4(&eye4(), &a), a);
        assert_eq!(matmul4(&a, &eye4()), a);
    }

    #[test]
    fn multiplication_is_not_commutative() {
        let mut a = [[ZERO; 4]; 4];
        let mut b = [[ZERO; 4]; 4];
        a[0][1] = ONE;
        b[1][2] = ONE;
        assert_ne!(matmul4(&a, &b), matmul4(&b, &a));
    }

    #[test]
    fn matvec_simple() {
        let mut a = [[ZERO; 4]; 4];
        a[0][1] = C::new(2.0, 0.0);
        a[2][3] = C::new(0.0, 1.0);
        let v = [ONE, C::new(3.0, 0.0), ONE, C::new(1.0, 1.0)];
        let expected = [C::new(6.0, 0.0), ZERO, C::new(-1.0, 1.0), ZERO];
        assert_eq!(matvec4(&a, &v), expected);
    }

    #[test]
    fn inverse_roundtrip() {
        let mut a = [[ZERO; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                a[i][j] = C::new(((i * 7 + j * 3) % 5) as f64 + 0.3, i as f64 - 0.5 * j as f64);
            }
        }
        let ai = inv4(&a).expect("matrix should be invertible");
        let p = matmul4(&a, &ai);
        for i in 0..4 {
            for j in 0..4 {
                let expected = if i == j { ONE } else { ZERO };
                assert!((p[i][j] - expected).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn singular_matrix_gives_none() {
        let a = [[ZERO; 4]; 4];
        assert!(inv4(&a).is_none());
    }
}
