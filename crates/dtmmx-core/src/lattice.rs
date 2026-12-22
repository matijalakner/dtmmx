//! Geometry helpers for arrays of pillars (or any other disks) on a 2D grid.

use ndarray::Array2;
use rayon::prelude::*;

/// Displacement `d` reduced to the nearest periodic image, `period` = box length
/// (no change if `period` is 0 or negative: a non-periodic direction).
pub fn minimum_image(d: f64, period: f64) -> f64 {
    if period > 0.0 {
        d - period * (d / period).round()
    } else {
        d
    }
}

/// For every grid point (x[j], y[i]): the index of the nearest centre and the displacement
/// (dx, dy) from that centre to the point, with periodic images if `period` = (Lx, Ly) is given.
/// Returns (index, dx, dy), each of shape (ny, nx). Brute force over the centres, rows in parallel.
pub fn nearest_center(
    x: &[f64],
    y: &[f64],
    centers: &[[f64; 2]],
    period: Option<[f64; 2]>,
) -> (Array2<usize>, Array2<f64>, Array2<f64>) {
    let (ny, nx) = (y.len(), x.len());
    let [lx, ly] = period.unwrap_or([0.0, 0.0]);
    let rows: Vec<Vec<(usize, f64, f64)>> = y
        .par_iter()
        .map(|&yi| {
            x.iter()
                .map(|&xj| {
                    let mut best = (usize::MAX, f64::INFINITY, 0.0, 0.0);
                    for (k, c) in centers.iter().enumerate() {
                        let dx = minimum_image(xj - c[0], lx);
                        let dy = minimum_image(yi - c[1], ly);
                        let r2 = dx * dx + dy * dy;
                        if r2 < best.1 {
                            best = (k, r2, dx, dy);
                        }
                    }
                    (best.0, best.2, best.3)
                })
                .collect()
        })
        .collect();
    let mut idx = Array2::zeros((ny, nx));
    let mut dx = Array2::zeros((ny, nx));
    let mut dy = Array2::zeros((ny, nx));
    for (i, row) in rows.iter().enumerate() {
        for (j, &(k, a, b)) in row.iter().enumerate() {
            idx[[i, j]] = k;
            dx[[i, j]] = a;
            dy[[i, j]] = b;
        }
    }
    (idx, dx, dy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimum_image_wraps_into_half_a_period() {
        assert_eq!(minimum_image(7.0, 10.0), -3.0);
        assert_eq!(minimum_image(-7.0, 10.0), 3.0);
        assert_eq!(minimum_image(3.0, 10.0), 3.0);
        assert_eq!(minimum_image(7.0, 0.0), 7.0);
    }

    #[test]
    fn nearest_center_sees_across_the_periodic_boundary() {
        let x = [0.5, 5.5, 9.5];
        let y = [0.5];
        let centers = [[1.0, 0.5], [5.0, 0.5]];
        // without periodicity x = 9.5 belongs to the centre at 5; with a 10-wide box the
        // centre at 1 is only 1.5 away (through the boundary)
        let (open, _, _) = nearest_center(&x, &y, &centers, None);
        assert_eq!(open.row(0).to_vec(), vec![0, 1, 1]);
        let (per, dx, _) = nearest_center(&x, &y, &centers, Some([10.0, 10.0]));
        assert_eq!(per.row(0).to_vec(), vec![0, 1, 0]);
        assert!((dx[[0, 2]] - (-1.5)).abs() < 1e-12);
    }
}
