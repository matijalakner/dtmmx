//! Reflection microscopy: light goes down through a sample, reflects off a mirror,
//! and comes back up through the sample (single pass each way; reflections at the
//! internal interfaces and at the top are neglected).

use crate::diffraction::{fft2, fft_k, mean_epsilon, propagate_stack_many_ref, propagate_stack_ref};
#[cfg(test)]
use crate::diffraction::DEFAULT_BETAMAX;
use crate::modes::eigensystem;
use crate::smatrix::SMatrix;
use crate::stack::{inv2, Mat2};
use crate::{Epsilon, C, ZERO};
use ndarray::{Array2, Array3, Axis};
use std::f64::consts::PI;

fn mul2(a: &Mat2, b: &Mat2) -> Mat2 {
    let mut o = [[ZERO; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                o[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    o
}

/// Reflection matrix acting on the transverse E field (Ex, Ey) of a plane wave that
/// travels down through `medium` and reflects at a half-space `mirror`.
/// Returns E_up = R · E_down, both evaluated at the mirror surface.
pub fn mirror_jones(medium: &Epsilon, mirror: &Epsilon, beta: f64, phi: f64) -> Option<Mat2> {
    let (_, f) = eigensystem(medium, beta, phi);
    let (_, f_m) = eigensystem(mirror, beta, phi);
    let r_modes = SMatrix::interface(&f, &f_m)?.s11; // backward amplitudes from forward ones
    let e_fwd = [[f[0][0], f[0][2]], [f[2][0], f[2][2]]];
    let e_bwd = [[f[0][1], f[0][3]], [f[2][1], f[2][3]]];
    Some(mul2(&e_bwd, &mul2(&r_modes, &inv2(&e_fwd)?)))
}

/// Applies the mirror to a field at its surface, plane wave by plane wave.
pub fn reflect_at_mirror(
    field: &mut Array3<C>,
    pixelsize: f64,
    wavelength: f64,
    medium: &Epsilon,
    mirror: &Epsilon,
    betamax: f64,
) -> bool {
    use rayon::prelude::*;
    let (_, ny, nx) = field.dim();
    let k0 = 2.0 * PI / wavelength;
    let (kx, ky) = (fft_k(nx, pixelsize), fft_k(ny, pixelsize));
    let cutoff = betamax * medium.lowest_index();
    let mut ex = field.index_axis(Axis(0), 0).to_owned();
    let mut ey = field.index_axis(Axis(0), 1).to_owned();
    fft2(&mut ex, false);
    fft2(&mut ey, false);
    let rows: Vec<Option<Vec<Mat2>>> = (0..ny)
        .into_par_iter()
        .map(|iy| {
            (0..nx)
                .map(|ix| {
                    let beta = (kx[ix] * kx[ix] + ky[iy] * ky[iy]).sqrt() / k0;
                    if beta >= cutoff {
                        return Some([[ZERO; 2]; 2]); // removed, as in the propagation
                    }
                    mirror_jones(medium, mirror, beta, ky[iy].atan2(kx[ix]))
                })
                .collect()
        })
        .collect();
    for (iy, row) in rows.into_iter().enumerate() {
        let Some(row) = row else { return false };
        for (ix, r) in row.into_iter().enumerate() {
            let (a, b) = (ex[[iy, ix]], ey[[iy, ix]]);
            ex[[iy, ix]] = r[0][0] * a + r[0][1] * b;
            ey[[iy, ix]] = r[1][0] * a + r[1][1] * b;
        }
    }
    fft2(&mut ex, true);
    fft2(&mut ey, true);
    field.index_axis_mut(Axis(0), 0).assign(&ex);
    field.index_axis_mut(Axis(0), 1).assign(&ey);
    true
}

/// Light reflected by a sample on a mirror: down through `layers` (top first, each `dz` thick),
/// off the `mirror`, and back up. Returns the upgoing field (Ex, Ey) at the top of the sample.
/// The reference medium of every layer is its mean (see `reflect_sample_ref`).
#[allow(clippy::too_many_arguments)]
pub fn reflect_sample(
    field: &mut Array3<C>,
    pixelsize: f64,
    wavelength: f64,
    layers: &[Array2<Epsilon>],
    dz: f64,
    mirror: &Epsilon,
    beta0: f64,
    phi0: f64,
    betamax: f64,
) -> bool {
    let refs: Vec<Epsilon> = layers.iter().map(mean_epsilon).collect();
    reflect_sample_ref(field, pixelsize, wavelength, layers, &refs, dz, mirror, beta0, phi0, betamax)
}

/// `reflect_sample` with a chosen reference medium `refs[k]` for every layer (top first);
/// the mirror is seen from the bottom layer's reference medium.
#[allow(clippy::too_many_arguments)]
pub fn reflect_sample_ref(
    field: &mut Array3<C>,
    pixelsize: f64,
    wavelength: f64,
    layers: &[Array2<Epsilon>],
    refs: &[Epsilon],
    dz: f64,
    mirror: &Epsilon,
    beta0: f64,
    phi0: f64,
    betamax: f64,
) -> bool {
    let (Some(medium), true) = (refs.last(), refs.len() == layers.len()) else { return false };
    let down: Vec<&Array2<Epsilon>> = layers.iter().collect();
    let up: Vec<&Array2<Epsilon>> = layers.iter().rev().collect();
    let refs_up: Vec<Epsilon> = refs.iter().rev().copied().collect();
    propagate_stack_ref(field, pixelsize, wavelength, &down, refs, dz, beta0, phi0, true, betamax)
        && reflect_at_mirror(field, pixelsize, wavelength, medium, mirror, betamax)
        && propagate_stack_ref(field, pixelsize, wavelength, &up, &refs_up, dz, beta0, phi0, false, betamax)
}

/// `reflect_sample` for many fields at once (shared diffraction matrices, parallel).
#[allow(clippy::too_many_arguments)]
pub fn reflect_sample_many(
    fields: &mut [Array3<C>],
    pixelsize: f64,
    wavelength: f64,
    layers: &[Array2<Epsilon>],
    dz: f64,
    mirror: &Epsilon,
    beta0: &[f64],
    phi0: &[f64],
    betamax: f64,
) -> bool {
    let refs: Vec<Epsilon> = layers.iter().map(mean_epsilon).collect();
    reflect_sample_many_ref(fields, pixelsize, wavelength, layers, &refs, dz, mirror, beta0, phi0, betamax)
}

/// `reflect_sample_many` with a chosen reference medium per layer.
#[allow(clippy::too_many_arguments)]
pub fn reflect_sample_many_ref(
    fields: &mut [Array3<C>],
    pixelsize: f64,
    wavelength: f64,
    layers: &[Array2<Epsilon>],
    refs: &[Epsilon],
    dz: f64,
    mirror: &Epsilon,
    beta0: &[f64],
    phi0: &[f64],
    betamax: f64,
) -> bool {
    use rayon::prelude::*;
    let (Some(medium), true) = (refs.last(), refs.len() == layers.len()) else { return false };
    let down: Vec<&Array2<Epsilon>> = layers.iter().collect();
    let up: Vec<&Array2<Epsilon>> = layers.iter().rev().collect();
    let refs_up: Vec<Epsilon> = refs.iter().rev().copied().collect();
    propagate_stack_many_ref(fields, pixelsize, wavelength, &down, refs, dz, beta0, phi0, true, betamax)
        && fields.par_iter_mut().all(|f| reflect_at_mirror(f, pixelsize, wavelength, medium, mirror, betamax))
        && propagate_stack_many_ref(fields, pixelsize, wavelength, &up, &refs_up, dz, beta0, phi0, false, betamax)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diffraction::fft2;
    use crate::director::director_to_epsilon;
    use crate::smatrix::stack_rt;
    use crate::stack::Layer;

    const N_AG: C = C::new(0.055, 3.32);

    fn plane_wave(n: usize, ex: C, ey: C) -> Array3<C> {
        Array3::from_shape_fn((2, n, n), |(k, _, _)| if k == 0 { ex } else { ey })
    }

    #[test]
    fn mirror_matches_fresnel_through_glass() {
        // glass layer on silver, light from glass: no top interface, so single pass is exact
        let glass = Epsilon::isotropic(1.5);
        let silver = Epsilon::isotropic_complex(N_AG);
        let layers = vec![Array2::from_elem((8, 8), glass); 3];
        let mut f = plane_wave(8, C::new(1.0, 0.0), ZERO);
        assert!(reflect_sample(&mut f, 100.0, 550.0, &layers, 400.0, &silver, 0.0, 0.0, DEFAULT_BETAMAX));
        let (r, _) = stack_rt(&glass, &[Layer { eps: glass, thickness: 1200.0 }], &silver, 550.0, 0.0, 0.0).unwrap();
        // at normal incidence in the same medium, |E|² ratio is the reflectance
        println!("single pass {:.6}, 4x4 {:.6}", f[[0, 0, 0]].norm_sqr(), r[0][0].norm_sqr());
        assert!((f[[0, 0, 0]].norm_sqr() - r[0][0].norm_sqr()).abs() < 1e-10);
    }

    #[test]
    fn birefringent_layer_on_silver_close_to_4x4() {
        // planar LC at 45° on silver, nearly index-matched glass on top:
        // polarization conversion must agree with the full 4x4 solution
        let (no, ne) = (C::new(1.5, 0.0), C::new(1.55, 0.0));
        let s = 0.5f64.sqrt();
        let lc = director_to_epsilon([s, s, 0.0], no, ne);
        let nz = 10;
        let layers = vec![Array2::from_elem((8, 8), lc); nz];
        let silver = Epsilon::isotropic_complex(N_AG);
        let mut f = plane_wave(8, C::new(1.0, 0.0), ZERO);
        assert!(reflect_sample(&mut f, 100.0, 550.0, &layers, 300.0, &silver, 0.0, 0.0, DEFAULT_BETAMAX));
        let (r, _) = stack_rt(&Epsilon::isotropic(1.5), &[Layer { eps: lc, thickness: 3000.0 }], &silver, 550.0, 0.0, 0.0).unwrap();
        let (single_xy, full_xy) = (f[[1, 0, 0]].norm_sqr(), r[1][0].norm_sqr());
        println!("x→y: single pass {:.5}, 4x4 {:.5}", single_xy, full_xy);
        assert!((single_xy - full_xy).abs() < 5e-3);
    }

    #[test]
    fn grazing_components_do_not_poison_the_field() {
        // on this grid some plane waves have beta exactly 1.5 = n at 480 nm (kz = 0, degenerate
        // modes); without the betamax cutoff they gave NaN, which the FFT spread to every pixel
        let (n, d, wl) = (128, 150.0, 480.0);
        let layers = vec![Array2::from_elem((n, n), Epsilon::isotropic(1.5)); 2];
        let mut f = plane_wave(n, C::new(1.0, 0.0), ZERO);
        f[[0, 10, 10]] = C::new(5.0, 0.0); // a sharp feature, so high beta components exist
        let silver = Epsilon::isotropic_complex(N_AG);
        assert!(reflect_sample(&mut f, d, wl, &layers, 500.0, &silver, 0.0, 0.0, DEFAULT_BETAMAX));
        assert!(f.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn reflective_polarization_grating() {
        // quarter-wave PB grating on a mirror acts as a half-wave grating in double pass:
        // circular light goes (almost) entirely into one first order
        let (nx, ny, d, wl) = (200, 4, 100.0, 550.0);
        let (no, ne) = (C::new(1.5, 0.0), C::new(1.6, 0.0));
        let thickness = wl / (4.0 * 0.1); // Δn·d = λ/4
        let eps = Array2::from_shape_fn((ny, nx), |(_, j)| {
            let phi = PI * j as f64 / nx as f64;
            director_to_epsilon([phi.cos(), phi.sin(), 0.0], no, ne)
        });
        let nz = 10;
        let layers = vec![eps; nz];
        let perfect = Epsilon::isotropic_complex(C::new(0.0, 1.0e3)); // near-perfect mirror
        let s = 0.5f64.sqrt();
        let mut f = Array3::from_shape_fn((2, ny, nx), |(k, _, _)| if k == 0 { C::new(s, 0.0) } else { C::new(0.0, s) });
        assert!(reflect_sample(&mut f, d, wl, &layers, thickness / nz as f64, &perfect, 0.0, 0.0, DEFAULT_BETAMAX));
        let mut ex = f.index_axis(Axis(0), 0).to_owned();
        let mut ey = f.index_axis(Axis(0), 1).to_owned();
        fft2(&mut ex, false);
        fft2(&mut ey, false);
        let order = |m: usize| ex[[0, m]].norm_sqr() + ey[[0, m]].norm_sqr();
        let total: f64 = (0..nx).map(order).sum();
        println!("orders: -1: {:.4}, 0: {:.4}, +1: {:.4}", order(nx - 1) / total, order(0) / total, order(1) / total);
        assert!(order(1).max(order(nx - 1)) / total > 0.99);
    }
}
