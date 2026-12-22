//! Wavelength-dependent refractive indices (dispersion models) and materials.

use crate::smatrix::stack_rt;
use crate::stack::{Layer, Mat2};
use crate::{Epsilon, C};
use std::sync::Arc;

/// Anything that gives a complex refractive index at a vacuum wavelength (in nm).
pub trait Dispersion: Send + Sync {
    fn index(&self, wavelength: f64) -> C;
}

/// Wavelength-independent index.
pub struct Constant(pub C);

impl Dispersion for Constant {
    fn index(&self, _wavelength: f64) -> C {
        self.0
    }
}

/// Cauchy formula n = a + b/λ² + c/λ⁴, with λ in µm.
pub struct Cauchy {
    pub a: f64,
    pub b: f64,
    pub c: f64,
}

impl Dispersion for Cauchy {
    fn index(&self, wavelength: f64) -> C {
        let l2 = (wavelength * 1e-3).powi(2); // nm → µm, squared
        C::new(self.a + self.b / l2 + self.c / (l2 * l2), 0.0)
    }
}

/// Sellmeier formula n² = 1 + Σ Bᵢ λ² / (λ² − Cᵢ), with λ in µm and Cᵢ in µm².
pub struct Sellmeier {
    pub b: Vec<f64>,
    pub c: Vec<f64>,
}

impl Dispersion for Sellmeier {
    fn index(&self, wavelength: f64) -> C {
        let l2 = (wavelength * 1e-3).powi(2);
        let n2: f64 = 1.0 + self.b.iter().zip(&self.c).map(|(b, c)| b * l2 / (l2 - c)).sum::<f64>();
        C::new(n2.sqrt(), 0.0)
    }
}

/// Measured data, linearly interpolated. Outside the data range the index is NaN.
pub struct Tabulated {
    wavelengths: Vec<f64>,
    values: Vec<C>,
}

impl Tabulated {
    /// Checks the data: same lengths, at least two points, strictly increasing wavelengths.
    pub fn new(wavelengths: Vec<f64>, values: Vec<C>) -> Result<Self, String> {
        if wavelengths.len() != values.len() {
            return Err(format!("{} wavelengths but {} values", wavelengths.len(), values.len()));
        }
        if wavelengths.len() < 2 {
            return Err("need at least two data points".to_string());
        }
        if wavelengths.windows(2).any(|w| w[1] <= w[0]) {
            return Err("wavelengths must be strictly increasing".to_string());
        }
        Ok(Tabulated { wavelengths, values })
    }
}

impl Dispersion for Tabulated {
    fn index(&self, wavelength: f64) -> C {
        let wl = &self.wavelengths;
        if wavelength < wl[0] || wavelength > wl[wl.len() - 1] {
            return C::new(f64::NAN, f64::NAN);
        }
        // first index with wl[i] >= wavelength
        let i = wl.partition_point(|&x| x < wavelength).max(1);
        let t = (wavelength - wl[i - 1]) / (wl[i] - wl[i - 1]);
        self.values[i - 1] * (1.0 - t) + self.values[i] * t
    }
}

/// A material: three principal refractive indices, each with its own dispersion.
#[derive(Clone)]
pub struct Material {
    pub n: [Arc<dyn Dispersion>; 3],
}

impl Material {
    pub fn isotropic(n: Arc<dyn Dispersion>) -> Self {
        Material { n: [n.clone(), n.clone(), n] }
    }

    /// Uniaxial: ordinary index for x and y, extraordinary for z (the optic axis before rotation).
    pub fn uniaxial(no: Arc<dyn Dispersion>, ne: Arc<dyn Dispersion>) -> Self {
        Material { n: [no.clone(), no, ne] }
    }

    /// Dielectric tensor at a wavelength, rotated by Euler angles.
    pub fn epsilon(&self, wavelength: f64, psi: f64, theta: f64, phi: f64) -> Epsilon {
        let e = [
            self.n[0].index(wavelength).powi(2),
            self.n[1].index(wavelength).powi(2),
            self.n[2].index(wavelength).powi(2),
        ];
        Epsilon::from_principal(e, psi, theta, phi)
    }
}

fn is_finite(m: &Mat2) -> bool {
    m.iter().flatten().all(|x| x.is_finite())
}

/// A layer made of a dispersive material: material, orientation (psi, theta, phi), thickness.
#[derive(Clone)]
pub struct DLayer {
    pub material: Material,
    pub angles: (f64, f64, f64),
    pub thickness: f64,
}

/// R and T for many wavelengths with dispersive materials, in parallel.
/// The covers are isotropic materials (only `n[0]` is used); the input cover must be
/// transparent. `beta` is kept fixed for all wavelengths.
pub fn stack_rt_dispersive(
    cover_in: &Material,
    layers: &[DLayer],
    cover_out: &Material,
    wavelengths: &[f64],
    beta: f64,
    phi: f64,
) -> Vec<Option<(Mat2, Mat2)>> {
    use rayon::prelude::*;
    wavelengths
        .par_iter()
        .map(|&w| {
            let cin = Epsilon::isotropic_complex(cover_in.n[0].index(w));
            let cout = Epsilon::isotropic_complex(cover_out.n[0].index(w));
            let ls: Vec<Layer> = layers
                .iter()
                .map(|l| {
                    let (psi, theta, ph) = l.angles;
                    Layer { eps: l.material.epsilon(w, psi, theta, ph), thickness: l.thickness }
                })
                .collect();
            // NaN (e.g. tabulated data outside its range) must not pass as a result
            stack_rt(&cin, &ls, &cout, w, beta, phi).filter(|(r, t)| is_finite(r) && is_finite(t))
        })
        .collect()
}

#[cfg(test)]
mod stack_tests {
    use super::*;
    use crate::smatrix::stack_rt_many;

    #[test]
    fn constant_materials_match_non_dispersive_solver() {
        let lc = Material::uniaxial(Arc::new(Constant(C::new(1.5, 0.0))), Arc::new(Constant(C::new(1.7, 0.0))));
        let glass = Material::isotropic(Arc::new(Constant(C::new(1.5, 0.0))));
        let silver = Material::isotropic(Arc::new(Constant(C::new(0.055, 3.32))));
        let layers = [DLayer { material: lc, angles: (0.0, 1.2, 0.4), thickness: 3000.0 }];
        let wl = [450.0, 550.0, 650.0];
        let a = stack_rt_dispersive(&glass, &layers, &silver, &wl, 0.3, 0.1);
        let eps_lc = Epsilon::from_principal([C::new(2.25, 0.0), C::new(2.25, 0.0), C::new(2.89, 0.0)], 0.0, 1.2, 0.4);
        let b = stack_rt_many(
            &Epsilon::isotropic(1.5),
            &[Layer { eps: eps_lc, thickness: 3000.0 }],
            &Epsilon::isotropic_complex(C::new(0.055, 3.32)),
            &wl, 0.3, 0.1,
        );
        for k in 0..3 {
            let ((ra, _), (rb, _)) = (a[k].unwrap(), b[k].unwrap());
            for i in 0..2 {
                for j in 0..2 {
                    assert!((ra[i][j] - rb[i][j]).norm() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn dispersive_interface_follows_fresnel_at_each_wavelength() {
        let air = Material::isotropic(Arc::new(Constant(C::new(1.0, 0.0))));
        let cauchy = Cauchy { a: 1.5, b: 0.01, c: 0.0 };
        let wl = [400.0, 500.0, 700.0];
        let expected: Vec<f64> = wl.iter().map(|&w| { let n = cauchy.index(w).re; ((n - 1.0) / (n + 1.0)).powi(2) }).collect();
        let glass = Material::isotropic(Arc::new(cauchy));
        let res = stack_rt_dispersive(&air, &[], &glass, &wl, 0.0, 0.0);
        for k in 0..3 {
            let (r, _) = res[k].unwrap();
            assert!((r[0][0].norm_sqr() - expected[k]).abs() < 1e-14);
        }
        assert!(expected[0] > expected[2]); // more reflection in the blue
    }

    #[test]
    fn outside_tabulated_range_gives_none() {
        let air = Material::isotropic(Arc::new(Constant(C::new(1.0, 0.0))));
        let t = Tabulated::new(vec![400.0, 700.0], vec![C::new(0.05, 2.0), C::new(0.14, 4.5)]).unwrap();
        let metal = Material::isotropic(Arc::new(t));
        let res = stack_rt_dispersive(&air, &[], &metal, &[550.0, 800.0], 0.0, 0.0);
        assert!(res[0].is_some());
        assert!(res[1].is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cauchy_formula() {
        let m = Cauchy { a: 1.5, b: 0.01, c: 0.0 };
        assert!((m.index(500.0).re - (1.5 + 0.01 / 0.25)).abs() < 1e-14);
    }

    #[test]
    fn sellmeier_bk7_at_sodium_d_line() {
        // Schott N-BK7: n_d = 1.5168 at 587.56 nm
        let bk7 = Sellmeier {
            b: vec![1.03961212, 0.231792344, 1.01046945],
            c: vec![0.00600069867, 0.0200179144, 103.560653],
        };
        assert!((bk7.index(587.56).re - 1.5168).abs() < 1e-4);
    }

    #[test]
    fn tabulated_interpolates_and_refuses_bad_data() {
        let t = Tabulated::new(vec![400.0, 500.0, 600.0], vec![C::new(0.1, 2.0), C::new(0.2, 3.0), C::new(0.4, 4.0)]).unwrap();
        assert!((t.index(450.0) - C::new(0.15, 2.5)).norm() < 1e-14);
        assert!((t.index(600.0) - C::new(0.4, 4.0)).norm() < 1e-14);
        assert!((t.index(400.0) - C::new(0.1, 2.0)).norm() < 1e-14);
        assert!(t.index(700.0).re.is_nan());
        assert!(Tabulated::new(vec![500.0, 400.0], vec![C::new(1.0, 0.0); 2]).is_err());
        assert!(Tabulated::new(vec![400.0, 500.0], vec![C::new(1.0, 0.0)]).is_err());
    }

    #[test]
    fn constant_isotropic_material_matches_epsilon_isotropic() {
        let m = Material::isotropic(Arc::new(Constant(C::new(1.5, 0.0))));
        let a = m.epsilon(550.0, 0.3, 0.2, 0.1);
        let b = Epsilon::isotropic(1.5);
        for i in 0..3 {
            for j in 0..3 {
                assert!((a.t[i][j] - b.t[i][j]).norm() < 1e-14);
            }
        }
    }
}
