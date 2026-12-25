use dtmmx_core::dispersion::{self as disp, stack_rt_dispersive, DLayer, Dispersion};
use dtmmx_core::smatrix::stack_rt_many;
use std::sync::Arc;
use dtmmx_core::stack::Layer;
use dtmmx_core::Epsilon;
use num_complex::Complex64 as C;
use numpy::ndarray::{Array2, Array3, Axis};
use numpy::PyReadonlyArray3 as PyRO3;
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Reflection and transmission amplitude matrices for each wavelength.
///
/// n_in, n_out: refractive indices of the covers (complex allowed for n_out, e.g. a metal;
///              n_in must be real so that beta = n_in * sin(theta) is real)
/// layers: list of (eps_principal [e1, e2, e3], (psi, theta, phi), thickness)
/// Returns (R, T), each a complex numpy array of shape (n_wavelengths, 2, 2).
#[pyfunction]
fn stack_rt<'py>(
    py: Python<'py>,
    n_in: C,
    layers: Vec<([C; 3], (f64, f64, f64), f64)>,
    n_out: C,
    wavelengths: PyReadonlyArray1<'py, f64>,
    beta: f64,
    phi: f64,
) -> PyResult<(Bound<'py, PyArray3<C>>, Bound<'py, PyArray3<C>>)> {
    let layers: Vec<Layer> = layers
        .into_iter()
        .map(|(e, (psi, theta, ph), d)| Layer {
            eps: Epsilon::from_principal(e, psi, theta, ph),
            thickness: d,
        })
        .collect();

    let wl: Vec<f64> = wavelengths.as_slice()?.to_vec();
    let n = wl.len();

    // Release Python's lock while Rust computes, so other Python threads can run.
    let (cin, cout) = (Epsilon::isotropic_complex(n_in), Epsilon::isotropic_complex(n_out));
    let results = py.detach(|| stack_rt_many(&cin, &layers, &cout, &wl, beta, phi));

    let mut r = Array3::<C>::zeros((n, 2, 2));
    let mut t = Array3::<C>::zeros((n, 2, 2));
    for (k, res) in results.into_iter().enumerate() {
        let (rk, tk) = res.ok_or_else(|| {
            PyValueError::new_err(format!("singular matrix at wavelength {}", wl[k]))
        })?;
        for i in 0..2 {
            for j in 0..2 {
                r[[k, i, j]] = rk[i][j];
                t[[k, i, j]] = tk[i][j];
            }
        }
    }
    Ok((r.into_pyarray(py), t.into_pyarray(py)))
}

/// The four eigenvalues kz (ordered p+, p-, s+, s-) of a medium.
#[pyfunction]
fn eigenvalues(eps: [C; 3], angles: (f64, f64, f64), beta: f64, phi: f64) -> [C; 4] {
    let e = Epsilon::from_principal(eps, angles.0, angles.1, angles.2);
    dtmmx_core::modes::eigensystem(&e, beta, phi).0
}

/// A dispersion model n(λ), wavelength in nm.
#[pyclass(name = "Dispersion", frozen, from_py_object)]
#[derive(Clone)]
struct PyDispersion {
    inner: Arc<dyn Dispersion>,
}

#[pymethods]
impl PyDispersion {
    /// Wavelength-independent index n (complex allowed).
    #[staticmethod]
    fn constant(n: C) -> Self {
        PyDispersion { inner: Arc::new(disp::Constant(n)) }
    }

    /// Cauchy: n = a + b/λ² + c/λ⁴, λ in µm.
    #[staticmethod]
    #[pyo3(signature = (a, b, c = 0.0))]
    fn cauchy(a: f64, b: f64, c: f64) -> Self {
        PyDispersion { inner: Arc::new(disp::Cauchy { a, b, c }) }
    }

    /// Sellmeier: n² = 1 + Σ Bᵢ λ²/(λ² − Cᵢ), λ in µm, Cᵢ in µm².
    #[staticmethod]
    fn sellmeier(b: Vec<f64>, c: Vec<f64>) -> PyResult<Self> {
        if b.len() != c.len() {
            return Err(PyValueError::new_err("B and C must have the same length"));
        }
        Ok(PyDispersion { inner: Arc::new(disp::Sellmeier { b, c }) })
    }

    /// Measured data: wavelengths in nm (increasing), complex index n + ik.
    #[staticmethod]
    fn tabulated(wavelengths: Vec<f64>, n: Vec<C>) -> PyResult<Self> {
        let t = disp::Tabulated::new(wavelengths, n).map_err(PyValueError::new_err)?;
        Ok(PyDispersion { inner: Arc::new(t) })
    }

    /// Refractive index at a wavelength in nm.
    fn __call__(&self, wavelength: f64) -> C {
        self.inner.index(wavelength)
    }
}

/// A material with three principal refractive indices.
#[pyclass(name = "Material", frozen, from_py_object)]
#[derive(Clone)]
struct PyMaterial {
    inner: disp::Material,
}

#[pymethods]
impl PyMaterial {
    #[staticmethod]
    fn isotropic(n: PyDispersion) -> Self {
        PyMaterial { inner: disp::Material::isotropic(n.inner) }
    }

    #[staticmethod]
    fn uniaxial(no: PyDispersion, ne: PyDispersion) -> Self {
        PyMaterial { inner: disp::Material::uniaxial(no.inner, ne.inner) }
    }
}

/// R and T for dispersive materials.
///
/// cover_in, cover_out: isotropic Materials (cover_in transparent)
/// layers: list of (Material, (psi, theta, phi), thickness in nm)
/// Returns (R, T), complex arrays of shape (n_wavelengths, 2, 2).
#[pyfunction]
fn stack_rt_d<'py>(
    py: Python<'py>,
    cover_in: PyMaterial,
    layers: Vec<(PyMaterial, (f64, f64, f64), f64)>,
    cover_out: PyMaterial,
    wavelengths: PyReadonlyArray1<'py, f64>,
    beta: f64,
    phi: f64,
) -> PyResult<(Bound<'py, PyArray3<C>>, Bound<'py, PyArray3<C>>)> {
    let layers: Vec<DLayer> = layers
        .into_iter()
        .map(|(m, angles, d)| DLayer { material: m.inner, angles, thickness: d })
        .collect();
    let wl: Vec<f64> = wavelengths.as_slice()?.to_vec();
    let results = py.detach(|| stack_rt_dispersive(&cover_in.inner, &layers, &cover_out.inner, &wl, beta, phi));
    to_arrays(py, &wl, results)
}

/// Copies per-wavelength results into numpy arrays; a failed wavelength raises ValueError.
fn to_arrays<'py>(
    py: Python<'py>,
    wl: &[f64],
    results: Vec<Option<([[C; 2]; 2], [[C; 2]; 2])>>,
) -> PyResult<(Bound<'py, PyArray3<C>>, Bound<'py, PyArray3<C>>)> {
    let n = wl.len();
    let mut r = Array3::<C>::zeros((n, 2, 2));
    let mut t = Array3::<C>::zeros((n, 2, 2));
    for (k, res) in results.into_iter().enumerate() {
        let (rk, tk) = res.ok_or_else(|| {
            PyValueError::new_err(format!("calculation failed at wavelength {}", wl[k]))
        })?;
        for i in 0..2 {
            for j in 0..2 {
                r[[k, i, j]] = rk[i][j];
                t[[k, i, j]] = tk[i][j];
            }
        }
    }
    Ok((r.into_pyarray(py), t.into_pyarray(py)))
}

/// R and T of a liquid-crystal director profile.
///
/// director: array of shape (nz, 3), one director per layer (normalized internally),
///           ordered from the input side; each layer is dz thick
/// no, ne:   ordinary and extraordinary refractive indices (complex allowed)
/// Returns (R, T), complex arrays of shape (n_wavelengths, 2, 2).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn stack_rt_director<'py>(
    py: Python<'py>,
    n_in: C,
    director: PyReadonlyArray2<'py, f64>,
    no: C,
    ne: C,
    dz: f64,
    n_out: C,
    wavelengths: PyReadonlyArray1<'py, f64>,
    beta: f64,
    phi: f64,
) -> PyResult<(Bound<'py, PyArray3<C>>, Bound<'py, PyArray3<C>>)> {
    let dir = director.as_array();
    if dir.ncols() != 3 {
        return Err(PyValueError::new_err(format!(
            "director must have shape (nz, 3), got {:?}", dir.shape()
        )));
    }
    let layers = dtmmx_core::director::director_layers(dir, no, ne, dz);
    let wl: Vec<f64> = wavelengths.as_slice()?.to_vec();
    let (cin, cout) = (Epsilon::isotropic_complex(n_in), Epsilon::isotropic_complex(n_out));
    let results = py.detach(|| stack_rt_many(&cin, &layers, &cout, &wl, beta, phi));
    to_arrays(py, &wl, results)
}

/// sRGB colours of spectra under D65 illumination.
///
/// wavelengths: equally spaced, in nm, shape (n,)
/// spectra:     transmittance or reflectance, shape (m, n), one spectrum per row
/// Returns an array of shape (m, 3) with sRGB values in [0, 1].
#[pyfunction]
fn spectrum_to_rgb<'py>(
    py: Python<'py>,
    wavelengths: PyReadonlyArray1<'py, f64>,
    spectra: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let wl = wavelengths.as_slice()?;
    let spec = spectra.as_array();
    if spec.ncols() != wl.len() {
        return Err(PyValueError::new_err(format!(
            "spectra have {} columns but there are {} wavelengths", spec.ncols(), wl.len()
        )));
    }
    let mut out = Array2::<f64>::zeros((spec.nrows(), 3));
    for (row, mut rgb) in spec.outer_iter().zip(out.axis_iter_mut(Axis(0))) {
        let s: Vec<f64> = row.iter().copied().collect();
        let c = dtmmx_core::color::xyz_to_srgb(dtmmx_core::color::spectrum_to_xyz(wl, &s));
        for k in 0..3 {
            rgb[k] = c[k];
        }
    }
    Ok(out.into_pyarray(py))
}

/// 2x2 Jones matrices (acting on Ex, Ey) of a director profile, neglecting reflections.
///
/// director: shape (nz, 3), from the input side, each layer dz thick
/// Returns an array of shape (n_wavelengths, 2, 2).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn jones_director<'py>(
    py: Python<'py>,
    director: PyReadonlyArray2<'py, f64>,
    no: C,
    ne: C,
    dz: f64,
    wavelengths: PyReadonlyArray1<'py, f64>,
    beta: f64,
    phi: f64,
) -> PyResult<Bound<'py, PyArray3<C>>> {
    let dir = director.as_array();
    if dir.ncols() != 3 {
        return Err(PyValueError::new_err(format!(
            "director must have shape (nz, 3), got {:?}", dir.shape()
        )));
    }
    let layers = dtmmx_core::director::director_layers(dir, no, ne, dz);
    let wl: Vec<f64> = wavelengths.as_slice()?.to_vec();
    let results = py.detach(|| dtmmx_core::jones::jones_many(&layers, &wl, beta, phi));
    let mut out = Array3::<C>::zeros((wl.len(), 2, 2));
    for (k, res) in results.into_iter().enumerate() {
        let j = res.ok_or_else(|| PyValueError::new_err("singular mode matrix"))?;
        for i in 0..2 {
            for l in 0..2 {
                out[[k, i, l]] = j[i][l];
            }
        }
    }
    Ok(out.into_pyarray(py))
}

/// Propagates a scalar field through a homogeneous medium (angular-spectrum method).
///
/// field:     complex array of shape (ny, nx), sampled every `pixelsize`
/// n:         refractive index of the medium (complex allowed)
/// dz:        propagation distance; all lengths in the unit of `wavelength`
/// Returns the propagated field as a new array (the input is not modified).
#[pyfunction]
fn propagate_scalar<'py>(
    py: Python<'py>,
    field: PyReadonlyArray2<'py, C>,
    pixelsize: f64,
    wavelength: f64,
    n: C,
    dz: f64,
) -> Bound<'py, PyArray2<C>> {
    let mut f = field.as_array().to_owned();
    py.detach(|| dtmmx_core::diffraction::propagate_scalar(&mut f, pixelsize, wavelength, n, dz));
    f.into_pyarray(py)
}

/// Propagates a vector field (Ex, Ey) through a homogeneous, possibly anisotropic layer
/// (2x2 Jones method for every plane-wave component; reflections neglected).
///
/// field:      complex array of shape (2, ny, nx): Ex and Ey, sampled every `pixelsize`
/// eps:        principal values (e1, e2, e3) of the dielectric tensor
/// angles:     Euler angles (psi, theta, phi) of the tensor
/// dz:         thickness; all lengths in the unit of `wavelength`
/// Returns the propagated field as a new array.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn propagate_vector<'py>(
    py: Python<'py>,
    field: PyReadonlyArray3<'py, C>,
    pixelsize: f64,
    wavelength: f64,
    eps: [C; 3],
    angles: (f64, f64, f64),
    dz: f64,
) -> PyResult<Bound<'py, PyArray3<C>>> {
    let mut f = field.as_array().to_owned();
    if f.dim().0 != 2 {
        return Err(PyValueError::new_err(format!("field must have shape (2, ny, nx), got {:?}", f.shape())));
    }
    let e = Epsilon::from_principal(eps, angles.0, angles.1, angles.2);
    let ok = py.detach(|| dtmmx_core::diffraction::propagate_vector(&mut f, pixelsize, wavelength, &e, dz));
    if !ok {
        return Err(PyValueError::new_err("a mode matrix could not be inverted"));
    }
    Ok(f.into_pyarray(py))
}

/// Propagates a vector field (Ex, Ey) through a liquid-crystal sample whose director varies
/// in all three directions (split-step diffraction method; reflections neglected).
///
/// field:     complex array (2, ny, nx), sampled every `pixelsize`
/// director:  array (nz, ny, nx, 3), layer by layer from the input side, each `dz` thick
/// no, ne:    ordinary and extraordinary refractive indices
/// beta, phi: direction of the incoming beam (0, 0 = normal incidence)
/// betamax:   inside the sample, plane waves with beta >= betamax · n_low are removed, n_low
///            being the lowest index of each layer's effective medium (default 0.9)
/// Returns the field after the sample.
#[pyfunction]
#[pyo3(signature = (field, pixelsize, wavelength, director, no, ne, dz, beta = 0.0, phi = 0.0, betamax = 0.9))]
#[allow(clippy::too_many_arguments)]
fn propagate_director<'py>(
    py: Python<'py>,
    field: PyReadonlyArray3<'py, C>,
    pixelsize: f64,
    wavelength: f64,
    director: PyReadonlyArray4<'py, f64>,
    no: C,
    ne: C,
    dz: f64,
    beta: f64,
    phi: f64,
    betamax: f64,
) -> PyResult<Bound<'py, PyArray3<C>>> {
    let mut f = field.as_array().to_owned();
    let layers = director_layers_3d(&f, director, no, ne)?;
    let ok = py.detach(|| {
        let refs: Vec<&Array2<Epsilon>> = layers.iter().collect();
        dtmmx_core::diffraction::propagate_stack(
            &mut f, pixelsize, wavelength, &refs, dz, beta, phi, true, betamax,
        )
    });
    if !ok {
        return Err(PyValueError::new_err("a mode matrix could not be inverted"));
    }
    Ok(f.into_pyarray(py))
}

/// Reflection from a liquid-crystal sample on a mirror: down through the sample, off the
/// mirror, back up (split-step diffraction both ways; multiple reflections neglected).
///
/// field:     incoming field (Ex, Ey), complex array (2, ny, nx)
/// director:  (nz, ny, nx, 3), top layer first, each `dz` thick
/// n_mirror:  complex refractive index of the mirror (e.g. silver)
/// betamax:   inside the sample, plane waves with beta >= betamax · n_low are removed
///            (n_low: lowest index of the medium; default 0.9)
/// Returns the reflected field (Ex, Ey) at the top of the sample.
#[pyfunction]
#[pyo3(signature = (field, pixelsize, wavelength, director, no, ne, dz, n_mirror, beta = 0.0, phi = 0.0, betamax = 0.9))]
#[allow(clippy::too_many_arguments)]
fn reflect_director<'py>(
    py: Python<'py>,
    field: PyReadonlyArray3<'py, C>,
    pixelsize: f64,
    wavelength: f64,
    director: PyReadonlyArray4<'py, f64>,
    no: C,
    ne: C,
    dz: f64,
    n_mirror: C,
    beta: f64,
    phi: f64,
    betamax: f64,
) -> PyResult<Bound<'py, PyArray3<C>>> {
    let mut f = field.as_array().to_owned();
    let layers = director_layers_3d(&f, director, no, ne)?;
    let mirror = Epsilon::isotropic_complex(n_mirror);
    let ok = py.detach(|| {
        dtmmx_core::reflection::reflect_sample(&mut f, pixelsize, wavelength, &layers, dz, &mirror, beta, phi, betamax)
    });
    if !ok {
        return Err(PyValueError::new_err("a mode matrix could not be inverted"));
    }
    Ok(f.into_pyarray(py))
}

/// Checks shapes and builds one Array2<Epsilon> per layer from a (nz, ny, nx, 3) director.
fn director_layers_3d(
    field: &numpy::ndarray::Array3<C>,
    director: PyReadonlyArray4<'_, f64>,
    no: C,
    ne: C,
) -> PyResult<Vec<Array2<Epsilon>>> {
    let dir = director.as_array();
    let (_, ny, nx) = field.dim();
    let (nz, dy, dx, three) = dir.dim();
    if field.dim().0 != 2 || three != 3 || (dy, dx) != (ny, nx) {
        return Err(PyValueError::new_err(format!(
            "need field (2, ny, nx) and director (nz, ny, nx, 3) with the same ny, nx; got {:?} and {:?}",
            field.shape(), dir.shape()
        )));
    }
    Ok((0..nz)
        .map(|k| {
            Array2::from_shape_fn((ny, nx), |(i, j)| {
                let n = [dir[[k, i, j, 0]], dir[[k, i, j, 1]], dir[[k, i, j, 2]]];
                dtmmx_core::director::director_to_epsilon(n, no, ne)
            })
        })
        .collect())
}

/// Checks shapes and builds one Array2<Epsilon> per layer from a (nz, ny, nx, 3, 3) tensor field.
fn epsilon_layers_3d(
    field: &numpy::ndarray::Array3<C>,
    epsilon: PyReadonlyArrayDyn<'_, C>,
) -> PyResult<Vec<Array2<Epsilon>>> {
    let e = epsilon.as_array();
    let (_, ny, nx) = field.dim();
    let sh = e.shape();
    if field.dim().0 != 2 || sh.len() != 5 || sh[3] != 3 || sh[4] != 3 || (sh[1], sh[2]) != (ny, nx) {
        return Err(PyValueError::new_err(format!(
            "need field (2, ny, nx) and epsilon (nz, ny, nx, 3, 3) with the same ny, nx; got {:?} and {:?}",
            field.shape(), sh
        )));
    }
    Ok((0..sh[0])
        .map(|k| {
            Array2::from_shape_fn((ny, nx), |(i, j)| {
                let mut t = [[C::new(0.0, 0.0); 3]; 3];
                for a in 0..3 {
                    for b in 0..3 {
                        t[a][b] = e[[k, i, j, a, b]];
                    }
                }
                Epsilon { t }
            })
        })
        .collect())
}

fn eps33(e: PyReadonlyArray2<'_, C>) -> PyResult<Epsilon> {
    let e = e.as_array();
    if e.shape() != [3, 3] {
        return Err(PyValueError::new_err("a dielectric tensor must have shape (3, 3)"));
    }
    Ok(Epsilon { t: std::array::from_fn(|a| std::array::from_fn(|b| e[[a, b]])) })
}

/// Flat interface between two homogeneous media A and B, plane wave by plane wave.
///
/// field:     (2, ny, nx) waves in A arriving at the interface
/// eps_a, eps_b: (3, 3) dielectric tensors
/// forward:   True: the waves travel +z (B below A); False: −z (B above A)
/// Returns (transmitted, reflected): the field in B (same direction) and the field
/// reflected back into A (opposite direction), both at the interface.
#[pyfunction]
#[pyo3(signature = (field, pixelsize, wavelength, eps_a, eps_b, forward = true, betamax = 0.9))]
#[allow(clippy::too_many_arguments)]
fn interface<'py>(
    py: Python<'py>,
    field: PyReadonlyArray3<'py, C>,
    pixelsize: f64,
    wavelength: f64,
    eps_a: PyReadonlyArray2<'py, C>,
    eps_b: PyReadonlyArray2<'py, C>,
    forward: bool,
    betamax: f64,
) -> PyResult<(Bound<'py, PyArray3<C>>, Bound<'py, PyArray3<C>>)> {
    let mut f = field.as_array().to_owned();
    if f.dim().0 != 2 {
        return Err(PyValueError::new_err("field must have shape (2, ny, nx)"));
    }
    let (a, b) = (eps33(eps_a)?, eps33(eps_b)?);
    let r = py.detach(|| dtmmx_core::interface::apply_interface(&mut f, pixelsize, wavelength, &a, &b, forward, betamax));
    let r = r.ok_or_else(|| PyValueError::new_err("interface: singular mode matrix"))?;
    Ok((f.into_pyarray(py), r.into_pyarray(py)))
}

fn m33(e: &PyReadonlyArray2<'_, C>) -> PyResult<[[C; 3]; 3]> {
    let e = e.as_array();
    if e.shape() != [3, 3] {
        return Err(PyValueError::new_err("material tensors must have shape (3, 3)"));
    }
    Ok(std::array::from_fn(|a| std::array::from_fn(|b| e[[a, b]])))
}

/// Reflection and transmission of a 1D stack of general linear media (dtmm2's magnetic and
/// optically active materials): D = ε·E + ρ'·H̃, B = ρ·E + μ·H̃ (H̃ = Z0·H).
///
/// n_in, n_out: indices of the (non-magnetic, isotropic) covers
/// layers: list of (eps, mu, rho, rhop, thickness), each tensor a complex (3, 3) array
/// Returns (R, T), complex arrays (n_wavelengths, 2, 2) in the p/s basis, as `stack_rt`.
#[pyfunction]
#[pyo3(signature = (n_in, layers, n_out, wavelengths, beta = 0.0, phi = 0.0))]
#[allow(clippy::type_complexity)]
fn stack_rt_general<'py>(
    py: Python<'py>,
    n_in: f64,
    layers: Vec<(PyReadonlyArray2<'py, C>, PyReadonlyArray2<'py, C>, PyReadonlyArray2<'py, C>, PyReadonlyArray2<'py, C>, f64)>,
    n_out: C,
    wavelengths: PyReadonlyArray1<'py, f64>,
    beta: f64,
    phi: f64,
) -> PyResult<(Bound<'py, PyArray3<C>>, Bound<'py, PyArray3<C>>)> {
    use dtmmx_core::medium::{stack_rt_general as rt, Medium};
    let mut ls = Vec::with_capacity(layers.len());
    for (e, m, r, rp, d) in &layers {
        ls.push((Medium { eps: m33(e)?, mu: m33(m)?, rho: m33(r)?, rhop: m33(rp)? }, *d));
    }
    let cin = Medium::magnetic(C::new(n_in * n_in, 0.0), C::new(1.0, 0.0));
    let cout = Medium::magnetic(n_out * n_out, C::new(1.0, 0.0));
    let wl: Vec<f64> = wavelengths.as_slice()?.to_vec();
    let res: Vec<Option<_>> = py.detach(|| {
        use rayon::prelude::*;
        wl.par_iter().map(|&w| rt(&cin, &ls, &cout, w, beta, phi)).collect()
    });
    let n = wl.len();
    let mut r_out = Array3::<C>::zeros((n, 2, 2));
    let mut t_out = Array3::<C>::zeros((n, 2, 2));
    for (k, x) in res.into_iter().enumerate() {
        let (r, t) = x.ok_or_else(|| PyValueError::new_err("singular mode matrix (degenerate medium?)"))?;
        for i in 0..2 {
            for j in 0..2 {
                r_out[[k, i, j]] = r[i][j];
                t_out[[k, i, j]] = t[i][j];
            }
        }
    }
    Ok((r_out.into_pyarray(py), t_out.into_pyarray(py)))
}

/// Second-harmonic generation in many independent 1D columns (dtmm2's SHG, undepleted,
/// all reflections of both waves included; no diffraction between columns).
///
/// eps_w, eps_2w: complex (P, N, 3, 3) dielectric tensors at ω and 2ω (P columns, N layers)
/// chi:           real (P, N, 3, 3, 3) χ(2) = 2d in the lab frame, m/V
/// thickness:     (N,) layer thicknesses, nm
/// cover_in, cover_out: (n at ω, n at 2ω) of the isotropic covers
/// jones:         (Ex, Ey) of the incident fundamental; intensity in W/m²
/// Returns a dict: "fundamental_r", "fundamental_t", "shg_r", "shg_t" (P,) in W/m², and
/// "shg_field_r", "shg_field_t" (P, 2) transverse SH fields (V/m, Boyd's convention).
#[pyfunction]
#[pyo3(signature = (eps_w, eps_2w, chi, thickness, cover_in, cover_out, wavelength, jones, intensity, beta = 0.0, phi = 0.0))]
#[allow(clippy::too_many_arguments)]
fn shg_columns<'py>(
    py: Python<'py>,
    eps_w: PyReadonlyArray4<'py, C>,
    eps_2w: PyReadonlyArray4<'py, C>,
    chi: PyReadonlyArrayDyn<'py, f64>,
    thickness: PyReadonlyArray1<'py, f64>,
    cover_in: (f64, f64),
    cover_out: (f64, f64),
    wavelength: f64,
    jones: (C, C),
    intensity: f64,
    beta: f64,
    phi: f64,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use dtmmx_core::shg::{shg_1d, ShgLayer};
    let (ew, e2, ch, th) = (eps_w.as_array(), eps_2w.as_array(), chi.as_array(), thickness.as_array());
    let (p, n, a, b) = ew.dim();
    if e2.dim() != (p, n, a, b) || (a, b) != (3, 3) || ch.shape() != [p, n, 3, 3, 3] || th.len() != n {
        return Err(PyValueError::new_err("need eps_w, eps_2w (P, N, 3, 3), chi (P, N, 3, 3, 3), thickness (N,)"));
    }
    let columns: Vec<Vec<ShgLayer>> = (0..p)
        .map(|i| {
            (0..n)
                .map(|k| ShgLayer {
                    eps_w: Epsilon { t: std::array::from_fn(|u| std::array::from_fn(|v| ew[[i, k, u, v]])) },
                    eps_2w: Epsilon { t: std::array::from_fn(|u| std::array::from_fn(|v| e2[[i, k, u, v]])) },
                    chi: std::array::from_fn(|u| std::array::from_fn(|v| std::array::from_fn(|w| ch[[i, k, u, v, w]]))),
                    thickness: th[k],
                })
                .collect()
        })
        .collect();
    let (ci1, ci2) = (Epsilon::isotropic(cover_in.0), Epsilon::isotropic(cover_in.1));
    let (co1, co2) = (Epsilon::isotropic(cover_out.0), Epsilon::isotropic(cover_out.1));
    let res: Vec<Option<_>> = py.detach(|| {
        use rayon::prelude::*;
        columns
            .par_iter()
            .map(|ls| shg_1d((&ci1, &ci2), ls, (&co1, &co2), wavelength, beta, phi, [jones.0, jones.1], intensity))
            .collect()
    });
    let mut out = [Vec::with_capacity(p), Vec::with_capacity(p), Vec::with_capacity(p), Vec::with_capacity(p)];
    let mut fr = Array2::<C>::zeros((p, 2));
    let mut ft = Array2::<C>::zeros((p, 2));
    for (i, x) in res.into_iter().enumerate() {
        let x = x.ok_or_else(|| PyValueError::new_err("shg: singular mode matrix"))?;
        out[0].push(x.fundamental_r);
        out[1].push(x.fundamental_t);
        out[2].push(x.shg_r);
        out[3].push(x.shg_t);
        for c in 0..2 {
            fr[[i, c]] = x.shg_field_r[c];
            ft[[i, c]] = x.shg_field_t[c];
        }
    }
    let d = pyo3::types::PyDict::new(py);
    for (name, v) in ["fundamental_r", "fundamental_t", "shg_r", "shg_t"].iter().zip(out) {
        d.set_item(*name, numpy::ndarray::Array1::from(v).into_pyarray(py))?;
    }
    d.set_item("shg_field_r", fr.into_pyarray(py))?;
    d.set_item("shg_field_t", ft.into_pyarray(py))?;
    Ok(d)
}

/// Reference media (nz, 3, 3) from Python, one per layer, or None.
fn reference_layers(reference: Option<PyReadonlyArray3<'_, C>>, nz: usize) -> PyResult<Option<Vec<Epsilon>>> {
    let Some(r) = reference else { return Ok(None) };
    let r = r.as_array();
    if r.dim() != (nz, 3, 3) {
        return Err(PyValueError::new_err(format!("reference must have shape ({nz}, 3, 3), not {:?}", r.dim())));
    }
    Ok(Some(
        r.outer_iter()
            .map(|e| Epsilon { t: std::array::from_fn(|a| std::array::from_fn(|b| e[[a, b]])) })
            .collect(),
    ))
}

/// Many incoming fields (e.g. the directions of a condenser) through the same sample at once:
/// transmitted (mirror = None) or reflected off `mirror`. The diffraction matrices are shared
/// between the fields and the fields run in parallel.
///
/// fields: complex (D, 2, ny, nx); betas, phis: (D,) directions of the fields
/// epsilon: (nz, ny, nx, 3, 3), top layer first
/// reference: optional (nz, 3, 3) reference medium of every layer (default: the layer means)
/// Returns the outgoing fields (D, 2, ny, nx) at the top (mirror) or bottom of the sample.
#[pyfunction]
#[pyo3(signature = (fields, pixelsize, wavelength, epsilon, dz, betas, phis, betamax = 0.9, mirror = None, reference = None))]
#[allow(clippy::too_many_arguments)]
fn output_many<'py>(
    py: Python<'py>,
    fields: PyReadonlyArray4<'py, C>,
    pixelsize: f64,
    wavelength: f64,
    epsilon: PyReadonlyArrayDyn<'py, C>,
    dz: f64,
    betas: PyReadonlyArray1<'py, f64>,
    phis: PyReadonlyArray1<'py, f64>,
    betamax: f64,
    mirror: Option<C>,
    reference: Option<PyReadonlyArray3<'py, C>>,
) -> PyResult<Bound<'py, numpy::PyArray4<C>>> {
    let all = fields.as_array();
    let (nd, two, ny, nx) = all.dim();
    let (b, p) = (betas.as_slice()?.to_vec(), phis.as_slice()?.to_vec());
    if two != 2 || b.len() != nd || p.len() != nd {
        return Err(PyValueError::new_err("need fields (D, 2, ny, nx) and D betas and phis"));
    }
    let mut fs: Vec<Array3<C>> = (0..nd).map(|d| all.index_axis(Axis(0), d).to_owned()).collect();
    let probe = Array3::<C>::zeros((2, ny, nx));
    let layers = epsilon_layers_3d(&probe, epsilon)?;
    let refs = reference_layers(reference, layers.len())?
        .unwrap_or_else(|| layers.iter().map(dtmmx_core::diffraction::mean_epsilon).collect());
    let ok = py.detach(|| match mirror {
        None => {
            let lr: Vec<&Array2<Epsilon>> = layers.iter().collect();
            dtmmx_core::diffraction::propagate_stack_many_ref(&mut fs, pixelsize, wavelength, &lr, &refs, dz, &b, &p, true, betamax)
        }
        Some(n) => dtmmx_core::reflection::reflect_sample_many_ref(
            &mut fs, pixelsize, wavelength, &layers, &refs, dz, &Epsilon::isotropic_complex(n), &b, &p, betamax,
        ),
    });
    if !ok {
        return Err(PyValueError::new_err("output_many: singular mode matrix"));
    }
    let mut out = numpy::ndarray::Array4::<C>::zeros((nd, 2, ny, nx));
    for (d, f) in fs.into_iter().enumerate() {
        out.index_axis_mut(Axis(0), d).assign(&f);
    }
    Ok(out.into_pyarray(py))
}

/// Like `propagate_director`, but with the dielectric tensor given in every voxel:
/// epsilon has shape (nz, ny, nx, 3, 3), in the order the light meets the layers. This
/// allows samples made of several materials (e.g. a liquid crystal between solid pillars).
/// forward: True for light travelling down (+z), False for light travelling up (−z); for
/// upward light give the layers bottom first.
#[pyfunction]
/// reference: optional (nz, 3, 3) reference medium of every layer, in the same order as the
/// layers (default: the layer means).
#[pyo3(signature = (field, pixelsize, wavelength, epsilon, dz, beta = 0.0, phi = 0.0, betamax = 0.9, forward = true, reference = None))]
#[allow(clippy::too_many_arguments)]
fn propagate_epsilon<'py>(
    py: Python<'py>,
    field: PyReadonlyArray3<'py, C>,
    pixelsize: f64,
    wavelength: f64,
    epsilon: PyReadonlyArrayDyn<'py, C>,
    dz: f64,
    beta: f64,
    phi: f64,
    betamax: f64,
    forward: bool,
    reference: Option<PyReadonlyArray3<'py, C>>,
) -> PyResult<Bound<'py, PyArray3<C>>> {
    let mut f = field.as_array().to_owned();
    let layers = epsilon_layers_3d(&f, epsilon)?;
    let refs = reference_layers(reference, layers.len())?
        .unwrap_or_else(|| layers.iter().map(dtmmx_core::diffraction::mean_epsilon).collect());
    let ok = py.detach(|| {
        let lr: Vec<&Array2<Epsilon>> = layers.iter().collect();
        dtmmx_core::diffraction::propagate_stack_ref(&mut f, pixelsize, wavelength, &lr, &refs, dz, beta, phi, forward, betamax)
    });
    if !ok {
        return Err(PyValueError::new_err("a mode matrix could not be inverted"));
    }
    Ok(f.into_pyarray(py))
}

/// Like `reflect_director`, but with the dielectric tensor given in every voxel
/// (nz, ny, nx, 3, 3), top layer first; the mirror is under the bottom layer.
#[pyfunction]
/// reference: optional (nz, 3, 3) reference medium of every layer, top first (default: the
/// layer means).
#[pyo3(signature = (field, pixelsize, wavelength, epsilon, dz, n_mirror, beta = 0.0, phi = 0.0, betamax = 0.9, reference = None))]
#[allow(clippy::too_many_arguments)]
fn reflect_epsilon<'py>(
    py: Python<'py>,
    field: PyReadonlyArray3<'py, C>,
    pixelsize: f64,
    wavelength: f64,
    epsilon: PyReadonlyArrayDyn<'py, C>,
    dz: f64,
    n_mirror: C,
    beta: f64,
    phi: f64,
    betamax: f64,
    reference: Option<PyReadonlyArray3<'py, C>>,
) -> PyResult<Bound<'py, PyArray3<C>>> {
    let mut f = field.as_array().to_owned();
    let layers = epsilon_layers_3d(&f, epsilon)?;
    let refs = reference_layers(reference, layers.len())?
        .unwrap_or_else(|| layers.iter().map(dtmmx_core::diffraction::mean_epsilon).collect());
    let mirror = Epsilon::isotropic_complex(n_mirror);
    let ok = py.detach(|| {
        dtmmx_core::reflection::reflect_sample_ref(&mut f, pixelsize, wavelength, &layers, &refs, dz, &mirror, beta, phi, betamax)
    });
    if !ok {
        return Err(PyValueError::new_err("a mode matrix could not be inverted"));
    }
    Ok(f.into_pyarray(py))
}

/// Relaxes a Q-tensor field (Landau–de Gennes, gradient flow).
///
/// q:      (nz, ny, nx, 5) float array of (Qxx, Qxy, Qxz, Qyy, Qyz); relaxed copy is returned
/// fixed:  (nz, ny, nx) bool array: voxels that keep their value (anchoring, solids);
///         the first and last layers must be fixed
/// h:      grid spacings (hz, hy, hx); xi: elastic length, same unit
/// a, b, c: bulk constants (dimensionless); steps: number of time steps
/// frank:  (K11, K22, K33) in any unit (only ratios matter); None = one elastic constant
/// q0:     chiral wavenumber 2π/pitch, 1/(unit of h) (0: nematic; sign = handedness)
/// field:  (direction (3,), coupling c_E): dielectric coupling −c_E/2·u·Q·u (None: no field)
/// anchor_q0, anchor_rate: weak anchoring, (nz, ny, nx, 5) preferred Q and (nz, ny, nx)
///         pull rate (0 = none); a wall voxel must be fixed or have rate > 0
/// Returns (q, change), change = largest change of any component in the last step.
#[pyfunction]
#[pyo3(signature = (q, fixed, h, xi, steps, a = -1.0, b = 1.0, c = 4.0, frank = None,
                    anchor_q0 = None, anchor_rate = None, q0 = 0.0, field = None))]
#[allow(clippy::too_many_arguments)]
fn relax_q<'py>(
    py: Python<'py>,
    q: PyReadonlyArray4<'py, f64>,
    fixed: PyRO3<'py, bool>,
    h: (f64, f64, f64),
    xi: f64,
    steps: usize,
    a: f64,
    b: f64,
    c: f64,
    frank: Option<(f64, f64, f64)>,
    anchor_q0: Option<PyReadonlyArray4<'py, f64>>,
    anchor_rate: Option<PyRO3<'py, f64>>,
    q0: f64,
    field: Option<((f64, f64, f64), f64)>,
) -> PyResult<(Bound<'py, numpy::PyArray4<f64>>, f64)> {
    let mut q = q.as_array().to_owned();
    let fixed = fixed.as_array().to_owned();
    let (nz, ny, nx, five) = q.dim();
    if five != 5 || fixed.dim() != (nz, ny, nx) {
        return Err(PyValueError::new_err("need q (nz, ny, nx, 5) and fixed (nz, ny, nx)"));
    }
    let anchoring = match (anchor_q0, anchor_rate) {
        (None, None) => None,
        (Some(q0), Some(rate)) => {
            let an = dtmmx_core::relax::Anchoring { q0: q0.as_array().to_owned(), rate: rate.as_array().to_owned() };
            if an.q0.dim() != q.dim() || an.rate.dim() != (nz, ny, nx) {
                return Err(PyValueError::new_err("anchor_q0 must be shaped like q, anchor_rate like fixed"));
            }
            if an.rate.iter().any(|r| !(*r >= 0.0)) {
                return Err(PyValueError::new_err("anchor_rate must be >= 0"));
            }
            Some(an)
        }
        _ => return Err(PyValueError::new_err("give both anchor_q0 and anchor_rate, or neither")),
    };
    let held = |k: usize, i: usize, j: usize| {
        fixed[[k, i, j]] || anchoring.as_ref().is_some_and(|an| an.rate[[k, i, j]] > 0.0)
    };
    if (0..ny).any(|i| (0..nx).any(|j| !held(0, i, j) || !held(nz - 1, i, j))) {
        return Err(PyValueError::new_err("the first and last layers must be fixed or anchored"));
    }
    let mut p = dtmmx_core::relax::QParams::new(a, b, c, xi, [h.0, h.1, h.2]);
    if let Some((k11, k22, k33)) = frank {
        if k11 <= 0.0 || k22 <= 0.0 || k33 <= 0.0 {
            return Err(PyValueError::new_err("the Frank constants must be positive"));
        }
        p = p.with_frank(k11, k22, k33);
    }
    p = p.with_chirality(q0);
    if let Some(((ux, uy, uz), coupling)) = field {
        if ux * ux + uy * uy + uz * uz == 0.0 {
            return Err(PyValueError::new_err("the field direction must not be zero"));
        }
        p = p.with_field([ux, uy, uz], coupling);
    }
    let dt = anchoring.as_ref().map_or(p.max_dt(), |an| an.max_dt(&p));
    let change = py.detach(|| {
        dtmmx_core::relax::relax_anchored(&mut q, &fixed, anchoring.as_ref(), &p, dt, steps)
    });
    Ok((q.into_pyarray(py), change))
}

/// Nearest centre for every grid point (x[j], y[i]) and the displacement (dx, dy) from it,
/// with periodic images if `period` = (Lx, Ly) is given.
/// x: (nx,), y: (ny,), centers: (n, 2). Returns (index, dx, dy), each (ny, nx).
#[pyfunction]
#[pyo3(signature = (x, y, centers, period = None))]
fn nearest_center<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    period: Option<(f64, f64)>,
) -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let c = centers.as_array();
    if c.ncols() != 2 || c.nrows() == 0 {
        return Err(PyValueError::new_err("centers must have shape (n, 2) with n > 0"));
    }
    let pts: Vec<[f64; 2]> = c.outer_iter().map(|r| [r[0], r[1]]).collect();
    let (xs, ys) = (x.as_slice()?.to_vec(), y.as_slice()?.to_vec());
    let per = period.map(|(lx, ly)| [lx, ly]);
    let (idx, dx, dy) = py.detach(|| dtmmx_core::lattice::nearest_center(&xs, &ys, &pts, per));
    Ok((idx.mapv(|k| k as i64).into_pyarray(py), dx.into_pyarray(py), dy.into_pyarray(py)))
}

/// Phase of the Čopar–Kos Ansatz at `points` (complex x + iy, any 1D array).
/// sources, charges, owner: position, winding number and cluster index of every source;
/// centers: the cluster centres (pillars, with their periodic images). Neutral clusters are
/// summed exactly within r1 of their centre and tapered off between r1 and r2.
/// mu (optional, one per cluster): spiral charges, adding mu·ln(|z − c| / radius).
#[pyfunction]
#[pyo3(signature = (points, sources, charges, owner, centers, phi0, r1, r2, mu = None, radius = 1.0))]
#[allow(clippy::too_many_arguments)]
fn ansatz_phase<'py>(
    py: Python<'py>,
    points: PyReadonlyArray1<'py, C>,
    sources: PyReadonlyArray1<'py, C>,
    charges: PyReadonlyArray1<'py, f64>,
    owner: PyReadonlyArray1<'py, i64>,
    centers: PyReadonlyArray1<'py, C>,
    phi0: f64,
    r1: f64,
    r2: f64,
    mu: Option<PyReadonlyArray1<'py, f64>>,
    radius: f64,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    use dtmmx_core::ansatz::{phase, Cluster};
    let (zs, ks, own, zc) = (sources.as_slice()?, charges.as_slice()?, owner.as_slice()?, centers.as_slice()?);
    if ks.len() != zs.len() || own.len() != zs.len() {
        return Err(PyValueError::new_err("sources, charges and owner must have the same length"));
    }
    let mut groups: Vec<Vec<(C, f64)>> = vec![Vec::new(); zc.len()];
    for ((&z, &k), &o) in zs.iter().zip(ks).zip(own) {
        let o = usize::try_from(o).ok().filter(|&o| o < zc.len())
            .ok_or_else(|| PyValueError::new_err(format!("owner {o} is not a cluster index")))?;
        groups[o].push((z, k));
    }
    let clusters: Vec<Cluster> = zc.iter().zip(groups).map(|(&c, g)| Cluster::new(c, g)).collect();
    let mu = match &mu {
        Some(m) if m.len()? != zc.len() => return Err(PyValueError::new_err("need one mu per cluster")),
        Some(m) => Some(m.as_slice()?.to_vec()),
        None => None,
    };
    let pts = points.as_slice()?.to_vec();
    let out = py.detach(|| phase(&pts, &clusters, phi0, r1, r2, mu.as_deref().map(|m| (m, radius))));
    Ok(out.into_pyarray(py))
}

/// Fixed-topology relaxation of the in-plane director angle φ = φa + ψ (see relax2d.rs).
/// phi_a: Ansatz (ny, nx); fixed: nodes where ψ is held (the pillars); psi0: ψ there (and the
/// starting guess elsewhere); wx, wy: edge weights (ξ/hx)², (ξ/hy)²; c2 = 4 s0²;
/// h = |H|·s0 and alpha: strength and easy axis of the aligning field.
/// Returns a dict: psi (ny, nx), newton_steps, cg_iterations, gradient_energy.
#[pyfunction]
#[pyo3(signature = (phi_a, fixed, psi0, wx, wy, periodic, c2, h = 0.0, alpha = 0.0, max_newton = 40, tol = 1e-9))]
#[allow(clippy::too_many_arguments)]
fn relax_fixed_phase<'py>(
    py: Python<'py>,
    phi_a: PyReadonlyArray2<'py, f64>,
    fixed: PyReadonlyArray2<'py, bool>,
    psi0: PyReadonlyArray2<'py, f64>,
    wx: f64,
    wy: f64,
    periodic: bool,
    c2: f64,
    h: f64,
    alpha: f64,
    max_newton: usize,
    tol: f64,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use dtmmx_core::relax2d::{relax_fixed, Grid};
    let (ny, nx) = phi_a.as_array().dim();
    if fixed.as_array().dim() != (ny, nx) || psi0.as_array().dim() != (ny, nx) {
        return Err(PyValueError::new_err("phi_a, fixed and psi0 must have the same shape"));
    }
    let flat = |a: numpy::ndarray::ArrayView2<f64>| a.iter().copied().collect::<Vec<f64>>();
    let (pa, p0) = (flat(phi_a.as_array()), flat(psi0.as_array()));
    let fx: Vec<bool> = fixed.as_array().iter().copied().collect();
    let grid = Grid { ny, nx, wx, wy, periodic };
    let r = py.detach(|| relax_fixed(&grid, &pa, &fx, &p0, c2, h, alpha, max_newton, tol));
    let d = pyo3::types::PyDict::new(py);
    d.set_item("psi", Array2::from_shape_vec((ny, nx), r.psi).unwrap().into_pyarray(py))?;
    d.set_item("newton_steps", r.newton_steps)?;
    d.set_item("cg_iterations", r.cg_iterations)?;
    d.set_item("gradient_energy", r.gradient_energy)?;
    Ok(d)
}

/// Free 2D Landau–de Gennes relaxation of Q = (u, v) by L-BFGS (see relax2d.rs).
/// u, v: starting field (ny, nx); free: nodes that may move; lc: nodes where the bulk energy
/// counts; wx, wy: edge weights (ξ/hx)², (ξ/hy)²; s0sq = s0²; (hu, hv): aligning field.
/// Returns a dict: u, v (ny, nx), energy (grid units), iterations, converged.
#[pyfunction]
#[pyo3(signature = (u, v, free, lc, wx, wy, periodic, s0sq, hu = 0.0, hv = 0.0, max_iter = 4000, gtol = 1e-7, ftol = 2.220446049250313e-9))]
#[allow(clippy::too_many_arguments)]
fn relax_ldg_q<'py>(
    py: Python<'py>,
    u: PyReadonlyArray2<'py, f64>,
    v: PyReadonlyArray2<'py, f64>,
    free: PyReadonlyArray2<'py, bool>,
    lc: PyReadonlyArray2<'py, bool>,
    wx: f64,
    wy: f64,
    periodic: bool,
    s0sq: f64,
    hu: f64,
    hv: f64,
    max_iter: usize,
    gtol: f64,
    ftol: f64,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use dtmmx_core::relax2d::{relax_ldg, Grid};
    let (ny, nx) = u.as_array().dim();
    for d in [v.as_array().dim(), free.as_array().dim(), lc.as_array().dim()] {
        if d != (ny, nx) {
            return Err(PyValueError::new_err("u, v, free and lc must have the same shape"));
        }
    }
    let (u0, v0): (Vec<f64>, Vec<f64>) = (u.as_array().iter().copied().collect(), v.as_array().iter().copied().collect());
    let (fr, l): (Vec<bool>, Vec<bool>) = (free.as_array().iter().copied().collect(), lc.as_array().iter().copied().collect());
    let grid = Grid { ny, nx, wx, wy, periodic };
    let r = py.detach(|| relax_ldg(&grid, &u0, &v0, &fr, &l, s0sq, hu, hv, max_iter, gtol, ftol));
    let d = pyo3::types::PyDict::new(py);
    d.set_item("u", Array2::from_shape_vec((ny, nx), r.u).unwrap().into_pyarray(py))?;
    d.set_item("v", Array2::from_shape_vec((ny, nx), r.v).unwrap().into_pyarray(py))?;
    d.set_item("energy", r.energy)?;
    d.set_item("iterations", r.iterations)?;
    d.set_item("converged", r.converged)?;
    Ok(d)
}

/// Builds the XY model from Python arrays: pairs (M, 2) of pillar indices, n dipoles.
fn xy_model(n: usize, pairs: &PyReadonlyArray2<'_, i64>, m: f64, a: f64, j: f64) -> PyResult<dtmmx_core::xy::XyModel> {
    let pa = pairs.as_array();
    if pa.ncols() != 2 && pa.nrows() > 0 {
        return Err(PyValueError::new_err("pairs must have shape (M, 2)"));
    }
    let mut out = Vec::with_capacity(pa.nrows());
    for row in pa.outer_iter() {
        let ok = |k: i64| usize::try_from(k).ok().filter(|&k| k < n);
        match (ok(row[0]), ok(row[1])) {
            (Some(i), Some(k)) => out.push((i, k)),
            _ => return Err(PyValueError::new_err(format!("pair ({}, {}) is not between dipoles 0..{n}", row[0], row[1]))),
        }
    }
    Ok(dtmmx_core::xy::XyModel { n, pairs: out, m, a, j })
}

/// Energy and torque (−dU/dθ) of the XY dipole model (see xy.rs).
/// theta, h: (N,); pairs: (M, 2) neighbour pairs; flow: (N,) flow angles or None.
#[pyfunction]
#[pyo3(signature = (theta, pairs, m, a, j, h, flow = None))]
#[allow(clippy::too_many_arguments)]
fn xy_energy_torque<'py>(
    py: Python<'py>,
    theta: PyReadonlyArray1<'py, f64>,
    pairs: PyReadonlyArray2<'py, i64>,
    m: f64,
    a: f64,
    j: f64,
    h: PyReadonlyArray1<'py, f64>,
    flow: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<(f64, Bound<'py, numpy::PyArray1<f64>>)> {
    let th = theta.as_slice()?;
    let model = xy_model(th.len(), &pairs, m, a, j)?;
    let (hs, fl) = (h.as_slice()?, flow.as_ref().map(|f| f.as_slice()).transpose()?);
    if hs.len() != th.len() || fl.is_some_and(|f| f.len() != th.len()) {
        return Err(PyValueError::new_err("theta, h and flow must have the same length"));
    }
    let mut torque = vec![0.0; th.len()];
    let e = model.energy_torque(th, hs, fl, &mut torque);
    Ok((e, torque.into_pyarray(py)))
}

/// Overdamped relaxation of the XY dipole model (see xy.rs). Returns (theta, steps).
#[pyfunction]
#[pyo3(signature = (theta, pairs, m, a, j, h, flow = None, dt = 0.02, max_steps = 20000, tol = 1e-6, noise = 0.0, seed = 0))]
#[allow(clippy::too_many_arguments)]
fn xy_relax<'py>(
    py: Python<'py>,
    theta: PyReadonlyArray1<'py, f64>,
    pairs: PyReadonlyArray2<'py, i64>,
    m: f64,
    a: f64,
    j: f64,
    h: PyReadonlyArray1<'py, f64>,
    flow: Option<PyReadonlyArray1<'py, f64>>,
    dt: f64,
    max_steps: usize,
    tol: f64,
    noise: f64,
    seed: u64,
) -> PyResult<(Bound<'py, numpy::PyArray1<f64>>, usize)> {
    let mut th = theta.as_slice()?.to_vec();
    let model = xy_model(th.len(), &pairs, m, a, j)?;
    let hs = h.as_slice()?.to_vec();
    let fl = flow.as_ref().map(|f| f.as_slice().map(|s| s.to_vec())).transpose()?;
    if hs.len() != th.len() || fl.as_ref().is_some_and(|f| f.len() != th.len()) {
        return Err(PyValueError::new_err("theta, h and flow must have the same length"));
    }
    let mut rng = dtmmx_core::xy::Rng::new(seed);
    let steps = py.detach(|| model.relax(&mut th, &hs, fl.as_deref(), dt, max_steps, tol, noise, &mut rng));
    Ok((th.into_pyarray(py), steps))
}

/// Name, type and backend of the GPU that dtmmx would use (only with the `gpu` feature).
#[cfg(feature = "gpu")]
#[pyfunction]
fn gpu_info() -> PyResult<String> {
    let gpu = dtmmx_gpu::Gpu::new()
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    let i = &gpu.info;
    Ok(format!("{} ({:?}, {:?})", i.name, i.device_type, i.backend))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "gpu")]
    m.add_function(wrap_pyfunction!(gpu_info, m)?)?;
    m.add_function(wrap_pyfunction!(stack_rt, m)?)?;
    m.add_function(wrap_pyfunction!(stack_rt_d, m)?)?;
    m.add_function(wrap_pyfunction!(stack_rt_director, m)?)?;
    m.add_function(wrap_pyfunction!(spectrum_to_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(jones_director, m)?)?;
    m.add_function(wrap_pyfunction!(propagate_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(propagate_vector, m)?)?;
    m.add_function(wrap_pyfunction!(propagate_director, m)?)?;
    m.add_function(wrap_pyfunction!(reflect_director, m)?)?;
    m.add_function(wrap_pyfunction!(propagate_epsilon, m)?)?;
    m.add_function(wrap_pyfunction!(reflect_epsilon, m)?)?;
    m.add_function(wrap_pyfunction!(interface, m)?)?;
    m.add_function(wrap_pyfunction!(stack_rt_general, m)?)?;
    m.add_function(wrap_pyfunction!(shg_columns, m)?)?;
    m.add_function(wrap_pyfunction!(output_many, m)?)?;
    m.add_function(wrap_pyfunction!(nearest_center, m)?)?;
    m.add_function(wrap_pyfunction!(ansatz_phase, m)?)?;
    m.add_function(wrap_pyfunction!(relax_fixed_phase, m)?)?;
    m.add_function(wrap_pyfunction!(relax_ldg_q, m)?)?;
    m.add_function(wrap_pyfunction!(xy_energy_torque, m)?)?;
    m.add_function(wrap_pyfunction!(xy_relax, m)?)?;
    m.add_function(wrap_pyfunction!(relax_q, m)?)?;
    m.add_class::<PyDispersion>()?;
    m.add_class::<PyMaterial>()?;
    m.add_function(wrap_pyfunction!(eigenvalues, m)?)?;
    Ok(())
}
