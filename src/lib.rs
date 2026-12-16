use dtmmx_core::stack::Layer;
use dtmmx_core::Epsilon;
use dtmmx_core::smatrix::stack_rt_many;
use dtmmx_core::dispersion::{self as disp, stack_rt_dispersive, DLayer, Dispersion};
use num_complex::Complex64 as C;
use numpy::ndarray::Array3;
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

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

/// Reflection and transmission amplitude matrices for each wavelength.
///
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
    // Python tuples → your Layer structs
    let layers: Vec<Layer> = layers
        .into_iter()
        .map(|(e, (psi, theta, ph), d)| Layer {
            eps: Epsilon::from_principal(e, psi, theta, ph),
            thickness: d,
        })
        .collect();

    let wl: Vec<f64> = wavelengths.as_slice()?.to_vec();           // borrow numpy's memory directly, no copy
    let (cin, cout) = (Epsilon::isotropic_complex(n_in), Epsilon::isotropic_complex(n_out));
    let results = py.detach(|| stack_rt_many(&cin, &layers, &cout, &wl, beta, phi));
    to_arrays(py, &wl, results)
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
    let dir = director.as_array(); // ArrayView2 of numpy's memory, no copy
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

/// The Python module: everything registered here becomes `dtmmx.<name>`
#[pymodule]
fn dtmmx(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(stack_rt, m)?)?;
    m.add_function(wrap_pyfunction!(stack_rt_d, m)?)?;
    m.add_function(wrap_pyfunction!(stack_rt_director, m)?)?;
    m.add_class::<PyDispersion>()?;
    m.add_class::<PyMaterial>()?;
    Ok(())
}