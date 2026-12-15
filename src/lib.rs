use dtmmx_core::stack::Layer;
use dtmmx_core::Epsilon;
use dtmmx_core::smatrix::stack_rt_many;
use num_complex::Complex64 as C;
use numpy::ndarray::Array3;
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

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
    let n = wl.len();
    let (cin, cout) = (Epsilon::isotropic_complex(n_in), Epsilon::isotropic_complex(n_out));
    let results = py.detach(|| stack_rt_many(&cin, &layers, &cout, &wl, beta, phi));
    let mut r = Array3::<C>::zeros((n, 2, 2));  // output arrays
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
    Ok((r.into_pyarray(py), t.into_pyarray(py)))  // hand the arrays to Python
}

/// The Python module: everything registered here becomes `dtmmx.<name>`
#[pymodule]
fn dtmmx(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(stack_rt, m)?)?;
    Ok(())
}