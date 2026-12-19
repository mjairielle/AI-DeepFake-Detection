//! Python bindings for `gan_math.py`: generated from the signatures in `port.rs` by rust-anything.
//! Regenerate with `rust-anything refresh` after changing them.

#![allow(clippy::too_many_arguments)]

use pyo3::prelude::*;

pub mod js;
pub mod port;
pub mod pyconv;
pub mod pynum;

#[allow(unused_imports)]
use pynum::Num;

fn error(message: String) -> PyErr {
    use pyo3::exceptions as e;
    /// `Err("Kind: text")` for a `Kind` the match below does not know: a built-in exception's name or
    /// `package.module.Class`, called with the text. None when it names no `Exception` subclass or the
    /// class cannot be made from the text alone (its constructor takes more arguments).
    fn named_error(kind: &str, text: &str) -> Option<PyErr> {
        Python::attach(|py| {
            // Each dotted part must be a Python identifier, by Python's own rules (`str.isidentifier`).
            let identifier = |part: &str| {
                pyo3::types::PyString::new(py, part)
                    .call_method0("isidentifier")
                    .and_then(|ok| ok.extract::<bool>())
                    .unwrap_or(false)
            };
            if !kind.split('.').all(identifier) {
                return None;
            }
            let (module, name) = kind.rsplit_once('.').unwrap_or(("builtins", kind));
            let class = py.import(module).ok()?.getattr(name).ok()?;
            let class = class.cast_into::<pyo3::types::PyType>().ok()?;
            if !class
                .is_subclass_of::<pyo3::exceptions::PyException>()
                .ok()?
            {
                return None;
            }
            let value = class.call1((text,)).ok()?;
            if !value.is_instance(&class).ok()? {
                return None;
            }
            Some(PyErr::from_value(value))
        })
    }
    let (kind, text) = message.split_once(": ").unwrap_or(("", message.as_str()));
    let text = text.to_string();
    match kind {
        "TypeError" => e::PyTypeError::new_err(text),
        "KeyError" => e::PyKeyError::new_err(text),
        "IndexError" => e::PyIndexError::new_err(text),
        "OverflowError" => e::PyOverflowError::new_err(text),
        "ZeroDivisionError" => e::PyZeroDivisionError::new_err(text),
        "AttributeError" => e::PyAttributeError::new_err(text),
        "RuntimeError" => e::PyRuntimeError::new_err(text),
        "NotImplementedError" => e::PyNotImplementedError::new_err(text),
        "LookupError" => e::PyLookupError::new_err(text),
        "ArithmeticError" => e::PyArithmeticError::new_err(text),
        "UnicodeError" => e::PyUnicodeError::new_err(text),
        "ValueError" => e::PyValueError::new_err(text),
        _ => named_error(kind, &text).unwrap_or_else(|| e::PyValueError::new_err(message)),
    }
}

fn fft_and_high_freq_inner(
    gray_bytes: Bound<'_, PyAny>,
    height: i64,
    width: i64,
    check_fft: bool,
    high_freq_ratio_max: f64,
) -> Result<serde_json::Value, String> {
    let gray_bytes: Vec<u8> = crate::pyconv::FromPy::from_py(&gray_bytes)?;
    let out = port::fft_and_high_freq(gray_bytes, height, width, check_fft, high_freq_ratio_max)?;
    Ok(out)
}

/// `fft_and_high_freq`.
#[pyfunction]
#[pyo3(name = "fft_and_high_freq", signature = (gray_bytes, height, width, check_fft, high_freq_ratio_max))]
fn fft_and_high_freq(
    py: Python<'_>,
    gray_bytes: Bound<'_, PyAny>,
    height: i64,
    width: i64,
    check_fft: bool,
    high_freq_ratio_max: f64,
) -> PyResult<Py<PyAny>> {
    fft_and_high_freq_inner(gray_bytes, height, width, check_fft, high_freq_ratio_max)
        .map_err(error)
        .and_then(|v| crate::pyconv::ToPy::to_py(&v, py))
}

fn checkerboard_score_inner(
    gray_bytes: Bound<'_, PyAny>,
    height: i64,
    width: i64,
) -> Result<serde_json::Value, String> {
    let gray_bytes: Vec<u8> = crate::pyconv::FromPy::from_py(&gray_bytes)?;
    let out = port::checkerboard_score(gray_bytes, height, width)?;
    Ok(out)
}

/// `checkerboard_score`.
#[pyfunction]
#[pyo3(name = "checkerboard_score", signature = (gray_bytes, height, width))]
fn checkerboard_score(
    py: Python<'_>,
    gray_bytes: Bound<'_, PyAny>,
    height: i64,
    width: i64,
) -> PyResult<Py<PyAny>> {
    checkerboard_score_inner(gray_bytes, height, width)
        .map_err(error)
        .and_then(|v| crate::pyconv::ToPy::to_py(&v, py))
}

fn dct_block_score_inner(
    gray_bytes: Bound<'_, PyAny>,
    height: i64,
    width: i64,
) -> Result<serde_json::Value, String> {
    let gray_bytes: Vec<u8> = crate::pyconv::FromPy::from_py(&gray_bytes)?;
    let out = port::dct_block_score(gray_bytes, height, width)?;
    Ok(out)
}

/// `dct_block_score`.
#[pyfunction]
#[pyo3(name = "dct_block_score", signature = (gray_bytes, height, width))]
fn dct_block_score(
    py: Python<'_>,
    gray_bytes: Bound<'_, PyAny>,
    height: i64,
    width: i64,
) -> PyResult<Py<PyAny>> {
    dct_block_score_inner(gray_bytes, height, width)
        .map_err(error)
        .and_then(|v| crate::pyconv::ToPy::to_py(&v, py))
}

fn noise_uniformity_score_inner(
    gray_bytes: Bound<'_, PyAny>,
    height: i64,
    width: i64,
    uniformity_max: f64,
) -> Result<serde_json::Value, String> {
    let gray_bytes: Vec<u8> = crate::pyconv::FromPy::from_py(&gray_bytes)?;
    let out = port::noise_uniformity_score(gray_bytes, height, width, uniformity_max)?;
    Ok(out)
}

/// `noise_uniformity_score`.
#[pyfunction]
#[pyo3(name = "noise_uniformity_score", signature = (gray_bytes, height, width, uniformity_max))]
fn noise_uniformity_score(
    py: Python<'_>,
    gray_bytes: Bound<'_, PyAny>,
    height: i64,
    width: i64,
    uniformity_max: f64,
) -> PyResult<Py<PyAny>> {
    noise_uniformity_score_inner(gray_bytes, height, width, uniformity_max)
        .map_err(error)
        .and_then(|v| crate::pyconv::ToPy::to_py(&v, py))
}

#[pymodule]
#[pyo3(name = "_native")]
fn native_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fft_and_high_freq, m)?)?;
    m.add_function(wrap_pyfunction!(checkerboard_score, m)?)?;
    m.add_function(wrap_pyfunction!(dct_block_score, m)?)?;
    m.add_function(wrap_pyfunction!(noise_uniformity_score, m)?)?;
    Ok(())
}
