//! PyO3 bindings crate — separate from the zero-dep core so
//! `cargo test` on the core never needs the crates.io index.
//! Built only by maturin (see ../../pyproject.toml manifest-path).
//! Flat-buffer API first (lists in, lists out, no numpy crate yet);
//! zero-copy numpy/buffer-protocol is step 2 in README plan. The easy
//! Python wrapper (python/ashen_rust/__init__.py) hides this entirely.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use ashen_rust::pack::{self, Instance};

fn arr<const N: usize>(v: Vec<f64>, what: &str) -> PyResult<[f64; N]> {
    v.try_into()
        .map_err(|_| PyValueError::new_err(format!("{what} must have {N} numbers")))
}

/// pack_flat(positions, normals, transform9, position3, attrs7, casts_shadow)
///   -> (vertices_f32_flat, casters_f32_flat)
#[pyfunction]
#[pyo3(signature = (positions, normals, transform, position, attrs, casts_shadow=true))]
fn pack_flat(
    positions: Vec<f64>,
    normals: Vec<f64>,
    transform: Vec<f64>,
    position: Vec<f64>,
    attrs: Vec<f64>,
    casts_shadow: bool,
) -> PyResult<(Vec<f32>, Vec<f32>)> {
    let inst = Instance {
        positions: &positions,
        normals: &normals,
        transform: arr(transform, "transform")?,
        position: arr(position, "position")?,
        attrs: arr(attrs, "attrs")?,
        casts_shadow,
    };
    pack::pack_scene(&[inst]).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn bounds(positions: Vec<f64>) -> Option<([f64; 3], [f64; 3])> {
    pack::bounds(&positions)
}

#[pyfunction]
fn version() -> &'static str {
    ashen_rust::VERSION
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pack_flat, m)?)?;
    m.add_function(wrap_pyfunction!(bounds, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
