//! Wave16: PyO3 bridge for the one formats.py hot path that was not
//! Rust-wired yet -- binary STL load/save (`formats._load_stl` /
//! `formats._save_stl`, reached through the unchanged easy API
//! `load_model` / `save_model`).
//!
//! Why PyO3 and not ctypes here: `Model.vertices` / `Model.faces` are
//! Python lists of tuples. A ctypes kernel needs numpy buffers, and
//! converting list-of-tuples -> ndarray (and back on load) costs more
//! than the kernel saves (measured wave16: 100k-tri save 599ms Python
//! vs 273ms ctypes+numpy-conversion; load 208ms vs 157ms). PyO3 reads
//! and builds the Python lists directly in Rust, so the conversion
//! itself is the accelerated part.
//!
//! Equivalence contract (verified in tests/test_wave16_rust_formats.py):
//! * parse: vertices are the exact f32->f64 values `struct.unpack`
//!   returns; faces are `(3i, 3i+1, 3i+2)` -- identical Model lists.
//! * pack: byte-identical to the Python writer. The face normal
//!   mirrors `formats._face_normal` operation-for-operation in f64
//!   (cross product, `sqrt(sum(x*x))`, `or 1.0` zero guard, divide),
//!   then rounds to f32 exactly like `struct.pack("<3f", ...)`.
//!   (The older rust_pack STL kernel computes normals in f32 and its
//!   bytes differ from Python's in ~91% of records; this one does not.)
//! * Anything the Python path accepts but this kernel does not
//!   (negative face indices, non-sequence vertices, string components,
//!   ...) raises, and formats.py falls back to the Python
//!   implementation, which then reproduces the original result or the
//!   original exception type.
//!
//! The parse/pack inner loops use the CPython C API directly
//! (PyList_New/PyTuple_New/PyFloat_FromDouble, borrowed tuple items):
//! at 100k triangles the work is ~1.2M Python object creations, and
//! the generic PyO3 conversion layer measurably costs more than the
//! STL parsing itself. All unsafe blocks are the standard
//! "new list/tuple, SetItem steals the fresh reference" pattern.

use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyTuple};

#[pyfunction]
fn version() -> i32 {
    1
}

/// Pauses cyclic GC during bulk tuple creation and restores the exact
/// prior state on drop (including error paths). The objects built
/// here contain only floats/ints -- no cycles can be created -- and
/// at 100k triangles GC scanning of the fresh tuples measured ~45%
/// of parse time. Pre-existing garbage is collected on the next
/// allocation after re-enable, as usual; nothing is leaked or hidden.
struct GcPause(bool);
impl GcPause {
    fn new(bulk: bool) -> Self {
        // SAFETY: GIL held (PyO3 function); returns previous state.
        GcPause(bulk && unsafe { ffi::PyGC_Disable() } == 1)
    }
}
impl Drop for GcPause {
    fn drop(&mut self) {
        if self.0 {
            // SAFETY: GIL still held; we disabled it above.
            unsafe { ffi::PyGC_Enable() };
        }
    }
}

/// data: bytes of a binary STL -> (vertices, faces) as lists of tuples,
/// exactly the shapes formats.Model stores.
#[pyfunction]
fn parse_binary_stl<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyBytes>,
) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
    let data = data.as_bytes();
    if data.len() < 84 {
        return Err(PyValueError::new_err(
            "binary STL shorter than 84-byte header",
        ));
    }
    let count = u32::from_le_bytes(data[80..84].try_into().unwrap()) as usize;
    let expected = count
        .checked_mul(50)
        .and_then(|n| n.checked_add(84));
    if expected != Some(data.len()) {
        return Err(PyValueError::new_err(
            "binary STL length does not match triangle count",
        ));
    }
    if count == 0 {
        // Mirror formats._load_stl: "no triangles found in STL".
        return Err(PyValueError::new_err("no triangles found in STL"));
    }
    let _gc = GcPause::new(count >= 4096);
    // SAFETY: fresh lists/tuples; every SetItem steals a reference we
    // just created; NULL from any allocator -> decref both lists and
    // propagate the pending MemoryError. Indices are in range by
    // construction, so SetItem cannot fail for type/index reasons.
    unsafe {
        let verts = ffi::PyList_New((count * 3) as isize);
        let faces = ffi::PyList_New(count as isize);
        if verts.is_null() || faces.is_null() {
            ffi::Py_XDECREF(verts);
            ffi::Py_XDECREF(faces);
            return Err(PyErr::fetch(py));
        }
        let mut ok = true;
        'outer: for i in 0..count {
            let rec = &data[84 + i * 50..84 + i * 50 + 50];
            // rec[0..12] is the stored normal: Python's loader ignores it.
            for v in 0..3 {
                let o = 12 + v * 12;
                let tup = ffi::PyTuple_New(3);
                if tup.is_null() {
                    ok = false;
                    break 'outer;
                }
                for k in 0..3 {
                    let x = f32::from_le_bytes(
                        rec[o + k * 4..o + k * 4 + 4].try_into().unwrap(),
                    ) as f64;
                    let f = ffi::PyFloat_FromDouble(x);
                    if f.is_null() {
                        ffi::Py_DECREF(tup);
                        ok = false;
                        break 'outer;
                    }
                    ffi::PyTuple_SetItem(tup, k as isize, f);
                }
                ffi::PyList_SetItem(verts, (3 * i + v) as isize, tup);
            }
            let face = ffi::PyTuple_New(3);
            if face.is_null() {
                ok = false;
                break;
            }
            for k in 0..3 {
                let idx = ffi::PyLong_FromSsize_t((3 * i + k) as isize);
                if idx.is_null() {
                    ffi::Py_DECREF(face);
                    ok = false;
                    break 'outer;
                }
                ffi::PyTuple_SetItem(face, k as isize, idx);
            }
            ffi::PyList_SetItem(faces, i as isize, face);
        }
        if !ok {
            ffi::Py_DECREF(verts);
            ffi::Py_DECREF(faces);
            return Err(PyErr::fetch(py));
        }
        Ok((
            Bound::from_owned_ptr(py, verts).downcast_into::<PyList>()?,
            Bound::from_owned_ptr(py, faces).downcast_into::<PyList>()?,
        ))
    }
}

/// One vertex component: float/int (incl. bool, like struct.pack)
/// only -- strings etc. raise so formats.py falls back to Python,
/// whose struct.pack then raises its own TypeError.
fn component(obj: *mut ffi::PyObject) -> PyResult<f64> {
    // SAFETY: obj is a borrowed reference from a live tuple/list item;
    // PyFloat_AsDouble on a float/long cannot run Python code.
    unsafe {
        if ffi::PyFloat_Check(obj) == 0 && ffi::PyLong_Check(obj) == 0 {
            return Err(PyValueError::new_err(
                "vertex component is not a float/int",
            ));
        }
        let x = ffi::PyFloat_AsDouble(obj);
        if x == -1.0 && !ffi::PyErr_Occurred().is_null() {
            return Err(PyErr::fetch(Python::assume_gil_acquired()));
        }
        Ok(x)
    }
}

fn seq3_f64(item: &Bound<'_, PyAny>) -> PyResult<[f64; 3]> {
    if let Ok(tup) = item.downcast::<PyTuple>() {
        if tup.len() != 3 {
            return Err(PyValueError::new_err(
                "vertex must have exactly 3 components",
            ));
        }
        // Borrowed items: no refcount churn; tup outlives this call.
        return Ok([
            component(tup.get_borrowed_item(0)?.as_ptr())?,
            component(tup.get_borrowed_item(1)?.as_ptr())?,
            component(tup.get_borrowed_item(2)?.as_ptr())?,
        ]);
    }
    if item.len()? != 3 {
        return Err(PyValueError::new_err(
            "vertex must have exactly 3 components",
        ));
    }
    Ok([
        component(item.get_item(0)?.as_ptr())?,
        component(item.get_item(1)?.as_ptr())?,
        component(item.get_item(2)?.as_ptr())?,
    ])
}

fn seq3_index(item: &Bound<'_, PyAny>, nverts: usize) -> PyResult<[usize; 3]> {
    let raw: [i64; 3] = if let Ok(tup) = item.downcast::<PyTuple>() {
        if tup.len() != 3 {
            return Err(PyValueError::new_err("face must have exactly 3 indices"));
        }
        [
            tup.get_borrowed_item(0)?.extract::<i64>()?,
            tup.get_borrowed_item(1)?.extract::<i64>()?,
            tup.get_borrowed_item(2)?.extract::<i64>()?,
        ]
    } else {
        if item.len()? != 3 {
            return Err(PyValueError::new_err("face must have exactly 3 indices"));
        }
        [
            item.get_item(0)?.extract::<i64>()?,
            item.get_item(1)?.extract::<i64>()?,
            item.get_item(2)?.extract::<i64>()?,
        ]
    };
    let mut out = [0usize; 3];
    for (idx, slot) in raw.iter().zip(out.iter_mut()) {
        // Negative indices are legal Python (wrap-around) but not
        // handled here -- raise so formats.py falls back and Python
        // semantics (incl. IndexError) are preserved exactly.
        if *idx < 0 || *idx as usize >= nverts {
            return Err(PyValueError::new_err("face index out of range"));
        }
        *slot = *idx as usize;
    }
    Ok(out)
}

/// f64 -> f32 like struct.pack("<f", x): a finite value that rounds
/// to f32 infinity raises OverflowError in Python, so raise here too
/// (formats.py then falls back and Python raises its own). Genuine
/// inf/nan pass through, as in Python.
fn f32_checked(x: f64) -> PyResult<f32> {
    let y = x as f32;
    if x.is_finite() && y.is_infinite() {
        return Err(pyo3::exceptions::PyOverflowError::new_err(
            "float too large to pack with f format",
        ));
    }
    Ok(y)
}

/// vertices/faces: sequences of 3-sequences (Model's lists of tuples)
/// -> the exact bytes formats._save_stl(binary=True) writes.
#[pyfunction]
fn pack_binary_stl<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    faces: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let nfaces = faces.len()?;
    if nfaces > u32::MAX as usize {
        return Err(PyValueError::new_err("too many faces for binary STL"));
    }
    let mut verts: Vec<[f64; 3]> = Vec::with_capacity(vertices.len()?);
    if let Ok(list) = vertices.downcast::<PyList>() {
        for v in list.iter() {
            verts.push(seq3_f64(&v)?);
        }
    } else {
        for v in vertices.try_iter()? {
            verts.push(seq3_f64(&v?)?);
        }
    }
    let mut out: Vec<u8> = Vec::with_capacity(84 + nfaces * 50);
    let mut header = [0u8; 80];
    header[..16].copy_from_slice(b"Ashen binary STL");
    out.extend_from_slice(&header);
    out.extend_from_slice(&(nfaces as u32).to_le_bytes());
    let push_face = |f: &Bound<'_, PyAny>, out: &mut Vec<u8>| -> PyResult<()> {
        let [ia, ib, ic] = seq3_index(f, verts.len())?;
        let (a, b, c) = (verts[ia], verts[ib], verts[ic]);
        // formats._face_normal, same f64 operation order.
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let ln = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let ln = if ln == 0.0 { 1.0 } else { ln }; // Python: `or 1.0`
        for x in n {
            out.extend_from_slice(&f32_checked(x / ln)?.to_le_bytes());
        }
        for p in [a, b, c] {
            for x in p {
                out.extend_from_slice(&f32_checked(x)?.to_le_bytes());
            }
        }
        out.extend_from_slice(&0u16.to_le_bytes());
        Ok(())
    };
    if let Ok(list) = faces.downcast::<PyList>() {
        for f in list.iter() {
            push_face(&f, &mut out)?;
        }
    } else {
        for f in faces.try_iter()? {
            push_face(&f?, &mut out)?;
        }
    }
    Ok(PyBytes::new(py, &out))
}

#[pymodule]
fn _wave16_rust_formats(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(parse_binary_stl, m)?)?;
    m.add_function(wrap_pyfunction!(pack_binary_stl, m)?)?;
    Ok(())
}
