//! Wave21 PyO3 hot paths for formats.py / instancing.py.
//!
//! Contract (same as wave16): results value/byte-identical to the
//! Python implementations; anything this kernel does not handle
//! exactly raises, and the caller falls back to Python, which then
//! reproduces the original result or exception. Text formatting
//! mirrors Python `format(x, ".9g")`; float parsing uses Rust's
//! correctly-rounded parser (Python-only spellings such as `1_0`
//! raise -> fallback).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// FxHash-style hasher: SipHash dominated OBJ unified-vertex lookup.
#[derive(Default)]
struct FxHasher {
    hash: u64,
}
impl Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.hash = (self.hash.rotate_left(5) ^ b as u64)
                .wrapping_mul(0x517cc1b727220a95);
        }
    }
    fn write_i64(&mut self, i: i64) {
        self.hash = (self.hash.rotate_left(5) ^ i as u64)
            .wrapping_mul(0x517cc1b727220a95);
    }
    fn write_u64(&mut self, i: u64) {
        self.write_i64(i as i64);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_i64(i as i64);
    }
    fn finish(&self) -> u64 {
        self.hash
    }
}
type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
use std::fmt::Write as _;

type V3 = (f64, f64, f64);
type V2 = (f64, f64);
type V4 = (f64, f64, f64, f64);
type F3 = (i64, i64, i64);

fn err<T>(msg: &str) -> PyResult<T> {
    Err(PyValueError::new_err(msg.to_string()))
}

#[pyfunction]
fn version() -> i32 {
    1
}

/// Python format(x, ".9g"): 9 significant digits, exponent form when
/// decimal exponent < -4 or >= 9, trailing zeros stripped, exponent
/// signed with >= 2 digits.
fn fmt_g9(out: &mut String, x: f64) {
    if x.is_nan() {
        out.push_str("nan");
        return;
    }
    if x.is_infinite() {
        out.push_str(if x > 0.0 { "inf" } else { "-inf" });
        return;
    }
    if x == 0.0 {
        out.push_str(if x.is_sign_negative() { "-0" } else { "0" });
        return;
    }
    // 9 sig digits via scientific: "-d.dddddddd e<exp>" (no space),
    // formatted into a stack buffer (a String per float dominated
    // text-format save time, measured wave21).
    struct Buf {
        b: [u8; 32],
        n: usize,
    }
    impl std::fmt::Write for Buf {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            self.b[self.n..self.n + s.len()].copy_from_slice(s.as_bytes());
            self.n += s.len();
            Ok(())
        }
    }
    let mut buf = Buf { b: [0; 32], n: 0 };
    let _ = write!(buf, "{:.8e}", x);
    let s = std::str::from_utf8(&buf.b[..buf.n]).unwrap();
    let (mant, exp_s) = s.split_once('e').unwrap();
    let exp: i32 = exp_s.parse().unwrap();
    let neg = mant.starts_with('-');
    let mut dig = [0u8; 9];
    let mut nd = 0;
    for c in mant.bytes() {
        if c.is_ascii_digit() {
            dig[nd] = c;
            nd += 1;
        }
    }
    debug_assert_eq!(nd, 9);
    while nd > 1 && dig[nd - 1] == b'0' {
        nd -= 1;
    }
    let digits = std::str::from_utf8(&dig[..nd]).unwrap();
    if neg {
        out.push('-');
    }
    if exp < -4 || exp >= 9 {
        out.push(digits.as_bytes()[0] as char);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let _ = write!(out, "e{:+03}", exp);
    } else if exp >= 0 {
        let int_len = (exp + 1) as usize;
        if digits.len() <= int_len {
            out.push_str(digits);
            for _ in 0..(int_len - digits.len()) {
                out.push('0');
            }
        } else {
            out.push_str(&digits[..int_len]);
            out.push('.');
            out.push_str(&digits[int_len..]);
        }
    } else {
        out.push_str("0.");
        for _ in 0..(-exp - 1) {
            out.push('0');
        }
        out.push_str(digits);
    }
}

fn pf(tok: &str) -> PyResult<f64> {
    // Python float() also accepts underscores / "infinity"; Rust
    // accepts "inf"/"infinity"/"NaN" case-insensitively too.
    // Underscores raise here -> Python fallback.
    tok.parse::<f64>()
        .map_err(|_| PyValueError::new_err(format!("bad float {tok:?}")))
}

fn pi(tok: &str) -> PyResult<i64> {
    tok.parse::<i64>()
        .map_err(|_| PyValueError::new_err(format!("bad int {tok:?}")))
}

/// Text guard: only ASCII space/tab/CR/LF whitespace is split the
/// same way by Python str.split()/splitlines() and Rust; anything
/// else (unicode spaces, \v, \f, \x1c..) falls back to Python.
fn text_guard(s: &str) -> PyResult<()> {
    for c in s.chars() {
        if (c.is_whitespace() && !matches!(c, ' ' | '\t' | '\n' | '\r'))
            || matches!(c, '\u{1c}'..='\u{1f}')
        {
            return err("non-ascii whitespace: python fallback");
        }
    }
    // Lone \r is a Python line boundary but not a Rust one.
    let b = s.as_bytes();
    for i in 0..b.len() {
        if b[i] == b'\r' && (i + 1 >= b.len() || b[i + 1] != b'\n') {
            return err("lone CR: python fallback");
        }
    }
    Ok(())
}


/// Cross product / length with FMA contraction blocked: LLVM may
/// otherwise fuse a*b-c*d into fma, drifting 1-2 ULP from CPython's
/// separate mul/sub (measured wave21). black_box on each product
/// keeps op-for-op identity; cost is negligible scalar work.
fn cross_exact(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    let p = |a: f64, b: f64| std::hint::black_box(a * b);
    [
        std::hint::black_box(p(u[1], v[2]) - p(u[2], v[1])),
        std::hint::black_box(p(u[2], v[0]) - p(u[0], v[2])),
        std::hint::black_box(p(u[0], v[1]) - p(u[1], v[0])),
    ]
}

fn len_exact(n: [f64; 3], compensated: bool) -> f64 {
    // CPython 3.12+ sum() over floats is Neumaier-compensated, not
    // naive left-to-right: math.sqrt(sum(x*x for x in n)) differs by
    // 1 ULP from ((a+b)+c).sqrt() on ~10% of inputs (measured
    // wave21). Mirror the compensated algorithm term for term.
    if !compensated {
        // CPython < 3.12: naive left-to-right sum().
        return (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    }
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    for x in n {
        let v = x * x;
        let t = sum + v;
        if sum.abs() >= v.abs() {
            comp += (sum - t) + v;
        } else {
            comp += (v - t) + sum;
        }
        sum = t;
    }
    (sum + comp).sqrt()
}

fn fan(corners: &[i64], faces: &mut Vec<F3>) {
    if corners.len() >= 3 {
        for i in 1..corners.len() - 1 {
            faces.push((corners[0], corners[i], corners[i + 1]));
        }
    }
}

// ---------------------------------------------------------------- OBJ
/// -> (verts, faces, normals, uvs, colors, groups, mat_names,
///     face_mats, mtllib, source_vertices); normals/uvs/colors are
/// [] when incomplete, exactly like formats._load_obj. Material
/// dicts are built by Python (it owns .mtl file IO); >1 mtllib or
/// mtllib after usemtl raises -> fallback.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn parse_obj(
    data: &Bound<'_, PyBytes>,
) -> PyResult<(
    Vec<V3>,
    Vec<F3>,
    Vec<V3>,
    Vec<V2>,
    Vec<V4>,
    Vec<String>,
    Vec<String>,
    Vec<Option<i64>>,
    Option<String>,
    usize,
)> {
    let raw = data.as_bytes();
    let raw = raw.strip_prefix(b"\xef\xbb\xbf").unwrap_or(raw);
    let text = std::str::from_utf8(raw)
        .map_err(|_| PyValueError::new_err("obj not utf-8: fallback"))?;
    text_guard(text)?;
    let text = text.replace("\\\r\n", " ").replace("\\\n", " ");

    let mut verts: Vec<V3> = Vec::new();
    let mut norms: Vec<V3> = Vec::new();
    let mut uvs: Vec<V2> = Vec::new();
    let mut vert_colors: Vec<V4> = Vec::new();
    let mut groups: Vec<String> = Vec::new();
    let mut mat_names: Vec<String> = Vec::new();
    let mut mat_index: FxMap<String, i64> = FxMap::default();
    let mut current_mat: Option<i64> = None;
    let mut mtllib: Option<String> = None;
    let mut seen_usemtl = false;

    let mut unified: Vec<V3> = Vec::new();
    let mut out_n: Vec<Option<V3>> = Vec::new();
    let mut out_uv: Vec<Option<V2>> = Vec::new();
    let mut out_c: Vec<Option<V4>> = Vec::new();
    let mut vmap: FxMap<(i64, Option<i64>, Option<i64>), i64> = FxMap::default();
    let mut faces: Vec<F3> = Vec::new();
    let mut face_mats: Vec<Option<i64>> = Vec::new();

    let mut rest_buf: Vec<&str> = Vec::with_capacity(16);
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let tag = match parts.next() {
            None => continue,
            Some(t) if t.starts_with('#') => continue,
            Some(t) => t,
        };
        rest_buf.clear();
        rest_buf.extend(parts);
        let rest = &rest_buf;
        match tag {
            "v" => {
                if rest.len() < 3 {
                    return err("short v line");
                }
                let mut xyz = [pf(rest[0])?, pf(rest[1])?, pf(rest[2])?];
                if rest.len() == 4 {
                    let w = pf(rest[3])?;
                    let w = if w == 0.0 { 1.0 } else { w };
                    xyz = [xyz[0] / w, xyz[1] / w, xyz[2] / w];
                }
                verts.push((xyz[0], xyz[1], xyz[2]));
                if rest.len() >= 6 {
                    while vert_colors.len() < verts.len() - 1 {
                        vert_colors.push((1.0, 1.0, 1.0, 1.0));
                    }
                    vert_colors.push((
                        pf(rest[3])?,
                        pf(rest[4])?,
                        pf(rest[5])?,
                        if rest.len() >= 7 { pf(rest[6])? } else { 1.0 },
                    ));
                }
            }
            "vn" => {
                if rest.len() < 3 {
                    return err("short vn line");
                }
                norms.push((pf(rest[0])?, pf(rest[1])?, pf(rest[2])?));
            }
            "vt" => {
                if rest.len() < 2 {
                    return err("short vt line");
                }
                uvs.push((pf(rest[0])?, pf(rest[1])?));
            }
            "o" | "g" if !rest.is_empty() => groups.push(rest.join(" ")),
            "mtllib" if !rest.is_empty() => {
                if mtllib.is_some() || seen_usemtl {
                    return err("mtllib placement: python fallback");
                }
                mtllib = Some(rest.join(" "));
            }
            "usemtl" => {
                seen_usemtl = true;
                if rest.is_empty() {
                    current_mat = None;
                } else {
                    let name = rest.join(" ");
                    let idx = *mat_index.entry(name.clone()).or_insert_with(|| {
                        mat_names.push(name);
                        (mat_names.len() - 1) as i64
                    });
                    current_mat = Some(idx);
                }
            }
            "f" => {
                let resolve = |tok: &str, count: usize| -> PyResult<i64> {
                    let i = pi(tok)?;
                    Ok(if i > 0 { i - 1 } else { count as i64 + i })
                };
                let mut corners: Vec<i64> = Vec::with_capacity(rest.len());
                for tok in rest.iter() {
                    let bits: Vec<&str> = tok.split('/').collect();
                    let v = resolve(bits[0], verts.len())?;
                    if v < 0 || v as usize >= verts.len() {
                        return err("face vertex out of range: fallback");
                    }
                    let t = if bits.len() > 1 && !bits[1].is_empty() {
                        Some(resolve(bits[1], uvs.len())?)
                    } else {
                        None
                    };
                    let n = if bits.len() > 2 && !bits[2].is_empty() {
                        Some(resolve(bits[2], norms.len())?)
                    } else {
                        None
                    };
                    if t.map_or(false, |t| t < 0) || n.map_or(false, |n| n < 0) {
                        return err("negative vt/vn resolved: fallback");
                    }
                    let key = (v, t, n);
                    let idx = *vmap.entry(key).or_insert_with(|| {
                        unified.push(verts[v as usize]);
                        out_n.push(match n {
                            Some(n) if (n as usize) < norms.len() => {
                                Some(norms[n as usize])
                            }
                            _ => None,
                        });
                        out_uv.push(match t {
                            Some(t) if (t as usize) < uvs.len() => {
                                Some(uvs[t as usize])
                            }
                            _ => None,
                        });
                        out_c.push(vert_colors.get(v as usize).copied());
                        (unified.len() - 1) as i64
                    });
                    corners.push(idx);
                }
                let before = faces.len();
                fan(&corners, &mut faces);
                for _ in before..faces.len() {
                    face_mats.push(current_mat);
                }
            }
            _ => {}
        }
    }
    if unified.is_empty() || faces.is_empty() {
        return err("no mesh faces in OBJ");
    }
    let normals = if out_n.iter().all(|x| x.is_some()) {
        out_n.into_iter().map(|x| x.unwrap()).collect()
    } else {
        Vec::new()
    };
    let out_uvs = if out_uv.iter().all(|x| x.is_some()) {
        out_uv.into_iter().map(|x| x.unwrap()).collect()
    } else {
        Vec::new()
    };
    let colors = if !out_c.is_empty() && out_c.iter().all(|x| x.is_some()) {
        out_c.into_iter().map(|x| x.unwrap()).collect()
    } else {
        Vec::new()
    };
    Ok((
        unified,
        faces,
        normals,
        out_uvs,
        colors,
        groups,
        mat_names,
        face_mats,
        mtllib,
        verts.len(),
    ))
}

/// OBJ body (v/vt/vn/f + usemtl) byte-identical to _save_obj's lines
/// after the header. Empty normals/uvs/colors = absent; empty
/// face_mats = no materials. mat_names pre-resolved by Python.
#[pyfunction]
fn pack_obj(
    py: Python<'_>,
    vertices: Vec<V3>,
    normals: Vec<V3>,
    uvs: Vec<V2>,
    colors: Vec<V4>,
    faces: Vec<F3>,
    face_mats: Vec<Option<i64>>,
    mat_names: Vec<String>,
) -> PyResult<Bound<'_, PyBytes>> {
    let has_uv = uvs.len() == vertices.len();
    let has_n = normals.len() == vertices.len();
    let has_c = colors.len() == vertices.len();
    let has_mats = !face_mats.is_empty();
    if has_mats && face_mats.len() != faces.len() {
        return err("face_mats length mismatch");
    }
    let mut s = String::with_capacity(vertices.len() * 40 + faces.len() * 24);
    for (i, (x, y, z)) in vertices.iter().enumerate() {
        s.push_str("v ");
        fmt_g9(&mut s, *x);
        s.push(' ');
        fmt_g9(&mut s, *y);
        s.push(' ');
        fmt_g9(&mut s, *z);
        if has_c {
            let (r, g, b, _) = colors[i];
            for c in [r, g, b] {
                s.push(' ');
                fmt_g9(&mut s, c);
            }
        }
        s.push('\n');
    }
    // Python writes all uvs/normals lines even when counts mismatch
    // (has_uv/has_n only gate face tokens); mirror that.
    for (u, v) in &uvs {
        s.push_str("vt ");
        fmt_g9(&mut s, *u);
        s.push(' ');
        fmt_g9(&mut s, *v);
        s.push('\n');
    }
    for (x, y, z) in &normals {
        s.push_str("vn ");
        fmt_g9(&mut s, *x);
        s.push(' ');
        fmt_g9(&mut s, *y);
        s.push(' ');
        fmt_g9(&mut s, *z);
        s.push('\n');
    }
    let mut current: Option<Option<i64>> = None; // sentinel
    for (fi, (a, b, c)) in faces.iter().enumerate() {
        if has_mats && current != Some(face_mats[fi]) {
            current = Some(face_mats[fi]);
            match face_mats[fi] {
                Some(m) => {
                    let name = mat_names
                        .get(m as usize)
                        .ok_or_else(|| PyValueError::new_err("mat idx"))?;
                    let _ = write!(s, "usemtl {name}\n");
                }
                None => s.push_str("usemtl\n"),
            }
        }
        s.push('f');
        for i in [a, b, c] {
            let _ = write!(s, " {}", i + 1);
            if has_uv && has_n {
                let _ = write!(s, "/{}/{}", i + 1, i + 1);
            } else if has_uv {
                let _ = write!(s, "/{}", i + 1);
            } else if has_n {
                let _ = write!(s, "//{}", i + 1);
            }
        }
        s.push('\n');
    }
    Ok(PyBytes::new(py, s.as_bytes()))
}

// ---------------------------------------------------------------- PLY
#[derive(Clone)]
enum Prop {
    Scalar(String, String),        // type, name
    List(String, String, String),  // count type, item type, name
}

fn ply_type_size(t: &str) -> Option<usize> {
    Some(match t {
        "char" | "uchar" | "int8" | "uint8" => 1,
        "short" | "ushort" | "int16" | "uint16" => 2,
        "int" | "uint" | "float" | "int32" | "uint32" | "float32" => 4,
        "double" | "float64" => 8,
        _ => return None,
    })
}

fn ply_read(body: &[u8], off: usize, t: &str, little: bool) -> PyResult<f64> {
    let n = ply_type_size(t).ok_or_else(|| PyValueError::new_err("ply type"))?;
    let b = body
        .get(off..off + n)
        .ok_or_else(|| PyValueError::new_err("ply truncated"))?;
    let v = match t {
        "char" | "int8" => (b[0] as i8) as f64,
        "uchar" | "uint8" => b[0] as f64,
        "short" | "int16" => {
            let x = if little {
                i16::from_le_bytes([b[0], b[1]])
            } else {
                i16::from_be_bytes([b[0], b[1]])
            };
            x as f64
        }
        "ushort" | "uint16" => {
            let x = if little {
                u16::from_le_bytes([b[0], b[1]])
            } else {
                u16::from_be_bytes([b[0], b[1]])
            };
            x as f64
        }
        "int" | "int32" => {
            let x = if little {
                i32::from_le_bytes(b.try_into().unwrap())
            } else {
                i32::from_be_bytes(b.try_into().unwrap())
            };
            x as f64
        }
        "uint" | "uint32" => {
            let x = if little {
                u32::from_le_bytes(b.try_into().unwrap())
            } else {
                u32::from_be_bytes(b.try_into().unwrap())
            };
            x as f64
        }
        "float" | "float32" => {
            let x = if little {
                f32::from_le_bytes(b.try_into().unwrap())
            } else {
                f32::from_be_bytes(b.try_into().unwrap())
            };
            x as f64
        }
        "double" | "float64" => {
            if little {
                f64::from_le_bytes(b.try_into().unwrap())
            } else {
                f64::from_be_bytes(b.try_into().unwrap())
            }
        }
        _ => return err("ply type"),
    };
    Ok(v)
}

/// -> (verts, faces, normals, uvs, colors, ply_format), mirroring
/// _load_ply including its quirks (last prop wins, u/s + v/t,
/// colour scale by max>1, fan faces, other elements consumed).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn parse_ply(
    data: &Bound<'_, PyBytes>,
) -> PyResult<(Vec<V3>, Vec<F3>, Vec<V3>, Vec<V2>, Vec<V4>, String)> {
    let data = data.as_bytes();
    let header_end = data
        .windows(10)
        .position(|w| w == b"end_header")
        .ok_or_else(|| PyValueError::new_err("bad PLY header"))?;
    let nl = data[header_end..]
        .iter()
        .position(|&c| c == b'\n')
        .map(|i| header_end + i)
        .ok_or_else(|| PyValueError::new_err("bad PLY header"))?;
    let header = String::from_utf8_lossy(&data[..header_end]).into_owned();
    let body = &data[nl + 1..];
    let mut fmt = "ascii".to_string();
    let mut elements: Vec<(String, usize, Vec<Prop>)> = Vec::new();
    for line in header.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.is_empty() {
            continue;
        }
        match p[0] {
            "format" => {
                fmt = p.get(1).ok_or_else(|| PyValueError::new_err("ply fmt"))?.to_string()
            }
            "element" => {
                let count: usize = p
                    .get(2)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| PyValueError::new_err("ply element"))?;
                elements.push((
                    p.get(1).ok_or_else(|| PyValueError::new_err("ply el"))?.to_string(),
                    count,
                    Vec::new(),
                ));
            }
            "property" => {
                if let Some(cur) = elements.last_mut() {
                    if p.get(1) == Some(&"list") {
                        if p.len() < 5 {
                            return err("ply list prop");
                        }
                        cur.2.push(Prop::List(
                            p[2].into(),
                            p[3].into(),
                            p[4].into(),
                        ));
                    } else {
                        if p.len() < 3 {
                            return err("ply prop");
                        }
                        cur.2.push(Prop::Scalar(p[1].into(), p[2].into()));
                    }
                }
            }
            _ => {}
        }
    }
    let little = fmt.contains("little");
    let ascii = fmt == "ascii";
    // ASCII body: Python decodes ascii/replace; non-ascii bytes in
    // numbers fail there and here (fallback). Guard whitespace set.
    let mut text_lines: Vec<&str> = Vec::new();
    let text_holder;
    if ascii {
        text_holder = String::from_utf8_lossy(body).into_owned();
        text_guard(&text_holder)?;
        text_lines = text_holder.lines().collect();
    }
    let mut line_idx = 0usize;
    let mut offset = 0usize;
    let (mut verts, mut norms, mut uvs, mut faces, mut colors) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // Row slots instead of a HashMap per row (that dominated PLY
    // load). Scalar slots: x y z nx ny nz u s v t red green blue
    // alpha; list slots: vertex_indices, vertex_index. Last wins,
    // exactly like Python's row dict.
    fn scalar_slot(pname: &str) -> Option<usize> {
        Some(match pname {
            "x" => 0, "y" => 1, "z" => 2, "nx" => 3, "ny" => 4,
            "nz" => 5, "u" => 6, "s" => 7, "v" => 8, "t" => 9,
            "red" => 10, "green" => 11, "blue" => 12, "alpha" => 13,
            _ => return None,
        })
    }
    let mut list_bufs: [Vec<i64>; 2] = [Vec::new(), Vec::new()];
    for (name, count, props) in &elements {
        for _ in 0..*count {
            let mut scalars: [Option<f64>; 14] = [None; 14];
            let mut lists_present = [false; 2];
            for b in list_bufs.iter_mut() {
                b.clear();
            }
            if ascii {
                let line = loop {
                    let l = text_lines
                        .get(line_idx)
                        .ok_or_else(|| PyValueError::new_err("ply eof"))?;
                    line_idx += 1;
                    if !l.trim().is_empty() {
                        break *l;
                    }
                };
                let toks: Vec<&str> = line.split_whitespace().collect();
                let mut ti = 0usize;
                for prop in props {
                    match prop {
                        Prop::List(_, _, pname) => {
                            let n: i64 = toks
                                .get(ti)
                                .ok_or_else(|| PyValueError::new_err("ply tok"))
                                .and_then(|t| pi(t))?;
                            ti += 1;
                            if n < 0 {
                                return err("ply negative list");
                            }
                            let mut vals = Vec::with_capacity(n as usize);
                            for k in 0..n as usize {
                                let t = toks
                                    .get(ti + k)
                                    .ok_or_else(|| PyValueError::new_err("ply tok"))?;
                                vals.push(pf(t)? as i64); // int(float(t))
                            }
                            ti += n as usize;
                            if name == "face" {
                                let slot = match pname.as_str() {
                                    "vertex_indices" => Some(0),
                                    "vertex_index" => Some(1),
                                    _ => None,
                                };
                                if let Some(slot) = slot {
                                    list_bufs[slot] = vals;
                                    lists_present[slot] = true;
                                }
                            }
                        }
                        Prop::Scalar(_, pname) => {
                            let t = toks
                                .get(ti)
                                .ok_or_else(|| PyValueError::new_err("ply tok"))?;
                            let v = pf(t)?;
                            if let Some(slot) = scalar_slot(pname) {
                                scalars[slot] = Some(v);
                            }
                            ti += 1;
                        }
                    }
                }
            } else {
                for prop in props {
                    match prop {
                        Prop::List(ct, it, pname) => {
                            if matches!(ct.as_str(), "float" | "double" | "float32" | "float64") {
                                return err("ply float list count: fallback");
                            }
                            let n = ply_read(body, offset, ct, little)? as i64;
                            offset += ply_type_size(ct).unwrap();
                            if n < 0 {
                                return err("ply negative list");
                            }
                            let isz = ply_type_size(it)
                                .ok_or_else(|| PyValueError::new_err("ply type"))?;
                            let mut vals = Vec::with_capacity(n as usize);
                            for k in 0..n as usize {
                                vals.push(
                                    ply_read(body, offset + k * isz, it, little)?
                                        as i64,
                                );
                            }
                            offset += isz * n as usize;
                            if name == "face" {
                                let slot = match pname.as_str() {
                                    "vertex_indices" => Some(0),
                                    "vertex_index" => Some(1),
                                    _ => None,
                                };
                                if let Some(slot) = slot {
                                    list_bufs[slot] = vals;
                                    lists_present[slot] = true;
                                }
                            }
                        }
                        Prop::Scalar(t, pname) => {
                            let v = ply_read(body, offset, t, little)?;
                            if let Some(slot) = scalar_slot(pname) {
                                scalars[slot] = Some(v);
                            }
                            offset += ply_type_size(t).unwrap();
                        }
                    }
                }
            }
            if name == "vertex" {
                let g = |slot: usize| -> PyResult<f64> {
                    scalars[slot]
                        .ok_or_else(|| PyValueError::new_err("ply xyz"))
                };
                verts.push((g(0)?, g(1)?, g(2)?));
                if scalars[3].is_some() {
                    norms.push((g(3)?, g(4)?, g(5)?));
                }
                let u = scalars[6].or(scalars[7]);
                let v = scalars[8].or(scalars[9]);
                if let Some(u) = u {
                    // Python: uv=(u, v-or-None); appended when u present,
                    // v may be None -> Model uvs contain None. Fall back
                    // for that shape instead of inventing a value.
                    let v = v.ok_or_else(|| {
                        PyValueError::new_err("ply uv missing v: fallback")
                    })?;
                    uvs.push((u, v));
                }
                let rgb = [scalars[10], scalars[11], scalars[12]];
                if let [Some(r), Some(gc), Some(b)] = rgb {
                    let scale = if r.max(gc).max(b) > 1.0 {
                        1.0 / 255.0
                    } else {
                        1.0
                    };
                    let alpha = scalars[13]
                        .unwrap_or(if scale < 1.0 { 255.0 } else { 1.0 });
                    colors.push((r * scale, gc * scale, b * scale, alpha * scale));
                }
            } else if name == "face" {
                let slot = if lists_present[0] && !list_bufs[0].is_empty() {
                    0
                } else if lists_present[1] {
                    1
                } else {
                    0
                };
                if lists_present[slot] {
                    fan(&list_bufs[slot], &mut faces);
                }
            }
        }
    }
    if verts.is_empty() || faces.is_empty() {
        return err("no mesh in PLY");
    }
    let nv = verts.len();
    Ok((
        verts,
        faces,
        if norms.len() == nv { norms } else { Vec::new() },
        if uvs.len() == nv { uvs } else { Vec::new() },
        if colors.len() == nv { colors } else { Vec::new() },
        fmt,
    ))
}

/// PLY body (after header) byte-identical to _save_ply.
#[pyfunction]
fn pack_ply(
    py: Python<'_>,
    vertices: Vec<V3>,
    normals: Vec<V3>,
    uvs: Vec<V2>,
    faces: Vec<F3>,
    binary: bool,
) -> PyResult<Bound<'_, PyBytes>> {
    let has_n = normals.len() == vertices.len();
    let has_uv = uvs.len() == vertices.len();
    if binary {
        let stride = 3 + if has_n { 3 } else { 0 } + if has_uv { 2 } else { 0 };
        let mut out = Vec::with_capacity(vertices.len() * stride * 4 + faces.len() * 13);
        for (i, v) in vertices.iter().enumerate() {
            let mut vals = [v.0, v.1, v.2, 0.0, 0.0, 0.0, 0.0, 0.0];
            let mut n = 3;
            if has_n {
                vals[n..n + 3].copy_from_slice(&[normals[i].0, normals[i].1, normals[i].2]);
                n += 3;
            }
            if has_uv {
                vals[n..n + 2].copy_from_slice(&[uvs[i].0, uvs[i].1]);
                n += 2;
            }
            for x in &vals[..n] {
                out.extend_from_slice(&(*x as f32).to_le_bytes());
            }
        }
        for (a, b, c) in &faces {
            out.push(3u8);
            for i in [a, b, c] {
                let v = i32::try_from(*i)
                    .map_err(|_| PyValueError::new_err("ply face range"))?;
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(PyBytes::new(py, &out))
    } else {
        let mut s = String::with_capacity(vertices.len() * 40 + faces.len() * 16);
        for (i, v) in vertices.iter().enumerate() {
            let mut first = true;
            let mut push = |s: &mut String, x: f64| {
                if !first {
                    s.push(' ');
                }
                first = false;
                fmt_g9(s, x);
            };
            push(&mut s, v.0);
            push(&mut s, v.1);
            push(&mut s, v.2);
            if has_n {
                push(&mut s, normals[i].0);
                push(&mut s, normals[i].1);
                push(&mut s, normals[i].2);
            }
            if has_uv {
                push(&mut s, uvs[i].0);
                push(&mut s, uvs[i].1);
            }
            s.push('\n');
        }
        for (a, b, c) in &faces {
            let _ = write!(s, "3 {a} {b} {c}\n");
        }
        Ok(PyBytes::new(py, s.as_bytes()))
    }
}

// ---------------------------------------------------------------- OFF
/// -> (verts, faces, normals, uvs, kind) mirroring _load_off.
#[pyfunction]
fn parse_off(
    data: &Bound<'_, PyBytes>,
) -> PyResult<(Vec<V3>, Vec<F3>, Vec<V3>, Vec<V2>, String)> {
    let text = std::str::from_utf8(data.as_bytes())
        .map_err(|_| PyValueError::new_err("off not utf-8: fallback"))?;
    text_guard(text)?;
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    if lines.is_empty() {
        return err("bad OFF header");
    }
    let header: Vec<&str> = lines[0].split_whitespace().collect();
    let kind = header[0].to_uppercase();
    if !matches!(kind.as_str(), "OFF" | "NOFF" | "STOFF" | "CNOFF" | "COFF") {
        return err("bad OFF header");
    }
    let mut rest: Vec<&str> = header[1..].to_vec();
    if lines.len() > 1 {
        rest.extend(lines[1].split_whitespace());
    }
    if rest.len() < 2 {
        return err("off counts");
    }
    let nv: usize = rest[0].parse().map_err(|_| PyValueError::new_err("off nv"))?;
    let nf: usize = rest[1].parse().map_err(|_| PyValueError::new_err("off nf"))?;
    let first = if header.len() > 1 { 1 } else { 2 };
    let width = match kind.as_str() {
        "OFF" => 3,
        "COFF" | "NOFF" => 6,
        "STOFF" => 5,
        _ => 9,
    };
    let (mut verts, mut norms, mut uvs, mut faces) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..nv {
        let line = lines
            .get(first + i)
            .ok_or_else(|| PyValueError::new_err("off eof"))?;
        let mut vals = [0.0f64; 9];
        let mut nv_vals = 0usize;
        for tok in line.split_whitespace().take(width) {
            vals[nv_vals] = pf(tok)?;
            nv_vals += 1;
        }
        let vals = &vals[..nv_vals];
        if vals.len() < 3 {
            return err("off vertex short");
        }
        verts.push((vals[0], vals[1], vals[2]));
        if kind == "NOFF" || kind == "CNOFF" {
            if vals.len() < 6 {
                return err("off normal short");
            }
            norms.push((vals[3], vals[4], vals[5]));
        } else if kind == "STOFF" {
            if vals.len() < 5 {
                return err("off uv short");
            }
            uvs.push((vals[3], vals[4]));
        }
    }
    for i in 0..nf {
        let line = lines
            .get(first + nv + i)
            .ok_or_else(|| PyValueError::new_err("off eof"))?;
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.is_empty() {
            return err("off face");
        }
        let k = pi(p[0])?;
        if k < 0 || p.len() < 1 + k as usize {
            return err("off face short");
        }
        let idx: Vec<i64> = p[1..1 + k as usize]
            .iter()
            .map(|t| pi(t))
            .collect::<PyResult<_>>()?;
        fan(&idx, &mut faces);
    }
    let nv2 = verts.len();
    Ok((
        verts,
        faces,
        if norms.len() == nv2 { norms } else { Vec::new() },
        if uvs.len() == nv2 { uvs } else { Vec::new() },
        kind,
    ))
}

/// OFF body lines after the 2 header lines, byte-identical.
#[pyfunction]
fn pack_off(
    py: Python<'_>,
    vertices: Vec<V3>,
    normals: Vec<V3>,
    uvs: Vec<V2>,
    faces: Vec<F3>,
    kind: String,
) -> PyResult<Bound<'_, PyBytes>> {
    let mut s = String::with_capacity(vertices.len() * 48 + faces.len() * 16);
    for (i, v) in vertices.iter().enumerate() {
        fmt_g9(&mut s, v.0);
        s.push(' ');
        fmt_g9(&mut s, v.1);
        s.push(' ');
        fmt_g9(&mut s, v.2);
        if kind == "NOFF" {
            for c in [normals[i].0, normals[i].1, normals[i].2] {
                s.push(' ');
                fmt_g9(&mut s, c);
            }
        } else if kind == "STOFF" {
            for c in [uvs[i].0, uvs[i].1] {
                s.push(' ');
                fmt_g9(&mut s, c);
            }
        }
        s.push('\n');
    }
    for (a, b, c) in &faces {
        let _ = write!(s, "3 {a} {b} {c}\n");
    }
    Ok(PyBytes::new(py, s.as_bytes()))
}

// ------------------------------------------------------------ ascii STL
#[pyfunction]
fn parse_ascii_stl(data: &Bound<'_, PyBytes>) -> PyResult<(Vec<V3>, Vec<F3>)> {
    let text = std::str::from_utf8(data.as_bytes())
        .map_err(|_| PyValueError::new_err("stl not utf-8: fallback"))?;
    text_guard(text)?;
    let (mut verts, mut faces) = (Vec::new(), Vec::new());
    let mut tri: Vec<V3> = Vec::with_capacity(3);
    for line in text.lines() {
        let mut p = line.split_whitespace();
        let first = p.next();
        if first == Some("vertex") {
            let (a, b, c, extra) = (p.next(), p.next(), p.next(), p.next());
            if let (Some(a), Some(b), Some(c), None) = (a, b, c, extra) {
                tri.push((pf(a)?, pf(b)?, pf(c)?));
                if tri.len() == 3 {
                    let base = verts.len() as i64;
                    verts.extend(tri.drain(..));
                    faces.push((base, base + 1, base + 2));
                }
            }
        }
    }
    Ok((verts, faces))
}

fn face_normal(vertices: &[V3], face: F3, compensated: bool) -> PyResult<V3> {
    let get = |i: i64| -> PyResult<V3> {
        if i < 0 {
            return err("negative index: fallback");
        }
        vertices
            .get(i as usize)
            .copied()
            .ok_or_else(|| PyValueError::new_err("index range"))
    };
    let (a, b, c) = (get(face.0)?, get(face.1)?, get(face.2)?);
    let u = [b.0 - a.0, b.1 - a.1, b.2 - a.2];
    let v = [c.0 - a.0, c.1 - a.1, c.2 - a.2];
    let cn = cross_exact(u, v);
    let n = (cn[0], cn[1], cn[2]);
    let ln = len_exact(cn, compensated);
    let ln = if ln == 0.0 { 1.0 } else { ln };
    Ok((n.0 / ln, n.1 / ln, n.2 / ln))
}

/// Whole ascii STL file, byte-identical to _save_stl(binary=False).
#[pyfunction]
fn pack_ascii_stl(
    py: Python<'_>,
    vertices: Vec<V3>,
    faces: Vec<F3>,
    name: String,
    compensated: bool,
) -> PyResult<Bound<'_, PyBytes>> {
    let mut s = String::with_capacity(faces.len() * 160);
    let _ = write!(s, "solid {name}\n");
    for face in &faces {
        let n = face_normal(&vertices, *face, compensated)?;
        s.push_str(" facet normal ");
        fmt_g9(&mut s, n.0);
        s.push(' ');
        fmt_g9(&mut s, n.1);
        s.push(' ');
        fmt_g9(&mut s, n.2);
        s.push_str("\n  outer loop\n");
        for i in [face.0, face.1, face.2] {
            let v = vertices[i as usize];
            s.push_str("   vertex ");
            fmt_g9(&mut s, v.0);
            s.push(' ');
            fmt_g9(&mut s, v.1);
            s.push(' ');
            fmt_g9(&mut s, v.2);
            s.push('\n');
        }
        s.push_str("  endloop\n endfacet\n");
    }
    let _ = write!(s, "endsolid {name}\n");
    Ok(PyBytes::new(py, s.as_bytes()))
}

// ------------------------------------------------------- packing / math
/// Area-weighted per-vertex normals, op-order identical to
/// Model.computed_normals.
#[pyfunction]
fn computed_normals(vertices: Vec<V3>, faces: Vec<F3>, compensated: bool) -> PyResult<Vec<V3>> {
    let mut acc = vec![[0.0f64; 3]; vertices.len()];
    for &(a, b, c) in &faces {
        let get = |i: i64| -> PyResult<V3> {
            if i < 0 {
                return err("negative index: fallback");
            }
            vertices
                .get(i as usize)
                .copied()
                .ok_or_else(|| PyValueError::new_err("index range"))
        };
        let (pa, pb, pc) = (get(a)?, get(b)?, get(c)?);
        let u = [pb.0 - pa.0, pb.1 - pa.1, pb.2 - pa.2];
        let v = [pc.0 - pa.0, pc.1 - pa.1, pc.2 - pa.2];
        let n = cross_exact(u, v);
        for idx in [a, b, c] {
            for i in 0..3 {
                acc[idx as usize][i] += n[i];
            }
        }
    }
    Ok(acc
        .into_iter()
        .map(|n| {
            let ln = len_exact(n, compensated);
            let ln = if ln == 0.0 { 1.0 } else { ln };
            (n[0] / ln, n[1] / ln, n[2] / ln)
        })
        .collect())
}

/// Expanded-triangle f32 buffers for Model.to_ashen_mesh:
/// (pos_bytes, nor_bytes, uv_bytes|None), little-endian f32,
/// exactly np.asarray(list_of_tuples, dtype="f4").tobytes().
#[pyfunction]
#[allow(clippy::type_complexity)]
fn pack_expanded<'py>(
    py: Python<'py>,
    vertices: Vec<V3>,
    normals: Vec<V3>,
    uvs: Option<Vec<V2>>,
    faces: Vec<F3>,
) -> PyResult<(
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Option<Bound<'py, PyBytes>>,
)> {
    if normals.len() != vertices.len() {
        return err("normals length");
    }
    if let Some(u) = &uvs {
        if u.len() != vertices.len() {
            return err("uvs length");
        }
    }
    let mut pos = Vec::with_capacity(faces.len() * 36);
    let mut nor = Vec::with_capacity(faces.len() * 36);
    let mut uv = Vec::with_capacity(faces.len() * 24);
    for &(a, b, c) in &faces {
        for i in [a, b, c] {
            if i < 0 || i as usize >= vertices.len() {
                return err("index range: fallback");
            }
            let i = i as usize;
            for x in [vertices[i].0, vertices[i].1, vertices[i].2] {
                pos.extend_from_slice(&(x as f32).to_le_bytes());
            }
            for x in [normals[i].0, normals[i].1, normals[i].2] {
                nor.extend_from_slice(&(x as f32).to_le_bytes());
            }
            if let Some(u) = &uvs {
                for x in [u[i].0, u[i].1] {
                    uv.extend_from_slice(&(x as f32).to_le_bytes());
                }
            }
        }
    }
    Ok((
        PyBytes::new(py, &pos),
        PyBytes::new(py, &nor),
        uvs.map(|_| PyBytes::new(py, &uv)),
    ))
}

/// instancing._morton_order over f64 centres bytes (n*3 LE) ->
/// int64 order bytes. Same quantisation, bit spread and stable sort.
#[pyfunction]
fn morton_order<'py>(
    py: Python<'py>,
    centres: &Bound<'py, PyBytes>,
) -> PyResult<Bound<'py, PyBytes>> {
    let b = centres.as_bytes();
    if b.len() % 24 != 0 {
        return err("centres bytes not n*3 f64");
    }
    let n = b.len() / 24;
    let mut c = Vec::with_capacity(n);
    for i in 0..n {
        let mut p = [0.0f64; 3];
        for k in 0..3 {
            p[k] = f64::from_le_bytes(
                b[i * 24 + k * 8..i * 24 + k * 8 + 8].try_into().unwrap(),
            );
        }
        c.push(p);
    }
    let mut order: Vec<i64> = (0..n as i64).collect();
    if n == 0 {
        return Ok(PyBytes::new(py, &[]));
    }
    if c.iter().flatten().any(|x| !x.is_finite()) {
        return err("non-finite centre: fallback");
    }
    let mut low = c[0];
    let mut high = c[0];
    for p in &c {
        for k in 0..3 {
            if p[k] < low[k] {
                low[k] = p[k];
            }
            if p[k] > high[k] {
                high[k] = p[k];
            }
        }
    }
    let span = [
        (high[0] - low[0]).max(1e-9),
        (high[1] - low[1]).max(1e-9),
        (high[2] - low[2]).max(1e-9),
    ];
    fn spread(mut v: i64) -> i64 {
        v = (v | (v << 16)) & 0x030000FF;
        v = (v | (v << 8)) & 0x0300F00F;
        v = (v | (v << 4)) & 0x030C30C3;
        v = (v | (v << 2)) & 0x09249249;
        v
    }
    let codes: Vec<i64> = c
        .iter()
        .map(|p| {
            let q = [
                (((p[0] - low[0]) / span[0] * 1023.0) as i64).min(1023),
                (((p[1] - low[1]) / span[1] * 1023.0) as i64).min(1023),
                (((p[2] - low[2]) / span[2] * 1023.0) as i64).min(1023),
            ];
            spread(q[0]) | (spread(q[1]) << 1) | (spread(q[2]) << 2)
        })
        .collect();
    order.sort_by_key(|&i| codes[i as usize]); // stable, like argsort kind="stable"
    let mut out = Vec::with_capacity(n * 8);
    for i in order {
        out.extend_from_slice(&i.to_le_bytes());
    }
    Ok(PyBytes::new(py, &out))
}

/// Exposed for tests: Python format(x, ".9g") for a list of floats.
#[pyfunction]
fn fmt_g9_list(xs: Vec<f64>) -> Vec<String> {
    xs.iter()
        .map(|&x| {
            let mut s = String::new();
            fmt_g9(&mut s, x);
            s
        })
        .collect()
}

#[pymodule]
fn _wave21_rust_hot(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(parse_obj, m)?)?;
    m.add_function(wrap_pyfunction!(pack_obj, m)?)?;
    m.add_function(wrap_pyfunction!(parse_ply, m)?)?;
    m.add_function(wrap_pyfunction!(pack_ply, m)?)?;
    m.add_function(wrap_pyfunction!(parse_off, m)?)?;
    m.add_function(wrap_pyfunction!(pack_off, m)?)?;
    m.add_function(wrap_pyfunction!(parse_ascii_stl, m)?)?;
    m.add_function(wrap_pyfunction!(pack_ascii_stl, m)?)?;
    m.add_function(wrap_pyfunction!(computed_normals, m)?)?;
    m.add_function(wrap_pyfunction!(pack_expanded, m)?)?;
    m.add_function(wrap_pyfunction!(morton_order, m)?)?;
    m.add_function(wrap_pyfunction!(fmt_g9_list, m)?)?;
    let _ = PyList::empty(m.py());
    Ok(())
}
