//! Geometry packing kernel. Zero dependencies, exact-size allocation.
//!
//! Contract mirrors `ashen_easy.benchmark.naive_geometry/fast_geometry`:
//!   pos    = positions @ transform.T + position      (float64 math)
//!   normal = normalize(normals @ inv(transform))     (inverse-transpose)
//!   vertex = [pos3, normal3, attrs7] cast to f32, attrs =
//!            [linear_rgb3, roughness, metallic, grain, reflection]
//!   casters = pos3 (f32) for instances with casts_shadow
//! Empty scene -> empty vecs (Python layer maps empty -> None,None).

use std::fmt;

pub const VERTEX_FLOATS: usize = 13;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackError {
    BadLength(&'static str),
    SingularTransform,
}
impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadLength(what) => write!(f, "bad length: {what}"),
            Self::SingularTransform => write!(f, "singular instance transform"),
        }
    }
}
impl std::error::Error for PackError {}

/// One instance: flat xyz f64 buffers + row-major 3x3 transform.
pub struct Instance<'a> {
    pub positions: &'a [f64],
    pub normals: &'a [f64],
    pub transform: [f64; 9],
    pub position: [f64; 3],
    pub attrs: [f64; 7],
    pub casts_shadow: bool,
}

/// Analytic 3x3 inverse (adjugate), same math as benchmark.py::_inv3.
pub fn inv3(m: &[f64; 9]) -> Result<[f64; 9], PackError> {
    let (a, b, c, d, e, f, g, h, i) = (m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]);
    let (ca, cb, cc) = (e * i - f * h, f * g - d * i, d * h - e * g);
    let det = a * ca + b * cb + c * cc;
    if det == 0.0 || !det.is_finite() {
        return Err(PackError::SingularTransform);
    }
    let s = 1.0 / det;
    Ok([
        ca * s, (c * h - b * i) * s, (b * f - c * e) * s,
        cb * s, (a * i - c * g) * s, (c * d - a * f) * s,
        cc * s, (b * g - a * h) * s, (a * e - b * d) * s,
    ])
}

/// Append one instance to preallocated outputs. No allocation.
pub fn pack_instance(
    inst: &Instance<'_>,
    vertices: &mut Vec<f32>,
    casters: &mut Vec<f32>,
) -> Result<(), PackError> {
    if inst.positions.len() % 3 != 0 || inst.positions.len() != inst.normals.len() {
        return Err(PackError::BadLength("positions/normals must be equal xyz triples"));
    }
    let inv = inv3(&inst.transform)?;
    let t = &inst.transform;
    for v in 0..inst.positions.len() / 3 {
        let p = &inst.positions[v * 3..v * 3 + 3];
        let n = &inst.normals[v * 3..v * 3 + 3];
        // pos = T * p + position
        let pos = [
            t[0] * p[0] + t[1] * p[1] + t[2] * p[2] + inst.position[0],
            t[3] * p[0] + t[4] * p[1] + t[5] * p[2] + inst.position[1],
            t[6] * p[0] + t[7] * p[1] + t[8] * p[2] + inst.position[2],
        ];
        // normal = normalize(inv(T)^T * n)  ==  n @ inv(T)
        let mut nor = [
            inv[0] * n[0] + inv[3] * n[1] + inv[6] * n[2],
            inv[1] * n[0] + inv[4] * n[1] + inv[7] * n[2],
            inv[2] * n[0] + inv[5] * n[1] + inv[8] * n[2],
        ];
        let len = (nor[0] * nor[0] + nor[1] * nor[1] + nor[2] * nor[2]).sqrt();
        if len > 0.0 && len.is_finite() {
            nor = [nor[0] / len, nor[1] / len, nor[2] / len];
        } else {
            nor = [0.0; 3]; // degenerate normal: 0, not NaN (documented divergence)
        }
        vertices.extend(pos.iter().chain(&nor).chain(&inst.attrs).map(|x| *x as f32));
        if inst.casts_shadow {
            casters.extend(pos.iter().map(|x| *x as f32));
        }
    }
    Ok(())
}

/// Pack a whole scene with exactly one allocation per output buffer.
pub fn pack_scene(instances: &[Instance<'_>]) -> Result<(Vec<f32>, Vec<f32>), PackError> {
    let total: usize = instances.iter().map(|i| i.positions.len() / 3).sum();
    let cast: usize = instances
        .iter()
        .filter(|i| i.casts_shadow)
        .map(|i| i.positions.len() / 3)
        .sum();
    let mut vertices = Vec::with_capacity(total * VERTEX_FLOATS);
    let mut casters = Vec::with_capacity(cast * 3);
    for inst in instances {
        pack_instance(inst, &mut vertices, &mut casters)?;
    }
    Ok((vertices, casters))
}

/// Axis-aligned bounds of flat xyz positions. None if empty/bad length.
pub fn bounds(positions: &[f64]) -> Option<([f64; 3], [f64; 3])> {
    if positions.is_empty() || positions.len() % 3 != 0 {
        return None;
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in positions.chunks_exact(3) {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    Some((lo, hi))
}
