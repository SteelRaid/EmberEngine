//! Rust hot paths mirroring the Python/main upload+pack code, byte/layout exact:
//! - `renderer._geometry`: Nx15 f32 chunk (pos3, normal3, attrs7 broadcast, uv2),
//!   incl. world transform `pos @ T.T + p`, `normals @ inv(T)` renormalised;
//!   Nx30 chunk (pos3, normal3, attrs7, uv2, pbr15) for the current core
//!   render path, plus optional shadow-caster positions and centroid.
//! - `geometry._expanded/triangles`: indexed -> expanded corners + flat normals.
//! - `instancing._pack_instances`: Nx20 f32 rows, centres f64, radii f64
//!   (radius = local_radius * largest singular value, via Jacobi eigen of A^T A).
//! - `formats.py`: glTF/GLB binary blob and binary STL (struct.pack loops there),
//!   plus binary-STL and OBJ v/f parsing.
//! No dependencies. C ABI at the bottom is what `../rust_pack.py` calls via ctypes
//! on NumPy buffers (zero copy in, preallocated out). All functions are pure.

pub const VERTEX_FLOATS: usize = 15;
pub const VERTEX30_FLOATS: usize = 30;
pub const INSTANCE_FLOATS: usize = 20;

#[derive(Debug, PartialEq)]
pub enum PackError { BadLength, Degenerate, Singular, BadIndex, BadData }

// ---------- small 3x3 helpers (row-major, f64 for instance math) ----------
pub fn det3(m: &[f64; 9]) -> f64 {
    m[0]*(m[4]*m[8]-m[5]*m[7]) - m[1]*(m[3]*m[8]-m[5]*m[6]) + m[2]*(m[3]*m[7]-m[4]*m[6])
}
pub fn inv3(m: &[f64; 9]) -> Option<[f64; 9]> {
    let d = det3(m); if d == 0.0 || !d.is_finite() { return None; }
    let s = 1.0 / d;
    Some([
        (m[4]*m[8]-m[5]*m[7])*s, (m[2]*m[7]-m[1]*m[8])*s, (m[1]*m[5]-m[2]*m[4])*s,
        (m[5]*m[6]-m[3]*m[8])*s, (m[0]*m[8]-m[2]*m[6])*s, (m[2]*m[3]-m[0]*m[5])*s,
        (m[3]*m[7]-m[4]*m[6])*s, (m[1]*m[6]-m[0]*m[7])*s, (m[0]*m[4]-m[1]*m[3])*s,
    ])
}
/// Largest singular value of a 3x3: sqrt(max eigenvalue of A^T A), Jacobi sweeps.
pub fn largest_singular(m: &[f64; 9]) -> f64 {
    // B = A^T A (symmetric PSD)
    let mut b = [0f64; 9];
    for i in 0..3 { for j in 0..3 {
        b[i*3+j] = m[i]*m[j] + m[3+i]*m[3+j] + m[6+i]*m[6+j];
    }}
    for _ in 0..24 {
        // largest off-diagonal
        let (mut p, mut q, mut mx) = (0usize, 1usize, b[1].abs());
        if b[2].abs() > mx { p = 0; q = 2; mx = b[2].abs(); }
        if b[5].abs() > mx { p = 1; q = 2; mx = b[5].abs(); }
        if mx <= 1e-14 * b[0].max(b[4]).max(b[8]).max(1e-300) { break; }
        let (app, aqq, apq) = (b[p*3+p], b[q*3+q], b[p*3+q]);
        if apq == 0.0 { break; }
        let theta = 0.5 * (aqq - app) / apq;
        let t = theta.signum() / (theta.abs() + (theta*theta + 1.0).sqrt());
        let c = 1.0 / (t*t + 1.0).sqrt(); let s = t * c;
        for k in 0..3 {
            let (bkp, bkq) = (b[k*3+p], b[k*3+q]);
            b[k*3+p] = c*bkp - s*bkq; b[k*3+q] = s*bkp + c*bkq;
        }
        for k in 0..3 {
            let (bpk, bqk) = (b[p*3+k], b[q*3+k]);
            b[p*3+k] = c*bpk - s*bqk; b[q*3+k] = s*bpk + c*bqk;
        }
    }
    b[0].max(b[4]).max(b[8]).max(0.0).sqrt()
}

// ---------- geometry packing (renderer._geometry chunk) ----------
/// pos/normals: Nx3 f32, uvs: Nx2 f32 (or empty -> zeros), attrs: 7 broadcast.
/// out: Nx15 f32. This is the `.tobytes()` upload payload, pre-packed.
pub fn pack15(pos: &[f32], normals: &[f32], uvs: &[f32], attrs: &[f32; 7], out: &mut [f32])
    -> Result<(), PackError> {
    let n = pos.len() / 3;
    if pos.len() % 3 != 0 || normals.len() != pos.len() || out.len() != n * VERTEX_FLOATS
        || (!uvs.is_empty() && uvs.len() != n * 2) { return Err(PackError::BadLength); }
    for i in 0..n {
        let o = &mut out[i*15..i*15+15];
        o[0..3].copy_from_slice(&pos[i*3..i*3+3]);
        o[3..6].copy_from_slice(&normals[i*3..i*3+3]);
        o[6..13].copy_from_slice(attrs);
        if uvs.is_empty() { o[13] = 0.0; o[14] = 0.0; }
        else { o[13] = uvs[i*2]; o[14] = uvs[i*2+1]; }
    }
    Ok(())
}

/// Full main-path chunk: world pos = T*p + offset, world normal =
/// normalise(inv(T)^T * n)  ==  row-vector `normals @ inv(T)` in NumPy.
/// transform/offset f64 as in scene.py; output f32 Nx15.
pub fn pack15_transformed(pos: &[f32], normals: &[f32], uvs: &[f32], attrs: &[f32; 7],
                          t: &[f64; 9], offset: &[f64; 3], out: &mut [f32])
    -> Result<(), PackError> {
    let n = pos.len() / 3;
    if pos.len() % 3 != 0 || normals.len() != pos.len() || out.len() != n * VERTEX_FLOATS
        || (!uvs.is_empty() && uvs.len() != n * 2) { return Err(PackError::BadLength); }
    let inv = inv3(t).ok_or(PackError::Singular)?;
    for i in 0..n {
        let (x, y, z) = (pos[i*3] as f64, pos[i*3+1] as f64, pos[i*3+2] as f64);
        let (nx, ny, nz) = (normals[i*3] as f64, normals[i*3+1] as f64, normals[i*3+2] as f64);
        // inv(T)^T * n
        let mut w = [inv[0]*nx + inv[3]*ny + inv[6]*nz,
                     inv[1]*nx + inv[4]*ny + inv[7]*nz,
                     inv[2]*nx + inv[5]*ny + inv[8]*nz];
        let len = (w[0]*w[0] + w[1]*w[1] + w[2]*w[2]).sqrt();
        if len > 0.0 { w = [w[0]/len, w[1]/len, w[2]/len]; }
        let o = &mut out[i*15..i*15+15];
        o[0] = (t[0]*x + t[1]*y + t[2]*z + offset[0]) as f32;
        o[1] = (t[3]*x + t[4]*y + t[5]*z + offset[1]) as f32;
        o[2] = (t[6]*x + t[7]*y + t[8]*z + offset[2]) as f32;
        o[3] = w[0] as f32; o[4] = w[1] as f32; o[5] = w[2] as f32;
        o[6..13].copy_from_slice(attrs);
        if uvs.is_empty() { o[13] = 0.0; o[14] = 0.0; }
        else { o[13] = uvs[i*2]; o[14] = uvs[i*2+1]; }
    }
    Ok(())
}

/// Current core chunk: Nx30 f32 (pos3, normal3, attrs7, uv2, pbr15).
/// `consts` is the 22 broadcast material floats (attrs7 then pbr15),
/// pre-cast to f32 by the caller exactly as NumPy's `.astype('f4')` would.
/// `casters` is empty or Nx3 f32 world positions (shadow pass);
/// `centroid` is empty or 3 f64: mean world position before f32 cast
/// (transparent sorting), matching NumPy `pos.mean(axis=0)` up to
/// summation order.
pub fn pack30_transformed(pos: &[f32], normals: &[f32], uvs: &[f32],
                          consts: &[f32; 22], t: &[f64; 9], offset: &[f64; 3],
                          out: &mut [f32], casters: &mut [f32],
                          centroid: &mut [f64])
    -> Result<(), PackError> {
    let n = pos.len() / 3;
    if pos.len() % 3 != 0 || normals.len() != pos.len()
        || out.len() != n * VERTEX30_FLOATS
        || (!uvs.is_empty() && uvs.len() != n * 2)
        || (!casters.is_empty() && casters.len() != n * 3)
        || (!centroid.is_empty() && centroid.len() != 3) {
        return Err(PackError::BadLength); }
    let inv = inv3(t).ok_or(PackError::Singular)?;
    let mut sum = [0f64; 3];
    for i in 0..n {
        let (x, y, z) = (pos[i*3] as f64, pos[i*3+1] as f64, pos[i*3+2] as f64);
        let (nx, ny, nz) = (normals[i*3] as f64, normals[i*3+1] as f64, normals[i*3+2] as f64);
        let mut w = [inv[0]*nx + inv[3]*ny + inv[6]*nz,
                     inv[1]*nx + inv[4]*ny + inv[7]*nz,
                     inv[2]*nx + inv[5]*ny + inv[8]*nz];
        let len = (w[0]*w[0] + w[1]*w[1] + w[2]*w[2]).sqrt();
        if len > 0.0 { w = [w[0]/len, w[1]/len, w[2]/len]; }
        let world = [t[0]*x + t[1]*y + t[2]*z + offset[0],
                     t[3]*x + t[4]*y + t[5]*z + offset[1],
                     t[6]*x + t[7]*y + t[8]*z + offset[2]];
        sum[0] += world[0]; sum[1] += world[1]; sum[2] += world[2];
        let o = &mut out[i*30..i*30+30];
        o[0] = world[0] as f32; o[1] = world[1] as f32; o[2] = world[2] as f32;
        o[3] = w[0] as f32; o[4] = w[1] as f32; o[5] = w[2] as f32;
        o[6..13].copy_from_slice(&consts[..7]);
        if uvs.is_empty() { o[13] = 0.0; o[14] = 0.0; }
        else { o[13] = uvs[i*2]; o[14] = uvs[i*2+1]; }
        o[15..30].copy_from_slice(&consts[7..]);
        if !casters.is_empty() {
            casters[i*3] = o[0]; casters[i*3+1] = o[1]; casters[i*3+2] = o[2];
        }
    }
    if !centroid.is_empty() && n > 0 {
        centroid[0] = sum[0] / n as f64;
        centroid[1] = sum[1] / n as f64;
        centroid[2] = sum[2] / n as f64;
    }
    Ok(())
}

/// Indexed -> expanded (geometry._expanded): out_pos/out_normal (3F)x3 f32,
/// out_uv (3F)x2 f32 if uvs given. Flat normal per face; degenerate -> Err
/// (NumPy path raises ValueError when any |cross| < 1e-10).
pub fn expand_indexed(verts: &[f32], faces: &[u32], uvs: &[f32],
                      out_pos: &mut [f32], out_normal: &mut [f32], out_uv: &mut [f32])
    -> Result<(), PackError> {
    let nv = verts.len() / 3; let nf = faces.len() / 3;
    if verts.len() % 3 != 0 || faces.len() % 3 != 0
        || out_pos.len() != nf*9 || out_normal.len() != nf*9
        || (!uvs.is_empty() && (uvs.len() != nv*2 || out_uv.len() != nf*6)) {
        return Err(PackError::BadLength); }
    // NumPy _expanded rejects non-finite points; a NaN cross length
    // would otherwise slip past the degenerate check below.
    if verts.iter().chain(uvs.iter()).any(|v| !v.is_finite()) {
        return Err(PackError::BadData); }
    for f in 0..nf {
        let idx = [faces[f*3] as usize, faces[f*3+1] as usize, faces[f*3+2] as usize];
        if idx.iter().any(|&i| i >= nv) { return Err(PackError::BadIndex); }
        let p: [[f32;3];3] = core::array::from_fn(|k| {
            let i = idx[k]*3; [verts[i], verts[i+1], verts[i+2]] });
        let u = [p[1][0]-p[0][0], p[1][1]-p[0][1], p[1][2]-p[0][2]];
        let v = [p[2][0]-p[0][0], p[2][1]-p[0][1], p[2][2]-p[0][2]];
        let cr = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]];
        let len = (cr[0]*cr[0] + cr[1]*cr[1] + cr[2]*cr[2]).sqrt();
        if (len as f64) < 1e-10 { return Err(PackError::Degenerate); }
        let nrm = [cr[0]/len, cr[1]/len, cr[2]/len];
        for k in 0..3 {
            out_pos[f*9+k*3..f*9+k*3+3].copy_from_slice(&p[k]);
            out_normal[f*9+k*3..f*9+k*3+3].copy_from_slice(&nrm);
            if !uvs.is_empty() {
                out_uv[f*6+k*2] = uvs[idx[k]*2]; out_uv[f*6+k*2+1] = uvs[idx[k]*2+1];
            }
        }
    }
    Ok(())
}

/// Texture.transform_uvs (scene.py): ((uv-centre)*scale) rotated about
/// the centre, + centre + offset, f64 math cast to f32 out. params is
/// [scale_u, scale_v, centre_u, centre_v, offset_u, offset_v, cos, sin]
/// with cos/sin of the rotation (ignored when has_rotation is false).
pub fn transform_uvs(uvs: &[f64], params: &[f64; 8], has_rotation: bool,
                     out: &mut [f32]) -> Result<(), PackError> {
    if uvs.len() % 2 != 0 || out.len() != uvs.len() { return Err(PackError::BadLength); }
    let (sx, sy, cx, cy, ox, oy, c, s) =
        (params[0], params[1], params[2], params[3],
         params[4], params[5], params[6], params[7]);
    for i in 0..uvs.len() / 2 {
        let x = (uvs[i*2] - cx) * sx;
        let y = (uvs[i*2+1] - cy) * sy;
        let (x, y) = if has_rotation { (x*c - y*s, x*s + y*c) } else { (x, y) };
        out[i*2] = (x + cx + ox) as f32;
        out[i*2+1] = (y + cy + oy) as f32;
    }
    Ok(())
}

/// transform_uvs with f32 input (mesh UVs are f32; widening to f64 in
/// the kernel is exact, matching NumPy's dtype=float conversion).
pub fn transform_uvs_f32(uvs: &[f32], params: &[f64; 8], has_rotation: bool,
                         out: &mut [f32]) -> Result<(), PackError> {
    if uvs.len() % 2 != 0 || out.len() != uvs.len() { return Err(PackError::BadLength); }
    let (sx, sy, cx, cy, ox, oy, c, s) =
        (params[0], params[1], params[2], params[3],
         params[4], params[5], params[6], params[7]);
    for i in 0..uvs.len() / 2 {
        let x = (uvs[i*2] as f64 - cx) * sx;
        let y = (uvs[i*2+1] as f64 - cy) * sy;
        let (x, y) = if has_rotation { (x*c - y*s, x*s + y*c) } else { (x, y) };
        out[i*2] = (x + cx + ox) as f32;
        out[i*2+1] = (y + cy + oy) as f32;
    }
    Ok(())
}

// ---------- instancing (instancing._pack_instances) ----------
/// transforms Nx9 f64, positions Nx3 f64, attrs Nx7 f64 (material attrs,
/// pre-resolved; Python resolves per material with a cache).
/// rows Nx20 f32, centres Nx3 f64, radii N f64.
pub fn pack_instances(transforms: &[f64], positions: &[f64], attrs: &[f64],
                      local_centre: &[f64; 3], local_radius: f64,
                      rows: &mut [f32], centres: &mut [f64], radii: &mut [f64])
    -> Result<(), PackError> {
    let n = transforms.len() / 9;
    if transforms.len() % 9 != 0 || positions.len() != n*3 || attrs.len() != n*7
        || rows.len() != n*INSTANCE_FLOATS || centres.len() != n*3 || radii.len() != n {
        return Err(PackError::BadLength); }
    for i in 0..n {
        let t: [f64;9] = transforms[i*9..i*9+9].try_into().unwrap();
        let d = det3(&t);
        if d == 0.0 || !d.is_finite() { return Err(PackError::Singular); }
        let p = &positions[i*3..i*3+3];
        let r = &mut rows[i*20..i*20+20];
        for row in 0..3 {
            r[row*4]   = t[row*3] as f32;
            r[row*4+1] = t[row*3+1] as f32;
            r[row*4+2] = t[row*3+2] as f32;
            r[row*4+3] = p[row] as f32;
        }
        for k in 0..7 { r[12+k] = attrs[i*7+k] as f32; }
        r[19] = (1.0 / d) as f32;
        // centre = T * local_centre + position  (einsum "j,nij->ni")
        for row in 0..3 {
            centres[i*3+row] = t[row*3]*local_centre[0] + t[row*3+1]*local_centre[1]
                             + t[row*3+2]*local_centre[2] + p[row];
        }
        radii[i] = local_radius * largest_singular(&t);
    }
    Ok(())
}

/// Frustum visibility (instancing.visible_mask): planes 6x4 f64, out N bytes 0/1.
pub fn visible_mask(centres: &[f64], radii: &[f64], planes: &[f64; 24], out: &mut [u8])
    -> Result<(), PackError> {
    let n = radii.len();
    if centres.len() != n*3 || out.len() != n { return Err(PackError::BadLength); }
    for i in 0..n {
        let (x, y, z) = (centres[i*3], centres[i*3+1], centres[i*3+2]);
        let mut vis = 1u8;
        for pl in 0..6 {
            let d = planes[pl*4]*x + planes[pl*4+1]*y + planes[pl*4+2]*z + planes[pl*4+3];
            if d < -radii[i] { vis = 0; break; }
        }
        out[i] = vis;
    }
    Ok(())
}

// ---------- formats (formats.py binary writers/parsers) ----------
fn put_f32s(dst: &mut [u8], src: &[f32]) {
    for (i, v) in src.iter().enumerate() { dst[i*4..i*4+4].copy_from_slice(&v.to_le_bytes()); }
}
/// glTF binary blob in formats.py order: POSITION, NORMAL, [TEXCOORD_0], indices u32.
/// Returns bytes written; `out` must be exactly sized (see glb_blob_len).
pub fn glb_blob_len(nv: usize, has_uv: bool, nf: usize) -> usize {
    nv*12 + nv*12 + if has_uv { nv*8 } else { 0 } + nf*12
}
pub fn pack_glb_blob(pos: &[f32], normals: &[f32], uvs: &[f32], faces: &[u32], out: &mut [u8])
    -> Result<usize, PackError> {
    let nv = pos.len()/3; let nf = faces.len()/3;
    if pos.len()%3 != 0 || normals.len() != pos.len() || faces.len()%3 != 0
        || (!uvs.is_empty() && uvs.len() != nv*2)
        || out.len() != glb_blob_len(nv, !uvs.is_empty(), nf) { return Err(PackError::BadLength); }
    let mut o = 0;
    put_f32s(&mut out[o..o+pos.len()*4], pos); o += pos.len()*4;
    put_f32s(&mut out[o..o+normals.len()*4], normals); o += normals.len()*4;
    if !uvs.is_empty() { put_f32s(&mut out[o..o+uvs.len()*4], uvs); o += uvs.len()*4; }
    for (i, f) in faces.iter().enumerate() { out[o+i*4..o+i*4+4].copy_from_slice(&f.to_le_bytes()); }
    Ok(out.len())
}

/// Binary STL exactly as formats._save_stl: 80B header "Ashen binary STL",
/// u32 count, per face normal(3f) + 3 verts(3f) + u16 0. Face normal uses
/// f64 math like _face_normal (len or 1.0), stored f32.
pub fn pack_binary_stl(verts: &[f32], faces: &[u32], out: &mut [u8]) -> Result<usize, PackError> {
    let nv = verts.len()/3; let nf = faces.len()/3;
    if verts.len()%3 != 0 || faces.len()%3 != 0 || out.len() != 84 + nf*50 {
        return Err(PackError::BadLength); }
    out[..80].fill(0);
    out[..16].copy_from_slice(b"Ashen binary STL");
    out[80..84].copy_from_slice(&(nf as u32).to_le_bytes());
    for f in 0..nf {
        let idx = [faces[f*3] as usize, faces[f*3+1] as usize, faces[f*3+2] as usize];
        if idx.iter().any(|&i| i >= nv) { return Err(PackError::BadIndex); }
        let p: [[f64;3];3] = core::array::from_fn(|k| {
            let i = idx[k]*3; [verts[i] as f64, verts[i+1] as f64, verts[i+2] as f64] });
        let u = [p[1][0]-p[0][0], p[1][1]-p[0][1], p[1][2]-p[0][2]];
        let v = [p[2][0]-p[0][0], p[2][1]-p[0][1], p[2][2]-p[0][2]];
        let cr = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]];
        let len = (cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]).sqrt();
        let len = if len == 0.0 { 1.0 } else { len };
        let base = 84 + f*50;
        let mut vals = [0f32; 12];
        vals[0] = (cr[0]/len) as f32; vals[1] = (cr[1]/len) as f32; vals[2] = (cr[2]/len) as f32;
        for k in 0..3 { for c in 0..3 { vals[3+k*3+c] = p[k][c] as f32; } }
        put_f32s(&mut out[base..base+48], &vals);
        out[base+48] = 0; out[base+49] = 0;
    }
    Ok(out.len())
}

/// Parse binary STL -> expanded verts (3F)x3 f32 (normals dropped, as _load_stl).
pub fn parse_binary_stl(data: &[u8], out_verts: &mut [f32]) -> Result<usize, PackError> {
    if data.len() < 84 { return Err(PackError::BadData); }
    let nf = u32::from_le_bytes(data[80..84].try_into().unwrap()) as usize;
    if data.len() != 84 + nf*50 || out_verts.len() != nf*9 { return Err(PackError::BadLength); }
    for f in 0..nf {
        let base = 84 + f*50 + 12; // skip normal
        for k in 0..9 {
            out_verts[f*9+k] = f32::from_le_bytes(
                data[base+k*4..base+k*4+4].try_into().unwrap());
        }
    }
    Ok(nf)
}

/// Parse OBJ `v`/`f` (a, a/b, a//c, a/b/c; negative = relative; fan triangulate
/// like formats._fan). Returns (verts, faces). Text formats stay Python-side
/// for writing; this is the read hot path for big OBJs.
pub fn parse_obj(data: &[u8]) -> Result<(Vec<f32>, Vec<u32>), PackError> {
    let text = core::str::from_utf8(data).map_err(|_| PackError::BadData)?;
    let mut verts: Vec<f32> = Vec::new();
    let mut faces: Vec<u32> = Vec::new();
    for line in text.lines() {
        let mut it = line.split_ascii_whitespace();
        match it.next() {
            Some("v") => {
                for _ in 0..3 {
                    let s = it.next().ok_or(PackError::BadData)?;
                    verts.push(s.parse::<f32>().map_err(|_| PackError::BadData)?);
                }
            }
            Some("f") => {
                let nv = (verts.len()/3) as i64;
                let mut poly: Vec<u32> = Vec::new();
                for tok in it {
                    let head = tok.split('/').next().unwrap_or("");
                    let raw: i64 = head.parse().map_err(|_| PackError::BadData)?;
                    let idx = if raw > 0 { raw - 1 } else { nv + raw };
                    if idx < 0 || idx >= nv { return Err(PackError::BadIndex); }
                    poly.push(idx as u32);
                }
                if poly.len() < 3 { return Err(PackError::BadData); }
                for k in 1..poly.len()-1 { faces.extend_from_slice(&[poly[0], poly[k], poly[k+1]]); }
            }
            _ => {}
        }
    }
    Ok((verts, faces))
}

// ---------- C ABI (ctypes; 0 = ok, negative = error) ----------
fn code(r: Result<(), PackError>) -> i32 {
    match r { Ok(()) => 0, Err(PackError::BadLength) => -1, Err(PackError::Degenerate) => -2,
              Err(PackError::Singular) => -3, Err(PackError::BadIndex) => -4,
              Err(PackError::BadData) => -5 }
}
/// # Safety: pointers must cover n*3 / n*3 / (n*2 or null) / 7 / n*15 f32.
#[no_mangle] pub unsafe extern "C" fn ashen_pack15(
    pos: *const f32, normals: *const f32, uvs: *const f32, attrs: *const f32,
    n: usize, out: *mut f32) -> i32 {
    let uv = if uvs.is_null() { &[][..] } else { core::slice::from_raw_parts(uvs, n*2) };
    code(pack15(core::slice::from_raw_parts(pos, n*3),
                core::slice::from_raw_parts(normals, n*3), uv,
                &*(attrs as *const [f32;7]),
                core::slice::from_raw_parts_mut(out, n*15)))
}
/// # Safety: as ashen_pack15 plus t=9 f64, offset=3 f64.
#[no_mangle] pub unsafe extern "C" fn ashen_pack15_transformed(
    pos: *const f32, normals: *const f32, uvs: *const f32, attrs: *const f32,
    t: *const f64, offset: *const f64, n: usize, out: *mut f32) -> i32 {
    let uv = if uvs.is_null() { &[][..] } else { core::slice::from_raw_parts(uvs, n*2) };
    code(pack15_transformed(core::slice::from_raw_parts(pos, n*3),
        core::slice::from_raw_parts(normals, n*3), uv, &*(attrs as *const [f32;7]),
        &*(t as *const [f64;9]), &*(offset as *const [f64;3]),
        core::slice::from_raw_parts_mut(out, n*15)))
}
/// # Safety: pos/normals n*3, uvs n*2-or-null, consts 22, t 9 f64,
/// offset 3 f64, out n*30; casters n*3-or-null, centroid 3 f64-or-null.
#[no_mangle] pub unsafe extern "C" fn ashen_pack30_transformed(
    pos: *const f32, normals: *const f32, uvs: *const f32, consts: *const f32,
    t: *const f64, offset: *const f64, n: usize, out: *mut f32,
    casters: *mut f32, centroid: *mut f64) -> i32 {
    let uv = if uvs.is_null() { &[][..] } else { core::slice::from_raw_parts(uvs, n*2) };
    let cast = if casters.is_null() { &mut [][..] }
               else { core::slice::from_raw_parts_mut(casters, n*3) };
    let cent = if centroid.is_null() { &mut [][..] }
               else { core::slice::from_raw_parts_mut(centroid, 3) };
    code(pack30_transformed(core::slice::from_raw_parts(pos, n*3),
        core::slice::from_raw_parts(normals, n*3), uv,
        &*(consts as *const [f32;22]),
        &*(t as *const [f64;9]), &*(offset as *const [f64;3]),
        core::slice::from_raw_parts_mut(out, n*30), cast, cent))
}
/// # Safety: verts nv*3, faces nf*3, uvs nv*2-or-null; outs nf*9, nf*9, nf*6-or-null.
#[no_mangle] pub unsafe extern "C" fn ashen_expand_indexed(
    verts: *const f32, nv: usize, faces: *const u32, nf: usize, uvs: *const f32,
    out_pos: *mut f32, out_normal: *mut f32, out_uv: *mut f32) -> i32 {
    let uv = if uvs.is_null() { &[][..] } else { core::slice::from_raw_parts(uvs, nv*2) };
    let ouv = if out_uv.is_null() { &mut [][..] }
              else { core::slice::from_raw_parts_mut(out_uv, nf*6) };
    code(expand_indexed(core::slice::from_raw_parts(verts, nv*3),
        core::slice::from_raw_parts(faces, nf*3), uv,
        core::slice::from_raw_parts_mut(out_pos, nf*9),
        core::slice::from_raw_parts_mut(out_normal, nf*9), ouv))
}
/// # Safety: uvs n*2 f64, params 8 f64, out n*2 f32.
#[no_mangle] pub unsafe extern "C" fn ashen_transform_uvs(
    uvs: *const f64, n: usize, params: *const f64, has_rotation: i32,
    out: *mut f32) -> i32 {
    code(transform_uvs(core::slice::from_raw_parts(uvs, n*2),
        &*(params as *const [f64;8]), has_rotation != 0,
        core::slice::from_raw_parts_mut(out, n*2)))
}
/// # Safety: uvs n*2 f32, params 8 f64, out n*2 f32.
#[no_mangle] pub unsafe extern "C" fn ashen_transform_uvs_f32(
    uvs: *const f32, n: usize, params: *const f64, has_rotation: i32,
    out: *mut f32) -> i32 {
    code(transform_uvs_f32(core::slice::from_raw_parts(uvs, n*2),
        &*(params as *const [f64;8]), has_rotation != 0,
        core::slice::from_raw_parts_mut(out, n*2)))
}
/// # Safety: transforms n*9 f64, positions n*3, attrs n*7, centre 3;
/// rows n*20 f32, centres n*3 f64, radii n f64.
#[no_mangle] pub unsafe extern "C" fn ashen_pack_instances(
    transforms: *const f64, positions: *const f64, attrs: *const f64,
    centre: *const f64, local_radius: f64, n: usize,
    rows: *mut f32, centres: *mut f64, radii: *mut f64) -> i32 {
    code(pack_instances(core::slice::from_raw_parts(transforms, n*9),
        core::slice::from_raw_parts(positions, n*3),
        core::slice::from_raw_parts(attrs, n*7),
        &*(centre as *const [f64;3]), local_radius,
        core::slice::from_raw_parts_mut(rows, n*20),
        core::slice::from_raw_parts_mut(centres, n*3),
        core::slice::from_raw_parts_mut(radii, n)))
}
/// # Safety: centres n*3 f64, radii n, planes 24, out n bytes.
#[no_mangle] pub unsafe extern "C" fn ashen_visible_mask(
    centres: *const f64, radii: *const f64, planes: *const f64, n: usize,
    out: *mut u8) -> i32 {
    code(visible_mask(core::slice::from_raw_parts(centres, n*3),
        core::slice::from_raw_parts(radii, n), &*(planes as *const [f64;24]),
        core::slice::from_raw_parts_mut(out, n)))
}
/// # Safety: pos/normals nv*3, uvs nv*2-or-null, faces nf*3, out glb_blob_len bytes.
#[no_mangle] pub unsafe extern "C" fn ashen_pack_glb_blob(
    pos: *const f32, normals: *const f32, uvs: *const f32, nv: usize,
    faces: *const u32, nf: usize, out: *mut u8) -> i32 {
    let uv = if uvs.is_null() { &[][..] } else { core::slice::from_raw_parts(uvs, nv*2) };
    let len = glb_blob_len(nv, !uvs.is_null(), nf);
    match pack_glb_blob(core::slice::from_raw_parts(pos, nv*3),
        core::slice::from_raw_parts(normals, nv*3), uv,
        core::slice::from_raw_parts(faces, nf*3),
        core::slice::from_raw_parts_mut(out, len)) {
        Ok(_) => 0, Err(e) => code(Err(e)) }
}
/// # Safety: verts nv*3, faces nf*3, out 84+nf*50 bytes.
#[no_mangle] pub unsafe extern "C" fn ashen_pack_binary_stl(
    verts: *const f32, nv: usize, faces: *const u32, nf: usize, out: *mut u8) -> i32 {
    match pack_binary_stl(core::slice::from_raw_parts(verts, nv*3),
        core::slice::from_raw_parts(faces, nf*3),
        core::slice::from_raw_parts_mut(out, 84 + nf*50)) {
        Ok(_) => 0, Err(e) => code(Err(e)) }
}
/// # Safety: data len bytes binary STL, out_verts nf*9 f32. Returns nf or <0.
#[no_mangle] pub unsafe extern "C" fn ashen_parse_binary_stl(
    data: *const u8, len: usize, out_verts: *mut f32, nf: usize) -> i64 {
    match parse_binary_stl(core::slice::from_raw_parts(data, len),
        core::slice::from_raw_parts_mut(out_verts, nf*9)) {
        Ok(n) => n as i64, Err(e) => code(Err(e)) as i64 }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn pack15_layout() {
        let pos = [1.,2.,3., 4.,5.,6.]; let n = [0.,0.,1., 0.,1.,0.];
        let uv = [0.1,0.2, 0.3,0.4]; let at = [1.,2.,3.,4.,5.,6.,7.];
        let mut out = [0f32;30]; pack15(&pos,&n,&uv,&at,&mut out).unwrap();
        assert_eq!(&out[..15], &[1.,2.,3.,0.,0.,1.,1.,2.,3.,4.,5.,6.,7.,0.1,0.2]);
        assert_eq!(out[15], 4.0);
    }
    #[test] fn transformed_matches_row_vector_math() {
        // scale x2, rotate-ish shear; normal must use inv(T)^T
        let t = [2.,0.,0., 0.,1.,0., 0.,0.,1.];
        let mut out = [0f32;15];
        pack15_transformed(&[1.,1.,1.],&[1.,0.,0.],&[],&[0.;7],&t,&[10.,0.,0.],&mut out).unwrap();
        assert_eq!(&out[..6], &[12.,1.,1.,1.,0.,0.]);
    }
    #[test] fn pack30_layout_casters_centroid() {
        // scale x2; consts 0..22 land at 6..13 and 15..30, uv at 13..15
        let t = [2.,0.,0., 0.,1.,0., 0.,0.,1.];
        let consts: [f32; 22] = core::array::from_fn(|i| i as f32);
        let (mut out, mut cast, mut cent) = ([0f32;60], [0f32;6], [0f64;3]);
        pack30_transformed(&[1.,1.,1., 3.,1.,1.], &[1.,0.,0., 0.,0.,1.],
            &[0.25,0.5, 0.75,1.0], &consts, &t, &[10.,0.,0.],
            &mut out, &mut cast, &mut cent).unwrap();
        assert_eq!(&out[..6], &[12.,1.,1.,1.,0.,0.]);
        assert_eq!(&out[6..13], &[0.,1.,2.,3.,4.,5.,6.]);
        assert_eq!(&out[13..15], &[0.25,0.5]);
        assert_eq!(&out[15..30], &(7..22).map(|i| i as f32).collect::<Vec<_>>()[..]);
        assert_eq!(cast, [12.,1.,1., 16.,1.,1.]);
        assert_eq!(cent, [14.,1.,1.]);
        // no uv / casters / centroid, singular transform
        let mut one = [0f32;30];
        pack30_transformed(&[0.,0.,0.],&[0.,0.,1.],&[],&consts,&t,&[0.;3],
            &mut one,&mut [],&mut []).unwrap();
        assert_eq!(&one[13..15], &[0.,0.]);
        assert_eq!(pack30_transformed(&[0.,0.,0.],&[0.,0.,1.],&[],&consts,
            &[0.;9],&[0.;3],&mut one,&mut [],&mut []), Err(PackError::Singular));
    }
    #[test] fn expand_flat_normal_and_degenerate() {
        let v = [0.,0.,0., 1.,0.,0., 0.,1.,0.];
        let (mut p, mut n, mut uv) = ([0f32;9],[0f32;9],[0f32;6]);
        expand_indexed(&v,&[0,1,2],&[0.,0.,1.,0.,0.,1.],&mut p,&mut n,&mut uv).unwrap();
        assert_eq!(&n[..3], &[0.,0.,1.]); assert_eq!(uv[2], 1.0);
        assert_eq!(expand_indexed(&v,&[0,0,1],&[],&mut p,&mut n,&mut []),
                   Err(PackError::Degenerate));
        let nan = [0.,0.,0., f32::NAN,0.,0., 0.,1.,0.];
        assert_eq!(expand_indexed(&nan,&[0,1,2],&[],&mut p,&mut n,&mut []),
                   Err(PackError::BadData));
    }
    #[test] fn transform_uvs_scale_rotate_offset() {
        // centre (0.5,0.5), scale (2,3), offset (0.1,-0.2), rot 90deg:
        // (1,0.5) -> xy (1,0) -> rot (0,1) -> +centre+offset (0.6,1.3)
        let params = [2.,3.,0.5,0.5,0.1,-0.2,0.,1.];
        let mut out = [0f32;2];
        transform_uvs(&[1.,0.5], &params, true, &mut out).unwrap();
        assert!((out[0]-0.6).abs() < 1e-7 && (out[1]-1.3).abs() < 1e-7);
        transform_uvs(&[1.,0.5], &params, false, &mut out).unwrap();
        assert!((out[0]-1.6).abs() < 1e-7 && (out[1]-0.3).abs() < 1e-7);
    }
    #[test] fn instances_rows_centre_radius() {
        // diag(2,3,4): det 24, largest singular 4
        let t = [2.,0.,0., 0.,3.,0., 0.,0.,4.];
        let (mut rows, mut c, mut r) = ([0f32;20],[0f64;3],[0f64;1]);
        pack_instances(&t,&[1.,2.,3.],&[0.1;7],&[1.,1.,1.],0.5,&mut rows,&mut c,&mut r).unwrap();
        assert_eq!(&rows[..12], &[2.,0.,0.,1., 0.,3.,0.,2., 0.,0.,4.,3.]);
        assert!((rows[19] - 1.0/24.0).abs() < 1e-8);
        assert_eq!(c, [3.,5.,7.]); assert!((r[0]-2.0).abs() < 1e-12);
        // rotated anisotropic: singular values preserved under rotation
        let th = 0.7f64; let (s, co) = th.sin_cos();
        let t2 = [2.*co,-2.*s,0., 1.*s,1.*co,0., 0.,0.,0.5];
        assert!((largest_singular(&t2)-2.0).abs() < 1e-12);
    }
    #[test] fn stl_roundtrip_and_glb_len() {
        let v = [0.,0.,0., 1.,0.,0., 0.,1.,0.];
        let mut buf = vec![0u8; 84+50];
        pack_binary_stl(&v,&[0,1,2],&mut buf).unwrap();
        assert_eq!(&buf[..16], b"Ashen binary STL");
        let mut out = [0f32;9];
        assert_eq!(parse_binary_stl(&buf,&mut out).unwrap(), 1);
        assert_eq!(out, v);
        assert_eq!(glb_blob_len(3, true, 1), 36+36+24+12);
        let mut blob = vec![0u8; glb_blob_len(3,true,1)];
        pack_glb_blob(&v,&v,&[0.;6],&[0,1,2],&mut blob).unwrap();
        assert_eq!(&blob[blob.len()-12..], &[0,0,0,0, 1,0,0,0, 2,0,0,0]);
    }
    #[test] fn obj_parse_fan_and_negative() {
        let (v,f) = parse_obj(b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1/1/1 2/2/2 3/3/3 4/4/4\nf -4 -2 -1\n").unwrap();
        assert_eq!(v.len(), 12); assert_eq!(f, vec![0,1,2, 0,2,3, 0,2,3]);
    }
    #[test] fn visible() {
        let mut planes = [0f64;24];
        for i in 0..6 { planes[i*4+2] = 1.0; planes[i*4+3] = 10.0; }
        let mut out = [0u8;2];
        visible_mask(&[0.,0.,0., 0.,0.,-20.],&[1.,1.],&planes,&mut out).unwrap();
        assert_eq!(out, [1,0]);
    }
}
