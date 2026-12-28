#version 330
in vec3 world_pos;
in vec3 world_normal;
#ifndef ASHEN_PIXEL_COMPAT
flat in vec3 albedo;
flat in vec3 material;
flat in float reflectivity;
#else
in vec3 albedo;
in vec3 material;
in float reflectivity;
#endif
in vec2 tex_uv;
flat in vec3 emissive_v;
flat in vec4 pbr_a_v;   // alpha, transmission, emissive_strength, alpha_cutoff
flat in vec4 pbr_b_v;   // ior, normal_strength, ao_strength, thickness
flat in vec3 attenuation_v;
flat in float occlusion_v;
uniform sampler2D albedo_map;
uniform bool textured, albedo_srgb;
uniform sampler2D emissive_map, normal_map, ao_map, alpha_map, scene_map;
uniform sampler2D roughness_map, metallic_map;
uniform bool has_emissive_map, emissive_srgb, has_normal_map, has_ao_map,
             has_alpha_map, transmission_on, has_roughness_map,
             has_metallic_map;
// Wave19 A05: triplanar mapping + procedural node (per-draw uniforms;
// defaults off, so stock UV materials shade exactly as before).
uniform bool triplanar_on;
uniform float triplanar_scale, triplanar_blend;
uniform bool proc_on;
uniform int proc_kind, proc_detail;  // 0 noise 1 checker 2 wave 3 voronoi
uniform float proc_scale, proc_distortion, proc_bump;
uniform vec3 proc_offset, proc_color_a, proc_color_b;
uniform vec2 proc_rough, proc_metal;  // (-1,-1) = leave scalar/map value
uniform int alpha_mode; // 0 opaque, 1 mask, 2 blend
uniform vec2 wrap_mode; // 0 clamp, 1 repeat, 2 mirrored, per axis
uniform sampler2D mirror_map;
uniform bool mirror_pass, mirror_enabled;
uniform float plane_z, surface_time;
uniform vec2 viewport_px;
#ifndef ASHEN_PIXEL_COMPAT
centroid in vec3 light_clip;
#else
centroid in vec4 light_clip;
#endif
uniform sampler2D caster_depth_map;  // R32F caster depth
uniform sampler2D caster_slope_map;  // RG16F caster slope
uniform sampler2D shadow_map;
uniform vec2 shadow_size_f;
uniform vec2 shadow_inv_size;
uniform vec4 shadow_unscale;
uniform vec2 shadow_valid_range;
in vec2 shadow_grad;
#ifdef ASHEN_EARLYOUT
uniform sampler2D shadow_min_map;
uniform bool shadow_earlyout;
#endif

uniform vec3 light_dir, light_color, eye, horizon, cam_right, cam_up;
uniform float power, ambient, fog_density;
uniform bool shadows_on;
out vec4 out_color;

#ifndef ASHEN_PIXEL_COMPAT
// Value-noise grain. Same hash and smoothstep trilinear weights as
// the loop form, strength-reduced: cell*k is factored out of the 8
// corner hashes (corner offsets are constants) and the weights are
// nested mixes instead of 8 weight products.
float grain_corner(float s, float xy, float z) {
    // grain_hash expanded: with s=x+y, d=xy+z*s+19.19*(s+z), the
    // hash is fract((s+2d)*(z+d)). Sharing s/xy across corners
    // cuts ~40% of the hash ops; float reassociation can shift
    // individual hash values (same noise statistics/pattern).
    float d = xy + z*s + 19.19*(s+z);
    return fract((s+2.0*d)*(z+d));
}
float grain(vec3 p) {
    vec3 cell = floor(p);
    vec3 f = fract(p);
    f = f*f*(3.0-2.0*f);
    vec3 b = fract(cell*vec3(.1031,.11369,.13787));
    vec3 b2 = b + vec3(.1031,.11369,.13787);
    b2 -= step(vec3(1.0), b2);
    float s00 = b.x+b.y, s10 = b2.x+b.y, s01 = b.x+b2.y, s11 = b2.x+b2.y;
    float c000 = grain_corner(s00, b.x*b.y, b.z);
    float c100 = grain_corner(s10, b2.x*b.y, b.z);
    float c010 = grain_corner(s01, b.x*b2.y, b.z);
    float c110 = grain_corner(s11, b2.x*b2.y, b.z);
    float c001 = grain_corner(s00, b.x*b.y, b2.z);
    float c101 = grain_corner(s10, b2.x*b.y, b2.z);
    float c011 = grain_corner(s01, b.x*b2.y, b2.z);
    float c111 = grain_corner(s11, b2.x*b2.y, b2.z);
    return mix(mix(mix(c000,c100,f.x),mix(c010,c110,f.x),f.y),
               mix(mix(c001,c101,f.x),mix(c011,c111,f.x),f.y),f.z);
}
#else
// Upstream (git HEAD) grain, verbatim: the fork's strength-reduced
// form reassociates the hash and shifts individual values.
float grain(vec3 p) {
    vec3 cell = floor(p);
    vec3 f = fract(p);
    f = f*f*(3.0-2.0*f);
    float result = 0.0;
    for (int i = 0; i < 8; ++i) {
        vec3 o = vec3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
        vec3 k = mix(1.0-f, f, o);
        vec3 h = fract((cell+o)*vec3(.1031,.11369,.13787));
        h += dot(h,h.yzx+19.19);
        result += k.x*k.y*k.z*fract((h.x+h.y)*h.z);
    }
    return result;
}
#endif
// Decode two half floats packed in one f32 (manual; packHalf2x16
// needs GLSL 4.00). Encoders pre-scale/widen values so subnormal
// correction is below the shadow tolerance.
vec2 unpack_half_pair(float packed_value) {
    uint bits = floatBitsToUint(packed_value);
    uvec2 half_bits = uvec2(bits & 0xffffu, bits >> 16u);
    vec2 value = uintBitsToFloat(((half_bits & 0x7fffu) << 13u) + 0x38000000u);
    return value * (1.0 - 2.0 * vec2(half_bits >> 15u));
}
#ifndef ASHEN_PIXEL_COMPAT
// Base shadow tolerance. Renderer raises it on Mesa < 25.2 (Debian 13
// ships 25.0.7), whose llvmpipe centroid interpolation under MSAA is
// inconsistent enough to cause shadow acne at the default 2e-6
// (samples=1 and Mesa 25.2.8 are clean); 0.002 restores clean
// receivers there and is never defined on unaffected drivers.
#ifndef ASHEN_SHADOW_TOLERANCE
#define ASHEN_SHADOW_TOLERANCE 0.000002
#endif
float visibility(vec3 uv, vec2 depthPerTexel) {
    // Receiver depth gradient per shadow texel, analytic from the
    // (interpolated) normal and sun basis uniforms -- exact for a
    // planar receiver, and avoids dFdx/dFdy of light_clip, which
    // cost ~3 ms/frame on llvmpipe (wave15).
    if (any(lessThan(uv, vec3(0))) || any(greaterThan(uv, vec3(1))))
        return 1.0;
    // Depth unscale (parity half-ranges or full range) is folded
    // into uniforms so the tap path has no parity branches:
    // depth' = |depth - x| * y, slope/depthPerTexel scale z,
    // slope fetch scale w (= z / 256, slope stored pre-scaled).
#ifndef ASHEN_FULL_RANGE
    uv.z = abs(uv.z - shadow_unscale.x) * shadow_unscale.y;
#endif
    vec2 texelPosition = uv.xy * shadow_size_f;
    // depthPerTexel arrives interpolated from the vertex shader.
    // Allow for subpixel raster snapping and depth roundoff. The slope term
    // is a fraction of a texel, independent of surface material and shading normal.
    float tolerance = ASHEN_SHADOW_TOLERANCE + min((abs(depthPerTexel.x)
                                      + abs(depthPerTexel.y)) * 0.0078125,
                                     0.00008);
#ifdef ASHEN_EARLYOUT
    if (shadow_earlyout) {
        // Plane-aware exact early-out (opt-in, ASHEN_SHADOW_EARLYOUT=1;
        // measured net-negative on llvmpipe wave15, kept for GPUs
        // where fetches are cheap). Per 4x4 block (+1 halo) the
        // bounds texture holds min/max of e = caster_depth -
        // slope.(texel-origin), max caster depth, and the slope
        // range. Bounding e + slope.q over the block proves all
        // taps pass/fail, including coplanar self-shadowing.
        ivec2 size = ivec2(shadow_size_f);
        ivec2 center = ivec2(floor(texelPosition));
        vec2 base_delta = vec2(center) + 0.5 - texelPosition;
        ivec2 block = min(center, size - 1) / 4;
        vec4 bounds = texelFetch(shadow_min_map, block, 0);
        vec2 slope_x = unpack_half_pair(bounds.z) * 0.00390625;
        vec2 slope_y = unpack_half_pair(bounds.w) * 0.00390625;
        vec2 q = texelPosition - 0.5 - vec2(block * 4);
        float slope_q_min = (q.x >= 0.0 ? slope_x.x : slope_x.y) * q.x
                          + (q.y >= 0.0 ? slope_y.x : slope_y.y) * q.y;
        if (uv.z - tolerance <= bounds.x + slope_q_min)
            return 1.0;
        vec2 max_e_depth = unpack_half_pair(bounds.y);
        float slope_q_max = (q.x >= 0.0 ? slope_x.y : slope_x.x) * q.x
                          + (q.y >= 0.0 ? slope_y.y : slope_y.x) * q.y;
        float min_a = dot(depthPerTexel, base_delta)
                      - abs(depthPerTexel.x) - abs(depthPerTexel.y);
        if (max_e_depth.y < 1.0 - tolerance
                && uv.z - tolerance > max_e_depth.x + slope_q_max
                && uv.z + min_a - tolerance > max_e_depth.y)
            return 0.0;
    }
#endif
    // 2x2 bilinear PCF (1-texel smooth penumbra). Interior and
    // border taps share one path: gather coordinates are unclamped
    // and the caster textures clamp to edge, so out-of-range taps
    // fetch the edge texel and are masked to pass by tap_valid.
    vec2 base_pos = texelPosition - 0.5;
    ivec2 base_texel = ivec2(floor(base_pos));
    vec2 frac = base_pos - vec2(base_texel);
#ifdef ASHEN_GATHER
    // One gather per channel for all 4 texels instead of a
    // branched 4-tap loop (GLSL 400; renderer falls back to the
    // loop below when the 400 program fails to compile). Weights
    // and receiver-depth offsets are scalar (shared structure);
    // only the slope term is genuinely vec4.
    vec2 gather_uv = (vec2(base_texel) + 1.0) * shadow_inv_size;
    // Gather order: (0,1) (1,1) (1,0) (0,0) texel offsets.
    vec4 caster_depth = textureGather(caster_depth_map, gather_uv, 0);
    // At a facet join the receiver and the winning caster can be
    // different planes. Require occlusion at both ends of the tap.
    float dx0 = -depthPerTexel.x * frac.x;
    float dx1 = depthPerTexel.x * (1.0 - frac.x);
    float dy0 = -depthPerTexel.y * frac.y;
    float dy1 = depthPerTexel.y * (1.0 - frac.y);
#if defined(ASHEN_FULL_RANGE) && !defined(ASHEN_NO_LIT_FASTPATH)
    // Exact fully-lit early-out (wave17): every tap offset is
    // min(receiver, slope) <= max(dx0,dx1)+max(dy0,dy1), so if the
    // nearest caster is still behind clamp(uv.z+that bound)-tol,
    // all four taps pass whatever the slopes are -- skip both
    // slope gathers. Border taps only strengthen the test (their
    // clamped edge fetch must pass too; invalid taps return 1 in
    // the full path anyway). Returning dot(weights, 1) keeps the
    // result bit-identical to the full path's dot(weights, pass).
    if (min(min(caster_depth.x, caster_depth.y),
            min(caster_depth.z, caster_depth.w))
            >= clamp(uv.z + max(dx0, dx1) + max(dy0, dy1), 0.0, 1.0)
               - tolerance)
        return dot(vec4((1.0 - frac.x) * frac.y, frac.x * frac.y,
                        frac.x * (1.0 - frac.y),
                        (1.0 - frac.x) * (1.0 - frac.y)), vec4(1.0));
#endif
    vec4 slope_x = textureGather(caster_slope_map, gather_uv, 0);
    vec4 slope_y = textureGather(caster_slope_map, gather_uv, 1);
    vec4 delta_x = vec4(-frac.x, 1.0 - frac.x, 1.0 - frac.x, -frac.x);
    vec4 delta_y = vec4(1.0 - frac.y, 1.0 - frac.y, -frac.y, -frac.y);
    vec4 offset = min(vec4(dx0 + dy1, dx1 + dy1, dx1 + dy0, dx0 + dy0),
                      (slope_x * delta_x + slope_y * delta_y)
                          * shadow_unscale.w);
    vec4 weights = vec4((1.0 - frac.x) * frac.y, frac.x * frac.y,
                        frac.x * (1.0 - frac.y),
                        (1.0 - frac.x) * (1.0 - frac.y));
#ifdef ASHEN_FULL_RANGE
    vec4 pass = step(clamp(uv.z + offset, 0.0, 1.0) - tolerance,
                     caster_depth);
    if (all(greaterThanEqual(base_texel, ivec2(0)))
            && all(lessThan(base_texel + 1, ivec2(shadow_size_f))))
        return dot(weights, pass);
    vec2 lo_valid = vec2(greaterThanEqual(base_texel, ivec2(0)));
    vec2 hi_valid = vec2(lessThan(base_texel + 1, ivec2(shadow_size_f)));
    vec4 tap_valid = vec4(lo_valid.x * hi_valid.y,
                          hi_valid.x * hi_valid.y,
                          hi_valid.x * lo_valid.y,
                          lo_valid.x * lo_valid.y);
    return dot(weights, mix(vec4(1.0), pass, tap_valid));
#else
    vec4 tap_valid = step(shadow_valid_range.x, caster_depth)
        * step(caster_depth, shadow_valid_range.y);
    vec2 lo_valid = vec2(greaterThanEqual(base_texel, ivec2(0)));
    vec2 hi_valid = vec2(lessThan(base_texel + 1, ivec2(shadow_size_f)));
    tap_valid *= vec4(lo_valid.x * hi_valid.y, hi_valid.x * hi_valid.y,
                      hi_valid.x * lo_valid.y, lo_valid.x * lo_valid.y);
    caster_depth = abs(caster_depth - shadow_unscale.x)
        * shadow_unscale.y;
    vec4 pass = step(clamp(uv.z + offset, 0.0, 1.0) - tolerance,
                     caster_depth);
    return dot(weights, mix(vec4(1.0), pass, tap_valid));
#endif
#else
    float sum = 0.0;
    ivec2 size = ivec2(shadow_size_f);
    for (int j = 0; j <= 1; ++j) {
        for (int i = 0; i <= 1; ++i) {
            ivec2 texel = base_texel + ivec2(i, j);
            float weight = (i == 0 ? 1.0 - frac.x : frac.x)
                         * (j == 0 ? 1.0 - frac.y : frac.y);
            if (any(lessThan(texel, ivec2(0)))
                    || any(greaterThanEqual(texel, size))) {
                sum += weight;
                continue;
            }
            vec2 delta = vec2(texel) + 0.5 - texelPosition;
            float caster_depth = texelFetch(caster_depth_map, texel, 0).x;
            vec2 slope = texelFetch(caster_slope_map, texel, 0).xy
                * shadow_unscale.w;
            float tap_valid = step(shadow_valid_range.x, caster_depth)
                * step(caster_depth, shadow_valid_range.y);
            caster_depth = abs(caster_depth - shadow_unscale.x)
                * shadow_unscale.y;
            float offset = min(dot(depthPerTexel, delta),
                               dot(slope, delta));
            float receiverDepth = clamp(uv.z + offset, 0.0, 1.0);
            sum += weight * mix(1.0,
                                step(receiverDepth - tolerance,
                                     caster_depth),
                                tap_valid);
        }
    }
    return sum;
#endif
}
#else
// Upstream (git HEAD) visibility, verbatim: 3x3 box PCF, receiver
// depth gradient from screen-space derivatives of light_clip.
float visibility() {
    vec3 uv = light_clip.xyz / light_clip.w * 0.5 + 0.5;
    // The receiver triangle is a plane in orthographic shadow coordinates.
    // Compute derivatives before branching so helper lanes remain defined.
    vec3 plane = cross(dFdx(uv), dFdy(uv));
    if (!shadows_on || any(lessThan(uv, vec3(0))) || any(greaterThan(uv, vec3(1))))
        return 1.0;
    ivec2 size = textureSize(shadow_map, 0);
    vec2 texelPosition = uv.xy * vec2(size);
    ivec2 center = ivec2(floor(texelPosition));
    vec2 depthPerTexel = vec2(0);
    if (abs(plane.z) > 1e-6 * length(plane))
        depthPerTexel = -plane.xy / plane.z / vec2(size);

    // Allow for subpixel raster snapping and depth roundoff. The slope term
    // is a fraction of a texel, independent of surface material and shading normal.
    float tolerance = 0.000002 + min(dot(abs(depthPerTexel), vec2(1.0 / 128.0)), 0.00008);
    float sum = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            ivec2 texel = center + ivec2(i, j);
            if (any(lessThan(texel, ivec2(0))) || any(greaterThanEqual(texel, size))) {
                sum += 1.0;
                continue;
            }
            vec2 delta = vec2(texel) + 0.5 - texelPosition;
            // At a facet join the receiver and the winning caster can be
            // different planes. Require occlusion at both ends of this tap.
            // A coplanar tap has the same depth offset in either direction.
            vec2 casterSlope = texelFetch(caster_slope_map, texel, 0).rg;
            float offset = min(dot(depthPerTexel, delta), dot(casterSlope, delta));
            float receiverDepth = clamp(uv.z + offset, 0.0, 1.0);
            sum += step(receiverDepth - tolerance, texelFetch(shadow_map, texel, 0).r);
        }
    }
    return sum / 9.0;
}
#endif

vec2 wrapped_uv(vec2 tuv) {
    vec2 mirrored = 1.0-abs(1.0-mod(tuv,2.0));
    if (wrap_mode.x > 1.5) tuv.x = mirrored.x;
    else if (wrap_mode.x < 0.5) tuv.x = clamp(tuv.x,0.0,1.0);
    if (wrap_mode.y > 1.5) tuv.y = mirrored.y;
    else if (wrap_mode.y < 0.5) tuv.y = clamp(tuv.y,0.0,1.0);
    return tuv;
}
// Triplanar (wave19 A05): sample the three world-axis planes
// (X: zy, Y: xz, Z: xy) at world_pos*scale, blend by
// |geo normal|^blend. Zero-weight planes are skipped (uniform-ish
// weights still vary per fragment; texture() derivatives stay valid
// because the branch is on the weight, and skipped planes would
// contribute exactly 0). Wrap modes apply per plane as for UVs.
vec3 tri_weights(vec3 n) {
    vec3 w = pow(abs(n), vec3(triplanar_blend));
    return w / max(w.x + w.y + w.z, 1e-12);
}
vec4 tri_sample(sampler2D map, vec3 w) {
    vec3 p = world_pos * triplanar_scale;
    vec4 c = vec4(0.0);
    float used = 0.0;
    if (w.x > 0.001) { c += w.x * texture(map, wrapped_uv(p.zy)); used += w.x; }
    if (w.y > 0.001) { c += w.y * texture(map, wrapped_uv(p.xz)); used += w.y; }
    if (w.z > 0.001) { c += w.z * texture(map, wrapped_uv(p.xy)); used += w.z; }
    return c / max(used, 1e-12);
}
vec4 sample_map(sampler2D map, vec2 tuv, vec3 w) {
    return triplanar_on ? tri_sample(map, w) : texture(map, tuv);
}
// Procedural node factor (CPU twin: ProceduralNode.factor).
vec3 proc_hash3(vec3 p) {
    p = vec3(dot(p, vec3(127.1, 311.7, 74.7)),
             dot(p, vec3(269.5, 183.3, 246.1)),
             dot(p, vec3(113.5, 271.9, 124.6)));
    return fract(sin(p) * 43758.5453);
}
float proc_factor() {
    vec3 p = (world_pos + proc_offset) * proc_scale;
    if (proc_distortion != 0.0)
        p += proc_distortion * (vec3(grain(p + 11.3), grain(p + 27.7),
                                     grain(p + 43.1)) - 0.5);
    if (proc_kind == 1)  // checker
        return mod(floor(p.x) + floor(p.y) + floor(p.z), 2.0);
    if (proc_kind == 2)  // wave bands along +X
        return 0.5 - 0.5 * cos(6.2831853 * p.x);
    if (proc_kind == 3) {  // voronoi cell-edge distance (F2-F1)
        vec3 cell = floor(p);
        float f1 = 1e9, f2 = 1e9;
        for (int i = -1; i <= 1; i++)
        for (int j = -1; j <= 1; j++)
        for (int k = -1; k <= 1; k++) {
            vec3 c = cell + vec3(float(i), float(j), float(k));
            float d = length(c + proc_hash3(c) - p);
            f2 = min(f2, max(f1, d));
            f1 = min(f1, d);
        }
        return clamp((f2 - f1) * 1.5, 0.0, 1.0);
    }
    float total = 0.0, amp = 0.5, norm = 0.0;  // noise fbm
    vec3 q = p;
    for (int i = 0; i < 8; i++) {
        if (i >= proc_detail) break;
        total += amp * grain(q);
        norm += amp;
        amp *= 0.5;
        q *= 2.0;
    }
    return clamp(total / norm, 0.0, 1.0);
}
// Surface-gradient bump from the procedural factor's screen
// derivatives (Mikkelsen): no tangent frame needed.
vec3 proc_bump_normal(vec3 n, float f, float strength) {
    vec3 dpx = dFdx(world_pos), dpy = dFdy(world_pos);
    vec3 r1 = cross(dpy, n), r2 = cross(n, dpx);
    float det = dot(dpx, r1);
    vec3 grad = sign(det) * (dFdx(f) * r1 + dFdy(f) * r2);
    return normalize(abs(det) * n - strength * grad);
}
vec3 srgb_decode(vec3 c) {
    return mix(c/12.92,pow((c+0.055)/1.055,vec3(2.4)),step(vec3(0.04045),c));
}
// Tangent-space normal via the cotangent frame of the UV derivatives:
// no tangent attribute needed, correct for any UV-mapped triangle.
vec3 perturb_normal(vec3 n, vec2 tuv, float strength) {
    vec3 q0 = dFdx(world_pos), q1 = dFdy(world_pos);
    vec2 st0 = dFdx(tuv), st1 = dFdy(tuv);
    vec3 s = normalize(q0*st1.t - q1*st0.t + 1e-12);
    vec3 t = normalize(-q0*st1.s + q1*st0.s + 1e-12);
    vec3 ts = texture(normal_map,tuv).rgb*2.0-1.0;
    ts.xy *= strength;
    return normalize(mat3(s,t,n)*ts);
}
// Triplanar tangent-space normal, whiteout blend (Golus): each
// plane's tangent normal is reoriented onto the geometric normal,
// then blended by the triplanar weights. Back-facing planes mirror
// (standard triplanar limit, documented in Material).
vec3 tri_normal(vec3 n, vec3 w, float strength) {
    vec3 p = world_pos * triplanar_scale;
    vec3 tx = texture(normal_map, wrapped_uv(p.zy)).rgb*2.0-1.0;
    vec3 ty = texture(normal_map, wrapped_uv(p.xz)).rgb*2.0-1.0;
    vec3 tz = texture(normal_map, wrapped_uv(p.xy)).rgb*2.0-1.0;
    tx.xy *= strength; ty.xy *= strength; tz.xy *= strength;
    tx = vec3(tx.xy + n.zy, abs(tx.z) * n.x);
    ty = vec3(ty.xy + n.xz, abs(ty.z) * n.y);
    tz = vec3(tz.xy + n.xy, abs(tz.z) * n.z);
    return normalize(tx.zyx * w.x + ty.xzy * w.y + tz.xyz * w.z);
}

#ifndef ASHEN_PIXEL_COMPAT
void main() {
    // visibility() runs only when the sun can contribute
    // (nl > 0 and power > 0) -- back-facing fragments skip it.
    vec3 shadow_uv = light_clip * 0.5 + 0.5;  // sun proj is ortho: w == 1
    if (mirror_pass && (world_pos.z < plane_z+.002 || reflectivity > 0.0)) discard;
    vec3 n = world_normal*inversesqrt(dot(world_normal,world_normal));
    vec3 n_geo = n;  // unperturbed, for the shadow gradient
    vec3 eye_delta = eye-world_pos;
    float eye_dist = length(eye_delta);
    vec3 v = eye_delta/eye_dist;
    bool has_maps = textured || has_emissive_map || has_normal_map
                    || has_ao_map || has_alpha_map || has_roughness_map
                    || has_metallic_map;
    vec2 tuv = has_maps ? wrapped_uv(tex_uv) : tex_uv;
    vec3 tri_w = triplanar_on ? tri_weights(n_geo) : vec3(0.0);
    float variation = 0.0;
    if (material.z != 0.0)
        variation = material.z * (.55*(grain(world_pos*2.5)-.5)+.38*(grain(world_pos*18.0)-.5));
    vec3 base = albedo*(1.0+variation);
    float alpha_final = pbr_a_v.x;
    if (textured) {
        vec4 texel = sample_map(albedo_map,tuv,tri_w);
        base *= albedo_srgb ? srgb_decode(texel.rgb) : texel.rgb;
        alpha_final *= texel.a;
    }
    if (has_alpha_map) alpha_final *= sample_map(alpha_map,tuv,tri_w).r;
    if (alpha_mode == 1 && alpha_final < pbr_a_v.w) discard;
    if (has_normal_map && pbr_b_v.y > 0.0)
        n = triplanar_on ? tri_normal(n_geo,tri_w,pbr_b_v.y)
                         : perturb_normal(n,tuv,pbr_b_v.y);
    // Roughness/metallic: scalar x glTF ORM channel (g/b; a
    // 1-channel map expands to the same value in every channel).
    float rough = material.x, metal = material.y;
    if (has_roughness_map)
        rough = clamp(rough * sample_map(roughness_map,tuv,tri_w).g, 0.0, 1.0);
    if (has_metallic_map)
        metal = clamp(metal * sample_map(metallic_map,tuv,tri_w).b, 0.0, 1.0);
    if (proc_on) {
        float f = proc_factor();
        base *= mix(proc_color_a, proc_color_b, f);
        if (proc_rough.x >= 0.0) rough = mix(proc_rough.x, proc_rough.y, f);
        if (proc_metal.x >= 0.0) metal = mix(proc_metal.x, proc_metal.y, f);
        if (proc_bump != 0.0) n = proc_bump_normal(n, f, proc_bump);
    }
    float nl = max(dot(n,light_dir),0.0);
    float ao = occlusion_v;
    if (has_ao_map) ao *= mix(1.0,sample_map(ao_map,tuv,tri_w).r,pbr_b_v.z);
    vec3 sky = mix(vec3(.50,.43,.39), vec3(.81,.94,1.13), .5+.5*n.z);
    vec3 radiance = ao*ambient*sky*base;
    if (nl > 0.0 && power > 0.0) {
        float lit = shadows_on ? visibility(shadow_uv, shadow_grad) : 1.0;
        vec3 hv = light_dir+v;
        vec3 half_angle = hv*inversesqrt(dot(hv,hv));
        float ndh = max(dot(n,half_angle),0.0);
        // ndh<=0.05: shine <= 0.05^5 ~ 3e-7 (roughest exponent),
        // far below 1 LSB; skip exp2/log2 there (wave16).
        float shine = ndh > 0.05 ? exp2(log2(ndh)
            * mix(170.0,5.0,rough*rough)) : 0.0;
        vec3 spec = mix(vec3(.055),base,metal) * (1.0-.72*rough) * shine;
        radiance += lit*power*light_color*(base*nl+spec*nl*2.8);
    }
    if (metal != 0.0) {
        float ndv = 1.0-max(dot(n,v),0.0);
        radiance += ao*metal * (.08+.28*ndv*ndv*ndv)*sky*base;
    }
    vec3 emissive = emissive_v * pbr_a_v.z;
    if (has_emissive_map && pbr_a_v.z != 0.0) {
        vec3 et = sample_map(emissive_map,tuv,tri_w).rgb;
        emissive *= emissive_srgb ? srgb_decode(et) : et;
    }
    radiance += emissive;
    vec3 tonemapped = 1.0-exp(-max(radiance,vec3(0)));
    // x^(1/2.2) as sqrt(x)*cubic(sqrt(x)): max error 0.0042 over
    // [0,1] (~1 LSB), cheaper than exp2/log2 on llvmpipe.
    vec3 ts = sqrt(tonemapped);
    vec3 rgb = ts*(1.259852+ts*(-0.629925+ts*(0.591581-0.222326*ts)));
    if (fog_density != 0.0)
        rgb = mix(horizon,rgb,exp(-fog_density*eye_dist));
    float transmission_mix = 0.0;
    if (transmission_on && pbr_a_v.y > 0.0) {
        float ior = max(pbr_b_v.x,1.0);
        vec3 refr = refract(-v,n,1.0/ior);
        vec2 suv = gl_FragCoord.xy / viewport_px;
        vec2 offset = vec2(dot(refr,cam_right),dot(refr,cam_up)) * pbr_b_v.w * 0.06;
        vec3 behind = textureLod(scene_map,clamp(suv+offset,vec2(.002),vec2(.998)),
                                 rough*4.0).rgb;
        vec3 tint = pow(mix(vec3(1.0),attenuation_v,
                            1.0-exp(-pbr_b_v.w*1.5)),vec3(1.0/2.2));
        float f0 = pow((ior-1.0)/(ior+1.0),2.0);
        float fresnel = f0 + (1.0-f0)*pow(1.0-max(dot(n,v),0.0),5.0);
        transmission_mix = pbr_a_v.y*(1.0-fresnel);
        rgb = mix(rgb,behind*tint,transmission_mix);
    }
    if (!mirror_pass && mirror_enabled && reflectivity > 0.0) {
        vec2 pos = world_pos.xy;
        float d = eye_dist;
        float w1 = sin(pos.y*4.3 + pos.x*.69 + surface_time*1.4);
        float w2 = sin(pos.y*11.7 - pos.x*1.4 - surface_time*1.85);
        vec2 uv = gl_FragCoord.xy / viewport_px;
        vec2 ripple = vec2(.0018*(w1+w2*.44), .0052*(w1+w2*.62))/(1.0+.025*d);
        vec3 reflected = texture(mirror_map,clamp(uv+ripple,vec2(.002),vec2(.998))).rgb;
        float grazing = pow(1.0-abs(dot(n,v)),2.0);
        rgb = mix(rgb,reflected,reflectivity*(.20+.79*grazing));
    }
    float out_alpha = alpha_mode == 2 ? mix(alpha_final,1.0,transmission_mix) : 1.0;
    out_color = vec4(rgb,out_alpha);
}
#else
// Upstream (git HEAD) main, verbatim: exact pow tonemap/shine/rim,
// normalize(), unconditional grain/fog, no maps/emissive/AO/PBR extras.
void main() {
    float lit = visibility();
    if (mirror_pass && (world_pos.z < plane_z+.002 || reflectivity > 0.0)) discard;
    vec3 n = normalize(world_normal);
    vec3 v = normalize(eye-world_pos);
    float nl = max(dot(n,light_dir),0.0);
    float variation = material.z * (.55*(grain(world_pos*2.5)-.5)+.38*(grain(world_pos*18.0)-.5));
    vec3 base = albedo*(1.0+variation);
    vec3 sky = mix(vec3(.50,.43,.39), vec3(.81,.94,1.13), .5+.5*n.z);
    vec3 half_angle = normalize(light_dir+v);
    float shine = pow(max(dot(n,half_angle),0.0), mix(170.0,5.0,material.x*material.x));
    vec3 spec = mix(vec3(.055),base,material.y) * (1.0-.72*material.x) * shine;
    float rim = pow(1.0-max(dot(n,v),0.0), 3.0);
    vec3 radiance = ambient*sky*base + lit*power*light_color*(base*nl+spec*nl*2.8);
    radiance += material.y * (.08+.28*rim)*sky*base;
    vec3 rgb = pow(1.0-exp(-max(radiance,vec3(0))), vec3(1.0/2.2));
    rgb = mix(horizon,rgb,exp(-fog_density*length(eye-world_pos)));
    if (!mirror_pass && mirror_enabled && reflectivity > 0.0) {
        vec2 pos = world_pos.xy;
        float d = length(eye-world_pos);
        float w1 = sin(pos.y*4.3 + pos.x*.69 + surface_time*1.4);
        float w2 = sin(pos.y*11.7 - pos.x*1.4 - surface_time*1.85);
        vec2 uv = gl_FragCoord.xy / viewport_px;
        vec2 ripple = vec2(.0018*(w1+w2*.44), .0052*(w1+w2*.62))/(1.0+.025*d);
        vec3 reflected = texture(mirror_map,clamp(uv+ripple,vec2(.002),vec2(.998))).rgb;
        float grazing = pow(1.0-abs(dot(n,v)),2.0);
        rgb = mix(rgb,reflected,reflectivity*(.20+.79*grazing));
    }
    out_color = vec4(rgb,1);
}
#endif
