// Plain-material surface: no maps, no emissive, no AO scaling.
// Flat material interpolants + vec3 light_clip instead of 34;
// identical shading math to surface.frag for plain groups.
#version 330
#if defined(ASHEN_NO_MIRROR) && !defined(ASHEN_PIXEL_COMPAT)
layout(early_fragment_tests) in;
#endif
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

uniform vec3 light_dir, light_color, eye, horizon;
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

#ifndef ASHEN_PIXEL_COMPAT
void main() {
    vec3 shadow_uv = light_clip * 0.5 + 0.5;  // sun proj is ortho: w == 1
#ifndef ASHEN_NO_MIRROR
    if (mirror_pass && (world_pos.z < plane_z+.002 || reflectivity > 0.0)) discard;
#endif
    vec3 n = world_normal*inversesqrt(dot(world_normal,world_normal));
    vec3 n_geo = n;
    vec3 eye_delta = eye-world_pos;
    float eye_dist = length(eye_delta);
    vec3 v = eye_delta/eye_dist;
    float nl = max(dot(n,light_dir),0.0);
    float variation = 0.0;
    if (material.z != 0.0) variation = material.z * (.55*(grain(world_pos*2.5)-.5)+.38*(grain(world_pos*18.0)-.5));
    vec3 base = albedo*(1.0+variation);
    vec3 sky = mix(vec3(.50,.43,.39), vec3(.81,.94,1.13), .5+.5*n.z);
    vec3 radiance = ambient*sky*base;
    if (nl > 0.0 && power > 0.0) {
        float lit = shadows_on ? visibility(shadow_uv, shadow_grad) : 1.0;
        vec3 hv = light_dir+v;
        vec3 half_angle = hv*inversesqrt(dot(hv,hv));
        float ndh = max(dot(n,half_angle),0.0);
        // ndh<=0.05: shine <= 0.05^5 ~ 3e-7 (roughest exponent),
        // far below 1 LSB; skip exp2/log2 there (wave16).
        float shine = ndh > 0.05 ? exp2(log2(ndh)
            * mix(170.0,5.0,material.x*material.x)) : 0.0;
        vec3 spec = mix(vec3(.055),base,material.y) * (1.0-.72*material.x) * shine;
        radiance += lit*power*light_color*(base*nl+spec*nl*2.8);
    }
    if (material.y != 0.0) {
        float ndv = 1.0-max(dot(n,v),0.0);
        radiance += material.y * (.08+.28*ndv*ndv*ndv)*sky*base;
    }
    vec3 tonemapped = 1.0-exp(-max(radiance,vec3(0)));
    // x^(1/2.2) as sqrt(x)*cubic(sqrt(x)): max error 0.0042 over
    // [0,1] (~1 LSB), cheaper than exp2/log2 on llvmpipe.
    vec3 ts = sqrt(tonemapped);
    vec3 rgb = ts*(1.259852+ts*(-0.629925+ts*(0.591581-0.222326*ts)));
    if (fog_density != 0.0) rgb = mix(horizon,rgb,exp(-fog_density*eye_dist));
#ifndef ASHEN_NO_MIRROR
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
#endif
    out_color = vec4(rgb,1);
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
