#version 330
layout(early_fragment_tests) in;
layout(location = 0) out float caster_depth;
layout(location = 1) out vec2 caster_slope;

void main() {
    // Per-texel caster data for visibility(): exact f32 depth in
    // an R32F target and geometric slope in RG16F (half precision
    // is ~2^-11 relative; tiny slopes contribute <1e-4 depth).
    // Split targets let visibility() textureGather each channel;
    // total fetch/write bandwidth is the same 8 bytes/texel as
    // the old packed RG32F. Window XY is in shadow texels and
    // window Z has the stored depth scale.
    caster_depth = gl_FragCoord.z;
    caster_slope = clamp(vec2(dFdx(gl_FragCoord.z),
                              dFdy(gl_FragCoord.z)),
                         vec2(-1.0), vec2(1.0));
}
