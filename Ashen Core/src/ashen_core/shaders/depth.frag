#version 330
#ifndef ASHEN_PIXEL_COMPAT
layout(early_fragment_tests) in;
#endif
layout(location = 0) out vec2 caster_slope;

void main() {
    // Caster slope for visibility(): geometric slope in RG16F
    // (half precision is ~2^-11 relative; tiny slopes contribute
    // <1e-4 depth).  Caster depth is read from the shadow depth
    // texture itself (wave27: no duplicate R32F target).  Window
    // XY is in shadow texels and window Z has the stored depth
    // scale.
    caster_slope = clamp(vec2(dFdx(gl_FragCoord.z),
                              dFdy(gl_FragCoord.z)),
                         vec2(-1.0), vec2(1.0));
}
