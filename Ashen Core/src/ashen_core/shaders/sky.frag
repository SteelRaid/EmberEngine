#version 330
#ifndef ASHEN_PIXEL_COMPAT
layout(early_fragment_tests) in;
#endif
in vec3 ray_dir;
#ifdef ASHEN_PIXEL_COMPAT
in vec2 screen_pos;
uniform mat4 inverse_camera;
uniform vec3 eye;
#endif
uniform vec3 horizon, zenith, light_dir;
uniform bool sun_disc_on;
out vec4 out_color;
#ifndef ASHEN_PIXEL_COMPAT
void main() {
    vec3 ray = ray_dir*inversesqrt(dot(ray_dir,ray_dir));
    float grad_s = sqrt(max(ray.z,0.0));
    float grad = grad_s*(0.649093+grad_s*(0.741819
        +grad_s*(-0.609581+0.219411*grad_s)));
    vec3 sky = mix(horizon,zenith,grad);
    float sun = max(dot(ray,light_dir),0.0);
    if (sun_disc_on && sun > 0.7) {
        float s2 = sun*sun;
        float s4 = s2*s2;
        float s8 = s4*s4;
        sky += vec3(.25,.17,.08)*(s8*s8*s8)
             + vec3(.6,.51,.32)*smoothstep(.9994,.99983,sun);
    }
    out_color = vec4(sky,1.0);
}
#else
// Upstream (git HEAD) sky, verbatim: per-fragment inverse-camera ray,
// pow gradient and pow sun glow, no sun-disc gate.
void main() {
    vec4 far_point = inverse_camera*vec4(screen_pos,1,1);
    vec3 ray = normalize(far_point.xyz/far_point.w-eye);
    vec3 sky = mix(horizon,zenith,pow(max(0.0,ray.z),.58));
    float sun = max(dot(ray,light_dir),0.0);
    sky += vec3(.25,.17,.08)*pow(sun,24.0)+vec3(.6,.51,.32)*smoothstep(.9994,.99983,sun);
    out_color = vec4(sky,1.0);
}
#endif
