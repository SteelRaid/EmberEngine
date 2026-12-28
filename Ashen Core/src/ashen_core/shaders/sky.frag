#version 330
layout(early_fragment_tests) in;
in vec3 ray_dir;
uniform vec3 horizon, zenith, light_dir;
uniform bool sun_disc_on;
out vec4 out_color;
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
