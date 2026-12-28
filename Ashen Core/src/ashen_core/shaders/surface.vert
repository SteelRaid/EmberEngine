#version 330
in vec3 point;
in vec3 normal;
in vec3 pigment;
in vec3 finish;
in float mirror;
in vec2 uv;
in vec3 emissive_in;
in vec4 pbr_a;   // alpha, transmission, emissive_strength, alpha_cutoff
in vec4 pbr_b;   // ior, normal_strength, ao_strength, thickness
in vec3 attenuation_in;
in float occlusion_in;
out vec2 tex_uv;
#ifdef ASHEN_PIXEL_COMPAT
out float reflectivity;
#else
flat out float reflectivity;
#endif
uniform mat4 camera_matrix;
uniform mat4 sun_matrix;
out vec3 world_pos;
out vec3 world_normal;
#ifdef ASHEN_PIXEL_COMPAT
out vec3 albedo;
out vec3 material;
#else
flat out vec3 albedo;
flat out vec3 material;
#endif
flat out vec3 emissive_v;
flat out vec4 pbr_a_v;
flat out vec4 pbr_b_v;
flat out vec3 attenuation_v;
flat out float occlusion_v;
// Keep the receiver position on the covered triangle at multisample edges.
#ifdef ASHEN_PIXEL_COMPAT
centroid out vec4 light_clip;
#else
centroid out vec3 light_clip;
#endif
uniform vec3 shadow_grad_u, shadow_grad_v;
uniform vec4 shadow_grad_w;
uniform float shadow_grad_k;
out vec2 shadow_grad;
void main() {
    world_pos = point;
    world_normal = normal;
    albedo = pigment;
    material = finish;
    reflectivity = mirror;
    tex_uv = uv;
    emissive_v = emissive_in;
    pbr_a_v = pbr_a;
    pbr_b_v = pbr_b;
    attenuation_v = attenuation_in;
    occlusion_v = occlusion_in;
#ifdef ASHEN_PIXEL_COMPAT
    light_clip = sun_matrix * vec4(point, 1.0);
#else
    light_clip = (sun_matrix * vec4(point, 1.0)).xyz;
#endif
    // Receiver depth gradient per shadow texel (see visibility()):
    // per-vertex from the vertex normal, interpolated -- the
    // fragment shader then needs no dots/division for it.
    float grad_t = dot(normal, shadow_grad_w.xyz);
    shadow_grad = abs(grad_t) > shadow_grad_w.w
        ? vec2(dot(normal, shadow_grad_u), dot(normal, shadow_grad_v))
              * (shadow_grad_k / grad_t)
        : vec2(0.0);
    gl_Position = camera_matrix * vec4(point, 1.0);
}
