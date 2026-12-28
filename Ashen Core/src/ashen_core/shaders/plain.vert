#version 330
in vec3 point;
in vec3 normal;
in vec3 pigment;
in vec3 finish;
in float mirror;
flat out float reflectivity;
uniform mat4 camera_matrix;
uniform mat4 sun_matrix;
out vec3 world_pos;
out vec3 world_normal;
flat out vec3 albedo;
flat out vec3 material;
// Keep the receiver position on the covered triangle at multisample edges.
centroid out vec3 light_clip;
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
    light_clip = (sun_matrix * vec4(point, 1.0)).xyz;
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
