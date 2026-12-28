#version 330
uniform mat4 inverse_camera;
uniform vec3 eye;
out vec3 ray_dir;
#ifdef ASHEN_PIXEL_COMPAT
out vec2 screen_pos;
#endif
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2)*2.0-1.0;
    // Unnormalised ray to the far plane is affine in screen space,
    // so interpolating the 3 corner rays is exact and the fragment
    // shader skips a mat4 multiply + divide per pixel.
    vec4 far_point = inverse_camera*vec4(p,1,1);
    ray_dir = far_point.xyz/far_point.w-eye;
#ifdef ASHEN_PIXEL_COMPAT
    screen_pos = p;
    gl_Position = vec4(p,0,1);
#else
    gl_Position = vec4(p,1,1);
#endif
}
