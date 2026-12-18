#version 330 core

in vec3 v_cam_pos;
in vec3 v_cam_normal;

uniform vec3 u_seg_color;

layout(location = 0) out vec4 out_depth_alpha;
layout(location = 1) out vec4 out_normal;
layout(location = 2) out vec4 out_seg;

void main() {
    float n_len = length(v_cam_normal);
    vec3 n = (n_len > 1e-6) ? (v_cam_normal / n_len) : vec3(0.0, 0.0, 1.0);
    out_depth_alpha = vec4(-v_cam_pos.z, 0.0, 0.0, 1.0);
    out_normal = vec4(n * 0.5 + 0.5, 1.0);
    out_seg = vec4(u_seg_color, 1.0);
}
