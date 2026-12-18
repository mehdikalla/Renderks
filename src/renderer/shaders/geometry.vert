#version 330 core

in vec3 in_position;
in vec3 in_normal;

uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_cam_pos;
out vec3 v_cam_normal;

void main() {
    vec4 cam_pos = u_view * vec4(in_position, 1.0);
    v_cam_pos = cam_pos.xyz;
    v_cam_normal = mat3(u_view) * in_normal;
    gl_Position = u_proj * cam_pos;
}
