"""GLSL 330 shaders. Lighting is done in linear space, output is gamma-encoded."""

MESH_VS = """
#version 330
uniform mat4 u_proj;
uniform mat4 u_view;
uniform mat4 u_model;
uniform mat3 u_normal;
in vec3 in_pos;
in vec3 in_norm;
in vec2 in_uv;
in vec4 in_col;
out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_col;
void main() {
    vec4 w = u_model * vec4(in_pos, 1.0);
    v_world = w.xyz;
    v_normal = u_normal * in_norm;
    v_uv = in_uv;
    v_col = in_col;
    gl_Position = u_proj * u_view * w;
}
"""

MESH_FS = """
#version 330
uniform vec4 u_color;
uniform sampler2D u_tex;
uniform bool u_use_tex;
uniform bool u_double_sided;
uniform vec3 u_light_dir;
uniform vec3 u_eye;
uniform float u_depth;
uniform float u_specular;
uniform float u_shininess;
uniform float u_emissive;
uniform vec3 u_rim_color;
in vec3 v_world;
in vec3 v_normal;
in vec2 v_uv;
in vec4 v_col;
out vec4 f_color;
void main() {
    vec4 base = u_color * v_col;
    if (u_use_tex) {
        vec4 t = texture(u_tex, v_uv);
        base *= vec4(pow(t.rgb, vec3(2.2)), t.a);
    }
    if (base.a < 0.4) discard;

    vec3 N = normalize(v_normal);
    vec3 V = normalize(u_eye - v_world);
    if (u_double_sided && dot(N, V) < 0.0) N = -N;
    vec3 L = normalize(u_light_dir);

    float diff = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), u_shininess) * u_specular * step(0.0, dot(N, L));
    float hemi = 0.5 + 0.5 * N.y;
    vec3 ambient = mix(vec3(0.04, 0.05, 0.08), vec3(0.18, 0.22, 0.30), hemi);
    float fill = max(dot(N, V), 0.0) * 0.15;
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.45;

    vec3 c = base.rgb * (ambient + diff * vec3(1.0, 0.97, 0.92) + fill + u_emissive)
           + spec * vec3(1.0) + rim * u_rim_color;

    // Things deeper in the room get a little darker: a strong depth cue.
    float depth = clamp(-v_world.z / u_depth, 0.0, 1.0);
    c *= mix(1.0, 0.55, depth);
    f_color = vec4(pow(c, vec3(1.0 / 2.2)), 1.0);
}
"""

ROOM_VS = """
#version 330
uniform mat4 u_proj;
uniform mat4 u_view;
in vec3 in_pos;
in vec3 in_norm;
out vec3 v_world;
out vec3 v_normal;
void main() {
    v_world = in_pos;
    v_normal = in_norm;
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
}
"""

ROOM_FS = """
#version 330
#define MAX_CASTERS 16
uniform vec2 u_half;
uniform float u_depth;
uniform vec3 u_cells;
uniform vec3 u_grid_color;
uniform vec3 u_light_dir;
uniform vec4 u_casters[MAX_CASTERS];
uniform int u_ncasters;
in vec3 v_world;
in vec3 v_normal;
out vec4 f_color;

float softShadow(vec3 P) {
    vec3 L = normalize(u_light_dir);
    float shadow = 0.0;
    for (int i = 0; i < MAX_CASTERS; i++) {
        if (i >= u_ncasters) break;
        vec3 C = u_casters[i].xyz;
        float r = u_casters[i].w;
        vec3 toC = C - P;
        float t = dot(toC, L);
        if (t <= 0.0) continue;
        float d = length(toC - t * L);
        float soft = r * 0.35 + t * 0.12;  // penumbra widens with distance
        float s = 1.0 - smoothstep(r - soft, r + soft, d);
        s *= clamp(1.0 - t / (u_depth * 1.5), 0.0, 1.0);
        shadow = max(shadow, s);
    }
    return shadow;
}

void main() {
    vec3 P = v_world;
    vec3 N = normalize(v_normal);

    // Grid coordinates: whole numbers land exactly on the room's edges.
    vec3 g = (P - vec3(-u_half, -u_depth)) / vec3(2.0 * u_half, u_depth) * u_cells;
    vec2 q = abs(N.z) > 0.5 ? g.xy : (abs(N.x) > 0.5 ? g.zy : g.xz);
    vec2 fw = max(fwidth(q), vec2(1e-5));
    vec2 d = abs(fract(q + 0.5) - 0.5) / fw;
    float line = 1.0 - clamp(min(d.x, d.y) - 0.35, 0.0, 1.0);

    float depthFrac = clamp(-P.z / u_depth, 0.0, 1.0);

    // Darken where walls meet (cheap ambient occlusion).
    vec3 dist = vec3(u_half.x - abs(P.x), u_half.y - abs(P.y), P.z + u_depth);
    dist += abs(N) * 1e4;  // ignore the wall we are on
    float corner = min(min(dist.x, dist.y), dist.z);
    float ao = mix(0.45, 1.0, smoothstep(0.0, min(u_half.x, u_half.y) * 0.35, corner));

    vec3 L = normalize(u_light_dir);
    float lambert = max(dot(N, L), 0.0);
    float spill = exp(-depthFrac * 2.0);  // light spilling in through the "window"
    vec3 wall = vec3(0.006, 0.008, 0.018) * (0.5 + 1.5 * spill) + vec3(0.008, 0.009, 0.014) * lambert;
    vec3 grid = u_grid_color * line * mix(0.9, 0.25, depthFrac);

    float shadow = softShadow(P);
    vec3 c = (wall * ao + grid * mix(1.0, 0.75, 1.0 - ao)) * (1.0 - 0.65 * shadow);
    f_color = vec4(pow(c, vec3(1.0 / 2.2)), 1.0);
}
"""
