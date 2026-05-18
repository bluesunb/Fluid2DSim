#include <metal_stdlib>
using namespace metal;

struct Params {
    int   width;
    int   height;
    float dt;

    float viscosity;
    float gravity;
    float buoyancy;

    float density_decay;
    float velocity_damping;
    float density_threshold;
    float velocity_threshold;
};

inline int idx(int x, int y, int width) {
    return y * width + x;
}

inline int clampi(int v, int lo, int hi) {
    return max(lo, min(v, hi));
}

inline float sample_scalar(device float* field, float x, float y, constant Params& p) {
    x = clamp(x, 0.0f, float(p.width - 1));
    y = clamp(y, 0.0f, float(p.height - 1));

    int x0 = int(x);
    int y0 = int(y);
    int x1 = min(x0 + 1, p.width - 1);
    int y1 = min(y0 + 1, p.height - 1);

    float tx = x - float(x0);
    float ty = y - float(y0);

    float v00 = field[idx(x0, y0, p.width)];
    float v10 = field[idx(x1, y0, p.width)];
    float v01 = field[idx(x0, y1, p.width)];
    float v11 = field[idx(x1, y1, p.width)];

    float v0 = mix(v00, v10, tx);
    float v1 = mix(v01, v11, tx);

    return mix(v0, v1, ty);
}

inline float2 sample_vec2(device float2* field, float x, float y, constant Params& p) {
    x = clamp(x, 0.0f, float(p.width - 1));
    y = clamp(y, 0.0f, float(p.height - 1));

    int x0 = int(x);
    int y0 = int(y);
    int x1 = min(x0 + 1, p.width - 1);
    int y1 = min(y0 + 1, p.height - 1);

    float tx = x - float(x0);
    float ty = y - float(y0);

    float2 v00 = field[idx(x0, y0, p.width)];
    float2 v10 = field[idx(x1, y0, p.width)];
    float2 v01 = field[idx(x0, y1, p.width)];
    float2 v11 = field[idx(x1, y1, p.width)];

    float2 v0 = mix(v00, v10, tx);
    float2 v1 = mix(v01, v11, tx);

    return mix(v0, v1, ty);
}

kernel void apply_body_forces(
    device float2*   velocity [[buffer(0)]],
    device float*    density [[buffer(1)]],
    constant Params& p [[buffer(2)]],
    uint2            gid [[thread_position_in_grid]] // gid: (x, y)
) {
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= p.width || y >= p.height)
        return;

    int i = idx(x, y, p.width);
    velocity[i].y += p.gravity * p.dt;               // Apply gravity
    velocity[i].y -= p.buoyancy * p.dt * density[i]; // Apply buoyancy
}

// ================= Velocity Kernels =================

kernel void copy_velocity(
    device float2*   src [[buffer(0)]],
    device float2*   dst [[buffer(1)]],
    constant Params& p [[buffer(2)]],
    uint2            gid [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);

    if (x >= p.width || y >= p.height)
        return;

    int i  = idx(x, y, p.width);
    dst[i] = float2(src[i]);
}

kernel void diffuse_velocity(
    device float2*   velocity [[buffer(0)]],
    device float2*   next_velocity [[buffer(1)]],
    device float2*   source_velocity [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint2            gid [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);

    if (x >= p.width || y >= p.height)
        return;

    int x0 = clampi(x - 1, 0, p.width - 1);
    int x1 = clampi(x + 1, 0, p.width - 1);
    int y0 = clampi(y - 1, 0, p.height - 1);
    int y1 = clampi(y + 1, 0, p.height - 1);

    int   i = idx(x, y, p.width);
    float a = p.dt * p.viscosity;

    float2 sum_neighbors = velocity[idx(x0, y, p.width)] + velocity[idx(x1, y, p.width)] +
        velocity[idx(x, y0, p.width)] + velocity[idx(x, y1, p.width)];

    next_velocity[i] = (source_velocity[i] + a * sum_neighbors) / (1.0f + 4.0f * a);
}

kernel void advect_velocity(
    device float2*   velocity [[buffer(0)]],
    device float2*   next_velocity [[buffer(1)]],
    constant Params& p [[buffer(2)]],
    uint2            gid [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);

    if (x >= p.width || y >= p.height)
        return;

    int i = idx(x, y, p.width);

    // Backtrace to find the source position
    float2 vel      = velocity[i];
    float2 prev_pos = float2(float(x), float(y)) - vel * p.dt;

    // Sample the velocity at the source position
    next_velocity[i] = sample_vec2(velocity, prev_pos.x, prev_pos.y, p);
}

// ================ Divergence Kernels =================

kernel void solve_divergence(
    device float2*   velocity [[buffer(0)]],
    device float*    divergence [[buffer(1)]],
    constant Params& p [[buffer(2)]],
    uint2            gid [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);

    if (x >= p.width || y >= p.height)
        return;

    int x0 = clampi(x - 1, 0, p.width - 1);
    int x1 = clampi(x + 1, 0, p.width - 1);
    int y0 = clampi(y - 1, 0, p.height - 1);
    int y1 = clampi(y + 1, 0, p.height - 1);

    int i = idx(x, y, p.width);

    float du_dx = 0.5f * (velocity[idx(x1, y, p.width)] - velocity[idx(x0, y, p.width)]).x;
    float dv_dy = 0.5f * (velocity[idx(x, y1, p.width)] - velocity[idx(x, y0, p.width)]).y;

    divergence[i] = du_dx + dv_dy;
}

// ================= Density Kernels =================

kernel void clear_scalar(
    device float*    field [[buffer(0)]],
    constant Params& p [[buffer(1)]],
    uint2            gid [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);

    if (x >= p.width || y >= p.height)
        return;

    field[idx(x, y, p.width)] = 0.0f;
}

kernel void advect_density(
    device float*    density [[buffer(0)]],
    device float*    next_density [[buffer(1)]],
    device float2*   velocity [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint2            gid [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);

    if (x >= p.width || y >= p.height)
        return;

    int i = idx(x, y, p.width);

    // Backtrace to find the source position
    float2 vel      = velocity[i];
    float2 prev_pos = float2(float(x), float(y)) - vel * p.dt;

    // Sample the density at the source position
    next_density[i] = sample_scalar(density, prev_pos.x, prev_pos.y, p);
}

// ================= Pressure Kernels =================

kernel void solve_pressure(
    device float*    pressure [[buffer(0)]],
    device float*    next_pressure [[buffer(1)]],
    device float*    divergence [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint2            gid [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);

    if (x >= p.width || y >= p.height)
        return;

    int x0 = clampi(x - 1, 0, p.width - 1);
    int x1 = clampi(x + 1, 0, p.width - 1);
    int y0 = clampi(y - 1, 0, p.height - 1);
    int y1 = clampi(y + 1, 0, p.height - 1);

    int i = idx(x, y, p.width);

    float p_sum = pressure[idx(x0, y, p.width)] + pressure[idx(x1, y, p.width)] +
        pressure[idx(x, y0, p.width)] + pressure[idx(x, y1, p.width)];

    next_pressure[i] = (p_sum - divergence[i]) * 0.25f; // Jacobi iteration
}

kernel void subtract_pressure_gradient(
    device float2*   velocity [[buffer(0)]],
    device float*    pressure [[buffer(1)]],
    constant Params& p [[buffer(2)]],
    uint2            gid [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);

    if (x >= p.width || y >= p.height)
        return;

    int x0 = clampi(x - 1, 0, p.width - 1);
    int x1 = clampi(x + 1, 0, p.width - 1);
    int y0 = clampi(y - 1, 0, p.height - 1);
    int y1 = clampi(y + 1, 0, p.height - 1);

    int i = idx(x, y, p.width);

    float dp_dx = 0.5f * (pressure[idx(x1, y, p.width)] - pressure[idx(x0, y, p.width)]);
    float dp_dy = 0.5f * (pressure[idx(x, y1, p.width)] - pressure[idx(x, y0, p.width)]);

    velocity[i] -= float2(dp_dx, dp_dy);
}

kernel void decay(
    device float2*   velocity [[buffer(0)]],
    device float*    density [[buffer(1)]],
    constant Params& p [[buffer(2)]],
    uint2            gid [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);

    if (x >= p.width || y >= p.height)
        return;

    int i = idx(x, y, p.width);

    // Apply decay and thresholding
    density[i] *= p.density_decay;
    velocity[i] *= p.velocity_damping;

    if (density[i] < p.density_threshold)
        density[i] = 0.0f;

    if (length(velocity[i]) < p.velocity_threshold)
        velocity[i] = float2(0.0f);
}