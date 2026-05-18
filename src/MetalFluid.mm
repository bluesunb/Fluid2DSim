#include "MetalFluid.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <SFML/System/Vector2.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <iostream>
#import <simd/simd.h>
#include <stdexcept>
#include <vector>

struct MetalParams {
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

struct MetalFluid::Impl {
    AppConfig& cfg;

    id<MTLDevice>       device  = nil;
    id<MTLCommandQueue> queue   = nil;
    id<MTLLibrary>      library = nil;

    id<MTLComputePipelineState> apply_body_forces          = nil;
    id<MTLComputePipelineState> copy_velocity              = nil;
    id<MTLComputePipelineState> diffuse_velocity           = nil;
    id<MTLComputePipelineState> advect_velocity            = nil;
    id<MTLComputePipelineState> solve_divergence           = nil;
    id<MTLComputePipelineState> clear_scalar               = nil;
    id<MTLComputePipelineState> advect_density             = nil;
    id<MTLComputePipelineState> solve_pressure             = nil;
    id<MTLComputePipelineState> subtract_pressure_gradient = nil;
    id<MTLComputePipelineState> decay                      = nil;

    id<MTLBuffer> density         = nil;
    id<MTLBuffer> next_density    = nil;
    id<MTLBuffer> pressure        = nil;
    id<MTLBuffer> next_pressure   = nil;
    id<MTLBuffer> divergence      = nil;
    id<MTLBuffer> velocity        = nil;
    id<MTLBuffer> next_velocity   = nil;
    id<MTLBuffer> source_velocity = nil;
    id<MTLBuffer> params          = nil;

    std::vector<float>        density_cpu;
    std::vector<float>        pressure_cpu;
    std::vector<float>        divergence_cpu;
    std::vector<sf::Vector2f> velocity_cpu;

    explicit Impl(AppConfig& cfg)
        : cfg(cfg)
        , density_cpu(cfg.width * cfg.height)
        , pressure_cpu(cfg.width * cfg.height)
        , divergence_cpu(cfg.width * cfg.height)
        , velocity_cpu(cfg.width * cfg.height) {
        device = MTLCreateSystemDefaultDevice();
        if (!device)
            throw std::runtime_error("Failed to create Metal device");

        queue = [device newCommandQueue];

        NSError* error = nil;
        // NSString* libPath = [[NSBundle mainBundle] pathForResource:@"FluidKernels"
        //                                                     ofType:@"metallib"];
        NSString* libPath = [NSString
            stringWithUTF8String:(std::filesystem::current_path() / "shaders/FluidKernels.metal")
                                     .string()
                                     .c_str()];

        if (!libPath) {
            std::cerr << [[error localizedDescription] UTF8String] << "\n";
            // throw std::runtime_error("Failed to find FluidKernels.metal");
            throw std::runtime_error(
                std::format("Failed to find FluidKernels.metal at '{}'", libPath.UTF8String)
            );
        }

        NSString* source = [NSString stringWithContentsOfFile:libPath
                                                     encoding:NSUTF8StringEncoding
                                                        error:&error];
        if (!source) {
            std::cerr << [[error localizedDescription] UTF8String] << "\n";
            throw std::runtime_error(
                std::format("Failed to load FluidKernels.metal from '{}'", libPath.UTF8String)
            );
        }

        // library = [device newLibraryWithURL:[NSURL fileURLWithPath:libPath] error:&error];
        library = [device newLibraryWithSource:source options:nil error:&error];
        if (!library) {
            std::cerr << [[error localizedDescription] UTF8String] << "\n";
            throw std::runtime_error("Failed to compile FluidKernels.metal");
        }

        apply_body_forces          = make_pipeline("apply_body_forces");
        copy_velocity              = make_pipeline("copy_velocity");
        diffuse_velocity           = make_pipeline("diffuse_velocity");
        advect_velocity            = make_pipeline("advect_velocity");
        solve_divergence           = make_pipeline("solve_divergence");
        clear_scalar               = make_pipeline("clear_scalar");
        solve_pressure             = make_pipeline("solve_pressure");
        subtract_pressure_gradient = make_pipeline("subtract_pressure_gradient");
        advect_density             = make_pipeline("advect_density");
        decay                      = make_pipeline("decay");

        auto scalar_field_bytes = cfg.width * cfg.height * sizeof(float);
        auto vector_field_bytes = cfg.width * cfg.height * sizeof(simd_float2);

        density         = make_buffer(scalar_field_bytes);
        next_density    = make_buffer(scalar_field_bytes);
        pressure        = make_buffer(scalar_field_bytes);
        next_pressure   = make_buffer(scalar_field_bytes);
        divergence      = make_buffer(scalar_field_bytes);
        velocity        = make_buffer(vector_field_bytes);
        next_velocity   = make_buffer(vector_field_bytes);
        source_velocity = make_buffer(vector_field_bytes);
        params          = make_buffer(sizeof(MetalParams));

        reset();
    }

    id<MTLBuffer> make_buffer(NSUInteger bytes) {
        auto buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buffer)
            throw std::runtime_error("Failed to create Metal buffer");
        std::memset([buffer contents], 0, bytes);
        return buffer;
    }

    id<MTLComputePipelineState> make_pipeline(char const* name) {
        NSError*        error      = nil;
        NSString*       kernelName = [NSString stringWithUTF8String:name];
        id<MTLFunction> function   = [library newFunctionWithName:kernelName];

        if (!function)
            throw std::runtime_error(std::format("Failed to find kernel function '{}'", name));

        auto pipeline = [device newComputePipelineStateWithFunction:function error:&error];

        [function release];

        if (!pipeline) {
            std::cerr << [[error localizedDescription] UTF8String] << "\n";
            throw std::runtime_error(
                std::format("Failed to create compute pipeline for '{}'", name)
            );
        }

        return pipeline;
    }

    void update_params(float dt) {
        auto* p = static_cast<MetalParams*>(params.contents);

        *p = MetalParams{
            cfg.width,
            cfg.height,
            dt,
            cfg.viscosity,
            cfg.gravity,
            cfg.buoyancy,
            cfg.density_decay,
            cfg.velocity_damping,
            cfg.density_threshold,
            cfg.velocity_threshold
        };
    }

    // Dispatch a compute shader with given buffers bound to consecutive slots starting from 0
    void dispatch(
        id<MTLCommandBuffer>                 cmd,
        id<MTLComputePipelineState>          pipeline,
        std::initializer_list<id<MTLBuffer>> buffers
    ) const {
        id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];

        int slot = 0;
        for (auto buffer : buffers) {
            [encoder setBuffer:buffer offset:0 atIndex:slot++];
        }

        MTLSize gridSize = MTLSizeMake(cfg.width, cfg.height, 1);

        // Num of threads that can execute in parallel
        NSUInteger w = pipeline.threadExecutionWidth;
        // Num of threadgroups that can execute in parallel
        NSUInteger h = std::max<NSUInteger>(1, pipeline.maxTotalThreadsPerThreadgroup / w);
        h            = std::min<NSUInteger>(h, 16);

        MTLSize groupSize = MTLSizeMake(w, h, 1);

        // gid = group_id * group_size + thread_id
        [encoder dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [encoder endEncoding];
    }

    static void swap(id<MTLBuffer>& a, id<MTLBuffer>& b) { std::swap(a, b); }

    void reset() const {
        auto scalar_field_bytes = cfg.width * cfg.height * sizeof(float);
        auto vector_field_bytes = cfg.width * cfg.height * sizeof(simd_float2);

        std::memset([density contents], 0, scalar_field_bytes);
        std::memset([next_density contents], 0, scalar_field_bytes);
        std::memset([pressure contents], 0, scalar_field_bytes);
        std::memset([next_pressure contents], 0, scalar_field_bytes);
        std::memset([divergence contents], 0, scalar_field_bytes);
        std::memset([velocity contents], 0, vector_field_bytes);
        std::memset([next_velocity contents], 0, vector_field_bytes);
        std::memset([source_velocity contents], 0, vector_field_bytes);

        initialize_velocity_cpu();
    }

    void initialize_velocity_cpu() const {
        auto* v  = static_cast<simd_float2*>([velocity contents]);
        auto* sv = static_cast<simd_float2*>([source_velocity contents]);

        float cx = float(cfg.width) * 0.5f;
        float cy = float(cfg.height) * 0.5f;

        for (int y = 0; y < cfg.height; ++y) {
            for (int x = 0; x < cfg.width; ++x) {
                float dx   = float(x) - cx;
                float dy   = float(y) - cy;
                float dist = std::hypotf(dx, dy); // = sqrt(dx*dx + dy*dy)

                if (dist < cfg.init_swirl_falloff) {
                    float strength =
                        cfg.init_swirl_strength * (1.f - dist / cfg.init_swirl_falloff);
                    int i = y * cfg.width + x;
                    v[i]  = simd_make_float2(-dy, dx) * strength;
                    sv[i] = v[i];
                }
            }
        }
    }

    void step(float dt) {
        update_params(dt);

        auto cmd = [queue commandBuffer];

        dispatch(cmd, apply_body_forces, {velocity, density, params});
        dispatch(cmd, copy_velocity, {velocity, source_velocity, params});
        dispatch(cmd, copy_velocity, {velocity, next_velocity, params});

        for (int i = 0; i < cfg.diffusion_iters; ++i) {
            dispatch(cmd, diffuse_velocity, {velocity, next_velocity, source_velocity, params});
            swap(velocity, next_velocity);
        }

        dispatch(cmd, advect_velocity, {velocity, next_velocity, params});
        swap(velocity, next_velocity);

        project(cmd);

        dispatch(cmd, advect_density, {density, next_density, velocity, params});
        swap(density, next_density);

        dispatch(cmd, decay, {velocity, density, params});

        [cmd commit];
        [cmd waitUntilCompleted];
    }

    void project(id<MTLCommandBuffer> cmd) {
        dispatch(cmd, solve_divergence, {velocity, divergence, params});
        dispatch(cmd, clear_scalar, {pressure, params});
        dispatch(cmd, clear_scalar, {next_pressure, params});

        for (int i = 0; i < cfg.pressure_iters; ++i) {
            dispatch(cmd, solve_pressure, {pressure, next_pressure, divergence, params});
            swap(pressure, next_pressure);
        }

        dispatch(cmd, subtract_pressure_gradient, {velocity, pressure, params});
        dispatch(cmd, solve_divergence, {velocity, divergence, params});
    }

    bool inside(int x, int y) const { return x >= 0 && x < cfg.width && y >= 0 && y < cfg.height; }

    void add_density_blob(int cx, int cy, float radius, float amount) {
        auto* d = static_cast<float*>([density contents]);

        int r = int(std::ceil(radius));

        for (int y = cy - r; y <= cy + r; ++y) {
            for (int x = cx - r; x <= cx + r; ++x) {
                if (!inside(x, y))
                    continue;

                float dx    = float(x - cx);
                float dy    = float(y - cy);
                float dist2 = dx * dx + dy * dy;

                if (dist2 < radius * radius) {
                    float falloff = 1.0f - std::sqrt(dist2) / radius;
                    int   i       = y * cfg.width + x;
                    d[i]          = std::clamp(d[i] + amount * falloff, 0.0f, 1.0f);
                }
            }
        }
    }

    void add_velocity_swirl(int cx, int cy, float radius, sf::Vector2f force) {
        auto* v  = static_cast<simd_float2*>([velocity contents]);
        auto* sv = static_cast<simd_float2*>([source_velocity contents]);

        int r = int(std::ceil(radius));

        for (int y = cy - r; y <= cy + r; ++y) {
            for (int x = cx - r; x <= cx + r; ++x) {
                if (!inside(x, y))
                    continue;

                float dx    = float(x - cx);
                float dy    = float(y - cy);
                float dist2 = dx * dx + dy * dy;

                if (dist2 < radius * radius) {
                    float falloff = 1.0f - std::sqrt(dist2) / radius;
                    int   i       = y * cfg.width + x;

                    v[i].x += force.x * falloff;
                    v[i].y += force.y * falloff;

                    sv[i].x += force.x * falloff;
                    sv[i].y += force.y * falloff;
                }
            }
        }
    }

    template <typename T> void copy_to_cpu(id<MTLBuffer> gpu_buffer, std::vector<T>& out_vector) {
        std::memcpy(out_vector.data(), [gpu_buffer contents], out_vector.size() * sizeof(T));
    }

    std::vector<float> const& get_density() {
        copy_to_cpu(density, density_cpu);
        return density_cpu;
    }

    std::vector<float> const& get_pressure() {
        copy_to_cpu(pressure, pressure_cpu);
        return pressure_cpu;
    }

    std::vector<float> const& get_divergence() {
        copy_to_cpu(divergence, divergence_cpu);
        return divergence_cpu;
    }

    std::vector<sf::Vector2f> const& get_velocity() {
        auto* src = static_cast<simd_float2*>([velocity contents]);
        for (size_t i = 0; i < velocity_cpu.size(); ++i) {
            velocity_cpu[i] = {src[i].x, src[i].y};
        }
        return velocity_cpu;
    }
};

MetalFluid::MetalFluid(AppConfig& cfg)
    : impl_(new Impl(cfg)) {}

MetalFluid::~MetalFluid() {
    delete impl_;
}

void MetalFluid::reset() {
    impl_->reset();
}

void MetalFluid::step(float dt) {
    impl_->step(dt);
}

void MetalFluid::add_density_blob(int cx, int cy, float radius, float amount) {
    impl_->add_density_blob(cx, cy, radius, amount);
}

void MetalFluid::add_velocity_swirl(int cx, int cy, float radius, sf::Vector2f force) {
    impl_->add_velocity_swirl(cx, cy, radius, force);
}

std::vector<float> const& MetalFluid::get_density() {
    return impl_->get_density();
}

std::vector<float> const& MetalFluid::get_pressure() {
    return impl_->get_pressure();
}

std::vector<float> const& MetalFluid::get_divergence() {
    return impl_->get_divergence();
}

std::vector<sf::Vector2f> const& MetalFluid::get_velocity() {
    return impl_->get_velocity();
}
