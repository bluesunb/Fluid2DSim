#pragma once

#include <SFML/System.hpp>
#include <vector>

struct AppConfig {
    int width     = 360;
    int height    = 360;
    int scale     = 3;
    int fps_limit = 60;

    float density_radius = 10.f;
    float density_amount = 1.f;

    float force_radius     = 15.f;
    float force_multiplier = 8.f;

    float density_decay      = 0.999f;
    float velocity_damping   = 0.999f;
    float density_threshold  = 1e-5f;
    float velocity_threshold = 1e-5f;

    float init_swirl_strength = 35.f;
    float init_swirl_falloff  = 80.f;

    float viscosity       = 8e-4f;
    int   diffusion_iters = 20;
    int   pressure_iters  = 40;

    float gravity  = 0.9f;
    float buoyancy = 55.f;

    int   velocity_arrow_stride = 8;
    float velocity_arrow_scale  = 0.15f;
    float divergence_scale      = 0.3f;
};

class MetalFluid {
public:
    explicit MetalFluid(AppConfig& cfg);
    ~MetalFluid();

    MetalFluid(MetalFluid const&)            = delete;
    MetalFluid& operator=(MetalFluid const&) = delete;

    void reset();
    void step(float dt);

    void add_density_blob(int cx, int cy, float radius, float amount);
    void add_velocity_swirl(int cx, int cy, float radius, sf::Vector2f force);

    std::vector<float> const&        get_density();
    std::vector<float> const&        get_pressure();
    std::vector<float> const&        get_divergence();
    std::vector<sf::Vector2f> const& get_velocity();

private:
    struct Impl;
    Impl* impl_;
};