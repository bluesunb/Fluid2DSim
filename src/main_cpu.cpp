#include <SFML/Graphics.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <thread>
#include <utility>
#include <vector>

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <queue>

class ThreadPool {
public:
    explicit ThreadPool(unsigned num_threads = std::thread::hardware_concurrency()) {
        num_threads = std::max(1u, num_threads);
        workers_.reserve(num_threads);

        for (auto i = 0u; i < num_threads; ++i) {
            workers_.emplace_back([this] {
                worker_loop();
            });
        }
    }

    ~ThreadPool() {
        {
            std::scoped_lock lock(mutex_);
            stop_ = true;
        }

        cv_.notify_all();

        for (auto& worker : workers_) {
            if (worker.joinable())
                worker.join();
        }
    }

    ThreadPool(ThreadPool const&)            = delete;
    ThreadPool& operator=(ThreadPool const&) = delete;

    template <typename Fn> void parallel_for_rows(int start, int end, Fn&& fn) {
        int const total_rows = end - start;
        if (total_rows <= 0)
            return;

        auto const num_workers = std::min(total_rows, static_cast<int>(workers_.size()));
        auto const chunk_size  = (total_rows + num_workers - 1) / num_workers;

        std::atomic_int         remaining{0};
        std::mutex              done_mutex;
        std::condition_variable done_cv;

        for (int i = 0; i < num_workers; ++i) {
            int chunk_start = start + i * chunk_size;
            int chunk_end   = std::min(chunk_start + chunk_size, end);

            if (chunk_start >= chunk_end)
                break;

            remaining.fetch_add(1, std::memory_order_relaxed);

            enqueue([&, chunk_start, chunk_end] {
                fn(chunk_start, chunk_end);

                if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    // Last worker to finish
                    std::lock_guard lock(done_mutex);
                    done_cv.notify_one();
                }
            });
        }

        std::unique_lock lock(done_mutex);
        done_cv.wait(lock, [&] {
            return remaining.load(std::memory_order_acquire) == 0;
        });
    }

private:
    void enqueue(std::function<void()> task) {
        {
            std::scoped_lock lock(mutex_);
            tasks_.push(std::move(task));
        }

        cv_.notify_one();
    }

    void worker_loop() {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [this] {
                    return stop_ || !tasks_.empty();
                });

                if (stop_ && tasks_.empty())
                    return;

                task = std::move(tasks_.front());
                tasks_.pop();
            }

            task();
        }
    }

    std::vector<std::thread>          workers_;
    std::queue<std::function<void()>> tasks_;

    std::mutex              mutex_;
    std::condition_variable cv_;

    bool stop_ = false;
};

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

    int   velocity_arrow_stride = 10;
    float velocity_arrow_scale  = 0.25f;
    float divergence_scale      = 0.3f;
};

float lerp(float a, float b, float t) {
    return a * (1 - t) + b * t;
}

sf::Vector2f lerp(sf::Vector2f a, sf::Vector2f b, float t) {
    return a * (1 - t) + b * t;
}

class FluidSimulation {
public:
    FluidSimulation(AppConfig& cfg, ThreadPool& pool)
        : cfg(cfg)
        , pool_(pool)
        , density_(cfg.width * cfg.height, 0.f)
        , next_density_(cfg.width * cfg.height, 0.f)
        , pressure_(cfg.width * cfg.height, 0.f)
        , next_pressure_(cfg.width * cfg.height, 0.f)
        , divergence_(cfg.width * cfg.height, 0.f)
        , velocity_(cfg.width * cfg.height, sf::Vector2f{0.f, 0.f})
        , next_velocity_(cfg.width * cfg.height, sf::Vector2f{0.f, 0.f})
        , source_velocity_(cfg.width * cfg.height, sf::Vector2f{0.f, 0.f}) {
        initialize_velocity();
    }

    void reset() {
        std::ranges::fill(density_, 0.f);
        std::ranges::fill(next_density_, 0.f);
        std::ranges::fill(pressure_, 0.f);
        std::ranges::fill(next_pressure_, 0.f);
        std::ranges::fill(divergence_, 0.f);
        std::ranges::fill(velocity_, sf::Vector2f{0.f, 0.f});
        std::ranges::fill(next_velocity_, sf::Vector2f{0.f, 0.f});
        std::ranges::fill(source_velocity_, sf::Vector2f{0.f, 0.f});
        initialize_velocity();
    }

    void step(float dt) {
        apply_body_forces(dt);
        diffuse_velocity(dt);
        advect_velocity(dt);
        project();
        advect_density(dt);

        pool_.parallel_for_rows(0, cfg.height, [&](int start, int end) {
            for (int y = start; y < end; ++y) {
                for (int x = 0; x < cfg.width; ++x) {
                    int const i = index(x, y);
                    density_[i] *= cfg.density_decay;
                    velocity_[i] *= cfg.velocity_damping;

                    if (density_[i] < cfg.density_threshold)
                        density_[i] = 0.f;
                    if (std::hypot(velocity_[i].x, velocity_[i].y) < cfg.velocity_threshold)
                        velocity_[i] = {0.f, 0.f};
                }
            }
        });
    }

    void add_density_blob(int cx, int cy, float radius, float amount) {
        int const r = static_cast<int>(std::ceil(radius));

        for (int y = cy - r; y <= cy + r; ++y) {
            for (int x = cx - r; x <= cx + r; ++x) {
                if (!inside(x, y))
                    continue;

                auto dx    = static_cast<float>(x - cx);
                auto dy    = static_cast<float>(y - cy);
                auto dist2 = dx * dx + dy * dy;

                if (dist2 < radius * radius) {
                    auto falloff = 1.f - std::sqrt(dist2) / radius;
                    density_[index(x, y)] =
                        std::clamp(density_[index(x, y)] + amount * falloff, 0.f, 1.f);
                }
            }
        }
    }

    void add_velocity_swirl(int cx, int cy, float radius, sf::Vector2f force) {
        int const r = static_cast<int>(std::ceil(radius));

        for (int y = cy - r; y <= cy + r; ++y) {
            for (int x = cx - r; x <= cx + r; ++x) {
                if (!inside(x, y))
                    continue;

                auto dx    = static_cast<float>(x - cx);
                auto dy    = static_cast<float>(y - cy);
                auto dist2 = dx * dx + dy * dy;

                if (dist2 < radius * radius) {
                    auto falloff = 1.f - std::sqrt(dist2) / radius;
                    velocity_[index(x, y)] += force * falloff;
                    source_velocity_[index(x, y)] += force * falloff;
                }
            }
        }
    }

    std::vector<float> const&        get_density() const { return density_; }
    std::vector<float> const&        get_pressure() const { return pressure_; }
    std::vector<float> const&        get_divergence() const { return divergence_; }
    std::vector<sf::Vector2f> const& get_velocity() const { return velocity_; }

private:
    int index(int x, int y) const { return y * cfg.width + x; }
    int inside(int x, int y) const { return x >= 0 && x < cfg.width && y >= 0 && y < cfg.height; }

    void project() {
        solve_divergence();
        solve_pressure(cfg.pressure_iters);
        subtract_pressure_gradient();
        solve_divergence(); // Recompute divergence for visualization after projection
    }

    float sample_density(float x, float y) const {
        x = std::clamp(x, 0.f, static_cast<float>(cfg.width - 1));
        y = std::clamp(y, 0.f, static_cast<float>(cfg.height - 1));

        auto x0 = static_cast<int>(x);
        auto y0 = static_cast<int>(y);
        auto x1 = std::min(x0 + 1, cfg.width - 1);
        auto y1 = std::min(y0 + 1, cfg.height - 1);

        auto tx = x - static_cast<float>(x0);
        auto ty = y - static_cast<float>(y0);

        float d00 = density_[index(x0, y0)];
        float d10 = density_[index(x1, y0)];
        float d01 = density_[index(x0, y1)];
        float d11 = density_[index(x1, y1)];

        float d0 = lerp(d00, d10, tx);
        float d1 = lerp(d01, d11, tx);
        return lerp(d0, d1, ty);
    }

    sf::Vector2f sample_velocity(float x, float y) const {
        x = std::clamp(x, 0.f, static_cast<float>(cfg.width - 1));
        y = std::clamp(y, 0.f, static_cast<float>(cfg.height - 1));

        auto x0 = static_cast<int>(x);
        auto y0 = static_cast<int>(y);
        auto x1 = std::min(x0 + 1, cfg.width - 1);
        auto y1 = std::min(y0 + 1, cfg.height - 1);

        auto tx = x - static_cast<float>(x0);
        auto ty = y - static_cast<float>(y0);

        auto v00 = velocity_[index(x0, y0)];
        auto v10 = velocity_[index(x1, y0)];
        auto v01 = velocity_[index(x0, y1)];
        auto v11 = velocity_[index(x1, y1)];

        auto v0 = lerp(v00, v10, tx);
        auto v1 = lerp(v01, v11, tx);
        return lerp(v0, v1, ty);
    }

    void advect_density(float dt) {
        pool_.parallel_for_rows(0, cfg.height, [&](int start, int end) {
            for (int y = start; y < end; ++y) {
                for (int x = 0; x < cfg.width; ++x) {
                    auto vel    = velocity_[index(x, y)];
                    auto x_prev = static_cast<float>(x) - vel.x * dt;
                    auto y_prev = static_cast<float>(y) - vel.y * dt;

                    next_density_[index(x, y)] = sample_density(x_prev, y_prev);
                }
            }
        });

        density_.swap(next_density_);
    }

    void advect_velocity(float dt) {
        pool_.parallel_for_rows(0, cfg.height, [&](int start, int end) {
            for (int y = start; y < end; ++y) {
                for (int x = 0; x < cfg.width; ++x) {
                    auto vel    = velocity_[index(x, y)];
                    auto x_prev = static_cast<float>(x) - vel.x * dt;
                    auto y_prev = static_cast<float>(y) - vel.y * dt;

                    next_velocity_[index(x, y)] = sample_velocity(x_prev, y_prev);
                }
            }
        });

        velocity_.swap(next_velocity_);
    }

    void solve_divergence() {
        pool_.parallel_for_rows(0, cfg.height, [&](int start, int end) {
            for (int y = start; y < end; ++y) {
                for (int x = 0; x < cfg.width; ++x) {
                    int x0 = std::max(x - 1, 0);
                    int x1 = std::min(x + 1, cfg.width - 1);
                    int y0 = std::max(y - 1, 0);
                    int y1 = std::min(y + 1, cfg.height - 1);

                    float du_dx = 0.5f * (velocity_[index(x1, y)].x - velocity_[index(x0, y)].x);
                    float dv_dy = 0.5f * (velocity_[index(x, y1)].y - velocity_[index(x, y0)].y);

                    divergence_[index(x, y)] = du_dx + dv_dy;
                }
            }
        });
    }

    void solve_pressure(int num_iter) {
        std::ranges::fill(pressure_, 0.f);
        std::ranges::fill(next_pressure_, 0.f);

        for (int iter = 0; iter < num_iter; ++iter) {
            pool_.parallel_for_rows(0, cfg.height, [&](int start, int end) {
                for (int y = start; y < end; ++y) {
                    for (int x = 0; x < cfg.width; ++x) {
                        int x0 = std::max(x - 1, 0);
                        int x1 = std::min(x + 1, cfg.width - 1);
                        int y0 = std::max(y - 1, 0);
                        int y1 = std::min(y + 1, cfg.height - 1);

                        auto p_sum = pressure_[index(x0, y)] + pressure_[index(x1, y)] +
                            pressure_[index(x, y0)] + pressure_[index(x, y1)];

                        next_pressure_[index(x, y)] = 0.25f * (p_sum - divergence_[index(x, y)]);
                    }
                }
            });
            pressure_.swap(next_pressure_);
        }
    }

    void subtract_pressure_gradient() {
        pool_.parallel_for_rows(0, cfg.height, [&](int start, int end) {
            for (int y = start; y < end; ++y) {
                for (int x = 0; x < cfg.width; ++x) {
                    int x0 = std::max(x - 1, 0);
                    int x1 = std::min(x + 1, cfg.width - 1);
                    int y0 = std::max(y - 1, 0);
                    int y1 = std::min(y + 1, cfg.height - 1);

                    float dp_dx = 0.5f * (pressure_[index(x1, y)] - pressure_[index(x0, y)]);
                    float dp_dy = 0.5f * (pressure_[index(x, y1)] - pressure_[index(x, y0)]);

                    velocity_[index(x, y)].x -= dp_dx;
                    velocity_[index(x, y)].y -= dp_dy;
                }
            }
        });
    }

    void diffuse_velocity(float dt) {
        float const a = dt * cfg.viscosity;

        source_velocity_ = velocity_; // Start with current velocity as the initial guess
        next_velocity_   = velocity_; // Start with current velocity as the initial guess

        for (int iter = 0; iter < cfg.diffusion_iters; ++iter) {
            pool_.parallel_for_rows(0, cfg.height, [&](int start, int end) {
                for (int y = start; y < end; ++y) {
                    for (int x = 0; x < cfg.width; ++x) {
                        int x0 = std::max(x - 1, 0);
                        int x1 = std::min(x + 1, cfg.width - 1);
                        int y0 = std::max(y - 1, 0);
                        int y1 = std::min(y + 1, cfg.height - 1);

                        int const i = index(x, y);

                        auto v_sum = velocity_[index(x0, y)] + velocity_[index(x1, y)] +
                            velocity_[index(x, y0)] + velocity_[index(x, y1)];

                        next_velocity_[i] = (source_velocity_[i] + a * v_sum) / (1.f + 4.f * a);
                    }
                }
            });

            velocity_.swap(next_velocity_);
        }
    }

    void apply_body_forces(float dt) {
        pool_.parallel_for_rows(0, cfg.height, [&](int start, int end) {
            for (int y = start; y < end; ++y) {
                for (int x = 0; x < cfg.width; ++x) {
                    int const i = index(x, y);
                    velocity_[i].y += cfg.gravity * dt;
                    velocity_[i].y -= density_[i] * cfg.buoyancy * dt;
                }
            }
        });
    }

    void initialize_velocity() {
        float const center_x = static_cast<float>(cfg.width) / 2.f;
        float const center_y = static_cast<float>(cfg.height) / 2.f;

        for (int y = 0; y < cfg.height; ++y) {
            for (int x = 0; x < cfg.width; ++x) {
                float dx   = static_cast<float>(x) - center_x;
                float dy   = static_cast<float>(y) - center_y;
                float dist = std::sqrt(dx * dx + dy * dy);

                if (dist < cfg.init_swirl_falloff) {
                    float strength =
                        cfg.init_swirl_strength * (1.f - dist / cfg.init_swirl_falloff);
                    velocity_[index(x, y)]        = sf::Vector2f(-dy, dx) * strength;
                    source_velocity_[index(x, y)] = velocity_[index(x, y)];
                }
            }
        }
    }

    // int cfg.width;
    // int cfg.height;

    // float viscosity_;
    // int   diffusion_iters_;

    // float gravity_;
    // float buoyancy_;

    std::vector<float> density_;
    std::vector<float> next_density_;

    std::vector<float> pressure_;
    std::vector<float> next_pressure_;
    std::vector<float> divergence_;

    std::vector<sf::Vector2f> velocity_;
    std::vector<sf::Vector2f> next_velocity_;
    std::vector<sf::Vector2f> source_velocity_; // For diffusion solver initial guess

    ThreadPool& pool_;
    AppConfig&  cfg;
};

class Renderer {
public:
    Renderer(AppConfig& cfg, ThreadPool& pool)
        : cfg(cfg)
        , pixels_(cfg.width * cfg.height * 4, 0)
        , pool_(pool) {
        texture_.create(cfg.width, cfg.height);
        sprite_.setTexture(texture_);
        sprite_.setScale(cfg.scale, cfg.scale);
    };

    void update_density(std::vector<float> const& density) {
        pool_.parallel_for_rows(0, cfg.height, [&](int start, int end) {
            for (int y = start; y < end; ++y) {
                for (int x = 0; x < cfg.width; ++x) {
                    auto d = std::clamp(density[y * cfg.width + x], 0.f, 1.f);
                    auto c = static_cast<uint8_t>(255.f * d);

                    auto idx = (y * cfg.width + x) * 4;

                    pixels_[idx]     = c;
                    pixels_[idx + 1] = c;
                    pixels_[idx + 2] = c;
                    pixels_[idx + 3] = 255;
                }
            }
        });

        texture_.update(pixels_.data());
    }

    void update_divergence(std::vector<float> const& divergence) {
        pool_.parallel_for_rows(0, cfg.height, [&](int start, int end) {
            for (int y = start; y < end; ++y) {
                for (int x = 0; x < cfg.width; ++x) {
                    float div =
                        std::clamp(divergence[y * cfg.width + x] * cfg.divergence_scale, -1.f, 1.f);

                    auto r = 0u, g = 0u, b = 0u;

                    if (div > 0.f)
                        r = static_cast<uint8_t>(255.f * div);
                    else if (div < 0.f)
                        b = static_cast<uint8_t>(-255.f * div);

                    auto idx         = (y * cfg.width + x) * 4;
                    pixels_[idx]     = r;
                    pixels_[idx + 1] = g;
                    pixels_[idx + 2] = b;
                    pixels_[idx + 3] = 255;
                }
            }
        });

        texture_.update(pixels_.data());
    }

    void update_pressure(std::vector<float> const& pressure) {
        pool_.parallel_for_rows(0, cfg.height, [&](int start, int end) {
            for (int y = start; y < end; ++y) {
                for (int x = 0; x < cfg.width; ++x) {
                    auto p = std::clamp(pressure[y * cfg.width + x], 0.f, 1.f);
                    auto c = static_cast<uint8_t>(255.f * p);

                    auto idx = (y * cfg.width + x) * 4;

                    pixels_[idx]     = c;
                    pixels_[idx + 1] = c;
                    pixels_[idx + 2] = c;
                    pixels_[idx + 3] = 255;
                }
            }
        });

        texture_.update(pixels_.data());
    }

    void draw(sf::RenderWindow& window) const { window.draw(sprite_); }

    void draw_velocity_field(
        sf::RenderWindow&                window,
        std::vector<sf::Vector2f> const& velocity
    ) const {
        int const   stride      = cfg.velocity_arrow_stride;
        float const arrow_scale = cfg.velocity_arrow_scale;
        float const scale       = static_cast<float>(cfg.scale);

        sf::VertexArray arrows(sf::Lines);

        for (int y = stride * 0.5f; y < cfg.height; y += stride) {
            for (int x = stride * 0.5f; x < cfg.width; x += stride) {
                auto const&  vel   = velocity[y * cfg.width + x];
                sf::Vector2f start = {static_cast<float>(x) * scale, static_cast<float>(y) * scale};
                sf::Vector2f end   = start + sf::Vector2f(vel.x, vel.y) * arrow_scale * scale;

                arrows.append({start, sf::Color::Green});
                arrows.append({end, sf::Color::Green});
            }
        }

        window.draw(arrows);
    }

private:
    std::vector<uint8_t> pixels_;
    sf::Texture          texture_;
    sf::Sprite           sprite_;

    ThreadPool& pool_;
    AppConfig&  cfg;
};

int main() {
    AppConfig  cfg;
    ThreadPool pool;

    sf::RenderWindow window(
        sf::VideoMode(cfg.width * cfg.scale, cfg.height * cfg.scale),
        "2D Fluid Simulation"
    );
    window.setFramerateLimit(cfg.fps_limit);

    FluidSimulation sim(cfg, pool);
    Renderer        renderer(cfg, pool);

    sf::Clock    clock;
    sf::Clock    fps_clock;
    sf::Vector2i prev_mouse_pos = sf::Mouse::getPosition(window);

    bool show_velocity   = true;
    bool show_divergence = false;
    bool show_pressure   = false;

    auto     font_path = "/Users/bluesun/RustProject/SFML-Projects/double_pendulum/fonts/lowan.ttc";
    sf::Font font;
    if (!font.loadFromFile(font_path)) {
        std::cerr << "Failed to load font from " << font_path << std::endl;
        return 1;
    }

    sf::Text info_text;
    info_text.setFont(font);
    info_text.setCharacterSize(16);
    info_text.setFillColor(sf::Color::White);
    info_text.setPosition({10.f, 10.f});

    while (window.isOpen()) {
        sf::Event event{};
        while (window.pollEvent(event)) {
            if (event.type == sf::Event::Closed)
                window.close();

            if (event.type == sf::Event::KeyPressed) {
                if (event.key.code == sf::Keyboard::Escape || event.key.code == sf::Keyboard::Q)
                    window.close();

                if (event.key.code == sf::Keyboard::R)
                    sim.reset();

                if (event.key.code == sf::Keyboard::V)
                    show_velocity = !show_velocity;

                if (event.key.code == sf::Keyboard::D)
                    show_divergence = !show_divergence;

                if (event.key.code == sf::Keyboard::P)
                    show_pressure = !show_pressure;
            }
        }

        sf::Vector2i mouse_pos = sf::Mouse::getPosition(window);
        auto         delta     = mouse_pos - prev_mouse_pos;

        if (sf::Mouse::isButtonPressed(sf::Mouse::Left)) {
            sim.add_density_blob(
                mouse_pos.x / cfg.scale,
                mouse_pos.y / cfg.scale,
                cfg.density_radius,
                cfg.density_amount
            );
        }

        if (sf::Mouse::isButtonPressed(sf::Mouse::Right)) {
            sf::Vector2f force{
                static_cast<float>(delta.x) * cfg.force_multiplier,
                static_cast<float>(delta.y) * cfg.force_multiplier
            };
            sim.add_velocity_swirl(
                mouse_pos.x / cfg.scale,
                mouse_pos.y / cfg.scale,
                cfg.force_radius,
                force
            );
        }

        prev_mouse_pos = mouse_pos;

        float dt = std::min(clock.restart().asSeconds(), 1.f / cfg.fps_limit);
        sim.step(dt);

        // FPS: FF.F
        float sim_time = fps_clock.restart().asSeconds() * 1000.f;
        info_text.setString(std::format("FPS: {:.3f}ms", sim_time));

        window.clear(sf::Color::Black);

        if (show_divergence)
            renderer.update_divergence(sim.get_divergence());
        else if (show_pressure)
            renderer.update_pressure(sim.get_pressure());
        else
            renderer.update_density(sim.get_density());

        renderer.draw(window);
        window.draw(info_text);

        if (show_velocity)
            renderer.draw_velocity_field(window, sim.get_velocity());

        window.display();
    }

    return 0;
}