#include "MetalFluid.hpp"
#include <SFML/Graphics.hpp>
#include <iostream>

class Renderer {
public:
    explicit Renderer(AppConfig& cfg)
        : cfg(cfg)
        , pixels_(cfg.width * cfg.height * 4, 0) {
        texture_.create(cfg.width, cfg.height);
        sprite_.setTexture(texture_);
        sprite_.setScale(cfg.scale, cfg.scale);
    }

    void update_density(std::vector<float> const& density) {
        for (int y = 0; y < cfg.height; ++y) {
            for (int x = 0; x < cfg.width; ++x) {
                auto d = std::clamp(density[y * cfg.width + x], 0.f, 1.f);
                auto c = static_cast<uint8_t>(255.f * d);

                auto idx         = (y * cfg.width + x) * 4;
                pixels_[idx]     = c;
                pixels_[idx + 1] = c;
                pixels_[idx + 2] = c;
                pixels_[idx + 3] = 255;
            }
        }

        texture_.update(pixels_.data());
    }

    void update_divergence(std::vector<float> const& divergence) {
        for (int y = 0; y < cfg.height; ++y) {
            for (int x = 0; x < cfg.width; ++x) {
                float div =
                    std::clamp(divergence[y * cfg.width + x] * cfg.divergence_scale, -1.f, 1.f);

                uint8_t r = 0, g = 0, b = 0;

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

        texture_.update(pixels_.data());
    }

    void update_pressure(std::vector<float> const& pressure) {
        for (int y = 0; y < cfg.height; ++y) {
            for (int x = 0; x < cfg.width; ++x) {
                auto p = std::clamp(pressure[y * cfg.width + x], 0.f, 1.f);
                auto c = static_cast<uint8_t>(255.f * p);

                auto idx         = (y * cfg.width + x) * 4;
                pixels_[idx]     = c;
                pixels_[idx + 1] = c;
                pixels_[idx + 2] = c;
                pixels_[idx + 3] = 255;
            }
        }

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
    AppConfig&           cfg;
};

int main() {
    AppConfig cfg;

    sf::RenderWindow window(
        sf::VideoMode(cfg.width * cfg.scale, cfg.height * cfg.scale),
        "2D Fluid Simulation"
    );
    window.setFramerateLimit(cfg.fps_limit);

    MetalFluid sim(cfg);
    Renderer   renderer(cfg);

    sf::Clock    clock;
    sf::Clock    fps_clock;
    sf::Vector2i prev_mouse_pos = sf::Mouse::getPosition(window);

    bool show_velocity   = true;
    bool show_divergence = false;
    bool show_pressure   = false;

    auto font_path = std::string(std::getenv("HOME")) +
        "/RustProject/SFML-Projects/double_pendulum/fonts/lowan.ttc";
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