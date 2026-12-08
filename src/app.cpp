#include "app.hpp"

#include "config/AppConfig.hpp"
#include "platform/ExecutablePath.hpp"
#include "platform/FileDialogs.hpp"
#include "ui/Theme.h"
#include "managers/Logger.hpp"
#include "ui/Logo.hpp"
#include "ui/ModifierState.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <string>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  define NOMINMAX               // keep std::max/std::min (used below) usable
#  include <windows.h>
#endif

static constexpr unsigned MIN_WIN_W = 700u;
static constexpr unsigned MIN_WIN_H = 550u;

// Open maximized: fills the screen but keeps the title bar, window controls and
// taskbar (unlike sf::Style::Fullscreen). SFML 2.x has no portable maximize, so
// use the native call on Windows and fall back to sizing to the desktop mode.
// The initial 1280x800 VideoMode remains the "restore" size when un-maximized.
static void maximizeWindow(sf::RenderWindow& win) {
#ifdef _WIN32
    ShowWindow(win.getSystemHandle(), SW_MAXIMIZE);
#else
    const sf::VideoMode dm = sf::VideoMode::getDesktopMode();
    win.setPosition({0, 0});
    win.setSize({dm.width, dm.height});
#endif
}

// The window's sizes, written to the log each time one of them changes (QA pass
// 21: on Windows, maximized, 1009 rows of drawing were shown in 1006 rows of
// the screen and three rows of pixels were lost, at one sixth, half and five
// sixths of the height; which size is off is not known). What SFML reports and
// the view are what the app draws with; on Windows the client area, the
// window, the monitor's work area and the dpi come from the system itself.
static void logWindowSizesIfChanged(const sf::RenderWindow& win) {
    static std::array<long, 16> last{};
    static bool                 first = true;
    std::array<long, 16> now{};
    const sf::Vector2u size = win.getSize();
    const sf::Vector2f view = win.getView().getSize();
    const sf::IntRect  port = win.getViewport(win.getView());
    now[0] = static_cast<long>(size.x);       now[1] = static_cast<long>(size.y);
    now[2] = std::lround(view.x * 100.f);     now[3] = std::lround(view.y * 100.f);
    now[4] = port.width;                      now[5] = port.height;
#ifdef _WIN32
    const HWND handle = win.getSystemHandle();
    RECT client{}, outer{};
    GetClientRect(handle, &client);
    GetWindowRect(handle, &outer);
    MONITORINFO monitor{};
    monitor.cbSize = sizeof(monitor);
    GetMonitorInfo(MonitorFromWindow(handle, MONITOR_DEFAULTTONEAREST), &monitor);
    const HDC dc  = GetDC(handle);
    const int dpi = dc ? GetDeviceCaps(dc, LOGPIXELSY) : 0;
    if (dc) ReleaseDC(handle, dc);
    now[6]  = client.right - client.left;     now[7]  = client.bottom - client.top;
    now[8]  = outer.left;                     now[9]  = outer.top;
    now[10] = outer.right - outer.left;       now[11] = outer.bottom - outer.top;
    now[12] = monitor.rcWork.right - monitor.rcWork.left;
    now[13] = monitor.rcWork.bottom - monitor.rcWork.top;
    now[14] = dpi;                            now[15] = IsZoomed(handle) ? 1 : 0;
#endif
    if (!first && now == last) return;
    first = false;
    last  = now;
    const auto by = [](long w, long h) { return std::to_string(w) + " x " + std::to_string(h); };
    std::string line = "Window sizes: SFML " + by(now[0], now[1])
                     + ", view " + by(now[2] / 100, now[3] / 100)
                     + ", viewport " + by(now[4], now[5]);
#ifdef _WIN32
    line += ", client area " + by(now[6], now[7])
          + ", window " + by(now[10], now[11]) + " at " + std::to_string(now[8]) + "," + std::to_string(now[9])
          + ", work area " + by(now[12], now[13])
          + ", dpi " + std::to_string(now[14])
          + (now[15] ? ", maximized" : ", not maximized");
#endif
    Logger::info(line);
}

App::App()
    : config(AppConfig::load(platform::appPath("config.json")))
    , win(sf::VideoMode(Theme::instance().metrics().windowWidth,
                        Theme::instance().metrics().windowHeight),
          "Image generator", sf::Style::Close | sf::Style::Resize)
    , menuController(config)
    , imageGenController(config)
{
    Logger::info("app constructor");
    win.setFramerateLimit(60);

    const sf::Image icon = Logo::makeIconImage(128);
    win.setIcon(128, 128, icon.getPixelsPtr());

    maximizeWindow(win);
    // The file and folder choosers are opened as dialogs of this window.
    platform::setDialogOwner(reinterpret_cast<void*>(win.getSystemHandle()));
}

void App::run() {
    Logger::info("Application run started");
    // A frame that holds the window for a second or more is written to the
    // log with where the time went (QA pass 17: the Generate screen stayed
    // empty for 20 to 35 s after a start, with nothing in the log to say why).
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point from, Clock::time_point to) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(to - from).count();
    };
    AppScreen shown = screen;
    while (win.isOpen()) {
        sf::Event e;
        win.clear(Theme::instance().colors().bg);

        const auto frameStart = Clock::now();
        if (screen != shown) {
            shown = screen;
            Logger::info(screen == AppScreen::ImageGenerator ? "Generate screen opened" : "Menu screen opened");
        }
        if (screen == AppScreen::ImageGenerator)
            imageGenController.update(imageGenScreen);
        const auto updated = Clock::now();

        while (win.pollEvent(e)) {
            ui::modifiers::track(e);   // Shift state for Shift+click in the text fields
            if (e.type == sf::Event::Resized) {
                const unsigned w = std::max(e.size.width,  MIN_WIN_W);
                const unsigned h = std::max(e.size.height, MIN_WIN_H);
                if (w != e.size.width || h != e.size.height)
                    win.setSize({w, h});
                win.setView(sf::View(sf::FloatRect(0.f, 0.f,
                    static_cast<float>(win.getSize().x),
                    static_cast<float>(win.getSize().y))));
                continue;
            }
            if (screen == AppScreen::ImageGenerator)
                imageGenController.handleEvent(e, win, imageGenScreen, screen);
            else
                menuController.handleEvent(e, win, menuScreen, screen);
        }
        logWindowSizesIfChanged(win);

        const auto handled = Clock::now();
        if (screen == AppScreen::ImageGenerator)
            imageGenScreen.render(win);
        else {
            menuScreen.render(win);
            menuController.renderOverlay(win);
        }

        win.display();
        const auto drawn = Clock::now();
        if (ms(frameStart, drawn) >= 1000)
            Logger::info("Slow frame: " + std::to_string(ms(frameStart, drawn)) + " ms (update "
                         + std::to_string(ms(frameStart, updated)) + ", events "
                         + std::to_string(ms(updated, handled)) + ", draw "
                         + std::to_string(ms(handled, drawn)) + ")");
    }
}
