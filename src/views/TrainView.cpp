#include "TrainView.hpp"

#include <algorithm>

#include "../ui/Buttons.hpp"
#include "../ui/Helpers.hpp"
#include "../ui/Theme.h"

namespace {

constexpr float kBarH       = 40.f;
constexpr float kColumnW    = 280.f;
constexpr float kRecentRowH = 46.f;
constexpr float kPad        = 14.f;

} // namespace

void TrainView::render(sf::RenderWindow& win) {
    const auto& colors = Theme::instance().colors();
    const auto& type   = Theme::instance().typography();
    const float winW = static_cast<float>(win.getSize().x);
    const float winH = static_cast<float>(win.getSize().y);

    win.clear(colors.bg);
    drawBar(win, winW);
    drawRecent(win, {0.f, kBarH, kColumnW, winH - kBarH});

    // ── The open dataset ─────────────────────────────────────────────────────
    const float x = kColumnW + kPad;
    const float w = winW - x - kPad;
    float       y = kBarH + kPad;
    gridRegion = {};
    scrollMax  = 0.f;
    visible    = {};

    if (!message.empty()) {
        y += Helpers::drawWrapped(win, font, message, colors.redLt, x, y, w, type.body) + 8.f;
    }
    if (!datasetOpen) {
        Helpers::drawText(win, font, "No dataset open", colors.text, x, y, type.pageTitle, true);
        Helpers::drawWrapped(win, font,
            "A dataset is a folder made for a training: images, and beside each a .txt file with its "
            "caption. Open a folder to see what it holds; opening changes nothing in it.",
            colors.muted, x, y + 34.f, std::min(w, 620.f), type.body);
        return;
    }

    Helpers::drawText(win, font, Helpers::fitText(font, folder, w, type.subsectionTitle, true),
                      colors.text, x, y, type.subsectionTitle, true);
    y += 24.f;
    Helpers::drawText(win, font, Helpers::fitText(font, counts, w, type.body),
                      countsWarn ? colors.injury : colors.muted, x, y, type.body);
    y += 26.f;

    drawGrid(win, {x, y, w, winH - y - kPad});
}

void TrainView::drawBar(sf::RenderWindow& win, float winW) {
    const auto& colors = Theme::instance().colors();
    const auto& type   = Theme::instance().typography();
    Helpers::drawRect(win, {0.f, 0.f, winW, kBarH}, colors.panel);
    Helpers::drawRect(win, {0.f, kBarH - 1.f, winW, 1.f}, colors.border);

    const float by = (kBarH - 26.f) / 2.f;
    btnBack = {8.f, by, 70.f, 26.f};
    drawButton(win, btnBack, "< Back", colors.panel2, colors.text, false, 12, font);
    Helpers::drawText(win, font, "Train a LoRA", colors.text, btnBack.left + btnBack.width + 14.f,
                      by + 3.f, type.subsectionTitle, true);

    btnRefresh = {winW - 8.f - 84.f, by, 84.f, 26.f};
    btnOpen    = {btnRefresh.left - 6.f - 130.f, by, 130.f, 26.f};
    drawButton(win, btnOpen, "Open a folder...", colors.blue, colors.goldLt, false, 12, font);
    drawButton(win, btnRefresh, "Refresh", colors.panel2, colors.text, !datasetOpen, 12, font);
}

void TrainView::drawRecent(sf::RenderWindow& win, const sf::FloatRect& column) {
    const auto& colors = Theme::instance().colors();
    const auto& type   = Theme::instance().typography();
    Helpers::drawRect(win, column, colors.panel);
    Helpers::drawRect(win, {column.left + column.width - 1.f, column.top, 1.f, column.height}, colors.border);

    const float x = column.left + kPad;
    const float w = column.width - 2.f * kPad;
    float       y = column.top + kPad;
    Helpers::drawText(win, font, "Datasets opened last", colors.gold, x, y, type.sectionTitle, true);
    y += 26.f;

    recentRects.clear();
    if (recent.empty()) {
        Helpers::drawWrapped(win, font, "None yet. \"Open a folder...\" lists it here.", colors.muted,
                             x, y, w, type.body);
        return;
    }
    for (std::size_t i = 0; i < recent.size(); ++i) {
        const sf::FloatRect row{x - 6.f, y, w + 12.f, kRecentRowH - 6.f};
        recentRects.push_back(row);
        const bool current = static_cast<int>(i) == currentRecent;
        Helpers::drawRect(win, row, current ? colors.surfaceRaised : colors.panel2,
                          current ? colors.borderHi : colors.border, 1.f);
        Helpers::drawText(win, font, Helpers::fitText(font, recent[i].name, w, type.body, true),
                          colors.text, x, y + 5.f, type.body, true);
        Helpers::drawText(win, font, Helpers::fitText(font, recent[i].path, w, type.helper),
                          colors.muted, x, y + 22.f, type.helper);
        y += kRecentRowH;
    }
}

void TrainView::drawGrid(sf::RenderWindow& win, const sf::FloatRect& region) {
    const auto& colors = Theme::instance().colors();
    if (items.empty() || region.width <= 0.f || region.height <= 0.f) return;

    // The last 8 pixels on the right are the scroll bar's.
    const float gridW = region.width - 8.f;
    const train::GridLayout layout = train::gridLayout(gridW, items.size());
    gridRegion = region;
    scrollMax  = train::gridMaxScroll(layout, region.height);
    scroll     = std::clamp(scroll, 0.f, scrollMax);
    visible    = train::gridVisible(layout, items.size(), scroll, region.height);

    // Clipped to the region: a row half scrolled out does not draw over the header.
    const sf::View     before = win.getView();
    const sf::Vector2f wsz(static_cast<float>(win.getSize().x), static_cast<float>(win.getSize().y));
    sf::View clip(region);
    clip.setViewport({region.left / wsz.x, region.top / wsz.y, region.width / wsz.x, region.height / wsz.y});
    win.setView(clip);
    for (std::size_t i = visible.first; i < visible.last; ++i) {
        const train::GridBox box = train::gridBox(layout, i);
        drawCell(win, items[i], region.left + box.x, region.top + box.y - scroll);
    }
    win.setView(before);

    if (scrollMax > 0.f) {
        const float barH = std::max(24.f, region.height * (region.height / (region.height + scrollMax)));
        const float t    = scroll / scrollMax;
        Helpers::drawRect(win, {region.left + region.width - 4.f, region.top + t * (region.height - barH), 3.f, barH},
                          colors.border);
    }
}

void TrainView::drawCell(sf::RenderWindow& win, const Item& item, float x, float y) {
    const auto& colors = Theme::instance().colors();
    const auto& type   = Theme::instance().typography();
    const float cell   = train::kGridCell;
    const bool  noCaption = item.caption.empty();
    const bool  used      = !noCaption && !item.leftOut;

    Helpers::drawRect(win, {x, y, cell, cell}, colors.surfaceInset, colors.border, 1.f);
    if (item.thumbnail && item.thumbnail->getSize().x > 0 && item.thumbnail->getSize().y > 0) {
        const sf::Vector2u size = item.thumbnail->getSize();
        const float sc = std::min((cell - 8.f) / static_cast<float>(size.x), (cell - 8.f) / static_cast<float>(size.y));
        sf::Sprite sprite(*item.thumbnail);
        sprite.setScale(sc, sc);
        sprite.setPosition(x + (cell - static_cast<float>(size.x) * sc) / 2.f,
                           y + (cell - static_cast<float>(size.y) * sc) / 2.f);
        // An image that is not used is greyed: it stays recognisable.
        if (!used) sprite.setColor(sf::Color(255, 255, 255, 70));
        win.draw(sprite);
    } else {
        Helpers::drawTextC(win, font, item.thumbnailAsked ? "No preview" : "...", colors.muted,
                           x + cell / 2.f, y + cell / 2.f - 6.f, type.helper);
    }
    if (!used) {
        const std::string why = noCaption ? "No caption" : "Taken out";
        Helpers::drawRect(win, {x + 1.f, y + cell - 21.f, cell - 2.f, 20.f}, colors.overlay);
        Helpers::drawTextC(win, font, why, noCaption ? colors.injury : colors.muted,
                           x + cell / 2.f, y + cell - 19.f, type.compact, true);
    }

    Helpers::drawText(win, font, Helpers::fitText(font, item.name, cell, type.compact, true),
                      used ? colors.text : colors.muted, x, y + cell + 3.f, type.compact, true);
    if (!noCaption)
        Helpers::drawText(win, font, Helpers::fitText(font, item.caption, cell, type.helper),
                          colors.muted, x, y + cell + 19.f, type.helper);
}
