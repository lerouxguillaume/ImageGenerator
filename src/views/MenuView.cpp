#include "MenuView.hpp"

#include "../ui/Buttons.hpp"
#include "../ui/Helpers.hpp"
#include "../ui/Logo.hpp"
#include "../ui/Theme.h"

void MenuView::render(sf::RenderWindow& win) {
    const auto& theme = Theme::instance();
    const auto& colors = theme.colors();
    const auto& type = theme.typography();
    const float cx = static_cast<float>(win.getSize().x) / 2.f;
    const float cy = static_cast<float>(win.getSize().y) / 2.f;
    const float winW = static_cast<float>(win.getSize().x);
    const float winH = static_cast<float>(win.getSize().y);

    win.clear(colors.bg);

    Helpers::drawRect(win, {48.f, 42.f, winW - 96.f, winH - 84.f}, colors.surfaceInset, colors.border, 1.f);
    Helpers::drawRect(win, {72.f, 70.f, winW - 144.f, winH - 140.f}, colors.panel, colors.border, 1.f);

    Logo::draw(win, cx, cy - 196.f, 52.f);
    Helpers::drawTextC(win, font, "Image Generator", colors.text, cx, cy - 112.f, 40, true);
    Helpers::drawTextC(win, font, "Generate images, edit them with an input image, import models, and train a LoRA.",
                       colors.muted, cx, cy - 64.f, type.sectionTitle, false);

    const float cardW = 348.f;
    const float cardH = 228.f;
    const float cardX = cx - cardW / 2.f;
    const float cardY = cy - 20.f;
    Helpers::drawRect(win, {cardX, cardY, cardW, cardH}, colors.panel2, colors.border, 1.f);
    Helpers::drawText(win, font, "Workspace", colors.gold, cardX + 18.f, cardY + 16.f, type.sectionTitle, true);

    const float bw  = cardW - 40.f;
    const float bh  = 42.f;
    const float gap = 10.f;
    btnImageGen   = {cardX + 20.f, cardY + 48.f,                    bw, bh};
    btnImportModel= {cardX + 20.f, btnImageGen.top  + bh + gap,     bw, bh};
    drawButton(win, btnImageGen,   "Generate Images", colors.blue,   colors.goldLt, false, 13, font);
    btnTrain      = {cardX + 20.f, btnImportModel.top + bh + gap,   bw, bh};
    drawButton(win, btnImportModel,"Import Model",    colors.panel,  colors.muted,  false, 13, font);
    drawButton(win, btnTrain,      "Train a LoRA",    colors.panel,  colors.muted,  false, 13, font);

}
