#pragma once
#include <cstddef>
#include <memory>
#include <string>
#include <vector>
#include <SFML/Graphics.hpp>

#include "Screen.hpp"
#include "../train/TrainScreen.hpp"

// The Train screen: a bar (back to the menu, Open a folder, Refresh), the
// datasets opened last on the left, the open dataset's images as a grid on the
// right. It only draws what TrainController puts in it and says where its
// buttons are; where each image goes is train::gridLayout (TrainScreen.hpp).
// docs/70_ui/ui_architecture.md, "Train screen".
class TrainView : public Screen {
public:
    // ── What to show (written by the controller) ─────────────────────────────
    struct Recent {
        std::string name;   // the folder's own name
        std::string path;   // the whole path, as config.json holds it
    };
    struct Item {
        std::string name;                     // the image's file name
        std::string caption;                  // empty: none
        bool        leftOut = false;          // taken out by the user's tick
        std::shared_ptr<sf::Texture> thumbnail;
        bool        thumbnailAsked = false;   // queued or tried: not asked twice
    };

    std::vector<Recent> recent;
    int                 currentRecent = -1;   // the row of the open dataset
    bool                datasetOpen   = false;
    std::string         folder;               // the open dataset's path
    std::string         counts;               // train::countsLine
    bool                countsWarn    = false; // some images are not used
    std::string         message;              // why a folder was not opened
    std::vector<Item>   items;
    float               scroll        = 0.f;  // of the grid, in pixels

    // ── What the last render() laid out (read by the controller) ─────────────
    sf::FloatRect              btnBack;
    sf::FloatRect              btnOpen;
    sf::FloatRect              btnRefresh;
    std::vector<sf::FloatRect> recentRects;   // one per row of `recent`
    sf::FloatRect              gridRegion;    // empty when no grid is drawn
    float                      scrollMax = 0.f;
    train::GridRange           visible;       // the images with a row in view

    void render(sf::RenderWindow& win) override;

private:
    void drawBar(sf::RenderWindow& win, float winW);
    void drawRecent(sf::RenderWindow& win, const sf::FloatRect& column);
    void drawGrid(sf::RenderWindow& win, const sf::FloatRect& region);
    void drawCell(sf::RenderWindow& win, const Item& item, float x, float y);
};
