#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <SFML/Graphics.hpp>

#include "Screen.hpp"
#include "../train/TrainScreen.hpp"
#include "../ui/widgets/MultiLineTextArea.hpp"

// The Train screen. Three pages under one bar:
//   Dataset — the datasets opened last on the left, the open dataset's images
//             as a grid on the right (a tick takes an image out of a training,
//             a click opens its caption);
//   Picker  — the output folder's images as a grid to tick, to copy them in;
//   Editor  — one image shown large with its caption to write.
// It only draws what TrainController puts in it and says where its buttons
// are; where each image goes is train::gridLayout (TrainScreen.hpp).
// docs/70_ui/ui_architecture.md, "Train screen".
class TrainView : public Screen {
public:
    enum class Mode : std::uint8_t { Dataset, Picker, Editor };

    // ── What to show (written by the controller) ─────────────────────────────
    struct Recent {
        std::string name;   // the folder's own name
        std::string path;   // the whole path, as config.json holds it
    };
    struct Item {
        std::string name;                     // the image's file name
        std::string caption;                  // empty: none (always empty in the picker)
        bool        leftOut   = false;        // dataset: taken out by the user's tick
        bool        ticked    = false;        // picker: to be added
        bool        inDataset = false;        // picker: a file of that name is in the dataset
        std::shared_ptr<sf::Texture> thumbnail;
        bool        thumbnailAsked = false;   // queued or tried: not asked twice
    };

    Mode                mode = Mode::Dataset;
    std::string         message;              // what could not be done, in red

    // Dataset page.
    std::vector<Recent> recent;
    int                 currentRecent = -1;   // the row of the open dataset
    bool                datasetOpen   = false;
    std::string         folder;               // the open dataset's path
    std::string         counts;               // train::countsLine
    bool                countsWarn    = false; // some images are not used
    std::vector<Item>   items;
    float               scroll        = 0.f;  // of the grid, in pixels

    // Picker page.
    std::string         pickerFolder;         // the output folder
    std::vector<Item>   pickerItems;
    float               pickerScroll  = 0.f;
    int                 pickerTicked  = 0;

    // Editor page.
    std::string         editorName;           // the image's file name
    std::string         editorPosition;       // "3 of 23"
    std::shared_ptr<sf::Texture> editorImage; // none yet, or not readable
    bool                editorImageFailed = false;
    MultiLineTextArea   captionArea{2000, 9};
    std::string         tokens;               // train::tokensLine; empty: no count
    bool                tokensWarn     = false;
    bool                promptOffered  = false; // the file records a prompt
    bool                hasPrevious    = false;
    bool                hasNext        = false;
    bool                hasNextWithout = false;

    // ── What the last render() laid out (read by the controller) ─────────────
    // A button that is not on the page drawn is an empty rectangle.
    sf::FloatRect              btnBack;
    sf::FloatRect              btnOpen, btnRefresh, btnAdd;                 // Dataset
    sf::FloatRect              btnPickerAdd, btnPickerCancel;               // Picker
    sf::FloatRect              btnFromPrompt, btnPrevious, btnNext, btnNextWithout, btnSave;   // Editor
    std::vector<sf::FloatRect> recentRects;   // one per row of `recent`
    sf::FloatRect              gridRegion;    // of the page's grid; empty when none is drawn
    train::GridLayout          gridLayout;
    float                      scrollMax = 0.f;
    train::GridRange           visible;       // the images with a row in view

    void render(sf::RenderWindow& win) override;

private:
    void drawBar(sf::RenderWindow& win, float winW);
    void drawDatasetPage(sf::RenderWindow& win, float winW, float winH);
    void drawPickerPage(sf::RenderWindow& win, float winW, float winH);
    void drawEditorPage(sf::RenderWindow& win, float winW, float winH);
    void drawRecent(sf::RenderWindow& win, const sf::FloatRect& column);
    void drawGrid(sf::RenderWindow& win, const sf::FloatRect& region, std::vector<Item>& list, float& listScroll);
    void drawCell(sf::RenderWindow& win, const Item& item, float x, float y);
    void drawTick(sf::RenderWindow& win, const train::GridBox& box, bool ticked);
};
