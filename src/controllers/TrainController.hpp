#pragma once
#include <filesystem>
#include <string>
#include <SFML/Graphics.hpp>

#include "../config/AppConfig.hpp"
#include "../gallery/WorkQueue.hpp"
#include "../train/TrainDataset.hpp"
#include "../views/TrainView.hpp"
#include "DialogTask.hpp"
#include "MenuController.hpp"   // AppScreen

// The Train screen's events and state: which dataset is open, the datasets
// opened last (config.json), the thumbnails of the images in view. This first
// part only shows a dataset: nothing here writes into its folder.
// The rules are headless (src/train/TrainScreen.hpp); the drawing is TrainView.
class TrainController {
public:
    // `config` is the app's (the output folder is read, `trainDatasets` written);
    // it outlives this.
    explicit TrainController(AppConfig& config);

    // The screen was just opened from the menu: the dataset opened last is
    // opened again, or the open one read again (its files may have changed).
    void enter(TrainView& view);

    // Each frame while the screen is shown, before the events.
    void update(TrainView& view);

    void handleEvent(const sf::Event& event, sf::RenderWindow& win, TrainView& view, AppScreen& appScreen);

private:
    void handleClick(sf::Vector2f pos, TrainView& view, AppScreen& appScreen);
    // Opens `folder` and puts it first in the list, or says in `view.message`
    // why not (the dataset that was open stays).
    void open(const std::string& folder, TrainView& view);
    // Reads the open dataset's folder again. `keepThumbnails`: an image whose
    // name is still there keeps the one it has.
    void reload(TrainView& view, bool keepThumbnails);
    void syncRecent(TrainView& view) const;
    void queueVisibleThumbnails(TrainView& view);
    void takeThumbnails(TrainView& view);

    AppConfig&              config_;
    std::string             openFolder_;   // as chosen; empty: no dataset open
    train::Dataset          dataset_;
    DialogTask<std::string> folderDialog_;
    // Keyed by the image's path: a result for a dataset that was left is dropped.
    gallery::WorkQueue<std::string, sf::Image> thumbQueue_;
};
