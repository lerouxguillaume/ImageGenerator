#include "TrainController.hpp"

#include <algorithm>
#include <memory>
#include <thread>
#include <unordered_map>
#include <utility>

#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../platform/FileDialogs.hpp"
#include "../train/TrainScreen.hpp"
#include "../ui/Thumbnail.hpp"

namespace {

// The side a thumbnail is decoded to: the cell less its frame.
constexpr unsigned kThumbSide = static_cast<unsigned>(train::kGridCell) - 8u;
constexpr float    kWheelStep = 60.f;

// Each worker holds one full-size decoded image at a time.
unsigned thumbWorkers() {
    const unsigned hw = std::thread::hardware_concurrency();
    return std::clamp(hw > 1 ? hw - 1 : 1u, 1u, 4u);
}

} // namespace

TrainController::TrainController(AppConfig& config)
    : config_(config)
    , thumbQueue_(thumbWorkers())
{}

void TrainController::enter(TrainView& view) {
    view.message.clear();
    if (!openFolder_.empty()) {
        reload(view, /*keepThumbnails=*/true);
    } else if (!config_.trainDatasets.empty()) {
        // The dataset of the last session. One that is gone is not an error to
        // show at each opening: its row stays in the list and says so when clicked.
        const std::string& last = config_.trainDatasets.front();
        if (train::openRefusal(platform::appPath(last), platform::appPath(config_.outputDir)).empty())
            open(last, view);
    }
    syncRecent(view);
}

void TrainController::update(TrainView& view) {
    if (const auto picked = folderDialog_.poll(); picked && !picked->empty())
        open(*picked, view);
    takeThumbnails(view);
    queueVisibleThumbnails(view);
}

void TrainController::handleEvent(const sf::Event& e, sf::RenderWindow& win, TrainView& view,
                                  AppScreen& appScreen) {
    if (e.type == sf::Event::Closed) { win.close(); return; }
    if (e.type == sf::Event::KeyPressed && e.key.code == sf::Keyboard::Escape) {
        appScreen = AppScreen::MENU;
        return;
    }
    if (e.type == sf::Event::MouseWheelScrolled) {
        const sf::Vector2f pos = win.mapPixelToCoords({e.mouseWheelScroll.x, e.mouseWheelScroll.y});
        if (view.gridRegion.contains(pos))
            view.scroll = std::clamp(view.scroll - e.mouseWheelScroll.delta * kWheelStep, 0.f, view.scrollMax);
        return;
    }
    if (e.type == sf::Event::MouseButtonPressed && e.mouseButton.button == sf::Mouse::Left)
        handleClick(win.mapPixelToCoords({e.mouseButton.x, e.mouseButton.y}), view, appScreen);
}

void TrainController::handleClick(sf::Vector2f pos, TrainView& view, AppScreen& appScreen) {
    if (view.btnBack.contains(pos)) {
        appScreen = AppScreen::MENU;
        return;
    }
    if (view.btnOpen.contains(pos)) {
        // On the open dataset's folder, else the one opened last, else where the
        // system opens it. A chooser already open: the click is dropped.
        // (Not named `near`: a macro of <windows.h>.)
        const std::string from = !openFolder_.empty()             ? openFolder_
                               : !config_.trainDatasets.empty()   ? config_.trainDatasets.front()
                                                                  : std::string();
        folderDialog_.start([startPath = platform::dialogStartFolder(from, platform::executableDir())] {
            return platform::pickFolder(startPath);
        });
        return;
    }
    if (view.btnRefresh.contains(pos)) {
        if (!openFolder_.empty()) {
            view.message.clear();
            reload(view, /*keepThumbnails=*/false);
        }
        return;
    }
    for (std::size_t i = 0; i < view.recentRects.size() && i < view.recent.size(); ++i) {
        if (view.recentRects[i].contains(pos)) {
            open(view.recent[i].path, view);
            return;
        }
    }
}

void TrainController::open(const std::string& folder, TrainView& view) {
    const std::string refusal =
        train::openRefusal(platform::appPath(folder), platform::appPath(config_.outputDir));
    if (!refusal.empty()) {
        view.message = refusal;
        Logger::info("Train: folder not opened (" + folder + "): " + refusal);
        return;
    }
    view.message.clear();
    openFolder_ = folder;
    view.scroll = 0.f;
    reload(view, /*keepThumbnails=*/false);
    Logger::info("Train: dataset opened: " + folder + " (" + view.counts + ")");

    std::vector<std::string> recent = train::withRecent(config_.trainDatasets, folder);
    if (recent != config_.trainDatasets) {
        config_.trainDatasets = std::move(recent);
        config_.save(platform::appPath("config.json"));
    }
    syncRecent(view);
}

void TrainController::reload(TrainView& view, bool keepThumbnails) {
    dataset_ = train::readDataset(platform::appPath(openFolder_));

    std::unordered_map<std::string, std::shared_ptr<sf::Texture>> kept;
    if (keepThumbnails)
        for (TrainView::Item& item : view.items)
            if (item.thumbnail) kept.emplace(item.name, std::move(item.thumbnail));
    // What was queued belongs to the list that is replaced.
    thumbQueue_.clear();

    view.items.clear();
    view.items.reserve(dataset_.images.size());
    for (const train::DatasetImage& image : dataset_.images) {
        TrainView::Item item;
        item.name    = image.name;
        item.caption = image.caption;
        item.leftOut = image.leftOut;
        if (const auto it = kept.find(image.name); it != kept.end()) {
            item.thumbnail      = std::move(it->second);
            item.thumbnailAsked = true;
        }
        view.items.push_back(std::move(item));
    }
    view.datasetOpen = true;
    view.folder      = platform::appPath(openFolder_);
    view.counts      = train::countsLine(dataset_);
    view.countsWarn  = dataset_.usedCount() < dataset_.images.size();
}

void TrainController::syncRecent(TrainView& view) const {
    view.recent.clear();
    view.currentRecent = -1;
    for (const std::string& folder : config_.trainDatasets) {
        std::filesystem::path p(folder);
        if (!p.has_filename()) p = p.parent_path();   // "a/b/": the name is "b"
        if (!openFolder_.empty() && train::sameFolder(folder, openFolder_))
            view.currentRecent = static_cast<int>(view.recent.size());
        view.recent.push_back({p.filename().string(), folder});
    }
}

void TrainController::queueVisibleThumbnails(TrainView& view) {
    // Only the rows in view are decoded: a folder of hundreds of images costs
    // what is looked at.
    const std::size_t last = std::min(view.visible.last, std::min(view.items.size(), dataset_.images.size()));
    for (std::size_t i = view.visible.first; i < last; ++i) {
        TrainView::Item& item = view.items[i];
        if (item.thumbnailAsked) continue;
        item.thumbnailAsked = true;
        const std::string path = dataset_.images[i].file.string();
        thumbQueue_.submit(path, [path] { return ui::loadThumbnail(path, kThumbSide); });
    }
}

void TrainController::takeThumbnails(TrainView& view) {
    for (auto& [path, image] : thumbQueue_.takeResults()) {
        if (image.getSize().x == 0 || image.getSize().y == 0) continue;   // not readable: "No preview"
        const std::size_t count = std::min(view.items.size(), dataset_.images.size());
        for (std::size_t i = 0; i < count; ++i) {
            if (dataset_.images[i].file.string() != path) continue;
            auto texture = std::make_shared<sf::Texture>();
            if (texture->loadFromImage(image)) {
                texture->setSmooth(true);
                view.items[i].thumbnail = std::move(texture);
            }
            break;
        }
    }
}
