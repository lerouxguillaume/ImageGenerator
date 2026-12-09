#include "TrainController.hpp"

#include <algorithm>
#include <thread>
#include <unordered_map>
#include <utility>

#include "../gallery/ImageMetadata.hpp"
#include "../gallery/RecordSummary.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../platform/FileDialogs.hpp"
#include "../prompt/PromptTokenCount.hpp"
#include "../sd/SdLoader.hpp"   // resourceDir()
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

// Gives each item of `fresh` the thumbnail an item of that name had in `old`.
void carryThumbnails(std::vector<TrainView::Item>& old, std::vector<TrainView::Item>& fresh) {
    std::unordered_map<std::string, std::shared_ptr<sf::Texture>> kept;
    for (TrainView::Item& item : old)
        if (item.thumbnail) kept.emplace(item.name, std::move(item.thumbnail));
    for (TrainView::Item& item : fresh) {
        if (const auto it = kept.find(item.name); it != kept.end()) {
            item.thumbnail      = std::move(it->second);
            item.thumbnailAsked = true;
        }
    }
}

} // namespace

TrainController::TrainController(AppConfig& config)
    : config_(config)
    , thumbQueue_(thumbWorkers())
{}

void TrainController::enter(TrainView& view) {
    view.message.clear();
    view.mode = TrainView::Mode::Dataset;
    editorIndex_ = train::kNoCell;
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
    if (const auto picked = folderDialog_.poll();
        picked && !picked->empty() && view.mode == TrainView::Mode::Dataset)
        open(*picked, view);
    takeThumbnails(view);
    queueVisibleThumbnails(view);
    if (view.mode == TrainView::Mode::Editor) updateEditor(view);
}

// ── Events ───────────────────────────────────────────────────────────────────

void TrainController::handleEvent(const sf::Event& e, sf::RenderWindow& win, TrainView& view,
                                  AppScreen& appScreen) {
    using Mode = TrainView::Mode;
    if (e.type == sf::Event::Closed) { win.close(); return; }

    if (e.type == sf::Event::KeyPressed && e.key.code == sf::Keyboard::Escape) {
        if (view.mode == Mode::Editor) {
            // First out of the field, then out of the image, the changes dropped.
            if (view.captionArea.isActive()) { view.captionArea.setActive(false); return; }
            view.message.clear();
            editorIndex_ = train::kNoCell;
            view.mode    = Mode::Dataset;
        } else if (view.mode == Mode::Picker) {
            view.message.clear();
            view.mode = Mode::Dataset;
        } else {
            appScreen = AppScreen::MENU;
        }
        return;
    }

    if (e.type == sf::Event::MouseWheelScrolled) {
        const sf::Vector2f pos = win.mapPixelToCoords({e.mouseWheelScroll.x, e.mouseWheelScroll.y});
        if (view.mode == Mode::Editor) {
            if (view.captionArea.getRect().contains(pos))
                view.captionArea.handleScroll(e.mouseWheelScroll.delta > 0 ? -1.f : 1.f);
        } else if (view.gridRegion.contains(pos)) {
            float& scroll = view.mode == Mode::Picker ? view.pickerScroll : view.scroll;
            scroll = std::clamp(scroll - e.mouseWheelScroll.delta * kWheelStep, 0.f, view.scrollMax);
        }
        return;
    }

    if (e.type == sf::Event::MouseButtonPressed && e.mouseButton.button == sf::Mouse::Left) {
        const sf::Vector2f pos = win.mapPixelToCoords({e.mouseButton.x, e.mouseButton.y});
        switch (view.mode) {
            case Mode::Dataset: clickDataset(pos, view, appScreen); break;
            case Mode::Picker:  clickPicker(pos, view);             break;
            case Mode::Editor:  clickEditor(pos, view);             break;
        }
        return;
    }

    // Typing, the keys of the field, a drag selection.
    if (view.mode == Mode::Editor) view.captionArea.handleEvent(e);
}

std::size_t TrainController::cellAt(sf::Vector2f pos, const TrainView& view, float scroll,
                                    std::size_t count, bool* inTick) const {
    if (inTick) *inTick = false;
    if (!view.gridRegion.contains(pos)) return train::kNoCell;
    const float x = pos.x - view.gridRegion.left;
    const float y = pos.y - view.gridRegion.top + scroll;
    const std::size_t index = train::gridCellAt(view.gridLayout, count, x, y);
    if (index != train::kNoCell && inTick) {
        const train::GridBox t = train::gridTickBox(train::gridBox(view.gridLayout, index));
        *inTick = x >= t.x && x < t.x + t.w && y >= t.y && y < t.y + t.h;
    }
    return index;
}

void TrainController::clickDataset(sf::Vector2f pos, TrainView& view, AppScreen& appScreen) {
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
    if (view.btnAdd.contains(pos)) {
        if (!openFolder_.empty()) openPicker(view);
        return;
    }
    for (std::size_t i = 0; i < view.recentRects.size() && i < view.recent.size(); ++i) {
        if (view.recentRects[i].contains(pos)) {
            open(view.recent[i].path, view);
            return;
        }
    }

    bool inTick = false;
    const std::size_t index = cellAt(pos, view, view.scroll, dataset_.images.size(), &inTick);
    if (index == train::kNoCell) return;
    const train::DatasetImage& image = dataset_.images[index];
    if (inTick && image.hasCaption()) {
        // The tick: out of the trainings, or back in. dataset.json only.
        view.message.clear();
        if (!train::setLeftOut(platform::appPath(openFolder_), image.name, !image.leftOut))
            view.message = "The tick could not be written (dataset.json in the dataset's folder).";
        reload(view, /*keepThumbnails=*/true);
        return;
    }
    openEditor(index, view);
}

void TrainController::clickPicker(sf::Vector2f pos, TrainView& view) {
    if (view.btnBack.contains(pos) || view.btnPickerCancel.contains(pos)) {
        view.message.clear();
        view.mode = TrainView::Mode::Dataset;
        return;
    }
    if (view.btnPickerAdd.contains(pos)) {
        if (view.pickerTicked > 0) addTicked(view);
        return;
    }
    // The whole image is the tick here: there is nothing else to do with it.
    const std::size_t index = cellAt(pos, view, view.pickerScroll, view.pickerItems.size());
    if (index == train::kNoCell) return;
    TrainView::Item& item = view.pickerItems[index];
    if (item.inDataset) return;
    item.ticked = !item.ticked;
    view.pickerTicked += item.ticked ? 1 : -1;
}

void TrainController::clickEditor(sf::Vector2f pos, TrainView& view) {
    if (view.captionArea.getRect().contains(pos)) {
        view.captionArea.handleClick(pos);
        return;
    }
    view.captionArea.setActive(false);

    const std::size_t count = dataset_.images.size();
    if (view.btnBack.contains(pos) || view.btnSave.contains(pos)) {
        leaveEditor(train::kNoCell, view);
    } else if (view.btnPrevious.contains(pos) && view.hasPrevious) {
        leaveEditor(editorIndex_ - 1, view);
    } else if (view.btnNext.contains(pos) && view.hasNext) {
        leaveEditor(editorIndex_ + 1, view);
    } else if (view.btnNextWithout.contains(pos) && view.hasNextWithout) {
        // Looked for once this caption is saved: this image may just have got one.
        if (!saveCaption(view)) return;
        reload(view, /*keepThumbnails=*/true);
        const std::size_t next = editorIndex_ < count ? train::nextWithoutCaption(dataset_, editorIndex_)
                                                      : train::kNoCell;
        if (next != train::kNoCell) openEditor(next, view);
        else                        leaveEditor(train::kNoCell, view);
    } else if (view.btnFromPrompt.contains(pos) && view.promptOffered) {
        // One undoable edit: Ctrl+Z gives back what was typed.
        view.captionArea.replaceTextUndoable(editorPrompt_);
        view.captionArea.setActive(true);
    }
}

// ── The dataset ──────────────────────────────────────────────────────────────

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

    // What was queued belongs to the list that is replaced.
    thumbQueue_.clear();
    std::vector<TrainView::Item> items;
    items.reserve(dataset_.images.size());
    for (const train::DatasetImage& image : dataset_.images) {
        TrainView::Item item;
        item.name    = image.name;
        item.caption = image.caption;
        item.leftOut = image.leftOut;
        items.push_back(std::move(item));
    }
    if (keepThumbnails) carryThumbnails(view.items, items);
    view.items = std::move(items);
    // The picker's own were dropped from the queue too: asked again when seen.
    for (TrainView::Item& item : view.pickerItems)
        if (!item.thumbnail) item.thumbnailAsked = false;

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

// ── Adding images ────────────────────────────────────────────────────────────

void TrainController::openPicker(TrainView& view) {
    const std::string out = platform::appPath(config_.outputDir);
    pickerEntries_ = gallery::scan(out);

    std::vector<TrainView::Item> items;
    items.reserve(pickerEntries_.size());
    for (const gallery::ImageEntry& entry : pickerEntries_) {
        TrainView::Item item;
        item.name      = entry.filename;
        item.inDataset = dataset_.find(entry.filename) != nullptr;
        items.push_back(std::move(item));
    }
    carryThumbnails(view.pickerItems, items);
    view.pickerItems  = std::move(items);
    view.pickerFolder = out;
    view.pickerScroll = 0.f;
    view.pickerTicked = 0;
    view.message.clear();
    view.mode = TrainView::Mode::Picker;
}

void TrainController::addTicked(TrainView& view) {
    const std::filesystem::path folder = platform::appPath(openFolder_);
    std::vector<std::string> added;
    std::string firstError;
    int failed = 0;
    for (std::size_t i = 0; i < view.pickerItems.size() && i < pickerEntries_.size(); ++i) {
        if (!view.pickerItems[i].ticked) continue;
        const train::AddResult result = train::addImage(folder, pickerEntries_[i].path);
        if (result.ok()) {
            const std::u8string name = result.file.filename().u8string();
            added.emplace_back(name.begin(), name.end());
        } else {
            ++failed;
            if (firstError.empty()) firstError = result.error;
        }
    }
    Logger::info("Train: " + std::to_string(added.size()) + " image(s) copied into " + folder.string()
                 + (failed > 0 ? ", " + std::to_string(failed) + " not copied: " + firstError : ""));

    view.mode = TrainView::Mode::Dataset;
    reload(view, /*keepThumbnails=*/true);
    view.message = failed > 0
        ? std::to_string(failed) + (failed == 1 ? " image was" : " images were") + " not copied: " + firstError
        : std::string();
    if (added.empty()) return;

    // The captions next: the first image copied, in the dataset's order.
    for (std::size_t i = 0; i < dataset_.images.size(); ++i) {
        if (std::find(added.begin(), added.end(), dataset_.images[i].name) != added.end()) {
            const std::string kept = view.message;
            openEditor(i, view);
            view.message = kept;
            return;
        }
    }
}

// ── The caption editor ───────────────────────────────────────────────────────

void TrainController::openEditor(std::size_t index, TrainView& view) {
    if (index >= dataset_.images.size()) return;
    const train::DatasetImage& image = dataset_.images[index];
    editorIndex_  = index;
    editorLoaded_ = image.caption;
    editorCountedOnce_ = false;

    // The prompt the file records, as the Reuse button reads it (an image
    // copied from the output folder keeps it).
    editorPrompt_.clear();
    if (const auto record = gallery::readRecord(image.file))
        editorPrompt_ = train::captionFromText(gallery::planReuse(*record, {}, -1, {}).positive);

    view.message.clear();
    view.mode           = TrainView::Mode::Editor;
    view.editorName     = image.name;
    view.editorPosition = std::to_string(index + 1) + " of " + std::to_string(dataset_.images.size());
    view.editorImage.reset();
    view.editorImageFailed = false;
    view.captionArea.setText(image.caption);
    view.captionArea.setActive(true);
    view.promptOffered  = !editorPrompt_.empty();
    view.hasPrevious    = index > 0;
    view.hasNext        = index + 1 < dataset_.images.size();
    view.hasNextWithout = train::nextWithoutCaption(dataset_, index) != train::kNoCell;

    // Decoded whole, off the UI thread; a result for another image is dropped.
    imageQueue_.clear();
    const std::string path = image.file.string();
    imageQueue_.submit(path, [path] {
        sf::Image img;
        if (!img.loadFromFile(path)) return sf::Image{};
        return img;
    });
}

bool TrainController::saveCaption(TrainView& view) {
    if (editorIndex_ >= dataset_.images.size()) return true;
    const std::string caption = train::captionFromText(view.captionArea.getText());
    if (caption == editorLoaded_) return true;
    const train::DatasetImage& image = dataset_.images[editorIndex_];
    if (!train::writeCaption(image.file, caption)) {
        view.message = "The caption could not be written beside " + image.name + ".";
        Logger::error("Train: caption not written for " + image.file.string());
        return false;
    }
    editorLoaded_ = caption;
    Logger::info("Train: caption written for " + image.name);
    return true;
}

void TrainController::leaveEditor(std::size_t index, TrainView& view) {
    if (!saveCaption(view)) return;
    reload(view, /*keepThumbnails=*/true);
    if (index != train::kNoCell && index < dataset_.images.size()) {
        openEditor(index, view);
        return;
    }
    editorIndex_ = train::kNoCell;
    view.message.clear();
    view.mode = TrainView::Mode::Dataset;
}

void TrainController::updateEditor(TrainView& view) {
    for (auto& [path, image] : imageQueue_.takeResults()) {
        if (editorIndex_ >= dataset_.images.size() || dataset_.images[editorIndex_].file.string() != path)
            continue;
        auto texture = std::make_shared<sf::Texture>();
        if (image.getSize().x > 0 && texture->loadFromImage(image)) {
            texture->setSmooth(true);
            view.editorImage = std::move(texture);
        } else {
            view.editorImageFailed = true;
        }
    }

    // The token count, when the text changed: the app's tokenizer, no model run.
    const std::string& text = view.captionArea.getText();
    if (editorCountedOnce_ && text == editorCounted_) return;
    editorCounted_     = text;
    editorCountedOnce_ = true;
    if (const ClipTokenizer* tok = tokenizer()) {
        const int tokens = prompt_tokens::count(*tok, train::captionFromText(text));
        view.tokens     = train::tokensLine(tokens);
        view.tokensWarn = train::tokensOver(tokens);
    } else {
        view.tokens.clear();
        view.tokensWarn = false;
    }
}

const ClipTokenizer* TrainController::tokenizer() {
    if (!tokenizer_ && !tokenizerFailed_) {
        try {
            const auto modelsDir = sd::resourceDir() / "models";
            tokenizer_ = std::make_unique<ClipTokenizer>(
                (modelsDir / "vocab.json").string(), (modelsDir / "merges.txt").string());
        } catch (const std::exception& ex) {
            tokenizerFailed_ = true;
            Logger::error(std::string("Train: caption token count unavailable: ") + ex.what());
        }
    }
    return tokenizer_.get();
}

// ── Thumbnails ───────────────────────────────────────────────────────────────

void TrainController::queueVisibleThumbnails(TrainView& view) {
    // Only the rows in view are decoded: a folder of hundreds of images costs
    // what is looked at.
    const bool picker = view.mode == TrainView::Mode::Picker;
    if (view.mode == TrainView::Mode::Editor) return;
    std::vector<TrainView::Item>& items = picker ? view.pickerItems : view.items;
    const std::size_t known = picker ? pickerEntries_.size() : dataset_.images.size();
    const std::size_t last  = std::min(view.visible.last, std::min(items.size(), known));
    for (std::size_t i = view.visible.first; i < last; ++i) {
        TrainView::Item& item = items[i];
        if (item.thumbnailAsked) continue;
        item.thumbnailAsked = true;
        const std::string path = picker ? pickerEntries_[i].path : dataset_.images[i].file.string();
        thumbQueue_.submit(path, [path] { return ui::loadThumbnail(path, kThumbSide); });
    }
}

void TrainController::takeThumbnails(TrainView& view) {
    for (auto& [path, image] : thumbQueue_.takeResults()) {
        if (image.getSize().x == 0 || image.getSize().y == 0) continue;   // not readable: "No preview"
        TrainView::Item* target = nullptr;
        for (std::size_t i = 0; i < dataset_.images.size() && i < view.items.size() && !target; ++i)
            if (dataset_.images[i].file.string() == path) target = &view.items[i];
        for (std::size_t i = 0; i < pickerEntries_.size() && i < view.pickerItems.size() && !target; ++i)
            if (pickerEntries_[i].path == path) target = &view.pickerItems[i];
        if (!target) continue;
        auto texture = std::make_shared<sf::Texture>();
        if (texture->loadFromImage(image)) {
            texture->setSmooth(true);
            target->thumbnail = std::move(texture);
        }
    }
}
