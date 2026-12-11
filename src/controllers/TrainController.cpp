#include "TrainController.hpp"
#include "../family/ModelFamily.hpp"

#include <algorithm>
#include <thread>
#include <unordered_map>
#include <utility>

#include "../gallery/ImageMetadata.hpp"
#include "../import/ImportPlan.hpp"
#include "../import/ModelStore.hpp"
#include "../gallery/RecordSummary.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../platform/FileDialogs.hpp"
#include "../platform/FileDrop.hpp"
#include "../prompt/PromptTokenCount.hpp"
#include "../sheet/ContactSheet.hpp"
#include "../sd/ort/SdLoader.hpp"   // clipTokenizer()
#include "../sd/core/SdNoise.hpp"    // randomSeed()
#include "../train/TrainScreen.hpp"
#include "../ui/Thumbnail.hpp"

namespace {

// The side a thumbnail is decoded to: the cell less its frame.
constexpr unsigned kThumbSide = static_cast<unsigned>(train::kGridCell) - 8u;
constexpr float    kWheelStep = 60.f;
// An image of the sheet is shown as large as its cell: read at this side.
constexpr unsigned kSheetImageSide = 640u;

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

TrainController::TrainController(settings::Store& settings, sd::Pipeline& pipeline)
    : settings_(settings)
    , config_(settings.get())
    , thumbQueue_(thumbWorkers(), "train thumbs")
    , generationService_(pipeline)
    , trainer_(platform::executableDir() / "scripts", platform::localDataDir())
    , sheet_(
          // One image of the sheet: a generation as the Generate screen runs it.
          [this](const train::SheetItem& item, std::stop_token stop, std::atomic<int>& step) -> std::string {
              const std::size_t index = static_cast<std::size_t>(std::max(1, item.epoch.number) - 1);
              if (index >= sheetJobs_.size()) return "no job for this image";
              GenerationProgress progress;
              progress.step = &step;
              const JobOutcome outcome = generationService_.run(sheetJobs_[index], progress, std::move(stop));
              return outcome.kind == JobOutcome::Kind::Failed ? outcome.message : std::string();
          },
          [](const std::vector<std::string>& images, const std::string& file) { sheet::writeSheet(images, file); })
{}

TrainController::~TrainController() {
    if (trainer_.isRunning())
        Logger::info("Train: training ended (stopped): the app was closed while it ran.");
    if (sheet_.isRunning())
        Logger::info("Train: the sheet of the epochs was stopped: the app was closed while it was made.");
}

void TrainController::enter(TrainView& view) {
    if (trainer_.isRunning() || sheet_.isRunning()) return;   // its page is the one shown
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
    if (const auto files = filesDialog_.poll();
        files && !files->empty() && view.mode == TrainView::Mode::Dataset && !openFolder_.empty())
        addFromOutside(*files, view);
    // Files dropped on the window (Windows): as the files of the chooser.
    view.dropOffered = platform::fileDropAvailable();
    view.dropHeld    = platform::filesHeldOver() && takesDroppedFiles(view);
    if (const std::vector<std::string> dropped = platform::takeDroppedFiles();
        !dropped.empty() && takesDroppedFiles(view))
        addFromOutside(dropped, view);
    takeThumbnails(view);
    queueVisibleThumbnails(view);
    if (view.mode == TrainView::Mode::Editor) updateEditor(view);
    if (view.mode == TrainView::Mode::Training) {
        // A generation was running when the card was read: once it has ended,
        // the models are given back and the checks read the card again.
        if (waitingForGeneration_ && !trainer_.isRunning() && !view.checksPending
            && giveBackModels_ && giveBackModels_()) {
            waitingForGeneration_ = false;
            view.message.clear();
            requestChecks(view);
        }
        if (const auto picked = checkpointDialog_.poll(); picked && !picked->empty() && !trainer_.isRunning()) {
            settings_.change([&](AppConfig& c) { c.trainCheckpoints[checkpointFor_] = *picked; });
            showModel(view);
            requestChecks(view);
        }
        // A setting typed: checked again once the typing has paused.
        if (settingsDirty_ && dirtyClock_.getElapsedTime().asSeconds() > 0.5f && !trainer_.isRunning())
            requestChecks(view);
        takeChecks(view);
        expireAsks(view);
        updateRun(view);
    }
    if (view.mode == TrainView::Mode::Sheet) {
        // "A generation is running": once it has ended the line is no longer true.
        if (sheetWaitingForGeneration_ && giveBackModels_ && giveBackModels_()) {
            sheetWaitingForGeneration_ = false;
            view.message.clear();
        }
        updateSheet(view);
    }
}

// ── Events ───────────────────────────────────────────────────────────────────

void TrainController::handleEvent(const sf::Event& e, sf::RenderWindow& win, TrainView& view,
                                  AppScreen& appScreen) {
    using Mode = TrainView::Mode;
    if (e.type == sf::Event::Closed) { win.close(); return; }

    if (e.type == sf::Event::KeyPressed && e.key.code == sf::Keyboard::Escape) {
        if (view.mode == Mode::Training) {
            if (view.activeField != TrainView::Field::None) { view.activeField = TrainView::Field::None; return; }
            // Not left while a training runs: Stop is the way out.
            if (trainer_.isRunning()) return;
            view.message.clear();
            view.mode = Mode::Dataset;
        } else if (view.mode == Mode::Sheet) {
            if (view.activeField != TrainView::Field::None) { view.activeField = TrainView::Field::None; return; }
            // Not left while the sheet is made: Stop is the way out.
            if (sheet_.isRunning()) return;
            leaveSheet(view);
        } else if (view.mode == Mode::Editor) {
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
        } else if (view.mode == Mode::Training) {
            // The list of the trainings, a row at a time.
            if (view.runsRegion.contains(pos) && !trainer_.isRunning()) {
                const int rows = static_cast<int>(view.runRows.size());
                const int last = std::max(0, rows - std::max(1, view.runsFit));
                const int to   = view.runsFirst + (e.mouseWheelScroll.delta > 0 ? -1 : 1);
                // Down only while rows are cut off; up always.
                view.runsFirst = std::clamp(to, 0, std::max(view.runsFirst, last));
                view.runArmed  = -1;
                view.runAsk    = TrainView::RunAsk::None;
            }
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
            case Mode::Training: clickTraining(pos, view, appScreen); break;
            case Mode::Sheet:    clickSheet(pos, view, appScreen);  break;
        }
        return;
    }

    // Typing, the keys of the field, a drag selection.
    if (view.mode == Mode::Editor) view.captionArea.handleEvent(e);
    if (view.mode == Mode::Training && !trainer_.isRunning()) {
        using Field = TrainView::Field;
        if (e.type == sf::Event::KeyPressed && e.key.code == sf::Keyboard::Tab) {
            view.activeField = view.activeField == Field::Name ? Field::Trigger
                             : view.activeField == Field::Trigger ? Field::Length : Field::Name;
            return;
        }
        SingleLineTextField* field = view.activeField == Field::Name    ? &view.nameField
                                   : view.activeField == Field::Trigger ? &view.triggerField
                                   : view.activeField == Field::Length  ? &view.lengthField : nullptr;
        if (!field) return;
        const std::string before = field->text();
        field->handleEvent(e);
        if (field->text() != before) {
            settingsDirty_ = true;
            dirtyClock_.restart();
        }
    }
    if (view.mode == Mode::Sheet && !sheet_.isRunning()) {
        using Field = TrainView::Field;
        if (e.type == sf::Event::KeyPressed && e.key.code == sf::Keyboard::Tab) {
            view.activeField = view.activeField == Field::SheetPrompt ? Field::SheetSeed : Field::SheetPrompt;
            return;
        }
        SingleLineTextField* field = view.activeField == Field::SheetPrompt ? &view.sheetPromptField
                                   : view.activeField == Field::SheetSeed   ? &view.sheetSeedField : nullptr;
        if (!field) return;
        const std::string before = field->text();
        field->handleEvent(e);
        if (field->text() != before) showSheet(view);   // the seed and the start button follow
    }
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
    if (view.btnAddFiles.contains(pos) || (dataset_.images.empty() && view.addZone.contains(pos))) {
        if (openFolder_.empty()) return;
        // On the folder the files came from last, else the system's choice.
        filesDialog_.start([startDir = filesFrom_] {
            std::vector<std::string> patterns;
            patterns.reserve(train::kImageExtensions.size() + 1);
            for (const std::string_view ext : train::kImageExtensions) patterns.push_back("*" + std::string(ext));
            patterns.emplace_back("*.txt");
            return platform::pickFiles("Add images to the dataset", {"Images and captions", patterns}, startDir);
        });
        return;
    }
    if (view.btnTrain.contains(pos)) {
        if (!openFolder_.empty()) openTraining(view);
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
    if (recent != config_.trainDatasets)
        settings_.change([&recent](AppConfig& c) { c.trainDatasets = recent; });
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

    afterAdded(added, failed > 0 ? std::to_string(failed) + (failed == 1 ? " image was" : " images were")
                                       + " not copied: " + firstError
                                 : std::string(), view);
}

void TrainController::addFromOutside(const std::vector<std::string>& paths, TrainView& view) {
    const std::filesystem::path folder = platform::appPath(openFolder_);
    std::vector<std::filesystem::path> given;
    given.reserve(paths.size());
    for (const std::string& path : paths) given.push_back(platform::appPath(path));
    if (!given.empty()) filesFrom_ = given.front().parent_path().string();

    const train::IncomingPlan   plan   = train::planIncoming(folder, given);
    const train::IncomingResult result = train::addIncoming(folder, plan);
    std::string note = train::incomingNote(plan);
    if (result.failed > 0)
        note += std::string(note.empty() ? "" : " ") + std::to_string(result.failed)
              + (result.failed == 1 ? " image was" : " images were") + " not copied: " + result.firstError;
    Logger::info("Train: " + std::to_string(paths.size()) + " file(s) given from outside, "
                 + std::to_string(result.added.size()) + " image(s) copied into " + folder.string()
                 + (note.empty() ? "" : " (" + note + ")"));
    afterAdded(result.added, note, view);
}

void TrainController::afterAdded(const std::vector<std::string>& added, const std::string& note,
                                 TrainView& view) {
    view.mode = TrainView::Mode::Dataset;
    reload(view, /*keepThumbnails=*/true);
    view.message = note;
    if (added.empty()) return;

    // The captions next: the first image copied that has none, in the dataset's order.
    for (std::size_t i = 0; i < dataset_.images.size(); ++i) {
        if (dataset_.images[i].hasCaption()) continue;
        if (std::find(added.begin(), added.end(), dataset_.images[i].name) != added.end()) {
            openEditor(i, view);
            view.message = note;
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
            tokenizer_ = &sd::clipTokenizer();
        } catch (const std::exception& ex) {
            tokenizerFailed_ = true;
            Logger::error(std::string("Train: caption token count unavailable: ") + ex.what());
        }
    }
    return tokenizer_;
}

// ── The training page ────────────────────────────────────────────────────────

namespace {

const char* phaseOf(LoraTrainer::State state) {
    using S = LoraTrainer::State;
    switch (state) {
        case S::Preparing: return "Preparing the Python packages";
        case S::Loading:   return "Loading the model";
        case S::Caching:   return "Encoding the captions and the images";
        case S::Training:  return "Training";
        default:           return "";
    }
}

} // namespace

void TrainController::openTraining(TrainView& view) {
    // The models of a family that can be trained on (SDXL): the others are left out.
    models_.clear();
    bool listUnreadable = false;
    try {
        const ImportedModelRegistry registry(model_store::registryPath());
        // A file that is not JSON does not throw: the registry logs it, lists
        // nothing and says so here (QA pass 35b: the page read as "no SDXL
        // model imported").
        listUnreadable = registry.unreadable();
        for (const ImportedModel& m : registry.list())
            if (const auto type = modelfamily::fromId(m.arch); type && modelfamily::of(*type).trainable)
                models_.push_back(m);
    } catch (const std::exception& ex) {
        Logger::error(std::string("Train: the model list cannot be read: ") + ex.what());
        listUnreadable = true;
    }
    modelIndex_ = 0;
    for (std::size_t i = 0; i < models_.size(); ++i)
        if (models_[i].id == config_.lastModelId) modelIndex_ = i;

    // The fields are filled once per dataset: coming back to the page keeps
    // what was typed.
    if (settingsFor_ != openFolder_) {
        settingsFor_ = openFolder_;
        std::filesystem::path p(platform::appPath(openFolder_));
        if (!p.has_filename()) p = p.parent_path();
        const std::u8string name = p.filename().u8string();
        const std::string   text(name.begin(), name.end());
        // The name proposed is one that replaces nothing (kael, then kael_2...).
        view.nameField.setText(train::validDatasetName(text)
                                   ? train::freeName(platform::appPath(config_.loraBaseDir), text) : std::string());
        view.triggerField.clear();
        view.lengthField.setText(std::to_string(train::numbersOf(train::Preset::Character).steps));
        view.presetCharacter = true;
    }
    view.activeField = TrainView::Field::None;
    view.message.clear();
    if (!trainer_.isRunning() && view.run != TrainView::Run::None) view.run = TrainView::Run::None;
    view.mode = TrainView::Mode::Training;
    showModel(view);
    view.runsFirst = 0;
    refreshRuns(view);

    // The card is read with the app's own models given back, or they would
    // count as "in use". While a generation runs they stay, and the checks say
    // what the card has free.
    waitingForGeneration_ = giveBackModels_ && !giveBackModels_();
    // An empty list of models with no word would read as "no SDXL model
    // imported": said first, nothing can be trained without the list.
    if (listUnreadable)
        view.message = "The list of models could not be read (the log has the reason): no model to train on is shown.";
    else if (waitingForGeneration_)
        view.message = "A generation is running: the card is read as it is, and the training cannot start before it ends.";
    requestChecks(view);
}

void TrainController::showModel(TrainView& view) {
    if (models_.empty()) {
        view.modelName.clear();
        view.modelPosition.clear();
        // One line, cut at the column's width: short enough to be read whole.
        view.checkpoint      = "Import an SDXL model first.";
        view.checkpointKnown = false;
        return;
    }
    const ImportedModel& model = models_[modelIndex_];
    view.modelName     = model.id;
    view.modelPosition = models_.size() > 1
        ? std::to_string(modelIndex_ + 1) + " of " + std::to_string(models_.size()) : std::string();
    // Its original file: the one named here, else the one its import recorded.
    std::string file;
    if (const auto named = config_.trainCheckpoints.find(model.id); named != config_.trainCheckpoints.end())
        file = named->second;
    else if (const auto source = import_plan::readFingerprint(model.onnxPath))
        file = source->path;
    view.checkpointKnown = !file.empty();
    view.checkpoint      = file.empty() ? "Its original file is not known: choose it." : "From " + file;
}

train::Settings TrainController::settingsOf(const TrainView& view) const {
    train::Settings s;
    s.name    = view.nameField.text();
    s.trigger = view.triggerField.text();
    s.preset  = view.presetCharacter ? train::Preset::Character : train::Preset::OutfitOrObject;
    // An empty field, or 0: the preset's length.
    try { s.steps = view.lengthField.empty() ? 0 : std::max(0, std::stoi(view.lengthField.text())); }
    catch (const std::exception&) { s.steps = 0; }   // not a number: the preset's length
    return s;
}

void TrainController::requestChecks(TrainView& view) {
    settingsDirty_ = false;
    view.replaceArmed = false;   // the yes was to the checks of before
    ++checkAsked_;
    checked_.reset();
    view.checksPending = true;
    view.canStart      = false;

    train::SetupRequest setup;
    setup.dataset     = platform::appPath(openFolder_);
    setup.settings    = settingsOf(view);
    setup.loraDir     = platform::appPath(config_.loraBaseDir);
    setup.outputDir   = platform::appPath(config_.outputDir);
    setup.scriptsDir  = platform::executableDir() / "scripts";
    setup.venvBaseDir = platform::localDataDir();
    if (!models_.empty()) {
        const ImportedModel& model = models_[modelIndex_];
        setup.modelId   = model.id;
        setup.modelArch = model.arch;
        setup.modelDir  = model.onnxPath;
        if (const auto named = config_.trainCheckpoints.find(model.id); named != config_.trainCheckpoints.end())
            setup.checkpoint = named->second;
    } else {
        setup.modelArch = "none";   // not SDXL: the checks say so
    }
    // The process's tokenizer lives as long as the process: the worker may keep it.
    if (const ClipTokenizer* tok = tokenizer()) {
        setup.countTokens = [tok](const std::string& text) { return prompt_tokens::count(*tok, text); };
    }
    // Off the UI thread: every image is read, the environment's Python is started.
    checkQueue_.clear();
    checkQueue_.submit(checkAsked_, [setup] {
        Checked c;
        c.setup  = setup;
        c.input  = train::gatherCheckInput(setup);
        c.report = train::checkTraining(c.input);
        return c;
    });
}

void TrainController::takeChecks(TrainView& view) {
    for (auto& [asked, checked] : checkQueue_.takeResults()) {
        if (asked != checkAsked_) continue;   // the settings changed since
        checked_ = std::move(checked);
        const train::CheckReport& report = checked_->report;
        view.checksPending = false;
        view.canStart      = report.canStart() && !models_.empty();
        view.blockers.clear();
        view.warnings.clear();
        for (const train::Message& m : report.blockers) view.blockers.push_back(m.text);
        for (const train::Message& m : report.warnings) view.warnings.push_back(m.text);
        view.lengthNote = train::lengthNote(report);
        view.usedLine   = train::usedLine(report, checked_->input.dataset.images.size());
    }
}

void TrainController::clickTraining(sf::Vector2f pos, TrainView& view, AppScreen& appScreen) {
    using Field = TrainView::Field;
    if (trainer_.isRunning()) {
        // Nothing but Stop, asked twice: a click kills hours of work.
        if (view.btnStop.contains(pos)) {
            if (view.stopArmed) {
                trainer_.cancel();
                view.stopArmed = false;
            } else {
                view.stopArmed = true;
                askClock_.restart();
            }
        } else {
            view.stopArmed = false;
        }
        return;
    }

    // The yes to replacing a name is two clicks on Start with nothing between.
    if (!view.btnStart.contains(pos)) view.replaceArmed = false;
    if (clickRuns(pos, view, appScreen)) {
        view.activeField = Field::None;
        return;
    }

    if (view.btnBack.contains(pos)) {
        view.message.clear();
        view.activeField = Field::None;
        view.mode = TrainView::Mode::Dataset;
        reload(view, /*keepThumbnails=*/true);
        return;
    }
    view.activeField = Field::None;
    if (view.nameField.contains(pos))    { view.activeField = Field::Name;    view.nameField.handleClick(pos);    return; }
    if (view.triggerField.contains(pos)) { view.activeField = Field::Trigger; view.triggerField.handleClick(pos); return; }
    if (view.lengthField.contains(pos))  { view.activeField = Field::Length;  view.lengthField.handleClick(pos);  return; }

    if (view.boxSheetAfter.contains(pos)) { view.sheetAfter = !view.sheetAfter; return; }
    if (view.btnSheet.contains(pos)) {
        // The sheet of the name in the field, with the model that training was
        // made on when the list of the trainings knows it.
        const std::string name = settingsOf(view).name;
        std::string modelId;
        for (const train::RunEntry& run : runs_)
            if (run.name == name) modelId = run.record.modelId;
        openSheet(view, name, modelId);
        return;
    }

    const bool several = models_.size() > 1;
    if (several && (view.btnModelPrev.contains(pos) || view.btnModelNext.contains(pos))) {
        const std::size_t n = models_.size();
        modelIndex_ = view.btnModelNext.contains(pos) ? (modelIndex_ + 1) % n : (modelIndex_ + n - 1) % n;
        showModel(view);
        requestChecks(view);
    } else if (view.btnCheckpoint.contains(pos) && !models_.empty()) {
        // On the folder of the file known for this model, else of the last import.
        checkpointFor_ = models_[modelIndex_].id;
        std::string from = config_.importDir;
        if (const auto named = config_.trainCheckpoints.find(checkpointFor_); named != config_.trainCheckpoints.end())
            from = named->second;
        checkpointDialog_.start([startDir = platform::dialogStartFolder(from, platform::executableDir())] {
            return platform::pickFile("Select the model's original file",
                                      {"Safetensors files", {"*.safetensors"}}, startDir);
        });
    } else if (view.btnCharacter.contains(pos) || view.btnOutfit.contains(pos)) {
        const bool character = view.btnCharacter.contains(pos);
        if (character != view.presetCharacter) {
            view.presetCharacter = character;
            requestChecks(view);
        }
    } else if (view.btnCheckAgain.contains(pos)) {
        if (!view.checksPending) {
            view.message.clear();
            waitingForGeneration_ = giveBackModels_ && !giveBackModels_();
            if (waitingForGeneration_)
                view.message = "A generation is running: the card is read as it is, and the training cannot start before it ends.";
            requestChecks(view);
            refreshRuns(view);   // the LoRA folder may have changed outside the app
        }
    } else if (view.btnStart.contains(pos)) {
        // A name that is taken: asked once more, on the button itself.
        const bool ready = !view.checksPending && !settingsDirty_ && checked_ && checked_->report.canStart() && !models_.empty();
        if (ready && checked_->report.replaces() && !view.replaceArmed) {
            view.replaceArmed = true;
            askClock_.restart();
        } else {
            startTraining(view);
        }
    }
}

void TrainController::startTraining(TrainView& view) {
    // Only on checks that answer the settings on screen.
    if (view.checksPending || settingsDirty_ || !checked_ || !checked_->report.canStart() || models_.empty()) return;
    if (giveBackModels_ && !giveBackModels_()) {
        view.message = "A generation is running: the training can be started once it has ended.";
        waitingForGeneration_ = true;
        return;
    }
    const train::TrainRequest request = train::trainRequestOf(checked_->setup, checked_->input, checked_->report);
    if (!trainer_.start(request)) return;
    Logger::info("Train: training started: " + request.settings.name + ", " + std::to_string(request.images.size())
                 + " images, " + std::to_string(checked_->report.steps) + " steps, model " + models_[modelIndex_].id);
    view.message.clear();
    view.activeField = TrainView::Field::None;
    view.run       = TrainView::Run::Running;
    view.stopArmed = false;
    view.replaceArmed = false;
    view.runLog.clear();
    view.runResult.clear();
    view.runResultLog.clear();
    runClock_.restart();
    stepSeen_ = false;
}

// A button that asks twice (Stop, Start under a name that is taken, Delete,
// Remove its files) is taken back by a click elsewhere, and by itself after
// kAskSeconds: left as it is, a click minutes later would stop the training
// or remove the files. One clock: only one of them asks at a time.
void TrainController::expireAsks(TrainView& view) {
    constexpr float kAskSeconds = 4.f;
    const bool asking = view.stopArmed || view.replaceArmed || view.runArmed >= 0;
    if (!asking || askClock_.getElapsedTime().asSeconds() <= kAskSeconds) return;
    view.stopArmed    = false;
    view.replaceArmed = false;
    view.runArmed     = -1;
    view.runAsk       = TrainView::RunAsk::None;
}

void TrainController::updateRun(TrainView& view) {
    if (view.run != TrainView::Run::Running) return;
    using S = LoraTrainer::State;
    const S state = trainer_.state();

    view.runPhase = phaseOf(state);
    view.runStep  = trainer_.step();
    view.runTotal = trainer_.total();
    if (view.runStep > 0 && !stepSeen_) {
        stepSeen_ = true;
        stepClock_.restart();
    }
    view.runTime = train::runTimeText(runClock_.getElapsedTime().asSeconds(),
                                      stepSeen_ ? stepClock_.getElapsedTime().asSeconds() : 0.0,
                                      // The first step was already made when the clock started.
                                      std::max(0, view.runStep - 1), std::max(0, view.runTotal - 1));
    const std::size_t files = trainer_.savedFiles().size();
    const int planned = checked_ ? checked_->report.files : 0;
    view.runFiles = std::to_string(files) + (planned > 0 ? " of " + std::to_string(planned) : "")
                  + (files == 1 && planned == 0 ? " file written" : " files written");
    view.runLog = trainer_.logLines();
    if (trainer_.isRunning()) return;

    // Ended.
    view.stopArmed = false;
    const std::string log = trainer_.logFile().string();
    if (state == S::Done) {
        view.run       = TrainView::Run::Done;
        view.runResult = "The LoRA is " + trainer_.resultFile().string() + ": it is in the LoRA list of the Generate "
                         "screen for SDXL models. The file of each step of the way is in the folder "
                         + train::epochsFolder(checked_ ? checked_->setup.loraDir : std::filesystem::path(),
                                               checked_ ? checked_->setup.settings.name : std::string()).string() + ".";
    } else if (state == S::Cancelled) {
        view.run       = TrainView::Run::Stopped;
        view.runResult = std::to_string(files) + (files == 1 ? " file was" : " files were")
                         + " written before the stop; they stay in the run's folder. A LoRA of that name in the "
                           "LoRA list is as it was.";
    } else {
        view.run       = TrainView::Run::Failed;
        // Two paragraphs: the reason often ends with a path, and the next
        // sentence read as a part of it (QA pass 34).
        view.runResult    = trainer_.status();
        view.runResultLog = "The script's whole output: " + log;
    }
    Logger::info("Train: training ended (" + std::string(state == S::Done ? "done" : state == S::Cancelled ? "stopped" : "failed")
                 + "): " + trainer_.status());
    // The checks again: the LoRA of that name is there now, the card is free again.
    requestChecks(view);
    view.runsFirst = 0;
    refreshRuns(view);   // this run is the first of the list now
    // The sheet of its files, when it was asked for before the start.
    if (state == S::Done && view.sheetAfter && checked_) {
        openSheet(view, checked_->setup.settings.name, checked_->setup.modelId);
        startSheet(view);
    }
}

// ── The trainings that were run ──────────────────────────────────────────────

void TrainController::refreshRuns(TrainView& view) {
    const std::filesystem::path loraDir = platform::appPath(config_.loraBaseDir);
    train::RunGroups groups = train::groupRuns(train::listRuns(loraDir), platform::appPath(openFolder_));
    view.runsOfDataset = static_cast<int>(groups.ofDataset.size());
    runs_ = std::move(groups.ofDataset);
    for (train::RunEntry& run : groups.unknown) runs_.push_back(std::move(run));

    view.runRows.clear();
    for (const train::RunEntry& run : runs_) {
        TrainView::RunRow row;
        row.name   = run.name;
        row.state  = train::runStateLine(run) + ", " + train::sizeText(run.bytes);
        row.facts  = train::runFactsLine(run);
        row.canSheet       = run.files > 0;
        row.canTry         = run.inList && !models_.empty();
        row.canRemoveFiles = run.inList && run.files > 0;
        row.deleteAsk = "Click again to delete \"" + run.name + "\" (" + train::sizeText(run.bytes) + ")";
        row.filesAsk  = "Click again to remove the files of \"" + run.name + "\" (" + train::sizeText(run.fileBytes) + ")";
        view.runRows.push_back(std::move(row));
    }
    view.runsFirst = std::clamp(view.runsFirst, 0, std::max(0, static_cast<int>(runs_.size()) - 1));
    view.runArmed  = -1;
    view.runAsk    = TrainView::RunAsk::None;
}

std::size_t TrainController::modelIndexOf(const std::string& modelId) const {
    for (std::size_t i = 0; i < models_.size(); ++i)
        if (models_[i].id == modelId) return i;
    return modelIndex_;
}

bool TrainController::clickRuns(sf::Vector2f pos, TrainView& view, AppScreen& appScreen) {
    using Ask = TrainView::RunAsk;
    // The yes to a removal is two clicks on the same place with nothing between.
    const int armed = view.runArmed;
    const Ask ask   = view.runAsk;
    view.runArmed = -1;
    view.runAsk   = Ask::None;
    const std::size_t rows = std::min(view.runRowRects.size(), runs_.size());
    if (armed >= 0 && static_cast<std::size_t>(armed) < rows && ask != Ask::None
        && view.runRowRects[static_cast<std::size_t>(armed)].confirm.contains(pos)) {
        removeRunOf(static_cast<std::size_t>(armed),
                    ask == Ask::Delete ? train::RunRemoval::Everything : train::RunRemoval::FilesOnly, view);
        return true;
    }
    for (std::size_t i = 0; i < rows; ++i) {
        const TrainView::RunRowRects& rects = view.runRowRects[i];
        const train::RunEntry&        run   = runs_[i];
        if (rects.del.contains(pos) || rects.files.contains(pos)) {
            view.message.clear();
            view.runArmed = static_cast<int>(i);
            view.runAsk   = rects.del.contains(pos) ? Ask::Delete : Ask::Files;
            askClock_.restart();
            return true;
        }
        if (rects.sheet.contains(pos)) {
            openSheet(view, run.name, run.record.modelId);
            return true;
        }
        if (rects.tryIt.contains(pos)) {
            if (!tryLora_ || models_.empty()) return true;
            // The word the file carries, else the one the training's record has.
            const std::filesystem::path lora = train::loraFile(platform::appPath(config_.loraBaseDir), run.name);
            std::string trigger = train::triggerWordOf(lora);
            if (trigger.empty()) trigger = run.record.trigger;
            const ImportedModel& model = models_[modelIndexOf(run.record.modelId)];
            Logger::info("Train: \"Try it\": " + lora.string() + ", model " + model.id);
            tryLora_(model.id, lora.string(), trigger);
            view.message.clear();
            appScreen = AppScreen::ImageGenerator;
            return true;
        }
    }
    return false;
}

void TrainController::removeRunOf(std::size_t index, train::RunRemoval what, TrainView& view) {
    if (index >= runs_.size() || trainer_.isRunning() || sheet_.isRunning()) return;
    // A model kept loaded with that LoRA is given back first; while a
    // generation runs nothing is removed under it.
    if (giveBackModels_ && !giveBackModels_()) {
        view.message = "A generation is running: a training can be removed once it has ended.";
        waitingForGeneration_ = true;
        return;
    }
    const std::string           name    = runs_[index].name;
    const std::filesystem::path loraDir = platform::appPath(config_.loraBaseDir);
    const bool                  all     = what == train::RunRemoval::Everything;
    const train::RemovedRun     removed = train::removeRun(loraDir, name, what);
    Logger::info("Train: " + std::string(all ? "training removed: " : "files of the training removed: ") + name + ", "
                 + std::to_string(removed.files) + " files, " + train::sizeText(removed.bytes)
                 + (removed.failed.empty() ? "" : ", " + std::to_string(removed.failed.size()) + " could not be removed (first: "
                                                      + removed.failed.front().string() + ")")
                 + (all && removed.folderLeft ? ", its folder is left (other files in it)" : ""));
    view.message.clear();
    if (!removed.failed.empty())
        view.message = std::to_string(removed.failed.size()) + (removed.failed.size() == 1 ? " file" : " files")
                     + " could not be removed (in use, or protected): " + removed.failed.front().string();
    else if (all && removed.folderLeft)
        view.message = "The folder " + train::epochsFolder(loraDir, name).string()
                     + " is left: it holds files that are not the training's.";
    refreshRuns(view);
    // The name may be free again, and the disk has more room.
    requestChecks(view);
}

// ── The sheet of the epochs ──────────────────────────────────────────────────

void TrainController::openSheet(TrainView& view, const std::string& name, const std::string& modelId) {
    view.message.clear();
    view.activeField = TrainView::Field::None;
    view.mode        = TrainView::Mode::Sheet;
    view.sheetRun    = TrainView::Run::None;
    view.sheetStopping = false;
    view.sheetResult.clear();
    sheetWaitingForGeneration_ = false;
    sheetLoraDir_ = platform::appPath(config_.loraBaseDir);
    // Another LoRA than the page was on: its own prompt and the usual seed,
    // not what was typed for the one before (its trigger word among it).
    const bool other = name != sheetName_;
    sheetName_ = name;
    sheetModelIndex_ = modelIndexOf(modelId);
    sheetModelOfRun_ = !models_.empty() && models_[sheetModelIndex_].id == modelId;

    // The files of the run.
    sheetEpochs_ = train::epochFiles(sheetLoraDir_, sheetName_);

    // The prompt proposed, unless the user has written one of their own: with
    // the trigger word the run's last file carries, else the one of the
    // training page (a file that says none). The file first: the page's field
    // may hold the word of another LoRA, trained or typed since.
    std::string trigger;
    if (!sheetEpochs_.empty()) trigger = train::triggerWordOf(sheetEpochs_.back().file);
    if (trigger.find_first_not_of(" \t") == std::string::npos) trigger = view.triggerField.text();
    const std::string proposed = train::proposedSheetPrompt(trigger);
    if (other || view.sheetPromptField.empty() || view.sheetPromptField.text() == sheetProposed_)
        view.sheetPromptField.setText(proposed);
    sheetProposed_ = proposed;
    if (other || view.sheetSeedField.empty()) view.sheetSeedField.setText(std::to_string(train::kSheetSeed));

    // The images a sheet made before left for them.
    view.sheetSelected = -1;
    view.sheetCells.clear();
    for (const train::EpochFile& epoch : sheetEpochs_) {
        TrainView::SheetCell cell;
        cell.label = train::epochLabel(epoch);
        const std::filesystem::path image = train::sheetImageFile(sheetLoraDir_, sheetName_, epoch);
        std::error_code ec;
        if (std::filesystem::is_regular_file(image, ec)) cell.path = image.string();
        view.sheetCells.push_back(std::move(cell));
    }
    showShown(view);
    showSheet(view);
    showKept(view);
}

void TrainController::showShown(TrainView& view) {
    view.sheetShown.clear();
    for (const TrainView::SheetCell& cell : view.sheetCells) {
        if (cell.path.empty()) continue;
        const std::string line = train::madeSettingsLine(platform::appPath(cell.path));
        if (!line.empty()) view.sheetShown = "The images shown: " + line + ".";
        return;
    }
}

void TrainController::showKept(TrainView& view) {
    std::error_code ec;
    const bool there = !sheetName_.empty()
                    && std::filesystem::is_regular_file(train::loraFile(sheetLoraDir_, sheetName_), ec);
    const std::size_t kept = there ? train::keptEpoch(sheetLoraDir_, sheetName_, sheetEpochs_) : train::kNoEpoch;
    view.sheetKept   = kept == train::kNoEpoch ? -1 : static_cast<int>(kept);
    view.sheetCanTry = there && sheetModelIndex_ < models_.size();
    view.sheetKeptLine = !there ? "No LoRA named \"" + sheetName_ + "\" in the LoRA list."
                       : kept == train::kNoEpoch ? "The LoRA of that name in the LoRA list is none of these files."
                       : "In the LoRA list: file " + train::epochLabel(sheetEpochs_[kept]) + ".";
}

void TrainController::keepSelected(TrainView& view) {
    const int index = view.sheetSelected;
    if (index < 0 || static_cast<std::size_t>(index) >= sheetEpochs_.size() || index == view.sheetKept) return;
    // A model kept loaded with the LoRA of that name would go on with the old
    // file's weights (it is known by its path): it is given back first.
    sheetWaitingForGeneration_ = false;
    if (giveBackModels_ && !giveBackModels_()) {
        view.message = "A generation is running: the file can be kept once it has ended.";
        sheetWaitingForGeneration_ = true;
        return;
    }
    const train::EpochFile& epoch = sheetEpochs_[static_cast<std::size_t>(index)];
    const std::string error = train::keepEpoch(sheetLoraDir_, sheetName_, epoch);
    if (!error.empty()) {
        view.message = "The file could not be put in the LoRA folder: " + error;
        Logger::error("Train: keeping file " + train::epochLabel(epoch) + " of " + sheetName_ + " failed: " + error);
    } else {
        view.message.clear();
        Logger::info("Train: file " + train::epochLabel(epoch) + " of " + sheetName_ + " is now the LoRA of the list ("
                     + epoch.file.string() + ")");
    }
    showKept(view);
}

void TrainController::showSheet(TrainView& view) {
    view.sheetName = sheetName_.empty() ? std::string("No name") : sheetName_;
    const std::string folder = train::epochsFolder(sheetLoraDir_, sheetName_).string();
    const std::size_t files  = sheetEpochs_.size();
    view.sheetFiles = sheetName_.empty() ? std::string("The training page has no name: the sheet is of the LoRA named there.")
                    : files == 0 ? "No file of a training named \"" + sheetName_ + "\" yet: a training writes them into " + folder + "."
                    : files == 1 ? "Only one file in " + folder + ": a sheet compares two or more."
                                 : std::to_string(files) + " files in " + folder;
    if (sheetModelIndex_ >= models_.size()) {
        view.sheetModel = "No SDXL model in the list";
        view.sheetSettings.clear();
        view.sheetNote.clear();
        view.sheetCanStart = false;
        return;
    }
    const ImportedModel& model = models_[sheetModelIndex_];
    view.sheetModel = "With the model " + model.id
                    + (sheetModelOfRun_ ? " (the one it was trained on)" : " (the one of the training page)");

    train::SheetBasis basis = sheetBasis_ ? sheetBasis_(model.id) : train::SheetBasis{};
    // The seed is not part of the line: 0 stands in for one that would be drawn.
    const train::SheetSeed seed = train::sheetSeed(view.sheetSeedField.text(), 0);
    view.sheetSeedNote = seed.drawn ? "No seed: one is drawn for the whole sheet, and written here." : std::string();
    view.sheetSettings = std::string(view.sheetShown.empty() ? "Each image: " : "A new sheet, each image: ")
                       + train::sheetSettingsLine(train::sheetParams(basis, seed.value))
                       + ", the LoRA at 1.0. " + (basis.sameModel
                             ? "These are the settings of the Generate screen as it stands, with its negative prompt."
                             : "The steps and guidance are this model's own; the sampler is the Generate screen's.");
    view.sheetNote = basis.sameModel ? std::string()
                   : basis.screenModel.empty()
                         ? "The Generate screen has no model selected yet: open it and select " + model.id
                               + " there to make the sheet with the settings you use for it."
                         : "The Generate screen is on " + basis.screenModel + ": select " + model.id
                               + " there to make the sheet with the settings you use for it.";
    view.sheetCanStart = files >= 2 && !view.sheetPromptField.empty();
}

void TrainController::startSheet(TrainView& view) {
    if (sheet_.isRunning() || trainer_.isRunning() || sheetModelIndex_ >= models_.size()) return;
    // The files as they are now: a training may have written more since the page opened.
    const std::string prompt = view.sheetPromptField.text();
    const std::string seedText = view.sheetSeedField.text();
    openSheet(view, std::string(sheetName_),
              sheetModelOfRun_ ? std::string(models_[sheetModelIndex_].id) : std::string());
    view.sheetPromptField.setText(prompt);
    view.sheetSeedField.setText(seedText);
    showSheet(view);
    if (!view.sheetCanStart) return;
    // The card: the model kept loaded goes, so that the first image loads it
    // with its LoRA; refused while a generation runs.
    if (giveBackModels_ && !giveBackModels_()) {
        view.message = "A generation is running: the sheet can be made once it has ended.";
        sheetWaitingForGeneration_ = true;
        return;
    }

    const ImportedModel& model = models_[sheetModelIndex_];
    train::SheetAsk ask;
    ask.model  = model;
    ask.basis  = sheetBasis_ ? sheetBasis_(model.id) : train::SheetBasis{};
    ask.prompt = prompt;
    // No seed in the field: one drawn here, the same for every image.
    const train::SheetSeed seed = train::sheetSeed(seedText, sd::randomSeed());
    ask.seed = seed.value;

    train::SheetRequest request = train::sheetRequest(sheetLoraDir_, sheetName_, sheetEpochs_);
    sheetJobs_.clear();
    for (const train::SheetItem& item : request.items) sheetJobs_.push_back(train::sheetJob(ask, item));
    view.sheetStepTotal = sheetJobs_.empty() ? 0 : sheetJobs_.front().params.totalDenoiseSteps();
    // The cells are this run's from here. The files of the sheet before stay
    // where they are until this one is whole (EpochSheetRunner).
    for (TrainView::SheetCell& cell : view.sheetCells) {
        cell.path.clear();
        cell.image.reset();
        cell.imageAsked = false;
    }
    view.sheetShown.clear();
    if (!sheet_.start(std::move(request))) return;
    // The line of this run's settings is there from the start and stays as it
    // is until the end: a line coming with the first image moved the Stop
    // button under the pointer.
    if (!sheetJobs_.empty())
        view.sheetShown = "The images being made: " + train::sheetSettingsLine(sheetJobs_.front().params)
                        + ", seed " + std::to_string(ask.seed) + ".";
    // The seed drawn is the sheet's: in the field, "again" makes the same images.
    if (seed.drawn) view.sheetSeedField.setText(std::to_string(seed.value));
    showSheet(view);
    Logger::info("Train: sheet of the epochs started: " + sheetName_ + ", " + std::to_string(sheetJobs_.size())
                 + " images, model " + model.id + ", seed " + std::to_string(ask.seed) + ", prompt: " + prompt);
    view.message.clear();
    view.activeField = TrainView::Field::None;
    view.sheetRun    = TrainView::Run::Running;
    view.sheetResult.clear();
}

void TrainController::updateSheet(TrainView& view) {
    // The images: those made so far by a run, each read once on a worker.
    if (view.sheetRun != TrainView::Run::None) {
        const std::vector<std::filesystem::path> made = sheet_.images();
        for (std::size_t i = 0; i < made.size() && i < view.sheetCells.size(); ++i)
            if (view.sheetCells[i].path.empty()) view.sheetCells[i].path = made[i].string();
    }
    for (TrainView::SheetCell& cell : view.sheetCells) {
        if (cell.path.empty() || cell.imageAsked) continue;
        cell.imageAsked = true;
        thumbQueue_.submit(cell.path, [path = cell.path] { return ui::loadThumbnail(path, kSheetImageSide); });
    }

    if (view.sheetRun != TrainView::Run::Running) return;
    using S = train::EpochSheetRunner::State;
    view.sheetCurrent = sheet_.current();
    view.sheetCount   = sheet_.count();
    view.sheetStep    = sheet_.step();
    view.sheetStopping = sheet_.stopAsked();
    if (sheet_.isRunning()) return;
    view.sheetStopping = false;

    // Ended. The cells show what is in the sheet's folder now: this run's
    // images in their place, or those of the whole sheet made before when
    // this one ended early (they are read again; an image moved keeps its
    // texture).
    const S state = sheet_.state();
    const bool kept = sheet_.keptEarlier();
    const std::string made = std::to_string(sheet_.images().size());
    for (std::size_t i = 0; i < view.sheetCells.size() && i < sheetEpochs_.size(); ++i) {
        TrainView::SheetCell& cell = view.sheetCells[i];
        const std::filesystem::path image = train::sheetImageFile(sheetLoraDir_, sheetName_, sheetEpochs_[i]);
        std::error_code ec;
        const bool there = std::filesystem::is_regular_file(image, ec);
        const bool same  = there && !kept && cell.image;
        cell.path = there ? image.string() : std::string();
        if (!same) {
            cell.image.reset();
            cell.imageAsked = false;
        }
    }
    showShown(view);
    showSheet(view);
    if (state == S::Done) {
        view.sheetRun    = TrainView::Run::Done;
        view.sheetResult = "The file with all of them side by side is "
                         + train::sheetFile(sheetLoraDir_, sheetName_).string() + ".";
    } else if (state == S::Cancelled) {
        view.sheetRun    = TrainView::Run::Stopped;
        view.sheetResult = kept ? std::string("The sheet made before is shown again: a sheet that is stopped does "
                                              "not replace a whole one.")
                                : made + " of " + std::to_string(sheet_.count()) + " images were made before the stop.";
    } else {
        view.sheetRun    = TrainView::Run::Failed;
        view.sheetResult = sheet_.status() + (kept ? "  The sheet made before is shown again." : "");
    }
    Logger::info("Train: sheet of the epochs ended (" + std::string(state == S::Done ? "done" : state == S::Cancelled
                 ? "stopped" : "failed") + "), " + (kept ? std::string("the sheet made before left in place") : made + " images") + (sheet_.status().empty() ? "" : ": " + sheet_.status()));
}

void TrainController::clickSheet(sf::Vector2f pos, TrainView& view, AppScreen& appScreen) {
    using Field = TrainView::Field;
    if (sheet_.isRunning()) {
        if (view.btnSheetStop.contains(pos)) sheet_.cancel();
        return;
    }
    if (view.btnBack.contains(pos)) { leaveSheet(view); return; }
    view.activeField = Field::None;
    if (view.sheetPromptField.contains(pos)) {
        view.activeField = Field::SheetPrompt;
        view.sheetPromptField.handleClick(pos);
    } else if (view.sheetSeedField.contains(pos)) {
        view.activeField = Field::SheetSeed;
        view.sheetSeedField.handleClick(pos);
    } else if (view.btnSheetMake.contains(pos)) {
        startSheet(view);
    } else if (view.btnSheetKeep.contains(pos)) {
        keepSelected(view);
    } else if (view.btnSheetTry.contains(pos) && view.sheetCanTry && tryLora_ && sheetModelIndex_ < models_.size()) {
        // The word the file carries, else the one of the training page.
        const std::filesystem::path lora = train::loraFile(sheetLoraDir_, sheetName_);
        std::string trigger = train::triggerWordOf(lora);
        if (trigger.empty()) trigger = view.triggerField.text();
        Logger::info("Train: \"Try it\": " + lora.string() + ", model " + models_[sheetModelIndex_].id);
        tryLora_(models_[sheetModelIndex_].id, lora.string(), trigger);
        view.message.clear();
        appScreen = AppScreen::ImageGenerator;
    } else {
        for (std::size_t i = 0; i < view.sheetCellRects.size(); ++i)
            if (view.sheetCellRects[i].contains(pos)) view.sheetSelected = static_cast<int>(i);
    }
}

void TrainController::leaveSheet(TrainView& view) {
    view.message.clear();
    view.activeField = TrainView::Field::None;
    view.mode        = TrainView::Mode::Training;
    // The sheet left its model on the card: given back, and the card read again.
    waitingForGeneration_ = giveBackModels_ && !giveBackModels_();
    requestChecks(view);
    refreshRuns(view);   // a file was kept, a sheet made
}

// ── Thumbnails ───────────────────────────────────────────────────────────────

void TrainController::queueVisibleThumbnails(TrainView& view) {
    // Only the rows in view are decoded: a folder of hundreds of images costs
    // what is looked at.
    const bool picker = view.mode == TrainView::Mode::Picker;
    if (view.mode == TrainView::Mode::Editor || view.mode == TrainView::Mode::Training
        || view.mode == TrainView::Mode::Sheet)
        return;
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
        std::shared_ptr<sf::Texture>* slot = target ? &target->thumbnail : nullptr;
        for (TrainView::SheetCell& cell : view.sheetCells)
            if (!slot && cell.path == path) slot = &cell.image;
        if (!slot) continue;
        auto texture = std::make_shared<sf::Texture>();
        if (texture->loadFromImage(image)) {
            texture->setSmooth(true);
            *slot = std::move(texture);
        }
    }
}
