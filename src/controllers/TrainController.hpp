#pragma once
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <SFML/Graphics.hpp>

#include "../config/SettingsStore.hpp"
#include "../gallery/OutputGallery.hpp"
#include "../gallery/WorkQueue.hpp"
#include "../prompt/ClipTokenizer.hpp"
#include "../import/ImportedModelRegistry.hpp"
#include "../train/EpochSheet.hpp"
#include "../train/LoraTrainer.hpp"
#include "../train/TrainDataset.hpp"
#include "../train/TrainHistory.hpp"
#include "../train/TrainSetup.hpp"
#include "../views/TrainView.hpp"
#include "../job/DialogTask.hpp"
#include "../job/GenerationService.hpp"
#include "MenuController.hpp"   // AppScreen

// The Train screen's events and state: which dataset is open, the datasets
// opened last (config.json), the thumbnails of the images in view, the images
// ticked in the output folder to copy in, the caption being written.
// What it writes into a dataset's folder goes through src/train/TrainDataset
// (addImage, writeCaption, setLeftOut): copies, caption files, dataset.json;
// it deletes nothing there. In the LoRA folder it removes a training on the
// user's second click, through train::removeRun (src/train/TrainHistory.hpp).
// The rules are headless (src/train/TrainScreen.hpp); the drawing is TrainView.
class TrainController {
public:
    // `settings` is the app's (the output folder is read, `trainDatasets`
    // changed); it outlives this.
    // `pipeline`: the images of the sheet of the epochs are made on it.
    TrainController(settings::Store& settings, sd::Pipeline& pipeline);
    // The app closes: a training still running is stopped by its runner, and
    // the log says so.
    ~TrainController();

    // The screen was just opened from the menu: the dataset opened last is
    // opened again, or the open one read again (its files may have changed).
    void enter(TrainView& view);

    // Each frame while the screen is shown, before the events.
    void update(TrainView& view);

    void handleEvent(const sf::Event& event, sf::RenderWindow& win, TrainView& view, AppScreen& appScreen);

    // The card is the training's: called before the card is read for the
    // checks and before a run starts, it gives the app's loaded models back
    // (ImageGeneratorController::giveBackModels). It answers false, having
    // done nothing, while a generation is running.
    void setGiveBackModels(std::function<bool()> giveBack) { giveBackModels_ = std::move(giveBack); }

    // The sheet of the epochs makes its images with the Generate screen's
    // settings: what that screen has, for the model of that id
    // (ImageGeneratorController::sheetBasis).
    void setSheetBasis(std::function<train::SheetBasis(const std::string& modelId)> basis) {
        sheetBasis_ = std::move(basis);
    }

    // "Try it": the Generate screen with that model selected, that LoRA of
    // the LoRA folder ticked and the trigger word in the prompt
    // (ImageGeneratorController::tryLora).
    void setTryLora(std::function<void(const std::string& modelId, const std::string& loraFile,
                                       const std::string& trigger)> tryLora) {
        tryLora_ = std::move(tryLora);
    }

    // Files dropped on the window would go into the open dataset now: the
    // dataset page, a dataset open.
    bool takesDroppedFiles(const TrainView& view) const {
        return view.mode == TrainView::Mode::Dataset && !openFolder_.empty();
    }

    // A training is running: the window is not to be closed without a word.
    bool training() const { return trainer_.isRunning(); }

private:
    void clickDataset(sf::Vector2f pos, TrainView& view, AppScreen& appScreen);
    void clickPicker(sf::Vector2f pos, TrainView& view);
    void clickEditor(sf::Vector2f pos, TrainView& view);
    // The image of the page's grid under `pos` (train::kNoCell: none), and
    // whether the point is in its tick box.
    std::size_t cellAt(sf::Vector2f pos, const TrainView& view, float scroll, std::size_t count,
                       bool* inTick = nullptr) const;

    // Opens `folder` and puts it first in the list, or says in `view.message`
    // why not (the dataset that was open stays).
    void open(const std::string& folder, TrainView& view);
    // Reads the open dataset's folder again. `keepThumbnails`: an image whose
    // name is still there keeps the one it has.
    void reload(TrainView& view, bool keepThumbnails);
    void syncRecent(TrainView& view) const;

    // The picker: the output folder read, nothing ticked.
    void openPicker(TrainView& view);
    // Copies the ticked images into the dataset, then opens the caption of
    // the first one copied.
    void addTicked(TrainView& view);
    // Files given from outside (the chooser of several files, a drop): copied into the
    // open dataset by train::planIncoming / addIncoming.
    void addFromOutside(const std::vector<std::string>& paths, TrainView& view);
    // The page after images were copied in: the grid read again, `note` shown,
    // then the caption of the first image copied that has none.
    void afterAdded(const std::vector<std::string>& added, const std::string& note, TrainView& view);

    // The editor on image `index` of the dataset.
    void openEditor(std::size_t index, TrainView& view);
    // Writes the caption when it was changed. false (and a message) when the
    // file cannot be written: the editor stays on the image.
    bool saveCaption(TrainView& view);
    // Saves, then goes to `index`, or back to the dataset with train::kNoCell.
    void leaveEditor(std::size_t index, TrainView& view);
    void updateEditor(TrainView& view);

    // The training page on the open dataset.
    void openTraining(TrainView& view);
    void clickTraining(sf::Vector2f pos, TrainView& view, AppScreen& appScreen);
    void showModel(TrainView& view);
    // The settings as the fields have them.
    train::Settings settingsOf(const TrainView& view) const;
    // Takes the readings again on a worker and runs the checks; the answer
    // comes in update(). Start waits for it.
    void requestChecks(TrainView& view);
    void takeChecks(TrainView& view);
    void startTraining(TrainView& view);
    void expireAsks(TrainView& view);
    void updateRun(TrainView& view);

    // The trainings that were run, read again from the LoRA folder: those of
    // the open dataset, then those of no known dataset (train::groupRuns).
    void refreshRuns(TrainView& view);
    // A click on the list: a row's button, or the second click of a removal.
    // false when the click was not for it.
    bool clickRuns(sf::Vector2f pos, TrainView& view, AppScreen& appScreen);
    // Removes the training of row `index`, or its files alone: the yes was the
    // second click. Refused while a generation runs.
    void removeRunOf(std::size_t index, train::RunRemoval what, TrainView& view);
    // The model a training was made on when the list has it, else the one of
    // the training page.
    std::size_t modelIndexOf(const std::string& modelId) const;

    // The sheet's page of the training named `name`, with the model it was
    // trained on (`modelId`; empty or not in the list: the training page's).
    void openSheet(TrainView& view, const std::string& name, const std::string& modelId = {});
    void clickSheet(sf::Vector2f pos, TrainView& view, AppScreen& appScreen);
    // Which file the LoRA list has, and whether there is a LoRA to try.
    void showKept(TrainView& view);
    // Makes the selected file the LoRA of the list.
    void keepSelected(TrainView& view);
    // What the page says of the files and of the settings; the images an
    // earlier sheet left.
    void showSheet(TrainView& view);
    void startSheet(TrainView& view);
    void updateSheet(TrainView& view);
    // Back to the training page, the card read again.
    void leaveSheet(TrainView& view);

    void queueVisibleThumbnails(TrainView& view);
    void takeThumbnails(TrainView& view);
    const ClipTokenizer* tokenizer();

    settings::Store&        settings_;
    const AppConfig&        config_;   // the store's, to read; a change goes through settings_
    std::string             openFolder_;   // as chosen; empty: no dataset open
    train::Dataset          dataset_;
    DialogTask<std::string> folderDialog_;
    DialogTask<std::vector<std::string>> filesDialog_;   // "Add files..."
    std::string             filesFrom_;                  // the folder its files came from last
    // Keyed by the image's path: a result for a list that was left is dropped.
    gallery::WorkQueue<std::string, sf::Image> thumbQueue_;

    std::vector<gallery::ImageEntry> pickerEntries_;   // as view.pickerItems

    std::size_t editorIndex_ = train::kNoCell;         // in dataset_.images
    std::string editorLoaded_;                          // the caption as it is in the file
    std::string editorPrompt_;                          // the prompt the file records; empty: none
    std::string editorCounted_;                         // the text of the last token count
    bool        editorCountedOnce_ = false;
    gallery::WorkQueue<std::string, sf::Image> imageQueue_{1, "train image"};   // the editor's image, whole

    const ClipTokenizer*           tokenizer_ = nullptr;   // sd::clipTokenizer(); the checks' worker reads it too
    bool                           tokenizerFailed_ = false;

    // ── The training page ────────────────────────────────────────────────────
    std::function<bool()>        giveBackModels_;
    std::vector<ImportedModel>   models_;          // the SDXL models of the list
    std::size_t                  modelIndex_ = 0;
    std::string                  settingsFor_;     // the dataset the fields were filled for
    struct Checked {
        train::SetupRequest setup;
        train::CheckInput   input;
        train::CheckReport  report;
    };
    gallery::WorkQueue<int, Checked> checkQueue_{1, "train check"};
    int                          checkAsked_ = 0;  // the last request; an older answer is dropped
    std::optional<Checked>       checked_;         // the answer to it, once there
    bool                         settingsDirty_ = false;   // typed since the last request
    bool                         waitingForGeneration_ = false;   // the card was read while a generation ran
    sf::Clock                    dirtyClock_;
    DialogTask<std::string>      checkpointDialog_;
    std::string                  checkpointFor_;   // the model id the chooser was opened for
    std::vector<train::RunEntry> runs_;            // as view.runRows

    sf::Clock                    runClock_;        // since Start
    sf::Clock                    stepClock_;       // since the first step
    bool                         stepSeen_ = false;
    sf::Clock                    askClock_;        // since the first click on a button that asks twice

    // ── The sheet of the epochs ──────────────────────────────────────────────
    std::function<train::SheetBasis(const std::string&)> sheetBasis_;
    std::function<void(const std::string&, const std::string&, const std::string&)> tryLora_;
    std::filesystem::path          sheetLoraDir_;
    std::string                    sheetName_;        // the LoRA the page is on
    std::size_t                    sheetModelIndex_ = 0;   // in models_: the model its images are made with
    bool                           sheetModelOfRun_ = false;   // it is the one the training's record names
    std::string                    sheetProposed_;    // the prompt last proposed: replaced when untouched
    // The sheet's page said "a generation is running": the line goes when it has ended.
    bool                           sheetWaitingForGeneration_ = false;
    // The settings of the images on the page, read from the first one there.
    void showShown(TrainView& view);
    std::vector<train::EpochFile>  sheetEpochs_;      // as view.sheetCells
    // The job of each image, in the order of the sheet. Written before a run
    // starts, read by its thread only.
    std::vector<GenerationJob>     sheetJobs_;
    GenerationService              generationService_;
    // The last members: their threads are stopped before the rest goes.
    LoraTrainer                  trainer_;
    train::EpochSheetRunner      sheet_;
};
