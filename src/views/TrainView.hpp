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
#include "../ui/widgets/SingleLineTextField.hpp"

// The Train screen. Five pages under one bar:
//   Dataset — the datasets opened last on the left, the open dataset's images
//             as a grid on the right (a tick takes an image out of a training,
//             a click opens its caption);
//   Picker  — the output folder's images as a grid to tick, to copy them in;
//   Editor  — one image shown large with its caption to write;
//   Training — the settings of a training, what the checks say, the run, and
//             the trainings that were run, each with its sheet and its removal;
//   Sheet   — the sheet of the epochs: one image per file a run wrote, on the
//             same prompt and seed, side by side.
// It only draws what TrainController puts in it and says where its buttons
// are; where each image goes is train::gridLayout (TrainScreen.hpp).
// docs/ui.md, "Train screen".
class TrainView : public Screen {
public:
    enum class Mode : std::uint8_t { Dataset, Picker, Editor, Training, Sheet };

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

    // Training page.
    enum class Field : std::uint8_t { None, Name, Trigger, Length, SheetPrompt, SheetSeed };
    enum class Run : std::uint8_t { None, Running, Done, Failed, Stopped };
    SingleLineTextField nameField{64};
    SingleLineTextField triggerField{64};
    SingleLineTextField lengthField{7, text_input::signedInteger};
    Field               activeField = Field::None;
    std::string         modelName;            // the model shown; empty: no SDXL model
    std::string         modelPosition;        // "2 of 5"
    std::string         checkpoint;           // its original file, or why there is none
    bool                checkpointKnown = false;
    bool                presetCharacter = true;
    std::string         lengthNote;           // "each image is seen about 100 times, about 33 min, 10 files"
    std::string         usedLine;             // "20 of 23 images go into the training"
    bool                checksPending = false;
    bool                canStart      = false;
    std::vector<std::string> blockers;
    std::vector<std::string> warnings;
    Run                 run = Run::None;
    std::string         runPhase;             // "Training", "Loading the model"...
    int                 runStep = 0, runTotal = 0;
    std::string         runTime;              // "4 min so far, about 29 min left"
    std::string         runFiles;             // "3 of 10 files written"
    std::string         runResult;            // what ended the run
    std::string         runResultLog;         // a failed run: where the script's whole output is, a paragraph of its own
    std::vector<std::string> runLog;          // the script's last lines
    bool                stopArmed = false;    // Stop was clicked once
    bool                replaceArmed = false; // Start was clicked once under a name that is taken
    bool                sheetAfter = false;   // the tick: the sheet is made when the training ends

    // Training page: the trainings that were run (train/TrainHistory.hpp), those
    // of the open dataset first, then those nothing says the dataset of.
    struct RunRow {
        std::string name;
        std::string state;                    // train::runStateLine and the size on the disk
        std::string facts;                    // train::runFactsLine
        bool        canSheet       = false;   // it has files
        bool        canTry         = false;   // its LoRA is in the list
        bool        canRemoveFiles = false;   // its LoRA is in the list and it has files
        std::string deleteAsk;                // the second click: "Click again to delete "kael_2" (935 MB)"
        std::string filesAsk;
    };
    enum class RunAsk : std::uint8_t { None, Delete, Files };
    std::vector<RunRow> runRows;
    int                 runsOfDataset = 0;    // the first rows; the others are of no known dataset
    int                 runsFirst     = 0;    // the first row drawn (the wheel)
    int                 runArmed      = -1;   // the row whose button was clicked once
    RunAsk              runAsk        = RunAsk::None;

    // Sheet page.
    struct SheetCell {
        std::string label;                    // train::epochLabel
        std::string path;                     // its image; empty: not made yet
        std::shared_ptr<sf::Texture> image;
        bool        imageAsked = false;       // queued or tried: not asked twice
    };
    SingleLineTextField sheetPromptField{400};
    SingleLineTextField sheetSeedField{19, text_input::signedInteger};
    std::string         sheetName;            // the LoRA's name
    std::string         sheetFiles;           // "10 files in ..." or why there is none
    std::string         sheetModel;           // "With the model ..."
    std::string         sheetSettings;        // train::sheetSettingsLine and where it comes from
    std::string         sheetNote;            // the Generate screen is on another model, or on none; empty: it is not
    std::string         sheetSeedNote;        // the seed field holds no seed: one is drawn; empty: it holds one
    std::string         sheetShown;           // the settings the images on the page were made with; empty: no image
    bool                sheetStopping = false; // Stop was clicked: the run has not ended yet
    bool                sheetCanStart = false;
    Run                 sheetRun = Run::None;
    int                 sheetCurrent = 0, sheetCount = 0;   // "image 3 of 10"
    int                 sheetStep = 0, sheetStepTotal = 0;  // of the image being made
    std::string         sheetResult;          // what ended the run
    std::vector<SheetCell> sheetCells;        // one per file of the run
    bool                dropOffered = false;  // files can be dropped on the window (Windows)
    bool                dropHeld    = false;  // files are held over the dataset page now
    int                 sheetSelected = -1;   // the cell clicked; -1: none
    int                 sheetKept     = -1;   // the file the LoRA list has; -1: none of them
    std::string         sheetKeptLine;        // which file the LoRA of the list is
    bool                sheetCanTry   = false; // a LoRA of that name is in the list

    // ── What the last render() laid out (read by the controller) ─────────────
    // A button that is not on the page drawn is an empty rectangle.
    sf::FloatRect              btnBack;
    sf::FloatRect              btnOpen, btnRefresh, btnAdd, btnAddFiles, btnTrain, addZone;       // Dataset
    sf::FloatRect              btnModelPrev, btnModelNext, btnCheckpoint;   // Training
    sf::FloatRect              btnCharacter, btnOutfit, btnCheckAgain, btnStart, btnStop;
    sf::FloatRect              boxSheetAfter, btnSheet;                     // Training: the sheet's tick, its page
    sf::FloatRect              btnSheetMake, btnSheetStop, btnSheetKeep, btnSheetTry;   // Sheet
    std::vector<sf::FloatRect> sheetCellRects;                              // one per cell of `sheetCells`
    struct RunRowRects { sf::FloatRect sheet, tryIt, files, del, confirm; };
    std::vector<RunRowRects>   runRowRects;   // one per row of `runRows`; empty for a row not drawn
    sf::FloatRect              runsRegion;    // of the list of the trainings
    int                        runsFit = 0;   // how many rows it drew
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
    void drawTrainingPage(sf::RenderWindow& win, float winW, float winH);
    void drawRunPanel(sf::RenderWindow& win, float x, float y, float w, float h);
    void drawRuns(sf::RenderWindow& win, float x, float y, float w, float bottom);
    void drawSheetPage(sf::RenderWindow& win, float winW, float winH);
    void drawRecent(sf::RenderWindow& win, const sf::FloatRect& column);
    void drawGrid(sf::RenderWindow& win, const sf::FloatRect& region, std::vector<Item>& list, float& listScroll);
    void drawCell(sf::RenderWindow& win, const Item& item, float x, float y);
    void drawTick(sf::RenderWindow& win, const train::GridBox& box, bool ticked);
};
