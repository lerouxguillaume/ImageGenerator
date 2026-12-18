#pragma once
// The commands of the window: one table of every action it has, and the rule
// of a run. A button, the search of the top bar and the assistant all go
// through it (docs/ui.md, "Patterns"): the window's Commands object is the one
// door, and this is what it reads. No Qt, no files: covered by domain_tests.
//
// A command's id is the name of the control that runs it, where it has one
// ("create.generate" is the Generate button's name for the assistant's hand).
// A new action of the window: one line here, what it does given to the
// window's Commands (WindowMain.cpp), and `command: "its.id"` on its button.
// Its shortcut is here too, and nowhere else: the window makes its keys from
// this table.
// These are not the commands of the command line (headless/CommandLine.hpp),
// which need no window and know nothing of what is on screen.
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace command {

// The screen a command's control is on; Any: the frame, on every screen.
enum class Screen { Any, Create, Train, Library, Models, Settings };

// What a command is given with its id.
enum class Takes {
    Nothing,
    Typed,   // a text typed into its field: the typing is the command
    Value,   // a value handed over as it is: a file, the id of a notice
};

enum class Kind {
    Instant,
    Job,    // starts a job, which ends later
    Asks,   // deletes or trains: the assistant does not run it by itself
};

// Who asks for a run.
enum class Origin {
    User,        // the control itself, under the mouse or the keyboard
    Palette,     // the search of the top bar
    Shortcut,    // its keys, from any screen
    Assistant,   // shown: its screen first, its control lit, then the run
};

struct Spec {
    std::string_view id;
    std::string_view title;   // what it does, in a few words: its row in the search
    Screen           screen  = Screen::Any;
    Takes            takes   = Takes::Nothing;
    Kind             kind    = Kind::Instant;
    bool             control = true;   // a control of that name is on its screen
    // Its keys, as Qt writes them ("Ctrl+K", "Ctrl+Return"); "": it has none.
    std::string_view shortcut = "";
    // Its icon in the search, a name of src/window/icons.json; "": the search
    // does not list it (it takes a value, or it only tidies the frame).
    std::string_view icon = "";
    // Its keys act on any screen, and while a text is written too. False: on
    // its own screen only, and in a text they are the text's (its own undo, a
    // bracket): a key alone means another thing on another screen.
    bool everywhere = true;
    // Not everywhere, its keys act on its screen while a text is written too:
    // keys that write nothing and that a text of one line has no use for
    // (Page Up, Page Down).
    bool inText = false;

    constexpr bool listed() const { return !icon.empty(); }
};

inline constexpr Spec kCommands[] = {
    {.id = "create.generate", .title = "Generate", .screen = Screen::Create, .kind = Kind::Job,
     .shortcut = "Ctrl+Return", .icon = "create"},
    {.id = "create.cancel", .title = "Cancel the run", .screen = Screen::Create, .icon = "stop"},
    {.id = "create.prompt", .title = "Write the prompt", .screen = Screen::Create, .takes = Takes::Typed},
    {.id = "create.character", .title = "Write who or what is in the picture", .screen = Screen::Create,
     .takes = Takes::Typed},
    {.id = "create.outfit", .title = "Write the outfit", .screen = Screen::Create, .takes = Takes::Typed},
    {.id = "create.pose", .title = "Write the pose", .screen = Screen::Create, .takes = Takes::Typed},
    {.id = "create.scene", .title = "Write the scene", .screen = Screen::Create, .takes = Takes::Typed},
    {.id = "create.lighting", .title = "Write the lighting", .screen = Screen::Create, .takes = Takes::Typed},
    {.id = "create.style", .title = "Write the style", .screen = Screen::Create, .takes = Takes::Typed},
    {.id = "create.simple", .title = "Prompt in one text", .screen = Screen::Create, .icon = "text"},
    {.id = "create.blocks", .title = "Prompt in blocks", .screen = Screen::Create, .icon = "text"},
    {.id = "create.keepout", .title = "Show or hide the negative prompt", .screen = Screen::Create,
     .icon = "text"},
    {.id = "create.negative", .title = "Write what is not in the picture", .screen = Screen::Create,
     .takes = Takes::Typed},
    // Their values: a model's id; the name of a size ("Portrait").
    {.id = "create.model", .title = "Choose the model", .screen = Screen::Create, .takes = Takes::Value},
    // A LoRA is given by its file name; a strength as "FILE=0.8".
    {.id = "create.addlora", .title = "Add a LoRA", .screen = Screen::Create, .takes = Takes::Value},
    {.id = "create.droplora", .title = "Remove a LoRA", .screen = Screen::Create, .takes = Takes::Value,
     .control = false},
    // What an image opened in Create gives that has no control there, by its
    // name (create::Given).
    {.id = "create.dropgiven", .title = "Let go of a setting of the opened image", .screen = Screen::Create,
     .takes = Takes::Value, .control = false},
    {.id = "create.lorastrength", .title = "Set a LoRA's strength", .screen = Screen::Create,
     .takes = Takes::Value, .control = false},
    {.id = "create.addword", .title = "Add a LoRA's word to the prompt", .screen = Screen::Create, .takes = Takes::Value,
     .control = false},
    {.id = "create.size", .title = "Choose the size", .screen = Screen::Create, .takes = Takes::Value},
    {.id = "create.tune", .title = "Show or hide Fine-tune", .screen = Screen::Create, .icon = "settings"},
    {.id = "create.steps", .title = "Set the steps", .screen = Screen::Create, .takes = Takes::Typed},
    {.id = "create.guidance", .title = "Set the guidance", .screen = Screen::Create, .takes = Takes::Typed},
    // The seed of every run, typed (empty: a new one for each), the one of the
    // image shown, or none.
    {.id = "create.seed", .title = "Set the seed", .screen = Screen::Create, .takes = Takes::Typed},
    {.id = "create.useseed", .title = "Use this image's seed", .screen = Screen::Create, .control = false,
     .icon = "lock"},
    {.id = "create.randomseed", .title = "Random seed for each run", .screen = Screen::Create, .control = false,
     .icon = "x"},
    {.id = "create.sharpenrun", .title = "Sharpen during the run, on or off", .screen = Screen::Create,
     .control = false, .icon = "sharpen"},
    // How many images a press of Generate makes ("3"), and their sheet.
    {.id = "create.count", .title = "Choose how many images", .screen = Screen::Create, .takes = Takes::Value},
    {.id = "create.sheet", .title = "Sheet of several images, on or off", .screen = Screen::Create,
     .control = false, .icon = "library"},
    // The two answers when other programs hold the card: the user's to give.
    {.id = "create.runanyway", .title = "Run on a card in use", .screen = Screen::Create, .kind = Kind::Asks},
    {.id = "create.dontrun", .title = "Do not run on a card in use", .screen = Screen::Create, .kind = Kind::Asks},
    // The tools beside the image, one in hand or none (create::Tools). The
    // button of the one in hand puts it down.
    {.id = "create.putdown", .title = "Put the tool down", .screen = Screen::Create, .control = false,
     .icon = "x"},
    {.id = "create.paint", .title = "Paint the area to redraw", .screen = Screen::Create, .icon = "brush"},
    {.id = "create.extend", .title = "Extend the image", .screen = Screen::Create, .icon = "extend"},
    // Extend's own: a side on or off ("left", "right", "top" or "bottom"), and
    // how many pixels each adds, typed.
    {.id = "create.extendside", .title = "Extend on a side, or not", .screen = Screen::Create, .takes = Takes::Value},
    {.id = "create.extendamount", .title = "Set how much a side adds", .screen = Screen::Create,
     .takes = Takes::Typed},
    {.id = "create.guide", .title = "Guide by pose, edges or depth", .screen = Screen::Create, .icon = "pose"},
    // Guide's own: the picture, a file's path; the one shown; none. What is
    // read in it ("pose", "edges", "depth"), by which ControlNet and which
    // detector (their ids), how (by its name in the settings: "pose",
    // "none"...), how strongly, and how many edges, typed.
    {.id = "create.guidepicture", .title = "Choose the picture to guide by", .screen = Screen::Create,
     .takes = Takes::Value},
    {.id = "create.guideshown", .title = "Guide by the image shown", .screen = Screen::Create, .icon = "pose"},
    {.id = "create.guideremove", .title = "Remove the guide", .screen = Screen::Create, .icon = "x"},
    {.id = "create.guidekind", .title = "Choose what is read in the picture", .screen = Screen::Create,
     .takes = Takes::Value},
    {.id = "create.guidenet", .title = "Choose the ControlNet", .screen = Screen::Create, .takes = Takes::Value},
    {.id = "create.guideway", .title = "Choose how the picture is read", .screen = Screen::Create,
     .takes = Takes::Value},
    {.id = "create.guidedetector", .title = "Choose the detector", .screen = Screen::Create, .takes = Takes::Value},
    {.id = "create.guidestrength", .title = "Set how strongly it guides", .screen = Screen::Create,
     .takes = Takes::Typed},
    {.id = "create.guidedetail", .title = "Set how many edges are read", .screen = Screen::Create,
     .takes = Takes::Typed},
    {.id = "create.regions", .title = "Regions: a text for each part", .screen = Screen::Create, .icon = "regions"},
    // Regions' own: the boxes of a layout ("columns2", "columns3", "rows2"), a
    // box by its number, its text typed, and the ways to take them off.
    {.id = "create.regionlayout", .title = "Choose a layout of regions", .screen = Screen::Create,
     .takes = Takes::Value},
    {.id = "create.regionselect", .title = "Select a region", .screen = Screen::Create, .takes = Takes::Value,
     .control = false},
    {.id = "create.regiontext", .title = "Write what is drawn in the region", .screen = Screen::Create,
     .takes = Takes::Typed},
    {.id = "create.regionremove", .title = "Remove the selected region", .screen = Screen::Create,
     .shortcut = "Delete", .icon = "x", .everywhere = false},
    {.id = "create.regionsclear", .title = "Remove all regions", .screen = Screen::Create, .icon = "x"},
    // Paint's own: what the brush does, its size (by a typed value, or a
    // little by its keys), and what was painted.
    {.id = "create.brush", .title = "Paint with the brush", .screen = Screen::Create},
    {.id = "create.erase", .title = "Erase with the brush", .screen = Screen::Create},
    {.id = "create.brushsize", .title = "Set the size of the brush", .screen = Screen::Create, .takes = Takes::Typed},
    {.id = "create.smallerbrush", .title = "Make the brush smaller", .screen = Screen::Create, .control = false,
     .shortcut = "[", .everywhere = false},
    {.id = "create.largerbrush", .title = "Make the brush larger", .screen = Screen::Create, .control = false,
     .shortcut = "]", .everywhere = false},
    {.id = "create.undostroke", .title = "Undo the last stroke", .screen = Screen::Create, .shortcut = "Ctrl+Z",
     .icon = "undo", .everywhere = false},
    {.id = "create.clearpaint", .title = "Clear the painted area", .screen = Screen::Create, .icon = "x"},
    // Their values: "original", "surroundings", "colour" or "noise"; six hex
    // digits, typed; a count of pixels, or "auto".
    {.id = "create.fill", .title = "Choose what the painted area starts from", .screen = Screen::Create,
     .takes = Takes::Value},
    {.id = "create.fillcolour", .title = "Set the colour it starts from", .screen = Screen::Create,
     .takes = Takes::Typed},
    {.id = "create.softedge", .title = "Set the soft edge", .screen = Screen::Create, .takes = Takes::Value},
    // The painted area given a colour (six hex digits, typed), its lighting
    // kept: a new image, and no model runs.
    {.id = "create.recolour", .title = "Recolour the painted area", .screen = Screen::Create, .kind = Kind::Job,
     .icon = "palette"},
    {.id = "create.recolourcolour", .title = "Set the colour of Recolour", .screen = Screen::Create,
     .takes = Takes::Typed},
    // The image to redraw (edit::Session), and how much of it may change.
    {.id = "create.redraw", .title = "Redraw from the image, or stop", .screen = Screen::Create, .icon = "redraw"},
    {.id = "create.change", .title = "Set how much may change", .screen = Screen::Create, .takes = Takes::Typed},
    {.id = "create.source", .title = "Show the image it starts from", .screen = Screen::Create, .icon = "redraw"},
    {.id = "create.stopredraw", .title = "Stop redrawing", .screen = Screen::Create, .icon = "x"},
    // What is done with the image shown.
    {.id = "create.vary", .title = "Vary the image", .screen = Screen::Create, .kind = Kind::Job, .icon = "vary"},
    {.id = "create.sharpen", .title = "Sharpen the detail of the image", .screen = Screen::Create, .kind = Kind::Job,
     .icon = "sharpen"},
    {.id = "create.faces", .title = "Fix the faces of the image", .screen = Screen::Create, .kind = Kind::Job,
     .icon = "face"},
    {.id = "create.upscale", .title = "Upscale the image", .screen = Screen::Create, .kind = Kind::Job,
     .icon = "upscale"},
    // Their values: an upscaler's id (its file without .onnx); "2" or "4".
    {.id = "create.upscaler", .title = "Choose the upscaler", .screen = Screen::Create, .takes = Takes::Value},
    {.id = "create.upscalefactor", .title = "Choose how many times an upscale enlarges", .screen = Screen::Create,
     .takes = Takes::Value, .control = false},
    {.id = "create.copy", .title = "Copy the image", .screen = Screen::Create, .icon = "copy"},
    {.id = "create.delete", .title = "Delete the image", .screen = Screen::Create, .kind = Kind::Asks,
     .icon = "trash"},
    {.id = "create.favourite", .title = "Favourite the image, or not", .screen = Screen::Create, .shortcut = "F",
     .icon = "heart", .everywhere = false},
    // The image shown, in the Library: open with its data, or its place there.
    {.id = "create.info", .title = "Info and history of the image", .screen = Screen::Create, .icon = "info"},
    {.id = "create.inlibrary", .title = "Show the image in the Library", .screen = Screen::Create,
     .icon = "library"},
    // An image of the strip, by its file; the run that goes on.
    {.id = "create.show", .title = "Show an image of the strip", .screen = Screen::Create, .takes = Takes::Value,
     .control = false},
    {.id = "create.watch", .title = "Show the image being made", .screen = Screen::Create},
    {.id = "create.image", .title = "Show an image file", .screen = Screen::Create, .takes = Takes::Value,
     .control = false},
    // The Library: an image opened, by its file's name; then what is done with
    // the one that is open.
    {.id = "library.open", .title = "Open an image of the Library", .screen = Screen::Library,
     .takes = Takes::Value, .control = false},
    // The search field, and the keys that go to it; one model and one LoRA by
    // their keys (library::Maker), "any" for all; the two switches.
    {.id = "library.search", .title = "Search the prompts", .screen = Screen::Library, .takes = Takes::Typed},
    {.id = "library.find", .title = "Search the images", .screen = Screen::Library, .control = false,
     .shortcut = "Ctrl+F", .icon = "search", .everywhere = false},
    {.id = "library.model", .title = "Show the images of one model", .screen = Screen::Library,
     .takes = Takes::Value},
    {.id = "library.lora", .title = "Show the images of one LoRA", .screen = Screen::Library,
     .takes = Takes::Value},
    {.id = "library.favourites", .title = "Show favourites only, or not", .screen = Screen::Library,
     .icon = "heart"},
    {.id = "library.othertools", .title = "Show images from other tools only, or not", .screen = Screen::Library,
     .icon = "library"},
    {.id = "library.showall", .title = "Show all images", .screen = Screen::Library, .icon = "library"},
    // The images that are ticked: one by its file's name, on or off; every one
    // up to it; all that are shown; none. A sheet of them, and the last made.
    {.id = "library.select", .title = "Select an image, or not", .screen = Screen::Library,
     .takes = Takes::Value, .control = false},
    {.id = "library.selectto", .title = "Select the images up to one", .screen = Screen::Library,
     .takes = Takes::Value, .control = false},
    {.id = "library.selectall", .title = "Select all images", .screen = Screen::Library, .control = false,
     .shortcut = "Ctrl+A", .icon = "check", .everywhere = false},
    {.id = "library.unselect", .title = "Select none", .screen = Screen::Library, .icon = "x"},
    {.id = "library.sheet", .title = "Make a sheet of the selected images", .screen = Screen::Library,
     .kind = Kind::Job, .icon = "library"},
    {.id = "library.showsheet", .title = "Show the last sheet", .screen = Screen::Library, .control = false,
     .icon = "library"},
    // Those that are selected, side by side; their settings in the place of the
    // images, or no longer; one of them, by its file's name, to the trash.
    {.id = "library.compare", .title = "Compare the selected images", .screen = Screen::Library,
     .icon = "compare"},
    {.id = "library.turn", .title = "Turn the compared images over, or back", .screen = Screen::Library,
     .icon = "info"},
    {.id = "library.deleteone", .title = "Delete one of the compared images", .screen = Screen::Library,
     .takes = Takes::Value, .kind = Kind::Asks, .control = false},
    // The trash shown in the place of the images, or no longer; those ticked
    // there (by the commands above) back in the folder.
    {.id = "library.trash", .title = "Show or hide the trash", .screen = Screen::Library, .icon = "trash"},
    {.id = "library.restore", .title = "Restore the selected images of the trash", .screen = Screen::Library,
     .icon = "undo"},
    {.id = "library.close", .title = "Back to all images", .screen = Screen::Library, .icon = "library"},
    {.id = "library.previous", .title = "Newer image", .screen = Screen::Library, .icon = "left"},
    {.id = "library.next", .title = "Older image", .screen = Screen::Library, .icon = "right"},
    {.id = "library.tocreate", .title = "Open in Create", .screen = Screen::Library, .icon = "create"},
    // The one that is open, or marked in the grid; then one by its name, whose
    // heart was clicked.
    {.id = "library.favourite", .title = "Favourite the image of the Library, or not", .screen = Screen::Library,
     .shortcut = "F", .icon = "heart", .everywhere = false},
    {.id = "library.heart", .title = "Favourite an image of the Library, or not", .screen = Screen::Library,
     .takes = Takes::Value, .control = false},
    {.id = "library.copy", .title = "Copy the open image", .screen = Screen::Library, .icon = "copy"},
    {.id = "library.delete", .title = "Delete the open image, or the selected ones", .screen = Screen::Library, .kind = Kind::Asks,
     .shortcut = "Delete", .icon = "trash", .everywhere = false},
    // The folders of Settings, each typed into its field; one, by its id
    // (settings::kFolders), chosen in the system's chooser or opened there.
    {.id = "settings.images", .title = "Type the folder of the images", .screen = Screen::Settings,
     .takes = Takes::Typed},
    {.id = "settings.loras", .title = "Type the folder of the LoRAs", .screen = Screen::Settings,
     .takes = Takes::Typed},
    {.id = "settings.upscalers", .title = "Type the folder of the upscalers", .screen = Screen::Settings,
     .takes = Takes::Typed},
    {.id = "settings.guides", .title = "Type the folder of the guides", .screen = Screen::Settings,
     .takes = Takes::Typed},
    {.id = "settings.detectors", .title = "Type the folder of the detectors", .screen = Screen::Settings,
     .takes = Takes::Typed},
    {.id = "settings.choose", .title = "Choose a folder", .screen = Screen::Settings, .takes = Takes::Value,
     .control = false},
    {.id = "settings.open", .title = "Open a folder", .screen = Screen::Settings, .takes = Takes::Value,
     .control = false},
    // The two buttons of the row of the import's Python packages
    // (pyenv::switchRow): a download of 2 GB, or its removal.
    {.id = "settings.python", .title = "Change the import's Python packages", .screen = Screen::Settings,
     .kind = Kind::Asks},
    {.id = "settings.pythonother", .title = "Change the import's Python packages, the other way",
     .screen = Screen::Settings, .kind = Kind::Asks},
    // The Models page (window::ModelsPage): a tab by its id (checkpoints,
    // loras, guides, upscalers); a card of the tab shown by its id (a model's,
    // a LoRA's file name, an upscaler's); a part's folder (checkpoints, loras,
    // guides, detectors, upscalers).
    {.id = "models.tab", .title = "Show a kind of model", .screen = Screen::Models, .takes = Takes::Value,
     .control = false},
    {.id = "models.use", .title = "Use a model, a LoRA or an upscaler", .screen = Screen::Models,
     .takes = Takes::Value, .control = false},
    // Only a model whose folder is missing: its line of the model list goes,
    // nothing on disk is touched.
    {.id = "models.forget", .title = "Forget a model whose folder is missing", .screen = Screen::Models,
     .takes = Takes::Value, .kind = Kind::Asks, .control = false},
    {.id = "models.open", .title = "Open a folder of models", .screen = Screen::Models, .takes = Takes::Value,
     .control = false},
    // The Import view of Models (window::ImportPage): opened from its button
    // or the search, left by Back.
    {.id = "models.import", .title = "Import a model", .screen = Screen::Models, .icon = "upload"},
    {.id = "import.back", .title = "Back to the models", .screen = Screen::Models},
    {.id = "import.choose", .title = "Choose the file to import", .screen = Screen::Models},
    {.id = "import.start", .title = "Import the file", .screen = Screen::Models, .kind = Kind::Asks},
    // Its control is the Import view's; Activity offers it too.
    {.id = "import.cancel", .title = "Cancel the import", .screen = Screen::Models},
    {.id = "import.use", .title = "Use the imported model in Create", .screen = Screen::Models},
    {.id = "import.log", .title = "Open the folder of the import's log", .screen = Screen::Models},
    // The dataset of Train (window::DatasetImages): one opened last, by its
    // folder; a folder chosen; a new one, by its name; its folder shown.
    // Images added: chosen, or given (their paths, one a line: a drop); one,
    // by its file's name, taken out of the training or back in.
    {.id = "train.dataset", .title = "Open a dataset", .screen = Screen::Train, .takes = Takes::Value,
     .control = false},
    {.id = "train.openfolder", .title = "Open a folder as a dataset", .screen = Screen::Train, .control = false,
     .icon = "train"},
    {.id = "train.newdataset", .title = "Make a new dataset", .screen = Screen::Train, .takes = Takes::Value,
     .control = false},
    {.id = "train.showfolder", .title = "Show the dataset's folder", .screen = Screen::Train, .control = false,
     .icon = "train"},
    {.id = "train.add", .title = "Add images to the dataset", .screen = Screen::Train, .icon = "plus"},
    {.id = "train.addfiles", .title = "Add files to the dataset", .screen = Screen::Train, .takes = Takes::Value,
     .control = false},
    {.id = "train.leaveout", .title = "Take an image out of the training, or back in", .screen = Screen::Train,
     .takes = Takes::Value, .control = false},
    // The Library's selection copied into a dataset, by its folder; "": the
    // chooser asks which.
    // The steps of Train: the images; their captions, from the first without
    // one. The Captions step: an image of the dataset, by its file's name; the
    // caption typed; those around it, the caption written first; the prompt
    // its file records, in the field.
    {.id = "train.images", .title = "Show the images of the dataset", .screen = Screen::Train, .icon = "train"},
    {.id = "train.captions", .title = "Caption the images of the dataset", .screen = Screen::Train,
     .icon = "text"},
    {.id = "train.caption", .title = "Caption an image of the dataset", .screen = Screen::Train,
     .takes = Takes::Value, .control = false},
    {.id = "train.captiontext", .title = "Write the caption", .screen = Screen::Train, .takes = Takes::Typed},
    {.id = "train.previous", .title = "Caption the image before", .screen = Screen::Train, .shortcut = "PgUp",
     .icon = "left", .everywhere = false, .inText = true},
    {.id = "train.next", .title = "Caption the next image", .screen = Screen::Train, .shortcut = "PgDown",
     .icon = "right", .everywhere = false, .inText = true},
    {.id = "train.nextwithout", .title = "Caption the next image without a caption", .screen = Screen::Train,
     .icon = "right"},
    {.id = "train.fromprompt", .title = "Start the caption from the image's prompt", .screen = Screen::Train,
     .icon = "text"},
    // The Train step (window::TrainPage): shown; its fields typed, what it
    // learns ("character", "outfit"), the model (an id), the model's original
    // file chosen; the checks again; the run started (asked once more under
    // a name that is taken) and stopped; an earlier training, by its name,
    // its files removed or deleted.
    {.id = "train.train", .title = "Set up the training of the dataset", .screen = Screen::Train,
     .icon = "train"},
    {.id = "train.name", .title = "Type the LoRA's name", .screen = Screen::Train, .takes = Takes::Typed},
    {.id = "train.trigger", .title = "Type the trigger word", .screen = Screen::Train, .takes = Takes::Typed},
    {.id = "train.length", .title = "Type the length of the training", .screen = Screen::Train,
     .takes = Takes::Typed},
    {.id = "train.learns", .title = "Choose what the LoRA learns", .screen = Screen::Train, .takes = Takes::Value,
     .control = false},
    {.id = "train.model", .title = "Choose the model to train on", .screen = Screen::Train, .takes = Takes::Value,
     .control = false},
    {.id = "train.checkpoint", .title = "Choose the model's original file", .screen = Screen::Train,
     .icon = "models"},
    {.id = "train.check", .title = "Check the training again", .screen = Screen::Train, .icon = "check"},
    {.id = "train.start", .title = "Start the training", .screen = Screen::Train, .kind = Kind::Asks,
     .icon = "train"},
    {.id = "train.stop", .title = "Stop the training", .screen = Screen::Train, .kind = Kind::Asks,
     .icon = "stop"},
    {.id = "train.removefiles", .title = "Remove the files of a training", .screen = Screen::Train,
     .takes = Takes::Value, .kind = Kind::Asks, .control = false},
    {.id = "train.delete", .title = "Delete a training", .screen = Screen::Train, .takes = Takes::Value,
     .kind = Kind::Asks, .control = false},
    // "Then make the sheet of its files", on the Train step: on or off.
    {.id = "train.sheetafter", .title = "Make the sheet of a training's files when it ends", .screen = Screen::Train,
     .takes = Takes::Value, .control = false},
    // The Pick the best step (window::PickPage): shown, on a training (by its
    // name: a row's Pick the best, the step's menu); the sheet's prompt and
    // seed typed, the sheet made and stopped; an image picked (its place in
    // the sheet), its file put in the LoRA list (asked once more when the
    // LoRA there is none of the training's files) and that undone; the LoRA
    // tried in Create.
    {.id = "train.pick", .title = "Pick the best file of a training", .screen = Screen::Train, .icon = "select"},
    {.id = "train.pickrun", .title = "Pick the best file of that training", .screen = Screen::Train,
     .takes = Takes::Value, .control = false},
    {.id = "train.sheetprompt", .title = "Type the sheet's prompt", .screen = Screen::Train, .takes = Takes::Typed},
    {.id = "train.sheetseed", .title = "Type the sheet's seed", .screen = Screen::Train, .takes = Takes::Typed},
    {.id = "train.makesheet", .title = "Make the sheet of the training's files", .screen = Screen::Train,
     .kind = Kind::Job, .icon = "compare"},
    {.id = "train.stopsheet", .title = "Stop the sheet", .screen = Screen::Train, .icon = "stop"},
    {.id = "train.pickimage", .title = "Pick an image of the sheet", .screen = Screen::Train, .takes = Takes::Value,
     .control = false},
    {.id = "train.use", .title = "Put the file picked in the LoRA list", .screen = Screen::Train, .icon = "check"},
    {.id = "train.undouse", .title = "Put back the file the LoRA list had", .screen = Screen::Train, .control = false},
    {.id = "train.tryit", .title = "Try the LoRA in Create", .screen = Screen::Train, .icon = "create"},
    {.id = "library.todataset", .title = "Add the selected images to a dataset", .screen = Screen::Library,
     .takes = Takes::Value, .control = false},
    // The menu's "Choose a folder…": a command of its own, since a value may
    // not be empty (QA pass 44 saw it refused).
    {.id = "library.todatasetchoose", .title = "Add the selected images to a dataset chosen in a folder",
     .screen = Screen::Library, .control = false},
    {.id = "nav.create", .title = "Open Create", .icon = "create"},
    {.id = "nav.library", .title = "Open the Library", .icon = "library"},
    {.id = "nav.train", .title = "Open Train", .icon = "train"},
    {.id = "nav.models", .title = "Open Models", .icon = "models"},
    {.id = "nav.settings", .title = "Open Settings", .icon = "settings"},
    {.id = "nav.assistant", .title = "Show or hide the assistant", .icon = "chat"},
    {.id = "assistant.hide", .title = "Hide the assistant"},
    {.id = "frame.activity", .title = "Show or hide Activity", .icon = "activity"},
    {.id = "activity.close", .title = "Close Activity", .control = false},
    // The requests that wait behind the generation that runs; one is given by
    // its number in the line (jobs::Waiting::id).
    {.id = "activity.remove", .title = "Remove a waiting request", .takes = Takes::Value, .control = false},
    {.id = "activity.clear", .title = "Clear the waiting line", .control = false, .icon = "x"},
    {.id = "notice.close", .title = "Close a notice", .takes = Takes::Value, .control = false},
    // Of the notice that says the image engine is not started again
    // (engine::statusOf).
    {.id = "engine.retry", .title = "Start the image engine again", .control = false},
    // Of either screen that deletes: the last image deleted since the start.
    {.id = "frame.undodelete", .title = "Undo the last delete", .control = false, .icon = "redraw"},
    {.id = "frame.search", .title = "Search or run a command", .shortcut = "Ctrl+K"},
    {.id = "search.close", .title = "Close the search", .control = false},
};

inline constexpr std::span<const Spec> all() { return kCommands; }

// The command of that id, null when there is none.
constexpr const Spec* find(std::string_view id) {
    for (const Spec& spec : kCommands)
        if (spec.id == id) return &spec;
    return nullptr;
}

constexpr std::string_view nameOf(Origin origin) {
    switch (origin) {
        case Origin::User:      return "user";
        case Origin::Palette:   return "palette";
        case Origin::Shortcut:  return "shortcut";
        case Origin::Assistant: return "assistant";
    }
    return "";
}

// What a run is made of, in this order; or why there is none.
struct Plan {
    std::string refused;              // not empty: nothing happens, and this says why
    bool        showScreen = false;   // its screen is shown first
    bool        light      = false;   // its control is shown pressed and tagged, then it runs
    bool        type       = false;   // the value is typed into its field, and that is the run

    bool runs() const { return refused.empty(); }
};

// `whyNot`: why the command is not offered now, "" when it is. `screenShown`:
// its screen is the one shown (true for a command of the frame). `hasValue`:
// a value came with the id.
//
// A control under the user's hand is on screen already: nothing is shown or
// lit for it. From the search and by its keys the screen is shown first, so
// that what the command did is seen. For the assistant the control is lit
// too.
Plan planOf(const Spec& spec, Origin origin, std::string_view whyNot, bool screenShown, bool hasValue);

// The commands the search lists for what was typed, the best first. Small
// and capital letters are the same, and each word typed must be in the
// title. A title that starts with the text comes first, then one in which a
// word starts with it, then the others; among equals, the table's order.
// Nothing typed: all of them.
std::vector<const Spec*> match(std::string_view typed);

// A shortcut as a button shows it: "Ctrl+Return" is "Ctrl ↵", "Ctrl+K" is
// "Ctrl K".
std::string shortcutLabel(std::string_view shortcut);

}  // namespace command
