pragma ComponentBehavior: Bound
import QtQuick
import ImageGenerator

// Every component of the design system, in each of its looks, on one page:
// what a QA pass looks at (`window --debug-components`). They are the real
// ones, live: a state under the mouse is seen with the mouse. The names are
// for the assistant's hand (--debug-press components.primary@MS).
Window {
    id: root

    width: Theme.windowWidth
    height: Theme.windowHeight
    minimumWidth: Theme.windowMinWidth
    minimumHeight: Theme.windowMinHeight
    visible: true
    title: "Image Generator: components"
    color: Theme.window

    component Heading: Text {
        color: Theme.textDim
        font.pixelSize: Theme.textLabel
        font.weight: Theme.weightMedium
    }

    // The page's margin is inside what scrolls: an outline a little off a
    // control of the first column is not cut (QA pass 37).
    Flickable {
        anchors.fill: parent
        contentWidth: Math.max(width, page.implicitWidth + 2 * Theme.space24)
        contentHeight: Math.max(height, page.implicitHeight + 2 * Theme.space24)
        clip: true

        Backdrop {}
        Row {
            id: page
            x: Theme.space24
            y: Theme.space24
            spacing: 2 * Theme.space24

            Column {
                spacing: Theme.space16

                Heading { text: "Button: plain, primary, danger, ghost; then each not offered" }
                Row {
                    spacing: Theme.space12

                    PushButton { text: "Plain"; controlName: "components.plain" }
                    PushButton { text: "Primary"; look: PushButton.Look.Primary; controlName: "components.primary" }
                    PushButton { text: "Danger"; look: PushButton.Look.Danger; controlName: "components.danger" }
                    PushButton { text: "Ghost"; look: PushButton.Look.Ghost; controlName: "components.ghost" }
                }
                Row {
                    spacing: Theme.space12

                    PushButton { text: "Plain"; enabled: false }
                    PushButton { text: "Primary"; look: PushButton.Look.Primary; enabled: false; controlName: "components.off" }
                    PushButton { text: "Danger"; look: PushButton.Look.Danger; enabled: false }
                    PushButton { text: "Ghost"; look: PushButton.Look.Ghost; enabled: false }
                }
                Heading { text: "Button: small, normal, large" }
                Row {
                    spacing: Theme.space12

                    PushButton { text: "Cancel"; size: PushButton.Size.Small; anchors.verticalCenter: parent.verticalCenter }
                    PushButton { text: "Normal"; anchors.verticalCenter: parent.verticalCenter }
                    PushButton {
                        text: "Generate"
                        look: PushButton.Look.Primary
                        size: PushButton.Size.Large
                        width: Theme.menuWidth
                        controlName: "components.large"
                    }
                }
                Heading { text: "Shortcut: on a filled button, on a plain one; the search of the top bar" }
                Row {
                    spacing: Theme.space12

                    PushButton { text: "Generate"; look: PushButton.Look.Primary; keys: "Ctrl ↵" }
                    PushButton { text: "Search"; keys: "Ctrl K" }
                }
                SearchButton { keys: "Ctrl K"; controlName: "components.search" }
                Heading { text: "Icon button: at rest, on, smaller, not offered; its tip above, below, at the right" }
                Row {
                    spacing: Theme.space12

                    IconButton { path: Icons.brush; tip: "Paint"; controlName: "components.icon" }
                    IconButton { path: Icons.regions; tip: "Regions"; checked: true; tipSide: Tooltip.Side.Below }
                    IconButton { path: Icons.heart; tip: "Keep"; tipSide: Tooltip.Side.Right }
                    IconButton {
                        path: Icons.feather
                        tip: "Soft edge"
                        side: Theme.controlSmall
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    IconButton {
                        path: Icons.x
                        tip: "Close"
                        side: Theme.controlChip
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    IconButton { path: Icons.trash; tip: "Delete"; enabled: false }
                }
                Heading { text: "The tools beside the image" }
                ToolColumn { tool: "paint" }
                Heading { text: "Chip: off, on, one that opens a menu, not offered; with a value, one that adds" }
                Row {
                    spacing: Theme.space8

                    Chip {
                        id: toggled
                        text: "Portrait"
                        controlName: "components.chip"
                        onClicked: checked = !checked
                    }
                    Chip { text: "Landscape"; checked: true }
                    Chip { text: "kael"; arrow: true }
                    Chip { text: "Square"; enabled: false }
                    Chip { text: "kael_tw"; value: "0.8"; checked: true }
                    Chip { text: "+ LoRA"; dashed: true }
                }
                Heading { text: "Segmented control: at its own width, at a given width, one of its choices or all of it not offered" }
                SegmentedControl {
                    id: paintModes
                    choices: ["Paint", "Erase"]
                    controlName: "components.segment"
                    onPicked: (index) => current = index
                }
                SegmentedControl {
                    id: sides
                    width: Theme.panelWidth
                    choices: ["Left", "Right", "Top", "Bottom"]
                    current: 2
                    onPicked: (index) => current = index
                }
                SegmentedControl {
                    width: Theme.panelWidth - 2 * Theme.space16
                    choices: ["Square", "Portrait", "Landscape", "Tall", "Wide"]
                    onPicked: (index) => current = index
                }
                SegmentedControl {
                    choices: ["Pose", "Edges", "Depth"]
                    offered: [true, true, false]
                    onPicked: (index) => current = index
                }
                SegmentedControl {
                    choices: ["x2", "x4"]
                    enabled: false
                }
                Heading { text: "Field of one line: empty, with a text, smaller, not offered" }
                Field {
                    id: oneLine
                    name: "Search prompts"
                    controlName: "components.line"
                    onCommitted: (text) => given.text = "Given: " + text
                }
                Field { name: "Top text"; text: "A fox in a forest" }
                Row {
                    spacing: Theme.space12

                    Field { name: "Left: who or what"; small: true }
                    Field { name: "Not offered"; small: true; enabled: false }
                }
                Heading { id: given; text: "Given: nothing yet (Enter or leaving gives, Escape puts back)" }
                Heading { text: "Colour picker" }
                ColourPicker {
                    width: Theme.menuWidth - 2 * Theme.space12
                    hex: "2040c0"
                    onPicked: (chosen) => hex = chosen
                }
                Heading { text: "Screen not built yet: its title" }
                Screen {
                    width: Theme.panelWidth
                    height: Theme.controlHero + Theme.space24
                    title: "Library"
                }
            }
            Column {
                spacing: Theme.space16

                Heading { text: "Field of several lines: empty, with a text, not offered" }
                TextBox {
                    width: Theme.panelWidth
                    height: Theme.negativeHeight
                    name: "What the image shows"
                    controlName: "components.field"
                }
                TextBox {
                    width: Theme.panelWidth
                    height: Theme.promptHeight
                    name: "What the image shows"
                    text: "A fox in a forest, soft morning light"
                }
                TextBox {
                    width: Theme.panelWidth
                    height: Theme.negativeHeight
                    name: "Not offered"
                    enabled: false
                }
                TextBox {
                    width: Theme.panelWidth
                    grows: true
                    name: "One line, and more as it is typed"
                }
                Heading { text: "Notice: done, an error" }
                NoticeCard {
                    title: "Saved without its data"
                    text: "The image is in the output folder."
                }
                NoticeCard {
                    error: true
                    title: "The image was not made"
                    text: "The output folder cannot be written to: /a/folder/that/is/long/enough/to/wrap"
                }
                NoticeCard { title: "A title alone" }
                NoticeCard { title: "One that offers something"; action: "Undo" }
                Heading { text: "Progress card: steps counted, none to count, stopping" }
                ProgressCard {
                    stage: "Image 2 of 4 · step 10 of 25"
                    timeLeft: "18 s"
                    progress: 0.4
                    cancelName: "components.cancel"
                }
                ProgressCard {
                    stage: "Loading the model"
                    progress: -1
                }
                ProgressCard {
                    stage: "Stopping"
                    progress: 0.4
                    stopping: true
                }
            }
            Column {
                spacing: Theme.space16

                Heading { text: "Icons" }
                Grid {
                    columns: 5
                    spacing: Theme.space12

                    Repeater {
                        model: Icons.names

                        Column {
                            id: entry

                            required property string modelData

                            width: Theme.navWidth
                            spacing: Theme.space4

                            Icon {
                                anchors.horizontalCenter: parent.horizontalCenter
                                path: Icons[entry.modelData]
                                size: Theme.iconNav
                            }
                            Text {
                                anchors.horizontalCenter: parent.horizontalCenter
                                text: entry.modelData
                                color: Theme.textDim
                                font.pixelSize: Theme.textMicro
                            }
                        }
                    }
                }
                Heading { text: "Icon: the four sizes, and the bold stroke of a notice" }
                Row {
                    spacing: Theme.space12

                    Icon { path: Icons.create; size: Theme.iconNav }
                    Icon { path: Icons.create }
                    Icon { path: Icons.create; size: Theme.iconSmall }
                    Icon { path: Icons.create; size: Theme.iconTiny }
                    Icon { path: Icons.check; size: Theme.iconTiny; stroke: Theme.iconStrokeBold; color: Theme.okText }
                }
                Heading { text: "Slider: with its typed value; a narrow one; not offered" }
                Slider {
                    id: scale
                    name: "Hires scale"
                    min: 1
                    max: 4
                    step: 0.25
                    value: 2
                    controlName: "components.slider"
                    onEdited: (value) => edits.text = "Edited: " + value
                }
                Row {
                    spacing: Theme.space16

                    Slider {
                        width: Theme.menuWidth / 2
                        name: "Brush size"
                        min: 4
                        max: 120
                        step: 1
                        value: 40
                    }
                    Slider {
                        name: "Strength"
                        min: 0.05
                        max: 1
                        step: 0.05
                        value: 0.5
                        enabled: false
                    }
                }
                Heading { id: edits; text: "Edited: nothing yet" }
                Heading { text: "Menu: opened by a chip, above it; a choice over its rows, which have a second line" }
                Chip {
                    id: opener

                    property int chosen: 1

                    text: upscalers.choices[chosen]
                    arrow: true
                    controlName: "components.opener"
                    onClicked: upscalers.toggle()

                    Menu {
                        id: upscalers
                        choices: ["Lanczos", "RealESRGAN x4", "4x-UltraSharp"]
                        notes: ["", "General, 64 MB", "Sharper, 67 MB"]
                        current: opener.chosen
                        above: true
                        controlName: "components.menu"
                        segments: ["×2", "×4"]
                        segment: 0
                        onPicked: (index) => opener.chosen = index
                    }
                }
                Heading { text: "Count joined to a button: the counts, and a tick that leaves the menu open" }
                Row {
                    PushButton {
                        text: "Generate"
                        look: PushButton.Look.Primary
                        size: PushButton.Size.Large
                        joined: true
                    }
                    CountButton {
                        most: 4
                        controlName: "components.count"
                        onPicked: (asked) => count = asked
                        onSheetAsked: sheet = !sheet
                    }
                }
                Heading { text: "Tick: off, on, not offered" }
                Row {
                    TickBox { text: "Sharpen during the run"; onClicked: ticked = !ticked }
                    TickBox { text: "On"; ticked: true }
                    TickBox { text: "Not offered"; enabled: false }
                }
                Heading { text: "Tools of an image: with a word, on, an icon alone" }
                Row {
                    ImageTool { text: "Vary"; path: Icons.vary; tip: "Another of this image" }
                    ImageTool { text: "Redraw"; path: Icons.redraw; tip: "On"; checked: true }
                    ImageTool { path: Icons.down; slim: true; tip: "Its list" }
                    ImageTool { path: Icons.copy; tip: "Copy" }
                }
                Heading { text: "Square of the strip: at rest, the one shown" }
                Row {
                    spacing: Theme.space8

                    StripTile {}
                    StripTile { current: true }
                }
                Heading { text: "Image of the Library: before its thumbnail is there" }
                LibraryTile { width: Theme.libraryTile; height: width; name: "img_1.png" }
                Heading { text: "The heart of a tile: a favourite, another image" }
                HeartButton { favourite: true }
                HeartButton { }
                Heading { text: "The tick of a tile: selected, another image" }
                TickMark { ticked: true }
                TickMark { }
                Heading { text: "What is done with the selected images" }
                SelectionBar { text: "3 selected"; datasets: ["kael"]; datasetFolders: ["D:\\datasets\\kael"] }
                SelectionBar { text: "3 selected"; trash: true }
                Heading { text: "Image of a dataset: used, taken out, without a caption" }
                Row {
                    spacing: Theme.space12

                    DatasetTile { width: Theme.libraryTile; name: "01.png"; caption: "kael_tw, standing, travel cloak"; mark: 0 }
                    DatasetTile { width: Theme.libraryTile; name: "02.png"; caption: "kael_tw, sitting"; mark: 1 }
                    DatasetTile { width: Theme.libraryTile; name: "03.png"; caption: "Needs a caption"; mark: 2 }
                }
                Heading { text: "Image of the trash" }
                LibraryTile { width: Theme.libraryTile; height: width; name: "img_1.png"; note: "3 days ago"; hearted: false }
                Heading { text: "What an image was made from: one that opens, one that is gone, the image itself" }
                HistoryStep { what: "From the prompt, seed 42"; file: "img_1.png"; thumb: "image://thumbs/0/00" }
                HistoryStep { what: "Not in this folder"; file: "img_0.png" }
                HistoryStep { what: "Upscaled ×2"; file: "img_2.png"; here: true }
                Heading { text: "Text that is read and can be copied" }
                InfoText { width: Theme.infoWidth; text: "A travel cloak, forest path, morning sun" }
                Heading { text: "Question before a run" }
                QuestionCard {
                    title: "The graphics card is already in use"
                    text: "6.3 of 12.0 GB are taken by other programs. This run may be slow or fail."
                    yesText: "Run anyway"
                    noText: "Cancel"
                }
                Heading { text: "Model button: its list scrolls when it is long; without a model" }
                ModelButton {
                    width: Theme.menuWidth
                    names: ["Animagine XL 4.0", "A model whose name is longer than its button", "DreamShaper 8"]
                    families: ["SDXL", "SDXL", "SD 1.5"]
                    current: 0
                    controlName: "components.model"
                    onPicked: (row) => current = row
                }
                ModelButton { none: "No model yet"; enabled: false }
                Heading { text: "Card of the Models page: in use, offered, not for this model, a folder missing (a click asks again)" }
                Column {
                    spacing: Theme.space12

                    ModelCard {
                        width: Theme.questionCardWidth
                        name: "Animagine XL 4.0"; kind: "SDXL · imported 2026-12-14"; inUse: true
                        about: "Takes an image to start from, LoRAs, other sizes than its own."
                    }
                    ModelCard {
                        width: Theme.questionCardWidth
                        name: "kael_tw"; kind: "SDXL"; useText: "Use in Create"
                        about: "Called with: kael, travel cloak"
                    }
                    ModelCard {
                        width: Theme.questionCardWidth
                        name: "detail_tweaker"; kind: "SD 1.5"; useText: "Use in Create"
                        whyNot: "For SD 1.5 models; the model of Create is SDXL."
                    }
                    ModelCard {
                        width: Theme.questionCardWidth
                        name: "DreamShaper 8"; kind: "Not found"; faint: true; canForget: true
                        about: "Its folder is not there: D:\\models\\dreamshaper_8. Forget takes it out of the list; nothing on disk is touched."
                    }
                }
                Heading { text: "A training made before" }
                Column {
                    spacing: Theme.space8

                    TrainingRow {
                        width: Theme.trainFormWidth
                        name: "kael_tw"; canFiles: true; canPick: true
                        facts: "2026-12-10 14:32, 23 images, 2,300 steps, on animagine-xl-4.0"
                        status: "in the LoRA list (file 10 of 10, the last), 1.2 GB"
                        deleteAsk: "Delete kael_tw and its LoRA, 1.2 GB?"
                        filesAsk: "Remove its 10 files, 850 MB? The LoRA stays."
                    }
                    TrainingRow {
                        width: Theme.trainFormWidth
                        name: "old_try"; other: true
                        facts: "nothing is known of this training"
                        status: "stopped at step 460 of 2,300, 2 files, not in the LoRA list, 170 MB"
                        deleteAsk: "Delete old_try, 170 MB?"
                    }
                }
                Heading { text: "Card opened by a control" }
                PushButton {
                    text: "Open"
                    controlName: "components.popover"
                    onClicked: opened.toggle()

                    Popover {
                        id: opened

                        Heading { text: "kael_tw" }
                        Slider { width: parent.width; name: "Strength"; max: 2; below: 2; value: 0.8 }
                    }
                }
                Heading { text: "Memory meter: normal, tight, full, no card detected; the figures are its tip" }
                Row {
                    spacing: Theme.space24

                    MemoryMeter { used: 0.5; level: GpuMeter.Normal; tip: "Graphics memory: 6.0 of 12.0 GB" }
                    MemoryMeter { used: 0.8; level: GpuMeter.Tight; tip: "Graphics memory: 9.6 of 12.0 GB" }
                    MemoryMeter { used: 0.95; level: GpuMeter.Full; tip: "Graphics memory: 11.4 of 12.0 GB" }
                    MemoryMeter { tip: "Graphics memory: not detected" }
                }
                Heading { text: "Panel" }
                Panel {
                    width: Theme.assistantWidth

                    Heading { text: "Extend" }
                    SegmentedControl {
                        width: parent.width
                        choices: ["Left", "Right", "Top", "Bottom"]
                        onPicked: (index) => current = index
                    }
                    Row {
                        spacing: Theme.space8

                        PushButton { text: "Extend"; look: PushButton.Look.Primary }
                        PushButton { text: "Cancel"; look: PushButton.Look.Ghost }
                    }
                }
            }
            Column {
                spacing: Theme.space16

                Heading { text: "Icon button with a count: jobs that run; an error not seen" }
                Row {
                    spacing: Theme.space12

                    IconButton { path: Icons.activity; tip: "Activity"; count: 2 }
                    IconButton { path: Icons.activity; tip: "Activity"; count: 12; alert: true }
                }
                Heading { text: "Activity card: a job that runs, a request that waits, something done, an error" }
                ActivityCard {
                    look: ActivityCard.Look.Running
                    title: "Generating"
                    note: "Step 10 / 25"
                }
                ActivityCard {
                    look: ActivityCard.Look.Waiting
                    title: "A knight at a castle gate, sunset, seen from far below the walls"
                    note: "Animagine XL 4.0 · 832 x 1216 · 3 images"
                }
                ActivityCard {
                    title: "Saved without its data"
                    note: "The image is in the output folder. · 14:32"
                }
                ActivityCard {
                    look: ActivityCard.Look.Error
                    title: "Generation failed"
                    note: "The output folder cannot be written to: /a/folder/that/is/long/enough/to/wrap · 14:30"
                }
                Heading { text: "Activity panel: with entries, with none" }
                ActivityPanel {
                    height: Theme.menuWidth
                    running: [{ title: "Generating", note: "Loading model..." }]
                    waiting: [{ id: 1, title: "A fox in a forest", note: "Animagine XL 4.0 · 1024 x 1024" }]
                    kept: [{ error: true, title: "Generation failed", note: "Out of GPU memory. · 14:30" },
                           { error: false, title: "A title alone", note: "14:02" }]
                }
                ActivityPanel { height: Theme.promptHeight }
                Heading { text: "Search: its commands, one not offered; nothing found" }
                SearchPanel {
                    width: Theme.panelWidth
                    rows: [{ id: "a", title: "Generate", icon: "create", keys: "Ctrl ↵", why: "" },
                           { id: "b", title: "Cancel the generation", icon: "stop", keys: "", why: "Nothing is running." },
                           { id: "c", title: "Open the Library", icon: "library", keys: "", why: "" }]
                }
                SearchPanel { width: Theme.panelWidth }
                Heading { text: "Assistant panel: its head (the chat is not built)" }
                AssistantPanel { height: 2 * Theme.contextBarHeight }
            }
        }
    }
}
