import QtQuick
import ImageGenerator

// The window's frame: the top bar, the icon bar, the assistant's panel, and
// the screen that is shown (Shell says which); over them the Activity panel
// and the notices. Layout only: a value a page shows is computed in C++, and
// what a page does is a command, asked of Commands (roadmap_ui.md, "How the
// Qt code is built").
Window {
    id: root

    // The window's objects, made in C++ before the page (WindowMain.cpp).
    required property PromptDraft draft
    required property JobQueue jobs
    required property ShownImage shown
    required property ModelChoice model
    required property RunSettings run
    required property LoraChoice loras
    required property CardQuestion question
    required property UpscaleChoice upscale
    required property ImageActions actions
    required property ImageTools tools
    required property Guide guide
    required property RegionBoxes regions
    required property LibraryImages library
    required property LibraryView libraryView
    required property TrashImages trash
    required property CompareImages pair
    required property SettingsPage settings
    required property ModelsPage models
    required property ImportPage importer
    required property DatasetImages dataset
    required property CaptionPage captions
    required property TrainPage training
    required property PickPage pick

    // The keyboard is in a text.
    readonly property bool writing: activeFocusItem instanceof TextInput || activeFocusItem instanceof TextEdit

    width: Theme.windowWidth
    height: Theme.windowHeight
    minimumWidth: Theme.windowMinWidth
    minimumHeight: Theme.windowMinHeight
    visible: true
    title: "Image Generator"
    color: Theme.window

    Backdrop {}
    TopBar {
        id: topBar
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        // Over the page: the assistant's tag under one of its buttons is
        // drawn on the page's ground (QA pass 39: the prompt panel hid it).
        z: 1
    }
    IconBar {
        id: iconBar
        anchors.left: parent.left
        anchors.top: topBar.bottom
        anchors.bottom: parent.bottom
    }
    // Where a screen is shown: right of the icon bar, and of the assistant's
    // panel when it is open in a window wide enough to have both side by side.
    Item {
        id: page
        anchors.left: iconBar.right
        anchors.leftMargin: Shell.assistantOpen && !assistant.over ? assistant.width : 0
        anchors.right: parent.right
        anchors.top: topBar.bottom
        anchors.bottom: parent.bottom

        // Create is kept while another screen is shown: its texts with their
        // undo, its image, the card of a job that goes on.
        Item {
            anchors.fill: parent
            visible: Shell.screen === Shell.Create

            PromptPanel {
                id: promptPanel
                draft: root.draft
                jobs: root.jobs
                model: root.model
                run: root.run
                actions: root.actions
                tools: root.tools
                guide: root.guide
                regions: root.regions
                loras: root.loras
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.bottom: parent.bottom
            }
            ImageArea {
                jobs: root.jobs
                shown: root.shown
                question: root.question
                upscale: root.upscale
                actions: root.actions
                tools: root.tools
                guide: root.guide
                regions: root.regions
                run: root.run
                anchors.left: parent.left
                anchors.right: promptPanel.left
                anchors.top: parent.top
                anchors.bottom: parent.bottom
            }
        }
        TrainScreen { anchors.fill: parent; visible: Shell.screen === Shell.Train; dataset: root.dataset; captions: root.captions; training: root.training; pick: root.pick }
        LibraryPage { anchors.fill: parent; visible: Shell.screen === Shell.Library; images: root.library; view: root.libraryView; trash: root.trash; pair: root.pair; dataset: root.dataset }
        ModelsScreen { anchors.fill: parent; visible: Shell.screen === Shell.Models; models: root.models; importer: root.importer }
        SettingsScreen { anchors.fill: parent; visible: Shell.screen === Shell.Settings; settings: root.settings }
    }
    AssistantPanel {
        id: assistant
        visible: Shell.assistantOpen
        over: root.width < Theme.assistantOverUnder
        anchors.left: iconBar.right
        anchors.top: topBar.bottom
        anchors.bottom: parent.bottom
        hideCommand: "assistant.hide"
    }
    // The Activity panel, over the page. A click on the page closes it, as
    // its cross, its button of the top bar and Escape do.
    MouseArea {
        visible: Activity.open
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: topBar.bottom
        anchors.bottom: parent.bottom
        onPressed: Commands.run("activity.close")
    }
    ActivityPanel {
        visible: Activity.open
        anchors.right: parent.right
        anchors.top: topBar.bottom
        anchors.bottom: parent.bottom
        running: Activity.running
        waiting: Activity.waiting
        kept: Notices.kept
        onClosed: Commands.run("activity.close")
        onVisibleChanged: if (visible) takeKeyboard()
    }
    Shortcut {
        sequences: [StandardKey.Cancel]
        enabled: Activity.open && !Palette.open
        onActivated: Commands.run("activity.close")
    }
    // The frame's notices, over whatever screen is shown: at the bottom
    // right of the page, and on Create left of the prompt panel.
    NoticeStack {
        anchors.right: page.right
        anchors.rightMargin: Theme.space24 + (Shell.screen === Shell.Create ? promptPanel.width : 0)
        anchors.bottom: page.bottom
        // On Create above the toolbar of the image, which it would cover in a
        // narrow window.
        anchors.bottomMargin: Shell.screen === Shell.Create
                              ? Theme.stripHeight + Theme.controlField + 4 * Theme.space16 : Theme.noticeBottom
    }
    // The search, over everything: the page dimmed under it, and a click
    // there closes it, as Escape does.
    Rectangle {
        visible: Palette.open
        anchors.fill: parent
        z: 2
        color: Theme.scrim

        MouseArea {
            anchors.fill: parent
            onPressed: Commands.run("search.close")
        }
    }
    SearchPanel {
        id: search

        // What had the keyboard when the search opened, which gets it back.
        property Item before: null

        visible: Palette.open
        z: 2
        anchors.horizontalCenter: parent.horizontalCenter
        y: Theme.paletteTop
        width: Math.min(Theme.paletteWidth, parent.width - 2 * Theme.space24)
        rows: Palette.rows
        onTypedChanged: Palette.typed = typed
        onPicked: (id) => Palette.pick(id)
        onVisibleChanged: {
            if (visible) {
                before = root.activeFocusItem
                typed = ""
                takeKeyboard()
            } else if (before) {
                before.forceActiveFocus()
                before = null
            }
        }
    }
    Shortcut {
        sequences: [StandardKey.Cancel]
        enabled: Palette.open
        onActivated: Commands.run("search.close")
    }
    // The keys of the commands, from the table: no page writes a shortcut.
    Instantiator {
        model: Commands.shortcuts

        Shortcut {
            required property var modelData

            sequences: modelData.keys
            context: Qt.ApplicationShortcut
            enabled: modelData.everywhere
                     || ((modelData.inText || !root.writing) && Shell.screen === modelData.screen)
            // Held down it is one press: each adds a request to the line.
            autoRepeat: false
            onActivated: {
                // The keys leave the keyboard in its field: what was just
                // typed there is given first, for a run to have it.
                if (root.activeFocusItem instanceof Field) root.activeFocusItem.giveTyped()
                Commands.key(modelData.id)
            }
        }
    }
}
