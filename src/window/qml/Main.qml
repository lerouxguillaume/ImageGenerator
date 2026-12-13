import QtQuick
import ImageGenerator

// The window's frame: the top bar, the icon bar, the image, the prompt panel. Layout only:
// a value a page shows is computed in C++ (roadmap_ui.md, "How the Qt code is
// built").
Window {
    id: root

    // The window's objects, made in C++ before the page (WindowMain.cpp).
    required property PromptDraft draft
    required property JobQueue jobs
    required property ShownImage shown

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
    }
    IconBar {
        id: iconBar
        anchors.left: parent.left
        anchors.top: topBar.bottom
        anchors.bottom: parent.bottom
    }
    PromptPanel {
        id: promptPanel
        draft: root.draft
        jobs: root.jobs
        anchors.right: parent.right
        anchors.top: topBar.bottom
        anchors.bottom: parent.bottom
    }
    ImageArea {
        id: imageArea
        jobs: root.jobs
        shown: root.shown
        anchors.left: iconBar.right
        anchors.right: promptPanel.left
        anchors.top: topBar.bottom
        anchors.bottom: parent.bottom
    }
    // The Activity panel, over the page. A click on the page closes it, as
    // its cross, its button of the top bar and Escape do.
    MouseArea {
        visible: Activity.open
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: topBar.bottom
        anchors.bottom: parent.bottom
        onPressed: Activity.open = false
    }
    ActivityPanel {
        visible: Activity.open
        anchors.right: parent.right
        anchors.top: topBar.bottom
        anchors.bottom: parent.bottom
        running: Activity.running
        kept: Notices.kept
        onClosed: Activity.open = false
        onVisibleChanged: if (visible) takeKeyboard()
    }
    Shortcut {
        sequences: [StandardKey.Cancel]
        enabled: Activity.open
        onActivated: Activity.open = false
    }
    // The frame's notices, over whatever screen is shown.
    NoticeStack {
        anchors.right: imageArea.right
        anchors.rightMargin: Theme.space24
        anchors.bottom: imageArea.bottom
        anchors.bottomMargin: Theme.noticeBottom
    }
}
